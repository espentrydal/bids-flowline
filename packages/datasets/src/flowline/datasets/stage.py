"""Thin Python stage runners invoked from static ``pipelines/*/dvc.yaml`` stages."""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from .config import DatasetConfig, load_dataset_config

ARCHIVE_SUFFIX = ".tar.zst"
METHOD_SUFFIX = ".method.json"
SUBJECT_ID_RE = re.compile(r"^sub-[A-Za-z0-9]+$")
ZERO_GIT_REV = "0" * 40
BIDS_SCAN_RE = re.compile(
    r"^data/bids/(sub-[A-Za-z0-9]+)/(?:(ses-[A-Za-z0-9]+)/)?(anat|dwi|pet|func|perf|fmap)/(.+?)(?:\.nii\.gz|\.nii)$"
)
_ARCHIVE_VALIDATOR_LOCK = threading.Lock()


def _resolve_repo_path(repo_root: Path, raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (repo_root / path)


def _unfreeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _unfreeze(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_unfreeze(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_unfreeze(item) for item in value)
    return value


def _validate_subject_id(raw_sub: str) -> str:
    token = str(raw_sub).strip()
    sub = token if token.startswith("sub-") else f"sub-{token}"
    if not SUBJECT_ID_RE.fullmatch(sub):
        raise ValueError("adapter returned an invalid subject identifier (must match ^sub-[A-Za-z0-9]+$)")
    return sub


def _check_memory_floor(cfg: DatasetConfig, log_file: Path, status: str) -> None:
    if cfg.streaming.min_available_gb <= 0 and cfg.streaming.min_swap_free_gb <= 0:
        return
    if not Path("/proc/meminfo").is_file():
        return
    from flowline.datasets.dvc.resource_guard import read_meminfo, write_sample

    info = read_meminfo()
    write_sample(log_file, info, status)
    if info.mem_available_gb < cfg.streaming.min_available_gb:
        raise RuntimeError(
            f"MemAvailable={info.mem_available_gb:.1f} GiB < {cfg.streaming.min_available_gb:.1f} GiB"
        )
    if info.swap_free_gb < cfg.streaming.min_swap_free_gb:
        raise RuntimeError(
            f"SwapFree={info.swap_free_gb:.1f} GiB < {cfg.streaming.min_swap_free_gb:.1f} GiB"
        )


def _archive_is_valid(archive: Path) -> bool:
    if not archive.is_file():
        return False
    res = subprocess.run(
        ["zstd", "-t", "-q", str(archive)],
        capture_output=True,
        check=False,
    )
    return res.returncode == 0


def _sync_root_metadata(bids_staging: Path, output_dir: Path, dataset_id: str) -> int:
    staged_desc = bids_staging / "dataset_description.json"
    out_desc = output_dir / "dataset_description.json"
    if staged_desc.is_file():
        shutil.copyfile(staged_desc, out_desc)
    elif not out_desc.is_file():
        raise ValueError(f"missing dataset_description.json in staging and output for {dataset_id}")

    archives = sorted(output_dir.glob(f"sub-*{ARCHIVE_SUFFIX}"))
    if not archives:
        raise ValueError(f"no subject archives in output directory for {dataset_id}")
    subjects = [archive.name[: -len(ARCHIVE_SUFFIX)] for archive in archives]
    lines = ["participant_id\tsource_dataset", *(f"{sub}\t{dataset_id}" for sub in subjects)]
    (output_dir / "participants.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(subjects)


def _hash_py_tree(root_dir: Path) -> str:
    """Return deterministic SHA-256 over all ``*.py`` files beneath ``root_dir``."""
    digest = hashlib.sha256()
    if not root_dir.is_dir():
        return ""
    for py_file in sorted(root_dir.rglob("*.py")):
        rel = py_file.relative_to(root_dir).as_posix()
        digest.update(rel.encode("utf-8") + b"\0")
        digest.update(py_file.read_bytes() + b"\0")
    return digest.hexdigest()


def _hash_dicom2bids_core(dicom2bids_pkg: Path) -> str:
    """Hash dicom2bids core ``*.py`` files, excluding unrelated cohort heuristics.

    Only ``heuristics/__init__.py`` and ``heuristics/base.py`` are hashed under
    ``heuristics/``; the active adapter is hashed separately via
    ``adapter_pkg_sha256``. Editing a sibling cohort heuristic therefore does
    not invalidate fingerprints for other datasets.
    """
    digest = hashlib.sha256()
    if not dicom2bids_pkg.is_dir():
        return ""
    for py_file in sorted(dicom2bids_pkg.rglob("*.py")):
        rel = py_file.relative_to(dicom2bids_pkg).as_posix()
        if rel.startswith("heuristics/") and rel not in {
            "heuristics/__init__.py",
            "heuristics/base.py",
        }:
            continue
        digest.update(rel.encode("utf-8") + b"\0")
        digest.update(py_file.read_bytes() + b"\0")
    return digest.hexdigest()


def _check_fingerprint_quiet(
    uf_mod: Any, sidecar: Path, method: dict[str, Any], equivalences: list[dict[str, Any]]
) -> bool:
    """Run ``unit_fingerprint.check`` without printing subject IDs to stderr on restamp."""
    with contextlib.redirect_stderr(io.StringIO()):
        return uf_mod.check(sidecar, method, None, equivalences) == 0


def _build_stream_method(
    cfg: DatasetConfig,
    *,
    heuristic: Any,
    repo_root: Path,
    deterministic_archive_file: Path,
) -> dict[str, Any]:
    import dicom2bids
    from dicom2bids_utils import unit_fingerprint as uf

    dicom2bids_pkg = Path(dicom2bids.__file__).absolute().parent
    src_root = dicom2bids_pkg.parent
    utils_pkg = src_root / "dicom2bids_utils"
    flowline_datasets_pkg = Path(__file__).absolute().parent

    adapter_file = inspect.getsourcefile(type(heuristic))
    adapter_pkg_hash = ""
    if adapter_file:
        adapter_path = Path(adapter_file).absolute()
        # Hash owning package tree when adapter lives in a dedicated package (e.g. external plugin
        # or helper package), plus the specific adapter file itself.
        pkg_root = adapter_path.parent
        while (pkg_root.parent / "__init__.py").is_file():
            pkg_root = pkg_root.parent
        adapter_pkg_hash = _hash_py_tree(pkg_root) if pkg_root != dicom2bids_pkg else uf.sha256_file(adapter_path)

    # Also hash any sibling cohort helper package (<id_snake>_dicom2bids) if present.
    helper_pkg = src_root / f"{cfg.dataset_id.replace('-', '_')}_dicom2bids"
    dcm2niix_bin = shutil.which(os.environ.get("DICOM2BIDS_DCM2NIIX_BIN", "dcm2niix"))

    components: dict[str, str] = {
        "dataset_id": cfg.dataset_id,
        "adapter": cfg.adapter,
        "adapter_pkg_sha256": adapter_pkg_hash,
        "helper_pkg_sha256": _hash_py_tree(helper_pkg) if helper_pkg.is_dir() else "",
        "dicom2bids_core_sha256": _hash_dicom2bids_core(dicom2bids_pkg),
        "dicom2bids_utils_tree_sha256": _hash_py_tree(utils_pkg),
        "flowline_datasets_tree_sha256": _hash_py_tree(flowline_datasets_pkg),
        "deterministic_archive_sha256": uf.sha256_file(deterministic_archive_file),
        "dcm2niix_sha256": uf.sha256_file(Path(dcm2niix_bin)) if dcm2niix_bin else "",
        "modalities": ",".join(cfg.modalities),
        "adapter_options": json.dumps(_unfreeze(cfg.adapter_options), sort_keys=True),
    }
    env_root: Path | None = None
    for candidate in (repo_root.absolute(), Path.cwd().absolute()):
        if (candidate / "pixi.toml").is_file() and (candidate / "pixi.lock").is_file():
            env_root = candidate
            break
    if env_root is not None:
        components["python_env"] = uf.python_env_majors("dicom2bids", root=env_root)
    return uf.describe(components, {"stage": f"stream-{cfg.dataset_id}"})


def _sidecar_matches_archive(sidecar: Path, archive: Path) -> bool:
    """Confirm the sidecar's recorded archive_sha256 matches the archive on disk."""
    from dicom2bids_utils import unit_fingerprint as uf

    try:
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    expected_sha = (recorded.get("audit") or {}).get("archive_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        return False
    return expected_sha == uf.sha256_file(archive)


def run_stream(
    cfg: DatasetConfig,
    *,
    repo_root: Path,
    bids_staging: Path | None = None,
    output_dir: Path | None = None,
    log_dir: Path | None = None,
    fingerprint_dir: Path | None = None,
    equivalences_path: Path | None = None,
    subjects_tsv: Path | None = None,
    skip_resource_guard: bool = False,
    max_prune: int = 20,
    allow_large_prune: bool = False,
) -> dict[str, int]:
    """Run resumable per-subject streaming convert -> deterministic archive -> free.

    Follows docs/runbooks/dvc-operations.md#resumable-compute: reuses a finished
    archive only when its ``unit_fingerprint`` sidecar matches the current method
    (or an approved equivalence), stamps only succeeded units, prunes deselected
    units, and fails non-zero whenever any subject fails.
    """
    from dicom2bids_utils import unit_fingerprint as uf
    from dicom2bids import heuristics
    from dicom2bids.heuristics.base import RunOptions
    from flowline.datasets.data_products import deterministic_archive

    root = repo_root.absolute()
    raw_root = root / cfg.raw_root
    staging = (bids_staging or (root / f"workdir/dicom2bids/{cfg.dataset_id}/bids")).absolute()
    out_dir = (output_dir or (root / f"bids-compressed/{cfg.dataset_id}")).absolute()
    logs = (log_dir or (root / f"workdir/dicom2bids/{cfg.dataset_id}/logs")).absolute()
    fp_dir = (
        fingerprint_dir or (root / f"workdir/dicom2bids/{cfg.dataset_id}/unit-fingerprints")
    ).absolute()
    equiv_file = equivalences_path or (root / f"params/datasets/{cfg.dataset_id}.equivalences.yaml")

    staging.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    fp_dir.mkdir(parents=True, exist_ok=True)

    resource_log = logs / f"stream-{cfg.dataset_id}-resources.tsv"
    if not skip_resource_guard:
        _check_memory_floor(cfg, resource_log, "start")

    heuristic = heuristics.get(cfg.adapter)
    lister = getattr(heuristic, "list_subjects", None)
    if not callable(lister):
        raise RuntimeError(
            f"adapter {cfg.adapter!r} does not implement list_subjects(opts) required for streaming"
        )

    list_opts = RunOptions(
        raw_root=raw_root,
        bids_dir=staging,
        modalities=cfg.modalities,
        overwrite=False,
        subjects_tsv=subjects_tsv,
        report_json=None,
        dataset_config=cfg.adapter_options,
    )
    raw_subjects = [str(s).strip() for s in lister(list_opts) if str(s).strip()]
    if not raw_subjects:
        raise RuntimeError(f"no subjects enumerated for dataset={cfg.dataset_id}")
    subjects = [_validate_subject_id(s) for s in raw_subjects]
    if len(set(subjects)) != len(subjects):
        raise ValueError(f"duplicate subject identifiers enumerated for dataset={cfg.dataset_id}")
    selected_set = set(subjects)

    method = _build_stream_method(
        cfg,
        heuristic=heuristic,
        repo_root=root,
        deterministic_archive_file=Path(deterministic_archive.__file__),
    )
    equivalences = uf.load_equivalences(equiv_file if equiv_file.is_file() else None)
    (fp_dir / "method.json").write_text(json.dumps(method, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Prune deselected archives and sidecars only during full runs (never when
    # --subjects-tsv scopes a subset) and guard against accidental mass wipes.
    pruned = 0
    if subjects_tsv is None:
        existing_archives = sorted(out_dir.glob(f"sub-*{ARCHIVE_SUFFIX}"))
        to_prune = [
            existing
            for existing in existing_archives
            if existing.name[: -len(ARCHIVE_SUFFIX)] not in selected_set
        ]
        if to_prune and not allow_large_prune:
            too_many = len(to_prune) > max_prune
            over_half = len(existing_archives) >= 4 and len(to_prune) > len(existing_archives) / 2
            if too_many or over_half:
                raise RuntimeError(
                    f"stream {cfg.dataset_id} refused to prune {len(to_prune)} of "
                    f"{len(existing_archives)} existing archive(s) (max_prune={max_prune}); "
                    "pass --allow-large-prune after confirming the selection is intentional"
                )
        for existing in to_prune:
            existing_sub = existing.name[: -len(ARCHIVE_SUFFIX)]
            existing.unlink()
            (fp_dir / f"{existing_sub}{METHOD_SUFFIX}").unlink(missing_ok=True)
            pruned += 1
        for existing_sidecar in sorted(fp_dir.glob(f"sub-*{METHOD_SUFFIX}")):
            existing_sub = existing_sidecar.name[: -len(METHOD_SUFFIX)]
            if existing_sub not in selected_set:
                existing_sidecar.unlink()

    done = 0
    skipped = 0
    failed = 0

    for sub in subjects:
        archive = out_dir / f"{sub}{ARCHIVE_SUFFIX}"
        sidecar = fp_dir / f"{sub}{METHOD_SUFFIX}"
        if (
            _archive_is_valid(archive)
            and _sidecar_matches_archive(sidecar, archive)
            and _check_fingerprint_quiet(uf, sidecar, method, equivalences)
        ):
            skipped += 1
            continue
        archive.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)

        if not skip_resource_guard:
            _check_memory_floor(cfg, resource_log, "subject")

        one_tsv = staging / f".stream-{sub}.tsv"
        sub_dir = staging / sub
        # Clear any stale staged files left by an earlier SIGKILL/OOM before conversion.
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        one_tsv.write_text(f"participant_id\n{sub}\n", encoding="utf-8")
        try:
            sub_opts = RunOptions(
                raw_root=raw_root,
                bids_dir=staging,
                modalities=cfg.modalities,
                overwrite=False,
                resume=True,
                subjects_tsv=one_tsv,
                report_json=None,
                dataset_config=cfg.adapter_options,
            )
            rc = heuristic.run(sub_opts)
            if rc != 0 or not sub_dir.is_dir():
                failed += 1
                if failed > cfg.streaming.max_failures:
                    raise RuntimeError(
                        f"stream {cfg.dataset_id} aborted: failed={failed} "
                        f"(exceeded max_failures={cfg.streaming.max_failures}, last_rc={rc})"
                    )
                continue

            files_map: dict[str, Path] = {}
            for file_path in sorted(sub_dir.rglob("*")):
                if file_path.is_symlink():
                    raise RuntimeError(f"stream {cfg.dataset_id}: staged subject tree contains a symlink")
                if file_path.is_file():
                    rel = file_path.relative_to(staging).as_posix()
                    files_map[f"data/bids/{rel}"] = file_path
            if not files_map:
                failed += 1
                if failed > cfg.streaming.max_failures:
                    raise RuntimeError(
                        f"stream {cfg.dataset_id} aborted: staged subject produced no files"
                    )
                continue

            deterministic_archive.write_archive(files_map, archive)
            archive_sha = uf.sha256_file(archive)
            uf.stamp(
                sidecar,
                method,
                uf.unit_components(method, None),
                {"archive_sha256": archive_sha},
                [],
            )
            done += 1
        finally:
            one_tsv.unlink(missing_ok=True)
            if sub_dir.exists():
                shutil.rmtree(sub_dir)

    if failed > 0:
        raise RuntimeError(
            f"stream {cfg.dataset_id} incomplete: {failed} of {len(subjects)} subject(s) failed "
            f"(done={done}, skipped={skipped}, pruned={pruned})"
        )

    total_archived = _sync_root_metadata(staging, out_dir, cfg.dataset_id)
    summary = {
        "done": done,
        "skipped": skipped,
        "failed": failed,
        "pruned": pruned,
        "total": len(subjects),
        "archived": total_archived,
    }
    print(
        f"stream {cfg.dataset_id}: done={done} skipped={skipped} "
        f"pruned={pruned} failed={failed} total={len(subjects)} archived={total_archived}"
    )
    return summary


def run_adopt(
    cfg: DatasetConfig,
    *,
    repo_root: Path,
    reason: str,
    archives_dir: Path | None = None,
    fingerprint_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Stamp missing or unreadable unit-fingerprint sidecars for valid existing archives.

    Used after recreating ``workdir/dicom2bids/<id>/unit-fingerprints`` (e.g.
    fresh clone or cleaned ``workdir/``) so verified archives in
    ``bids-compressed/<id>`` are adopted into resumable compute rather than
    reconverted from scratch. Prints aggregate counts only (zero subject IDs).
    """
    clean_reason = reason.strip()
    if not clean_reason:
        raise ValueError("adopt requires a non-empty --reason")

    from dicom2bids_utils import unit_fingerprint as uf
    from dicom2bids import heuristics
    from flowline.datasets.data_products import deterministic_archive

    root = repo_root.absolute()
    archives = (archives_dir or (root / f"bids-compressed/{cfg.dataset_id}")).absolute()
    fp_dir = (
        fingerprint_dir or (root / f"workdir/dicom2bids/{cfg.dataset_id}/unit-fingerprints")
    ).absolute()
    if not archives.is_dir():
        raise FileNotFoundError(f"archives directory not found: {archives}")

    heuristic = heuristics.get(cfg.adapter)
    method = _build_stream_method(
        cfg,
        heuristic=heuristic,
        repo_root=root,
        deterministic_archive_file=Path(deterministic_archive.__file__),
    )
    archive_files = sorted(archives.glob(f"sub-*{ARCHIVE_SUFFIX}"))
    if not archive_files:
        raise RuntimeError(f"no subject archives found for {cfg.dataset_id}")

    to_adopt: list[tuple[Path, Path]] = []
    already_stamped = 0
    invalid = 0
    mismatched = 0
    for archive in archive_files:
        sub = _validate_subject_id(archive.name[: -len(ARCHIVE_SUFFIX)])
        sidecar = fp_dir / f"{sub}{METHOD_SUFFIX}"
        if sidecar.is_file():
            try:
                recorded = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                recorded = None
            recorded_sha = (
                (recorded.get("audit") or {}).get("archive_sha256")
                if isinstance(recorded, dict)
                else None
            )
            if isinstance(recorded_sha, str) and recorded_sha:
                if recorded_sha == uf.sha256_file(archive):
                    already_stamped += 1
                else:
                    mismatched += 1
                continue
        if not _archive_is_valid(archive):
            invalid += 1
            continue
        to_adopt.append((archive, sidecar))

    if mismatched > 0:
        raise RuntimeError(
            f"adopt {cfg.dataset_id} aborted: {mismatched} existing sidecar(s) disagree with "
            "archive bytes on disk (run stream to reprocess or remove stale sidecars explicitly)"
        )
    if invalid > 0:
        raise RuntimeError(
            f"adopt {cfg.dataset_id} aborted: {invalid} archive(s) failed zstd integrity verification"
        )

    now_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    if not dry_run:
        fp_dir.mkdir(parents=True, exist_ok=True)
        (fp_dir / "method.json").write_text(
            json.dumps(method, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        for archive, sidecar in to_adopt:
            archive_sha = uf.sha256_file(archive)
            uf.stamp(
                sidecar,
                method,
                uf.unit_components(method, None),
                {"archive_sha256": archive_sha},
                [{"adopted": now_utc, "reason": clean_reason}],
            )

    summary = {
        "adopted": len(to_adopt),
        "already_stamped": already_stamped,
        "invalid": invalid,
        "total": len(archive_files),
    }
    mode = "dry-run " if dry_run else ""
    print(
        f"adopt {mode}{cfg.dataset_id}: adopted={len(to_adopt)} "
        f"already_stamped={already_stamped} total={len(archive_files)}"
    )
    return summary


def run_validate_archived(
    cfg: DatasetConfig,
    *,
    repo_root: Path,
    archives_dir: Path | None = None,
    work_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Run checkpointed archived-BIDS validation in strict or declared_gaps mode.

    Note: ``flowline.datasets.dvc.validate_archived_bids`` is intentionally left
    unmodified so its ``wrapper_sha256`` checkpoint fingerprint stays valid for
    existing multi-terabyte archive checkpoints.
    """
    from flowline.datasets.dvc import require_bids_report_declared_gaps as gaps
    from flowline.datasets.dvc import validate_archived_bids as base

    root = repo_root.absolute()
    archives = (archives_dir or (root / f"bids-compressed/{cfg.dataset_id}")).absolute()
    work = (work_dir or (root / f"workdir/dicom2bids/{cfg.dataset_id}/archive-validation")).absolute()
    checkpoints = (
        checkpoint_dir or (root / f"workdir/dicom2bids/{cfg.dataset_id}/archive-validation-checkpoints")
    ).absolute()
    report = (
        report_path or (root / f"workdir/dicom2bids/{cfg.dataset_id}/archive-validator-report.json")
    ).absolute()

    with _ARCHIVE_VALIDATOR_LOCK:
        orig_run = base.run_bids_validator
        orig_fp = base._checkpoint_fingerprint
        try:
            if cfg.bids_validation_mode == "declared_gaps":
                gaps_sha = base._file_sha256(Path(gaps.__file__))
                stage_sha = base._file_sha256(Path(__file__))

                def _run_declared_gaps(bids_dir: Path, rpt: Path) -> int:
                    rc = orig_run(bids_dir, rpt)
                    payload = json.loads(rpt.read_text(encoding="utf-8"))
                    if payload.get("outcome") != "invalid_dataset":
                        return rc
                    if gaps.undeclared_errors(payload, bids_dir):
                        return rc
                    issues = payload.get("report", {}).get("issues", {}).get("issues", []) or []
                    payload["declared_gap_errors"] = sum(
                        1 for issue in issues if issue.get("severity") == "error"
                    )
                    payload["outcome"] = "valid_declared_gaps"
                    payload["valid"] = True
                    rpt.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    return 0

                def _fp_declared_gaps(archive: Path, arch_dir: Path) -> dict[str, str | int]:
                    return {
                        **orig_fp(archive, arch_dir),
                        "mode": "declared-gaps-v1",
                        "gaps_policy_sha256": gaps_sha,
                        "stage_sha256": stage_sha,
                    }

                base.run_bids_validator = _run_declared_gaps
                base._checkpoint_fingerprint = _fp_declared_gaps

            result = base.validate_archived_bids(
                archives,
                report,
                work,
                checkpoint_dir=checkpoints,
            )
        finally:
            base.run_bids_validator = orig_run
            base._checkpoint_fingerprint = orig_fp

    if result.get("valid") is not True or result.get("full_archive_set") is not True:
        raise RuntimeError(
            f"archived BIDS validation failed for {cfg.dataset_id}: "
            f"outcome={result.get('outcome')!r} valid={result.get('valid')!r}"
        )
    return result


def _scan_modality(bids_subdir: str, stem: str) -> tuple[str, str]:
    suffix = stem.rsplit("_", 1)[-1] if "_" in stem else stem
    lower_sub = bids_subdir.lower()
    lower_suffix = suffix.lower()
    if lower_sub == "dwi" or lower_suffix == "dwi":
        return "dwi", suffix
    if lower_sub == "pet" or lower_suffix == "pet":
        return "pet", suffix
    if lower_sub == "perf" or lower_suffix in {"asl", "m0scan"}:
        return "asl", suffix
    if lower_sub == "func" or lower_suffix == "bold":
        return "fmri", suffix
    if lower_sub == "fmap":
        return "fmap", suffix
    if lower_sub == "anat" and lower_suffix == "flair":
        return "flair", suffix
    if lower_sub == "anat" and lower_suffix.startswith("t1"):
        return "t1", suffix
    return lower_sub, suffix


def _clinical_participants(repo_root: Path, cfg: DatasetConfig) -> set[str] | None:
    if not cfg.clinical_dir:
        return None
    clinical_dir = repo_root / cfg.clinical_dir
    if not clinical_dir.is_dir():
        raise RuntimeError(
            f"configured clinical_dir does not exist for {cfg.dataset_id}: {cfg.clinical_dir}"
        )
    candidates = [
        clinical_dir / "participants.tsv",
        clinical_dir / "clinical.tsv",
    ]
    for table in candidates:
        if not table.is_file():
            continue
        with table.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames and "participant_id" in reader.fieldnames:
                return {
                    row["participant_id"].strip()
                    for row in reader
                    if (row.get("participant_id") or "").strip()
                }
    raise RuntimeError(
        f"configured clinical_dir for {cfg.dataset_id} lacks participants.tsv or clinical.tsv "
        "with a participant_id column"
    )


def _archive_members(archive: Path) -> list[str]:
    result = subprocess.run(
        ["tar", "--list", "--file", str(archive), "--use-compress-program=zstd"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"archive member inspection failed (returncode={result.returncode})")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def run_inventory(
    cfg: DatasetConfig,
    *,
    repo_root: Path,
    archives_dir: Path | None = None,
    output_tsv: Path | None = None,
    summary_json: Path | None = None,
) -> dict[str, Any]:
    """Emit a contract-valid QC v2 table and non-identifying summary JSON from archives."""
    from flowline.datasets.data_products.qc_projection import project_rows, write_qc_table

    root = repo_root.absolute()
    archives = (archives_dir or (root / f"bids-compressed/{cfg.dataset_id}")).absolute()
    out_tsv = (
        output_tsv or (root / f"output/dicom2bids/{cfg.dataset_id}/{cfg.dataset_id}-scans.tsv")
    ).absolute()
    out_summary = (
        summary_json or (root / f"output/dicom2bids/{cfg.dataset_id}/{cfg.dataset_id}-qc-summary.json")
    ).absolute()

    archive_files = sorted(archives.glob(f"sub-*{ARCHIVE_SUFFIX}"))
    if not archive_files:
        raise RuntimeError(f"no subject archives found for {cfg.dataset_id}")

    clinical_ids = _clinical_participants(root, cfg)
    raw_rows: list[dict[str, str]] = []
    subjects_seen: set[str] = set()
    modality_counts: Counter[str] = Counter()

    for archive in archive_files:
        subject_id = archive.name[: -len(ARCHIVE_SUFFIX)]
        subjects_seen.add(subject_id)
        release_asset = f"data/bids/{archive.name}"
        membership = (
            "both" if clinical_ids is not None and subject_id in clinical_ids else "image_only"
        )
        members = _archive_members(archive)
        matched_any = False
        for member in sorted(members):
            match = BIDS_SCAN_RE.match(PurePosixPath(member).as_posix())
            if not match:
                continue
            matched_any = True
            _, session_id, subdir, stem = match.groups()
            modality, sequence = _scan_modality(subdir, stem)
            modality_counts[modality] += 1
            raw_rows.append(
                {
                    "site": cfg.dataset_id,
                    "subject_id": subject_id,
                    "session_id": session_id or "",
                    "modality": modality,
                    "sequence": sequence,
                    "membership": membership,
                    "status": "included",
                    "exclusion_stage": "",
                    "reason": "",
                    "release_asset_path": release_asset,
                    "qc_grade": "",
                    "qc_grade_source": "",
                    "flags": "",
                }
            )
        if not matched_any:
            raise RuntimeError(f"inventory {cfg.dataset_id}: archive contains no recognized BIDS NIfTI scans")

    projected = project_rows(raw_rows, source_dataset=cfg.dataset_id, row_builder=lambda r: r)
    write_qc_table(out_tsv, projected)

    summary = {
        "schema_version": 1,
        "dataset_id": cfg.dataset_id,
        "subject_count": len(subjects_seen),
        "scan_count": len(projected),
        "included_count": sum(1 for row in projected if row["status"] == "included"),
        "excluded_count": sum(1 for row in projected if row["status"] == "excluded"),
        "modalities": dict(sorted(modality_counts.items())),
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def run_prepare_release(
    cfg: DatasetConfig,
    *,
    repo_root: Path,
    release_id: str,
    data_class: str,
    method_git_rev: str,
    pipeline_lock: str,
    output_dir: Path,
    bids_dir: str | None = None,
    archived_report: str | None = None,
    qc_files: list[str] | None = None,
    stream_stage: str | None = None,
    validate_stage: str | None = None,
    inventory_stage: str | None = None,
    clinical_files: list[str] | None = None,
    metadata_files: list[str] | None = None,
) -> dict[str, int]:
    """Generate non-Git release inputs for a streaming dataset."""
    from flowline.datasets.data_products.build_archived_bids_inputs import build_archived_bids_inputs

    if data_class != cfg.data_class:
        raise ValueError(
            f"--data-class {data_class!r} disagrees with config data_class {cfg.data_class!r}"
        )
    if method_git_rev == ZERO_GIT_REV:
        raise ValueError(
            "method_git_rev cannot be the all-zero placeholder; supply the real 40-char commit SHA"
        )

    root = repo_root.absolute()
    resolved_out = _resolve_repo_path(root, output_dir).absolute()
    return build_archived_bids_inputs(
        repository_root=root,
        bids_dir=bids_dir or f"bids-compressed/{cfg.dataset_id}",
        release_id=release_id,
        dataset_id=cfg.dataset_id,
        modality=cfg.release_modality,
        method_git_rev=method_git_rev,
        data_class=data_class,
        source_profiles=[cfg.source_profile],
        clinical_files=list(clinical_files or []),
        archived_bids_validator_report=archived_report
        or f"workdir/dicom2bids/{cfg.dataset_id}/archive-validator-report.json",
        archive_validate_stage=validate_stage or f"validate-archived-{cfg.dataset_id}",
        pipeline_lock=pipeline_lock,
        validate_stage="",
        compress_stage=stream_stage or f"stream-{cfg.dataset_id}",
        output_dir=resolved_out,
        metadata_files=list(metadata_files or []),
        qc_files=list(
            qc_files or [f"output/dicom2bids/{cfg.dataset_id}/{cfg.dataset_id}-scans.tsv"]
        ),
        allow_declared_gaps=(cfg.bids_validation_mode == "declared_gaps"),
        streaming=True,
        inventory_stage=inventory_stage or f"inventory-{cfg.dataset_id}",
    )


def run_publish_release(
    cfg: DatasetConfig,
    *,
    repo_root: Path,
    inputs_dir: Path,
    output_dir: Path,
    policy_path: Path,
    archived_report: Path,
    qc_file: Path,
) -> dict[str, Any]:
    """Verify gates + streaming chain, materialize immutable release, and validate it."""
    from flowline.datasets.data_products.build_archived_bids_inputs import verify_streaming_release_inputs
    from flowline.datasets.release_materialization import publish
    from flowline.datasets.data_products.validate_qc_table import validate_qc_table
    from flowline.datasets.data_products.validate_release import validate_release

    root = repo_root.absolute()
    in_dir = _resolve_repo_path(root, inputs_dir).absolute()
    out_dir = _resolve_repo_path(root, output_dir).absolute()
    policy = _resolve_repo_path(root, policy_path).absolute()
    report_path = _resolve_repo_path(root, archived_report).absolute()
    qc_path = _resolve_repo_path(root, qc_file).absolute()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    allowed_item_outcomes = (
        {"valid", "valid_declared_gaps"}
        if cfg.bids_validation_mode == "declared_gaps"
        else {"valid"}
    )
    archives = report.get("archives")
    bad_items = (
        not isinstance(archives, list)
        or not archives
        or any(
            not isinstance(item, dict)
            or item.get("valid") is not True
            or item.get("outcome") not in allowed_item_outcomes
            for item in archives
        )
    )
    if report.get("valid") is not True or report.get("outcome") != "valid" or bad_items:
        raise RuntimeError(
            f"archived BIDS report gate failed for {cfg.dataset_id}: "
            f"valid={report.get('valid')!r} outcome={report.get('outcome')!r}"
        )

    validate_qc_table(qc_path)
    verify_streaming_release_inputs(root, in_dir)

    release = publish(
        template_path=in_dir / "release-template.json",
        source_root=root,
        file_list_path=in_dir / "files.tsv",
        asset_index_path=in_dir / "assets.tsv",
        output_dir=out_dir,
        policy_path=policy,
    )
    validate_release(out_dir)
    return release


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_check = sub.add_parser("check-config", help="Validate params/datasets/<id>.yaml")
    p_check.add_argument("--config", type=Path, required=True)
    p_check.add_argument(
        "--check-adapter",
        action="store_true",
        help="Also verify that cfg.adapter resolves to a streaming Heuristic (requires dicom2bids env)",
    )

    p_stream = sub.add_parser("stream", help="Per-subject streaming conversion and archival")
    p_stream.add_argument("--config", type=Path, required=True)
    p_stream.add_argument("--repo-root", type=Path, default=Path("."))
    p_stream.add_argument("--bids-staging", type=Path, default=None)
    p_stream.add_argument("--output-dir", type=Path, default=None)
    p_stream.add_argument("--log-dir", type=Path, default=None)
    p_stream.add_argument("--fingerprint-dir", type=Path, default=None)
    p_stream.add_argument("--equivalences", type=Path, default=None)
    p_stream.add_argument("--subjects-tsv", type=Path, default=None)
    p_stream.add_argument("--skip-resource-guard", action="store_true")
    p_stream.add_argument(
        "--allow-large-prune",
        action="store_true",
        help="Allow pruning more than max_prune archives or more than half of >=4 existing archives",
    )

    p_adopt = sub.add_parser(
        "adopt",
        help="Stamp missing unit-fingerprint sidecars for valid existing archives",
    )
    p_adopt.add_argument("--config", type=Path, required=True)
    p_adopt.add_argument("--reason", required=True, help="Audit reason recorded in sidecar history")
    p_adopt.add_argument("--repo-root", type=Path, default=Path("."))
    p_adopt.add_argument("--archives-dir", type=Path, default=None)
    p_adopt.add_argument("--fingerprint-dir", type=Path, default=None)
    p_adopt.add_argument("--dry-run", action="store_true")

    p_val = sub.add_parser("validate-archived", help="Validate archived BIDS subject set")
    p_val.add_argument("--config", type=Path, required=True)
    p_val.add_argument("--repo-root", type=Path, default=Path("."))
    p_val.add_argument("--archives-dir", type=Path, default=None)
    p_val.add_argument("--work-dir", type=Path, default=None)
    p_val.add_argument("--checkpoint-dir", type=Path, default=None)
    p_val.add_argument("--report", type=Path, default=None)

    p_inv = sub.add_parser("inventory", help="Build QC v2 scan table and summary JSON")
    p_inv.add_argument("--config", type=Path, required=True)
    p_inv.add_argument("--repo-root", type=Path, default=Path("."))
    p_inv.add_argument("--archives-dir", type=Path, default=None)
    p_inv.add_argument("--output-tsv", type=Path, default=None)
    p_inv.add_argument("--summary-json", type=Path, default=None)

    p_prep = sub.add_parser("prepare-release", help="Generate non-Git streaming release inputs")
    p_prep.add_argument("--config", type=Path, required=True)
    p_prep.add_argument("--repo-root", type=Path, default=Path("."))
    p_prep.add_argument("--release-id", required=True)
    p_prep.add_argument("--data-class", required=True, choices=("local_only", "public_sync"))
    p_prep.add_argument("--method-git-rev", required=True)
    p_prep.add_argument("--pipeline-lock", required=True)
    p_prep.add_argument("--output-dir", type=Path, required=True)
    p_prep.add_argument("--bids-dir", default=None)
    p_prep.add_argument("--archived-report", default=None)
    p_prep.add_argument("--qc-file", action="append", default=[])
    p_prep.add_argument("--clinical-file", action="append", default=[])
    p_prep.add_argument("--metadata-file", action="append", default=[])
    p_prep.add_argument("--stream-stage", default=None)
    p_prep.add_argument("--validate-stage", default=None)
    p_prep.add_argument("--inventory-stage", default=None)

    p_pub = sub.add_parser("publish-release", help="Verify and publish immutable streaming release")
    p_pub.add_argument("--config", type=Path, required=True)
    p_pub.add_argument("--repo-root", type=Path, default=Path("."))
    p_pub.add_argument("--inputs-dir", type=Path, required=True)
    p_pub.add_argument("--output-dir", type=Path, required=True)
    p_pub.add_argument("--policy", type=Path, required=True)
    p_pub.add_argument("--archived-report", type=Path, required=True)
    p_pub.add_argument("--qc-file", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_dataset_config(args.config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.subcommand == "check-config":
            if args.check_adapter:
                from dicom2bids import heuristics

                h = heuristics.get(cfg.adapter)
                if not callable(getattr(h, "list_subjects", None)):
                    raise ValueError(
                        f"adapter {cfg.adapter!r} does not implement list_subjects(opts)"
                    )
            print(
                f"OK: dataset_id={cfg.dataset_id} adapter={cfg.adapter} "
                f"data_class={cfg.data_class} modalities={','.join(cfg.modalities)} "
                f"bids_validation_mode={cfg.bids_validation_mode}"
            )
            return 0
        if args.subcommand == "stream":
            run_stream(
                cfg,
                repo_root=args.repo_root,
                bids_staging=args.bids_staging,
                output_dir=args.output_dir,
                log_dir=args.log_dir,
                fingerprint_dir=args.fingerprint_dir,
                equivalences_path=args.equivalences,
                subjects_tsv=args.subjects_tsv,
                skip_resource_guard=args.skip_resource_guard,
                allow_large_prune=args.allow_large_prune,
            )
            return 0
        if args.subcommand == "adopt":
            run_adopt(
                cfg,
                repo_root=args.repo_root,
                reason=args.reason,
                archives_dir=args.archives_dir,
                fingerprint_dir=args.fingerprint_dir,
                dry_run=args.dry_run,
            )
            return 0
        if args.subcommand == "validate-archived":
            run_validate_archived(
                cfg,
                repo_root=args.repo_root,
                archives_dir=args.archives_dir,
                work_dir=args.work_dir,
                checkpoint_dir=args.checkpoint_dir,
                report_path=args.report,
            )
            return 0
        if args.subcommand == "inventory":
            run_inventory(
                cfg,
                repo_root=args.repo_root,
                archives_dir=args.archives_dir,
                output_tsv=args.output_tsv,
                summary_json=args.summary_json,
            )
            return 0
        if args.subcommand == "prepare-release":
            run_prepare_release(
                cfg,
                repo_root=args.repo_root,
                release_id=args.release_id,
                data_class=args.data_class,
                method_git_rev=args.method_git_rev,
                pipeline_lock=args.pipeline_lock,
                output_dir=args.output_dir,
                bids_dir=args.bids_dir,
                archived_report=args.archived_report,
                qc_files=args.qc_file or None,
                clinical_files=args.clinical_file or None,
                metadata_files=args.metadata_file or None,
                stream_stage=args.stream_stage,
                validate_stage=args.validate_stage,
                inventory_stage=args.inventory_stage,
            )
            return 0
        if args.subcommand == "publish-release":
            release = run_publish_release(
                cfg,
                repo_root=args.repo_root,
                inputs_dir=args.inputs_dir,
                output_dir=args.output_dir,
                policy_path=args.policy,
                archived_report=args.archived_report,
                qc_file=args.qc_file,
            )
            print(f"Published {release['release_id']} via flowline.datasets.stage.")
            return 0
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
