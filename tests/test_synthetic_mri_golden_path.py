"""End-to-end synthetic-mri golden-path integration test and Phase 2 regression suite."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from dicom2bids import heuristics
from dicom2bids.heuristics.base import RunOptions
from flowline.datasets import stage
from flowline.datasets.config import load_dataset_config, validate_dataset_config
from flowline.datasets.synthetic_fixture import generate_synthetic_mri_fixture
from flowline.datasets.data_products.build_archived_bids_inputs import _dvc_directory_md5, _md5
from flowline.datasets.release_materialization import preflight
from flowline.datasets.data_products.validate_release import validate_release
from flowline.datasets.dvc import validate_archived_bids as archived_validator
from scripts.git.check_public_hygiene import check_tree

REPO_ROOT = Path(__file__).absolute().parents[1]
FAKE_METHOD_REV = "2eaa8be2b49d353ed19d4172514689a99c5430c0"


def _write_producer_lock(root: Path, dataset_id: str) -> Path:
    """Synthesize a DVC producer lock matching the actual streamed outputs on disk."""
    bids_dir = f"bids-compressed/{dataset_id}"
    report_rel = f"workdir/dicom2bids/{dataset_id}/archive-validator-report.json"
    scans_rel = f"output/dicom2bids/{dataset_id}/{dataset_id}-scans.tsv"
    summary_rel = f"output/dicom2bids/{dataset_id}/{dataset_id}-qc-summary.json"

    archive_md5 = _dvc_directory_md5(root / bids_dir)
    report_md5 = _md5(root / report_rel)
    scans_md5 = _md5(root / scans_rel)
    summary_md5 = _md5(root / summary_rel)

    lock_payload = {
        "schema": "2.0",
        "stages": {
            f"stream-{dataset_id}": {
                "cmd": f"python -m flowline.datasets.stage stream --config params/datasets/{dataset_id}.yaml",
                "outs": [{"path": bids_dir, "hash": "md5", "md5": archive_md5}],
            },
            f"validate-archived-{dataset_id}": {
                "cmd": f"python -m flowline.datasets.stage validate-archived --config params/datasets/{dataset_id}.yaml",
                "deps": [{"path": bids_dir, "hash": "md5", "md5": archive_md5}],
                "outs": [{"path": report_rel, "hash": "md5", "md5": report_md5}],
            },
            f"inventory-{dataset_id}": {
                "cmd": f"python -m flowline.datasets.stage inventory --config params/datasets/{dataset_id}.yaml",
                "deps": [{"path": bids_dir, "hash": "md5", "md5": archive_md5}],
                "outs": [
                    {"path": scans_rel, "hash": "md5", "md5": scans_md5},
                    {"path": summary_rel, "hash": "md5", "md5": summary_md5},
                ],
            },
        },
    }
    lock_path = root / f"pipelines/dicom2bids-{dataset_id}/dvc.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(yaml.safe_dump(lock_payload, sort_keys=False), encoding="utf-8")
    return lock_path


def test_synthetic_mri_end_to_end_golden_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run stream -> validate-archived -> inventory -> prepare -> preflight -> publish -> validate."""
    fixture_root = tmp_path / "fixtures/synthetic/synthetic-mri"
    generate_synthetic_mri_fixture(fixture_root)

    cfg_path = tmp_path / "params/datasets/synthetic-mri.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        (REPO_ROOT / "params/datasets/synthetic-mri.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    cfg = load_dataset_config(cfg_path)

    policy_path = tmp_path / "params/release-materialization.yaml"
    policy_path.write_text(
        yaml.safe_dump({"schema_version": 1, "allow_full_copy": True, "reserve_bytes": 0}),
        encoding="utf-8",
    )

    # 1. Stream conversion + deterministic per-subject archival + unit fingerprints (H2).
    first = stage.run_stream(cfg, repo_root=tmp_path, skip_resource_guard=True)
    assert first == {"done": 2, "skipped": 0, "failed": 0, "pruned": 0, "total": 2, "archived": 2}

    archives_dir = tmp_path / "bids-compressed/synthetic-mri"
    fp_dir = tmp_path / "workdir/dicom2bids/synthetic-mri/unit-fingerprints"
    assert (archives_dir / "sub-SYN001.tar.zst").is_file()
    assert (archives_dir / "sub-SYN002.tar.zst").is_file()
    assert (fp_dir / "sub-SYN001.method.json").is_file()
    assert (fp_dir / "sub-SYN002.method.json").is_file()
    assert (archives_dir / "dataset_description.json").is_file()
    participants_text = (archives_dir / "participants.tsv").read_text(encoding="utf-8")
    assert "sub-SYN001\tsynthetic-mri" in participants_text
    assert "sub-SYN002\tsynthetic-mri" in participants_text
    assert not (tmp_path / "workdir/dicom2bids/synthetic-mri/bids/sub-SYN001").exists()

    # 2. Resume idempotency: identical method skips both archives without rewriting them.
    before_sha = hashlib.sha256((archives_dir / "sub-SYN001.tar.zst").read_bytes()).hexdigest()
    second = stage.run_stream(cfg, repo_root=tmp_path, skip_resource_guard=True)
    assert second == {"done": 0, "skipped": 2, "failed": 0, "pruned": 0, "total": 2, "archived": 2}
    assert hashlib.sha256((archives_dir / "sub-SYN001.tar.zst").read_bytes()).hexdigest() == before_sha

    # 3. Archived BIDS validation (extracts real .tar.zst archives into bounded staging).
    validated_subjects: list[str] = []

    def offline_bids_validator(bids_dir: Path, report_path: Path) -> int:
        sub_dirs = sorted(p.name for p in bids_dir.glob("sub-*") if p.is_dir())
        assert len(sub_dirs) == 1
        sub = sub_dirs[0]
        assert (bids_dir / sub / "ses-01/anat" / f"{sub}_ses-01_T1w.nii.gz").is_file()
        assert (bids_dir / sub / "ses-01/dwi" / f"{sub}_ses-01_dwi.nii.gz").is_file()
        assert (bids_dir / sub / "ses-01/dwi" / f"{sub}_ses-01_dwi.bval").is_file()
        assert (bids_dir / sub / "ses-01/dwi" / f"{sub}_ses-01_dwi.bvec").is_file()
        validated_subjects.append(sub)
        report_path.write_text(
            json.dumps({"outcome": "valid", "valid": True, "bids_dir": str(bids_dir)}),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(archived_validator, "run_bids_validator", offline_bids_validator)
    val_report = stage.run_validate_archived(cfg, repo_root=tmp_path)
    assert val_report["valid"] is True
    assert val_report["archive_count"] == 2
    assert validated_subjects == ["sub-SYN001", "sub-SYN002"]

    # 4. Inventory + QC v2 projection.
    inv_summary = stage.run_inventory(cfg, repo_root=tmp_path)
    assert inv_summary["subject_count"] == 2
    assert inv_summary["scan_count"] == 4
    assert inv_summary["included_count"] == 4
    assert inv_summary["excluded_count"] == 0
    assert inv_summary["modalities"] == {"dwi": 2, "t1": 2}

    # 5. Synthesize producer dvc.lock and prepare non-Git release inputs.
    _write_producer_lock(tmp_path, "synthetic-mri")
    inputs_dir = tmp_path / "output/release-inputs/synthetic-mri-r1"
    prep_counts = stage.run_prepare_release(
        cfg,
        repo_root=tmp_path,
        release_id="synthetic-mri-r1",
        data_class="local_only",
        method_git_rev=FAKE_METHOD_REV,
        pipeline_lock="pipelines/dicom2bids-synthetic-mri/dvc.lock",
        output_dir=inputs_dir,
    )
    assert prep_counts["subject_count"] == 2
    assert (inputs_dir / "files.tsv").is_file()
    assert (inputs_dir / "assets.tsv").is_file()
    assert (inputs_dir / "release-template.json").is_file()

    # 6. Storage preflight.
    marker = tmp_path / "workdir/release-preflight/synthetic-mri-r1.ok"
    release_dir = tmp_path / "output/releases/synthetic-mri-r1"
    preflight(
        template_path=inputs_dir / "release-template.json",
        source_root=tmp_path,
        file_list_path=inputs_dir / "files.tsv",
        output_dir=release_dir,
        policy_path=policy_path,
        marker=marker,
    )
    assert marker.is_file()

    # 7. Publish + full cross-repo release validation.
    release = stage.run_publish_release(
        cfg,
        repo_root=tmp_path,
        inputs_dir=inputs_dir,
        output_dir=release_dir,
        policy_path=policy_path,
        archived_report=tmp_path / "workdir/dicom2bids/synthetic-mri/archive-validator-report.json",
        qc_file=tmp_path / "output/dicom2bids/synthetic-mri/synthetic-mri-scans.tsv",
    )
    assert release["release_id"] == "synthetic-mri-r1"
    assert release["subject_count"] == 2
    validated = validate_release(release_dir)
    assert validated["release_id"] == "synthetic-mri-r1"
    assert validated["data_class"] == "local_only"
    assert validated["push_allowed"] is False


def test_stream_fingerprinting_reprocesses_on_method_change_restamps_and_prunes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """H2 + M2 + M3 + L2 + L4 regression: method hashing, quiet restamp, adopt, safe prune."""
    generate_synthetic_mri_fixture(tmp_path / "fixtures/synthetic/synthetic-mri")
    base_raw = yaml.safe_load((REPO_ROOT / "params/datasets/synthetic-mri.yaml").read_text())
    cfg1 = validate_dataset_config({**base_raw, "adapter_options": {"note": "v1"}})

    first = stage.run_stream(cfg1, repo_root=tmp_path, skip_resource_guard=True)
    assert first["done"] == 2 and first["skipped"] == 0

    # L2: method.json records narrow dicom2bids_core_sha256 (not sibling cohort heuristics).
    method_payload = json.loads(
        (tmp_path / "workdir/dicom2bids/synthetic-mri/unit-fingerprints/method.json").read_text(
            encoding="utf-8"
        )
    )
    assert "dicom2bids_core_sha256" in method_payload["components"]
    assert "dicom2bids_tree_sha256" not in method_payload["components"]

    # Changing adapter_options without an equivalence forces reprocessing of both units.
    cfg2 = validate_dataset_config({**base_raw, "adapter_options": {"note": "v2"}})
    reprocessed = stage.run_stream(cfg2, repo_root=tmp_path, skip_resource_guard=True)
    assert reprocessed["done"] == 2 and reprocessed["skipped"] == 0

    # Adding an explicit equivalence entry restamps silently without printing subject IDs (L4).
    cfg3 = validate_dataset_config({**base_raw, "adapter_options": {"note": "v3"}})
    equiv_path = tmp_path / "params/datasets/synthetic-mri.equivalences.yaml"
    equiv_path.parent.mkdir(parents=True, exist_ok=True)
    equiv_path.write_text(
        yaml.safe_dump(
            {
                "equivalences": [
                    {
                        "component": "adapter_options",
                        "from": json.dumps({"note": "v2"}, sort_keys=True),
                        "to": json.dumps({"note": "v3"}, sort_keys=True),
                        "reason": "verified output-neutral note change",
                        "decided": "2026-12-01",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    restamped = stage.run_stream(cfg3, repo_root=tmp_path, skip_resource_guard=True)
    captured = capsys.readouterr()
    assert restamped["done"] == 0 and restamped["skipped"] == 2
    assert "sub-SYN" not in captured.err
    assert "sub-SYN" not in captured.out

    # M2: wiping workdir sidecars and running adopt recovers resumability without reconverting.
    fp_dir = tmp_path / "workdir/dicom2bids/synthetic-mri/unit-fingerprints"
    shutil.rmtree(fp_dir)
    dry_adopt = stage.run_adopt(cfg3, repo_root=tmp_path, reason="recover workdir", dry_run=True)
    assert dry_adopt == {"adopted": 2, "already_stamped": 0, "invalid": 0, "total": 2}
    assert not fp_dir.exists()

    adopted = stage.run_adopt(cfg3, repo_root=tmp_path, reason="recover workdir")
    adopt_cap = capsys.readouterr()
    assert adopted == {"adopted": 2, "already_stamped": 0, "invalid": 0, "total": 2}
    assert "sub-SYN" not in adopt_cap.out
    assert "sub-SYN" not in adopt_cap.err
    after_adopt = stage.run_stream(cfg3, repo_root=tmp_path, skip_resource_guard=True)
    assert after_adopt["done"] == 0 and after_adopt["skipped"] == 2

    # L4: run_adopt refuses to silently overwrite an existing sidecar that disagrees with disk.
    syn1_sidecar = fp_dir / "sub-SYN001.method.json"
    orig_sidecar_text = syn1_sidecar.read_text(encoding="utf-8")
    tampered_sidecar = json.loads(orig_sidecar_text)
    tampered_sidecar["audit"]["archive_sha256"] = "0" * 64
    syn1_sidecar.write_text(json.dumps(tampered_sidecar), encoding="utf-8")
    with pytest.raises(RuntimeError, match="disagree with archive bytes"):
        stage.run_adopt(cfg3, repo_root=tmp_path, reason="should abort")
    syn1_sidecar.write_text(orig_sidecar_text, encoding="utf-8")

    # Archive byte binding (2.2): tampering or checking out an older archive forces reprocessing.
    archive_path = tmp_path / "bids-compressed/synthetic-mri/sub-SYN001.tar.zst"
    orig_bytes = archive_path.read_bytes()
    syn2_bytes = (tmp_path / "bids-compressed/synthetic-mri/sub-SYN002.tar.zst").read_bytes()
    assert syn2_bytes != orig_bytes
    archive_path.write_bytes(syn2_bytes)
    rebound = stage.run_stream(cfg3, repo_root=tmp_path, skip_resource_guard=True)
    assert rebound["done"] == 1 and rebound["skipped"] == 1
    assert archive_path.read_bytes() == orig_bytes

    # Stale staging dir left by SIGKILL is cleared before conversion (2.5).
    stale_file = tmp_path / "workdir/dicom2bids/synthetic-mri/bids/sub-SYN001/stale.txt"
    stale_file.parent.mkdir(parents=True, exist_ok=True)
    stale_file.write_text("leftover", encoding="utf-8")
    archive_path.unlink()
    stage.run_stream(cfg3, repo_root=tmp_path, skip_resource_guard=True)
    members = stage._archive_members(archive_path)
    assert not any("stale.txt" in m for m in members)

    # M3a: subset run via --subjects-tsv NEVER prunes unselected subjects.
    allowlist = tmp_path / "only_syn001.tsv"
    allowlist.write_text("participant_id\nsub-SYN001\n", encoding="utf-8")
    subset_run = stage.run_stream(
        cfg3, repo_root=tmp_path, subjects_tsv=allowlist, skip_resource_guard=True
    )
    assert subset_run["pruned"] == 0 and subset_run["archived"] == 2
    assert (tmp_path / "bids-compressed/synthetic-mri/sub-SYN002.tar.zst").is_file()

    # M3b: full run prunes a subject removed from raw_root.
    shutil.rmtree(tmp_path / "fixtures/synthetic/synthetic-mri/raw/sub-SYN002")
    pruned = stage.run_stream(cfg3, repo_root=tmp_path, skip_resource_guard=True)
    assert pruned["pruned"] == 1 and pruned["archived"] == 1
    assert not (tmp_path / "bids-compressed/synthetic-mri/sub-SYN002.tar.zst").exists()
    assert not (fp_dir / "sub-SYN002.method.json").exists()

    # M3c: large prune (>50% of >=4 existing archives) aborts BEFORE deleting unless allowed.
    archives_dir = tmp_path / "bids-compressed/synthetic-mri"
    for extra in ("sub-SYN002", "sub-SYN003", "sub-SYN004"):
        (archives_dir / f"{extra}.tar.zst").write_bytes(orig_bytes)
    with pytest.raises(RuntimeError, match="refused to prune 3 of 4"):
        stage.run_stream(cfg3, repo_root=tmp_path, skip_resource_guard=True)
    assert (archives_dir / "sub-SYN004.tar.zst").is_file()

    allowed = stage.run_stream(
        cfg3, repo_root=tmp_path, skip_resource_guard=True, allow_large_prune=True
    )
    assert allowed["pruned"] == 3 and allowed["archived"] == 1


def test_dicom2bids_core_hash_ignores_unrelated_sibling_heuristics(tmp_path: Path) -> None:
    """L2 regression: editing an unrelated heuristic does not change dicom2bids_core_sha256."""
    pkg = tmp_path / "dicom2bids"
    (pkg / "heuristics").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "cli.py").write_text("x = 1\n", encoding="utf-8")
    (pkg / "heuristics/__init__.py").write_text("", encoding="utf-8")
    (pkg / "heuristics/base.py").write_text("base = 1\n", encoding="utf-8")
    (pkg / "heuristics/other_cohort.py").write_text("v = 1\n", encoding="utf-8")

    before = stage._hash_dicom2bids_core(pkg)
    (pkg / "heuristics/other_cohort.py").write_text("v = 2\n", encoding="utf-8")
    assert stage._hash_dicom2bids_core(pkg) == before

    (pkg / "heuristics/base.py").write_text("base = 2\n", encoding="utf-8")
    assert stage._hash_dicom2bids_core(pkg) != before


def test_stream_rejects_traversal_subject_id_and_nonzero_on_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3 & M4 regression: reject invalid subject IDs and fail non-zero when any subject fails."""
    base_raw = yaml.safe_load((REPO_ROOT / "params/datasets/synthetic-mri.yaml").read_text())

    @dataclass
    class _TraversalAdapter:
        name: str = "bad-id"
        default_modalities: tuple[str, ...] = ("T1w",)

        def list_subjects(self, _opts: RunOptions) -> list[str]:
            return ["sub-SYN001/../../escape"]

        def run(self, _opts: RunOptions) -> int:
            return 0

    cfg_bad = validate_dataset_config({**base_raw, "adapter": "bad-id"})
    monkeypatch.setattr(heuristics, "get", lambda _k: _TraversalAdapter())
    with pytest.raises(ValueError, match="invalid subject identifier"):
        stage.run_stream(cfg_bad, repo_root=tmp_path, skip_resource_guard=True)

    @dataclass
    class _PartialFailAdapter:
        name: str = "partial-fail"
        default_modalities: tuple[str, ...] = ("T1w",)

        def list_subjects(self, _opts: RunOptions) -> list[str]:
            return ["sub-SYN001", "sub-SYN002"]

        def run(self, _opts: RunOptions) -> int:
            return 1

    cfg_fail = validate_dataset_config(
        {**base_raw, "adapter": "partial-fail", "streaming": {"min_available_gb": 0, "min_swap_free_gb": 0, "max_failures": 5}}
    )
    monkeypatch.setattr(heuristics, "get", lambda _k: _PartialFailAdapter())
    with pytest.raises(RuntimeError, match="incomplete: 2 of 2 subject\\(s\\) failed"):
        stage.run_stream(cfg_fail, repo_root=tmp_path, skip_resource_guard=True)


def test_inventory_fails_when_configured_clinical_dir_is_missing_or_invalid(tmp_path: Path) -> None:
    """M2 regression: configured clinical_dir must exist and expose participant_id."""
    generate_synthetic_mri_fixture(tmp_path / "fixtures/synthetic/synthetic-mri")
    base_raw = yaml.safe_load((REPO_ROOT / "params/datasets/synthetic-mri.yaml").read_text())
    cfg = validate_dataset_config(base_raw)
    stage.run_stream(cfg, repo_root=tmp_path, skip_resource_guard=True)

    shutil.rmtree(tmp_path / "fixtures/synthetic/synthetic-mri/clinical")
    with pytest.raises(RuntimeError, match="configured clinical_dir does not exist"):
        stage.run_inventory(cfg, repo_root=tmp_path)

    (tmp_path / "fixtures/synthetic/synthetic-mri/clinical").mkdir(parents=True)
    (tmp_path / "fixtures/synthetic/synthetic-mri/clinical/participants.tsv").write_text(
        "wrong_col\nvalue\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="participant_id column"):
        stage.run_inventory(cfg, repo_root=tmp_path)


def test_declared_gaps_mode_reaches_prepare_and_publish_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2.3 + L1 regression: declared_gaps flows end-to-end through validate -> prepare -> publish."""
    generate_synthetic_mri_fixture(tmp_path / "fixtures/synthetic/synthetic-mri")
    base_raw = yaml.safe_load((REPO_ROOT / "params/datasets/synthetic-mri.yaml").read_text())
    cfg = validate_dataset_config({**base_raw, "bids_validation_mode": "declared_gaps"})
    stage.run_stream(cfg, repo_root=tmp_path, skip_resource_guard=True)

    policy_path = tmp_path / "params/release-materialization.yaml"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(
        yaml.safe_dump({"schema_version": 1, "allow_full_copy": True, "reserve_bytes": 0}),
        encoding="utf-8",
    )

    def gap_validator(bids_dir: Path, report_path: Path) -> int:
        # Simulate a declared ReconMetadataMissing gap (exit 16) that declared_gaps accepts.
        sub = next(p.name for p in bids_dir.glob("sub-*") if p.is_dir())
        sidecar = bids_dir / sub / "ses-01/anat" / f"{sub}_ses-01_T1w.json"
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        meta["ReconMetadataComplete"] = False
        meta["ReconMetadataMissing"] = ["ReconMethodName"]
        sidecar.write_text(json.dumps(meta), encoding="utf-8")
        report_path.write_text(
            json.dumps(
                {
                    "outcome": "invalid_dataset",
                    "valid": False,
                    "bids_dir": str(bids_dir),
                    "report": {
                        "issues": {
                            "issues": [
                                {
                                    "severity": "error",
                                    "code": "SIDECAR_KEY_REQUIRED",
                                    "subCode": "ReconMethodName",
                                    "location": f"/{sub}/ses-01/anat/{sub}_ses-01_T1w.json",
                                }
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        return 16

    monkeypatch.setattr(archived_validator, "run_bids_validator", gap_validator)
    orig_fp = archived_validator._checkpoint_fingerprint
    val_report = stage.run_validate_archived(cfg, repo_root=tmp_path)
    assert archived_validator.run_bids_validator is gap_validator
    assert archived_validator._checkpoint_fingerprint is orig_fp
    assert val_report["valid"] is True
    assert all(item["outcome"] == "valid_declared_gaps" for item in val_report["archives"])

    cp = json.loads(
        (tmp_path / "workdir/dicom2bids/synthetic-mri/archive-validation-checkpoints/sub-SYN001.json").read_text()
    )
    assert cp["fingerprint"]["mode"] == "declared-gaps-v1"
    assert len(cp["fingerprint"]["gaps_policy_sha256"]) == 64
    assert len(cp["fingerprint"]["stage_sha256"]) == 64

    stage.run_inventory(cfg, repo_root=tmp_path)
    _write_producer_lock(tmp_path, "synthetic-mri")
    inputs_dir = tmp_path / "output/release-inputs/synthetic-mri-r2"
    stage.run_prepare_release(
        cfg,
        repo_root=tmp_path,
        release_id="synthetic-mri-r2",
        data_class="local_only",
        method_git_rev=FAKE_METHOD_REV,
        pipeline_lock="pipelines/dicom2bids-synthetic-mri/dvc.lock",
        output_dir=inputs_dir,
    )
    release_dir = tmp_path / "output/releases/synthetic-mri-r2"
    release = stage.run_publish_release(
        cfg,
        repo_root=tmp_path,
        inputs_dir=inputs_dir,
        output_dir=release_dir,
        policy_path=policy_path,
        archived_report=tmp_path / "workdir/dicom2bids/synthetic-mri/archive-validator-report.json",
        qc_file=tmp_path / "output/dicom2bids/synthetic-mri/synthetic-mri-scans.tsv",
    )
    assert release["release_id"] == "synthetic-mri-r2"
    assert validate_release(release_dir)["release_id"] == "synthetic-mri-r2"


def test_phase2_public_core_artifacts_pass_public_hygiene(tmp_path: Path) -> None:
    """Every Phase 2 package, template, synthetic fixture, pipeline, and runbook is Public-Core clean."""
    export_paths = [
        "packages/datasets/pyproject.toml",
        "packages/datasets/src",
        "packages/datasets/tests",
        "templates/adapter-plugin",
        "fixtures/synthetic/synthetic-mri",
        "params/datasets/synthetic-mri.yaml",
        "pipelines/dicom2bids-synthetic-mri/dvc.yaml",
        "pipelines/publish-synthetic-mri-r1/dvc.yaml",
        "packages/dicom2bids/src/dicom2bids/heuristics/synthetic_mri.py",
        "docs/runbooks/adding-a-dataset.md",
        "tests/test_synthetic_mri_golden_path.py",
    ]
    for rel in export_paths:
        src = REPO_ROOT / rel
        dst = tmp_path / rel
        assert src.exists(), f"missing Phase 2 artifact: {rel}"
        if src.is_dir():
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)

    assert check_tree(tmp_path, mode="public", tracked_only=False) == []
