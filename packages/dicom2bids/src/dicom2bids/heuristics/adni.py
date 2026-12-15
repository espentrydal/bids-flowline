"""ADNI heuristic: ADNI DICOM → BIDS via ``ADNIConverter``.

Maps the unified :class:`RunOptions` onto the ADNI converter. The converter
performs only conversion + QC scan selection + BIDS session assignment.
Scanner/field-strength/manufacturer/phase selection and diagnosis labeling are
cohort-selection concerns handled downstream in the manifest/cohort build, not
here.

The two scan→session matching policies are *structural* BIDS-session choices
(not cohort-scientific knobs), so they are declared explicitly in-code rather
than passed per-run — mirroring how multi-site heuristics declare
``layout="native"``.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from ..run_log import conversion_logger, log_start, log_summary
from .base import RunOptions

logger = conversion_logger("adni")

# Unified modality tokens → ADNI converter modality vocabulary.
#
# "pet" is the collective of every tracer and never a synonym for FDG; ask for
# FDG by name. Requesting the collective is allowed but does not by itself
# enable conversion: the converter's pet_tracers allowlist still has to name
# each tracer, so a broad request fails loudly instead of quietly acquiring
# amyloid and tau scans that have no governed metadata.
_PET_MODALITIES = ("PET_FDG", "PET_AV45", "PET_FBB", "PET_AV1451", "PET_PIB")
_MODALITY_MAP = {
    "t1w": ("T1",),
    "flair": ("FLAIR",),
    "dwi": ("DWI",),
    "pet": _PET_MODALITIES,
    "fdg": ("PET_FDG",),
    "fdg-pet": ("PET_FDG",),
    "fdg_pet": ("PET_FDG",),
    "pet_fdg": ("PET_FDG",),
    "av45": ("PET_AV45",),
    "pet_av45": ("PET_AV45",),
    "fbb": ("PET_FBB",),
    "pet_fbb": ("PET_FBB",),
    "av1451": ("PET_AV1451",),
    "pet_av1451": ("PET_AV1451",),
    "pib": ("PET_PIB",),
    "pet_pib": ("PET_PIB",),
}

# Header tokens skipped when normalizing a --subjects-tsv to a plain PTID list.
_SUBJECT_TSV_HEADERS = {
    "ptid", "participant_id", "subject", "subject_id", "rid", "subject_id_canonical",
}

# Structural BIDS session-assignment policies (declared, not silently defaulted).
_VISIT_MATCH_MODE = "scan_driven_dxsum"
_SESSION_MATCH_POLICY = "nearest_session_180d"


def _clinical_dir(raw_root: Path) -> Path:
    # raw_root is typically `raw-compressed/adni`; clinical lives at
    # `<repo_root>/clinical/adni` (mirrors the multi-site clinical convention).
    return raw_root.parent.parent / "clinical" / "adni"


_ADNI_PTID_RE = re.compile(r"^[0-9A-Za-z]+_S_[0-9A-Za-z]+$")


def _ptid_to_bids_subject(ptid: str) -> str:
    token = ptid.strip()
    if token.startswith("sub-"):
        return token
    cleaned = token.replace("_", "").replace("-", "")
    if cleaned.upper().startswith("ADNI"):
        return f"sub-{cleaned}"
    return f"sub-ADNI{cleaned}"


@dataclass(frozen=True)
class AdniHeuristic:
    name: str = "adni"
    default_modalities: tuple[str, ...] = ("T1w", "DWI", "FDG-PET")

    def list_subjects(self, opts: RunOptions) -> list[str]:
        """Discover canonical BIDS subject IDs from ADNI raw ZIPs or directories without writing."""
        if not opts.raw_root.exists():
            raise FileNotFoundError(f"raw root not found: {opts.raw_root}")

        allowlist: set[str] | None = None
        if opts.subjects_tsv is not None:
            allowlist = set()
            for line in Path(opts.subjects_tsv).read_text(encoding="utf-8").splitlines():
                token = line.split("\t", 1)[0].strip()
                if not token or token.lower() in _SUBJECT_TSV_HEADERS:
                    continue
                allowlist.add(_ptid_to_bids_subject(token))

        found: set[str] = set()
        # 1. Extracted directories: <raw_root>/ADNI/<PTID>/... or <raw_root>/<PTID>/...
        for root_candidate in (opts.raw_root / "ADNI", opts.raw_root):
            if not root_candidate.is_dir():
                continue
            for child in sorted(root_candidate.iterdir()):
                if child.is_dir() and _ADNI_PTID_RE.fullmatch(child.name):
                    found.add(_ptid_to_bids_subject(child.name))

        # 2. Compressed ZIP deliveries: ADNI/<PTID>/... inside *.zip central directories.
        for zip_path in sorted(opts.raw_root.rglob("*.zip")):
            if not zip_path.is_file():
                continue
            with zipfile.ZipFile(zip_path) as archive:
                for member in archive.namelist():
                    parts = [p for p in member.split("/") if p]
                    for idx, part in enumerate(parts):
                        if part == "ADNI" and idx + 1 < len(parts):
                            candidate = parts[idx + 1]
                            if _ADNI_PTID_RE.fullmatch(candidate):
                                found.add(_ptid_to_bids_subject(candidate))
                            break
                        if _ADNI_PTID_RE.fullmatch(part):
                            found.add(_ptid_to_bids_subject(part))
                            break

        if allowlist is not None:
            found &= allowlist
        return sorted(found)

    def run(self, opts: RunOptions) -> int:
        from adni_dicom2bids.converter import ADNIConverter
        from adni_dicom2bids.pet.delivery import load_pet_delivery

        log_start(logger, opts)
        if not opts.raw_root.exists():
            logger.error("raw root not found: %s", opts.raw_root)
            return 2

        clinical_dir = _clinical_dir(opts.raw_root)
        if not clinical_dir.is_dir():
            logger.error("clinical CSV dir not found: %s", clinical_dir)
            return 2

        modalities = []
        for requested in opts.modalities:
            mapped = _MODALITY_MAP.get(requested.strip().lower())
            if mapped is not None:
                modalities.extend(mapped)
        modalities = list(dict.fromkeys(modalities))
        if not modalities:
            logger.error(
                "no supported modalities in %s; supported: %s",
                opts.modalities,
                sorted(set(_MODALITY_MAP.values())),
            )
            return 2

        pet_delivery = None
        if opts.delivery_manifest is not None:
            try:
                pet_delivery = load_pet_delivery(opts.delivery_manifest)
            except (FileNotFoundError, ValueError) as exc:
                logger.error("invalid ADNI PET delivery manifest: %s", exc)
                return 2
            logger.info(
                "ADNI PET delivery %s (%s): %d declared archives",
                pet_delivery.delivery_id,
                pet_delivery.delivery_type,
                len(pet_delivery.archives),
            )

        # The unified --subjects-tsv contract is "first column, one id per row";
        # ADNIConverter reads whole lines as PTIDs, so normalize to a plain list.
        with tempfile.TemporaryDirectory(prefix="adni-subjects-") as tmp:
            subjects_list = self._normalized_subjects_list(opts.subjects_tsv, Path(tmp))
            if opts.subjects_tsv is not None and subjects_list is None:
                logger.error("No subjects parsed from %s", opts.subjects_tsv)
                return 2
            try:
                converter = ADNIConverter(
                    dataset_dir=opts.raw_root,
                    clinical_data_dir=clinical_dir,
                    external_clinical_dir=None,
                    bids_dir=opts.bids_dir,
                    modalities=modalities,
                    subjects_list=subjects_list,
                    visit_match_mode=_VISIT_MATCH_MODE,
                    session_match_policy=_SESSION_MATCH_POLICY,
                    retired_sessions_tsv=opts.retired_sessions_tsv,
                    pet_metadata_overrides=opts.pet_metadata_overrides,
                    pet_delivery=pet_delivery,
                    pet_tracer_accounting=opts.pet_tracer_accounting,
                    overwrite=opts.overwrite,
                    resume=opts.resume,
                )
                converter.convert(dry_run=opts.dry_run)
            except FileNotFoundError as exc:
                logger.error("conversion input error: %s", exc)
                return 2
            except Exception:
                logger.exception("conversion failed")
                return 1

        _write_report(opts, modalities, status="dry-run" if opts.dry_run else "ok")
        log_summary(logger, dry_run=opts.dry_run)
        return 0

    @staticmethod
    def _normalized_subjects_list(subjects_tsv: Path | None, tmp_dir: Path) -> Path | None:
        """Extract first-column PTIDs from a --subjects-tsv into a plain list file.

        Returns None when no subjects-tsv was given, or when it yields no PTIDs.
        """
        if subjects_tsv is None:
            return None
        ptids: list[str] = []
        for line in Path(subjects_tsv).read_text(encoding="utf-8").splitlines():
            token = line.split("\t", 1)[0].strip()
            if not token or token.lower() in _SUBJECT_TSV_HEADERS:
                continue
            ptids.append(token)
        if not ptids:
            return None
        out = tmp_dir / "subjects.txt"
        out.write_text("\n".join(ptids) + "\n", encoding="utf-8")
        return out


def _subject_allowlist(subjects_tsv: Path | None) -> dict[str, object]:
    """Describe the run's subject narrowing, for the convert report.

    A run narrowed by ``--subjects-tsv`` writes into the same accumulating BIDS
    tree as a whole-cohort run, and the allowlist arrives by env var, so nothing
    in the DVC lock distinguishes the two. Recording the list and its digest in
    the tracked convert report makes a partial run visible to the manual check
    that precedes a ``dvc commit``.
    """
    if subjects_tsv is None:
        return {"subjects_tsv": None, "subjects_tsv_sha256": None, "subject_count": None}
    path = Path(subjects_tsv)
    content = path.read_bytes()
    # Count the same way _normalized_subjects_list selects: skip blanks and the
    # header row, so the count in convert-report.json matches the subjects that
    # were actually converted rather than being one high.
    subjects = [
        token
        for line in content.decode().splitlines()
        if (token := line.split("\t", 1)[0].strip())
        and token.lower() not in _SUBJECT_TSV_HEADERS
    ]
    return {
        "subjects_tsv": str(path),
        "subjects_tsv_sha256": hashlib.sha256(content).hexdigest(),
        "subject_count": len(subjects),
    }


def _write_report(opts: RunOptions, modalities: list[str], status: str) -> None:
    if opts.report_json is None:
        return
    report = {
        "dataset": "adni",
        "status": status,
        "raw_root": str(opts.raw_root),
        "bids_dir": str(opts.bids_dir),
        "modalities": modalities,
        "whole_cohort_run": opts.subjects_tsv is None,
        **_subject_allowlist(opts.subjects_tsv),
        "retired_sessions_tsv": (
            str(opts.retired_sessions_tsv) if opts.retired_sessions_tsv is not None else None
        ),
        "delivery_manifest": (
            str(opts.delivery_manifest) if opts.delivery_manifest is not None else None
        ),
        "pet_tracer_accounting": (
            str(opts.pet_tracer_accounting)
            if opts.pet_tracer_accounting is not None
            else None
        ),
    }
    Path(opts.report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(opts.report_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


HEURISTIC = AdniHeuristic()
