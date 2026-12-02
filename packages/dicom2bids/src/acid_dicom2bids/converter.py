"""Main ACID to BIDS converter orchestrator."""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
from typing import Any

try:
    import pydicom as dcm
except ModuleNotFoundError:  # pragma: no cover - optional at import-time for test environments
    dcm = None  # type: ignore[assignment]

from adni_dicom2bids.utils.bids_utils import create_dataset_description, create_readme
from adni_dicom2bids.utils.dcm2niix import cleanup_dcm2niix_outputs, run_dcm2niix
from dicom2bids_utils.session_naming import format_bids_session, months_between

from .postprocess import validate_bids_dataset

logger = logging.getLogger(__name__)

DEFAULT_MODALITIES = ["T1w", "FLAIR", "dwi"]
DEFACED_NAME_RE = re.compile(
    r"^sub-(?P<subject>[^_]+)_ses-(?P<session>\d{8})_(?P<modality>T1w|FLAIR)_defaced\.nii\.gz$"
)
DATE_TOKEN_RE = re.compile(r"(\d{8})")


@dataclass
class ACIDScan:
    """Single ACID scan candidate selected for conversion."""

    subject_id: str
    subject_label: str
    scan_date: date | None
    modality: str
    dicom_dir: Path


class ACIDConverter:
    """Convert ACID DICOMs to BIDS for T1w/FLAIR/dwi."""

    BASELINE_SESSION = format_bids_session(0)

    def __init__(
        self,
        dataset_dir: Path,
        bids_dir: Path,
        defaced_dir: Path | None = None,
        modalities: list[str] | None = None,
        normalize_sessions: bool = True,
        validate: bool = False,
        validation_report: Path | None = None,
        validator_image: str = "bids/validator:latest",
        container_runtime: str = "auto",
    ):
        self.dataset_dir = Path(dataset_dir)
        self.bids_dir = Path(bids_dir)
        self.defaced_dir = Path(defaced_dir) if defaced_dir is not None else None
        self.modalities = modalities or DEFAULT_MODALITIES
        self.normalize_sessions = normalize_sessions
        self.validate = validate
        self.validation_report = validation_report
        self.validator_image = validator_image
        self.container_runtime = container_runtime
        self._session_lookup: dict[tuple[str, date], str] = {}

        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    def convert(self, dry_run: bool = False) -> None:
        scans = self._discover_scans()
        self._session_lookup = self._build_session_lookup(scans)
        if dry_run:
            self._print_summary(scans)
            return

        self._cleanup_legacy_artifacts()

        for scan in scans:
            self._convert_scan(scan)

        self._copy_defaced_anat(dry_run=dry_run)

        create_dataset_description(self.bids_dir)
        create_readme(self.bids_dir)
        if self.validate:
            is_valid = validate_bids_dataset(
                self.bids_dir,
                json_output=self.validation_report,
                validator_image=self.validator_image,
                container_runtime=self.container_runtime,
            )
            if not is_valid:
                raise RuntimeError("BIDS validation failed")

    def _cleanup_legacy_artifacts(self) -> None:
        for pattern in ("*_ADC.*", "*real*", "*imaginary*"):
            for artifact in self.bids_dir.rglob(pattern):
                if artifact.is_file():
                    artifact.unlink(missing_ok=True)

    def _build_session_lookup(self, scans: list[ACIDScan]) -> dict[tuple[str, date], str]:
        if not self.normalize_sessions:
            return {}

        dates_by_subject: dict[str, set[date]] = {}
        for scan in scans:
            if scan.scan_date is None:
                continue
            dates_by_subject.setdefault(scan.subject_label, set()).add(scan.scan_date)

        for subject_label, session_date, _modality, _path in self._iter_defaced_records():
            dates_by_subject.setdefault(subject_label, set()).add(session_date)

        lookup: dict[tuple[str, date], str] = {}
        for subject_label, session_dates in dates_by_subject.items():
            ordered_dates = sorted(session_dates)
            if not ordered_dates:
                continue
            baseline = ordered_dates[0]
            for current_date in ordered_dates:
                month_offset = months_between(baseline, current_date)
                lookup[(subject_label, current_date)] = format_bids_session(month_offset)
        return lookup

    def _copy_defaced_anat(self, dry_run: bool = False) -> None:
        if self.defaced_dir is None:
            return
        for subject_label, session_date, modality, defaced_file in self._iter_defaced_records():
            if modality not in self.modalities:
                continue

            bids_session = session_date.strftime("%Y%m%d")
            if self.normalize_sessions:
                bids_session = self._session_lookup.get((subject_label, session_date), bids_session)

            datatype, suffix = self._bids_datatype_suffix(modality)
            subject_dir = self.bids_dir / f"sub-{subject_label}" / f"ses-{bids_session}" / datatype
            output_name = f"sub-{subject_label}_ses-{bids_session}_{suffix}"
            target = subject_dir / f"{self._with_desc_defaced(output_name)}.nii.gz"
            if target.exists():
                logger.debug(
                    "Defaced %s already exists for sub-%s ses-%s",
                    modality,
                    subject_label,
                    bids_session,
                )
                continue
            if dry_run:
                logger.info(
                    "Would copy defaced %s: %s -> %s",
                    modality,
                    defaced_file,
                    target,
                )
                continue
            subject_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(defaced_file, target)
            logger.info(
                "Copied defaced %s for sub-%s ses-%s from %s",
                modality,
                subject_label,
                bids_session,
                defaced_file,
            )

    def _iter_defaced_records(self) -> list[tuple[str, date, str, Path]]:
        if self.defaced_dir is None:
            return []

        records: list[tuple[str, date, str, Path]] = []
        for defaced_file in sorted(self.defaced_dir.rglob("*_defaced.nii.gz")):
            match = DEFACED_NAME_RE.match(defaced_file.name)
            if not match:
                continue
            session_date = self._parse_date_token(match.group("session"))
            if session_date is None:
                continue
            records.append(
                (
                    match.group("subject"),
                    session_date,
                    match.group("modality"),
                    defaced_file,
                )
            )
        return records

    def _discover_scans(self) -> list[ACIDScan]:
        if dcm is None:
            raise ModuleNotFoundError("pydicom is required for ACID DICOM discovery")

        scans: list[ACIDScan] = []
        seen_keys: set[tuple[str, date | None, str]] = set()

        for dicom_dir in self._find_dicom_dirs():
            sample = self._pick_sample_dicom(dicom_dir)
            if sample is None:
                continue

            try:
                ds = dcm.dcmread(str(sample), stop_before_pixels=True, force=True)
            except Exception:
                continue

            subject_id = self._extract_subject_id(ds, dicom_dir)
            subject_label = self._sanitize_subject(subject_id) if subject_id else None
            scan_date = self._extract_scan_date(ds, dicom_dir)
            modality = self._map_modality(ds)
            if subject_id is None or subject_label is None or modality is None:
                continue
            if modality not in self.modalities:
                continue

            key = (subject_label, scan_date, modality)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            scans.append(
                ACIDScan(
                    subject_id=subject_id,
                    subject_label=subject_label,
                    scan_date=scan_date,
                    modality=modality,
                    dicom_dir=dicom_dir,
                )
            )

        return scans

    def _map_modality(self, ds: Any) -> str | None:
        modality = str(ds.get("Modality", "")).upper()
        sequence_text = " ".join(
            [
                str(ds.get("SeriesDescription", "")),
                str(ds.get("ProtocolName", "")),
                str(ds.get("SequenceName", "")),
            ]
        ).lower()

        if modality != "MR":
            return None

        if "flair" in sequence_text:
            return "FLAIR"
        if "dwi" in sequence_text or "dti" in sequence_text or "diff" in sequence_text:
            return "dwi"
        if "mprage" in sequence_text or "spgr" in sequence_text or "t1" in sequence_text:
            return "T1w"
        return None

    def _extract_subject_id(self, ds: Any, dicom_dir: Path) -> str | None:
        patient_id = ds.get("PatientID")
        if patient_id:
            return str(patient_id)

        patient_name = ds.get("PatientName")
        if patient_name:
            return str(patient_name)

        if len(dicom_dir.parts) >= 2:
            return dicom_dir.parts[-2]
        return None

    def _extract_scan_date(self, ds: Any, dicom_dir: Path) -> date | None:
        study_date = str(ds.get("StudyDate", "")).strip()
        parsed_study = self._parse_date_token(study_date)
        if parsed_study is not None:
            return parsed_study

        for candidate in (dicom_dir.name, dicom_dir.parent.name):
            match = DATE_TOKEN_RE.search(candidate)
            if not match:
                continue
            parsed = self._parse_date_token(match.group(1))
            if parsed is not None:
                return parsed
        return None

    def _parse_date_token(self, token: str) -> date | None:
        clean = token.strip()
        if len(clean) != 8 or not clean.isdigit():
            return None
        try:
            return date(int(clean[0:4]), int(clean[4:6]), int(clean[6:8]))
        except ValueError:
            return None

    def _find_dicom_dirs(self) -> list[Path]:
        dicom_dirs: list[Path] = []
        for root, _dirs, files in os.walk(self.dataset_dir):
            root_path = Path(root)
            if any(self._is_dicom_candidate(root_path / f) for f in files):
                dicom_dirs.append(root_path)
        return dicom_dirs

    def _is_dicom_candidate(self, file_path: Path) -> bool:
        if not file_path.is_file():
            return False
        suffix = file_path.suffix.lower()
        if suffix in {".dcm", ".ima"}:
            return True
        if suffix:
            return False
        return True

    def _pick_sample_dicom(self, dicom_dir: Path) -> Path | None:
        candidates = sorted(dicom_dir.iterdir())
        for file_path in candidates:
            if self._is_dicom_candidate(file_path):
                return file_path
        return None

    def _convert_scan(self, scan: ACIDScan) -> None:
        subject_label = scan.subject_label
        bids_session = self.BASELINE_SESSION
        if self.normalize_sessions and scan.scan_date is not None:
            bids_session = self._session_lookup.get((subject_label, scan.scan_date), bids_session)
        datatype, suffix = self._bids_datatype_suffix(scan.modality)
        subject_dir = (
            self.bids_dir / f"sub-{subject_label}" / f"ses-{bids_session}" / datatype
        )
        subject_dir.mkdir(parents=True, exist_ok=True)

        output_name = f"sub-{subject_label}_ses-{bids_session}_{suffix}"
        if self._already_converted(subject_dir, output_name, scan.modality):
            logger.info("Skipping existing conversion for %s %s", scan.subject_id, scan.modality)
            return

        bids_sidecar = scan.modality in {"FLAIR", "dwi"}
        success = run_dcm2niix(
            input_dir=scan.dicom_dir,
            output_dir=subject_dir,
            output_fmt=output_name,
            compress=False,
            bids_sidecar=bids_sidecar,
        )
        cleanup_dcm2niix_outputs(subject_dir, output_name)
        if not success:
            logger.warning(f"dcm2niix failed for {scan.subject_id} {scan.modality}")
            self._cleanup_partial_outputs(subject_dir, output_name)
            return

        if scan.modality == "dwi":
            bval = subject_dir / f"{output_name}.bval"
            bvec = subject_dir / f"{output_name}.bvec"
            if not (bval.exists() and bvec.exists()):
                logger.warning("Missing bval/bvec for %s %s", scan.subject_id, scan.modality)
                self._cleanup_partial_outputs(subject_dir, output_name)
                return

        self._apply_defaced_if_available(
            subject_label=subject_label,
            scan_date=scan.scan_date,
            modality=scan.modality,
            subject_dir=subject_dir,
            output_name=output_name,
        )

    def _cleanup_partial_outputs(self, subject_dir: Path, output_name: str) -> None:
        for path in subject_dir.glob(f"{output_name}*"):
            if path.is_file():
                path.unlink(missing_ok=True)

    def _already_converted(self, subject_dir: Path, output_name: str, modality: str) -> bool:
        nifti_gz = subject_dir / f"{output_name}.nii.gz"
        nifti_raw = subject_dir / f"{output_name}.nii"
        defaced_output_name = self._with_desc_defaced(output_name)
        defaced_nifti_gz = subject_dir / f"{defaced_output_name}.nii.gz"
        defaced_nifti_raw = subject_dir / f"{defaced_output_name}.nii"
        if not any(
            p.exists() for p in (nifti_gz, nifti_raw, defaced_nifti_gz, defaced_nifti_raw)
        ):
            return False
        if modality == "dwi":
            bval = subject_dir / f"{output_name}.bval"
            bvec = subject_dir / f"{output_name}.bvec"
            return bval.exists() and bvec.exists()
        return True

    def _apply_defaced_if_available(
        self,
        *,
        subject_label: str,
        scan_date: date | None,
        modality: str,
        subject_dir: Path,
        output_name: str,
    ) -> None:
        if self.defaced_dir is None:
            return
        if modality not in {"T1w", "FLAIR"}:
            return

        candidates: list[Path] = []
        for candidate in sorted(self.defaced_dir.rglob(f"sub-{subject_label}_*_{modality}_defaced.nii.gz")):
            match = DEFACED_NAME_RE.match(candidate.name)
            if not match:
                continue
            if scan_date is not None:
                candidate_date = self._parse_date_token(match.group("session"))
                if candidate_date != scan_date:
                    continue
            candidates.append(candidate)
        if not candidates:
            return

        source = candidates[-1]
        defaced_output_name = self._with_desc_defaced(output_name)
        target = subject_dir / f"{defaced_output_name}.nii.gz"
        plain_nifti_gz = subject_dir / f"{output_name}.nii.gz"
        plain_nifti = subject_dir / f"{output_name}.nii"
        plain_json = subject_dir / f"{output_name}.json"
        defaced_json = subject_dir / f"{defaced_output_name}.json"
        if len(candidates) > 1:
            logger.warning(
                "Multiple defaced candidates for sub-%s %s; using latest: %s",
                subject_label,
                modality,
                source,
            )
        shutil.copy2(source, target)
        if plain_json.exists():
            shutil.copy2(plain_json, defaced_json)

        plain_nifti_gz.unlink(missing_ok=True)
        plain_nifti.unlink(missing_ok=True)
        plain_json.unlink(missing_ok=True)
        logger.info("Applied defaced %s image from %s", modality, source)

    @staticmethod
    def _with_desc_defaced(output_name: str) -> str:
        """Return BIDS name with desc-defaced entity for anatomical outputs."""
        stem, suffix = output_name.rsplit("_", 1)
        return f"{stem}_desc-defaced_{suffix}"

    def _bids_datatype_suffix(self, modality: str) -> tuple[str, str]:
        if modality == "dwi":
            return "dwi", "dwi"
        if modality == "FLAIR":
            return "anat", "FLAIR"
        return "anat", "T1w"

    def _sanitize_subject(self, subject_id: str) -> str:
        cleaned = (
            subject_id.replace("^", "")
            .replace(" ", "")
            .replace("_", "")
            .replace("/", "")
        )
        return cleaned

    def _print_summary(self, scans: list[ACIDScan]) -> None:
        print("\n=== ACID DRY RUN SUMMARY ===\n")
        print(f"Total scans found: {len(scans)}")
        by_modality: dict[str, int] = {}
        for scan in scans:
            by_modality[scan.modality] = by_modality.get(scan.modality, 0) + 1
        for modality in sorted(by_modality):
            print(f"  {modality}: {by_modality[modality]}")
        for scan in scans[:5]:
            bids_session = self.BASELINE_SESSION
            if self.normalize_sessions and scan.scan_date is not None:
                bids_session = self._session_lookup.get((scan.subject_label, scan.scan_date), bids_session)
            print(
                f"  {scan.subject_id} {scan.modality} "
                f"ses-{bids_session} -> {scan.dicom_dir}"
            )
        if len(scans) > 5:
            print(f"  ... and {len(scans) - 5} more")
