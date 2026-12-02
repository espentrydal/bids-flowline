"""Main ADNI to BIDS converter orchestrator."""

import csv
import logging
import shutil
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from .metadata.csv_loader import CSVLoader
from .pet.delivery import ADNIPETDelivery
from .metadata.retired_sessions import load_retired_sessions
from .metadata.scan_selector import (
    ALL_MODALITIES,
    NEAREST_SESSION_MAX_DAYS,
    SessionMatchPolicy,
    Modality,
    ScanSelector,
    VisitMatchMode,
)
from .modalities.base import ScanInfo
from .utils.dcm2niix import (
    center_nifti_origin,
    cleanup_dcm2niix_outputs,
    cleanup_tmp_dicom_folder,
    isolate_dicoms,
    run_dcm2niix,
)
from .utils.path_finder import ADNIPathFinder
from dicom2bids_utils.scans_sidecar import write_scans_json
from dicom2bids_utils.dwi_gradients import DWIGradientError, validate_dwi_files
from dicom2bids_utils.dicom_metadata import (
    DicomMetadata,
    extract_dicom_metadata,
    write_metadata_parquet,
)
from dicom2bids_utils.pet_metadata import (
    PetMetadataError,
    finalize_pet_sidecar,
    load_pet_metadata_overrides,
)

logger = logging.getLogger(__name__)



def _na(value: object) -> str:
    """Return a BIDS-safe cell: ``n/a`` for a missing value, never an empty one.

    scans.json describes these columns, and a described column with an empty
    cell is TSV_VALUE_INCORRECT_TYPE -- a hard validator error, not a warning.
    """
    if value is None:
        return "n/a"
    text = str(value).strip()
    return text if text else "n/a"


class ADNIConverter:
    """Main ADNI to BIDS converter using dcm2niix."""

    def __init__(
        self,
        dataset_dir: Path,
        clinical_data_dir: Path,
        external_clinical_dir: Path | None,
        bids_dir: Path,
        modalities: list[Modality] | None = None,
        subjects_list: Path | None = None,
        visit_match_mode: VisitMatchMode | None = None,
        session_match_policy: SessionMatchPolicy | None = None,
        include_legacy_sessions: bool = False,
        nearest_window_days: int = NEAREST_SESSION_MAX_DAYS,
        retired_sessions_tsv: Path | None = None,
        pet_metadata_overrides: Path | None = None,
        pet_delivery: ADNIPETDelivery | None = None,
        pet_tracer_accounting: Path | None = None,
        pet_tracers: tuple[str, ...] = ("PET_FDG",),
        overwrite: bool = False,
        resume: bool = False,
    ):
        """
        Initialize ADNI converter.

        Args:
            dataset_dir: Path to ADNI DICOM directory
            clinical_data_dir: Path to directory with ADNI CSV files
            external_clinical_dir: Optional path to external ADNI clinical repository
            bids_dir: Output directory for BIDS dataset
            modalities: Which modalities to convert (default: all)
            subjects_list: Optional path to text file with PTIDs to convert
            visit_match_mode: Session-first or scan-driven DXSUM matching (structural
                BIDS session assignment)
            session_match_policy: Scan→DXSUM-exam date-matching policy used for
                session assignment (structural; does not emit a diagnosis label)
            include_legacy_sessions: Allow scan-driven fallback to legacy visit months
            retired_sessions_tsv: Optional TSV of retired (participant_id, session_id)
                pairs to exclude from selection (see metadata.retired_sessions)
            pet_metadata_overrides: Governed JSON facts absent from PET DICOM exports
            pet_delivery: Explicit PET archive membership and delivery provenance
            pet_tracer_accounting: Audited tracer decisions for scanner-native PET
            pet_tracers: PET tracers this run is allowed to convert. Defaults to
                FDG only; selecting any other PET modality raises unless it is
                named here, so amyloid/tau scans cannot be swept in by a broad
                `--modalities pet`.
            overwrite: If True, clear output dirs before converting. A whole
                cohort run clears every existing dir of the requested modalities,
                including sessions no longer selected. Narrowed runs clear only
                their selected targets; other modalities remain untouched.
            resume: Retain complete scan outputs and convert only missing scans.

        Note: scanner/field-strength/manufacturer/phase selection and diagnosis
        labeling are cohort-selection concerns applied downstream in the
        manifest/cohort build — not here. The converter converts every scan it
        can resolve and writes raw clinical values only as provenance.
        """
        self.dataset_dir = Path(dataset_dir)
        self.clinical_data_dir = Path(clinical_data_dir)
        self.bids_dir = Path(bids_dir)
        self.modalities = modalities or list(ALL_MODALITIES)
        # Tracer inclusion is stated, never inherited. Every PET tracer needs
        # its own governed metadata and its own cohort rationale, so a run that
        # has not named a tracer converts FDG and nothing else. A future
        # amyloid or tau pipeline widens this explicitly at the call site.
        allowed_pet = set(pet_tracers)
        unexpected = sorted(
            m for m in self.modalities if m.startswith("PET") and m not in allowed_pet
        )
        if unexpected:
            raise ValueError(
                "PET tracers not enabled for this run: "
                + ", ".join(unexpected)
                + f" (enabled: {', '.join(sorted(allowed_pet))}). "
                "Pass pet_tracers explicitly to convert another tracer."
            )
        if visit_match_mode is None:
            raise ValueError("visit_match_mode must be explicitly provided")
        if session_match_policy is None:
            raise ValueError("session_match_policy must be explicitly provided")
        self.visit_match_mode = visit_match_mode
        self.session_match_policy = session_match_policy
        self.include_legacy_sessions = include_legacy_sessions

        # Load subject list if provided. An allowlist that names no subjects is
        # rejected rather than tolerated: downstream, an empty list falls back to
        # "every subject" for selection but still reads as a narrowed run for
        # output clearing, and those two readings must never disagree.
        self._subjects_list: list[str] | None = None
        if subjects_list:
            with open(subjects_list) as f:
                self._subjects_list = [line.strip() for line in f if line.strip()]
            if not self._subjects_list:
                raise ValueError(f"Subject allowlist names no subjects: {subjects_list}")

        # (participant_id, session_id) pairs to exclude from selection.
        self._retired_sessions = load_retired_sessions(retired_sessions_tsv)
        self.overwrite = overwrite
        self.resume = resume
        self.pet_metadata_overrides = load_pet_metadata_overrides(pet_metadata_overrides)

        # Initialize components
        self.csv_loader = CSVLoader(
            clinical_data_dir,
            external_clinical_dir,
            imaging_data_dir=dataset_dir,
            pet_delivery=pet_delivery,
            pet_subjects=self._subjects_list,
            pet_tracer_accounting=pet_tracer_accounting,
        )
        self.scan_selector = ScanSelector(
            self.csv_loader,
            visit_match_mode=visit_match_mode,
            session_match_policy=session_match_policy,
            include_legacy_sessions=include_legacy_sessions,
            nearest_window_days=nearest_window_days,
            retired_sessions=self._retired_sessions,
        )
        self.path_finder = ADNIPathFinder(
            dataset_dir,
            extraction_root=self.bids_dir.parent / "_adni_zip_extract",
        )

        self.heuristic_path = None

    def convert(
        self,
        n_procs: int = 1,
        dry_run: bool = False,
    ) -> None:
        """
        Execute the full conversion pipeline.

        Args:
            n_procs: Number of parallel processes
            dry_run: If True, only show what would be done
        """
        logger.info("Starting ADNI to BIDS conversion")
        logger.info(f"  Dataset: {self.dataset_dir}")
        logger.info(f"  Clinical data: {self.clinical_data_dir}")
        logger.info(f"  Output: {self.bids_dir}")
        logger.info(f"  Modalities: {self.modalities}")
        logger.info(f"  Visit match mode: {self.visit_match_mode}")
        logger.info(f"  Session match policy: {self.session_match_policy}")
        logger.info(f"  Include legacy sessions: {self.include_legacy_sessions}")

        # Step 1: Load and validate metadata
        logger.info("Step 1: Validating metadata files")
        self.csv_loader.validate_required_files(self.modalities)

        # Step 2: Get subjects to process
        subjects = self._subjects_list or self.csv_loader.get_subjects()
        logger.info(f"Step 2: Processing {len(subjects)} subjects")

        # Step 3: Select scans based on QC
        logger.info("Step 3: Selecting scans based on QC criteria")
        all_scans = self.scan_selector.select_all_subjects(
            modalities=self.modalities,
            subjects_list=subjects,
        )
        logger.info(f"  Selected {len(all_scans)} scans")
        if not all_scans and not dry_run:
            raise RuntimeError("No scans selected; refusing to modify the BIDS tree")

        # Step 4: Locate DICOM paths
        logger.info("Step 4: Locating DICOM files")
        scans_with_paths = self._find_dicom_paths(all_scans)
        logger.info(f"  Found paths for {len(scans_with_paths)} scans")
        if len(scans_with_paths) != len(all_scans):
            found_ids = {id(scan) for scan in scans_with_paths}
            missing = [
                f"{scan.subject_id}:{scan.viscode}:{scan.modality}:{scan.image_id}"
                for scan in all_scans
                if id(scan) not in found_ids
            ]
            raise RuntimeError(
                f"DICOM paths unresolved for {len(missing)}/{len(all_scans)} selected scans: "
                + ", ".join(missing[:20])
            )

        if dry_run:
            self._print_dry_run_summary(scans_with_paths)
            return

        # Step 5: Create output directory
        self.bids_dir.mkdir(parents=True, exist_ok=True)

        if self.overwrite:
            self._clean_target_outputs(scans_with_paths)

        # Step 6: Run dcm2niix conversions
        logger.info("Step 5: Running dcm2niix conversions")
        converted_scans, exclusions = self._run_conversions(scans_with_paths, n_procs)

        metadata_records = self._collect_metadata(converted_scans)

        if metadata_records:
            cohort = (
                "mri"
                if any(scan.modality in {"T1", "DWI", "FLAIR"} for scan in converted_scans)
                else "pet"
            )
            write_metadata_parquet(
                metadata_records,
                self.bids_dir.parent / f"adni_{cohort}_metadata.parquet",
            )

        # Step 7: Post-process
        logger.info("Step 6: Post-processing BIDS outputs")
        self._post_process(converted_scans, exclusions)

        if self.pet_metadata_overrides is not None:
            self.pet_metadata_overrides.assert_all_consumed()

        logger.info("Conversion complete!")

    def _find_dicom_paths(self, scans: list[ScanInfo]) -> list[ScanInfo]:
        """Locate DICOM files for each selected scan."""
        found_scans = []

        for scan in tqdm(scans, desc="Finding DICOM paths"):
            if scan.dicom_zip_path is not None and scan.dicom_zip_member_dir is not None:
                path = self.path_finder.extract_zip_dicom_path(
                    scan.dicom_zip_path,
                    scan.dicom_zip_member_dir,
                )
            else:
                path = self.path_finder.find_dicom_path(
                    subject_id=scan.subject_id,
                    series_id=scan.series_id,
                    image_id=scan.image_id,
                    scan_date=scan.scan_date,
                    sequence_name=scan.sequence_name,
                )

            if path:
                scan.dicom_path = path
                found_scans.append(scan)
            else:
                logger.warning(
                    f"DICOM not found: {scan.subject_id} {scan.viscode} "
                    f"{scan.modality} (series={scan.series_id})"
                )

        return found_scans

    def _clean_target_outputs(self, scans: list[ScanInfo]) -> None:
        """Remove the modality output dirs this run will (re)write.

        Each ``sub-<x>/ses-<y>/<modality>`` dir produced by this run is cleared
        first so stale files from a previous selection don't survive alongside
        freshly written ones. Other modalities (for example ``anat/``) remain
        untouched. Sessions emptied by this clearing are left standing:
        conversion is about to rewrite most of them, and a session that stays
        empty is removed after
        a *successful* run by ``prune_bids_metadata_only_subjects.py``. Deleting
        them here would widen the window in which a failed conversion has thrown
        away more than it replaced. Whole-session retirements are handled
        separately by ``reconcile-adni``.

        A whole-cohort run additionally clears every existing directory for its
        requested modalities. MRI selection can drop an entire session just as
        a PET delivery switch can: cleaning selected targets alone leaves old
        images behind whenever no replacement is selected for that directory.
        That whole-tree sweep applies **only when this run converts the whole
        cohort**. A run narrowed by ``--subjects-tsv`` clears just its own
        targets: the BIDS workdir is ``cache: false``, so DVC holds no copy, and
        deleting images of a subject this run will not reconvert is
        unrecoverable. Adding one subject to a cohort must not destroy the rest.
        """
        if not scans:
            raise RuntimeError("No scans selected; refusing to clear the BIDS tree")
        targets = {
            self.bids_dir
            / f"sub-{scan.bids_subject}"
            / f"ses-{scan.bids_session}"
            / self._get_output_path(scan)
            for scan in scans
        }
        # An allowlist that resolved to no subjects is still a narrowed run:
        # never let it take the whole-tree branch.
        converts_whole_cohort = self._subjects_list is None
        if converts_whole_cohort:
            directories = set()
            for modality in self.modalities:
                if modality in {"T1", "FLAIR"}:
                    directories.add("anat")
                elif modality == "DWI":
                    directories.add("dwi")
                elif modality.startswith("PET"):
                    directories.add("pet")
            for directory in directories:
                targets.update(self.bids_dir.glob(f"sub-*/ses-*/{directory}"))
        removed = 0
        for target in sorted(targets):
            if target.is_dir():
                shutil.rmtree(target)
                removed += 1
        if removed:
            logger.info(f"  Overwrite: cleared {removed} existing output dir(s) before conversion")

    def _run_conversions(
        self, scans: list[ScanInfo], n_procs: int
    ) -> tuple[list[ScanInfo], list[tuple[ScanInfo, str, str]]]:
        """Run dcm2niix for each selected scan."""
        failures: list[str] = []
        converted: list[ScanInfo] = []
        exclusions: list[tuple[ScanInfo, str, str]] = []
        # Validate every existing MRI receipt before deleting or converting any
        # output. Legacy adoption and method changes must fail closed, outside
        # the per-scan exception handler (which removes failed output files).
        from .utils.mri_resume import MRIReceipts, MRISources, method_fingerprint

        mri_scans = [s for s in scans if s.modality in {"T1", "DWI", "FLAIR"}]
        receipts = MRIReceipts(
            self.bids_dir, method_fingerprint(),
            next(
                (
                    p
                    for p in (
                        Path.cwd() / "config/method-equivalences/adni-mri.yaml",
                        Path(__file__).absolute().parents[4] / "config/method-equivalences/adni-mri.yaml",
                    )
                    if p.is_file()
                ),
                None,
            ),
        ) if self.resume and mri_scans else None
        prepared = {}
        if receipts is not None:
            with MRISources() as sources:
                for scan in mri_scans:
                    base = self._scan_output_base(scan)
                    source = sources.fingerprint(scan)
                    prepared[id(scan)] = (base, source, receipts.reusable(scan, base, source))
            if self._subjects_list is None:
                self._prune_unselected_mri(mri_scans, receipts)

        for scan in tqdm(scans, desc="Converting"):
            mri = prepared.get(id(scan))
            if mri is not None and mri[2]:
                converted.append(scan)
                continue
            if mri is not None:
                receipts.begin(mri[0], mri[1])
                self._remove_failed_scan_outputs(scan)
            try:
                if mri is None and self.resume and self._has_complete_output(scan):
                    converted.append(scan)
                    continue
                self._convert_scan(scan)
                if mri is not None:
                    receipts.save(scan, mri[0], mri[1])
                converted.append(scan)
            except Exception as exc:
                self._remove_failed_scan_outputs(scan)
                if mri is not None:
                    receipts.invalidate(mri[0])
                exclusion_reason = self._conversion_exclusion_reason(exc, scan)
                if exclusion_reason is not None:
                    logger.warning(
                        "Excluding %s %s %s: %s",
                        scan.subject_id,
                        scan.viscode,
                        scan.modality,
                        exclusion_reason,
                    )
                    exclusions.append((scan, exclusion_reason, str(exc)))
                    continue
                logger.exception(
                    "Conversion failed for %s %s %s",
                    scan.subject_id,
                    scan.viscode,
                    scan.modality,
                )
                failures.append(f"{scan.subject_id}:{scan.viscode}:{scan.modality}:{exc}")
        if failures:
            raise RuntimeError(
                f"{len(failures)}/{len(scans)} selected ADNI scans failed: "
                + "; ".join(failures[:20])
            )
        if not converted:
            raise RuntimeError("No selected ADNI scans produced valid BIDS outputs")
        return converted, exclusions

    def _scan_output_base(self, scan: ScanInfo) -> Path:
        return (
            self.bids_dir / f"sub-{scan.bids_subject}" / f"ses-{scan.bids_session}"
            / self._get_output_path(scan)
            / f"sub-{scan.bids_subject}_ses-{scan.bids_session}{self._get_output_filename(scan)}"
        )

    def _prune_unselected_mri(self, scans: list[ScanInfo], receipts) -> None:
        """Remove only converter-owned MRI stems no longer selected, not other modalities."""
        from pathlib import PurePosixPath

        selected = {self._scan_output_base(scan) for scan in scans}
        suffixes = {
            suffix for modality, suffix in (("T1", "_T1w"), ("DWI", "_dwi"), ("FLAIR", "_FLAIR"))
            if modality in self.modalities
        }
        stale = []
        for table in self.bids_dir.glob("sub-*/ses-*/*_scans.tsv"):
            with table.open(newline="") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    relative = PurePosixPath(row["filename"])
                    if relative.is_absolute() or ".." in relative.parts:
                        raise RuntimeError(f"Unsafe scans.tsv path: {table}: {relative}")
                    name = relative.name
                    extension = ".nii.gz" if name.endswith(".nii.gz") else ".nii"
                    if not name.endswith(extension):
                        continue
                    base = table.parent / str(relative)[:-len(extension)]
                    if any(base.name.endswith(suffix) for suffix in suffixes) and base not in selected:
                        stale.append(base)
        for base in stale:
            receipts.invalidate(base)
            for extension in (".nii", ".nii.gz", ".json", ".bval", ".bvec"):
                base.with_suffix(extension).unlink(missing_ok=True)

    def _has_complete_output(self, scan: ScanInfo) -> bool:
        """Return whether a prior conversion left a complete BIDS scan output."""
        output_dir = (
            self.bids_dir
            / f"sub-{scan.bids_subject}"
            / f"ses-{scan.bids_session}"
            / self._get_output_path(scan)
        )
        filename = (
            f"sub-{scan.bids_subject}_ses-{scan.bids_session}"
            f"{self._get_output_filename(scan)}"
        )
        base = output_dir / filename
        if not (base.with_suffix(".nii").is_file() or base.with_suffix(".nii.gz").is_file()):
            return False
        if scan.modality == "DWI":
            if not (base.with_suffix(".bvec").is_file() and base.with_suffix(".bval").is_file()):
                return False
            image = base.with_suffix(".nii.gz") if base.with_suffix(".nii.gz").is_file() else base.with_suffix(".nii")
            result = validate_dwi_files(image)
            if not result["eligible"]:
                raise DWIGradientError(result)
            return True
        return True

    @staticmethod
    def _conversion_exclusion_reason(exc: Exception, scan: ScanInfo) -> str | None:
        """Classify expected, auditable conversion exclusions."""
        pet_reason = ADNIConverter._pet_metadata_exclusion_reason(exc, scan)
        if pet_reason is not None:
            return pet_reason
        if scan.modality != "DWI":
            return None
        if isinstance(exc, DWIGradientError):
            return exc.reason
        if str(exc) == "dcm2niix produced no NIfTI":
            return "dwi_missing_nifti"
        if str(exc) == "DWI output is missing bvec/bval":
            return "dwi_missing_gradients"
        return None

    @staticmethod
    def _pet_metadata_exclusion_reason(exc: Exception, scan: ScanInfo) -> str | None:
        """Classify fail-closed PET metadata rejections for an auditable exclusion."""
        if not (scan.modality.startswith("PET") and isinstance(exc, PetMetadataError)):
            return None
        _, marker, missing_text = str(exc).partition("lacks required PET-BIDS metadata: ")
        if marker:
            missing = {field.strip() for field in missing_text.split(",") if field.strip()}
            if missing and missing <= {"ReconFilterType", "ReconFilterSize"}:
                return "unresolved_reconstruction_filter"
            return "incomplete_pet_bids_metadata"
        if "does not match NIfTI frame count" in str(exc):
            return "inconsistent_pet_frame_timing"
        if "DICOM reports radiopharmaceutical" in str(exc):
            return "contradictory_pet_tracer"
        return "unresolved_pet_metadata"

    def _remove_failed_scan_outputs(self, scan: ScanInfo) -> None:
        """Remove files dcm2niix wrote for one scan that failed metadata checks."""
        output_dir = (
            self.bids_dir
            / f"sub-{scan.bids_subject}"
            / f"ses-{scan.bids_session}"
            / self._get_output_path(scan)
        )
        output_filename = (
            f"sub-{scan.bids_subject}_ses-{scan.bids_session}"
            f"{self._get_output_filename(scan)}"
        )
        for path in output_dir.glob(f"{output_filename}*"):
            if path.is_file() or path.is_symlink():
                path.unlink()
        session_dir = output_dir.parent
        scans_tsv = session_dir / f"sub-{scan.bids_subject}_ses-{scan.bids_session}_scans.tsv"
        if scans_tsv.is_file() and not any(
            path.is_file() for path in session_dir.rglob("*") if path != scans_tsv
        ):
            scans_tsv.unlink()
        for directory in (output_dir, output_dir.parent, output_dir.parent.parent):
            try:
                directory.rmdir()
            except OSError:
                break

    def _convert_scan(self, scan: ScanInfo) -> None:
        if scan.dicom_path is None:
            raise RuntimeError("selected scan has no DICOM path")

        output_dir = (
            self.bids_dir
            / f"sub-{scan.bids_subject}"
            / f"ses-{scan.bids_session}"
            / self._get_output_path(scan)
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        output_filename = (
            f"sub-{scan.bids_subject}_ses-{scan.bids_session}"
            f"{self._get_output_filename(scan)}"
        )

        dicom_dir = isolate_dicoms(scan.dicom_path, scan.image_id, self.bids_dir)
        should_center = self._should_be_centered(scan)
        write_json = self._write_json_sidecar(scan)

        success = run_dcm2niix(
            input_dir=dicom_dir,
            output_dir=output_dir,
            output_fmt=output_filename,
            compress=not should_center,
            bids_sidecar=write_json,
        )
        cleanup_dcm2niix_outputs(output_dir, output_filename)

        file_base = output_dir / output_filename
        nifti_path = file_base.with_suffix(".nii")
        nifti_gz_path = file_base.with_suffix(".nii.gz")

        if not success:
            if nifti_path.exists() or nifti_gz_path.exists():
                logger.warning(
                    "dcm2niix returned non-zero for %s %s %s; using generated NIfTI output",
                    scan.subject_id,
                    scan.viscode,
                    scan.modality,
                )
            else:
                cleanup_tmp_dicom_folder(self.bids_dir, scan.image_id)
                raise RuntimeError("dcm2niix produced no NIfTI")

        if scan.modality == "DWI":
            if not (file_base.with_suffix(".bvec").is_file() and file_base.with_suffix(".bval").is_file()):
                logger.warning(
                    f"Missing bvec/bval for {scan.subject_id} {scan.viscode}"
                )
                cleanup_tmp_dicom_folder(self.bids_dir, scan.image_id)
                raise RuntimeError("DWI output is missing bvec/bval")
            image = nifti_path if nifti_path.is_file() else nifti_gz_path
            result = validate_dwi_files(image)
            if not result["eligible"]:
                cleanup_tmp_dicom_folder(self.bids_dir, scan.image_id)
                raise DWIGradientError(result)

        if should_center:
            input_path = nifti_path if nifti_path.exists() else nifti_gz_path
            if input_path.exists():
                center_nifti_origin(input_path, nifti_gz_path)
                if nifti_path.exists():
                    nifti_path.unlink()
            else:
                cleanup_tmp_dicom_folder(self.bids_dir, scan.image_id)
                raise RuntimeError("converted NIfTI is missing")
        else:
            if not nifti_gz_path.exists() and nifti_path.exists():
                nifti_path.rename(nifti_gz_path)

        if scan.modality.startswith("PET"):
            final_nifti = nifti_gz_path if nifti_gz_path.exists() else nifti_path
            source_metadata = (
                self.csv_loader.get_fdg_pet_acquisition_metadata(
                    scan.subject_id,
                    scan.viscode,
                    scan.scan_date,
                )
                if scan.modality == "PET_FDG"
                else {}
            )
            if scan.tracer_accounting_status == "evidence_override_fdg":
                source_metadata = {
                    **source_metadata,
                    "TracerName": "FDG",
                    "TracerRadionuclide": "F18",
                    "ADNIPETTracerIdentitySource": "preprocessed Series-ID evidence",
                    "ADNIPETTracerEvidenceZIP": scan.tracer_evidence_zip,
                    "ADNIPETTracerEvidenceMember": scan.tracer_evidence_member,
                    "ADNIPETTracerEvidenceProcessingStage": scan.tracer_evidence_stage,
                }
            governed_metadata = (
                self.pet_metadata_overrides.for_sidecar(
                    file_base.with_suffix(".json"), self.bids_dir
                )
                if self.pet_metadata_overrides is not None
                else {}
            )
            try:
                finalize_pet_sidecar(
                    file_base.with_suffix(".json"),
                    final_nifti,
                    dicom_dir,
                    scan.modality,
                    {**source_metadata, **governed_metadata},
                    adni_fdg_protocol_filters=scan.modality == "PET_FDG",
                )
            finally:
                cleanup_tmp_dicom_folder(self.bids_dir, scan.image_id)
            return

        cleanup_tmp_dicom_folder(self.bids_dir, scan.image_id)

    def _get_output_path(self, scan: ScanInfo) -> str:
        if scan.modality == "T1":
            return "anat"
        if scan.modality == "FLAIR":
            return "anat"
        if scan.modality == "DWI":
            return "dwi"
        if scan.modality.startswith("PET"):
            return "pet"
        raise ValueError(f"Unsupported modality: {scan.modality}")

    def _get_output_filename(self, scan: ScanInfo) -> str:
        if scan.modality == "T1":
            return "_T1w"
        if scan.modality == "FLAIR":
            return "_FLAIR"
        if scan.modality == "DWI":
            return "_dwi"
        if scan.modality.startswith("PET"):
            tracer = "18FFDG" if scan.tracer in (None, "FDG") else scan.tracer
            # ADNI's sequence labels describe distributed image products, but
            # do not provide the numeric reconstruction parameters required by
            # the BIDS ``rec`` entity. Preserve the description in source
            # metadata and avoid asserting an unverifiable reconstruction.
            return f"_trc-{tracer}_pet"
        raise ValueError(f"Unsupported modality: {scan.modality}")

    def _should_be_centered(self, scan: ScanInfo) -> bool:
        if scan.modality == "T1":
            return True
        if scan.modality == "FLAIR":
            return True
        if scan.modality == "DWI":
            return False
        if scan.modality.startswith("PET"):
            return True
        return False

    def _write_json_sidecar(self, scan: ScanInfo) -> bool:
        # Include T1 alongside DWI, FLAIR, and PET so dcm2niix writes the
        # BIDS-recommended anat JSON sidecar (MagneticFieldStrength, EchoTime,
        # FlipAngle, ScanningSequence) instead of skipping it with -b n.
        if scan.modality in {"T1", "DWI", "FLAIR"} or scan.modality.startswith("PET"):
            return True
        return False

    def _post_process(
        self,
        scans: list[ScanInfo],
        exclusions: list[tuple[ScanInfo, str, str]],
    ) -> None:
        """Generate BIDS metadata files."""
        from .postprocessing.participants import ParticipantsGenerator
        from .postprocessing.sessions import SessionsGenerator
        from .utils.bids_utils import create_dataset_description, create_readme

        # Get unique subjects
        subjects = list({scan.bids_subject for scan in scans})

        # Generate participants.tsv
        ParticipantsGenerator().generate(
            self.bids_dir,
            self.csv_loader.get_dxsum(),
            self.csv_loader.get_ptdemog(),
            self.csv_loader.get_apoeres(),
            subjects,
        )

        # Generate sessions.tsv for each subject
        sessions_gen = SessionsGenerator()
        for subject in subjects:
            subject_dir = self.bids_dir / f"sub-{subject}"
            if subject_dir.exists():
                from .metadata.subject_mapper import SubjectMapper
                ptid = SubjectMapper.bids_to_ptid(subject)
                sessions_gen.generate_for_subject(
                    subject_dir,
                    self.csv_loader.get_dxsum(),
                    self.csv_loader.get_mmse(),
                    self.csv_loader.get_cdr(),
                    ptid,
                )

        self._write_conversion_info(scans)
        self._write_exclusions(exclusions)
        self._write_scans_tsv(scans)
        write_scans_json(self.bids_dir)
        create_dataset_description(self.bids_dir)
        create_readme(self.bids_dir)

    def _write_exclusions(self, exclusions: list[tuple[ScanInfo, str, str]]) -> None:
        # Whole-cohort runs replace the record even when every scan succeeds:
        # an old failure must not survive as evidence against a restored image.
        if not exclusions and self._subjects_list is not None:
            return
        path = self.bids_dir.parent / "conversion_info" / "v0" / "exclusions.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "Subject_ID",
                    "VISCODE",
                    "BIDS_Session",
                    "Series_ID",
                    "Image_ID",
                    "Modality",
                    "Reason",
                    "Detail",
                ],
                delimiter="\t",
            )
            writer.writeheader()
            for scan, reason, detail in exclusions:
                writer.writerow(
                    {
                        "Subject_ID": scan.subject_id,
                        "VISCODE": scan.viscode,
                        "BIDS_Session": scan.bids_session,
                        "Series_ID": scan.series_id,
                        "Image_ID": scan.image_id,
                        "Modality": scan.modality,
                        "Reason": reason,
                        "Detail": detail,
                    }
                )

    def _collect_metadata(self, scans: list[ScanInfo]) -> list[DicomMetadata]:
        records: list[DicomMetadata] = []
        for scan in scans:
            if scan.dicom_path is None:
                continue
            record = extract_dicom_metadata(
                cohort="adni",
                site=scan.subject_id.split("_")[0] if scan.subject_id else None,
                subject_id=scan.subject_id,
                session_id=scan.viscode,
                dicom_dir=scan.dicom_path,
                selection_status=f"modality:{scan.modality}",
            )
            if record:
                records.append(record)
        return records

    def _write_conversion_info(self, scans: list[ScanInfo]) -> None:
        conversion_dir = self.bids_dir.parent / "conversion_info" / "v0"
        conversion_dir.mkdir(parents=True, exist_ok=True)

        grouped: dict[str, list[ScanInfo]] = defaultdict(list)
        for scan in scans:
            grouped[self._conversion_key(scan)].append(scan)

        for key, scan_list in grouped.items():
            tsv_path = conversion_dir / f"{key}_paths.tsv"
            with tsv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "Subject_ID",
                        "VISCODE",
                        "BIDS_Session",
                        "Series_ID",
                        "Image_ID",
                        "Field_Strength",
                        "Selection_Tier",
                        "Match_Strategy",
                        "Match_Window",
                        "Match_Delta_Days",
                        "Month_Assignment_Confidence",
                        "Assignment_Reason",
                        "Sequence",
                        "Processing_Level",
                        "Path",
                    ],
                    delimiter="\t",
                )
                writer.writeheader()
                for scan in scan_list:
                    writer.writerow(
                        {
                            "Subject_ID": scan.subject_id,
                            "VISCODE": scan.viscode,
                            "BIDS_Session": scan.bids_session,
                            "Series_ID": scan.series_id,
                            "Image_ID": scan.image_id,
                            "Field_Strength": scan.field_strength or "",
                            "Selection_Tier": scan.selection_tier or "",
                            "Match_Strategy": scan.match_strategy or "",
                            "Match_Window": scan.match_window or "",
                            "Match_Delta_Days": scan.match_delta_days or "",
                            "Month_Assignment_Confidence": scan.month_assignment_confidence or "",
                            "Assignment_Reason": scan.assignment_reason or "",
                            "Sequence": scan.sequence_name,
                            "Processing_Level": scan.processing_level,
                            "Path": str(scan.dicom_path) if scan.dicom_path else "",
                        }
                    )

    def _conversion_key(self, scan: ScanInfo) -> str:
        if scan.modality == "T1":
            return "t1"
        if scan.modality == "FLAIR":
            return "flair"
        if scan.modality == "DWI":
            return "dwi"
        if scan.modality.startswith("PET"):
            return "18FFDG_pet"
        return scan.modality.lower()

    SCANS_TSV_FIELDS = (
        "filename",
        "scan_id",
        "mri_field",
        "selection_tier",
        "sequence_name",
        "processing_level",
    )

    def _existing_scans_rows(self, scans_tsv: Path) -> dict[str, dict[str, str]]:
        """Return the current ``scans.tsv`` rows keyed by filename."""
        if not scans_tsv.is_file():
            return {}
        with scans_tsv.open(newline="") as handle:
            return {
                row["filename"]: row
                for row in csv.DictReader(handle, delimiter="\t")
                if row.get("filename")
            }

    def _write_scans_tsv(self, scans: list[ScanInfo]) -> None:
        """Rewrite every session's ``scans.tsv`` from the files on disk.

        The tree accumulates across runs, so most sessions on disk were written
        by an earlier run and are absent from this run's selection. Their
        provenance is carried over from the existing ``scans.tsv`` rather than
        blanked: a run that converts a subset must not erase the scan_id,
        field strength, selection tier or sequence of every session it did not
        touch.
        """
        scan_lookup: dict[tuple[str, str, str], ScanInfo] = {}
        for scan in scans:
            scan_lookup[(scan.bids_subject, scan.bids_session, scan.modality)] = scan

        for subject_dir in self.bids_dir.glob("sub-*"):
            if not subject_dir.is_dir():
                continue
            bids_subject = subject_dir.name.replace("sub-", "")
            for session_dir in subject_dir.glob("ses-*"):
                if not session_dir.is_dir():
                    continue
                bids_session = session_dir.name.replace("ses-", "")
                scans_tsv = session_dir / f"{subject_dir.name}_{session_dir.name}_scans.tsv"
                previous = self._existing_scans_rows(scans_tsv)
                with scans_tsv.open("w", newline="") as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=list(self.SCANS_TSV_FIELDS),
                        delimiter="\t",
                    )
                    writer.writeheader()
                    for modality_dir in sorted(session_dir.iterdir()):
                        if not modality_dir.is_dir():
                            continue
                        for file_path in sorted(modality_dir.iterdir()):
                            if not file_path.is_file():
                                continue
                            filename = f"{modality_dir.name}/{file_path.name}"
                            scan_modality = self._modality_from_filename(file_path.name)
                            scan_info = scan_lookup.get(
                                (bids_subject, bids_session, scan_modality)
                            )
                            if scan_info is not None:
                                writer.writerow(
                                    {
                                        "filename": filename,
                                        "scan_id": _na(scan_info.image_id),
                                        "mri_field": _na(scan_info.field_strength),
                                        "selection_tier": _na(scan_info.selection_tier),
                                        "sequence_name": _na(scan_info.sequence_name),
                                        "processing_level": _na(scan_info.processing_level),
                                    }
                                )
                                continue
                            # Written by an earlier run: keep what it recorded.
                            carried = previous.get(filename, {})
                            writer.writerow(
                                {
                                    field: _na(carried.get(field))
                                    for field in self.SCANS_TSV_FIELDS
                                }
                                | {"filename": filename}
                            )

    def _modality_from_filename(self, filename: str) -> str:
        if filename.endswith("_T1w.nii.gz"):
            return "T1"
        if filename.endswith("_FLAIR.nii.gz"):
            return "FLAIR"
        if filename.endswith("_dwi.nii.gz"):
            return "DWI"
        if filename.endswith("_pet.nii.gz"):
            return "PET_FDG"
        return "UNKNOWN"

    def _print_dry_run_summary(self, scans: list[ScanInfo]) -> None:
        """Print summary of what would be converted in dry run mode."""
        print("\n=== DRY RUN SUMMARY ===\n")

        # Group by modality
        by_modality: dict[str, int] = defaultdict(int)
        by_subject: dict[str, int] = defaultdict(int)

        for scan in scans:
            by_modality[scan.modality] += 1
            by_subject[scan.subject_id] += 1

        print("Scans by modality:")
        for modality, count in sorted(by_modality.items()):
            print(f"  {modality}: {count}")

        print(f"\nTotal subjects: {len(by_subject)}")
        print(f"Total scans: {len(scans)}")

        print("\nSample conversions:")
        for scan in scans[:5]:
            print(
                f"  {scan.subject_id} {scan.viscode} {scan.modality} "
                f"-> sub-{scan.bids_subject}/ses-{scan.bids_session}"
            )
        if len(scans) > 5:
            print(f"  ... and {len(scans) - 5} more")
