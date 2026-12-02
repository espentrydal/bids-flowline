"""Load and validate ADNI CSV metadata files."""

from collections.abc import Sequence
from fnmatch import fnmatchcase
import logging
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl  # type: ignore[import-not-found]

from dicom2bids_utils.clinical_sources import load_sources, source_manifest

from .mri_image_index import build_mri_image_index
from .visit_mapper import VisitMapper

logger = logging.getLogger(__name__)


class CSVLoader:
    """Load and cache ADNI metadata CSV files.

    Note: this loader does **not** filter clinical rows by ADNI phase. Phase
    selection is a cohort-selection concern and is applied downstream in the
    manifest/cohort build (``preprocessing.shared.adapters`` →
    ``load_dxsum(phases=...)``), not during DICOM→BIDS conversion. The
    converter loads every phase faithfully.
    """

    # Required CSV files and their glob patterns
    REQUIRED_FILES: dict[str, str] = {
        "dxsum": "DXSUM*.csv",
        "ptdemog": "PTDEMOG*.csv",
        "mrilist": "MRILIST*.csv",
    }

    # Required files whose necessity depends on the requested modalities. MRILIST
    # is read only for FLAIR/DWI scan selection (T1 uses MPRAGEMETA, PET uses the
    # PET image index), so PET-only or T1-only runs do not need it. Keys absent
    # from this map (dxsum, ptdemog) are always required.
    MODALITY_GATED_REQUIRED: dict[str, frozenset[str]] = {
        "mrilist": frozenset({"FLAIR", "DWI"}),
    }

    # Optional CSV files
    OPTIONAL_FILES: dict[str, str] = {
        "adnimerge": "ADNIMERGE*.csv",
        "apoeres": "APOERES*.csv",
        "mmse": "MMSE*.csv",
        "cdr": "CDR*.csv",
        "dtilist": "DTILIST*.csv",
        "mprage_meta": "MPRAGEMETA*.csv",
        "mri_quality": "MRIQUALITY*.csv",
        "mri_qc": "MAYOADIRL_MRI_IMAGEQC*.csv",
        "mri_imageqc": "MRIQC*.csv",
        "mri_qc_adni3": "MAYOADIRL_MRI_QUALITY_ADNI3*.csv",
        "pet_qc": "PETQC*.csv",
        "petc3": "PETC3*.csv",
        "av45_qc": "AV45QC*.csv",
        "fbb_qc": "FBBQC*.csv",
        "tau_qc": "TAUQC*.csv",
        "amy_meta": "AMYMETA*.csv",
        "amy_qc": "AMYQC*.csv",
        "apoe": "APOERES*.csv",
        "registry": "REGISTRY*.csv",
        "petmeta_adni1": "PETMETA_ADNI1*.csv",
        "petmeta_adnigo2": "PETMETA_ADNIGO2*.csv",
        "petmeta3": "PETMETA3*.csv",
    }

    def __init__(
        self,
        clinical_data_dir: Path,
        external_clinical_dir: Path | None = None,
        imaging_data_dir: Path | None = None,
        pet_delivery=None,
        pet_subjects: list[str] | None = None,
        pet_tracer_accounting: Path | None = None,
    ):
        """
        Initialize CSV loader.

        Args:
            clinical_data_dir: Path to directory containing ADNI CSV files
        """
        self.clinical_data_dir = Path(clinical_data_dir)
        self.external_clinical_dir = (
            Path(external_clinical_dir) if external_clinical_dir else None
        )
        self.imaging_data_dir = Path(imaging_data_dir) if imaging_data_dir else None
        self.pet_delivery = pet_delivery
        self.pet_subjects = set(pet_subjects) if pet_subjects is not None else None
        self.pet_tracer_accounting = (
            Path(pet_tracer_accounting) if pet_tracer_accounting is not None else None
        )
        self._cache: dict[str, pl.DataFrame] = {}
        # Patterns already looked up and not found. A missing optional file is a
        # fact about the delivery, not about the call, so it is resolved once:
        # without this the scan selector re-globs the clinical dir for every
        # subject and re-logs the same miss thousands of times.
        self._missing: set[str] = set()

        if not self.clinical_data_dir.exists():
            raise FileNotFoundError(f"Clinical data directory not found: {clinical_data_dir}")
        if self.external_clinical_dir and not self.external_clinical_dir.exists():
            raise FileNotFoundError(
                f"External clinical data directory not found: {self.external_clinical_dir}"
            )

    def _find_file(self, pattern: str) -> Path | None:
        """Match only explicitly selected inputs, never directory contents or mtimes."""
        if not hasattr(self, "_selected_sources"):
            roots = [self.clinical_data_dir]
            if self.external_clinical_dir:
                roots.append(self.external_clinical_dir)
            self._selected_sources = [path for root in roots
                                      for path in load_sources(source_manifest(root, "adni"), root).values()]
        matches = [path for path in self._selected_sources if fnmatchcase(path.name, pattern)]
        if len(matches) > 1:
            raise ValueError("Ambiguous explicitly selected ADNI clinical sources")
        return matches[0] if matches else None

    def _load_csv(self, name: str, pattern: str, required: bool = True) -> pl.DataFrame | None:
        """Load a CSV file into a polars DataFrame."""
        if name in self._cache:
            return self._cache[name]

        if name in self._missing:
            # Already resolved as absent. A later required=True caller must still
            # fail loudly (get_mri_list relies on this), but optional callers get
            # None without another directory scan or another log line.
            if required:
                raise FileNotFoundError(
                    f"Required file matching '{pattern}' not found in {self.clinical_data_dir}"
                )
            return None

        file_path = self._find_file(pattern)
        if file_path is None:
            self._missing.add(name)
            if required:
                raise FileNotFoundError(
                    f"Required file matching '{pattern}' not found in {self.clinical_data_dir}"
                )
            logger.debug(f"Optional file matching '{pattern}' not found")
            return None

        logger.info(f"Loading {file_path.name}")
        df = pl.read_csv(file_path, infer_schema_length=10000)
        self._cache[name] = df
        return df

    def validate_required_files(self, modalities: Sequence[str] | None = None) -> None:
        """Validate that required CSV files exist.

        DXSUM and PTDEMOG are always required. Modality-gated files (see
        ``MODALITY_GATED_REQUIRED``) are required only when a requested modality
        actually reads them. Passing ``modalities=None`` keeps the strict,
        all-modalities behaviour where every required file must be present.
        """
        missing = []
        for name, pattern in self.REQUIRED_FILES.items():
            # MRILIST is reconstructed from the raw ZIP member paths (see
            # get_mri_image_index) when a raw imaging root is available, exactly
            # as PET_META_LIST is for PET — current ADNI exports ship no MRILIST.
            if name == "mrilist" and self.imaging_data_dir is not None:
                continue
            gate = self.MODALITY_GATED_REQUIRED.get(name)
            if gate is not None and modalities is not None and not gate.intersection(modalities):
                continue
            if self._find_file(pattern) is None:
                missing.append(pattern)

        if missing:
            raise FileNotFoundError(
                f"Missing required CSV files in {self.clinical_data_dir}: {missing}"
            )

        self.report_substituted_sources()

    # Optional tables this delivery may not ship, and what stands in for each.
    # Current ADNI/IDA exports (e.g. the 2026 study-data package) renamed or
    # dropped the Clinica-era files, so absence is normal and is reported once
    # rather than rediscovered per subject.
    SUBSTITUTED_SOURCES: dict[str, tuple[str, str]] = {
        "mprage_meta": ("MPRAGEMETA*.csv", "ZIP-derived MRI image index (T1 rows)"),
        "mrilist": ("MRILIST*.csv", "ZIP-derived MRI image index (non-T1 rows)"),
        "mri_qc": ("MAYOADIRL_MRI_IMAGEQC*.csv", "MRIQC*.csv / MAYOADIRL_MRI_QUALITY_ADNI3*.csv"),
    }

    def report_substituted_sources(self) -> None:
        """State once, up front, which optional tables are absent and what covers them.

        Called from ``validate_required_files`` so the summary lands with the
        other startup checks instead of surfacing as repeated per-subject debug
        lines during scan selection.
        """
        for name, (pattern, substitute) in self.SUBSTITUTED_SOURCES.items():
            if name in self._cache or self._find_file(pattern) is not None:
                continue
            self._missing.add(name)
            logger.info("%s not in %s; using %s", pattern, self.clinical_data_dir, substitute)

    def get_dxsum(self) -> pl.DataFrame:
        """Load DXSUM CSV with diagnosis data (all phases; phase selection is cohort-side)."""
        df = self._load_csv("dxsum", self.REQUIRED_FILES["dxsum"])
        assert df is not None
        return df

    def get_ptdemog(self) -> pl.DataFrame:
        """Load PTDEMOG CSV with demographics (all phases)."""
        df = self._load_csv("ptdemog", self.REQUIRED_FILES["ptdemog"])
        assert df is not None
        return df

    def get_apoeres(self) -> pl.DataFrame | None:
        """Load APOERES CSV with APOE genotype data (all phases)."""
        return self._load_csv("apoeres", self.OPTIONAL_FILES["apoeres"], required=False)

    def get_mmse(self) -> pl.DataFrame | None:
        """Load MMSE CSV with MMSE scores (all phases)."""
        return self._load_csv("mmse", self.OPTIONAL_FILES["mmse"], required=False)

    def get_cdr(self) -> pl.DataFrame | None:
        """Load CDR CSV with CDR scores (all phases)."""
        return self._load_csv("cdr", self.OPTIONAL_FILES["cdr"], required=False)

    def get_fdg_pet_acquisition_metadata(
        self,
        subject_id: str,
        viscode: str,
        scan_date,
    ) -> dict[str, object]:
        """Return source-backed PET-BIDS facts from ADNI acquisition tables."""
        table_specs = (
            ("petmeta_adni1", "PETMETA_ADNI1", "EXAMDATE"),
            ("petmeta_adnigo2", "PETMETA_ADNIGO2", "EXAMDATE"),
            ("petmeta3", "PETMETA3", "SCANDATE"),
        )
        for key, source_name, date_col in table_specs:
            df = self._load_csv(key, self.OPTIONAL_FILES[key], required=False)
            if df is None or df.is_empty() or "PTID" not in df.columns:
                continue
            rows = df.filter(pl.col("PTID") == subject_id)
            visit_col = "VISCODE2" if "VISCODE2" in rows.columns else "VISCODE"
            if visit_col in rows.columns:
                rows = rows.filter(
                    pl.col(visit_col).cast(pl.Utf8, strict=False).str.to_lowercase()
                    == viscode.lower()
                )
            if rows.is_empty():
                continue
            if scan_date is not None and date_col in rows.columns and rows.height > 1:
                exact = rows.filter(
                    pl.col(date_col).cast(pl.Utf8, strict=False) == scan_date.isoformat()
                )
                if not exact.is_empty():
                    rows = exact
            if rows.height != 1:
                logger.warning(
                    "Ambiguous %s acquisition metadata for %s %s: %d rows",
                    source_name,
                    subject_id,
                    viscode,
                    rows.height,
                )
                return {}
            return self._fdg_pet_row_to_bids(rows.row(0, named=True), source_name)
        return {}

    @staticmethod
    def _fdg_pet_row_to_bids(row: dict, source_name: str) -> dict[str, object]:
        metadata: dict[str, object] = {
            "ADNIPETAcquisitionMetadataSource": source_name,
        }

        dose = CSVLoader._positive_number(row.get("PMFDGDOS", row.get("FDGDOS")))
        if dose is not None:
            metadata["InjectedRadioactivity"] = round(dose * 37.0, 6)
            metadata["InjectedRadioactivityUnits"] = "MBq"

        injection = CSVLoader._clock_time(row.get("PMINJTIME", row.get("INJTIME")))
        scan = CSVLoader._clock_time(row.get("PMSCTIME", row.get("SCANTIME")))
        if injection is not None and scan is not None:
            if scan < injection:
                scan += timedelta(days=1)
            metadata["TimeZero"] = scan.strftime("%H:%M:%S")
            metadata["ScanStart"] = 0.0
            metadata["InjectionStart"] = (injection - scan).total_seconds()

        frame_code = CSVLoader._positive_int(row.get("PMFRAME"))
        frame_layouts = {
            "PETMETA_ADNI1": {1: (6, 300), 2: (1, 1800)},
            "PETMETA_ADNIGO2": {1: (6, 300), 3: (2, 900), 4: (1, 1800)},
        }
        layout = frame_layouts.get(source_name, {}).get(frame_code)
        if layout is not None:
            count, duration = layout
            metadata["FrameTimesStart"] = [duration * index for index in range(count)]
            metadata["FrameDuration"] = [duration] * count
            metadata["AcquisitionMode"] = "dynamic" if count > 1 else "static"

        parameters: list[tuple[str, int]] = []
        subsets = CSVLoader._positive_int(row.get("PMSUBSET"))
        iterations = CSVLoader._positive_int(row.get("PMITERAT"))
        if subsets not in (None, 98, 99):
            parameters.append(("subsets", subsets))
        if iterations not in (None, 98, 99):
            parameters.append(("iterations", iterations))
        if parameters:
            metadata["ReconMethodParameterLabels"] = [item[0] for item in parameters]
            metadata["ReconMethodParameterUnits"] = ["none"] * len(parameters)
            metadata["ReconMethodParameterValues"] = [item[1] for item in parameters]
        else:
            metadata["ReconMethodParameterLabels"] = ["none"]

        # ADNI PETMETA's PMSMOOTH checkbox explicitly records that no
        # post-reconstruction smoothing was performed. It is evidence for the
        # PET-BIDS filter fields, unlike a blank/-4 value, which remains unknown.
        if CSVLoader._positive_int(row.get("PMSMOOTH")) == 1:
            metadata["ReconFilterType"] = "none"
            metadata["ReconFilterSize"] = 0
            metadata["ADNIPETReconFilterMetadataSource"] = f"{source_name}.PMSMOOTH=1"

        return metadata

    @staticmethod
    def _positive_number(value) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if number >= 0 else None

    @staticmethod
    def _positive_int(value) -> int | None:
        number = CSVLoader._positive_number(value)
        return int(number) if number is not None else None

    @staticmethod
    def _clock_time(value) -> datetime | None:
        text = str(value or "").strip()
        if not text or text.startswith("-"):
            return None
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
        return None

    def get_mri_image_index(self) -> pl.DataFrame | None:
        """Return the T1/DWI scan list, derived from the raw IDA ZIP tree.

        ADNI/IDA exports here ship no Clinica-style ``MRILIST.csv`` /
        ``MPRAGEMETA.csv``, so the MRI scan list is reconstructed from the raw
        ZIP member paths via ``build_mri_image_index`` (see ``imaging_data_dir``),
        optionally joined with the ``MRIQC`` per-image QC table for field
        strength and series type. Mirrors ``get_pet_meta``.

        Scanning every ZIP central directory is slow, so a prebuilt index parquet
        (see ``dicom2bids build-mri-index``) is loaded instead when the
        ``ADNI_MRI_INDEX`` env var points at an existing file. The parquet
        carries ``_zip_path``/``_zip_member_dir``, so no re-scan is needed."""
        if "mri_index_derived" in self._cache:
            return self._cache["mri_index_derived"]

        index_env = os.environ.get("ADNI_MRI_INDEX")
        if index_env:
            index_path = Path(index_env)
            if index_path.exists():
                logger.info("Loading prebuilt ADNI MRI image index: %s", index_path)
                derived = pl.read_parquet(index_path)
                self._cache["mri_index_derived"] = derived
                return derived
            logger.warning(
                "ADNI_MRI_INDEX set but not found (%s); rebuilding from raw", index_path
            )

        if self.imaging_data_dir is None:
            return None
        derived = build_mri_image_index(self.imaging_data_dir, mri_qc=self.get_mri_imageqc())
        if derived is not None:
            logger.info("Using ADNI MRI image index derived from %s", self.imaging_data_dir)
            self._cache["mri_index_derived"] = derived
        return derived

    def get_mri_list(self) -> pl.DataFrame:
        """Load MRILIST CSV with MRI scan metadata, or derive it from raw ZIPs.

        Used by DWI/FLAIR selection. Falls back to the ZIP-derived MRI image
        index (non-T1 rows) when no MRILIST CSV is present."""
        df = self._load_csv("mrilist", self.REQUIRED_FILES["mrilist"], required=False)
        if df is not None:
            return df
        index = self.get_mri_image_index()
        if index is not None:
            return index.filter(pl.col("Modality") != "T1")
        # No CSV and no raw imaging root: preserve the original strict failure.
        df = self._load_csv("mrilist", self.REQUIRED_FILES["mrilist"])
        assert df is not None
        return df

    def get_dti_list(self) -> pl.DataFrame | None:
        """Load DTILIST CSV with DTI/DWI scan metadata."""
        return self._load_csv("dtilist", self.OPTIONAL_FILES["dtilist"], required=False)

    def get_pet_meta(self) -> pl.DataFrame | None:
        """Return the ADNI PET scan list, derived from the raw IDA ZIP tree.

        ADNI/IDA exports here ship no Clinica-style ``PET_META_LIST.csv``, so the
        PET scan list is reconstructed from the raw ZIP member paths via
        ``build_pet_image_index`` (see ``imaging_data_dir``)."""
        if "petmeta_derived" in self._cache:
            return self._cache["petmeta_derived"]
        if self.imaging_data_dir is None:
            return None
        # Imported here, not at module scope: adni_dicom2bids.pet.image_index
        # imports metadata.ida_filenames, which runs this package's __init__ and
        # comes straight back here. A module-scope import works only when
        # metadata happens to be imported first.
        from ..pet.image_index import build_pet_image_index
        from ..pet.tracer_accounting import apply_tracer_accounting

        derived = build_pet_image_index(
            self.imaging_data_dir,
            delivery=self.pet_delivery,
            subjects=self.pet_subjects,
        )
        if derived is not None and self.pet_tracer_accounting is not None:
            if self.pet_delivery is None or self.pet_delivery.delivery_type != "scanner_native":
                raise ValueError("PET tracer accounting requires a scanner_native delivery")
            derived = apply_tracer_accounting(derived, self.pet_tracer_accounting)
        if derived is not None:
            logger.info("Using ADNI PET image index derived from %s", self.imaging_data_dir)
            self._cache["petmeta_derived"] = derived
        return derived

    def get_mprage_meta(self) -> pl.DataFrame | None:
        """Load MPRAGEMETA CSV with T1 scan metadata, or derive it from raw ZIPs.

        Falls back to the ZIP-derived MRI image index (T1 rows) when no
        MPRAGEMETA CSV is present."""
        csv = self._load_csv("mprage_meta", self.OPTIONAL_FILES["mprage_meta"], required=False)
        if csv is not None:
            return csv
        index = self.get_mri_image_index()
        if index is None:
            return None
        return index.filter(pl.col("Modality") == "T1")

    def get_mri_imageqc(self) -> pl.DataFrame | None:
        """Load the MRIQC per-image QC table (image_id, SeriesType, field strength)."""
        return self._load_csv("mri_imageqc", self.OPTIONAL_FILES["mri_imageqc"], required=False)

    def get_mriquality(self) -> pl.DataFrame | None:
        """Load MRIQUALITY CSV with QC scores."""
        return self._load_csv("mri_quality", self.OPTIONAL_FILES["mri_quality"], required=False)

    def get_mri_qc(self) -> pl.DataFrame | None:
        """Load MAYOADIRL_MRI_IMAGEQC CSV with MRI quality control scores."""
        return self._load_csv("mri_qc", self.OPTIONAL_FILES["mri_qc"], required=False)

    def get_mri_qc_adni3(self) -> pl.DataFrame | None:
        """Load MAYOADIRL_MRI_QUALITY_ADNI3 CSV with ADNI3-specific QC."""
        return self._load_csv("mri_qc_adni3", self.OPTIONAL_FILES["mri_qc_adni3"], required=False)

    def get_pet_qc(self) -> pl.DataFrame | None:
        """Load PETQC CSV with PET quality control data."""
        return self._load_csv("pet_qc", self.OPTIONAL_FILES["pet_qc"], required=False)

    def get_petc3(self) -> pl.DataFrame | None:
        """Load PETC3 CSV with ADNI3 PET QC."""
        return self._load_csv("petc3", self.OPTIONAL_FILES["petc3"], required=False)

    def get_apoe(self) -> pl.DataFrame | None:
        """Load APOERES CSV with APOE genotypes."""
        return self._load_csv("apoe", self.OPTIONAL_FILES["apoe"], required=False)

    def get_adnimerge(self) -> pl.DataFrame | None:
        """Load ADNIMERGE CSV if available (legacy, optional; tests/parity checks only)."""
        return self._load_csv("adnimerge", self.OPTIONAL_FILES["adnimerge"], required=False)

    def get_visit_reference(self) -> pl.DataFrame:
        """Return visit mapping reference table for modality handlers.

        Uses DXSUM-derived columns expected by visit matching utilities
        (PTID, VISCODE, ORIGPROT, EXAMDATE).
        """
        dxsum = self.get_dxsum()
        if dxsum.is_empty():
            dxsum_ref = dxsum
        else:
            if "PHASE" in dxsum.columns:
                phase_expr = (
                    pl.when(pl.col("PHASE").is_not_null()).then(pl.col("PHASE")).otherwise(pl.lit(""))
                )
            else:
                phase_expr = pl.lit("")

            if "EXAMDATE" in dxsum.columns:
                exam_expr = (
                    pl.when(pl.col("EXAMDATE").is_not_null())
                    .then(pl.col("EXAMDATE"))
                    .otherwise(pl.lit(""))
                )
            else:
                exam_expr = pl.lit("")

            if "ORIGPROT" in dxsum.columns:
                origprot_expr = pl.col("ORIGPROT")
            else:
                origprot_expr = phase_expr

            viscode2_expr = (
                pl.col("VISCODE2").cast(pl.Utf8)
                if "VISCODE2" in dxsum.columns
                else pl.lit(None, dtype=pl.Utf8)
            )

            dxsum_ref = dxsum.select(
                [
                    pl.col("PTID").cast(pl.Utf8),
                    pl.col("VISCODE").cast(pl.Utf8),
                    viscode2_expr.alias("VISCODE2"),
                    origprot_expr.cast(pl.Utf8).alias("ORIGPROT"),
                    exam_expr.cast(pl.Utf8).alias("EXAMDATE"),
                ]
            )

        return dxsum_ref

    def get_av45_qc(self) -> pl.DataFrame | None:
        """Load AV45QC CSV with AV45/Florbetapir PET QC."""
        return self._load_csv("av45_qc", self.OPTIONAL_FILES["av45_qc"], required=False)

    def get_fbb_qc(self) -> pl.DataFrame | None:
        """Load FBBQC CSV with Florbetaben PET QC."""
        return self._load_csv("fbb_qc", self.OPTIONAL_FILES["fbb_qc"], required=False)

    def get_tau_qc(self) -> pl.DataFrame | None:
        """Load TAUQC CSV with Tau PET QC."""
        return self._load_csv("tau_qc", self.OPTIONAL_FILES["tau_qc"], required=False)

    def get_amy_meta(self) -> pl.DataFrame | None:
        """Load AMYMETA CSV with amyloid PET metadata."""
        return self._load_csv("amy_meta", self.OPTIONAL_FILES["amy_meta"], required=False)

    def get_amy_qc(self) -> pl.DataFrame | None:
        """Load AMYQC CSV with amyloid PET QC."""
        return self._load_csv("amy_qc", self.OPTIONAL_FILES["amy_qc"], required=False)

    def get_registry(self) -> pl.DataFrame | None:
        """Load REGISTRY CSV: the universal visit timeline (PTID/VISCODE/EXAMDATE).

        This is the primary session-anchor source for scan-driven selection
        (broader coverage than DXSUM); DXSUM supplements any visit month REGISTRY
        does not date.
        """
        return self._load_csv("registry", self.OPTIONAL_FILES["registry"], required=False)

    def get_subjects(self, subjects_list: Path | None = None) -> list[str]:
        """
        Get list of subject PTIDs to process.

        Args:
            subjects_list: Optional path to text file with PTIDs (one per line)

        Returns:
            List of PTID strings
        """
        if subjects_list is not None:
            with open(subjects_list) as f:
                return [line.strip() for line in f if line.strip()]

        # REGISTRY covers more subjects than DXSUM; union both so scan-driven
        # selection considers every subject with a visit timeline.
        ptids = set(self.get_dxsum().get_column("PTID").drop_nulls().to_list())
        registry = self.get_registry()
        if registry is not None and "PTID" in registry.columns:
            ptids |= set(registry.get_column("PTID").drop_nulls().to_list())
        return sorted(ptids)

    def get_subject_sessions(self, ptid: str) -> list[str]:
        """
        Get all visit codes for a subject.

        Args:
            ptid: Subject PTID

        Returns:
            List of VISCODE strings for the subject
        """
        dxsum = self.get_dxsum()
        subj_rows = dxsum.filter(pl.col("PTID") == ptid)
        if "VISCODE2" in subj_rows.columns:
            subj_rows = subj_rows.with_columns(
                pl.coalesce(
                    [
                        pl.col("VISCODE2").cast(pl.Utf8, strict=False),
                        pl.col("VISCODE").cast(pl.Utf8, strict=False),
                    ]
                ).alias("_viscode_for_session")
            )
            viscode_col = "_viscode_for_session"
        else:
            viscode_col = "VISCODE"

        sessions = (
            subj_rows.get_column(viscode_col)
            .cast(pl.Utf8, strict=False)
            .str.to_lowercase()
            .unique()
            .sort()
            .to_list()
        )

        valid_sessions = [vis for vis in sessions if vis and VisitMapper.is_valid_viscode(vis)]

        # Deduplicate VISCODE aliases mapping to the same BIDS month (e.g., bl vs sc, m12 vs y1,
        # 4_init vs init) using a deterministic preference order.
        by_month: dict[int, str] = {}
        for vis in valid_sessions:
            month = VisitMapper.viscode_to_months(vis)
            if month not in by_month or self._session_priority(vis) < self._session_priority(
                by_month[month]
            ):
                by_month[month] = vis

        return [by_month[m] for m in sorted(by_month.keys())]

    @staticmethod
    def _session_priority(viscode: str) -> int:
        """Lower rank means preferred canonical representative for a month."""
        code = VisitMapper.normalize_viscode(viscode)
        if code == "bl":
            return 0
        if code == "init":
            return 1
        if code in {"sc", "scmri"}:
            return 2
        if code == "uns1":
            return 3
        if re.match(r"^m\d+$", code):
            return 4
        if re.match(r"^y\d+$", code):
            return 5
        return 9

    def clear_cache(self) -> None:
        """Clear the CSV cache."""
        self._cache.clear()
