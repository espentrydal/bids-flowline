"""Handler for PET imaging (all tracers)."""

import logging
from pathlib import Path

import polars as pl

from ..metadata.known_errors import FDG_PET_KNOWN_ERRORS
from ..metadata.subject_mapper import SubjectMapper
from ..metadata.visit_mapper import VisitMapper
from ..modalities.base import BaseModalityHandler, ScanInfo

logger = logging.getLogger(__name__)


class PETHandler(BaseModalityHandler):
    """Handler for PET imaging (all tracers)."""

    # Tracer configuration
    TRACERS: dict[str, dict[str, str]] = {
        "FDG": {
            "csv_col": "FDG",
            "bids_label": "18FFDG",
            "full_name": "[18F]FDG",
            "radionuclide": "F18",
        },
        "AV45": {
            "csv_col": "AV45",
            "bids_label": "18FAV45",
            "full_name": "[18F]Florbetapir (AV-45)",
            "radionuclide": "F18",
        },
        "FBB": {
            "csv_col": "FBB",
            "bids_label": "18FFBB",
            "full_name": "[18F]Florbetaben",
            "radionuclide": "F18",
        },
        "AV1451": {
            "csv_col": "AV1451",
            "bids_label": "18FAV1451",
            "full_name": "[18F]Flortaucipir (AV-1451)",
            "radionuclide": "F18",
        },
        "PIB": {
            "csv_col": "PIB",
            "bids_label": "11CPIB",
            "full_name": "[11C]Pittsburgh compound B",
            "radionuclide": "C11",
        },
    }

    # Patterns to identify tracers from sequence names
    TRACER_PATTERNS: dict[str, list[str]] = {
        "FDG": ["fdg", "fluorodeoxyglucose"],
        "AV45": ["av45", "av-45", "florbetapir"],
        "FBB": ["fbb", "florbetaben", "neuraceq"],
        "AV1451": ["av1451", "av-1451", "flortaucipir", "tau"],
        "PIB": ["pib", "pittsburgh"],
    }

    def __init__(self, tracer: str):
        """
        Initialize PET handler for a specific tracer.

        Args:
            tracer: Tracer name ('FDG', 'AV45', 'FBB', 'AV1451', 'PIB')
        """
        if tracer not in self.TRACERS:
            raise ValueError(f"Unknown tracer: {tracer}. Valid: {list(self.TRACERS.keys())}")
        self.tracer = tracer
        self.tracer_config = self.TRACERS[tracer]

    @property
    def modality_name(self) -> str:
        return f"PET_{self.tracer}"

    def get_bids_suffix(self) -> str:
        return "pet"

    def get_bids_entities(self, scan_info: ScanInfo) -> dict[str, str]:
        """Return PET-specific BIDS entities."""
        entities = {"trc": self.tracer_config["bids_label"]}
        if scan_info.sequence_name:
            if "Uniform Resolution" in scan_info.sequence_name:
                entities["rec"] = "coregiso"
            elif "Co-registered, Averaged" in scan_info.sequence_name:
                entities["rec"] = "coregavg"
            elif "Dynamic" in scan_info.sequence_name:
                entities["rec"] = "coregdyn"
        return entities

    def select_scans(
        self,
        subject_id: str,
        viscode: str,
        mri_list: pl.DataFrame,
        qc_df: pl.DataFrame | None = None,
        adnimerge_df: pl.DataFrame | None = None,
    ) -> list[ScanInfo]:
        """Select PET scans using Clinica rules for FDG."""
        if self.tracer != "FDG":
            return []

        if (subject_id, viscode) in FDG_PET_KNOWN_ERRORS:
            return []

        scans = mri_list.filter(pl.col("Subject") == subject_id)
        if scans.is_empty():
            return []

        if qc_df is None or qc_df.is_empty():
            return []

        rid_value = str(int(subject_id.split("_")[-1]))
        qc_subj = qc_df.filter(pl.col("RID").cast(pl.Utf8, strict=False) == rid_value)
        if qc_subj.is_empty():
            return []

        viscode_field = "VISCODE2" if "VISCODE2" in qc_subj.columns else "VISCODE"
        qc_visit = qc_subj.filter(pl.col(viscode_field) == viscode)
        if qc_visit.is_empty():
            return []

        if "LONIUID" in qc_visit.columns:
            qc_visit = qc_visit.sort("LONIUID", descending=True)

        selected_row = None
        for row in qc_visit.iter_rows(named=True):
            loniuid = str(row.get("LONIUID", ""))
            examdate = row.get("EXAMDATE")
            if not loniuid.startswith("I"):
                continue
            image_id = int(loniuid[1:])
            original_pet = scans.filter(
                (pl.col("Orig/Proc") == "Original")
                & (pl.col("Image ID") == image_id)
                & (pl.col("Scan Date") == examdate)
                & ~pl.col("Sequence").str.to_lowercase().str.contains("early")
            )
            if original_pet.is_empty():
                continue
            original_image = original_pet.head(1).row(0, named=True)

            averaged = scans.filter(
                (pl.col("Series ID") == original_image["Series ID"])
                & pl.col("Sequence").is_in(
                    [
                        "Co-registered, Averaged",
                        "Coreg, Avg, Std Img and Vox Siz, Uniform Resolution",
                    ]
                )
            )

            selected_row = (
                averaged.head(1).row(0, named=True)
                if not averaged.is_empty()
                else original_image
            )
            break

        if selected_row is None:
            return []

        return [self._create_scan_info(selected_row, subject_id, viscode)]

    def select_scans_from_candidates(
        self,
        subject_id: str,
        viscode: str,
        candidate_scans: pl.DataFrame,
        qc_df: pl.DataFrame | None = None,
    ) -> list[ScanInfo]:
        """Select PET from pre-matched subject scan candidates."""
        if candidate_scans.is_empty():
            return []

        scans = self._filter_by_tracer(candidate_scans)
        if scans.is_empty():
            return []

        selected_row = self._select_from_qc_candidates(scans, qc_df, subject_id, viscode)
        if selected_row is None:
            return []

        return [self._create_scan_info(selected_row, subject_id, viscode)]

    def _select_from_qc_candidates(
        self,
        scans: pl.DataFrame,
        qc_df: pl.DataFrame | None,
        subject_id: str,
        viscode: str,
    ) -> dict | None:
        if scans.is_empty():
            return None

        if self.tracer == "FDG":
            scans = scans.filter(~pl.col("Sequence").cast(pl.Utf8, strict=False).str.to_lowercase().str.contains("early")) if "Sequence" in scans.columns else scans
            if scans.is_empty():
                return None

        if qc_df is None or qc_df.is_empty():
            return (
                self._prefer_adni_derivative(scans.row(0, named=True), scans)
                if scans.height == 1
                else None
            )

        rid_value = str(int(subject_id.split("_")[-1]))
        qc_subj = qc_df.filter(pl.col("RID").cast(pl.Utf8, strict=False) == rid_value) if "RID" in qc_df.columns else qc_df
        if qc_subj.is_empty():
            return (
                self._prefer_adni_derivative(scans.row(0, named=True), scans)
                if scans.height == 1
                else None
            )

        viscode_field = "VISCODE2" if "VISCODE2" in qc_subj.columns else "VISCODE" if "VISCODE" in qc_subj.columns else None
        if viscode_field is not None:
            qc_subj = qc_subj.filter(pl.col(viscode_field).cast(pl.Utf8, strict=False).str.to_lowercase() == viscode.lower())
            if qc_subj.is_empty():
                return (
                    self._prefer_adni_derivative(scans.row(0, named=True), scans)
                    if scans.height == 1
                    else None
                )

        if "LONIUID" in qc_subj.columns:
            qc_subj = qc_subj.sort("LONIUID", descending=True)
            for row in qc_subj.iter_rows(named=True):
                loniuid = str(row.get("LONIUID", ""))
                if not loniuid.startswith("I"):
                    continue
                try:
                    image_id = int(loniuid[1:])
                except ValueError:
                    continue
                image_col = "Image ID" if "Image ID" in scans.columns else "IMAGEID" if "IMAGEID" in scans.columns else "IMAGEUID" if "IMAGEUID" in scans.columns else None
                if image_col is None:
                    continue
                match = scans.filter(pl.col(image_col).cast(pl.Int64, strict=False) == image_id)
                if not match.is_empty():
                    return self._prefer_adni_derivative(match.head(1).row(0, named=True), scans)

        return None

    def _prefer_adni_derivative(self, selected: dict, scans: pl.DataFrame) -> dict:
        """Prefer ADNI's static averaged derivative for the selected series."""
        series_id = selected.get("Series ID", selected.get("SERIESID"))
        if series_id in (None, ""):
            return selected

        series_col = "Series ID" if "Series ID" in scans.columns else "SERIESID"
        same_series = scans.filter(
            pl.col(series_col).cast(pl.Utf8, strict=False) == str(series_id)
        )
        if same_series.is_empty():
            return selected

        seq_col = "Sequence" if "Sequence" in same_series.columns else (
            "SEQUENCE" if "SEQUENCE" in same_series.columns else None
        )
        if seq_col is None:
            return selected

        preferred = same_series.filter(
            pl.col(seq_col).cast(pl.Utf8, strict=False).str.contains(
                "Co-registered, Averaged",
                literal=True,
            )
        )
        if not preferred.is_empty():
            return preferred.head(1).row(0, named=True)
        return selected

    def _filter_by_tracer(self, scans: pl.DataFrame) -> pl.DataFrame:
        """Filter scans to only include this tracer."""
        # Try TRACER column first
        if "TRACER" in scans.columns:
            tracer_filter = pl.col("TRACER").str.to_uppercase().str.contains(self.tracer)
            return scans.filter(tracer_filter)

        # Try sequence/description patterns
        patterns = self.TRACER_PATTERNS.get(self.tracer, [])
        if not patterns:
            return scans

        for col in [
            "SEQUENCE",
            "Sequence",
            "SERIESTYPE",
            "Series Type",
            "DESCRIPTION",
            "Description",
            "SCANTYPE",
        ]:
            if col in scans.columns:
                tracer_filter = pl.lit(False)
                for pattern in patterns:
                    tracer_filter = tracer_filter | (
                        pl.col(col).str.to_lowercase().str.contains(pattern)
                    )
                filtered = scans.filter(tracer_filter)
                if not filtered.is_empty():
                    return filtered

        return scans

    def _create_scan_info(
        self,
        scan_row: dict,
        subject_id: str,
        viscode: str,
    ) -> ScanInfo:
        """Create ScanInfo from scan row data."""
        image_id = str(
            scan_row.get(
                "IMAGEUID",
                scan_row.get("IMAGEID", scan_row.get("Image ID", "")),
            )
        )
        series_id = str(scan_row.get("SERIESID", scan_row.get("Series ID", "")))

        seq_name = ""
        for col in ["SEQUENCE", "Sequence", "SERIESTYPE", "Series Type", "DESCRIPTION", "Description"]:
            if col in scan_row and scan_row[col]:
                seq_name = str(scan_row[col])
                break

        scan_date = None
        for col in ["SCANDATE", "Scan Date", "EXAMDATE", "Exam Date", "ACQDATE", "Acq Date"]:
            if col in scan_row and scan_row[col]:
                scan_date = self._parse_date(str(scan_row[col]))
                if scan_date:
                    break

        match_strategy = None
        if "_match_window" in scan_row:
            match_strategy = "scan_driven_registry_dxsum"

        match_window = scan_row.get("_match_window")
        match_delta_days = scan_row.get("_match_delta_days")
        month_assignment_confidence = scan_row.get("_match_confidence")
        assignment_reason = scan_row.get("_assignment_reason")

        return ScanInfo(
            subject_id=subject_id,
            bids_subject=SubjectMapper.ptid_to_bids(subject_id),
            viscode=viscode,
            bids_session=VisitMapper.viscode_to_bids_session(viscode),
            modality=self.modality_name,
            tracer=self.tracer,
            image_id=image_id,
            series_id=series_id,
            scan_date=scan_date,
            dicom_path=None,
            sequence_name=seq_name,
            processing_level=str(scan_row.get("Processing Level") or ""),
            processing_stage=(
                int(scan_row["Processing Stage"])
                if scan_row.get("Processing Stage") is not None
                else None
            ),
            field_strength=None,
            match_strategy=match_strategy,
            match_window=str(match_window) if match_window else None,
            match_delta_days=int(match_delta_days) if match_delta_days is not None else None,
            month_assignment_confidence=(
                str(month_assignment_confidence)
                if month_assignment_confidence is not None
                else None
            ),
            assignment_reason=str(assignment_reason) if assignment_reason else None,
            tracer_accounting_status=(
                str(scan_row["Tracer Accounting Status"])
                if scan_row.get("Tracer Accounting Status") is not None
                else None
            ),
            tracer_evidence_zip=(
                str(scan_row["Tracer Evidence ZIP"])
                if scan_row.get("Tracer Evidence ZIP") is not None
                else None
            ),
            tracer_evidence_member=(
                str(scan_row["Tracer Evidence Member"])
                if scan_row.get("Tracer Evidence Member") is not None
                else None
            ),
            tracer_evidence_stage=(
                int(scan_row["Tracer Evidence Stage"])
                if scan_row.get("Tracer Evidence Stage") is not None
                else None
            ),
            dicom_zip_path=(
                Path(str(scan_row["_zip_path"]))
                if scan_row.get("_zip_path") else None
            ),
            dicom_zip_member_dir=(
                str(scan_row["_zip_member_dir"])
                if scan_row.get("_zip_member_dir") else None
            ),
        )
