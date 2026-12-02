"""Handler for diffusion-weighted imaging (DWI/DTI) scans."""

import logging
from pathlib import Path

import polars as pl

from ..metadata.known_errors import DWI_KNOWN_ERRORS
from ..metadata.subject_mapper import SubjectMapper
from ..metadata.visit_mapper import VisitMapper
from ..metadata.visit_matching import get_visit_name
from ..utils.qc_selection import select_image_qc
from .base import BaseModalityHandler, ScanInfo

logger = logging.getLogger(__name__)


class DWIHandler(BaseModalityHandler):
    """Handler for diffusion-weighted imaging scans."""

    EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
        "MB",
        "ADC",
        "FA",
        "TRACEW",
        "Enhanced",
        "Reg",
        "_ND",
    )

    @property
    def modality_name(self) -> str:
        return "DWI"

    def get_bids_suffix(self) -> str:
        return "dwi"

    def select_scans(
        self,
        subject_id: str,
        viscode: str,
        mri_list: pl.DataFrame,
        qc_df: pl.DataFrame | None = None,
        adnimerge_df: pl.DataFrame | None = None,
    ) -> list[ScanInfo]:
        """Select DWI scans using Clinica rules (3T only)."""
        if (subject_id, viscode) in DWI_KNOWN_ERRORS:
            return []

        visit_name = get_visit_name(
            adnimerge_df,
            mri_list,
            subject_id,
            viscode,
            visit_field="VISIT",
            scandate_field="SCANDATE",
        )
        if not visit_name:
            return []

        scans = mri_list.filter(
            (pl.col("SUBJECT") == subject_id) & (pl.col("VISIT") == visit_name)
        )
        if scans.is_empty():
            logger.debug(f"No MRI scans found for {subject_id} {viscode}")
            return []

        scans = self._filter_dwi_sequences(scans)
        if scans.is_empty():
            logger.debug(f"No DWI scans found for {subject_id} {viscode}")
            return []

        if "MAGSTRENGTH" in scans.columns:
            scans = scans.filter(pl.col("MAGSTRENGTH").cast(pl.Float64, strict=False) >= 2.9)
        if scans.is_empty():
            return []

        scan_row = self._select_scan_from_qc(scans, qc_df, subject_id)
        if scan_row is None:
            return []

        return [self._create_scan_info(scan_row, subject_id, viscode)]

    def select_scans_from_candidates(self, subject_id, viscode, candidate_scans, qc_df=None):
        selected, _ = self.select_scans_with_evidence(subject_id, viscode, candidate_scans, qc_df)
        return selected

    def select_scans_with_evidence(self, subject_id, viscode, candidate_scans, qc_df=None):
        from ..utils.selection_evidence import select_with_evidence

        return select_with_evidence(self, subject_id, viscode, candidate_scans, qc_df)

    def _select_scans_from_candidates(
        self,
        subject_id: str,
        viscode: str,
        candidate_scans: pl.DataFrame,
        qc_df: pl.DataFrame | None = None,
    ) -> list[ScanInfo]:
        """Select DWI from pre-matched subject scan candidates."""
        if (subject_id, viscode) in DWI_KNOWN_ERRORS:
            return []
        if candidate_scans.is_empty():
            return []

        scans = self._filter_dwi_sequences(candidate_scans)
        if scans.is_empty():
            return []

        if "MAGSTRENGTH" in scans.columns:
            scans = scans.filter(pl.col("MAGSTRENGTH").cast(pl.Float64, strict=False) >= 2.9)
        if scans.is_empty():
            return []

        scan_row = self._select_scan_from_qc(scans, qc_df, subject_id)
        if scan_row is None:
            return []

        return [self._create_scan_info(scan_row, subject_id, viscode)]

    def _filter_dwi_sequences(self, scans: pl.DataFrame) -> pl.DataFrame:
        """Filter to only DWI/DTI sequences."""
        seq_col = None
        for col in ["SEQUENCE", "SERIESTYPE", "DESCRIPTION"]:
            if col in scans.columns:
                seq_col = col
                break

        if seq_col is None:
            logger.warning("No sequence column found in MRILIST")
            return scans

        sequence = pl.col(seq_col).cast(pl.Utf8, strict=False).str.to_lowercase()
        scans = scans.filter(sequence.str.contains("dti") | sequence.str.contains("dwi"))

        for pattern in self.EXCLUDE_SUBSTRINGS:
            scans = scans.filter(~pl.col(seq_col).str.to_lowercase().str.contains(pattern.lower()))

        return scans

    def _select_scan_from_qc(
        self,
        scans: pl.DataFrame,
        qc_df: pl.DataFrame | None,
        subject_id: str,
    ) -> dict | None:
        if scans.is_empty():
            return None

        if qc_df is None or qc_df.is_empty():
            return scans.row(0, named=True) if scans.height == 1 else None

        qc_subj = qc_df
        if "RID" in qc_subj.columns:
            rid_value = str(int(subject_id.split("_")[-1]))
            qc_subj = qc_subj.filter(pl.col("RID").cast(pl.Utf8, strict=False) == rid_value)

        if "series_type" in qc_subj.columns:
            qc_subj = qc_subj.filter(pl.col("series_type") == "DTI")

        if qc_subj.is_empty():
            return scans.row(0, named=True) if scans.height == 1 else None

        if "IMAGEUID" not in scans.columns:
            return scans.row(0, named=True) if scans.height == 1 else None

        selected_id = select_image_qc(scans.get_column("IMAGEUID").cast(str).to_list(), qc_subj)
        if selected_id is None:
            return None
        match = scans.filter(pl.col("IMAGEUID") == selected_id)
        if match.is_empty():
            return None
        return match.head(1).row(0, named=True)

    def _create_scan_info(
        self,
        scan_row: dict,
        subject_id: str,
        viscode: str,
    ) -> ScanInfo:
        """Create ScanInfo from scan row data."""
        image_id = str(scan_row.get("IMAGEUID", scan_row.get("IMAGEID", "")))
        series_id = str(scan_row.get("SERIESID", ""))

        seq_name = ""
        for col in ["SEQUENCE", "SERIESTYPE", "DESCRIPTION"]:
            if col in scan_row and scan_row[col]:
                seq_name = str(scan_row[col])
                break

        scan_date = None
        for col in ["SCANDATE", "EXAMDATE", "ACQDATE"]:
            if col in scan_row and scan_row[col]:
                scan_date = self._parse_date(str(scan_row[col]))
                if scan_date:
                    break

        field_strength = None
        if "MAGSTRENGTH" in scan_row and scan_row["MAGSTRENGTH"]:
            try:
                field_strength = float(scan_row["MAGSTRENGTH"])
            except (ValueError, TypeError):
                pass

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
            tracer=None,
            image_id=image_id,
            series_id=series_id,
            scan_date=scan_date,
            dicom_path=None,
            sequence_name=seq_name,
            field_strength=field_strength,
            match_strategy=match_strategy,
            match_window=str(match_window) if match_window else None,
            match_delta_days=int(match_delta_days) if match_delta_days is not None else None,
            month_assignment_confidence=(
                str(month_assignment_confidence)
                if month_assignment_confidence is not None
                else None
            ),
            assignment_reason=str(assignment_reason) if assignment_reason else None,
            dicom_zip_path=(
                Path(str(scan_row["_zip_path"])) if scan_row.get("_zip_path") else None
            ),
            dicom_zip_member_dir=(
                str(scan_row["_zip_member_dir"]) if scan_row.get("_zip_member_dir") else None
            ),
        )
