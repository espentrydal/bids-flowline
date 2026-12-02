"""Handler for FLAIR MRI scans."""

import logging

import polars as pl

from ..metadata.subject_mapper import SubjectMapper
from ..metadata.visit_mapper import VisitMapper
from ..metadata.visit_matching import get_visit_name
from ..utils.qc_selection import select_image_qc
from .base import BaseModalityHandler, ScanInfo

logger = logging.getLogger(__name__)


class FLAIRHandler(BaseModalityHandler):
    """Handler for FLAIR scans using ADNI visit/QC matching."""

    @property
    def modality_name(self) -> str:
        return "FLAIR"

    def get_bids_suffix(self) -> str:
        return "FLAIR"

    def select_scans(
        self,
        subject_id: str,
        viscode: str,
        mri_list: pl.DataFrame,
        qc_df: pl.DataFrame | None = None,
        adnimerge_df: pl.DataFrame | None = None,
    ) -> list[ScanInfo]:
        """Select FLAIR scans, preferring QC-approved 3T acquisitions."""
        if adnimerge_df is None or adnimerge_df.is_empty():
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
            return []

        scans = self._filter_flair_sequences(scans)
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

    def select_scans_from_candidates(
        self,
        subject_id: str,
        viscode: str,
        candidate_scans: pl.DataFrame,
        qc_df: pl.DataFrame | None = None,
    ) -> list[ScanInfo]:
        """Select FLAIR from pre-matched subject scan candidates."""
        if candidate_scans.is_empty():
            return []

        scans = self._filter_flair_sequences(candidate_scans)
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

    def _filter_flair_sequences(self, scans: pl.DataFrame) -> pl.DataFrame:
        seq_col = None
        for col in ["SEQUENCE", "SERIESTYPE", "DESCRIPTION"]:
            if col in scans.columns:
                seq_col = col
                break

        if seq_col is None:
            logger.warning("No sequence column found in MRILIST")
            return scans

        return scans.filter(
            pl.col(seq_col).str.to_lowercase().str.contains("flair")
            & ~pl.col(seq_col).str.to_lowercase().str.ends_with("_nd")
        )

    def _select_scan_from_qc(
        self,
        scans: pl.DataFrame,
        qc_df: pl.DataFrame | None,
        subject_id: str,
    ) -> dict | None:
        if scans.is_empty():
            return None

        if qc_df is None or qc_df.is_empty() or "IMAGEUID" not in scans.columns:
            return scans.head(1).row(0, named=True)

        qc_subj = qc_df
        if "RID" in qc_subj.columns:
            rid_value = str(int(subject_id.split("_")[-1]))
            qc_subj = qc_subj.filter(pl.col("RID").cast(pl.Utf8, strict=False) == rid_value)

        if qc_subj.is_empty():
            return scans.head(1).row(0, named=True)

        selected_id = select_image_qc(scans.get_column("IMAGEUID").cast(str).to_list(), qc_subj)
        if selected_id is None:
            return scans.head(1).row(0, named=True)

        match = scans.filter(pl.col("IMAGEUID") == selected_id)
        if match.is_empty():
            return scans.head(1).row(0, named=True)
        return match.head(1).row(0, named=True)

    def _create_scan_info(
        self,
        scan_row: dict,
        subject_id: str,
        viscode: str,
    ) -> ScanInfo:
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
        )
