"""Base class for modality-specific handlers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl


@dataclass
class ScanInfo:
    """Information about a selected scan."""

    subject_id: str  # Original PTID (e.g., '999_S_0001')
    bids_subject: str  # BIDS subject (e.g., 'ADNI999S0001')
    viscode: str  # Original visit code
    bids_session: str  # BIDS session (e.g., 'M000')
    modality: str  # 'T1', 'DWI', 'PET'
    tracer: str | None  # For PET: 'FDG', 'AV45', etc.
    image_id: str  # ADNI Image ID
    series_id: str  # ADNI Series ID
    scan_date: date | None
    dicom_path: Path | None  # Full path to DICOM files (set by path finder)
    sequence_name: str  # Original sequence description
    processing_level: str = ""  # ADNI PET preprocessing level slug
    processing_stage: int | None = None  # ADNI PET preprocessing stage (1-4)
    dicom_zip_path: Path | None = None
    dicom_zip_member_dir: str | None = None
    field_strength: float | None = None  # Tesla
    selection_tier: str | None = None  # Selection provenance tier
    match_strategy: str | None = None
    match_window: str | None = None
    match_delta_days: int | None = None
    month_assignment_confidence: str | None = None
    assignment_reason: str | None = None
    tracer_accounting_status: str | None = None
    tracer_evidence_zip: str | None = None
    tracer_evidence_member: str | None = None
    tracer_evidence_stage: int | None = None


class BaseModalityHandler(ABC):
    """Base class for modality-specific handling."""

    @property
    @abstractmethod
    def modality_name(self) -> str:
        """Return the modality name (e.g., 'T1', 'DWI', 'PET')."""

    @abstractmethod
    def select_scans(
        self,
        subject_id: str,
        viscode: str,
        mri_list: pl.DataFrame,
        qc_df: pl.DataFrame | None = None,
        adnimerge_df: pl.DataFrame | None = None,
    ) -> list[ScanInfo]:
        """
        Select scans for this modality based on QC.

        Args:
            subject_id: ADNI PTID
            viscode: Visit code
            mri_list: MRILIST DataFrame
            qc_df: Optional QC DataFrame
            adnimerge_df: Optional ADNIMERGE DataFrame

        Returns:
            List of selected ScanInfo objects
        """

    @abstractmethod
    def get_bids_suffix(self) -> str:
        """Return BIDS suffix (e.g., 'T1w', 'dwi', 'bold')."""

    def get_bids_entities(self, scan_info: ScanInfo) -> dict[str, str]:
        """
        Return additional BIDS entities (e.g., trc, task, acq).

        Override in subclasses for modality-specific entities.
        """
        return {}

    def _filter_by_subject_visit(
        self,
        df: pl.DataFrame,
        subject_id: str,
        viscode: str,
        subject_col: str = "PTID",
        visit_col: str = "VISCODE",
    ) -> pl.DataFrame:
        """Filter DataFrame by subject and visit code."""
        # Handle VISCODE2 column if present
        visit_filter = pl.col(visit_col).str.to_lowercase() == viscode.lower()
        if "VISCODE2" in df.columns:
            visit_filter = visit_filter | (pl.col("VISCODE2").str.to_lowercase() == viscode.lower())

        return df.filter((pl.col(subject_col) == subject_id) & visit_filter)

    def _parse_date(self, date_str: str | None) -> date | None:
        """Parse a date string in various ADNI formats."""
        if date_str is None or date_str == "":
            return None

        from datetime import datetime

        # Try common ADNI date formats
        for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d-%b-%Y"]:
            try:
                return datetime.strptime(str(date_str), fmt).date()
            except ValueError:
                continue

        return None
