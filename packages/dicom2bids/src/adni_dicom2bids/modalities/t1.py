"""Handler for T1-weighted MRI scans."""

import logging
from pathlib import Path

import polars as pl

from ..metadata.known_errors import T1_KNOWN_ERRORS
from ..metadata.subject_mapper import SubjectMapper
from ..metadata.visit_mapper import VisitMapper
from ..metadata.visit_matching import get_visit_name
from ..utils.qc_selection import select_image_qc
from .base import BaseModalityHandler, ScanInfo

logger = logging.getLogger(__name__)


class T1Handler(BaseModalityHandler):
    """Handler for T1-weighted MRI scans."""

    @property
    def modality_name(self) -> str:
        return "T1"

    def get_bids_suffix(self) -> str:
        return "T1w"

    def select_scans(
        self,
        subject_id: str,
        viscode: str,
        mri_list: pl.DataFrame,
        qc_df: pl.DataFrame | None = None,
        adnimerge_df: pl.DataFrame | None = None,
    ) -> list[ScanInfo]:
        """Select 3T T1 scans without restricting the ADNI protocol phase."""
        if (subject_id, viscode) in T1_KNOWN_ERRORS:
            return []

        if adnimerge_df is None or adnimerge_df.is_empty():
            return []

        visit_row = self._filter_by_subject_visit(
            adnimerge_df,
            subject_id,
            viscode,
            subject_col="PTID",
            visit_col="VISCODE",
        )
        if visit_row.is_empty():
            return []

        visit_name = get_visit_name(
            adnimerge_df,
            mri_list,
            subject_id,
            viscode,
            visit_field="Visit",
            scandate_field="ScanDate",
        )
        if not visit_name:
            return []

        scans = mri_list.filter(
            (pl.col("SubjectID") == subject_id) & (pl.col("Visit") == visit_name)
        )
        if scans.is_empty():
            logger.debug(f"No MPRAGEMETA scans for {subject_id} {viscode}")
            return []

        scans, tier = self._select_t1_tier(scans)
        if scans.is_empty():
            logger.debug(f"No selectable T1 scans for {subject_id} {viscode}")
            return []

        scan_row = self._select_scan_from_qc(scans, qc_df, subject_id)
        if scan_row is None:
            return []

        if tier is not None:
            scan_row = dict(scan_row)
            scan_row["SelectionTier"] = tier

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
        """Select T1 from pre-matched subject scan candidates."""
        if (subject_id, viscode) in T1_KNOWN_ERRORS:
            return []
        if candidate_scans.is_empty():
            return []

        scans, tier = self._select_t1_tier(candidate_scans)
        if scans.is_empty():
            return []

        scan_row = self._select_scan_from_qc(scans, qc_df, subject_id)
        if scan_row is None:
            return []

        if tier is not None:
            scan_row = dict(scan_row)
            scan_row["SelectionTier"] = tier

        return [self._create_scan_info(scan_row, subject_id, viscode)]

    def _select_t1_tier(self, scans: pl.DataFrame) -> tuple[pl.DataFrame, str | None]:
        """Apply Clinica-like priority tiers with ADNI4-compatible fallback.

        Tier 1: accelerated original 3T T1, non-_nd
        Tier 2: original 3T T1-like (non-accelerated allowed), non-_nd
        Tier 3: original broad T1-like 3T, non-_nd
        """
        if scans.is_empty():
            return scans, None

        base = scans.filter(pl.col("Orig/Proc") == "Original")
        if base.is_empty():
            return base, None

        seq_col = "Sequence" if "Sequence" in base.columns else None
        if seq_col is None:
            return pl.DataFrame(), None

        seq = pl.col(seq_col).cast(pl.Utf8, strict=False).str.to_lowercase()
        # IDA folder names arrive with "_" normalised to " ", so "_ND" reads " ND".
        non_nd = ~seq.str.contains(r"[_ ]nd$")
        t1_like = (
            seq.str.contains(r"mp[-_ ]?rage")
            | seq.str.contains("spgr")
            | seq.str.contains("ir[-_ ]?fspgr")
            | seq.str.contains("t1")
        )
        # MRIQC Acceleration is authoritative; the name is a fallback for images
        # without an MRIQC row (GRAPPA/SENSE/iPAT/ASSET name the vendor methods).
        accel_by_name = seq.str.contains(r"accel|grappa|sense|ipat|asset")
        if "Acceleration" in base.columns:
            acceleration = pl.col("Acceleration").cast(pl.Utf8, strict=False).str.to_lowercase()
            accel = (
                pl.when(acceleration.is_null())
                .then(accel_by_name)
                .otherwise(acceleration == "accelerated")
            )
        else:
            accel = accel_by_name

        if "MagStrength" in base.columns:
            is_3t = pl.col("MagStrength").cast(pl.Float64, strict=False) >= 2.9
        else:
            is_3t = pl.lit(True)

        tier1 = base.filter(non_nd & t1_like & accel & is_3t)
        if not tier1.is_empty():
            return tier1, "tier1_accel_3t"

        tier2 = base.filter(non_nd & t1_like & is_3t)
        if not tier2.is_empty():
            return tier2, "tier2_t1like_3t"

        tier3 = base.filter(non_nd & t1_like)
        if not tier3.is_empty():
            return tier3, "tier3_t1like_3t_broad"

        return pl.DataFrame(), None

    def _select_scan_from_qc(
        self,
        scans: pl.DataFrame,
        qc_df: pl.DataFrame | None,
        subject_id: str,
    ) -> dict | None:
        if scans.is_empty():
            return None

        if "MagStrength" in scans.columns:
            scans = scans.filter(pl.col("MagStrength") >= 2.9)

        if qc_df is None or qc_df.is_empty():
            return self._select_ungraded(scans)

        qc_subj = qc_df
        if "RID" in qc_subj.columns:
            rid_value = str(subject_id_from_ptid(subject_id))
            qc_subj = qc_subj.filter(pl.col("RID").cast(pl.Utf8, strict=False) == rid_value)

        if qc_subj.is_empty():
            return self._select_ungraded(scans)

        if "ImageUID" not in scans.columns:
            return scans.row(0, named=True) if scans.height == 1 else None

        selected_id = select_image_qc(scans.get_column("ImageUID").cast(str).to_list(), qc_subj)
        if selected_id is None:
            return None
        match = scans.filter(pl.col("ImageUID") == selected_id)
        if match.is_empty():
            return None
        return match.head(1).row(0, named=True)

    @staticmethod
    def _select_ungraded(scans: pl.DataFrame) -> dict | None:
        """Pick the latest image (highest ImageUID) when no QC grades exist.

        Matches Clinica's no-QC fallback in ``select_image_qc``. A multi-candidate
        pick is marked in SelectionTier so consumers can filter ungraded choices.
        """
        if scans.is_empty():
            return None
        if scans.height == 1:
            return scans.row(0, named=True)
        if "ImageUID" not in scans.columns:
            return None
        row = dict(
            scans.sort(pl.col("ImageUID").cast(pl.Int64, strict=False), descending=True)
            .head(1)
            .row(0, named=True)
        )
        row["_ungraded_pick"] = True
        return row

    def _create_scan_info(
        self,
        scan_row: dict,
        subject_id: str,
        viscode: str,
    ) -> ScanInfo:
        """Create ScanInfo from scan row data."""
        # Extract image and series IDs
        image_id = str(scan_row.get("ImageUID", scan_row.get("IMAGEUID", scan_row.get("IMAGEID", ""))))
        series_id = str(scan_row.get("SeriesID", scan_row.get("SERIESID", "")))

        # Get sequence description
        seq_name = ""
        for col in ["Sequence", "SEQUENCE", "SERIESTYPE", "DESCRIPTION"]:
            if col in scan_row and scan_row[col]:
                seq_name = str(scan_row[col])
                break

        selection_tier = None
        if "SelectionTier" in scan_row and scan_row["SelectionTier"]:
            selection_tier = str(scan_row["SelectionTier"])
        if scan_row.get("_ungraded_pick"):
            selection_tier = f"{selection_tier or 'untiered'}+ungraded_latest"

        match_strategy = None
        if "_match_window" in scan_row:
            match_strategy = "scan_driven_registry_dxsum"

        match_window = scan_row.get("_match_window")
        match_delta_days = scan_row.get("_match_delta_days")
        month_assignment_confidence = scan_row.get("_match_confidence")
        assignment_reason = scan_row.get("_assignment_reason")

        # Get scan date
        scan_date = None
        for col in ["ScanDate", "SCANDATE", "EXAMDATE", "ACQDATE"]:
            if col in scan_row and scan_row[col]:
                scan_date = self._parse_date(str(scan_row[col]))
                if scan_date:
                    break

        # Get field strength
        field_strength = None
        if "MagStrength" in scan_row and scan_row["MagStrength"]:
            try:
                field_strength = float(scan_row["MagStrength"])
            except (ValueError, TypeError):
                pass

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
            selection_tier=selection_tier,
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


def subject_id_from_ptid(ptid: str) -> int:
    if not ptid:
        return 0
    return int(str(ptid).split("_")[-1])
