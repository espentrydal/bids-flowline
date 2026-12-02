"""QC-based scan selection orchestrator."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import logging
import re
from typing import Literal

import polars as pl

from ..modalities.base import ScanInfo
from ..modalities.dwi import DWIHandler
from ..modalities.flair import FLAIRHandler
from ..pet.handler import PETHandler
from ..modalities.t1 import T1Handler
from .csv_loader import CSVLoader
from .retired_sessions import RetiredKey, normalize_key
from .visit_mapper import VisitMapper

logger = logging.getLogger(__name__)

Modality = Literal[
    "T1",
    "FLAIR",
    "DWI",
    "PET_FDG",
    "PET_AV45",
    "PET_FBB",
    "PET_AV1451",
    "PET_PIB",
]

ALL_MODALITIES: list[Modality] = [
    "T1",
    "FLAIR",
    "DWI",
    "PET_FDG",
    "PET_AV45",
    "PET_FBB",
    "PET_AV1451",
    "PET_PIB",
]

VisitMatchMode = Literal["session_driven", "scan_driven_dxsum"]
SessionMatchPolicy = Literal["same_session_neg7_post90", "nearest_session_180d"]

POST_SCAN_MAX_DAYS = 90
SAME_SESSION_MAX_NEGATIVE_DAYS = 7

# Default half-width (days) of the symmetric window for the nearest-session
# policy: a scan is assigned to its nearest visit anchor within +/- this many
# days, with no directional constraint. Configurable per-run via
# ``ScanSelector(nearest_window_days=...)``.
NEAREST_SESSION_MAX_DAYS = 180


@dataclass(frozen=True)
class VisitAnchor:
    exam_date: date
    viscode: str
    month: int


class ScanSelector:
    """Select best scans based on ADNI QC criteria."""

    def __init__(
        self,
        csv_loader: CSVLoader,
        visit_match_mode: VisitMatchMode,
        session_match_policy: SessionMatchPolicy,
        include_legacy_sessions: bool = False,
        nearest_window_days: int = NEAREST_SESSION_MAX_DAYS,
        retired_sessions: set[RetiredKey] | None = None,
    ):
        """
        Initialize scan selector.

        Args:
            csv_loader: Loaded ADNI CSV metadata
            visit_match_mode: How scans map to BIDS sessions (structural)
            session_match_policy: Scan→exam date-matching policy used for
                session assignment (structural; does not emit a diagnosis label)
            include_legacy_sessions: Allow scan-driven fallback to legacy visit months
            nearest_window_days: Half-width (days) of the symmetric window for the
                ``nearest_session_180d`` policy (ignored by other policies)

        Note: scanner/field-strength/manufacturer/phase selection is a
        cohort-selection concern applied downstream in the manifest/cohort
        build, not here. This selector converts every scan it can resolve.
        """
        self.csv_loader = csv_loader
        self.visit_match_mode: VisitMatchMode = visit_match_mode
        self.session_match_policy: SessionMatchPolicy = session_match_policy
        self.include_legacy_sessions = include_legacy_sessions
        self.nearest_window_days = nearest_window_days
        self.retired_sessions = retired_sessions or set()
        self._visit_anchor_cache: dict[str, list[VisitAnchor]] = {}
        # Aggregate drop accounting for scan-driven selection (reset per run).
        self._candidate_count = 0
        self._drop_count = 0

        # Initialize modality handlers
        self._handlers = {
            "T1": T1Handler(),
            "FLAIR": FLAIRHandler(),
            "DWI": DWIHandler(),
            "PET_FDG": PETHandler("FDG"),
            "PET_AV45": PETHandler("AV45"),
            "PET_FBB": PETHandler("FBB"),
            "PET_AV1451": PETHandler("AV1451"),
            "PET_PIB": PETHandler("PIB"),
        }

    def select_scans(
        self,
        subject_id: str,
        viscode: str,
        modalities: list[Modality] | None = None,
    ) -> list[ScanInfo]:
        """
        Select scans for a subject/session across all requested modalities.

        Args:
            subject_id: ADNI PTID
            viscode: Visit code
            modalities: List of modalities to select (default: all)

        Returns:
            List of selected ScanInfo objects
        """
        if modalities is None:
            modalities = list(ALL_MODALITIES)
        if normalize_key(subject_id, viscode) in self.retired_sessions:
            logger.info("Skipping retired ADNI session before modality selection: %s %s", subject_id, viscode)
            return []

        selected_scans: list[ScanInfo] = []

        for modality in modalities:
            try:
                scans = self._select_modality(subject_id, viscode, modality)
                selected_scans.extend(scans)
            except Exception as e:
                logger.warning(f"Error selecting {modality} for {subject_id} {viscode}: {e}")

        return selected_scans

    def _select_modality(
        self,
        subject_id: str,
        viscode: str,
        modality: Modality,
    ) -> list[ScanInfo]:
        """Select scans for a single modality."""
        handler = self._handlers.get(modality)
        if handler is None:
            logger.warning(f"No handler for modality: {modality}")
            return []

        # Get appropriate data source and QC dataframe
        if modality.startswith("PET_"):
            data_df = self.csv_loader.get_pet_meta()
            if data_df is None:
                logger.debug(f"No PET image index available for {modality}")
                return []

            tracer = modality.split("_")[1]
            qc_df = self._get_pet_qc(tracer)
        elif modality == "T1":
            data_df = self.csv_loader.get_mprage_meta()
            if data_df is None:
                logger.debug("No MPRAGEMETA available for T1")
                return []
            qc_df = self._get_mri_qc()
        elif modality == "FLAIR":
            data_df = self.csv_loader.get_mri_list()
            qc_df = self._get_mri_qc()
        else:
            data_df = self.csv_loader.get_mri_list()
            qc_df = self._get_mri_qc()

        if data_df.is_empty():
            return []

        return handler.select_scans(
            subject_id,
            viscode,
            data_df,
            qc_df,
            self.csv_loader.get_visit_reference(),
        )

    def _get_mri_qc(self):
        """Get combined MRI QC dataframe."""
        qc_dfs = []

        qc = self.csv_loader.get_mri_qc()
        if qc is not None:
            qc_dfs.append(qc)

        qc_adni3 = self.csv_loader.get_mri_qc_adni3()
        if qc_adni3 is not None:
            qc_dfs.append(qc_adni3)

        if not qc_dfs:
            return None

        if len(qc_dfs) == 1:
            return qc_dfs[0]

        # Concatenate QC dataframes (align columns)
        common_cols = set(qc_dfs[0].columns)
        for df in qc_dfs[1:]:
            common_cols &= set(df.columns)

        aligned = [df.select(sorted(common_cols)) for df in qc_dfs]
        return pl.concat(aligned, how="vertical_relaxed")

    def _get_pet_qc(self, tracer: str):
        """Get tracer-specific PET QC dataframe."""
        qc_dfs = []

        # General PET QC
        pet_qc = self.csv_loader.get_pet_qc()
        if pet_qc is not None:
            if "PASS" in pet_qc.columns:
                pet_qc = pet_qc.filter(pl.col("PASS") == 1)
            qc_dfs.append(pet_qc)

        petc3 = self.csv_loader.get_petc3()
        if petc3 is not None:
            if "SCANQLTY" in petc3.columns:
                petc3 = petc3.filter(pl.col("SCANQLTY") == 1)
            if "SCANDATE" in petc3.columns and "EXAMDATE" not in petc3.columns:
                petc3 = petc3.with_columns(pl.col("SCANDATE").alias("EXAMDATE"))
            qc_dfs.append(petc3)

        if tracer in {"AV45", "FBB", "PIB"}:
            amy_qc = self.csv_loader.get_amy_qc()
            if amy_qc is not None:
                if "SCANQLTY" in amy_qc.columns:
                    amy_qc = amy_qc.filter(pl.col("SCANQLTY") == 1)
                if "SCANDATE" in amy_qc.columns and "EXAMDATE" not in amy_qc.columns:
                    amy_qc = amy_qc.with_columns(pl.col("SCANDATE").alias("EXAMDATE"))
                qc_dfs.append(amy_qc)

        # Tracer-specific QC
        if tracer == "AV45":
            av45_qc = self.csv_loader.get_av45_qc()
            if av45_qc is not None:
                qc_dfs.append(av45_qc)
        elif tracer == "FBB":
            fbb_qc = self.csv_loader.get_fbb_qc()
            if fbb_qc is not None:
                qc_dfs.append(fbb_qc)
        elif tracer in ["AV1451", "TAU"]:
            tau_qc = self.csv_loader.get_tau_qc()
            if tau_qc is not None:
                qc_dfs.append(tau_qc)

        if not qc_dfs:
            return None

        if len(qc_dfs) == 1:
            return qc_dfs[0]

        # Concatenate with column alignment
        common_cols = set(qc_dfs[0].columns)
        for df in qc_dfs[1:]:
            common_cols &= set(df.columns)

        if not common_cols:
            return qc_dfs[0]

        aligned = [df.select(sorted(common_cols)) for df in qc_dfs]
        return pl.concat(aligned, how="vertical_relaxed")

    def select_all_subjects(
        self,
        modalities: list[Modality] | None = None,
        subjects_list: list[str] | None = None,
    ) -> list[ScanInfo]:
        """
        Select scans for all subjects and sessions.

        Args:
            modalities: List of modalities to select
            subjects_list: Optional list of PTIDs to process

        Returns:
            List of all selected ScanInfo objects
        """
        if subjects_list is None:
            subjects_list = self.csv_loader.get_subjects()

        if self.visit_match_mode == "scan_driven_dxsum":
            return self._select_all_subjects_scan_driven(modalities, subjects_list)

        all_scans: list[ScanInfo] = []

        for subject_id in subjects_list:
            sessions = self.csv_loader.get_subject_sessions(subject_id)

            for viscode in sessions:
                scans = self.select_scans(subject_id, viscode, modalities)
                all_scans.extend(scans)

        logger.info(f"Selected {len(all_scans)} scans for {len(subjects_list)} subjects")
        return all_scans

    def _select_all_subjects_scan_driven(
        self,
        modalities: list[Modality] | None,
        subjects_list: list[str],
    ) -> list[ScanInfo]:
        if modalities is None:
            modalities = list(ALL_MODALITIES)

        self._candidate_count = 0
        self._drop_count = 0

        all_scans: list[ScanInfo] = []

        for subject_id in subjects_list:
            subject_scans: list[ScanInfo] = []
            for modality in modalities:
                subject_scans.extend(self._select_subject_modality_scan_driven(subject_id, modality))

            all_scans.extend(subject_scans)

        logger.info(
            "Selected %d scans for %d subjects (visit_match_mode=%s)",
            len(all_scans),
            len(subjects_list),
            self.visit_match_mode,
        )
        if self._candidate_count:
            drop_pct = 100.0 * self._drop_count / self._candidate_count
            logger.info(
                "Dropped %d/%d candidate scans (%.1f%%) — no session anchor within "
                "the matching window (policy=%s)",
                self._drop_count,
                self._candidate_count,
                drop_pct,
                self.session_match_policy,
            )
        return all_scans

    def _select_subject_modality_scan_driven(
        self,
        subject_id: str,
        modality: Modality,
    ) -> list[ScanInfo]:
        handler = self._handlers.get(modality)
        if handler is None:
            return []

        if modality == "T1":
            data_df = self.csv_loader.get_mprage_meta()
            if data_df is None or data_df.is_empty():
                return []
            subj_df = data_df.filter(pl.col("SubjectID") == subject_id)
            if subj_df.is_empty():
                return []
            date_col = self._first_available_col(subj_df.columns, ["ScanDate", "SCANDATE", "EXAMDATE"])
            qc_df = self._get_mri_qc()
        elif modality == "FLAIR":
            data_df = self.csv_loader.get_mri_list()
            if data_df.is_empty():
                return []
            subj_df = data_df.filter(pl.col("SUBJECT") == subject_id)
            if subj_df.is_empty():
                return []
            date_col = self._first_available_col(subj_df.columns, ["SCANDATE", "ScanDate", "EXAMDATE"])
            qc_df = self._get_mri_qc()
        elif modality == "DWI":
            data_df = self.csv_loader.get_mri_list()
            if data_df.is_empty():
                return []
            subj_df = data_df.filter(pl.col("SUBJECT") == subject_id)
            if subj_df.is_empty():
                return []
            date_col = self._first_available_col(subj_df.columns, ["SCANDATE", "ScanDate", "EXAMDATE"])
            qc_df = self._get_mri_qc()
        elif modality.startswith("PET_"):
            data_df = self.csv_loader.get_pet_meta()
            if data_df is None or data_df.is_empty():
                return []
            subj_df = data_df.filter(pl.col("Subject") == subject_id)
            if subj_df.is_empty():
                return []
            date_col = self._first_available_col(subj_df.columns, ["Scan Date", "SCANDATE", "EXAMDATE"])
            tracer = modality.split("_")[1]
            qc_df = self._get_pet_qc(tracer)
        else:
            return []

        if date_col is None:
            return []

        enriched_rows = self._assign_candidates_to_viscodes(
            subject_id=subject_id,
            rows=subj_df.iter_rows(named=True),
            date_col=date_col,
        )
        # Retired membership is a Stage-A gate. Assignment may be needed to
        # identify a scan-driven session, but no modality handler/QC selection
        # is run for the retired session itself.
        enriched_rows = [
            row
            for row in enriched_rows
            if normalize_key(subject_id, str(row.get("_assigned_viscode", "")))
            not in self.retired_sessions
        ]

        grouped_rows: dict[str, list[dict]] = {}
        for row in enriched_rows:
            viscode = str(row["_assigned_viscode"])
            grouped_rows.setdefault(viscode, []).append(row)

        if not grouped_rows:
            return []

        selected: list[ScanInfo] = []

        for viscode in sorted(grouped_rows.keys()):
            candidate_df = pl.DataFrame(grouped_rows[viscode])
            if modality == "T1":
                chosen = self._handlers["T1"].select_scans_from_candidates(
                    subject_id,
                    viscode,
                    candidate_df,
                    qc_df,
                )
            elif modality == "FLAIR":
                chosen = self._handlers["FLAIR"].select_scans_from_candidates(
                    subject_id,
                    viscode,
                    candidate_df,
                    qc_df,
                )
            elif modality == "DWI":
                chosen = self._handlers["DWI"].select_scans_from_candidates(
                    subject_id,
                    viscode,
                    candidate_df,
                    qc_df,
                )
            elif modality.startswith("PET_"):
                chosen = handler.select_scans_from_candidates(
                    subject_id,
                    viscode,
                    candidate_df,
                    qc_df,
                )
            else:
                chosen = []
            selected.extend(chosen)

        return selected

    def _assign_candidates_to_viscodes(
        self,
        subject_id: str,
        rows,
        date_col: str,
    ) -> list[dict]:
        # Parse all rows first so we can report counts at every drop point.
        parsed_rows = []
        for row in rows:
            scan_date = self._parse_scan_date_value(row.get(date_col))
            if scan_date is None:
                continue
            parsed_rows.append((scan_date, dict(row)))
        parsed_rows.sort(key=lambda item: item[0])

        self._candidate_count += len(parsed_rows)

        anchors = self._get_visit_anchors(subject_id)
        if not anchors:
            if parsed_rows:
                self._drop_count += len(parsed_rows)
                logger.warning(
                    "drop %s: no session anchors found — %d candidate scan(s) will not be converted",
                    subject_id,
                    len(parsed_rows),
                )
            return []

        if self.session_match_policy == "nearest_session_180d":
            return self._assign_candidates_nearest(subject_id, parsed_rows, anchors)

        assigned_rows: list[dict] = []
        last_month = -1
        for scan_date, row in parsed_rows:
            visit_month = self._parse_month_from_scan_row(row)
            has_visit_month_anchor = False
            if visit_month is not None:
                has_visit_month_anchor = any(anchor.month == visit_month for anchor in anchors)

            assignment = self._choose_anchor_for_scan(anchors, scan_date, visit_month, last_month)
            if assignment is not None:
                anchor, delta_days = assignment
                window = self._window_from_delta(delta_days)
                if window is None:
                    logger.debug(
                        "drop %s scan %s: anchor found but _window_from_delta returned None (delta=%d days)",
                        subject_id, scan_date, delta_days,
                    )
                    assignment = None
                elif anchor.month < last_month:
                    logger.debug(
                        "drop %s scan %s: anchor month %d earlier than last assigned month %d (out-of-order)",
                        subject_id, scan_date, anchor.month, last_month,
                    )
                    assignment = None
                else:
                    last_month = anchor.month
                    row["_assigned_viscode"] = anchor.viscode
                    row["_assigned_month"] = anchor.month
                    row["_match_window"] = window
                    row["_match_delta_days"] = delta_days
                    row["_match_window_rank"] = self._window_rank(window)
                    row["_match_confidence"] = self._window_confidence(window)
                    row["_assignment_reason"] = (
                        "same_session_neg7_to_post90"
                        if int(delta_days) < 0
                        else "post_scan_90d"
                    )
                    assigned_rows.append(row)
                    continue

            if (
                self.include_legacy_sessions
                and visit_month is not None
                and not has_visit_month_anchor
            ):
                assigned_month = visit_month
                assigned_viscode = self._month_to_viscode(assigned_month)

                row["_assigned_viscode"] = assigned_viscode
                row["_assigned_month"] = assigned_month
                row["_match_window"] = "VISIT"
                row["_match_delta_days"] = 0
                row["_match_window_rank"] = self._window_rank("VISIT")
                row["_match_confidence"] = "high"
                row["_assignment_reason"] = "mri_visit_month"
                assigned_rows.append(row)
            else:
                image_id = (
                    row.get("ImageUID")
                    or row.get("IMAGEUID")
                    or row.get("IMAGEID")
                    or row.get("Image Data ID")
                    or "unknown"
                )
                self._drop_count += 1
                logger.warning(
                    "drop %s scan %s (image %s): no session anchor within window — scan will not be converted",
                    subject_id, scan_date, image_id,
                )

        return self._dedupe_assigned_rows(assigned_rows)

    def _assign_candidates_nearest(
        self,
        subject_id: str,
        parsed_rows: list[tuple[date, dict]],
        anchors: list[VisitAnchor],
    ) -> list[dict]:
        """Assign each scan to its nearest visit anchor within +/- the window.

        Nearest-match only: no directional or monotonicity constraint. A scan is
        dropped only when no anchor falls within +/- ``self.nearest_window_days``.
        """
        assigned_rows: list[dict] = []
        for scan_date, row in parsed_rows:
            assignment = self._choose_anchor_nearest(anchors, scan_date)
            if assignment is None:
                self._drop_count += 1
                image_id = (
                    row.get("ImageUID")
                    or row.get("IMAGEUID")
                    or row.get("IMAGEID")
                    or row.get("Image Data ID")
                    or "unknown"
                )
                logger.warning(
                    "drop %s scan %s (image %s): no session anchor within +/-%dd — "
                    "scan will not be converted",
                    subject_id, scan_date, image_id, self.nearest_window_days,
                )
                continue

            anchor, delta_days = assignment
            window = self._nearest_window_label(delta_days)
            row["_assigned_viscode"] = anchor.viscode
            row["_assigned_month"] = anchor.month
            row["_match_window"] = window
            row["_match_delta_days"] = delta_days
            row["_match_window_rank"] = self._window_rank(window)
            row["_match_confidence"] = self._window_confidence(window)
            row["_assignment_reason"] = "nearest_session"
            assigned_rows.append(row)

        return self._dedupe_assigned_rows(assigned_rows)

    def _choose_anchor_nearest(
        self,
        anchors: list[VisitAnchor],
        scan_date: date,
    ) -> tuple[VisitAnchor, int] | None:
        """Return (anchor, signed_delta_days) for the nearest in-window anchor.

        signed_delta = anchor.exam_date - scan_date (negative = anchor before
        scan). Ties on absolute distance prefer the post-scan anchor, then the
        earlier visit month, for determinism.
        """
        best_key: tuple[int, int, int] | None = None
        best: tuple[VisitAnchor, int] | None = None
        for anchor in anchors:
            signed_delta = (anchor.exam_date - scan_date).days
            if abs(signed_delta) > self.nearest_window_days:
                continue
            key = (abs(signed_delta), 0 if signed_delta >= 0 else 1, anchor.month)
            if best_key is None or key < best_key:
                best_key = key
                best = (anchor, signed_delta)
        return best

    def _nearest_window_label(self, delta_days: int) -> str:
        """Coarse confidence band for a nearest-session match (informational)."""
        absolute_days = abs(delta_days)
        if absolute_days <= POST_SCAN_MAX_DAYS:
            return "W1"
        return "W2"

    def _choose_anchor_for_scan(
        self,
        anchors: list[VisitAnchor],
        scan_date: date,
        visit_month: int | None,
        min_month: int,
    ) -> tuple[VisitAnchor, int] | None:
        if self.session_match_policy != "same_session_neg7_post90":
            raise ValueError(f"Unsupported session match policy: {self.session_match_policy}")

        same_session: list[tuple[int, VisitAnchor]] = []
        post_or_same: list[tuple[int, VisitAnchor]] = []
        for anchor in anchors:
            if anchor.month < min_month:
                continue

            signed_delta_days = (anchor.exam_date - scan_date).days
            if signed_delta_days > POST_SCAN_MAX_DAYS:
                continue

            if visit_month is not None and anchor.month == visit_month:
                if signed_delta_days >= -SAME_SESSION_MAX_NEGATIVE_DAYS:
                    same_session.append((signed_delta_days, anchor))

            if signed_delta_days >= 0:
                post_or_same.append((signed_delta_days, anchor))

        if same_session:
            same_session.sort(key=lambda item: (abs(item[0]), item[0] < 0, item[1].month))
            signed_delta, anchor = same_session[0]
            return anchor, signed_delta

        if post_or_same:
            post_or_same.sort(key=lambda item: (item[0], item[1].month))
            signed_delta, anchor = post_or_same[0]
            return anchor, signed_delta

        return None

    def _dedupe_assigned_rows(self, rows: list[dict]) -> list[dict]:
        best_by_image: dict[str, dict] = {}
        for row in rows:
            image_key = self._image_key(row)
            current = best_by_image.get(image_key)
            if current is None:
                best_by_image[image_key] = row
                continue

            current_rank = (
                int(current.get("_match_window_rank", 99)),
                abs(int(current.get("_match_delta_days", 99999))),
                int(current.get("_assigned_month", 99999)),
            )
            row_rank = (
                int(row.get("_match_window_rank", 99)),
                abs(int(row.get("_match_delta_days", 99999))),
                int(row.get("_assigned_month", 99999)),
            )
            if row_rank < current_rank:
                best_by_image[image_key] = row

        out = list(best_by_image.values())
        out.sort(
            key=lambda row: (
                int(row.get("_assigned_month", 99999)),
                abs(int(row.get("_match_delta_days", 99999))),
            )
        )
        return out

    @staticmethod
    def _image_key(row: dict) -> str:
        image_uid = row.get("ImageUID") or row.get("IMAGEUID") or row.get("IMAGEID")
        series_id = row.get("SeriesID") or row.get("SERIESID")
        if image_uid:
            return f"image:{image_uid}"
        if series_id:
            return f"series:{series_id}"
        return f"fallback:{hash(tuple(sorted((str(k), str(v)) for k, v in row.items())))}"

    @staticmethod
    def _window_from_delta(delta_days: int) -> str | None:
        absolute_days = abs(delta_days)
        if absolute_days <= POST_SCAN_MAX_DAYS:
            return "W1"
        return None

    @staticmethod
    def _window_rank(window: str) -> int:
        if window == "VISIT":
            return -1
        if window == "W1":
            return 0
        if window == "W2":
            return 1
        if window == "W3":
            return 2
        return 9

    @staticmethod
    def _month_to_viscode(month: int) -> str:
        if month == 0:
            return "bl"
        if month < 100:
            return f"m{month:02d}"
        return f"m{month}"

    @staticmethod
    def _parse_month_from_scan_row(row: dict) -> int | None:
        visit_value = None
        for key in ("Visit", "VISIT", "VISCODE2", "VISCODE"):
            if key in row and row[key] is not None:
                visit_value = str(row[key]).strip()
                if visit_value:
                    break
        if not visit_value:
            return None

        lower = visit_value.lower()
        if VisitMapper.is_valid_viscode(lower):
            return VisitMapper.viscode_to_months(lower)

        if "screen" in lower or "baseline" in lower:
            return 0

        month_match = re.search(r"month\s+(\d+)", lower)
        if month_match:
            return int(month_match.group(1))

        year_match = re.search(r"year\s+(\d+)", lower)
        if year_match:
            return int(year_match.group(1)) * 12

        return None

    @staticmethod
    def _window_confidence(window: str) -> str:
        if window == "W1":
            return "high"
        if window == "W2":
            return "medium"
        if window == "W3":
            return "low"
        return "unresolved"

    def _get_visit_anchors(self, subject_id: str) -> list[VisitAnchor]:
        """Build per-subject visit anchors (exam dates) for session assignment.

        REGISTRY is the primary timeline source (broader coverage: ~1,270 more
        subjects than DXSUM); DXSUM supplements any visit month REGISTRY does not
        date. Names still say "dxsum" pending the planned REGISTRY rename.
        """
        cached = self._visit_anchor_cache.get(subject_id)
        if cached is not None:
            return cached

        # Primary: REGISTRY. Supplement: DXSUM for months REGISTRY lacks.
        anchors, undated_months = self._collect_anchor_rows(self._registry_rows(subject_id))
        dx_anchors, dx_undated = self._collect_anchor_rows(self._dxsum_rows(subject_id))

        anchors = self._dedupe_anchors_by_month(anchors)
        have_months = {anchor.month for anchor in anchors}

        for anchor in dx_anchors:
            if anchor.month not in have_months:
                anchors.append(anchor)
                have_months.add(anchor.month)
        anchors = self._dedupe_anchors_by_month(anchors)
        have_months = {anchor.month for anchor in anchors}

        for month, viscode_token in (undated_months + dx_undated):
            if month in have_months:
                continue
            inferred_date = self._infer_anchor_date(month, anchors)
            if inferred_date is None:
                continue
            anchors.append(
                VisitAnchor(exam_date=inferred_date, viscode=viscode_token, month=month)
            )
            have_months.add(month)

        anchors = self._dedupe_anchors_by_month(anchors)
        anchors.sort(key=lambda item: item.exam_date)
        self._visit_anchor_cache[subject_id] = anchors
        return anchors

    def _dxsum_rows(self, subject_id: str):
        dxsum = self.csv_loader.get_dxsum()
        if dxsum is None or "PTID" not in dxsum.columns:
            return []
        return dxsum.filter(pl.col("PTID") == subject_id).iter_rows(named=True)

    def _registry_rows(self, subject_id: str):
        registry = self.csv_loader.get_registry()
        if registry is None or "PTID" not in registry.columns:
            return []
        return registry.filter(pl.col("PTID") == subject_id).iter_rows(named=True)

    @staticmethod
    def _collect_anchor_rows(rows) -> tuple[list[VisitAnchor], list[tuple[int, str]]]:
        """Parse visit rows into dated anchors and (month, viscode) undated pairs.

        Shared by REGISTRY and DXSUM; both expose VISCODE/VISCODE2/EXAMDATE.
        """
        anchors: list[VisitAnchor] = []
        undated_months: list[tuple[int, str]] = []
        for row in rows:
            exam_date = ScanSelector._parse_scan_date_value(row.get("EXAMDATE"))
            viscode2 = str(row.get("VISCODE2") or "").strip().lower()
            viscode = str(row.get("VISCODE") or "").strip().lower()

            chosen = None
            if viscode2 and VisitMapper.is_valid_viscode(viscode2):
                chosen = viscode2
            elif viscode and VisitMapper.is_valid_viscode(viscode):
                chosen = viscode

            if chosen is None:
                continue

            month = VisitMapper.viscode_to_months(chosen)
            if exam_date is None:
                undated_months.append((month, chosen))
                continue

            anchors.append(VisitAnchor(exam_date=exam_date, viscode=chosen, month=month))
        return anchors, undated_months

    @staticmethod
    def _dedupe_anchors_by_month(anchors: list[VisitAnchor]) -> list[VisitAnchor]:
        by_month: dict[int, VisitAnchor] = {}
        for anchor in anchors:
            existing = by_month.get(anchor.month)
            if existing is None:
                by_month[anchor.month] = anchor
                continue

            existing_priority = ScanSelector._viscode_priority(existing.viscode)
            candidate_priority = ScanSelector._viscode_priority(anchor.viscode)
            if candidate_priority < existing_priority:
                by_month[anchor.month] = anchor
                continue
            if candidate_priority == existing_priority and anchor.exam_date < existing.exam_date:
                by_month[anchor.month] = anchor
        return list(by_month.values())

    @staticmethod
    def _viscode_priority(viscode: str) -> int:
        code = VisitMapper.normalize_viscode(viscode)
        if code == "bl":
            return 0
        if code == "init":
            return 1
        if code in {"sc", "scmri"}:
            return 2
        if code == "uns1":
            return 3
        if code.startswith("m"):
            return 4
        if code.startswith("y"):
            return 5
        return 9

    @staticmethod
    def _infer_anchor_date(month: int, known_anchors: list[VisitAnchor]) -> date | None:
        if not known_anchors:
            return None

        lower = [a for a in known_anchors if a.month < month]
        upper = [a for a in known_anchors if a.month > month]

        if lower and upper:
            lo = max(lower, key=lambda a: a.month)
            hi = min(upper, key=lambda a: a.month)
            span = hi.month - lo.month
            if span > 0:
                pos = (month - lo.month) / span
                delta_days = (hi.exam_date - lo.exam_date).days
                return lo.exam_date + timedelta(days=round(delta_days * pos))

        if lower:
            lo = max(lower, key=lambda a: a.month)
            offset_months = month - lo.month
            return lo.exam_date + timedelta(days=round(offset_months * 30.4375))

        if upper:
            hi = min(upper, key=lambda a: a.month)
            offset_months = hi.month - month
            return hi.exam_date - timedelta(days=round(offset_months * 30.4375))

        # No dated anchor strictly before or after `month`: every known anchor
        # sits on `month` itself, so there is nothing to extrapolate from.
        return None

    @staticmethod
    def _parse_scan_date_value(value: object) -> date | None:
        if value is None:
            return None
        if isinstance(value, date):
            return value

        text = str(value).strip()
        if not text:
            return None

        for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d-%b-%Y"):
            try:
                return datetime.strptime(text, fmt).date()
            except ValueError:
                continue
        return None

    @staticmethod
    def _first_available_col(columns: list[str], candidates: list[str]) -> str | None:
        for col in candidates:
            if col in columns:
                return col
        return None
