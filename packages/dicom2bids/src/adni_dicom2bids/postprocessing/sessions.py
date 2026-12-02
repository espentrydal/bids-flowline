"""Generate session-level TSV files."""

import json
import logging
from pathlib import Path

import polars as pl  # type: ignore[import-not-found]

from ..metadata.visit_mapper import VisitMapper

logger = logging.getLogger(__name__)


def _map_dxchange_to_diagnosis(value: object) -> int | None:
    try:
        code = int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    if code in {1, 7, 9}:
        return 1
    if code in {2, 4, 8}:
        return 2
    if code in {3, 5, 6}:
        return 3
    return None


def _diagnosis_from_dxsum_row(row: dict) -> int | None:
    phase = str(row.get("PHASE") or "").upper()
    if phase == "ADNI1":
        value = row.get("DXCURREN")
    elif phase in {"ADNIGO", "ADNI2"}:
        return _map_dxchange_to_diagnosis(row.get("DXCHANGE"))
    else:
        value = row.get("DIAGNOSIS")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class SessionsGenerator:
    """Generate session-level TSV files."""

    # Columns to include in sessions.tsv
    COLUMNS = [
        "session_id",
        "clinical_exam_date",
        "diagnosis",
        "mmse",
        "cdr_sum_of_boxes",
    ]

    # Column descriptions for sessions.json
    COLUMN_DESCRIPTIONS = {
        "session_id": {
            "Description": "Session identifier",
        },
        "clinical_exam_date": {
            "Description": "Date of the DXSUM clinical examination used for this session",
        },
        "diagnosis": {
            "Description": "Clinical diagnosis at this session",
            "Levels": {
                "CN": "Cognitively Normal",
                "SMC": "Significant Memory Concern",
                "EMCI": "Early Mild Cognitive Impairment",
                "LMCI": "Late Mild Cognitive Impairment",
                "MCI": "Mild Cognitive Impairment",
                "AD": "Alzheimer's Disease",
                "Dementia": "Dementia (non-AD or unspecified)",
            },
        },
        "mmse": {
            "Description": "Mini-Mental State Examination score",
            "Units": "points (0-30)",
        },
        "cdr_sum_of_boxes": {
            "Description": "Clinical Dementia Rating Sum of Boxes",
        },
    }

    def generate_for_subject(
        self,
        subject_dir: Path,
        dxsum_df: pl.DataFrame,
        mmse_df: pl.DataFrame | None,
        cdr_df: pl.DataFrame | None,
        subject_ptid: str,
    ) -> None:
        """
        Create {subject}_sessions.tsv with session-specific data.

        Args:
            subject_dir: Subject directory (e.g., /bids/sub-ADNI999S0001)
            dxsum_df: DXSUM DataFrame
            mmse_df: MMSE DataFrame (optional)
            cdr_df: CDR DataFrame (optional)
            subject_ptid: Original ADNI PTID
        """
        # Find all session directories
        sessions = [
            d.name
            for d in subject_dir.iterdir()
            if d.is_dir() and d.name.startswith("ses-")
        ]

        if not sessions:
            return

        rows = []
        for ses in sorted(sessions):
            # Map back to VISCODE
            bids_session = ses.replace("ses-", "")
            viscode = VisitMapper.bids_session_to_viscode(bids_session)

            dx_row = self._find_dx(dxsum_df, subject_ptid, viscode)
            mmse_row = self._find_score(mmse_df, subject_ptid, viscode, "MMSCORE")
            cdr_row = self._find_score(cdr_df, subject_ptid, viscode, "CDRSB")

            rows.append(
                {
                    "session_id": ses,
                    "clinical_exam_date": self._safe_get(dx_row, "examdate"),
                    "diagnosis": self._safe_get(dx_row, "dx"),
                    "mmse": self._safe_get(mmse_row, "value"),
                    "cdr_sum_of_boxes": self._safe_get(cdr_row, "value"),
                }
            )

        # Create DataFrame and save
        df = pl.DataFrame(rows)
        df = df.select([c for c in self.COLUMNS if c in df.columns])
        # BIDS requires "n/a" for a missing value, not an empty cell. This was
        # invisible while these columns had no sidecar describing them -- the
        # validator only warned about undefined columns. Once sessions.json
        # declares them, an empty cell is TSV_VALUE_INCORRECT_TYPE, a hard
        # error. ParticipantsGenerator has always done this.
        df = df.fill_null("n/a")

        subject_name = subject_dir.name
        tsv_path = subject_dir / f"{subject_name}_sessions.tsv"
        df.write_csv(tsv_path, separator="\t")
        logger.debug("Generated %s", tsv_path)

    def generate_json_sidecar(self, bids_dir: Path) -> None:
        """Generate sessions.json with column descriptions at dataset level."""
        json_path = bids_dir / "sessions.json"
        with open(json_path, "w") as f:
            json.dump(self.COLUMN_DESCRIPTIONS, f, indent=2)
        logger.info("Generated %s", json_path)

    def _safe_get(self, row: dict | None, *keys) -> str | None:
        """Safely get a value from row dict, trying multiple keys."""
        if row is None:
            return None
        for key in keys:
            if key in row and row[key] is not None:
                val = row[key]
                if isinstance(val, float) and val != val:  # NaN check
                    continue
                return str(val) if val != "" else None
        return None

    def _find_dx(self, dxsum_df: pl.DataFrame, ptid: str, viscode: str) -> dict | None:
        if dxsum_df.is_empty():
            return None
        df = dxsum_df.with_columns(
            viscode=pl.col("VISCODE2").str.to_lowercase(),
            examdate=pl.coalesce([
                pl.col("EXAMDATE").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                pl.col("EXAMDATE").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
            ]),
        )
        match = df.filter(
            (pl.col("PTID") == ptid) & (pl.col("viscode") == viscode.lower())
        ).sort("examdate")
        if match.is_empty():
            return None
        row = match.head(1).to_dicts()[0]
        diagnosis = _diagnosis_from_dxsum_row(row)
        if diagnosis == 1:
            label = "CN"
        elif diagnosis == 2:
            label = "MCI"
        elif diagnosis == 3:
            label = "AD"
        else:
            label = None
        return {
            "examdate": row.get("examdate"),
            "dx": label,
        }

    def _find_score(
        self,
        table: pl.DataFrame | None,
        ptid: str,
        viscode: str,
        score_col: str,
    ) -> dict | None:
        if table is None or table.is_empty():
            return None
        df = table.with_columns(
            viscode=pl.col("VISCODE2").str.to_lowercase(),
            visdate=pl.coalesce([
                pl.col("VISDATE").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                pl.col("VISDATE").str.strptime(pl.Date, "%m/%d/%Y", strict=False),
            ]),
        )
        match = df.filter(
            (pl.col("PTID") == ptid) & (pl.col("viscode") == viscode.lower())
        ).sort("visdate")
        if match.is_empty() or score_col not in match.columns:
            return None
        row = match.head(1).to_dicts()[0]
        return {
            "value": row.get(score_col),
        }
