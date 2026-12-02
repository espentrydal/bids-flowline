"""Visit name matching utilities aligned with Clinica.

The ``_get_preferred_visit_name*`` helpers and the visit-matching window are
ported from Clinica (MIT, Copyright (c) 2016-2026 ARAMIS Lab),
``clinica/converters/adni_to_bids/modality_converters/_visits_utils.py``. See
``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl

from .visit_mapper import VisitMapper

MAX_VISIT_MATCH_DELTA_DAYS = 90


def get_visit_name(
    adnimerge_df: pl.DataFrame,
    mri_list_df: pl.DataFrame,
    subject_id: str,
    viscode: str,
    visit_field: str,
    scandate_field: str,
) -> str | None:
    if adnimerge_df.is_empty() or mri_list_df.is_empty():
        return None

    visit_filter = pl.col("VISCODE").str.to_lowercase() == viscode
    if "VISCODE2" in adnimerge_df.columns:
        visit_filter = visit_filter | (pl.col("VISCODE2").str.to_lowercase() == viscode)

    subj_adni = adnimerge_df.filter((pl.col("PTID") == subject_id) & visit_filter)
    if subj_adni.is_empty():
        return None

    vis_expr = pl.col("VISCODE").cast(pl.Utf8, strict=False).str.to_lowercase()
    priority_expr = pl.when(vis_expr == viscode).then(0)
    if "VISCODE2" in subj_adni.columns:
        vis2_expr = pl.col("VISCODE2").cast(pl.Utf8, strict=False).str.to_lowercase()
        priority_expr = priority_expr.when(vis2_expr == viscode).then(1)
    priority_expr = priority_expr.otherwise(2)

    subj_adni = subj_adni.with_columns(priority_expr.alias("_match_priority")).sort(
        ["_match_priority"]
    )

    origprot = str(subj_adni.get_column("ORIGPROT").head(1).to_list()[0]).upper()
    preferred = _get_preferred_visit_name(origprot, viscode)

    subject_col = None
    for candidate in ("SubjectID", "SUBJECT", "PTID"):
        if candidate in mri_list_df.columns:
            subject_col = candidate
            break

    if subject_col is None:
        return None

    subj_mri = mri_list_df.filter(pl.col(subject_col) == subject_id)
    if subj_mri.is_empty():
        return None

    unique_visits = subj_mri.get_column(visit_field).unique().to_list()
    if preferred in unique_visits:
        return preferred

    target_date = subj_adni.get_column("EXAMDATE").head(1).to_list()[0]
    if not target_date:
        return None

    try:
        target_dt = datetime.strptime(str(target_date), "%Y-%m-%d")
    except ValueError:
        return None

    best_visit = None
    best_delta = None
    for row in subj_mri.select([visit_field, scandate_field]).iter_rows(named=True):
        scan_date = row.get(scandate_field)
        if not scan_date:
            continue
        try:
            scan_dt = datetime.strptime(str(scan_date), "%Y-%m-%d")
        except ValueError:
            continue
        delta = abs((scan_dt - target_dt).days)
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best_visit = row.get(visit_field)

    if best_delta is None or best_visit is None:
        return None

    if best_delta > MAX_VISIT_MATCH_DELTA_DAYS:
        return None

    return best_visit


def _get_preferred_visit_name(study: str, visit_code: str) -> str:
    if "ADNI4" in study:
        return _get_preferred_visit_name_adni3(visit_code)
    if "ADNI3" in study:
        return _get_preferred_visit_name_adni3(visit_code)
    if "ADNI2" in study:
        return _get_preferred_visit_name_adni2(visit_code)
    if "ADNI1" in study:
        return _get_preferred_visit_name_adni1(visit_code)
    if "ADNIGO" in study:
        return _get_preferred_visit_name_adnigo(visit_code)
    return visit_code


def _get_preferred_visit_name_adni3(visit_code: str) -> str:
    month = _parse_month_from_visit_code(visit_code)
    if month is None:
        return visit_code
    if month == 0:
        return "ADNI Screening"
    return f"ADNI3 Year {_parse_year_from_visit_code(visit_code)} Visit"


def _get_preferred_visit_name_adni2(visit_code: str) -> str:
    if visit_code == "bl":
        return "ADNI2 Screening MRI-New Pt"
    if visit_code == "m03":
        return "ADNI2 Month 3 MRI-New Pt"
    if visit_code == "m06":
        return "ADNI2 Month 6-New Pt"
    year = _parse_year_from_visit_code(visit_code)
    if year is None:
        return visit_code
    return f"ADNI2 Year {year} Visit"


def _get_preferred_visit_name_adni1(visit_code: str) -> str:
    if visit_code == "bl":
        return "ADNI Screening"
    if visit_code == "m03":
        return "ADNIGO Month 3 MRI"
    month = _parse_month_from_visit_code(visit_code)
    if month is None:
        return visit_code
    return f"ADNI{'1/' if month < 54 else ''}GO Month {month}"


def _get_preferred_visit_name_adnigo(visit_code: str) -> str:
    if visit_code == "bl":
        return "ADNIGO Screening MRI"
    return _get_preferred_visit_name_adni1(visit_code)


def _parse_year_from_visit_code(visit_code: str) -> int | None:
    month = _parse_month_from_visit_code(visit_code)
    if month is None:
        return None
    return int(month / 12)


def _parse_month_from_visit_code(visit_code: str) -> int | None:
    try:
        return VisitMapper.viscode_to_months(visit_code)
    except ValueError:
        return None
