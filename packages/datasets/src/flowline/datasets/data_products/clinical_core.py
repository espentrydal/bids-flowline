"""Cohort-neutral normalized clinical core schema, validator, and TSV writer.

Every cohort with clinical records projects its raw spreadsheets into this one
tabular schema so shared evaluation and manifest code never branches on raw
cohort column names. Acquisition and QC tables remain strictly free of
demographics, diagnoses, and dates; clinical evaluation joins this table on
demand via ``evaluate_dataset``.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import re
from pathlib import Path
from typing import Any

CLINICAL_CORE_COLUMNS: tuple[str, ...] = (
    "source_dataset",
    "site",
    "subject_id",
    "session_id",
    "visit_code",
    "sex",
    "age",
    "diagnosis_raw",
    "diagnosis_coarse",
    "visit_date",
    "scan_date",
    "approval_status",
    "clinical_source",
)

SUBJECT_ID_RE = re.compile(r"^sub-[A-Za-z0-9]+$")
SESSION_ID_RE = re.compile(r"^ses-[A-Za-z0-9]+$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

VALID_SEX = frozenset({"", "M", "F", "O", "U"})
VALID_DIAGNOSIS_COARSE = frozenset(
    {"", "cn", "mci", "ad", "dlb", "dementia_other", "other", "unknown"}
)
VALID_APPROVAL_STATUS = frozenset({"", "approved", "unapproved", "not_applicable"})


class ClinicalCoreError(ValueError):
    """A normalized clinical core TSV violates the cohort-neutral contract."""


def _validate_iso_date(value: str, field_name: str, context: str) -> None:
    if not value:
        return
    if not ISO_DATE_RE.fullmatch(value):
        raise ClinicalCoreError(f"{context}:{field_name} must be YYYY-MM-DD: {value!r}")
    try:
        dt.date.fromisoformat(value)
    except ValueError as exc:
        raise ClinicalCoreError(f"{context}:{field_name} is not a valid calendar date: {value!r}") from exc


def validate_clinical_core(path: Path) -> dict[str, Any]:
    """Validate one normalized clinical core TSV and return non-identifying counts."""
    try:
        handle = path.open("r", encoding="utf-8", newline="")
    except FileNotFoundError as exc:
        raise ClinicalCoreError(f"missing clinical core table: {path}") from exc

    with handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != list(CLINICAL_CORE_COLUMNS):
            raise ClinicalCoreError(
                f"{path.name}: header must equal {list(CLINICAL_CORE_COLUMNS)}"
            )
        rows = list(reader)

    if not rows:
        raise ClinicalCoreError(f"{path.name}: clinical core table must not be empty")

    seen_keys: set[tuple[str, str, str, str]] = set()
    subjects: set[str] = set()
    for index, row in enumerate(rows, start=2):
        context = f"{path.name}:{index}"
        if None in row or any(
            v is None or "\n" in v or "\t" in v for v in row.values()
        ):
            raise ClinicalCoreError(f"{context}: malformed row or embedded control characters")

        source_dataset = row["source_dataset"].strip()
        if not source_dataset:
            raise ClinicalCoreError(f"{context}:source_dataset must be non-empty")

        subject_id = row["subject_id"].strip()
        if not SUBJECT_ID_RE.fullmatch(subject_id):
            raise ClinicalCoreError(f"{context}:subject_id must match ^sub-[A-Za-z0-9]+$")
        subjects.add(subject_id)

        session_id = row["session_id"].strip()
        if session_id and not SESSION_ID_RE.fullmatch(session_id):
            raise ClinicalCoreError(f"{context}:session_id must be empty or match ^ses-[A-Za-z0-9]+$")

        visit_code = row["visit_code"].strip()
        key = (source_dataset, subject_id, session_id, visit_code)
        if key in seen_keys:
            raise ClinicalCoreError(f"{context}:duplicate (source_dataset, subject_id, session_id, visit_code)")
        seen_keys.add(key)

        sex = row["sex"].strip()
        if sex not in VALID_SEX:
            raise ClinicalCoreError(f"{context}:sex must be one of {sorted(VALID_SEX)}: {sex!r}")

        age_text = row["age"].strip()
        if age_text:
            try:
                age_val = float(age_text)
            except ValueError as exc:
                raise ClinicalCoreError(f"{context}:age must be numeric: {age_text!r}") from exc
            if not math.isfinite(age_val) or not (0.0 < age_val < 130.0):
                raise ClinicalCoreError(f"{context}:age out of plausible bounds (0..130): {age_text!r}")

        dx = row["diagnosis_coarse"].strip()
        if dx not in VALID_DIAGNOSIS_COARSE:
            raise ClinicalCoreError(
                f"{context}:diagnosis_coarse must be one of {sorted(VALID_DIAGNOSIS_COARSE)}: {dx!r}"
            )

        _validate_iso_date(row["visit_date"].strip(), "visit_date", context)
        _validate_iso_date(row["scan_date"].strip(), "scan_date", context)

        approval = row["approval_status"].strip()
        if approval not in VALID_APPROVAL_STATUS:
            raise ClinicalCoreError(
                f"{context}:approval_status must be one of {sorted(VALID_APPROVAL_STATUS)}: {approval!r}"
            )

    return {
        "rows": len(rows),
        "subjects": len(subjects),
        "columns": list(CLINICAL_CORE_COLUMNS),
    }


def write_clinical_core(path: Path, rows: list[dict[str, str]]) -> dict[str, Any]:
    """Write normalized clinical core rows sorted deterministically, then validate."""
    normalized: list[dict[str, str]] = []
    for row in rows:
        normalized.append({col: str(row.get(col, "") or "").strip() for col in CLINICAL_CORE_COLUMNS})
    normalized.sort(
        key=lambda r: (
            r["source_dataset"],
            r["subject_id"],
            r["session_id"],
            r["visit_code"],
            r["visit_date"],
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=CLINICAL_CORE_COLUMNS,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(normalized)
    return validate_clinical_core(path)
