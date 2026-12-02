#!/usr/bin/env python3
"""Validate a versioned acquisition-audit report and its release-safe TSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = {
    "record_id",
    "source_dataset",
    "site",
    "subject_id",
    "session_id",
    "modality",
    "audit_status",
    "audit_reason",
}
PROHIBITED_COLUMNS = {
    "dicom_dir",
    "sample_dicom",
    "patient_id",
    "patient_name",
    "patient_id_raw",
    "patient_name_raw",
    "subject_id_source_raw",
}


DEFAULT_SCHEMA = (
    Path(__file__).absolute().parents[1]
    / "contracts"
    / "data-product-acquisition-audit-v1.schema.json"
)


def validate_acquisition_audit(
    report_path: Path, evidence_tsv: Path, schema_path: Path | None = None
) -> dict[str, Any]:
    resolved_schema = schema_path if schema_path is not None else DEFAULT_SCHEMA
    report = json.loads(report_path.read_text(encoding="utf-8"))
    schema = json.loads(resolved_schema.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("acquisition audit report must be a JSON object")
    required = set(schema["required"])
    allowed = set(schema["properties"])
    missing_fields = sorted(required - set(report))
    unknown_fields = sorted(set(report) - allowed)
    if missing_fields or unknown_fields:
        raise ValueError(
            f"acquisition audit report fields invalid: missing={missing_fields} "
            f"unknown={unknown_fields}"
        )
    if isinstance(report["schema_version"], bool) or report["schema_version"] != 1:
        raise ValueError("acquisition audit schema_version must be 1")
    if not isinstance(report["audit_type"], str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9._-]*-v1", report["audit_type"]
    ):
        raise ValueError("acquisition audit audit_type is invalid")
    if not isinstance(report["source_dataset"], str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9._-]*", report["source_dataset"]
    ):
        raise ValueError("acquisition audit source_dataset is invalid")
    if not isinstance(report["outcome"], str) or report["outcome"] not in {
        "valid",
        "invalid",
    }:
        raise ValueError("acquisition audit outcome is invalid")
    if not isinstance(report["valid"], bool):
        raise ValueError("acquisition audit valid must be boolean")
    for field in ("considered_count", "passed_count", "failed_count"):
        value = report[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"acquisition audit {field} must be a nonnegative integer")
    for field, minimum in (("site_counts", 0), ("failure_counts", 1)):
        value = report[field]
        if not isinstance(value, dict) or any(
            not isinstance(key, str)
            or not key
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < minimum
            for key, count in value.items()
        ):
            raise ValueError(f"acquisition audit {field} is invalid")
    errors = report["global_errors"]
    if (
        not isinstance(errors, list)
        or any(not isinstance(error, str) or not error for error in errors)
        or len(errors) != len(set(errors))
    ):
        raise ValueError("acquisition audit global_errors is invalid")
    if report["valid"] != (report["outcome"] == "valid"):
        raise ValueError("acquisition audit outcome and valid disagree")

    with evidence_tsv.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        columns = set(reader.fieldnames or [])
        rows = list(reader)

    missing_columns = sorted(REQUIRED_COLUMNS - columns)
    if missing_columns:
        raise ValueError(f"acquisition audit TSV lacks columns: {missing_columns}")
    prohibited_columns = sorted(PROHIBITED_COLUMNS & columns)
    if prohibited_columns:
        raise ValueError(
            f"acquisition audit TSV exposes prohibited columns: {prohibited_columns}"
        )

    absolute_values = [
        (row_number, column)
        for row_number, row in enumerate(rows, start=2)
        for column, value in row.items()
        if value and Path(value).is_absolute()
    ]
    if absolute_values:
        row_number, column = absolute_values[0]
        raise ValueError(
            f"acquisition audit TSV contains an absolute path at row {row_number}, "
            f"column {column}"
        )

    statuses = Counter(row["audit_status"] for row in rows)
    unknown_statuses = sorted(set(statuses) - {"pass", "fail"})
    if unknown_statuses:
        raise ValueError(f"unknown acquisition audit statuses: {unknown_statuses}")
    if any(
        (row["audit_status"] == "pass" and row["audit_reason"])
        or (row["audit_status"] == "fail" and not row["audit_reason"])
        for row in rows
    ):
        raise ValueError("acquisition audit status and reason disagree")
    if any(not row["record_id"] for row in rows):
        raise ValueError("acquisition audit TSV contains an empty record_id")
    record_ids = [row["record_id"] for row in rows]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("acquisition audit TSV contains duplicate record_id values")
    if any(not row["site"] for row in rows):
        raise ValueError("acquisition audit TSV contains an empty site")
    if any(row["source_dataset"] != report["source_dataset"] for row in rows):
        raise ValueError("acquisition audit TSV source_dataset disagrees with report")

    expected_site_counts = dict(sorted(Counter(row["site"] for row in rows).items()))
    expected_failure_counts = dict(
        sorted(
            Counter(
                reason
                for row in rows
                if row["audit_status"] == "fail"
                for reason in row["audit_reason"].split("; ")
                if reason
            ).items()
        )
    )
    reconciliations = {
        "considered_count": len(rows),
        "passed_count": statuses["pass"],
        "failed_count": statuses["fail"],
        "site_counts": expected_site_counts,
        "failure_counts": expected_failure_counts,
    }
    for field, expected in reconciliations.items():
        if report[field] != expected:
            raise ValueError(
                f"acquisition audit report {field}={report[field]!r} "
                f"does not match TSV {expected!r}"
            )

    should_be_valid = bool(rows) and statuses["fail"] == 0 and not report["global_errors"]
    if report["valid"] != should_be_valid:
        raise ValueError("acquisition audit verdict contradicts TSV/global errors")
    if not report["valid"] or report["outcome"] != "valid":
        raise ValueError(
            f"acquisition audit is not valid: outcome={report['outcome']} "
            f"valid={report['valid']}"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--evidence-tsv", type=Path, required=True)
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA,
    )
    args = parser.parse_args()
    report = validate_acquisition_audit(args.report, args.evidence_tsv, args.schema)
    print(
        f"Acquisition audit {args.report}: outcome={report['outcome']} "
        f"rows={report['considered_count']}"
    )


if __name__ == "__main__":
    main()
