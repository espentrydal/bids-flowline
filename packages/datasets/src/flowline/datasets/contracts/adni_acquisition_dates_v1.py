"""ADNI clinical acquisition-date facts v1. Owned by datasets; mirror unchanged."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

IDENTITY = (
    "source_dataset",
    "acquisition_id",
    "participant_id",
    "session_id",
    "modality",
    "source_ref",
    "source_sha256",
    "series_ref",
)
COLUMNS = (*IDENTITY, "imaging_date", "status", "evidence_json")
TABLE = "data/clinical/acquisition-dates-v1.tsv"
SUMMARY = "metadata/acquisition-date-sources-v1.json"
STATUSES = {"supported", "missing", "conflicting", "identity_unresolved", "invalid"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_identity(row: dict, dataset: str) -> dict:
    return {
        "source_dataset": dataset,
        "modality": row["acquisition_type"],
        **{
            key: row[key]
            for key in IDENTITY
            if key not in {"source_dataset", "modality"}
        },
    }


def validate_rows(rows: list[dict]) -> None:
    seen = set()
    for row in rows:
        if set(row) != set(COLUMNS) or any(
            not isinstance(row[k], str) for k in COLUMNS
        ):
            raise ValueError("acquisition-date facts require exact string columns")
        key = (row["source_dataset"], row["acquisition_id"])
        if key in seen or not re.fullmatch(r"acq-[0-9a-f]{24}", row["acquisition_id"]):
            raise ValueError("duplicate or invalid acquisition-date identity")
        seen.add(key)
        expected = {"adni-mri": {"t1", "dwi"}, "adni-fdg-pet": {"pet"}}
        if row["modality"] not in expected.get(row["source_dataset"], set()):
            raise ValueError("invalid acquisition-date dataset/modality")
        if not re.fullmatch(
            r"sub-ADNI\d{3}S\d+", row["participant_id"]
        ) or not re.fullmatch(r"ses-[A-Za-z0-9]+", row["session_id"]):
            raise ValueError("invalid clinical acquisition identity")
        if not re.fullmatch(r"[0-9a-f]{64}", row["source_sha256"]):
            raise ValueError("source archive SHA-256 required")
        if not re.fullmatch(r"provider-image/[1-9]\d*", row["series_ref"]):
            raise ValueError("native provider-image reference required")
        prefix = "adni-mri/" if row["source_dataset"] == "adni-mri" else "adni-pet/"
        if (
            not row["source_ref"].startswith(prefix)
            or any(part in {"", ".", ".."} for part in row["source_ref"].split("/"))
            or "\\" in row["source_ref"]
        ):
            raise ValueError("normalized ADNI archive source reference required")
        if row["status"] not in STATUSES or bool(row["imaging_date"]) != (
            row["status"] == "supported"
        ):
            raise ValueError("only supported date facts may contain a date")
        if (
            row["imaging_date"]
            and date.fromisoformat(row["imaging_date"]).isoformat()
            != row["imaging_date"]
        ):
            raise ValueError("ISO calendar acquisition date required")
        evidence = json.loads(row["evidence_json"])
        if not isinstance(evidence, list) or any(
            not isinstance(item, dict)
            or set(item) != {"source", "locator"}
            or item["source"] not in {"mri_index", "pet_accounting"}
            or not isinstance(item["locator"], str)
            or not item["locator"]
            for item in evidence
        ):
            raise ValueError("invalid acquisition-date evidence locators")
        if row["status"] != "missing" and not evidence:
            raise ValueError("nonmissing facts require source evidence")


def table_bytes(rows: list[dict]) -> bytes:
    validate_rows(rows)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(
        sorted(rows, key=lambda r: (r["source_dataset"], r["acquisition_id"]))
    )
    return stream.getvalue().encode("utf-8")


def load_dates(
    root: Path, expected_summary_sha256: str, dataset: str, manifest_sha256: str
) -> tuple[dict, dict]:
    if sha256(root / SUMMARY) != expected_summary_sha256:
        raise ValueError("acquisition-date summary SHA-256 mismatch")
    summary = json.loads((root / SUMMARY).read_text())
    if (
        summary.get("schema_version") != 1
        or summary.get("artifact_type") != "adni-clinical-acquisition-dates"
        or summary.get("cohort_eligibility_evaluated") is not False
    ):
        raise ValueError("clinical acquisition-date facts v1 required")
    if summary.get("data_class") not in {"local_only", "public_sync"} or summary.get(
        "push_allowed"
    ) is not (summary["data_class"] == "public_sync"):
        raise ValueError("acquisition-date governance mismatch")
    hashes = summary.get("metadata_sources_sha256", {})
    if set(hashes) != {"mri_index", "pet_accounting"} or any(
        not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
        for value in hashes.values()
    ):
        raise ValueError("complete metadata-source SHA-256 pins required")
    if summary.get("table_artifact") != TABLE or sha256(root / TABLE) != summary.get(
        "table_sha256"
    ):
        raise ValueError("acquisition-date table SHA-256 mismatch")
    candidates = summary.get("candidate_sources", {})
    if set(candidates) != {"adni-mri", "adni-fdg-pet"} or any(
        not isinstance(item, dict)
        or not isinstance(item.get("manifest_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", item["manifest_sha256"])
        for item in candidates.values()
    ):
        raise ValueError("both source candidate manifest pins required")
    if (
        summary.get("candidate_sources", {}).get(dataset, {}).get("manifest_sha256")
        != manifest_sha256
    ):
        raise ValueError("date facts are not bound to this candidate manifest")
    with (root / TABLE).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("acquisition-date header mismatch")
        rows = list(reader)
    validate_rows(rows)
    if dict(Counter(row["status"] for row in rows)) != summary.get(
        "date_status_acquisition_counts"
    ):
        raise ValueError("acquisition-date status counts disagree with table")
    return summary, {
        r["acquisition_id"]: r for r in rows if r["source_dataset"] == dataset
    }
