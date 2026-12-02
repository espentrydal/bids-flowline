"""Validate clinical and downstream v3 candidate tables without image access."""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import date
from pathlib import Path

from flowline.datasets.data_products.validate_release import ContractError

CLINICAL_COLUMNS = ("participant_id", "visit_id", "selected", "reason", "evidence_json", "open_unknowns_json")
DOWNSTREAM_COLUMNS = ("participant_id", "session_id", "acquisition_id", "selected", "reason", "evidence_json", "open_unknowns_json")
CLINICAL_EVIDENCE = {"visit_date", "imaging_date", "diagnosis", "etiology", "identity_match_status", "site", "provider_qc_rating", "provider_scan_type"}
DOWNSTREAM_EVIDENCE = {"upstream_acquisition_id", "expected_derivative"}


def read_payload(path: Path, release: dict) -> list[dict[str, str]]:
    clinical = release["modality"] == "clinical"
    columns = CLINICAL_COLUMNS if clinical else DOWNSTREAM_COLUMNS
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(columns):
            raise ContractError("candidate payload columns do not match stage")
        rows = list(reader)
    if not rows:
        raise ContractError("candidate payload must contain rows")
    pins = {(pin["producer_repository"], pin["release_id"], pin["git_rev"], pin["dvc_hash"])
            for pin in release["upstream_products"]}
    keys = []
    for row in rows:
        if None in row or any(value is None or "\n" in value or "\t" in value for value in row.values()):
            raise ContractError("candidate payload row is malformed")
        key = tuple(row[name] for name in columns[:2 if clinical else 3])
        if not all(key) or (not clinical and not row["acquisition_id"].startswith("acq-")):
            raise ContractError("candidate payload identity is missing")
        keys.append(key)
        if row["selected"] not in {"true", "false"} or not row["reason"]:
            raise ContractError("candidate payload needs a selection and reason")
        try:
            evidence = json.loads(row["evidence_json"])
            unknowns = json.loads(row["open_unknowns_json"])
        except (ValueError, TypeError) as error:
            raise ContractError("candidate payload JSON is invalid") from error
        if not isinstance(unknowns, list) or any(type(item) is not str or not item for item in unknowns) or len(set(unknowns)) != len(unknowns):
            raise ContractError("candidate payload unknowns must be unique non-empty strings")
        if not isinstance(evidence, dict):
            raise ContractError("candidate evidence must be an object")
        for name, value in evidence.items():
            if name not in (CLINICAL_EVIDENCE if clinical else DOWNSTREAM_EVIDENCE) or not isinstance(value, dict) or set(value) != {"value", "source"}:
                raise ContractError("candidate evidence requires typed provenance")
            source = value["source"]
            if not isinstance(source, dict):
                raise ContractError("candidate evidence source requires typed provenance")
            if clinical:
                if set(source) != {"kind", "source_ref", "source_sha256", "locator"} or source["kind"] != "clinical_table" or not re.fullmatch(r"[0-9a-f]{64}", source["source_sha256"]):
                    raise ContractError("clinical evidence requires a source table SHA-256")
                ref = source["source_ref"]
                if not isinstance(ref, str) or ref.startswith("/") or "\\" in ref or any(part in {"", ".", ".."} for part in ref.split("/")):
                    raise ContractError("clinical evidence source_ref must be relative")
            elif set(source) != {"kind", "producer_repository", "release_id", "git_rev", "dvc_hash", "locator"} or source["kind"] != "upstream_candidate" or (source["producer_repository"], source["release_id"], source["git_rev"], source["dvc_hash"]) not in pins:
                raise ContractError("candidate evidence must refer to a pinned upstream candidate")
            if not isinstance(source["locator"], str) or not source["locator"] or source["locator"] != (row["visit_id"] if clinical else row["acquisition_id"]):
                raise ContractError("candidate evidence locator must match row identity")
            datum = value["value"]
            if type(datum) not in (str, int, float, bool) or isinstance(datum, str) and not datum or type(datum) is float and not math.isfinite(datum):
                raise ContractError("candidate evidence value is invalid")
            if name in {"visit_date", "imaging_date"}:
                try:
                    if type(datum) is not str or date.fromisoformat(datum).isoformat() != datum:
                        raise ValueError("not an ISO date")
                except ValueError as error:
                    raise ContractError("clinical date must be an ISO calendar date") from error
            if name == "upstream_acquisition_id" and datum != row["acquisition_id"]:
                raise ContractError("candidate evidence identity differs from its row")
        if not evidence or not clinical and "upstream_acquisition_id" not in evidence:
            raise ContractError("candidate requires source-bound identity evidence")
    if keys != sorted(set(keys)):
        raise ContractError("candidate payload rows must be unique and sorted")
    return rows


def validate_payload_counts(rows: list[dict[str, str]], release: dict) -> None:
    clinical = release["modality"] == "clinical"
    for prefix, selected in (("candidate", rows), ("selected", [row for row in rows if row["selected"] == "true"])):
        counts = {"participant": len({row["participant_id"] for row in selected})}
        if clinical:
            counts["visit"] = len(selected)
        else:
            counts["session"] = len({(row["participant_id"], row["session_id"]) for row in selected})
            counts["acquisition"] = len(selected)
        for unit, count in counts.items():
            if release[f"{prefix}_{unit}_count"] != count:
                raise ContractError(f"release.{prefix}_{unit}_count differs from candidate payload")
