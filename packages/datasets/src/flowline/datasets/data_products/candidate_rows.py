"""Validate portable acquisition candidate rows without reading image payloads."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

from flowline.datasets.data_products.validate_release import ContractError

COLUMNS = (
    "acquisition_id", "participant_id", "session_id", "acquisition_type",
    "role", "source_ref", "source_sha256", "series_ref", "selected", "selection_rank",
    "reason", "header_fields_json", "open_unknowns_json",
)
SHA = re.compile(r"[0-9a-f]{64}\Z")
ID = re.compile(r"acq-[0-9a-f]{24}\Z")
SERIES = re.compile(r"(?:archive|series/[0-9]+(?:\.[0-9]+)+|provider-image/[1-9][0-9]*|member-sha256/[0-9a-f]{64})\Z")
# Provider identities survive archive renames and repacks within a scoped session.
SCOPED = ("series/", "provider-image/")
HEADER_FIELDS = {"Modality", "SeriesDescription", "ProtocolName", "ImageType", "SeriesNumber", "InPlanePhaseEncodingDirection", "NumberOfFrames", "MagneticFieldStrength"}


def acquisition_id(dataset_id: str, source_ref: str, source_sha256: str, series_ref: str, *, participant_id: str = "", session_id: str = "") -> str:
    """Prefer a scoped provider series UID; archive locators remain content-bound."""
    if not dataset_id or not source_ref or not SHA.fullmatch(source_sha256):
        raise ContractError("acquisition identity requires dataset, source reference and SHA-256")
    if source_ref.startswith("/") or "\\" in source_ref or any(part in {"", ".", ".."} for part in source_ref.split("/")):
        raise ContractError("acquisition source_ref must be a normalized relative path")
    if not SERIES.fullmatch(series_ref):
        raise ContractError("series_ref must identify a series UID, provider image, member path digest or single-series archive")
    if series_ref.startswith(SCOPED):
        if not participant_id or not session_id:
            raise ContractError("provider identity requires participant and session")
        components = [dataset_id, participant_id, session_id, series_ref]
    else:
        components = [dataset_id, source_ref, source_sha256, series_ref]
    value = json.dumps(components, separators=(",", ":"))
    return "acq-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def read_candidate_rows(path: Path, dataset_id: str) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        if reader.fieldnames != list(COLUMNS):
            raise ContractError("candidate rows have incorrect columns")
        rows = list(reader)
    if not rows:
        raise ContractError("candidate rows must not be empty")
    seen = set()
    series_sources: dict[str, tuple[str, str]] = {}
    for row in rows:
        if None in row or any(value is None or "\n" in value or "\t" in value for value in row.values()):
            raise ContractError("candidate row is malformed")
        if not row["participant_id"] or not row["session_id"] or not row["acquisition_type"] or not row["role"]:
            raise ContractError("candidate row requires participant, session, acquisition type and role")
        identity = acquisition_id(dataset_id, row["source_ref"], row["source_sha256"], row["series_ref"], participant_id=row["participant_id"], session_id=row["session_id"])
        if row["series_ref"].startswith(SCOPED):
            prior = series_sources.setdefault(identity, (row["source_ref"], row["source_sha256"]))
            if prior != (row["source_ref"], row["source_sha256"]):
                raise ContractError("ambiguous duplicate series identity across sources")
        if not ID.fullmatch(row["acquisition_id"]) or row["acquisition_id"] != identity or identity in seen:
            raise ContractError("candidate acquisition ID is duplicated or differs from source identity")
        seen.add(identity)
        if row["selected"] not in {"true", "false"}:
            raise ContractError("candidate selected must be true or false")
        if row["selection_rank"] and (not row["selection_rank"].isdigit() or int(row["selection_rank"]) < 1):
            raise ContractError("candidate selection_rank must be a positive integer or empty")
        if not row["reason"]:
            raise ContractError("candidate reason is required")
        try:
            headers = json.loads(row["header_fields_json"])
            unknowns = json.loads(row["open_unknowns_json"])
        except json.JSONDecodeError as error:
            raise ContractError("candidate JSON fields are invalid") from error
        if not isinstance(headers, dict) or set(headers) - HEADER_FIELDS:
            raise ContractError("candidate header field is not allow-listed")
        for name, field in headers.items():
            if not isinstance(field, dict) or set(field) != {"value", "source"}:
                raise ContractError("candidate header fields require value and source for every field")
            value, source = field["value"], field["source"]
            if name == "MagneticFieldStrength":
                valid_value = type(value) in {int, float} and math.isfinite(value) and value > 0
            elif name == "ImageType":
                valid_value = isinstance(value, list) and all(isinstance(item, str) for item in value)
            elif name in {"SeriesNumber", "NumberOfFrames"}:
                valid_value = type(value) is int and value >= 0
            else:
                valid_value = isinstance(value, str) and bool(value)
            if not valid_value or not isinstance(source, dict) or set(source) != {"kind", "locator"} or source["kind"] != "dicom_header" or source["locator"] != row["series_ref"]:
                raise ContractError("candidate header value or typed provenance is invalid")
        if not isinstance(unknowns, list) or any(not isinstance(item, str) or not item for item in unknowns) or len(unknowns) != len(set(unknowns)):
            raise ContractError("candidate open unknowns must be unique non-empty strings")
    if [row["acquisition_id"] for row in rows] != sorted(seen):
        raise ContractError("candidate rows must be sorted by acquisition ID")
    return rows
