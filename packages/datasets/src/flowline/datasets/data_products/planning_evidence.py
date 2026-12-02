"""Strict optional acquisition planning evidence; absent observations remain unknown."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from flowline.datasets.data_products.validate_release import ContractError

COLUMNS = ("acquisition_id", "field", "value_json", "unit", "source_json")
# Coordinate systems are explicit; a raw DICOM ROW/COL value cannot assert NIfTI polarity.
FIELDS = {
    "phase_encoding_direction": (str, "axis"),
    "phase_encoding_coordinates": (str, "coordinate_system"),
    "volume_bvalues": (list, "s/mm2"),
    "bvec_available": (bool, "boolean"),
    "gradient_valid": (bool, "boolean"),
    "total_readout_time": (float, "s"),
    "fieldmap_target_acquisition_id": (str, "acquisition_id"),
    "pet_tracer": (str, "name"),
    "pet_frame_start": (list, "s"),
    "pet_frame_duration": (list, "s"),
    "pet_window_start": (float, "s"),
    "pet_window_end": (float, "s"),
    "t1_eligible": (bool, "boolean"),
}


def read_evidence(path: Path, acquisitions: list[dict[str, str]]) -> list[dict[str, str]]:
    by_id = {row["acquisition_id"]: row for row in acquisitions}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(COLUMNS):
            raise ContractError("planning evidence columns differ from v1")
        rows = list(reader)
    keys = []
    values = {}
    for row in rows:
        if None in row or any(v is None or "\n" in v or "\t" in v for v in row.values()):
            raise ContractError("planning evidence row is malformed")
        identity, field = row["acquisition_id"], row["field"]
        if identity not in by_id or field not in FIELDS or row["unit"] != FIELDS[field][1]:
            raise ContractError("planning evidence field, unit or acquisition is invalid")
        keys.append((identity, field))
        try:
            value, source = json.loads(row["value_json"]), json.loads(row["source_json"])
        except (ValueError, TypeError) as error:
            raise ContractError("planning evidence JSON is invalid") from error
        required_type = FIELDS[field][0]
        if required_type is float:
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        elif required_type is list:
            valid = isinstance(value, list) and bool(value) and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in value)
        else:
            valid = type(value) is required_type and (required_type is not str or bool(value))
        if not valid:
            raise ContractError("planning evidence value is invalid")
        if not isinstance(source, dict) or set(source) != {"kind", "locator", "source_sha256"} or source["kind"] not in {"source_header", "source_index", "provider_qc"} or source["locator"] != by_id[identity]["series_ref"] or source["source_sha256"] != by_id[identity]["source_sha256"]:
            raise ContractError("planning evidence provenance does not bind source archive")
        if field in {"phase_encoding_direction", "phase_encoding_coordinates", "gradient_valid", "fieldmap_target_acquisition_id"} and source["kind"] != "source_index":
            raise ContractError("normalized planning evidence requires a verified source index")
        values[identity, field] = value
    if keys != sorted(set(keys)):
        raise ContractError("planning evidence rows must be sorted and unique")
    for identity in by_id:
        phase = values.get((identity, "phase_encoding_direction"))
        coordinates = values.get((identity, "phase_encoding_coordinates"))
        if (phase is None) != (coordinates is None):
            raise ContractError("phase direction requires explicit coordinates")
        if coordinates is not None and (coordinates != "NIfTI" or phase not in {"i", "i-", "j", "j-", "k", "k-"}):
            raise ContractError("phase direction requires a justified NIfTI coordinate value")
        target = values.get((identity, "fieldmap_target_acquisition_id"))
        if target is not None and (target not in by_id or by_id[target]["participant_id"] != by_id[identity]["participant_id"] or by_id[target]["session_id"] != by_id[identity]["session_id"]):
            raise ContractError("fieldmap target must share participant and session")
        starts = values.get((identity, "pet_frame_start"))
        durations = values.get((identity, "pet_frame_duration"))
        if starts is not None and durations is not None and len(starts) != len(durations):
            raise ContractError("PET frame timing arrays differ in length")
        if (identity, "pet_window_start") in values and (identity, "pet_window_end") in values and values[identity, "pet_window_start"] >= values[identity, "pet_window_end"]:
            raise ContractError("PET window end must follow start")
    return rows
