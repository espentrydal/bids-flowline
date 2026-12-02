"""Dataset-level ``scans.json`` describing the custom ``scans.tsv`` columns.

``_scans.tsv`` carries provenance columns that BIDS does not define, which the
validator reports as ``TSV_ADDITIONAL_COLUMNS_UNDEFINED`` until a sidecar
describes them.

Only the custom columns are described. ``filename`` is a BIDS-standard column
and is deliberately left out: describing a column makes the validator enforce
its declared type, so redundant declarations only add ways to be wrong.

Any column described here must never hold an empty cell -- BIDS requires
``n/a`` for a missing value, and an empty cell in a *described* column is
``TSV_VALUE_INCORRECT_TYPE``, a hard error rather than a warning.
"""

from __future__ import annotations

import json
from pathlib import Path


SCANS_COLUMN_DESCRIPTIONS: dict[str, dict[str, object]] = {
    "scan_id": {
        "Description": (
            "ADNI Image Data ID (I-number) of the source series this file was "
            "converted from, for tracing a scan back to the IDA delivery."
        ),
    },
    "mri_field": {
        "Description": "Nominal static magnetic field strength of the acquisition.",
        "Units": "T",
    },
    "selection_tier": {
        "Description": (
            "Which rule in the converter's scan-selection order picked this "
            "series when a session offered several candidates."
        ),
    },
    "sequence_name": {
        "Description": (
            "Series description reported by the scanner for the source series, "
            "verbatim from the DICOM header."
        ),
    },
    "processing_level": {
        "Description": "Processing level of the source series as delivered by ADNI.",
        "Levels": {
            "original": "Scanner-native series, no post-acquisition processing applied.",
        },
    },
}


def write_scans_json(bids_dir: Path) -> Path:
    """Write ``scans.json`` at the dataset root. Returns the path written."""
    path = Path(bids_dir) / "scans.json"
    path.write_text(json.dumps(SCANS_COLUMN_DESCRIPTIONS, indent=2) + "\n", encoding="utf-8")
    return path


__all__ = ["SCANS_COLUMN_DESCRIPTIONS", "write_scans_json"]
