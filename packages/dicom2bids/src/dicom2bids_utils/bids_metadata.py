"""Shared, cohort-aware BIDS dataset metadata helpers."""

from __future__ import annotations

import json
from pathlib import Path


def write_dataset_files(
    bids_dir: Path,
    *,
    name: str,
    license_name: str,
    authors: list[str],
    acknowledgements: str,
    how_to_acknowledge: str,
    references: list[str],
    source_url: str,
    readme: str,
    bids_version: str = "1.9.0",
    converter_version: str = "0.2.0",
) -> None:
    """Write truthful, deterministic root metadata for a raw BIDS dataset."""
    bids_dir.mkdir(parents=True, exist_ok=True)
    description = {
        "Name": name,
        "BIDSVersion": bids_version,
        "DatasetType": "raw",
        "License": license_name,
        "Authors": authors,
        "Acknowledgements": acknowledgements,
        "HowToAcknowledge": how_to_acknowledge,
        "ReferencesAndLinks": references,
        "GeneratedBy": [
            {
                "Name": "dicom2bids",
                "Version": converter_version,
                "Description": "Cohort-aware DICOM to BIDS conversion using dcm2niix",
            }
        ],
        "SourceDatasets": [{"URL": source_url}],
    }
    (bids_dir / "dataset_description.json").write_text(
        json.dumps(description, indent=2) + "\n", encoding="utf-8"
    )
    (bids_dir / "README").write_text(readme.rstrip() + "\n", encoding="utf-8")
