"""Data-driven modality registry and DICOM preview tag specs (contract v4).

Loads ``contracts/modalities.tsv`` without altering frozen v1-v3 validator files.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODALITIES_TSV = Path(__file__).absolute().parents[1] / "contracts" / "modalities.tsv"


@dataclass(frozen=True)
class ModalitySpec:
    modality: str
    bids_subdir: str
    suffix_pattern: str
    description: str


# Modality-specific DICOM/BIDS preview tags for pre-conversion candidate tables.
COMMON_SCANNER_TAGS: tuple[str, ...] = (
    "Manufacturer",
    "ManufacturersModelName",
    "DeviceSerialNumber",
    "SoftwareVersions",
    "ProtocolName",
)

MODALITY_DICOM_TAGS: dict[str, tuple[str, ...]] = {
    "t1": (
        *COMMON_SCANNER_TAGS,
        "MagneticFieldStrength",
        "RepetitionTime",
        "EchoTime",
        "InversionTime",
        "FlipAngle",
        "SliceThickness",
    ),
    "flair": (
        *COMMON_SCANNER_TAGS,
        "MagneticFieldStrength",
        "RepetitionTime",
        "EchoTime",
        "InversionTime",
        "SliceThickness",
    ),
    "dwi": (
        *COMMON_SCANNER_TAGS,
        "MagneticFieldStrength",
        "PhaseEncodingDirection",
        "TotalReadoutTime",
        "EffectiveEchoSpacing",
        "RepetitionTime",
        "EchoTime",
    ),
    "pet": (
        *COMMON_SCANNER_TAGS,
        "Radiopharmaceutical",
        "InjectedRadioactivity",
        "Units",
        "FrameTimesStart",
        "FrameDuration",
    ),
    "asl": (
        *COMMON_SCANNER_TAGS,
        "MagneticFieldStrength",
        "ArterialSpinLabelingType",
        "LabelingDuration",
        "PostLabelingDelay",
        "BackgroundSuppression",
        "M0Type",
        "RepetitionTime",
        "EchoTime",
    ),
    "fmri": (
        *COMMON_SCANNER_TAGS,
        "MagneticFieldStrength",
        "RepetitionTime",
        "EchoTime",
        "SliceTiming",
        "MultibandAccelerationFactor",
        "PhaseEncodingDirection",
        "TotalReadoutTime",
    ),
    "fmap": (
        *COMMON_SCANNER_TAGS,
        "PhaseEncodingDirection",
        "TotalReadoutTime",
        "EchoTime1",
        "EchoTime2",
    ),
}

_MODALITY_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def load_modality_registry(path: Path | None = None) -> dict[str, ModalitySpec]:
    """Load registered modalities from ``contracts/modalities.tsv``."""
    registry_path = path if path is not None else DEFAULT_MODALITIES_TSV
    specs: dict[str, ModalitySpec] = {}
    with registry_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        expected = ["modality", "bids_subdir", "suffix_pattern", "description"]
        if reader.fieldnames != expected:
            raise ValueError(f"{registry_path}: header must be {expected}, got {reader.fieldnames}")
        for idx, row in enumerate(reader, start=2):
            token = (row.get("modality") or "").strip()
            if not _MODALITY_TOKEN_RE.fullmatch(token):
                raise ValueError(f"{registry_path}:{idx}: invalid modality token {token!r}")
            if token in specs:
                raise ValueError(f"{registry_path}:{idx}: duplicate modality {token!r}")
            specs[token] = ModalitySpec(
                modality=token,
                bids_subdir=(row.get("bids_subdir") or "").strip(),
                suffix_pattern=(row.get("suffix_pattern") or "").strip(),
                description=(row.get("description") or "").strip(),
            )
    if not specs:
        raise ValueError(f"{registry_path}: modality registry is empty")
    return specs


def registered_modalities(path: Path | None = None) -> frozenset[str]:
    """Return the set of modality tokens registered in ``modalities.tsv``."""
    return frozenset(load_modality_registry(path))


def preview_tags_for_modality(modality: str) -> tuple[str, ...]:
    """Return the declared DICOM/BIDS preview tags for ``modality``."""
    token = modality.strip().lower()
    if token in MODALITY_DICOM_TAGS:
        return MODALITY_DICOM_TAGS[token]
    return COMMON_SCANNER_TAGS
