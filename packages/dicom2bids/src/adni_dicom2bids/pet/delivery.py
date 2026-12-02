"""Explicit ADNI PET delivery manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


DELIVERY_TYPES = {"preprocessed", "scanner_native"}


@dataclass(frozen=True)
class ADNIPETDelivery:
    delivery_id: str
    delivery_type: str
    archives: tuple[Path, ...]


def load_pet_delivery(path: Path) -> ADNIPETDelivery:
    """Load and validate an ADNI PET delivery manifest.

    ``source_root`` is relative to the manifest. Archive entries must be plain
    filenames, keeping delivery membership explicit without machine-specific
    absolute paths.
    """
    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"ADNI PET delivery manifest must be a mapping: {path}")

    delivery_id = str(payload.get("delivery_id") or "").strip()
    delivery_type = str(payload.get("delivery_type") or "").strip()
    source_root_raw = str(payload.get("source_root") or "").strip()
    archives_raw = payload.get("archives")
    if not delivery_id:
        raise ValueError(f"ADNI PET delivery_id is required: {path}")
    if delivery_type not in DELIVERY_TYPES:
        raise ValueError(
            f"ADNI PET delivery_type must be one of {sorted(DELIVERY_TYPES)}: {path}"
        )
    if not source_root_raw:
        raise ValueError(f"ADNI PET source_root is required: {path}")
    if not isinstance(archives_raw, list) or not archives_raw:
        raise ValueError(f"ADNI PET archives must be a non-empty list: {path}")

    source_root = (path.parent / source_root_raw).absolute()
    archives: list[Path] = []
    for item in archives_raw:
        filename = str(item).strip()
        if not filename or Path(filename).name != filename or not filename.endswith(".zip"):
            raise ValueError(f"Invalid ADNI PET archive filename {item!r}: {path}")
        archive = source_root / filename
        if not archive.is_file():
            raise FileNotFoundError(f"ADNI PET archive not found: {archive}")
        archives.append(archive)
    if len(set(archives)) != len(archives):
        raise ValueError(f"Duplicate ADNI PET archive in manifest: {path}")

    return ADNIPETDelivery(delivery_id, delivery_type, tuple(archives))
