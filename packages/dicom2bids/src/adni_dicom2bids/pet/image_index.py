"""Build ADNI PET image candidates from IDA ZIP member paths."""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl
import pydicom

from dicom2bids_utils.pet_metadata import identify_pet_tracer

from .delivery import ADNIPETDelivery

from ..metadata.ida_filenames import (
    _normalize_sequence,
    _parse_image_id,
    _parse_scan_date,
    _parse_series_id,
    _subject_part_index,
)

logger = logging.getLogger(__name__)


#: Tracer identity is carried by a leading token on the ADNI sequence name. FDG
#: predates the multi-tracer era and carries no token at all, so a sequence that
#: is *only* a processing level is FDG -- but an unrecognised token must never
#: fall through to that default (see ``parse_sequence``).
TRACER_TOKENS: dict[str, str] = {
    "AV45": "AV45",
    "AV45-Early": "AV45",
    "FBB": "FBB",
    "FBB-Early": "FBB",
    "NAV4694": "NAV4694",
    "AV1451": "AV1451",
    "MK6240": "MK6240",
    "PI2620": "PI2620",
    "PIB": "PIB",
}

#: Tokens that mark an early-frame (perfusion-surrogate) acquisition rather than
#: the standard uptake window.
EARLY_TOKENS = frozenset({"AV45-Early", "FBB-Early"})


@dataclass(frozen=True)
class ProcessingLevel:
    """One of ADNI's four cumulative PET preprocessing stages.

    Stages are documented at
    https://adni.loni.usc.edu/data-samples/adni-data/neuroimaging/pet/ :

    1. co-registration of each 5-minute frame to the first frame,
    2. averaging those frames into a single image,
    3. reorientation onto a standard 160x160x96 grid with 1.5 mm3 voxels,
    4. smoothing to a common resolution with scanner-specific 3D-Gaussian
       filters (target changed to 6 mm3 FWHM in 2023).

    Early-frame series run the same stages 3 and 4 over the *dynamic* series
    rather than an averaged one, which is why ``frames`` is tracked separately
    from ``stage``.
    """

    slug: str
    stage: int
    frames: str  # "dynamic" or "averaged"
    standardized: bool
    uniform_resolution: str | None  # None, "scanner" or "6mm"


#: Keyed by the normalised sequence remainder once the tracer token is removed.
PROCESSING_LEVELS: dict[str, ProcessingLevel] = {
    "Co-registered Dynamic": ProcessingLevel(
        "coreg-dyn", 1, "dynamic", False, None
    ),
    "Co-registered, Averaged": ProcessingLevel(
        "coreg-avg", 2, "averaged", False, None
    ),
    "Coreg, Avg, Standardized Image and Voxel Size": ProcessingLevel(
        "coreg-avg-std", 3, "averaged", True, None
    ),
    "Coreg, Avg, Std Img and Vox Siz, Uniform Resolution": ProcessingLevel(
        "coreg-avg-std-uniform", 4, "averaged", True, "scanner"
    ),
    "Coreg, Avg, Std Img and Vox Siz, Uniform 6mm Res": ProcessingLevel(
        "coreg-avg-std-uniform6mm", 4, "averaged", True, "6mm"
    ),
    "Coreg, Dyn, Standardized Image and Voxel Size": ProcessingLevel(
        "coreg-dyn-std", 3, "dynamic", True, None
    ),
    "Coreg, Dyn, Std Img and Vox Siz, Uniform Resolution": ProcessingLevel(
        "coreg-dyn-std-uniform", 4, "dynamic", True, "scanner"
    ),
    "Coreg, Dyn, Std Img and Vox Siz, Uniform 6mm Res": ProcessingLevel(
        "coreg-dyn-std-uniform6mm", 4, "dynamic", True, "6mm"
    ),
}

#: Returned when a sequence cannot be attributed to a known tracer. Callers must
#: treat this as "quarantine", never as a usable identity.
UNKNOWN_TRACER = "UNKNOWN"


@dataclass(frozen=True)
class SequenceFacts:
    """What an ADNI PET sequence name states about tracer and processing."""

    tracer: str
    early_frames: bool
    level: ProcessingLevel | None


def parse_sequence(sequence: str) -> SequenceFacts:
    """Split a normalised ADNI PET sequence into tracer and processing level.

    A bare processing level means FDG, which predates the tracer-token
    convention. Any *other* unrecognised leading token yields
    ``UNKNOWN_TRACER`` rather than silently defaulting to FDG -- ADNI4 added
    NAV4694, MK6240 and PI2620, and defaulting would file those amyloid and tau
    scans as FDG.
    """
    text = " ".join(str(sequence).split())
    if text in PROCESSING_LEVELS:
        return SequenceFacts("FDG", False, PROCESSING_LEVELS[text])

    token, _, remainder = text.partition(" ")
    level = PROCESSING_LEVELS.get(remainder)
    if level is None:
        return SequenceFacts(UNKNOWN_TRACER, token in EARLY_TOKENS, None)

    tracer = TRACER_TOKENS.get(token)
    if tracer is None:
        logger.warning("Unrecognised ADNI PET tracer token %r in sequence %r", token, sequence)
        return SequenceFacts(UNKNOWN_TRACER, False, level)
    return SequenceFacts(tracer, token in EARLY_TOKENS, level)


@dataclass(frozen=True)
class ADNIPETZipRecord:
    subject: str
    sequence: str
    scan_date: date
    image_id: int
    series_id: int
    tracer: str
    zip_path: Path
    member_dir: str
    processing_level: str
    processing_stage: int | None
    early_frames: bool


def build_pet_image_index(
    dataset_dir: Path,
    delivery: ADNIPETDelivery | None = None,
    subjects: set[str] | None = None,
) -> pl.DataFrame | None:
    """Return PET image candidates derived from ADNI compressed ZIP paths."""
    records = list(iter_pet_zip_records(dataset_dir, delivery=delivery, subjects=subjects))
    if not records:
        return None

    return pl.DataFrame(
        [
            {
                "Subject": record.subject,
                "Image ID": record.image_id,
                "IMAGEID": record.image_id,
                "Series ID": record.series_id,
                "SERIESID": record.series_id,
                "Sequence": record.sequence,
                "Scan Date": record.scan_date.isoformat(),
                "TRACER": record.tracer,
                "Processing Level": record.processing_level,
                "Processing Stage": record.processing_stage,
                "Early Frames": record.early_frames,
                "_zip_path": str(record.zip_path),
                "_zip_member_dir": record.member_dir,
            }
            for record in records
        ]
    )


def iter_pet_zip_records(
    dataset_dir: Path,
    delivery: ADNIPETDelivery | None = None,
    subjects: set[str] | None = None,
):
    """Yield one record per ADNI PET image directory in root-level ZIP files."""
    dataset_dir = Path(dataset_dir)
    zip_paths = (
        list(delivery.archives)
        if delivery is not None
        else [dataset_dir] if dataset_dir.is_file() else sorted(dataset_dir.glob("*.zip"))
    )
    delivery_type = delivery.delivery_type if delivery is not None else "preprocessed"

    seen: set[tuple[Path, str]] = set()
    for zip_path in zip_paths:
        try:
            with zipfile.ZipFile(zip_path) as archive:
                for name in archive.namelist():
                    if name.endswith("/") or not name.lower().endswith(".dcm"):
                        continue
                    member_dir = str(Path(name).parent)
                    key = (zip_path, member_dir)
                    if key in seen:
                        continue
                    if subjects is not None:
                        parts = Path(name).parts
                        subject_idx = _subject_part_index(parts)
                        if subject_idx is None or parts[subject_idx] not in subjects:
                            continue
                    record = _record_from_member(
                        zip_path,
                        name,
                        delivery_type=delivery_type,
                        archive=archive,
                    )
                    if record is None:
                        continue
                    seen.add(key)
                    yield record
        except zipfile.BadZipFile:
            logger.warning("Skipping invalid ADNI PET ZIP: %s", zip_path)


def _record_from_member(
    zip_path: Path,
    member: str,
    delivery_type: str = "preprocessed",
    archive: zipfile.ZipFile | None = None,
) -> ADNIPETZipRecord | None:
    parts = Path(member).parts
    subject_idx = _subject_part_index(parts)
    if subject_idx is None or len(parts) <= subject_idx + 4:
        return None

    subject = parts[subject_idx]
    sequence = _normalize_sequence(parts[subject_idx + 1])
    scan_date = _parse_scan_date(parts[subject_idx + 2])
    image_id = _parse_image_id(parts, member)
    if scan_date is None or image_id is None:
        return None
    series_id = _parse_series_id(member) or image_id

    member_dir = str(Path(*parts[:-1]))
    if delivery_type == "scanner_native":
        tracer = UNKNOWN_TRACER
        if archive is not None:
            try:
                with archive.open(member) as handle:
                    ds = pydicom.dcmread(handle, stop_before_pixels=True, force=True)
                modality = identify_pet_tracer(ds)
                if modality is not None:
                    tracer = modality.removeprefix("PET_")
            except (OSError, pydicom.errors.InvalidDicomError) as exc:
                logger.warning("Cannot read ADNI PET header %s:%s: %s", zip_path, member, exc)
        processing_level = "original"
        processing_stage = 0
        early_frames = False
    else:
        facts = parse_sequence(sequence)
        tracer = facts.tracer
        processing_level = facts.level.slug if facts.level else ""
        processing_stage = facts.level.stage if facts.level else None
        early_frames = facts.early_frames
    return ADNIPETZipRecord(
        subject=subject,
        sequence=sequence,
        scan_date=scan_date,
        image_id=image_id,
        series_id=series_id,
        tracer=tracer,
        zip_path=zip_path,
        member_dir=member_dir,
        processing_level=processing_level,
        processing_stage=processing_stage,
        early_frames=early_frames,
    )
