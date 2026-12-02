"""Build ADNI structural-MRI (T1/DWI) scan candidates from IDA ZIP member paths.

ADNI's current IDA exports ship no Clinica-style ``MPRAGEMETA.csv`` / ``MRILIST.csv``
image lists for these MRI deliveries (the same situation handled for PET by
``pet.image_index``). The per-series scan inventory instead lives in the raw ZIP
member paths::

    ADNI/<PTID>/<sequence>/<timestamp>/I<image_id>/*.dcm

This module reconstructs a T1/DWI candidate table from those paths, optionally
joining the ``MRIQC`` per-image QC table (``MRIQC*.csv``) on ``image_id`` to pull
field strength and series type. The output columns are shaped to satisfy both the
``T1Handler`` and ``DWIHandler`` candidate paths (``Orig/Proc``, ``Sequence`` /
``SEQUENCE``, ``ImageUID`` / ``IMAGEUID``, ``SeriesID`` / ``SERIESID``,
``SubjectID`` / ``SUBJECT``, ``ScanDate`` / ``SCANDATE``, ``MagStrength`` /
``MAGSTRENGTH``) plus ``_zip_path`` / ``_zip_member_dir`` consumed by
``ADNIPathFinder.extract_zip_dicom_path``.

Field strength must come from MRIQC. Images without a recorded field strength are
kept in the audit index but are not eligible for the downstream 3T selection gate.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass
from datetime import date

import polars as pl

from .ida_filenames import (
    _normalize_sequence,
    _parse_image_id,
    _parse_scan_date,
    _parse_series_id,
    _subject_part_index,
)
from pathlib import Path

logger = logging.getLogger(__name__)


# Sequence-name tokens that identify a usable raw acquisition per modality.
_T1_TOKENS = ("mprage", "mp-rage", "mp rage", "spgr", "fspgr")
_DWI_TOKENS = ("dti", "dwi")
# Derived/processed DWI products that must never be picked as a raw DWI source
# (mirrors DWIHandler.EXCLUDE_SUBSTRINGS).
_DWI_EXCLUDE = ("adc", "fa", "tracew", "mb", "enhanced", "reg", "_nd", " nd")

# MRIQC SeriesType values mapped to our modality vocabulary.
_SERIESTYPE_MAP = {
    "t1w": "T1",
    "t1": "T1",
    "dti": "DWI",
    "dwi": "DWI",
    "dmri": "DWI",
}


@dataclass(frozen=True)
class ADNIMRIZipRecord:
    subject: str
    sequence: str
    scan_date: date
    image_id: int
    series_id: int
    modality: str  # "T1" or "DWI"
    zip_path: Path
    member_dir: str


def _classify(sequence: str, series_type: str | None) -> str | None:
    """Return "T1"/"DWI" for a usable raw acquisition, else None.

    MRIQC SeriesType is authoritative when present; otherwise fall back to the
    sequence-folder name. DWI is gated to exclude derived FA/ADC/TRACEW products.
    """
    seq = sequence.lower()
    st = (series_type or "").strip().lower()

    if st in _SERIESTYPE_MAP:
        modality = _SERIESTYPE_MAP[st]
    elif any(tok in seq for tok in _T1_TOKENS):
        modality = "T1"
    elif any(tok in seq for tok in _DWI_TOKENS):
        modality = "DWI"
    else:
        return None

    if modality == "DWI":
        if not any(tok in seq for tok in _DWI_TOKENS):
            return None
        if any(bad in seq for bad in _DWI_EXCLUDE):
            return None
    return modality


def _mriqc_lookup(
    mri_qc: pl.DataFrame | None,
) -> dict[int, tuple[float | None, str | None, str | None]]:
    """Map image_id -> (field_strength, series_type, acceleration) from an MRIQC table."""
    if mri_qc is None or mri_qc.is_empty():
        return {}
    id_col = next((c for c in ("image_id", "IMAGEID", "ImageUID", "IMAGEUID") if c in mri_qc.columns), None)
    if id_col is None:
        return {}
    fs_col = next((c for c in ("MagneticFieldStrength", "MAGSTRENGTH", "MagStrength", "FLDSTRENG") if c in mri_qc.columns), None)
    st_col = next((c for c in ("SeriesType", "series_type", "SERIESTYPE") if c in mri_qc.columns), None)
    acc_col = "Acceleration" if "Acceleration" in mri_qc.columns else None

    lookup: dict[int, tuple[float | None, str | None, str | None]] = {}
    for row in mri_qc.iter_rows(named=True):
        try:
            image_id = int(str(row[id_col]).strip())
        except (ValueError, TypeError):
            continue
        fs: float | None = None
        if fs_col is not None and row.get(fs_col) not in (None, ""):
            try:
                fs = float(str(row[fs_col]).strip())
            except (ValueError, TypeError):
                fs = None
        st = str(row[st_col]).strip() if st_col is not None and row.get(st_col) not in (None, "") else None
        acc = str(row[acc_col]).strip() if acc_col is not None and row.get(acc_col) not in (None, "") else None
        lookup[image_id] = (fs, st, acc)
    return lookup


def build_mri_image_index(
    dataset_dir: Path,
    mri_qc: pl.DataFrame | None = None,
) -> pl.DataFrame | None:
    """Return T1/DWI image candidates derived from ADNI MRI ZIP member paths."""
    qc_lookup = _mriqc_lookup(mri_qc)
    records = list(iter_mri_zip_records(dataset_dir, qc_lookup))
    if not records:
        return None

    rows = []
    for rec in records:
        fs, _, acceleration = qc_lookup.get(rec.image_id, (None, None, None))
        field_strength = fs
        rows.append(
            {
                # subject (both handler/selector conventions)
                "SubjectID": rec.subject,
                "SUBJECT": rec.subject,
                "Subject": rec.subject,
                # sequence (T1 reads "Sequence", DWI reads "SEQUENCE")
                "Sequence": rec.sequence,
                "SEQUENCE": rec.sequence,
                # raw acquisition, not a processed derivative
                "Orig/Proc": "Original",
                # date (both casings used across selector/handlers)
                "ScanDate": rec.scan_date.isoformat(),
                "SCANDATE": rec.scan_date.isoformat(),
                # image / series ids (all aliases consumed downstream)
                "ImageUID": rec.image_id,
                "IMAGEUID": rec.image_id,
                "IMAGEID": rec.image_id,
                "Image ID": rec.image_id,
                "SeriesID": rec.series_id,
                "SERIESID": rec.series_id,
                "Series ID": rec.series_id,
                # field strength (3T gate)
                "MagStrength": field_strength,
                "MAGSTRENGTH": field_strength,
                # MRIQC "Accelerated"/"Unaccelerated" (T1 tier-1 gate)
                "Acceleration": acceleration,
                "Modality": rec.modality,
                "_zip_path": str(rec.zip_path),
                "_zip_member_dir": rec.member_dir,
            }
        )
    return pl.DataFrame(rows)


def iter_mri_zip_records(
    dataset_dir: Path,
    qc_lookup: dict[int, tuple[float | None, str | None, str | None]] | None = None,
):
    """Yield one record per usable T1/DWI image directory in root-level ZIPs."""
    dataset_dir = Path(dataset_dir)
    qc_lookup = qc_lookup or {}
    zip_paths = [dataset_dir] if dataset_dir.is_file() else sorted(dataset_dir.glob("*.zip"))

    seen: set[tuple[Path, str]] = set()
    for zip_path in zip_paths:
        try:
            with zipfile.ZipFile(zip_path) as archive:
                for name in archive.namelist():
                    if name.endswith("/") or not name.lower().endswith(".dcm"):
                        continue
                    rec = _record_from_member(zip_path, name, qc_lookup)
                    if rec is None:
                        continue
                    key = (rec.zip_path, rec.member_dir)
                    if key in seen:
                        continue
                    seen.add(key)
                    yield rec
        except zipfile.BadZipFile:
            logger.warning("Skipping invalid ADNI MRI ZIP: %s", zip_path)


def _record_from_member(
    zip_path: Path,
    member: str,
    qc_lookup: dict[int, tuple[float | None, str | None, str | None]],
) -> ADNIMRIZipRecord | None:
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

    series_type = qc_lookup.get(image_id, (None, None, None))[1]
    modality = _classify(sequence, series_type)
    if modality is None:
        return None

    member_dir = str(Path(*parts[:-1]))
    return ADNIMRIZipRecord(
        subject=subject,
        sequence=sequence,
        scan_date=scan_date,
        image_id=image_id,
        series_id=series_id,
        modality=modality,
        zip_path=zip_path,
        member_dir=member_dir,
    )
