"""Build BIDS anatomical JSON sidecars from a single DICOM header.

dcm2niix writes these itself when asked (``-b y``), which is what the DWI,
FLAIR and PET conversions do. T1w was converted with ``-b n``, so the sidecars
were never produced -- the acquisition parameters were not lost, they simply
were not written out. Every field below lives in the DICOM header, so one
header read reconstructs the sidecar without touching the image data or
re-running dcm2niix.

Two conventions are taken from the dcm2niix sidecars already in the tree, so
T1w sidecars are not stylistically distinguishable from their DWI and FLAIR
neighbours:

* multi-valued elements are joined on a literal backslash, DICOM's own value
  separator -- dcm2niix writes Philips ``SoftwareVersions`` as
  ``5.3.1\\5.3.1.2``, and BIDS types that field as a string, so emitting a JSON
  array is a hard ``JSON_SCHEMA_VALIDATION_ERROR``;
* times are seconds.

The field set is deliberately narrower than dcm2niix's. It covers what the BIDS
anat sidecar treats as RECOMMENDED and what downstream harmonisation reads; it
is not a byte-identical reproduction of a dcm2niix sidecar.

Enhanced MR (SOP class 1.2.840.10008.5.1.4.1.1.4.1, which Philips writes for
part of the ADNI delivery) keeps acquisition parameters in the functional-group
sequences rather than as top-level attributes, so those are read from there.
``ScanningSequence`` has no enhanced-MR equivalent and is left absent rather
than derived from the modifier flags -- guessing it would put a fabricated
value in front of anything that reads these files.
"""

from __future__ import annotations

from typing import Any

# The four the T1w backfill exists to recover; a sidecar missing any of them is
# reported rather than quietly counted as a success.
TARGET_FIELDS = ("MagneticFieldStrength", "EchoTime", "FlipAngle", "ScanningSequence")

_MILLISECONDS_TO_SECONDS = "ms_to_s"
_DICOM_VALUE_SEPARATOR = "\\"

_FIELDS: tuple[tuple[str, str, str | None], ...] = (
    ("Manufacturer", "Manufacturer", None),
    ("ManufacturersModelName", "ManufacturerModelName", None),
    ("SoftwareVersions", "SoftwareVersions", None),
    ("MagneticFieldStrength", "MagneticFieldStrength", None),
    ("ScanningSequence", "ScanningSequence", None),
    ("SequenceVariant", "SequenceVariant", None),
    ("ScanOptions", "ScanOptions", None),
    ("MRAcquisitionType", "MRAcquisitionType", None),
    ("SeriesDescription", "SeriesDescription", None),
    ("ProtocolName", "ProtocolName", None),
    ("RepetitionTime", "RepetitionTime", _MILLISECONDS_TO_SECONDS),
    ("EchoTime", "EchoTime", _MILLISECONDS_TO_SECONDS),
    ("InversionTime", "InversionTime", _MILLISECONDS_TO_SECONDS),
    ("FlipAngle", "FlipAngle", None),
    ("EchoTrainLength", "EchoTrainLength", None),
    ("PixelBandwidth", "PixelBandwidth", None),
)

# BIDS constrains these to be strictly positive. DICOM writes 0 for "not
# applicable" -- an MPRAGE with no inversion pulse carries InversionTime 0 --
# so a zero is an absent value, not a measurement.
_MUST_BE_POSITIVE = frozenset({"InversionTime", "EchoTime", "RepetitionTime"})


def _is_multivalued(value: Any) -> bool:
    # pydicom MultiValue is a sequence but never a str; checking the type name
    # avoids importing pydicom just for an isinstance.
    return isinstance(value, (list, tuple)) or type(value).__name__ == "MultiValue"


def _clean(value: Any, conversion: str | None) -> Any | None:
    """Normalise one DICOM value for JSON, or None when it carries nothing."""
    if value is None:
        return None
    if _is_multivalued(value):
        parts = [_clean(item, conversion) for item in value]
        parts = [part for part in parts if part is not None]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        # Numbers cannot be joined into a string without changing their meaning;
        # nothing in _FIELDS is legitimately multi-valued and numeric, so treat
        # that as unreadable rather than inventing a representation.
        if any(not isinstance(part, str) for part in parts):
            return None
        return _DICOM_VALUE_SEPARATOR.join(parts)
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, (int, float)):
        number = float(value)
        if conversion == _MILLISECONDS_TO_SECONDS:
            number /= 1000.0
        return number
    text = str(value).strip()
    if not text:
        return None
    if conversion == _MILLISECONDS_TO_SECONDS:
        try:
            return float(text) / 1000.0
        except ValueError:
            return None
    return text


def _shared_group(dataset: Any, sequence_name: str) -> Any | None:
    """First item of a shared functional group, when the header carries one."""
    shared = getattr(dataset, "SharedFunctionalGroupsSequence", None)
    if not shared:
        return None
    group = getattr(shared[0], sequence_name, None)
    return group[0] if group else None


def _enhanced_echo_time_ms(dataset: Any) -> float | None:
    """EffectiveEchoTime in ms, only if every frame agrees on it.

    Enhanced MR keeps echo time per frame. A single value across all frames is
    what a T1w acquisition looks like; more than one means the directory holds
    something this code should not be flattening into one sidecar.
    """
    echo = _shared_group(dataset, "MREchoSequence")
    if echo is not None:
        value = getattr(echo, "EffectiveEchoTime", None)
        return float(value) if value is not None else None

    per_frame = getattr(dataset, "PerFrameFunctionalGroupsSequence", None)
    if not per_frame:
        return None
    values = set()
    for frame in per_frame:
        group = getattr(frame, "MREchoSequence", None)
        if not group:
            continue
        value = getattr(group[0], "EffectiveEchoTime", None)
        if value is not None:
            values.add(round(float(value), 6))
    if len(values) != 1:
        return None
    return values.pop()


def _enhanced_fields(dataset: Any) -> dict[str, Any]:
    """Acquisition parameters from the enhanced-MR functional groups."""
    found: dict[str, Any] = {}
    timing = _shared_group(dataset, "MRTimingAndRelatedParametersSequence")
    if timing is not None:
        for bids_name, keyword, conversion in (
            ("RepetitionTime", "RepetitionTime", _MILLISECONDS_TO_SECONDS),
            ("FlipAngle", "FlipAngle", None),
            ("EchoTrainLength", "EchoTrainLength", None),
        ):
            cleaned = _clean(getattr(timing, keyword, None), conversion)
            if cleaned is not None:
                found[bids_name] = cleaned

    echo_ms = _enhanced_echo_time_ms(dataset)
    if echo_ms is not None:
        found["EchoTime"] = echo_ms / 1000.0
    return found


def build_anat_sidecar(dataset: Any) -> dict[str, Any]:
    """Return the BIDS sidecar fields readable from one DICOM header.

    Absent or empty DICOM elements are omitted rather than written as null: an
    anat sidecar is RECOMMENDED, and a key present with no value is worse than
    an absent key for anything reading it.
    """
    sidecar: dict[str, Any] = {}
    for bids_name, keyword, conversion in _FIELDS:
        cleaned = _clean(getattr(dataset, keyword, None), conversion)
        if cleaned is not None:
            sidecar[bids_name] = cleaned

    # Only fills gaps: a top-level attribute, where one exists, is what
    # dcm2niix would have used.
    for name, value in _enhanced_fields(dataset).items():
        sidecar.setdefault(name, value)

    for name in _MUST_BE_POSITIVE:
        value = sidecar.get(name)
        if isinstance(value, (int, float)) and value <= 0:
            del sidecar[name]
    return sidecar


def missing_target_fields(sidecar: dict[str, Any]) -> list[str]:
    """Which of TARGET_FIELDS this sidecar failed to recover."""
    return [name for name in TARGET_FIELDS if name not in sidecar]
