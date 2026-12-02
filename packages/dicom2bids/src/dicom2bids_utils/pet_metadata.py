"""PET-BIDS sidecar enrichment and required-field validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Mapping, NamedTuple

import nibabel as nib
import pydicom as dcm


PET_REQUIRED_FIELDS = (
    "TracerName",
    "TracerRadionuclide",
    "InjectedRadioactivity",
    "InjectedRadioactivityUnits",
    "InjectedMass",
    "InjectedMassUnits",
    "SpecificRadioactivity",
    "SpecificRadioactivityUnits",
    "ModeOfAdministration",
    "AcquisitionMode",
    "TimeZero",
    "ScanStart",
    "InjectionStart",
    "FrameTimesStart",
    "FrameDuration",
    "ImageDecayCorrected",
    "ReconMethodName",
    "ReconMethodParameterLabels",
    "ReconFilterType",
    "AttenuationCorrection",
    "Manufacturer",
    "ManufacturersModelName",
    "Units",
)


class PetMetadataError(RuntimeError):
    """Raised when a converted PET scan lacks required scientific metadata."""


class TracerFacts(NamedTuple):
    """What a tracer is, and how DICOM exports spell it in the wild."""

    name: str
    radionuclide: str
    aliases: tuple[str, ...]


# The DICOM `Radiopharmaceutical` tag travels with the pixel data and is the
# authority on which compound was injected; a directory name or a run flag is
# not. These entries exist to recognise that tag across its many spellings and
# to derive the radionuclide from the confirmed compound — never to supply a
# tracer identity the source does not state.
TRACER_FACTS = {
    "PET_FDG": TracerFacts("[18F]FDG", "F18", ("fdg", "fluorodeoxyglucose")),
    "PET_AV45": TracerFacts(
        "[18F]Florbetapir", "F18", ("florbetapir", "av45", "amyvid")
    ),
    "PET_FBB": TracerFacts(
        "[18F]Florbetaben", "F18", ("florbetaben", "fbb", "neuraceq")
    ),
    "PET_AV1451": TracerFacts(
        "[18F]Flortaucipir", "F18", ("flortaucipir", "av1451", "tauvid")
    ),
    "PET_PIB": TracerFacts(
        "[11C]PiB", "C11", ("pib", "pittsburghcompound")
    ),
}


def _states_tracer(reported: str, facts: TracerFacts) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", reported.lower())
    return any(alias in normalized for alias in facts.aliases)


def identify_pet_tracer(ds: dcm.Dataset) -> str | None:
    """Return the declared PET modality token, or None when absent/unknown."""
    rph = _first_sequence_item(ds, "RadiopharmaceuticalInformationSequence")
    reported = _first_text(rph, "Radiopharmaceutical")
    if not reported:
        return None
    for tracer, facts in TRACER_FACTS.items():
        if _states_tracer(reported, facts):
            return tracer
    return None


@dataclass
class PetMetadataOverrides:
    """Governed PET facts that cannot be recovered from the DICOM export."""

    default_metadata: dict[str, object]
    sidecars: dict[str, dict[str, object]]
    consumed: set[str] = field(default_factory=set)

    def for_sidecar(self, json_path: Path, bids_dir: Path) -> dict[str, object]:
        relative = json_path.absolute().relative_to(bids_dir.absolute()).as_posix()
        if relative in self.sidecars:
            self.consumed.add(relative)
        return {**self.default_metadata, **self.sidecars.get(relative, {})}

    def assert_all_consumed(self) -> None:
        """Fail if a governed override never matched a produced sidecar.

        A stale path silently applies nothing, so the operator would believe a
        curated fact had been written when it had not.
        """
        unused = sorted(set(self.sidecars) - self.consumed)
        if unused:
            raise PetMetadataError(
                "PET metadata overrides did not match any produced sidecar: "
                + ", ".join(unused)
            )


def load_pet_metadata_overrides(path: Path | None) -> PetMetadataOverrides | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PetMetadataError(f"PET metadata override must be a JSON object: {path}")
    defaults = payload.get("default_metadata", {})
    if not isinstance(defaults, dict):
        raise PetMetadataError("default_metadata must be a JSON object")
    if defaults and not str(payload.get("default_evidence") or "").strip():
        raise PetMetadataError("default_metadata requires non-empty default_evidence")
    sidecars_raw = payload.get("sidecars", {})
    if not isinstance(sidecars_raw, dict):
        raise PetMetadataError("sidecars must be a JSON object")
    sidecars: dict[str, dict[str, object]] = {}
    for relative, record in sidecars_raw.items():
        relative_path = Path(str(relative))
        if relative_path.is_absolute() or ".." in relative_path.parts or relative_path.suffix != ".json":
            raise PetMetadataError(f"Invalid relative PET sidecar path: {relative}")
        if not isinstance(record, dict) or not isinstance(record.get("metadata"), dict):
            raise PetMetadataError(f"Override for {relative} requires a metadata object")
        if not str(record.get("evidence") or "").strip():
            raise PetMetadataError(f"Override for {relative} requires non-empty evidence")
        sidecars[relative_path.as_posix()] = dict(record["metadata"])
    return PetMetadataOverrides(dict(defaults), sidecars)


def finalize_pet_sidecar(
    json_path: Path,
    nifti_path: Path,
    dicom_dir: Path,
    tracer: str,
    overrides: Mapping[str, object] | None = None,
    adni_fdg_protocol_filters: bool = False,
) -> None:
    """Enrich a PET sidecar from DICOM and fail on unresolved required fields.

    ``tracer`` is the modality token of the scan (see ``TRACER_FACTS``); it
    decides the tracer identity written to the sidecar. Every other value is
    only copied or derived from source metadata and image shape. The function
    deliberately does not invent injection route, dose, timing, or
    reconstruction facts when the source does not contain them.
    """
    if tracer not in TRACER_FACTS:
        raise PetMetadataError(f"Unknown PET tracer modality: {tracer}")
    if not json_path.is_file():
        raise PetMetadataError(f"PET JSON sidecar was not produced: {json_path}")
    sample = _sample_dicom(dicom_dir)
    if sample is None:
        raise PetMetadataError(f"No source DICOM available for PET metadata: {dicom_dir}")

    sidecar = json.loads(json_path.read_text(encoding="utf-8"))
    ds = dcm.dcmread(str(sample), stop_before_pixels=True)
    rph = _first_sequence_item(ds, "RadiopharmaceuticalInformationSequence")

    # The scan states its own tracer, or it does not get one. When the DICOM
    # names a compound it is authoritative and must agree with the tracer this
    # run declared; when it says nothing, both fields stay absent so the
    # required-field check below quarantines the scan. A governed override can
    # still supply the identity with recorded evidence.
    facts = TRACER_FACTS[tracer]
    reported_tracer = _first_text(rph, "Radiopharmaceutical")
    if reported_tracer:
        if not _states_tracer(reported_tracer, facts):
            raise PetMetadataError(
                f"{json_path.name}: DICOM reports radiopharmaceutical "
                f"{reported_tracer!r}, which is not {facts.name}. Convert this "
                f"scan as its own tracer rather than as {tracer}."
            )
        sidecar.setdefault("TracerName", reported_tracer)
        # Derived from the compound the DICOM confirmed, not from the run flag.
        sidecar.setdefault("TracerRadionuclide", facts.radionuclide)
    if tracer == "PET_FDG":
        # These radiochemistry quantities are generally unavailable for FDG,
        # whose injected mass is negligible. BIDS explicitly represents that
        # fact with ``n/a`` rather than omission. Amyloid and tau tracers are
        # dosed by mass, so the same defaults would be a fabricated claim —
        # those scans fail closed on the required-field check below instead.
        sidecar.setdefault("InjectedMass", "n/a")
        sidecar.setdefault("InjectedMassUnits", "n/a")
        sidecar.setdefault("SpecificRadioactivity", "n/a")
        sidecar.setdefault("SpecificRadioactivityUnits", "n/a")
    _copy_number(sidecar, "InjectedRadioactivity", rph, "RadionuclideTotalDose")
    if "InjectedRadioactivity" in sidecar:
        sidecar.setdefault("InjectedRadioactivityUnits", "Bq")

    route = _first_text(rph, "RadiopharmaceuticalRoute") or _first_text(
        ds, "RadiopharmaceuticalRoute"
    )
    if route:
        sidecar.setdefault("ModeOfAdministration", route.lower())

    shape = nib.load(str(nifti_path)).shape
    frames = int(shape[3]) if len(shape) > 3 else 1
    sidecar.setdefault("AcquisitionMode", "dynamic" if frames > 1 else "static")

    scatter_fraction = sidecar.get("ScatterFraction")
    if isinstance(scatter_fraction, (int, float)):
        sidecar["ScatterFraction"] = [float(scatter_fraction)] * frames

    scan_time = _dicom_time(ds, "AcquisitionTime", "SeriesTime", "StudyTime")
    injection_time = _dicom_time(rph, "RadiopharmaceuticalStartTime")
    if injection_time is not None:
        # Source DICOM timing supersedes dcm2niix placeholder zeros. Governed
        # overrides are applied below and can still replace this representation
        # (for example ADNI expresses injection relative to scan start).
        sidecar["TimeZero"] = injection_time.strftime("%H:%M:%S")
        sidecar["InjectionStart"] = 0.0
        if scan_time is not None:
            sidecar["ScanStart"] = _seconds_between(injection_time, scan_time)
    elif scan_time is not None and "InjectionStart" in sidecar:
        sidecar.setdefault("TimeZero", scan_time.strftime("%H:%M:%S"))
        sidecar.setdefault("ScanStart", 0.0)

    duration = _number(ds, "ActualFrameDuration")
    if duration is None:
        duration = _number(ds, "FrameTime")
    # A single instance duration is valid evidence for a static, one-frame
    # acquisition only. Dynamic protocols commonly use variable frame lengths;
    # those timings must already have been decoded frame-by-frame by dcm2niix
    # or supplied from a governed protocol record.
    if duration is not None and frames == 1:
        duration_seconds = duration / 1000.0
        sidecar.setdefault("FrameDuration", [duration_seconds])
        sidecar.setdefault("FrameTimesStart", [0.0])

    _copy_text(sidecar, "ReconMethodName", ds, "ReconstructionMethod")
    _copy_text(sidecar, "AttenuationCorrection", ds, "AttenuationCorrectionMethod")
    _copy_text(sidecar, "Manufacturer", ds, "Manufacturer")
    _copy_text(sidecar, "ManufacturersModelName", ds, "ManufacturerModelName")

    corrected = _multi_text(ds.get("CorrectedImage"))
    decay_corrected = any("DECY" in value.upper() for value in corrected)
    attenuation_corrected = any("ATTN" in value.upper() for value in corrected)
    if attenuation_corrected:
        sidecar.setdefault(
            "AttenuationCorrection", "indicated by DICOM CorrectedImage"
        )
    sidecar.setdefault("ImageDecayCorrected", decay_corrected)
    correction = (_first_text(ds, "DecayCorrection") or "").upper()

    units = _first_text(ds, "Units")
    if units:
        normalized = {"BQML": "Bq/mL", "CNTS": "counts"}.get(units.upper(), units)
        sidecar.setdefault("Units", normalized)

    kernel = sidecar.get("ConvolutionKernel")
    if isinstance(kernel, str) and kernel.strip():
        if kernel.strip().lower() in {"all-pass", "all pass"}:
            # Some Siemens PET DICOMs name an absent smoothing filter
            # "All-pass". Represent that BIDS-semantic value explicitly so the
            # required size is unambiguous.
            sidecar.setdefault("ReconFilterType", "none")
            sidecar.setdefault("ReconFilterSize", 0)
        else:
            sizes = [float(value) for value in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*mm", kernel)]
            sidecar.setdefault("ReconFilterType", kernel)
            if sizes:
                sidecar.setdefault("ReconFilterSize", sizes[0] if len(sizes) == 1 else sizes)
    elif sidecar.get("ReconFilterSize") == 0:
        sidecar.setdefault("ReconFilterType", "none")

    # dcm2niix's PET module only ever extracts these two OSEM parameters into
    # ReconMethodParameterLabels/Values -- both are unitless iteration/subset
    # counts, never a physical quantity. It never populates the corresponding
    # Units field itself. Confirmed 2026-08-24 across three independent clinical
    # sites (site_a, site_b, site_c; different scanners/protocols) -- all
    # produced exactly ['subsets', 'iterations'], so this is a dcm2niix-wide
    # convention, not a site-specific coincidence. Do not extend this set
    # without similar direct verification.
    labels = sidecar.get("ReconMethodParameterLabels")
    values = sidecar.get("ReconMethodParameterValues")
    if (
        "ReconMethodParameterUnits" not in sidecar
        and isinstance(labels, list)
        and isinstance(values, list)
        and len(labels) == len(values)
        and labels
        and all(str(label).strip().lower() in ("subsets", "iterations") for label in labels)
    ):
        sidecar["ReconMethodParameterUnits"] = ["n/a"] * len(labels)

    if adni_fdg_protocol_filters and tracer == "PET_FDG":
        protocol_filter = _adni_fdg_protocol_filter(ds)
        if protocol_filter is not None:
            filter_type, filter_size, source = protocol_filter
            sidecar.setdefault("ReconFilterType", filter_type)
            sidecar.setdefault("ReconFilterSize", filter_size)
            sidecar.setdefault("ADNIPETReconFilterMetadataSource", source)

    if overrides:
        sidecar.update(overrides)

    # Derive this only after governed timing overrides have established the
    # final TimeZero representation. Preserve an explicit governed correction
    # time, but replace converter placeholders or a value derived above from a
    # superseded ScanStart.
    if decay_corrected and (not overrides or "ImageDecayCorrectionTime" not in overrides):
        if correction == "ADMIN":
            # TimeZero is the radiopharmaceutical administration start.
            sidecar["ImageDecayCorrectionTime"] = 0.0
        elif correction == "START" and isinstance(sidecar.get("ScanStart"), (int, float)):
            sidecar["ImageDecayCorrectionTime"] = float(sidecar["ScanStart"])

    json_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    missing = [key for key in PET_REQUIRED_FIELDS if key not in sidecar]
    parameter_labels = sidecar.get("ReconMethodParameterLabels")
    if not (
        isinstance(parameter_labels, list)
        and "none" in [str(value).lower() for value in parameter_labels]
    ):
        for key in ("ReconMethodParameterUnits", "ReconMethodParameterValues"):
            if key not in sidecar:
                missing.append(key)
    if sidecar.get("ReconFilterType") != "none" and "ReconFilterSize" not in sidecar:
        missing.append("ReconFilterSize")
    if "ImageDecayCorrectionTime" not in sidecar:
        missing.append("ImageDecayCorrectionTime")
    frame_mismatches = []
    for key in ("FrameTimesStart", "FrameDuration"):
        values = sidecar.get(key)
        if not isinstance(values, list) or len(values) != frames:
            count = len(values) if isinstance(values, list) else 0
            frame_mismatches.append(f"{key} ({count} != {frames})")
    if frame_mismatches:
        raise PetMetadataError(
            f"{json_path.name} frame timing does not match NIfTI frame count: "
            + ", ".join(frame_mismatches)
        )
    if missing:
        raise PetMetadataError(
            f"{json_path.name} lacks required PET-BIDS metadata: "
            + ", ".join(dict.fromkeys(missing))
        )


def _adni_fdg_protocol_filter(ds: object) -> tuple[str, int, str] | None:
    """Return a no-filter fact for exact ADNI PET-Core scanner protocols.

    The model, reconstruction method, matrix, and slice thickness must all
    agree with the published protocol. This is deliberately not a fallback for
    partially matching or newer scanner headers.
    """
    manufacturer = (_first_text(ds, "Manufacturer") or "").upper()
    model = _first_text(ds, "ManufacturerModelName") or ""
    reconstruction = (_first_text(ds, "ReconstructionMethod") or "").upper()
    rows = _number(ds, "Rows")
    columns = _number(ds, "Columns")
    thickness = _number(ds, "SliceThickness")
    if not manufacturer.startswith(("GE", "GEMS")):
        return None

    if rows == columns == 128 and model in {"Discovery STE", "Discovery ST"}:
        if thickness == 3.27 and reconstruction in {"3D IR", "3D FORE IR"}:
            return "none", 0, "ADNI3 PET Technical Manual Appendix B"
    if rows == columns == 128 and model == "Advance" and thickness == 4.25:
        return "none", 0, "ADNI3 PET Technical Manual Appendix B"

    if not (rows == columns == 192 and reconstruction in {"VPHD", "VPFX"}):
        return None
    if model == "Discovery MI" and thickness in {2.79, 2.8}:
        return "none", 0, "ADNI4 PET Technical Manual Appendix A"
    if model == "Discovery MI DR" and thickness == 3.27:
        return "none", 0, "ADNI4 PET Technical Manual Appendix A"
    if model in {"Discovery 600", "Discovery 690", "Discovery 710"} and thickness == 3.27:
        return "none", 0, "ADNI3 PET Technical Manual Appendix B"
    return None


def _sample_dicom(root: Path) -> Path | None:
    for pattern in ("**/*.dcm", "**/IM_*"):
        for candidate in sorted(root.glob(pattern)):
            if candidate.is_file():
                return candidate
    return None


def _first_sequence_item(ds: object, name: str) -> object | None:
    sequence = getattr(ds, "get", lambda *_: None)(name)
    return sequence[0] if sequence else None


def _first_text(ds: object | None, name: str) -> str | None:
    if ds is None:
        return None
    value = getattr(ds, "get", lambda *_: None)(name)
    text = str(value or "").strip()
    return text or None


def _number(ds: object | None, name: str) -> float | None:
    text = _first_text(ds, name)
    try:
        return float(text) if text is not None else None
    except ValueError:
        return None


def _copy_text(target: dict[str, object], key: str, ds: object, source: str) -> None:
    value = _first_text(ds, source)
    if value:
        target.setdefault(key, value)


def _copy_number(target: dict[str, object], key: str, ds: object | None, source: str) -> None:
    value = _number(ds, source)
    if value is not None:
        target.setdefault(key, value)


def _multi_text(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        return [str(item) for item in value]  # type: ignore[union-attr]
    except TypeError:
        return [str(value)]


def _dicom_time(ds: object | None, *names: str) -> datetime | None:
    for name in names:
        text = _first_text(ds, name)
        if not text:
            continue
        digits = re.sub(r"[^0-9]", "", text).ljust(6, "0")[:6]
        try:
            return datetime.strptime(digits, "%H%M%S")
        except ValueError:
            continue
    return None


def _seconds_between(start: datetime, end: datetime) -> float:
    if end < start:
        end += timedelta(days=1)
    return (end - start).total_seconds()
