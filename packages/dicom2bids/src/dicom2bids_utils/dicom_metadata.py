"""Extract DICOM metadata to Parquet for analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import pydicom as dcm


@dataclass
class DicomMetadata:
    cohort: str
    site: str | None
    subject_id: str
    session_id: str | None
    selection_status: str | None
    modality: str | None
    series_description: str | None
    protocol_name: str | None
    image_type: str | None
    study_date: str | None
    series_date: str | None
    study_time: str | None
    series_time: str | None
    acquisition_time: str | None
    attenuation_correction_method: str | None
    reconstruction_method: str | None
    units: str | None
    number_of_frames: int | None
    frame_duration: float | None
    frame_time: float | None
    radiopharmaceutical: str | None
    tracer_code_meaning: str | None
    manufacturer: str | None
    scanner_model: str | None
    pixel_spacing: str | None
    slice_thickness: float | None
    rows: int | None
    columns: int | None
    series_instance_uid: str | None
    study_instance_uid: str | None
    dicom_dir: str
    sample_dicom: str


def extract_dicom_metadata(
    cohort: str,
    site: str | None,
    subject_id: str,
    session_id: str | None,
    dicom_dir: Path,
    selection_status: str | None = None,
) -> DicomMetadata | None:
    sample = _find_sample_dicom(dicom_dir)
    if sample is None:
        return None

    ds = dcm.dcmread(str(sample), stop_before_pixels=True)

    frame_duration = _safe_float(ds.get("FrameTime"))
    if frame_duration is None:
        frame_duration = _safe_float(ds.get("ActualFrameDuration"))

    rph_name, tracer_meaning = _radiopharmaceutical_info(ds)

    return DicomMetadata(
        cohort=cohort,
        site=site,
        subject_id=subject_id,
        session_id=session_id,
        selection_status=selection_status,
        modality=_safe_str(ds.get("Modality")),
        series_description=_safe_str(ds.get("SeriesDescription")),
        protocol_name=_safe_str(ds.get("ProtocolName")),
        image_type=_image_type(ds),
        study_date=_safe_str(ds.get("StudyDate")),
        series_date=_safe_str(ds.get("SeriesDate")),
        study_time=_safe_str(ds.get("StudyTime")),
        series_time=_safe_str(ds.get("SeriesTime")),
        acquisition_time=_safe_str(ds.get("AcquisitionTime")),
        attenuation_correction_method=_safe_str(ds.get("AttenuationCorrectionMethod")),
        reconstruction_method=_safe_str(ds.get("ReconstructionMethod")),
        units=_safe_str(ds.get("Units")),
        number_of_frames=_safe_int(ds.get("NumberOfFrames")),
        frame_duration=frame_duration,
        frame_time=_safe_float(ds.get("FrameTime")),
        radiopharmaceutical=rph_name,
        tracer_code_meaning=tracer_meaning,
        manufacturer=_safe_str(ds.get("Manufacturer")),
        scanner_model=_safe_str(ds.get("ManufacturerModelName")),
        pixel_spacing=_pixel_spacing(ds),
        slice_thickness=_safe_float(ds.get("SliceThickness")),
        rows=_safe_int(ds.get("Rows")),
        columns=_safe_int(ds.get("Columns")),
        series_instance_uid=_safe_str(ds.get("SeriesInstanceUID")),
        study_instance_uid=_safe_str(ds.get("StudyInstanceUID")),
        dicom_dir=str(dicom_dir.absolute()),
        sample_dicom=str(sample.absolute()),
    )


def write_metadata_parquet(records: list[DicomMetadata], output_path: Path) -> None:
    rows = [asdict(record) for record in records]
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)


def _find_sample_dicom(dicom_dir: Path) -> Path | None:
    # DICOM files may be named "<n>.dcm" or extensionless "IM_<n>" / "MR.<uid>" (Philips).
    for pattern in ("**/*.dcm", "**/IM_*", "**/MR.*"):
        for dcm_file in dicom_dir.glob(pattern):
            if dcm_file.is_file():
                return dcm_file
    return None


def _safe_str(value) -> str | None:
    if value is None:
        return None
    return str(value)


def _safe_int(value) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _safe_float(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _pixel_spacing(ds: dcm.Dataset) -> str | None:
    spacing = ds.get("PixelSpacing")
    if spacing is None:
        return None
    try:
        return ",".join(str(val) for val in spacing)
    except TypeError:
        return None


def _image_type(ds: dcm.Dataset) -> str | None:
    image_type = ds.get("ImageType")
    if image_type is None:
        return None
    if isinstance(image_type, (list, tuple)):
        return "\\".join(str(val) for val in image_type)
    return str(image_type)


def _radiopharmaceutical_info(ds: dcm.Dataset) -> tuple[str | None, str | None]:
    rph_seq = ds.get("RadiopharmaceuticalInformationSequence")
    if not rph_seq:
        return None, None
    item = rph_seq[0]
    name = _safe_str(item.get("Radiopharmaceutical"))
    tracer_code = item.get("RadiopharmaceuticalCodeSequence")
    if tracer_code:
        code = tracer_code[0]
        meaning = _safe_str(code.get("CodeMeaning"))
    else:
        meaning = None
    return name, meaning
