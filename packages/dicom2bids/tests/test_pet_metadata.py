from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from dicom2bids_utils.pet_metadata import (
    PetMetadataError,
    finalize_pet_sidecar,
    load_pet_metadata_overrides,
)


def _write_pet_dicom(path: Path, radiopharmaceutical: str | None = "FDG") -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    rph = Dataset()
    if radiopharmaceutical is not None:
        rph.Radiopharmaceutical = radiopharmaceutical
    rph.RadionuclideTotalDose = 185_000_000
    rph.RadiopharmaceuticalStartTime = "115500"
    rph.RadiopharmaceuticalRoute = "IV bolus"
    ds = Dataset()
    ds.file_meta = file_meta
    ds.preamble = b"\0" * 128
    ds.SOPInstanceUID = generate_uid()
    ds.Modality = "PT"
    ds.RadiopharmaceuticalInformationSequence = Sequence([rph])
    ds.AcquisitionTime = "120000"
    ds.ActualFrameDuration = 300_000
    ds.ReconstructionMethod = "OSEM"
    ds.AttenuationCorrectionMethod = "CTAC"
    ds.Manufacturer = "Example"
    ds.ManufacturerModelName = "Scanner"
    ds.Units = "BQML"
    ds.CorrectedImage = ["ATTN", "DECY"]
    ds.DecayCorrection = "START"
    path.parent.mkdir(parents=True, exist_ok=True)
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)


def _set_dicom_fields(path: Path, **fields: object) -> None:
    ds = pydicom.dcmread(str(path))
    for name, value in fields.items():
        setattr(ds, name, value)
    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)


def test_finalize_pet_sidecar_enriches_source_metadata(tmp_path: Path) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps(
            {
                "AcquisitionMode": "list mode",
                "ReconMethodParameterLabels": ["subsets", "iterations"],
                "ReconMethodParameterUnits": ["none", "none"],
                "ReconMethodParameterValues": [21, 3],
                "ReconFilterType": "Gaussian",
                "ReconFilterSize": 5.0,
            }
        ),
        encoding="utf-8",
    )

    finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")

    result = json.loads(sidecar.read_text(encoding="utf-8"))
    assert result["TracerRadionuclide"] == "F18"
    assert result["InjectedRadioactivity"] == 185_000_000
    assert result["TimeZero"] == "11:55:00"
    assert result["ModeOfAdministration"] == "iv bolus"
    assert result["ScanStart"] == 300
    assert result["FrameDuration"] == [300]
    assert result["ImageDecayCorrectionTime"] == 300
    assert result["Units"] == "Bq/mL"


def test_finalize_pet_sidecar_replaces_dcm2niix_zero_scan_start(
    tmp_path: Path,
) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(
        nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)),
        nifti,
    )
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps(
            {
                "TimeZero": "11:55:00",
                "InjectionStart": 0.0,
                "ScanStart": 0.0,
                "AcquisitionMode": "static",
                "ReconMethodParameterLabels": ["none"],
                "ReconFilterType": "none",
                "ReconFilterSize": 0,
            }
        ),
        encoding="utf-8",
    )

    finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")

    result = json.loads(sidecar.read_text(encoding="utf-8"))
    assert result["TimeZero"] == "11:55:00"
    assert result["InjectionStart"] == 0.0
    assert result["ScanStart"] == 300
    assert result["ImageDecayCorrectionTime"] == 300


def test_governed_timing_override_recomputes_decay_correction_time(
    tmp_path: Path,
) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(
        nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)),
        nifti,
    )
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps(
            {
                "TimeZero": "11:55:00",
                "InjectionStart": 0.0,
                "ScanStart": 0.0,
                "ImageDecayCorrectionTime": 0.0,
                "AcquisitionMode": "static",
                "ReconMethodParameterLabels": ["none"],
                "ReconFilterType": "none",
                "ReconFilterSize": 0,
            }
        ),
        encoding="utf-8",
    )

    finalize_pet_sidecar(
        sidecar,
        nifti,
        dicom_dir,
        "PET_FDG",
        overrides={
            "TimeZero": "12:00:00",
            "InjectionStart": -300.0,
            "ScanStart": 0.0,
        },
    )

    result = json.loads(sidecar.read_text(encoding="utf-8"))
    assert result["TimeZero"] == "12:00:00"
    assert result["InjectionStart"] == -300.0
    assert result["ScanStart"] == 0.0
    assert result["ImageDecayCorrectionTime"] == 0.0


def test_finalize_pet_sidecar_maps_dicom_convolution_kernel(tmp_path: Path) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps(
            {
                "ConvolutionKernel": "Rad: rectangle 4.3 mm Ax: rectangle 6.5 mm",
                "AcquisitionMode": "static",
                "ReconMethodParameterLabels": ["none"],
            }
        ),
        encoding="utf-8",
    )

    finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")

    result = json.loads(sidecar.read_text(encoding="utf-8"))
    assert result["ReconFilterType"].startswith("Rad:")
    assert result["ReconFilterSize"] == [4.3, 6.5]


def test_finalize_pet_sidecar_maps_all_pass_kernel_to_no_filter(tmp_path: Path) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps(
            {
                "ConvolutionKernel": "All-pass",
                "AcquisitionMode": "static",
                "ReconMethodParameterLabels": ["none"],
            }
        ),
        encoding="utf-8",
    )

    finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")

    result = json.loads(sidecar.read_text(encoding="utf-8"))
    assert result["ReconFilterType"] == "none"
    assert result["ReconFilterSize"] == 0


@pytest.mark.parametrize(
    ("model", "reconstruction", "rows", "thickness", "source"),
    [
        ("Discovery STE", "3D IR", 128, 3.27, "ADNI3"),
        ("Discovery MI DR", "VPHD", 192, 3.27, "ADNI4"),
    ],
)
def test_finalize_pet_sidecar_maps_exact_adni_ge_protocol(
    tmp_path: Path,
    model: str,
    reconstruction: str,
    rows: int,
    thickness: float,
    source: str,
) -> None:
    dicom_dir = tmp_path / "dicom"
    dicom = dicom_dir / "image.dcm"
    _write_pet_dicom(dicom)
    _set_dicom_fields(
        dicom,
        Manufacturer="GE MEDICAL SYSTEMS",
        ManufacturerModelName=model,
        ReconstructionMethod=reconstruction,
        Rows=rows,
        Columns=rows,
        SliceThickness=thickness,
    )
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps(
            {"AcquisitionMode": "static", "ReconMethodParameterLabels": ["none"]}
        ),
        encoding="utf-8",
    )

    finalize_pet_sidecar(
        sidecar,
        nifti,
        dicom_dir,
        "PET_FDG",
        adni_fdg_protocol_filters=True,
    )

    result = json.loads(sidecar.read_text(encoding="utf-8"))
    assert result["ReconFilterType"] == "none"
    assert result["ReconFilterSize"] == 0
    assert source in result["ADNIPETReconFilterMetadataSource"]


def test_finalize_pet_sidecar_rejects_partial_adni_ge_protocol_match(tmp_path: Path) -> None:
    dicom_dir = tmp_path / "dicom"
    dicom = dicom_dir / "image.dcm"
    _write_pet_dicom(dicom)
    _set_dicom_fields(
        dicom,
        Manufacturer="GE MEDICAL SYSTEMS",
        ManufacturerModelName="Discovery MI",
        ReconstructionMethod="VPHD",
        Rows=192,
        Columns=192,
        SliceThickness=3.27,
    )
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps({"ReconMethodParameterLabels": ["none"]}), encoding="utf-8"
    )

    with pytest.raises(PetMetadataError, match="ReconFilterType"):
        finalize_pet_sidecar(
            sidecar,
            nifti,
            dicom_dir,
            "PET_FDG",
            adni_fdg_protocol_filters=True,
        )


def test_finalize_pet_sidecar_expands_scatter_fraction_per_frame(tmp_path: Path) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(
        nib.Nifti1Image(np.zeros((2, 2, 2, 3), dtype=np.float32), np.eye(4)),
        nifti,
    )
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps(
            {
                "ScatterFraction": 0.2,
                "FrameTimesStart": [0, 300, 600],
                "FrameDuration": [300, 300, 300],
                "ReconMethodParameterLabels": ["none"],
                "ReconFilterType": "none",
            }
        ),
        encoding="utf-8",
    )

    finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")

    assert json.loads(sidecar.read_text(encoding="utf-8"))["ScatterFraction"] == [
        0.2,
        0.2,
        0.2,
    ]


def test_finalize_pet_sidecar_rejects_unresolved_required_fields(tmp_path: Path) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text("{}", encoding="utf-8")

    with pytest.raises(PetMetadataError, match="ReconMethodParameterLabels"):
        finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")


def test_finalize_pet_sidecar_does_not_invent_dynamic_frame_timing(
    tmp_path: Path,
) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(
        nib.Nifti1Image(np.zeros((2, 2, 2, 4), dtype=np.float32), np.eye(4)),
        nifti,
    )
    sidecar = tmp_path / "scan.json"
    sidecar.write_text("{}", encoding="utf-8")

    with pytest.raises(PetMetadataError) as error:
        finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")

    assert "FrameDuration" in str(error.value)
    assert "FrameTimesStart" in str(error.value)


def test_finalize_pet_sidecar_rejects_timing_with_wrong_frame_count(tmp_path: Path) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text(
        json.dumps({"FrameDuration": [300, 300], "FrameTimesStart": [0, 300]}),
        encoding="utf-8",
    )

    with pytest.raises(PetMetadataError, match="frame timing does not match NIfTI frame count"):
        finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")


def test_finalize_pet_sidecar_does_not_stamp_fdg_facts_on_other_tracers(
    tmp_path: Path,
) -> None:
    """A C11 tracer must never inherit F18 identity or FDG radiochemistry."""
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm", radiopharmaceutical="PIB")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text("{}", encoding="utf-8")

    with pytest.raises(PetMetadataError) as error:
        finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_PIB")

    # Injected mass and specific radioactivity are unknown here, so the scan
    # must fail closed rather than inherit FDG's "n/a".
    assert "InjectedMass" in str(error.value)
    assert "SpecificRadioactivity" in str(error.value)

    result = json.loads(sidecar.read_text(encoding="utf-8"))
    assert result["TracerRadionuclide"] == "C11"


def test_finalize_pet_sidecar_refuses_to_name_a_tracer_the_dicom_omits(
    tmp_path: Path,
) -> None:
    """A silent DICOM must quarantine the scan, not inherit the run's flag."""
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm", radiopharmaceutical=None)
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text("{}", encoding="utf-8")

    with pytest.raises(PetMetadataError) as error:
        finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")

    assert "TracerName" in str(error.value)
    assert "TracerRadionuclide" in str(error.value)
    assert "TracerName" not in json.loads(sidecar.read_text(encoding="utf-8"))


def test_finalize_pet_sidecar_rejects_a_dicom_tracer_that_contradicts_the_run(
    tmp_path: Path,
) -> None:
    """An amyloid scan must not be converted as part of an FDG run."""
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm", radiopharmaceutical="Florbetapir")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text("{}", encoding="utf-8")

    with pytest.raises(PetMetadataError, match="is not \\[18F\\]FDG"):
        finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")


@pytest.mark.parametrize(
    "spelling",
    ["FDG", "Fluorodeoxyglucose", "Fluorodeoxyglucose F^18^", "FDG -- fluorodeoxyglucose"],
)
def test_finalize_pet_sidecar_accepts_real_world_fdg_spellings(
    tmp_path: Path, spelling: str
) -> None:
    """These four spellings cover every FDG export in clinical PET archives."""
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm", radiopharmaceutical=spelling)
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text("{}", encoding="utf-8")

    with pytest.raises(PetMetadataError) as error:
        finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_FDG")

    # Fails on unrelated missing fields, never on tracer identity.
    assert "TracerName" not in str(error.value)
    result = json.loads(sidecar.read_text(encoding="utf-8"))
    assert result["TracerName"] == spelling
    assert result["TracerRadionuclide"] == "F18"


def test_finalize_pet_sidecar_rejects_unknown_tracer(tmp_path: Path) -> None:
    dicom_dir = tmp_path / "dicom"
    _write_pet_dicom(dicom_dir / "image.dcm")
    nifti = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)), nifti)
    sidecar = tmp_path / "scan.json"
    sidecar.write_text("{}", encoding="utf-8")

    with pytest.raises(PetMetadataError, match="Unknown PET tracer"):
        finalize_pet_sidecar(sidecar, nifti, dicom_dir, "PET_NEW")


def test_pet_metadata_overrides_flag_paths_that_matched_no_sidecar(
    tmp_path: Path,
) -> None:
    """A stale override path silently applies nothing, so it must fail loudly."""
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(
        json.dumps(
            {
                "sidecars": {
                    "sub-01/ses-M000/pet/sub-01_ses-M000_trc-18FFDG_pet.json": {
                        "metadata": {"AcquisitionMode": "list mode"},
                        "evidence": "scanner-export-01",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    overrides = load_pet_metadata_overrides(overrides_path)
    assert overrides is not None
    bids = tmp_path / "bids"

    overrides.for_sidecar(bids / "sub-01/ses-M000/pet/sub-01_ses-M000_pet.json", bids)
    with pytest.raises(PetMetadataError, match="did not match any produced sidecar"):
        overrides.assert_all_consumed()

    overrides.for_sidecar(
        bids / "sub-01/ses-M000/pet/sub-01_ses-M000_trc-18FFDG_pet.json", bids
    )
    overrides.assert_all_consumed()


def test_pet_metadata_overrides_require_evidence_and_are_sidecar_scoped(
    tmp_path: Path,
) -> None:
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(
        json.dumps(
            {
                "default_metadata": {"ModeOfAdministration": "bolus"},
                "default_evidence": "protocol-v1",
                "sidecars": {
                    "sub-01/ses-M000/pet/sub-01_ses-M000_trc-18FFDG_pet.json": {
                        "metadata": {"AcquisitionMode": "list mode"},
                        "evidence": "scanner-export-01",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    overrides = load_pet_metadata_overrides(overrides_path)
    assert overrides is not None
    bids = tmp_path / "bids"
    sidecar = bids / "sub-01/ses-M000/pet/sub-01_ses-M000_trc-18FFDG_pet.json"

    assert overrides.for_sidecar(sidecar, bids) == {
        "ModeOfAdministration": "bolus",
        "AcquisitionMode": "list mode",
    }


def test_pet_metadata_overrides_reject_unsupported_claims_without_evidence(
    tmp_path: Path,
) -> None:
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(
        json.dumps({"default_metadata": {"AcquisitionMode": "list mode"}}),
        encoding="utf-8",
    )

    with pytest.raises(PetMetadataError, match="default_evidence"):
        load_pet_metadata_overrides(overrides_path)


def test_adni_converter_refuses_pet_tracers_that_were_not_enabled(
    tmp_path: Path,
) -> None:
    """A broad modality selection must not sweep in amyloid/tau scans."""
    from adni_dicom2bids.converter import ADNIConverter

    with pytest.raises(ValueError, match="PET tracers not enabled"):
        ADNIConverter(
            dataset_dir=tmp_path,
            clinical_data_dir=tmp_path,
            external_clinical_dir=None,
            bids_dir=tmp_path / "bids",
            modalities=["PET_FDG", "PET_PIB"],
            visit_match_mode="scan_driven_dxsum",
            session_match_policy="nearest_session_180d",
        )


def test_adni_converter_removes_partial_output_after_pet_metadata_failure(
    tmp_path: Path,
) -> None:
    from adni_dicom2bids.converter import ADNIConverter
    from adni_dicom2bids.modalities.base import ScanInfo

    converter = object.__new__(ADNIConverter)
    converter.bids_dir = tmp_path
    scan = ScanInfo(
        subject_id="999_S_0016",
        bids_subject="ADNI999S0016",
        viscode="bl",
        bids_session="M000",
        modality="PET_FDG",
        tracer="FDG",
        image_id="1",
        series_id="1",
        scan_date=None,
        dicom_path=None,
        sequence_name="FDG",
    )
    pet_dir = tmp_path / "sub-ADNI999S0016/ses-M000/pet"
    pet_dir.mkdir(parents=True)
    partial = pet_dir / "sub-ADNI999S0016_ses-M000_trc-18FFDG_pet.nii.gz"
    partial_json = pet_dir / "sub-ADNI999S0016_ses-M000_trc-18FFDG_pet.json"
    partial.write_bytes(b"partial")
    partial_json.write_text("{}", encoding="utf-8")
    unrelated = pet_dir / "sub-ADNI999S0016_ses-M000_trc-OTHER_pet.nii.gz"
    unrelated.write_bytes(b"keep")

    converter._remove_failed_scan_outputs(scan)

    assert not partial.exists()
    assert not partial_json.exists()
    assert unrelated.exists()

    unrelated.unlink()
    stale_scans = pet_dir.parent / "sub-ADNI999S0016_ses-M000_scans.tsv"
    stale_scans.write_text("filename\n", encoding="utf-8")
    converter._remove_failed_scan_outputs(scan)
    assert not pet_dir.exists()
    assert not stale_scans.exists()


def test_adni_converter_records_all_pet_metadata_rejections_as_exclusions() -> None:
    from adni_dicom2bids.converter import ADNIConverter
    from adni_dicom2bids.modalities.base import ScanInfo

    scan = ScanInfo(
        subject_id="999_S_0016",
        bids_subject="ADNI999S0016",
        viscode="bl",
        bids_session="M000",
        modality="PET_FDG",
        tracer="FDG",
        image_id="1",
        series_id="1",
        scan_date=None,
        dicom_path=None,
        sequence_name="FDG",
    )

    assert ADNIConverter._pet_metadata_exclusion_reason(
        PetMetadataError("scan.json lacks required PET-BIDS metadata: ReconFilterType, ReconFilterSize"),
        scan,
    ) == "unresolved_reconstruction_filter"
    assert ADNIConverter._pet_metadata_exclusion_reason(
        PetMetadataError("scan.json lacks required PET-BIDS metadata: TracerName"), scan
    ) == "incomplete_pet_bids_metadata"
    assert ADNIConverter._pet_metadata_exclusion_reason(
        PetMetadataError("scan.json: DICOM reports radiopharmaceutical 'Solution', which is not [18F]FDG."),
        scan,
    ) == "contradictory_pet_tracer"
    assert ADNIConverter._pet_metadata_exclusion_reason(
        PetMetadataError("scan.json frame timing does not match NIfTI frame count: FrameTimesStart (2 != 1)"),
        scan,
    ) == "inconsistent_pet_frame_timing"
    assert ADNIConverter._pet_metadata_exclusion_reason(RuntimeError("dcm2niix failed"), scan) is None


def test_adni_converter_records_unconvertible_dwi_as_exclusions(tmp_path: Path) -> None:
    from adni_dicom2bids.converter import ADNIConverter
    from adni_dicom2bids.modalities.base import ScanInfo

    (tmp_path / "raw").mkdir()
    (tmp_path / "clinical").mkdir()
    converter = ADNIConverter(
        dataset_dir=tmp_path / "raw",
        clinical_data_dir=tmp_path / "clinical",
        external_clinical_dir=None,
        bids_dir=tmp_path / "bids",
        modalities=["DWI"],
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="nearest_session_180d",
    )
    scan = ScanInfo(
        subject_id="999_S_0017",
        bids_subject="ADNI999S0017",
        viscode="m12",
        bids_session="M012",
        modality="DWI",
        tracer=None,
        image_id="1",
        series_id="1",
        scan_date=None,
        dicom_path=None,
        sequence_name="DTI",
    )

    assert converter._conversion_exclusion_reason(
        RuntimeError("dcm2niix produced no NIfTI"), scan
    ) == "dwi_missing_nifti"
    assert converter._conversion_exclusion_reason(
        RuntimeError("DWI output is missing bvec/bval"), scan
    ) == "dwi_missing_gradients"
    assert converter._conversion_exclusion_reason(RuntimeError("unexpected error"), scan) is None


def test_adni_converter_resume_requires_complete_dwi_outputs(tmp_path: Path) -> None:
    from adni_dicom2bids.converter import ADNIConverter
    from adni_dicom2bids.modalities.base import ScanInfo

    (tmp_path / "raw").mkdir()
    (tmp_path / "clinical").mkdir()
    converter = ADNIConverter(
        dataset_dir=tmp_path / "raw",
        clinical_data_dir=tmp_path / "clinical",
        external_clinical_dir=None,
        bids_dir=tmp_path / "bids",
        modalities=["DWI"],
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="nearest_session_180d",
        resume=True,
    )
    scan = ScanInfo(
        subject_id="999_S_0017",
        bids_subject="ADNI999S0017",
        viscode="m12",
        bids_session="M012",
        modality="DWI",
        tracer=None,
        image_id="1",
        series_id="1",
        scan_date=None,
        dicom_path=None,
        sequence_name="DTI",
    )
    base = tmp_path / "bids/sub-ADNI999S0017/ses-M012/dwi/sub-ADNI999S0017_ses-M012_dwi"
    base.parent.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, 2), dtype=np.float32), np.eye(4)), base.with_suffix(".nii.gz"))

    assert not converter._has_complete_output(scan)
    base.with_suffix(".bvec").write_text("0 1\n0 0\n0 0\n", encoding="utf-8")
    base.with_suffix(".bval").write_text("0 1000\n", encoding="utf-8")
    assert converter._has_complete_output(scan)
    base.with_suffix(".bval").write_text("0 0\n", encoding="utf-8")
    from dicom2bids_utils.dwi_gradients import DWIGradientError
    with pytest.raises(DWIGradientError, match="all-zero"):
        converter._has_complete_output(scan)


def test_adni_converter_collects_mri_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import adni_dicom2bids.converter as converter_module
    from adni_dicom2bids.converter import ADNIConverter
    from adni_dicom2bids.modalities.base import ScanInfo

    (tmp_path / "raw").mkdir()
    (tmp_path / "clinical").mkdir()
    converter = ADNIConverter(
        dataset_dir=tmp_path / "raw",
        clinical_data_dir=tmp_path / "clinical",
        external_clinical_dir=None,
        bids_dir=tmp_path / "bids",
        modalities=["DWI"],
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="nearest_session_180d",
    )
    scan = ScanInfo(
        subject_id="999_S_0017",
        bids_subject="ADNI999S0017",
        viscode="m12",
        bids_session="M012",
        modality="DWI",
        tracer=None,
        image_id="1",
        series_id="1",
        scan_date=None,
        dicom_path=tmp_path / "dicom",
        sequence_name="DTI",
    )
    record = object()
    captured: dict[str, object] = {}

    def fake_extract(**kwargs: object) -> object:
        captured.update(kwargs)
        return record

    monkeypatch.setattr(converter_module, "extract_dicom_metadata", fake_extract)

    assert converter._collect_metadata([scan]) == [record]
    assert captured["selection_status"] == "modality:DWI"
