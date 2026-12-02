"""Reject unusable classified DWI before accepting converted BIDS outputs."""
import gzip
import io
import struct
import subprocess
import tarfile
from dataclasses import replace

import pytest

from adni_dicom2bids.converter import ADNIConverter
from adni_dicom2bids.modalities.base import ScanInfo
from dicom2bids_utils.dwi_gradients import archive_gradient_qc, gradient_qc, validate_dwi_files


def image_bytes(volumes=2):
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 4, 2, 2, 2, volumes, 1, 1, 1)
    return gzip.compress(header)


def write_dwi(base, bvals="0 1000", bvecs="0 1\n0 0\n0 0", volumes=2):
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix(".nii.gz").write_bytes(image_bytes(volumes))
    base.with_suffix(".bval").write_text(bvals)
    base.with_suffix(".bvec").write_text(bvecs)
    base.with_suffix(".json").write_text("{}")


@pytest.mark.parametrize("bvals,bvecs,reason", [
    ("0 0", "0 0\n0 0\n0 0", "dwi_all_zero_bvals"),
    ("0 1000", "0 0\n0 0\n0 0", "dwi_zero_diffusion_bvec"),
    ("0 nan", "0 1\n0 0\n0 0", "dwi_nonfinite_gradients"),
    ("0 -1000", "0 1\n0 0\n0 0", "dwi_negative_bvals"),
    ("0 1000", "0 1\n0\n0 0", "dwi_gradient_count_mismatch"),
    ("0 abc", "0 1\n0 0\n0 0", "dwi_malformed_gradients"),
    ("0 100", "0 1\n0 0\n0 0", "dwi_no_diffusion_volumes"),
])
def test_reason_coded_gradient_failures(bvals, bvecs, reason):
    result = gradient_qc((2, 2, 2, 2), bvals, bvecs)
    assert not result["eligible"] and result["reason_code"] == reason


def test_opposing_valid_vectors_do_not_cancel():
    assert gradient_qc((2, 2, 2, 3), "0 1000 1000", "0 1 -1\n0 0 0\n0 0 0")["eligible"]


def test_archive_audit_ignores_b0_fieldmaps_and_preserves_source(tmp_path):
    stem = "sub-A/ses-M000/dwi/sub-A_ses-M000_dwi"
    raw = tmp_path / "archive.tar"
    with tarfile.open(raw, "w") as stream:
        for name, data in {
            stem + ".nii.gz": image_bytes(), stem + ".bval": b"0 1000",
            stem + ".bvec": b"0 1\n0 0\n0 0",
            "sub-A/ses-M000/fmap/sub-A_ses-M000_dir-reverse_epi.nii.gz": b"b0-only reference",
        }.items():
            member = tarfile.TarInfo("data/bids/" + name)
            member.size = len(data)
            stream.addfile(member, io.BytesIO(data))
    archive = tmp_path / "archive.tar.zst"
    subprocess.run(["zstd", "-q", str(raw), "-o", str(archive)], check=True)
    before = archive.read_bytes()
    results = archive_gradient_qc(archive)
    assert set(results) == {stem} and results[stem]["eligible"]
    assert archive.read_bytes() == before


def test_file_guard_is_read_only(tmp_path):
    base = tmp_path / "sub-A_ses-M000_dwi"
    write_dwi(base, bvals="0 0")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert validate_dwi_files(base.with_suffix(".nii.gz"))["reason_code"] == "dwi_all_zero_bvals"
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_converter_excludes_zero_gradients_and_keeps_same_session_t1(tmp_path, monkeypatch):
    import adni_dicom2bids.converter as module
    converter = object.__new__(ADNIConverter)
    converter.bids_dir = tmp_path / "bids"
    converter.resume = False
    scan = ScanInfo("999_S_0014", "ADNI999S0014", "m78", "M078", "DWI", None,
                    "1241880", "1", None, tmp_path / "dicom", "Axial DTI")
    t1 = replace(scan, modality="T1", image_id="1241872")
    anat = converter.bids_dir / "sub-ADNI999S0014/ses-M078/anat/sub-ADNI999S0014_ses-M078_T1w.nii.gz"
    anat.parent.mkdir(parents=True)
    anat.write_bytes(b"valid T1 is not a diffusion series")
    monkeypatch.setattr(module, "isolate_dicoms", lambda *a: tmp_path / "dicom")
    monkeypatch.setattr(module, "cleanup_dcm2niix_outputs", lambda *a: None)
    monkeypatch.setattr(module, "cleanup_tmp_dicom_folder", lambda *a: None)
    def convert(**kwargs):
        write_dwi(kwargs["output_dir"] / kwargs["output_fmt"], bvals="0 0")
        return True
    monkeypatch.setattr(module, "run_dcm2niix", convert)
    real_convert = converter._convert_scan
    monkeypatch.setattr(converter, "_convert_scan", lambda selected: real_convert(selected) if selected.modality == "DWI" else None)
    converted, excluded = converter._run_conversions([t1, scan], 1)
    assert converted == [t1]
    assert excluded[0][0].image_id == "1241880"
    assert excluded[0][1] == "dwi_all_zero_bvals"
    assert anat.is_file()
    assert not list(converter.bids_dir.glob("sub-*/ses-*/dwi/*"))
