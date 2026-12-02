from types import SimpleNamespace

import pytest

from adni_dicom2bids.converter import ADNIConverter
from adni_dicom2bids.utils.mri_resume import MRIReceipts, source_fingerprint


def setup_scan(tmp_path):
    source = tmp_path / "dicoms"
    source.mkdir()
    (source / "image.dcm").write_bytes(b"source")
    scan = SimpleNamespace(
        subject_id="999_S_0003", bids_subject="ADNI999S0003", bids_session="M000",
        viscode="bl", modality="T1", image_id="1", series_id="2", dicom_path=source,
    )
    converter = object.__new__(ADNIConverter)
    converter.bids_dir = tmp_path / "bids"
    converter.resume = True
    converter._subjects_list = None
    converter.modalities = ["T1"]
    base = converter._scan_output_base(scan)
    base.parent.mkdir(parents=True)
    base.with_suffix(".nii.gz").write_bytes(b"converted")
    base.with_suffix(".json").write_text("{}")
    return converter, scan, base


def test_receipt_binds_image_method_source_and_output(tmp_path):
    converter, scan, base = setup_scan(tmp_path)
    receipts = MRIReceipts(converter.bids_dir, "method")
    source = source_fingerprint(scan)
    receipts.save(scan, base, source)
    assert receipts.reusable(scan, base, source)
    scan.image_id = "3"
    assert not receipts.reusable(scan, base, source_fingerprint(scan))
    scan.image_id = "1"
    (scan.dicom_path / "image.dcm").write_bytes(b"changed source")
    assert not receipts.reusable(scan, base, source_fingerprint(scan))


def test_legacy_output_is_not_adopted_or_deleted(tmp_path):
    converter, scan, base = setup_scan(tmp_path)
    receipts = MRIReceipts(converter.bids_dir, "method")
    with pytest.raises(RuntimeError, match="Unverified legacy"):
        receipts.reusable(scan, base, source_fingerprint(scan))
    assert base.with_suffix(".nii.gz").read_bytes() == b"converted"


def test_method_change_requires_review(tmp_path):
    converter, scan, base = setup_scan(tmp_path)
    source = source_fingerprint(scan)
    MRIReceipts(converter.bids_dir, "old").save(scan, base, source)
    with pytest.raises(RuntimeError, match="method changed"):
        MRIReceipts(converter.bids_dir, "new").reusable(scan, base, source)


@pytest.mark.parametrize("extension", [".nii.gz", ".json"])
def test_output_tampering_or_partial_output_requires_retry(tmp_path, extension):
    converter, scan, base = setup_scan(tmp_path)
    source = source_fingerprint(scan)
    receipts = MRIReceipts(converter.bids_dir, "method")
    receipts.save(scan, base, source)
    base.with_suffix(extension).write_bytes(b"changed")
    assert not receipts.reusable(scan, base, source)
    base.with_suffix(extension).unlink()
    assert not receipts.reusable(scan, base, source)


def test_run_resumes_and_preflight_failure_preserves_outputs(tmp_path, monkeypatch):
    converter, scan, base = setup_scan(tmp_path)
    from adni_dicom2bids.utils import mri_resume
    monkeypatch.setattr(mri_resume, "method_fingerprint", lambda: "method")
    receipts = MRIReceipts(converter.bids_dir, "method")
    receipts.save(scan, base, source_fingerprint(scan))
    monkeypatch.setattr(converter, "_convert_scan", lambda scan: pytest.fail("reconverted finished scan"))
    assert converter._run_conversions([scan], 1) == ([scan], [])
    receipts.invalidate(base)
    with pytest.raises(RuntimeError, match="Unverified legacy"):
        converter._run_conversions([scan], 1)
    assert base.with_suffix(".nii.gz").read_bytes() == b"converted"


def test_failed_conversion_invalidates_receipt(tmp_path, monkeypatch):
    converter, scan, base = setup_scan(tmp_path)
    from adni_dicom2bids.utils import mri_resume
    monkeypatch.setattr(mri_resume, "method_fingerprint", lambda: "method")
    receipts = MRIReceipts(converter.bids_dir, "method")
    receipts.save(scan, base, source_fingerprint(scan))
    base.with_suffix(".nii.gz").unlink()
    def fail(scan):
        raise RuntimeError("conversion failed")
    monkeypatch.setattr(converter, "_convert_scan", fail)
    with pytest.raises(RuntimeError, match="selected ADNI scans failed"):
        converter._run_conversions([scan], 1)
    assert not receipts.path(base).exists()


def test_prune_removes_unselected_stem_but_preserves_other_modality(tmp_path):
    converter, scan, base = setup_scan(tmp_path)
    table = base.parent.parent / "sub-ADNI999S0003_ses-M000_scans.tsv"
    table.write_text("filename\tscan_id\nanat/" + base.name + ".nii.gz\t1\n")
    pet = base.parent.parent / "pet"
    pet.mkdir()
    (pet / "keep.nii.gz").write_bytes(b"PET")
    scan.bids_session = "M012"
    converter._prune_unselected_mri([scan], MRIReceipts(converter.bids_dir, "method"))
    assert not base.with_suffix(".nii.gz").exists()
    assert not base.with_suffix(".json").exists()
    assert (pet / "keep.nii.gz").read_bytes() == b"PET"


def test_interrupted_unit_retries_instead_of_becoming_legacy(tmp_path, monkeypatch):
    converter, scan, base = setup_scan(tmp_path)
    from adni_dicom2bids.utils import mri_resume
    monkeypatch.setattr(mri_resume, "method_fingerprint", lambda: "method")
    receipts = MRIReceipts(converter.bids_dir, "method")
    receipts.begin(base, source_fingerprint(scan))
    base.with_suffix(".nii.gz").write_bytes(b"partial")
    calls = []
    def convert(scan):
        calls.append(scan.image_id)
        base.parent.mkdir(parents=True, exist_ok=True)
        base.with_suffix(".nii.gz").write_bytes(b"finished")
        base.with_suffix(".json").write_text("{}")
    monkeypatch.setattr(converter, "_convert_scan", convert)
    assert converter._run_conversions([scan], 1) == ([scan], [])
    assert calls == ["1"]
    assert receipts.reusable(scan, base, source_fingerprint(scan))


def test_reviewed_equivalence_restamps_with_history(tmp_path):
    import json
    converter, scan, base = setup_scan(tmp_path)
    source = source_fingerprint(scan)
    MRIReceipts(converter.bids_dir, "old").save(scan, base, source)
    equivalences = tmp_path / "equivalences.yaml"
    equivalences.write_text(
        "equivalences:\n  - component: method\n    from: old\n    to: new\n"
        "    reason: verified output-neutral change\n    decided: 2026-10-19\n"
    )
    receipts = MRIReceipts(converter.bids_dir, "new", equivalences)
    assert receipts.reusable(scan, base, source)
    saved = json.loads(receipts.path(base).read_text())
    assert saved["components"]["method"] == "new"
    assert saved["history"][0]["accepted"][0]["reason"] == "verified output-neutral change"


def test_zip_source_check_rejects_stale_extraction_and_ignores_marker(tmp_path):
    import zipfile
    from adni_dicom2bids.utils.mri_resume import MRISources
    _, scan, _ = setup_scan(tmp_path)
    (scan.dicom_path / ".complete").touch()
    archive = tmp_path / "raw.zip"
    scan.dicom_zip_path = archive
    scan.dicom_zip_member_dir = "ADNI/subject/sequence/date/I1"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(scan.dicom_zip_member_dir + "/image.dcm", b"source")
    with MRISources() as sources:
        assert sources.fingerprint(scan) == source_fingerprint(scan)
    (scan.dicom_path / "image.dcm").write_bytes(b"stale cached DICOM")
    with MRISources() as sources:
        with pytest.raises(RuntimeError, match="differs from current ZIP bytes"):
            sources.fingerprint(scan)
