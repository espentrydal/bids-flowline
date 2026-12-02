from __future__ import annotations

from datetime import date
from pathlib import Path

from acid_dicom2bids.converter import ACIDConverter, ACIDScan


def _converter(tmp_path: Path) -> ACIDConverter:
    dataset = tmp_path / "dataset"
    bids = tmp_path / "bids"
    dataset.mkdir()
    return ACIDConverter(dataset_dir=dataset, bids_dir=bids)


def test_already_converted_checks_dwi_sidecars(tmp_path: Path) -> None:
    converter = _converter(tmp_path)
    subject_dir = tmp_path / "bids" / "sub-X" / "ses-M000" / "dwi"
    subject_dir.mkdir(parents=True)
    output = "sub-X_ses-M000_dwi"

    (subject_dir / f"{output}.nii.gz").write_text("x")
    assert converter._already_converted(subject_dir, output, "dwi") is False

    (subject_dir / f"{output}.bval").write_text("x")
    (subject_dir / f"{output}.bvec").write_text("x")
    assert converter._already_converted(subject_dir, output, "dwi") is True


def test_apply_defaced_if_available(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    bids = tmp_path / "bids"
    defaced = tmp_path / "defaced"
    dataset.mkdir()
    defaced.mkdir()
    converter = ACIDConverter(dataset_dir=dataset, bids_dir=bids, defaced_dir=defaced)

    source = defaced / "sub-ABC" / "ses-20190101" / "sub-ABC_ses-20190101_T1w_defaced.nii.gz"
    source.parent.mkdir(parents=True)
    source.write_text("defaced")

    subject_dir = bids / "sub-ABC" / "ses-M000" / "anat"
    subject_dir.mkdir(parents=True)
    output = "sub-ABC_ses-M000_T1w"
    original = subject_dir / f"{output}.nii.gz"
    original.write_text("original")

    converter._apply_defaced_if_available(
        subject_label="ABC",
        scan_date=None,
        modality="T1w",
        subject_dir=subject_dir,
        output_name=output,
    )

    target = subject_dir / "sub-ABC_ses-M000_desc-defaced_T1w.nii.gz"
    assert target.read_text() == "defaced"
    assert not original.exists()


def test_build_session_lookup_uses_months_from_baseline(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    bids = tmp_path / "bids"
    dataset.mkdir()
    converter = ACIDConverter(dataset_dir=dataset, bids_dir=bids, normalize_sessions=True)

    scans = [
        ACIDScan(
            subject_id="ABC",
            subject_label="ABC",
            scan_date=date(2020, 1, 15),
            modality="dwi",
            dicom_dir=dataset,
        ),
        ACIDScan(
            subject_id="ABC",
            subject_label="ABC",
            scan_date=date(2020, 7, 15),
            modality="dwi",
            dicom_dir=dataset,
        ),
    ]

    lookup = converter._build_session_lookup(scans)

    assert lookup[("ABC", date(2020, 1, 15))] == "M000"
    assert lookup[("ABC", date(2020, 7, 15))] == "M006"


def test_copy_defaced_anat_uses_normalized_session_names(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    bids = tmp_path / "bids"
    defaced = tmp_path / "defaced"
    dataset.mkdir()
    defaced.mkdir()
    converter = ACIDConverter(
        dataset_dir=dataset,
        bids_dir=bids,
        defaced_dir=defaced,
        normalize_sessions=True,
    )

    source_1 = defaced / "sub-ABC" / "ses-20200115" / "sub-ABC_ses-20200115_T1w_defaced.nii.gz"
    source_2 = defaced / "sub-ABC" / "ses-20200715" / "sub-ABC_ses-20200715_T1w_defaced.nii.gz"
    source_1.parent.mkdir(parents=True)
    source_2.parent.mkdir(parents=True)
    source_1.write_text("early")
    source_2.write_text("late")

    converter._session_lookup = {
        ("ABC", date(2020, 1, 15)): "M000",
        ("ABC", date(2020, 7, 15)): "M006",
    }
    converter._copy_defaced_anat()

    assert (bids / "sub-ABC" / "ses-M000" / "anat" / "sub-ABC_ses-M000_desc-defaced_T1w.nii.gz").exists()
    assert (bids / "sub-ABC" / "ses-M006" / "anat" / "sub-ABC_ses-M006_desc-defaced_T1w.nii.gz").exists()


def test_apply_defaced_if_available_renames_sidecar_for_flair(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    bids = tmp_path / "bids"
    defaced = tmp_path / "defaced"
    dataset.mkdir()
    defaced.mkdir()
    converter = ACIDConverter(dataset_dir=dataset, bids_dir=bids, defaced_dir=defaced)

    source = defaced / "sub-ABC" / "ses-20190101" / "sub-ABC_ses-20190101_FLAIR_defaced.nii.gz"
    source.parent.mkdir(parents=True)
    source.write_text("defaced-flair")

    subject_dir = bids / "sub-ABC" / "ses-M000" / "anat"
    subject_dir.mkdir(parents=True)
    output = "sub-ABC_ses-M000_FLAIR"
    (subject_dir / f"{output}.nii.gz").write_text("original")
    (subject_dir / f"{output}.json").write_text('{"SeriesDescription":"FLAIR"}')

    converter._apply_defaced_if_available(
        subject_label="ABC",
        scan_date=None,
        modality="FLAIR",
        subject_dir=subject_dir,
        output_name=output,
    )

    assert (subject_dir / "sub-ABC_ses-M000_desc-defaced_FLAIR.nii.gz").exists()
    assert (subject_dir / "sub-ABC_ses-M000_desc-defaced_FLAIR.json").exists()
    assert not (subject_dir / f"{output}.nii.gz").exists()
    assert not (subject_dir / f"{output}.json").exists()


def test_convert_scan_removes_partial_dwi_when_bvec_bval_missing(monkeypatch, tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    bids = tmp_path / "bids"
    dicom_dir = dataset / "dicom"
    dicom_dir.mkdir(parents=True)
    converter = ACIDConverter(dataset_dir=dataset, bids_dir=bids)

    scan = ACIDScan(
        subject_id="ABC",
        subject_label="ABC",
        scan_date=date(2020, 1, 15),
        modality="dwi",
        dicom_dir=dicom_dir,
    )

    def _fake_run(*, input_dir, output_dir, output_fmt, compress, bids_sidecar):
        (output_dir / f"{output_fmt}.nii").write_text("x")
        return True

    monkeypatch.setattr("acid_dicom2bids.converter.run_dcm2niix", _fake_run)
    converter._convert_scan(scan)

    out_dir = bids / "sub-ABC" / "ses-M000" / "dwi"
    assert list(out_dir.glob("sub-ABC_ses-M000_dwi*")) == []


def test_cleanup_legacy_artifacts_removes_adc_files(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    bids = tmp_path / "bids"
    dataset.mkdir()
    dwi_dir = bids / "sub-ABC" / "ses-M000" / "dwi"
    dwi_dir.mkdir(parents=True)
    adc_file = dwi_dir / "sub-ABC_ses-M000_dwi_ADC.nii"
    adc_file.write_text("x")

    converter = ACIDConverter(dataset_dir=dataset, bids_dir=bids)
    converter._cleanup_legacy_artifacts()

    assert not adc_file.exists()
