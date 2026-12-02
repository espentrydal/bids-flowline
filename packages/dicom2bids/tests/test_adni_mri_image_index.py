"""build_mri_image_index: derive T1/DWI candidates from ADNI MRI ZIP paths.

Companion to test_adni_mri_zip_index.py (which pins the raw layout). These tests
cover the index that closes the converter gap: T1/DWI scan candidates carrying
``_zip_path``/``_zip_member_dir`` so the existing handlers can convert MRI
straight from the IDA ZIPs, plus the MRIQC join.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import polars as pl
import pytest

from clinical_fixtures import explicit_loader
from adni_dicom2bids.metadata.mri_image_index import build_mri_image_index
from adni_dicom2bids.modalities.dwi import DWIHandler
from adni_dicom2bids.modalities.t1 import T1Handler

_SUBJ = "999_S_0003"
_T1 = f"ADNI/{_SUBJ}/Sagittal_3D_Accelerated_MPRAGE/2019-04-15_10_00_00.0/I9000001/ADNI_t1_S111_I9000001.dcm"
_DWI = f"ADNI/{_SUBJ}/Axial_DTI/2019-04-15_10_30_00.0/I9000002/ADNI_dwi_S222_I9000002.dcm"
_DWI_FA = f"ADNI/{_SUBJ}/Axial_DTI_FA/2019-04-15_10_30_00.0/I9000003/ADNI_fa_S223_I9000003.dcm"
_FMRI = f"ADNI/{_SUBJ}/Axial_rsfMRI__Eyes_Open_/2019-04-15_11_00_00.0/I9000004/ADNI_bold_S224_I9000004.dcm"


def _dicom_bytes() -> bytes:
    return (b"\0" * 128) + b"DICM" + (b"\0" * 16)


def _make_zip(tmp_path: Path) -> Path:
    raw = tmp_path / "adni-mri"
    raw.mkdir()
    with zipfile.ZipFile(raw / "3t-mri.zip", "w") as archive:
        for member in (_T1, _DWI, _DWI_FA, _FMRI):
            archive.writestr(member, _dicom_bytes())
    return raw


def test_index_keeps_only_raw_t1_and_dwi(tmp_path: Path) -> None:
    index = build_mri_image_index(_make_zip(tmp_path))
    assert index is not None
    mods = sorted(index.get_column("Modality").to_list())
    # T1 (MPRAGE) + DWI (raw Axial_DTI) kept; FA derivative and fMRI dropped.
    assert mods == ["DWI", "T1"]


def test_index_columns_satisfy_both_handlers(tmp_path: Path) -> None:
    index = build_mri_image_index(_make_zip(tmp_path))
    assert index is not None
    cols = set(index.columns)
    for required in (
        "SubjectID", "SUBJECT", "Sequence", "SEQUENCE", "Orig/Proc",
        "ScanDate", "SCANDATE", "ImageUID", "IMAGEUID", "SeriesID", "SERIESID",
        "MagStrength", "MAGSTRENGTH", "_zip_path", "_zip_member_dir",
    ):
        assert required in cols, required

    t1 = index.filter(pl.col("Modality") == "T1").row(0, named=True)
    assert t1["SubjectID"] == _SUBJ
    assert t1["Orig/Proc"] == "Original"
    assert t1["ImageUID"] == 9000001
    assert t1["MagStrength"] is None  # never infer field strength from delivery name
    assert t1["_zip_member_dir"].endswith("I9000001")


def test_mriqc_join_sets_field_strength_and_seriestype(tmp_path: Path) -> None:
    raw = _make_zip(tmp_path)
    # MRIQC marks the "MPRAGE" series as 1.5T -> should override the 3T default,
    # and classify the fMRI image as T1w (SeriesType authoritative).
    mri_qc = pl.DataFrame(
        {
            "image_id": [9000001, 9000004],
            "SeriesType": ["T1w", "T1w"],
            "MagneticFieldStrength": [1.5, 3.0],
        }
    )
    index = build_mri_image_index(raw, mri_qc=mri_qc)
    assert index is not None
    by_id = {r["ImageUID"]: r for r in index.iter_rows(named=True)}
    assert by_id[9000001]["MagStrength"] == 1.5
    # fMRI image promoted to T1 because MRIQC SeriesType says T1w
    assert by_id[9000004]["Modality"] == "T1"


def test_t1_handler_emits_zip_fields(tmp_path: Path) -> None:
    index = build_mri_image_index(
        _make_zip(tmp_path),
        mri_qc=pl.DataFrame({"image_id": [9000001], "MagneticFieldStrength": [3.0]}),
    )
    assert index is not None
    candidates = index.filter(pl.col("Modality") == "T1")
    scans = T1Handler().select_scans_from_candidates(_SUBJ, "bl", candidates)
    assert len(scans) == 1
    assert scans[0].dicom_zip_path is not None
    assert scans[0].dicom_zip_member_dir is not None
    assert scans[0].dicom_zip_member_dir.endswith("I9000001")
    assert scans[0].image_id == "9000001"


def test_prebuilt_index_loaded_from_env_without_rescan(tmp_path: Path, monkeypatch) -> None:
    """ADNI_MRI_INDEX makes get_mri_image_index load the cached parquet instead
    of re-scanning the ZIPs, round-tripping the _zip_* columns."""
    index = build_mri_image_index(_make_zip(tmp_path))
    assert index is not None
    parquet = tmp_path / "mri-image-index.parquet"
    index.write_parquet(parquet)

    clinical = tmp_path / "clinical"
    clinical.mkdir()
    empty_raw = tmp_path / "empty_raw"  # no *.zip -> build() would yield None
    empty_raw.mkdir()
    monkeypatch.setenv("ADNI_MRI_INDEX", str(parquet))

    loader = explicit_loader(clinical, imaging_data_dir=empty_raw)
    out = loader.get_mri_image_index()
    assert out is not None  # came from parquet, not a (None) rescan
    assert out.height == index.height
    assert "_zip_member_dir" in out.columns and "_zip_path" in out.columns
    # T1/DWI accessors still partition the cached index correctly
    assert loader.get_mprage_meta().get_column("Modality").unique().to_list() == ["T1"]


def test_dwi_handler_emits_zip_fields_and_excludes_derived(tmp_path: Path) -> None:
    index = build_mri_image_index(
        _make_zip(tmp_path),
        mri_qc=pl.DataFrame({"image_id": [9000002], "MagneticFieldStrength": [3.0]}),
    )
    assert index is not None
    candidates = index.filter(pl.col("Modality") != "T1")
    scans = DWIHandler().select_scans_from_candidates(_SUBJ, "bl", candidates)
    assert len(scans) == 1
    assert scans[0].dicom_zip_member_dir.endswith("I9000002")  # raw DTI, not FA
    assert scans[0].dicom_zip_path is not None


def _t1_candidates(rows: list[dict]) -> pl.DataFrame:
    base = {"SubjectID": _SUBJ, "Orig/Proc": "Original", "MagStrength": 3.0}
    return pl.DataFrame([{**base, **row} for row in rows])


def test_t1_ungraded_multi_candidate_picks_latest_image() -> None:
    candidates = _t1_candidates(
        [
            {"Sequence": "MPRAGE", "ImageUID": 100},
            {"Sequence": "MPRAGE", "ImageUID": 200},
        ]
    )
    scans = T1Handler().select_scans_from_candidates(_SUBJ, "bl", candidates, qc_df=None)
    assert [s.image_id for s in scans] == ["200"]
    assert scans[0].selection_tier == "tier2_t1like_3t+ungraded_latest"


def test_t1_single_ungraded_candidate_is_not_marked() -> None:
    candidates = _t1_candidates([{"Sequence": "MPRAGE", "ImageUID": 100}])
    scans = T1Handler().select_scans_from_candidates(_SUBJ, "bl", candidates, qc_df=None)
    assert scans[0].selection_tier == "tier2_t1like_3t"


@pytest.mark.parametrize("phase", ["ADNI1", "ADNIGO", "ADNI2", "ADNI3", "ADNI4"])
def test_t1_session_selection_has_no_protocol_phase_gate(phase: str) -> None:
    candidates = _t1_candidates(
        [
            {"Sequence": "MPRAGE", "ImageUID": 100, "Visit": "Baseline", "ScanDate": "2020-01-01"},
            {"Sequence": "MPRAGE", "ImageUID": 200, "Visit": "Baseline", "ScanDate": "2020-01-01"},
        ]
    )
    visits = pl.DataFrame(
        {"PTID": [_SUBJ], "VISCODE": ["bl"], "ORIGPROT": [phase], "EXAMDATE": ["2020-01-01"]}
    )
    handler = T1Handler()
    session_scans = handler.select_scans(_SUBJ, "bl", candidates, adnimerge_df=visits)
    candidate_scans = handler.select_scans_from_candidates(_SUBJ, "bl", candidates)
    assert [s.image_id for s in session_scans] == ["200"]
    assert session_scans[0].selection_tier == candidate_scans[0].selection_tier


def test_t1_hyphenated_mp_rage_is_t1_like() -> None:
    candidates = _t1_candidates([{"Sequence": "MP-RAGE", "ImageUID": 100}])
    scans = T1Handler().select_scans_from_candidates(_SUBJ, "bl", candidates)
    assert [s.image_id for s in scans] == ["100"]


def test_t1_nd_copy_excluded_after_name_normalisation() -> None:
    # ida_filenames turns "MPRAGE_ND" into "MPRAGE ND".
    candidates = _t1_candidates(
        [
            {"Sequence": "MPRAGE ND", "ImageUID": 200},
            {"Sequence": "MPRAGE", "ImageUID": 100},
        ]
    )
    scans = T1Handler().select_scans_from_candidates(_SUBJ, "bl", candidates)
    assert [s.image_id for s in scans] == ["100"]


def test_t1_mriqc_acceleration_overrides_name() -> None:
    candidates = _t1_candidates(
        [
            {"Sequence": "Accelerated Sagittal MPRAGE", "ImageUID": 200, "Acceleration": "Unaccelerated"},
            {"Sequence": "MPRAGE GRAPPA2", "ImageUID": 100, "Acceleration": "Accelerated"},
        ]
    )
    scans = T1Handler().select_scans_from_candidates(_SUBJ, "bl", candidates)
    assert [s.image_id for s in scans] == ["100"]
    assert scans[0].selection_tier == "tier1_accel_3t"


def test_t1_acceleration_falls_back_to_vendor_name() -> None:
    candidates = _t1_candidates(
        [
            {"Sequence": "MPRAGE", "ImageUID": 200, "Acceleration": None},
            {"Sequence": "MPRAGE SENSE2", "ImageUID": 100, "Acceleration": None},
        ]
    )
    scans = T1Handler().select_scans_from_candidates(_SUBJ, "bl", candidates)
    assert [s.image_id for s in scans] == ["100"]


def test_mriqc_join_carries_acceleration(tmp_path: Path) -> None:
    mri_qc = pl.DataFrame(
        {"image_id": [9000001], "MagneticFieldStrength": [3.0], "Acceleration": ["Accelerated"]}
    )
    index = build_mri_image_index(_make_zip(tmp_path), mri_qc=mri_qc)
    assert index is not None
    t1 = index.filter(pl.col("Modality") == "T1").row(0, named=True)
    assert t1["Acceleration"] == "Accelerated"
