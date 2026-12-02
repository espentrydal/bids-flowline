from __future__ import annotations

import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pytest
import polars as pl
import yaml
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import generate_uid

from adni_dicom2bids.pet.image_index import (
    UNKNOWN_TRACER,
    build_pet_image_index,
    parse_sequence,
)
from adni_dicom2bids.pet.delivery import ADNIPETDelivery, load_pet_delivery
from adni_dicom2bids.pet.tracer_accounting import (
    apply_tracer_accounting,
    reconcile_tracer_accounting,
)
from adni_dicom2bids.utils.path_finder import ADNIPathFinder


def _dicom_bytes() -> bytes:
    return (b"\0" * 128) + b"DICM" + (b"\0" * 16)


def _pet_dicom_bytes(tracer: str = "FDG") -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = generate_uid()
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = "1.2.840.10008.1.2.1"
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.ContentDate = datetime.now().strftime("%Y%m%d")
    item = FileDataset(None, {}, file_meta=meta)
    item.Radiopharmaceutical = tracer
    ds.RadiopharmaceuticalInformationSequence = Sequence([item])
    output = BytesIO()
    ds.save_as(output, enforce_file_format=True)
    return output.getvalue()


def test_delivery_manifest_selects_exact_scanner_native_archives(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    selected = raw / "FDG-PET raw.zip"
    ignored = raw / "All-PET-preprocessed.zip"
    member = (
        "ADNI/999_S_0005/30_min_3D_FDG/2005-09-29_08_54_12.0/"
        "I7327/ADNI_999_S_0005_PT_raw_S100_I7327.dcm"
    )
    with zipfile.ZipFile(selected, "w") as archive:
        archive.writestr(member, _pet_dicom_bytes())
    with zipfile.ZipFile(ignored, "w") as archive:
        archive.writestr(member.replace("I7327", "I9999"), _dicom_bytes())
    manifest_path = tmp_path / "delivery.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "delivery_id": "test-original",
                "delivery_type": "scanner_native",
                "source_root": "raw",
                "archives": [selected.name],
            }
        ),
        encoding="utf-8",
    )

    delivery = load_pet_delivery(manifest_path)
    index = build_pet_image_index(raw, delivery=delivery)

    assert index is not None
    assert index.height == 1
    row = index.row(0, named=True)
    assert row["TRACER"] == "FDG"
    assert row["Processing Level"] == "original"
    assert row["Processing Stage"] == 0
    assert row["_zip_path"] == str(selected.absolute())


def test_pet_zip_index_applies_subject_filter_before_header_read(tmp_path: Path) -> None:
    zip_path = tmp_path / "raw.zip"
    selected = (
        "ADNI/999_S_0004/raw/2006-01-11_10_21_29.0/I9000005/"
        "ADNI_999_S_0004_PT_raw_S90001_I9000005.dcm"
    )
    ignored = selected.replace("999_S_0004", "999_S_9999").replace("I9000005", "I9000006")
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(selected, _pet_dicom_bytes())
        archive.writestr(ignored, b"not a dicom")

    index = build_pet_image_index(
        zip_path,
        subjects={"999_S_0004"},
    )

    assert index is not None
    assert index.get_column("Subject").to_list() == ["999_S_0004"]


def test_scanner_native_index_reads_only_one_header_per_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_path = tmp_path / "raw.zip"
    member_dir = "ADNI/999_S_0004/raw/2006-01-11_10_21_29.0/I9000005"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(f"{member_dir}/one_S90001_I9000005.dcm", _pet_dicom_bytes())
        archive.writestr(f"{member_dir}/two_S90001_I9000005.dcm", _pet_dicom_bytes())
    from adni_dicom2bids.pet import image_index

    reads = 0
    original = image_index.pydicom.dcmread

    def counted_read(*args, **kwargs):
        nonlocal reads
        reads += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(image_index.pydicom, "dcmread", counted_read)

    delivery = ADNIPETDelivery("test", "scanner_native", (zip_path,))
    index = build_pet_image_index(zip_path, delivery=delivery)

    assert index is not None
    assert index.height == 1
    assert reads == 1


def test_delivery_manifest_rejects_missing_archive(tmp_path: Path) -> None:
    manifest_path = tmp_path / "delivery.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "delivery_id": "missing",
                "delivery_type": "scanner_native",
                "source_root": ".",
                "archives": ["missing.zip"],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="missing.zip"):
        load_pet_delivery(manifest_path)


def test_delivery_manifest_rejects_unknown_type(tmp_path: Path) -> None:
    archive = tmp_path / "source.zip"
    archive.touch()
    manifest_path = tmp_path / "delivery.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "delivery_id": "unknown",
                "delivery_type": "raw-ish",
                "source_root": ".",
                "archives": [archive.name],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="delivery_type"):
        load_pet_delivery(manifest_path)


def test_tracer_accounting_recovers_only_unambiguous_series_evidence() -> None:
    raw = pl.DataFrame(
        {
            "Subject": ["999_S_0006"] * 4,
            "Series ID": [10, 20, 30, 40],
            "Image ID": [101, 201, 301, 401],
            "TRACER": [UNKNOWN_TRACER, "FDG", UNKNOWN_TRACER, UNKNOWN_TRACER],
            "_zip_path": ["raw.zip"] * 4,
            "_zip_member_dir": ["raw/10", "raw/20", "raw/30", "raw/40"],
        }
    )
    evidence = pl.DataFrame(
        {
            "Series ID": [10, 10, 20, 30, 30],
            "TRACER": ["FDG", "FDG", "AV1451", "FDG", "AV1451"],
            "Processing Stage": [2, 3, 3, 3, 3],
            "_zip_path": ["pre.zip"] * 5,
            "_zip_member_dir": ["pre/10-2", "pre/10-3", "pre/20", "pre/30a", "pre/30b"],
        }
    )

    rows = {
        row["Series ID"]: row
        for row in reconcile_tracer_accounting(raw, evidence).iter_rows(named=True)
    }

    assert rows[10]["Tracer Status"] == "evidence_override_fdg"
    assert rows[10]["Resolved Tracer"] == "FDG"
    assert rows[10]["Evidence Processing Stage"] == 3
    assert rows[20]["Tracer Status"] == "contradictory"
    assert rows[20]["Resolved Tracer"] == UNKNOWN_TRACER
    assert rows[30]["Tracer Status"] == "contradictory"
    assert rows[40]["Tracer Status"] == "unresolved"


def test_tracer_accounting_requires_exact_raw_record_match(tmp_path: Path) -> None:
    accounting_path = tmp_path / "accounting.parquet"
    pl.DataFrame(
        {
            "Raw ZIP": ["raw.zip"],
            "Raw Member": ["ADNI/999_S_0006/raw/I1"],
            "Series ID": [1],
            "Resolved Tracer": ["FDG"],
            "Tracer Status": ["evidence_override_fdg"],
            "Evidence ZIP": ["pre.zip"],
            "Evidence Member": ["ADNI/999_S_0006/pre/I1"],
            "Evidence Processing Stage": [3],
        }
    ).write_parquet(accounting_path)
    index = pl.DataFrame(
        {
            "_zip_path": ["raw.zip"],
            "_zip_member_dir": ["ADNI/999_S_0006/raw/I2"],
            "Series ID": [1],
            "TRACER": [UNKNOWN_TRACER],
        }
    )

    with pytest.raises(ValueError, match="no exact raw-record match"):
        apply_tracer_accounting(index, accounting_path)


def test_tracer_accounting_replaces_unknown_index_tracer(tmp_path: Path) -> None:
    accounting_path = tmp_path / "accounting.parquet"
    pl.DataFrame(
        {
            "Raw ZIP": ["raw.zip"],
            "Raw Member": ["ADNI/999_S_0006/raw/I1"],
            "Series ID": [1],
            "Resolved Tracer": ["FDG"],
            "Tracer Status": ["evidence_override_fdg"],
            "Evidence ZIP": ["pre.zip"],
            "Evidence Member": ["ADNI/999_S_0006/pre/I1"],
            "Evidence Processing Stage": [3],
        }
    ).write_parquet(accounting_path)
    index = pl.DataFrame(
        {
            "_zip_path": ["raw.zip"],
            "_zip_member_dir": ["ADNI/999_S_0006/raw/I1"],
            "Series ID": [1],
            "TRACER": [UNKNOWN_TRACER],
        }
    )

    resolved = apply_tracer_accounting(index, accounting_path)

    assert resolved.row(0, named=True)["TRACER"] == "FDG"
    assert resolved.row(0, named=True)["Tracer Accounting Status"] == "evidence_override_fdg"
    assert resolved.row(0, named=True)["Tracer Evidence ZIP"] == "pre.zip"


def test_pet_zip_index_derives_image_candidates(tmp_path: Path) -> None:
    zip_path = tmp_path / "All-PET-preprocessed1.zip"
    member = (
        "ADNI/999_S_0004/Co-registered__Averaged/2006-01-11_10_21_29.0/"
        "I9000005/ADNI_999_S_0004_PT_Co-registered,_Averaged_Br_"
        "20060929104256057_1_S90001_I9000005.dcm"
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(member, _dicom_bytes())

    index = build_pet_image_index(tmp_path)

    assert index is not None
    row = index.row(0, named=True)
    assert row["Subject"] == "999_S_0004"
    assert row["Sequence"] == "Co-registered, Averaged"
    assert row["Scan Date"] == "2006-01-11"
    assert row["Image ID"] == 9000005
    assert row["Series ID"] == 90001
    assert row["TRACER"] == "FDG"
    assert row["Processing Level"] == "coreg-avg"
    assert row["Processing Stage"] == 2
    assert row["Early Frames"] is False
    assert row["_zip_path"] == str(zip_path)
    assert row["_zip_member_dir"] == str(Path(member).parent)


def test_pet_zip_index_keeps_amyloid_members_without_series_token(tmp_path: Path) -> None:
    zip_path = tmp_path / "All-PET-preprocessed_dataset.zip"
    member = (
        "ADNI/999_S_0007/FBB_Co-registered_Dynamic/2021-07-28_17_16_06.0/"
        "I9000007/ADNI_999_S_0007_PT_FBB_Co-registered_Dynamic__br_raw_"
        "20230615134704301_1.dcm"
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(member, _dicom_bytes())

    index = build_pet_image_index(tmp_path)

    assert index is not None
    row = index.row(0, named=True)
    assert row["TRACER"] == "FBB"
    assert row["Image ID"] == 9000007
    assert row["Series ID"] == 9000007


@pytest.mark.parametrize(
    ("sequence", "tracer", "slug", "stage", "early"),
    [
        # FDG predates the tracer-token convention: a bare level means FDG.
        ("Co-registered Dynamic", "FDG", "coreg-dyn", 1, False),
        ("Co-registered, Averaged", "FDG", "coreg-avg", 2, False),
        (
            "Coreg, Avg, Standardized Image and Voxel Size",
            "FDG",
            "coreg-avg-std",
            3,
            False,
        ),
        # Stage 4 either way: the 2023 rename only changed the target FWHM.
        (
            "Coreg, Avg, Std Img and Vox Siz, Uniform Resolution",
            "FDG",
            "coreg-avg-std-uniform",
            4,
            False,
        ),
        (
            "Coreg, Avg, Std Img and Vox Siz, Uniform 6mm Res",
            "FDG",
            "coreg-avg-std-uniform6mm",
            4,
            False,
        ),
        ("AV45 Co-registered, Averaged", "AV45", "coreg-avg", 2, False),
        ("AV1451 Co-registered Dynamic", "AV1451", "coreg-dyn", 1, False),
        ("PIB Co-registered, Averaged", "PIB", "coreg-avg", 2, False),
        # ADNI4 tracers -- these used to be silently filed as FDG.
        ("MK6240 Co-registered, Averaged", "MK6240", "coreg-avg", 2, False),
        ("PI2620 Co-registered Dynamic", "PI2620", "coreg-dyn", 1, False),
        (
            "NAV4694 Coreg, Avg, Standardized Image and Voxel Size",
            "NAV4694",
            "coreg-avg-std",
            3,
            False,
        ),
        # Early-frame series carry the tracer identity plus an early flag, and
        # run stages 3-4 over the dynamic rather than the averaged series.
        (
            "AV45-Early Coreg, Dyn, Standardized Image and Voxel Size",
            "AV45",
            "coreg-dyn-std",
            3,
            True,
        ),
        (
            "FBB-Early Coreg, Dyn, Std Img and Vox Siz, Uniform 6mm Res",
            "FBB",
            "coreg-dyn-std-uniform6mm",
            4,
            True,
        ),
    ],
)
def test_parse_sequence_reports_tracer_and_processing_level(
    sequence: str, tracer: str, slug: str, stage: int, early: bool
) -> None:
    facts = parse_sequence(sequence)

    assert facts.tracer == tracer
    assert facts.early_frames is early
    assert facts.level is not None
    assert facts.level.slug == slug
    assert facts.level.stage == stage


def test_parse_sequence_refuses_to_default_unknown_tracer_to_fdg() -> None:
    """An unrecognised token must quarantine, not inherit FDG's bare-name rule."""
    facts = parse_sequence("XYZ999 Co-registered, Averaged")

    assert facts.tracer == UNKNOWN_TRACER
    assert facts.level is not None
    assert facts.level.slug == "coreg-avg"


def test_parse_sequence_reports_unknown_level_without_guessing() -> None:
    facts = parse_sequence("AV45 Some Future Processing Level")

    assert facts.tracer == UNKNOWN_TRACER
    assert facts.level is None


def test_pet_zip_index_flags_adni4_tracer_instead_of_calling_it_fdg(tmp_path: Path) -> None:
    zip_path = tmp_path / "All-PET-preprocessed_dataset.zip"
    member = (
        "ADNI/999_S_0008/MK6240_Co-registered__Averaged/2023-05-04_11_02_18.0/"
        "I9000008/ADNI_999_S_0008_PT_MK6240_Co-registered,_Averaged__br_raw_"
        "20230601120000000_1.dcm"
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(member, _dicom_bytes())

    index = build_pet_image_index(tmp_path)

    assert index is not None
    row = index.row(0, named=True)
    assert row["TRACER"] == "MK6240"
    assert row["Processing Level"] == "coreg-avg"


def test_path_finder_extracts_one_zip_member_directory(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    zip_path = raw / "All-PET-preprocessed1.zip"
    member_dir = (
        "ADNI/999_S_0004/Co-registered__Averaged/2006-01-11_10_21_29.0/I9000005"
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(f"{member_dir}/one.dcm", _dicom_bytes())
        archive.writestr(f"{member_dir}/two.dcm", _dicom_bytes())
        archive.writestr(
            "ADNI/999_S_0004/Co-registered_Dynamic/2006-01-11_10_21_29.0/"
            "I9000009/other.dcm",
            _dicom_bytes(),
        )

    finder = ADNIPathFinder(raw, extraction_root=tmp_path / "extract")
    extracted = finder.extract_zip_dicom_path(zip_path, member_dir)

    assert extracted is not None
    assert sorted(path.name for path in extracted.glob("*.dcm")) == ["one.dcm", "two.dcm"]
