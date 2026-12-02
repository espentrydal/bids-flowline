"""The BIDS tree accumulates so a cohort can be edited in both directions.

A later run may add a subject that was previously excluded, or remove one that
was included. These tests pin the two invariants that make that safe: a run
narrowed to some subjects must not destroy the others' images, and it must not
erase the provenance of the sessions it did not touch.
"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from adni_dicom2bids.converter import ADNIConverter
from adni_dicom2bids.modalities.base import ScanInfo
from dicom2bids_utils.bids_tree import (
    drop_sessions_row,
    prune_emptied_session,
    session_has_imaging,
)


def _scan(subject: str, session: str, modality: str = "PET_FDG", **kwargs: object) -> ScanInfo:
    return ScanInfo(
        subject_id=subject,
        bids_subject=f"ADNI{subject.replace('_', '')}",
        viscode="bl",
        bids_session=session,
        modality=modality,
        tracer="FDG" if modality.startswith("PET") else None,
        image_id=str(kwargs.pop("image_id", "1")),
        series_id="10",
        scan_date=None,
        dicom_path=None,
        sequence_name=str(kwargs.pop("sequence_name", "ADNI Brain PET: Raw")),
        **kwargs,  # type: ignore[arg-type]
    )


def _converter(bids_dir: Path, subjects_list: list[str] | None) -> ADNIConverter:
    """A converter stub carrying only what the methods under test read."""
    converter = object.__new__(ADNIConverter)
    converter.bids_dir = bids_dir
    converter._subjects_list = subjects_list
    converter.modalities = ["T1", "DWI", "PET_FDG"]
    return converter


def _write_pet(bids_dir: Path, subject: str, session: str) -> Path:
    pet = bids_dir / f"sub-{subject}" / f"ses-{session}" / "pet"
    pet.mkdir(parents=True, exist_ok=True)
    image = pet / f"sub-{subject}_ses-{session}_trc-18FFDG_pet.nii.gz"
    image.write_bytes(b"image")
    return image


def test_partial_pet_run_keeps_images_of_subjects_it_will_not_reconvert(tmp_path: Path) -> None:
    """Adding one subject to a PET cohort must not delete the rest.

    The BIDS workdir is cache: false, so a deletion here is unrecoverable.
    """
    bids = tmp_path / "bids"
    kept = _write_pet(bids, "ADNI999S0006", "M000")
    rewritten = _write_pet(bids, "ADNI999S0009", "M000")

    converter = _converter(bids, subjects_list=["999_S_0009"])
    converter._clean_target_outputs([_scan("999_S_0009", "M000")])

    assert kept.is_file(), "a subject outside the run's selection lost its PET"
    assert not rewritten.exists(), "the run's own target should be cleared"


def test_whole_cohort_pet_run_still_clears_the_previous_delivery(tmp_path: Path) -> None:
    """A delivery switch converting everything must not leave old images behind."""
    bids = tmp_path / "bids"
    stale = _write_pet(bids, "ADNI999S0006", "M000")
    _write_pet(bids, "ADNI999S0009", "M000")

    converter = _converter(bids, subjects_list=None)
    converter._clean_target_outputs([_scan("999_S_0009", "M000")])

    assert not stale.exists(), "a whole-cohort PET run must clear the previous delivery"


def test_whole_cohort_mri_run_removes_unselected_sessions_and_subjects(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    stale = []
    for subject, session, directory in (
        ("ADNI999S0006", "M000", "anat"),
        ("ADNI999S0009", "M006", "anat"),
        ("ADNI999S0009", "M006", "dwi"),
    ):
        path = bids / f"sub-{subject}" / f"ses-{session}" / directory
        path.mkdir(parents=True)
        (path / "old.nii.gz").write_bytes(b"image")
        stale.append(path)
    pet = _write_pet(bids, "ADNI999S0006", "M000")
    converter = _converter(bids, subjects_list=None)
    converter.modalities = ["T1", "DWI"]
    converter._clean_target_outputs([_scan("999_S_0009", "M000", modality="T1")])
    assert all(not path.exists() for path in stale)
    assert pet.is_file(), "MRI overwrite must preserve PET"
    assert stale[0].parent.is_dir(), "metadata pruning happens after successful conversion"


def test_partial_mri_run_keeps_unselected_subjects(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    paths = []
    for subject in ("ADNI999S0006", "ADNI999S0009"):
        anat = bids / f"sub-{subject}" / "ses-M000" / "anat"
        anat.mkdir(parents=True)
        image = anat / "image.nii.gz"
        image.write_bytes(b"image")
        paths.append(image)
    converter = _converter(bids, subjects_list=["999_S_0009"])
    converter.modalities = ["T1", "DWI"]
    converter._clean_target_outputs([_scan("999_S_0009", "M000", modality="T1")])
    assert paths[0].is_file()
    assert not paths[1].exists()


def test_clearing_leaves_the_emptied_session_for_the_post_conversion_prune(
    tmp_path: Path,
) -> None:
    """Clearing runs before conversion, so it must not delete more than it replaces.

    A session emptied here is about to be rewritten. One that stays empty is
    removed after a *successful* run by prune_bids_metadata_only_subjects.py; if
    conversion fails instead, the session and its sessions.tsv are still there.
    """
    bids = tmp_path / "bids"
    for session in ("M000", "M006"):
        anat = bids / "sub-ADNI999S0006" / f"ses-{session}" / "anat"
        anat.mkdir(parents=True)
        (anat / f"sub-ADNI999S0006_ses-{session}_T1w.nii.gz").write_bytes(b"image")
    subject = bids / "sub-ADNI999S0006"
    sessions_tsv = subject / "sub-ADNI999S0006_sessions.tsv"
    sessions_tsv.write_text("session_id\tdiagnosis\nses-M000\tCN\nses-M006\tCN\n")

    converter = _converter(bids, subjects_list=None)
    converter._clean_target_outputs([_scan("999_S_0006", "M000", modality="T1")])

    assert not (subject / "ses-M000" / "anat").exists(), "the target dir should be cleared"
    assert (subject / "ses-M000").is_dir(), "the session must survive until conversion runs"
    rows = list(csv.DictReader(sessions_tsv.open(newline=""), delimiter="\t"))
    assert [row["session_id"] for row in rows] == ["ses-M000", "ses-M006"]


def test_an_allowlist_naming_no_subjects_is_rejected(tmp_path: Path) -> None:
    """An empty allowlist reads as 'every subject' for selection but 'narrowed'
    for clearing; the two must never disagree, so it is refused outright."""
    empty = tmp_path / "subjects.tsv"
    empty.write_text("\n")

    with pytest.raises(ValueError, match="names no subjects"):
        ADNIConverter(
            dataset_dir=tmp_path,
            clinical_data_dir=tmp_path,
            external_clinical_dir=None,
            bids_dir=tmp_path / "bids",
            modalities=["T1"],
            subjects_list=empty,
            visit_match_mode="session_first",
            session_match_policy="strict",
        )


@pytest.mark.parametrize("subjects", [None, ["999_S_0006"]])
def test_empty_selection_cannot_clear_existing_images(tmp_path, subjects):
    bids = tmp_path / "bids"
    image = _write_pet(bids, "ADNI999S0006", "M000")
    converter = _converter(bids, subjects)
    with pytest.raises(RuntimeError, match="No scans selected"):
        converter._clean_target_outputs([])
    assert image.read_bytes() == b"image"


def test_successful_full_cohort_run_clears_stale_converter_exclusions(tmp_path):
    converter = _converter(tmp_path / "bids", None)
    path = tmp_path / "conversion_info/v0/exclusions.tsv"
    path.parent.mkdir(parents=True)
    path.write_text("Subject_ID\tImage_ID\tReason\n999_S_0006\t1\told_failure\n")
    converter._write_exclusions([])
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        assert "Image_ID" in reader.fieldnames
        assert list(reader) == []


def test_successful_partial_run_keeps_other_subject_exclusion_evidence(tmp_path):
    converter = _converter(tmp_path / "bids", ["999_S_0009"])
    path = tmp_path / "conversion_info/v0/exclusions.tsv"
    path.parent.mkdir(parents=True)
    path.write_text("Subject_ID\tImage_ID\tReason\n999_S_0006\t1\told_failure\n")
    before = path.read_bytes()
    converter._write_exclusions([])
    assert path.read_bytes() == before


def test_convert_rejects_empty_selection_before_path_lookup_or_cleanup(tmp_path):
    bids = tmp_path / "bids"
    image = _write_pet(bids, "ADNI999S0006", "M000")
    converter = _converter(bids, None)
    converter.dataset_dir = tmp_path
    converter.clinical_data_dir = tmp_path
    converter.visit_match_mode = "scan_driven_dxsum"
    converter.session_match_policy = "nearest"
    converter.include_legacy_sessions = False
    converter.csv_loader = SimpleNamespace(
        validate_required_files=lambda modalities: None,
        get_subjects=lambda: ["999_S_0006"],
    )
    converter.scan_selector = SimpleNamespace(select_all_subjects=lambda **kwargs: [])
    with pytest.raises(RuntimeError, match="No scans selected"):
        converter.convert()
    assert image.read_bytes() == b"image"


def test_partial_run_keeps_provenance_of_sessions_it_did_not_convert(tmp_path: Path) -> None:
    """scans.tsv is rewritten for the whole tree; untouched rows must survive intact."""
    bids = tmp_path / "bids"
    for subject, session in (("ADNI999S0006", "M000"), ("ADNI999S0009", "M000")):
        anat = bids / f"sub-{subject}" / f"ses-{session}" / "anat"
        anat.mkdir(parents=True)
        (anat / f"sub-{subject}_ses-{session}_T1w.nii.gz").write_bytes(b"image")
    earlier = bids / "sub-ADNI999S0006/ses-M000/sub-ADNI999S0006_ses-M000_scans.tsv"
    earlier.write_text(
        "filename\tscan_id\tmri_field\tselection_tier\tsequence_name\tprocessing_level\n"
        "anat/sub-ADNI999S0006_ses-M000_T1w.nii.gz\t238627\t3.0\ttier2_t1like_3t\tMPRAGE\t\n"
    )

    converter = _converter(bids, subjects_list=["999_S_0009"])
    converter._write_scans_tsv(
        [_scan("999_S_0009", "M000", modality="T1", image_id="999", sequence_name="MPRAGE GRAPPA")]
    )

    carried = list(csv.DictReader(earlier.open(newline=""), delimiter="\t"))[0]
    assert carried["scan_id"] == "238627", "an untouched session lost its scan_id"
    assert carried["selection_tier"] == "tier2_t1like_3t"
    converted = list(
        csv.DictReader(
            (bids / "sub-ADNI999S0009/ses-M000/sub-ADNI999S0009_ses-M000_scans.tsv").open(newline=""),
            delimiter="\t",
        )
    )[0]
    assert converted["scan_id"] == "999", "the run's own session should carry this run's provenance"


def test_prune_emptied_session_leaves_a_session_that_still_holds_data(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    _write_pet(bids, "ADNI999S0006", "M000")
    session = bids / "sub-ADNI999S0006/ses-M000"

    assert prune_emptied_session(session) is False
    assert session.is_dir()
    assert session_has_imaging(session)


def test_drop_sessions_row_is_a_no_op_without_the_file(tmp_path: Path) -> None:
    assert drop_sessions_row(tmp_path / "absent.tsv", "ses-M000") is False
