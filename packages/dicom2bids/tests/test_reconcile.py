from __future__ import annotations

from pathlib import Path

from adni_dicom2bids import reconcile as rec
from adni_dicom2bids.metadata.retired_sessions import (
    append_retired_sessions,
    load_retired_sessions,
    normalize_key,
)


def _make_session(bids_dir: Path, sub: str, ses: str) -> None:
    """A converted session: what makes it converted is that it holds imaging."""
    d = bids_dir / f"sub-{sub}" / f"ses-{ses}" / "anat"
    d.mkdir(parents=True)
    (d / f"sub-{sub}_ses-{ses}_T1w.nii.gz").write_bytes(b"image")


def _make_imageless_session(bids_dir: Path, sub: str, ses: str) -> Path:
    """Residue of a removal: a session dir with metadata but no imaging."""
    d = bids_dir / f"sub-{sub}" / f"ses-{ses}"
    d.mkdir(parents=True)
    (d / f"sub-{sub}_ses-{ses}_scans.tsv").write_text("filename\tscan_id\n", encoding="utf-8")
    return d


def test_normalize_key_strips_prefixes() -> None:
    assert normalize_key("sub-ADNI999S0001", "ses-M000") == ("ADNI999S0001", "M000")
    assert normalize_key("ADNI999S0001", "M000") == ("ADNI999S0001", "M000")


def test_retired_list_roundtrip_and_dedupe(tmp_path: Path) -> None:
    path = tmp_path / "retired.tsv"
    added = append_retired_sessions(path, [("ADNI1", "M000"), ("ADNI2", "M006")], "qc")
    assert added == 2
    # Re-appending an existing key (even prefixed) adds nothing.
    again = append_retired_sessions(path, [("sub-ADNI1", "ses-M000")], "qc")
    assert again == 0
    assert load_retired_sessions(path) == {("ADNI1", "M000"), ("ADNI2", "M006")}


def test_load_retired_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_retired_sessions(tmp_path / "nope.tsv") == set()
    assert load_retired_sessions(None) == set()


def test_scan_bids_sessions(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    _make_session(bids, "ADNI1", "M000")
    _make_session(bids, "ADNI1", "M006")
    _make_session(bids, "ADNI2", "M000")
    assert rec.scan_bids_sessions(bids) == {
        ("ADNI1", "M000"),
        ("ADNI1", "M006"),
        ("ADNI2", "M000"),
    }


def test_scan_bids_sessions_ignores_sessions_holding_no_imaging(tmp_path: Path) -> None:
    """An imageless session is residue, not converted data.

    Counting it as on-disk would hide it from ``missing`` and stop the next
    convert run from restoring a session that should come back.
    """
    bids = tmp_path / "bids"
    _make_session(bids, "ADNI1", "M000")
    _make_imageless_session(bids, "ADNI1", "M006")
    assert rec.scan_bids_sessions(bids) == {("ADNI1", "M000")}


def test_build_plan_surplus_missing_and_retired() -> None:
    selected = {("ADNI1", "M000"), ("ADNI2", "M000")}  # ADNI2 selected but not on disk
    on_disk = {("ADNI1", "M000"), ("ADNI1", "M006")}  # M006 retired upstream
    retired: set = set()
    plan = rec.build_plan(selected, on_disk, retired)
    assert plan.surplus == {("ADNI1", "M006")}
    assert plan.missing == {("ADNI2", "M000")}


def test_build_plan_treats_retired_as_not_selected() -> None:
    # A still-selected session that is explicitly retired becomes surplus.
    selected = {("ADNI1", "M000")}
    on_disk = {("ADNI1", "M000")}
    retired = {("ADNI1", "M000")}
    plan = rec.build_plan(selected, on_disk, retired)
    assert plan.surplus == {("ADNI1", "M000")}
    assert plan.selected == set()


def test_apply_prune_deletes_sessions_cleans_empty_subject_and_records(tmp_path: Path) -> None:
    bids = tmp_path / "bids"
    _make_session(bids, "ADNI1", "M000")  # surplus, sole session → subject dir should go
    _make_session(bids, "ADNI2", "M000")  # kept
    _make_session(bids, "ADNI2", "M006")  # surplus, but subject ADNI2 keeps M000
    retired_list = tmp_path / "retired.tsv"

    surplus = {("ADNI1", "M000"), ("ADNI2", "M006")}
    removed, added = rec.apply_prune(bids, surplus, retired_list, reason="qc")

    assert set(removed) == {
        bids / "sub-ADNI1" / "ses-M000",
        bids / "sub-ADNI2" / "ses-M006",
    }
    assert not (bids / "sub-ADNI1").exists()  # emptied subject dir removed
    assert (bids / "sub-ADNI2" / "ses-M000").exists()  # untouched
    assert added == 2
    assert load_retired_sessions(retired_list) == surplus


def test_removal_commands(tmp_path: Path) -> None:
    cmds = rec.removal_commands(tmp_path / "bids", {("ADNI1", "M000")})
    assert cmds == [f"rm -rf {tmp_path / 'bids' / 'sub-ADNI1' / 'ses-M000'}"]


def test_converter_loads_retired_sessions(tmp_path: Path) -> None:
    """The retired-sessions TSV is wired through to the converter."""
    from adni_dicom2bids.converter import ADNIConverter

    clinical = tmp_path / "clinical"
    clinical.mkdir()
    (clinical / "DXSUM_09Feb2026.csv").write_text(
        "PTID,EXAMDATE\n999_S_0010,2005-01-01\n", encoding="utf-8"
    )
    (clinical / "PTDEMOG_09Feb2026.csv").write_text(
        "PTID,PHASE\n999_S_0010,ADNI1\n", encoding="utf-8"
    )
    raw = tmp_path / "raw"
    raw.mkdir()
    retired = tmp_path / "retired.tsv"
    append_retired_sessions(retired, [("ADNI999S0010", "M000")], "qc")

    converter = ADNIConverter(
        dataset_dir=raw,
        clinical_data_dir=clinical,
        external_clinical_dir=None,
        bids_dir=tmp_path / "bids",
        modalities=["PET_FDG"],
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="same_session_neg7_post90",
        retired_sessions_tsv=retired,
    )
    assert converter._retired_sessions == {("ADNI999S0010", "M000")}


def _converter(tmp_path: Path, **kwargs):
    from adni_dicom2bids.converter import ADNIConverter

    (tmp_path / "clinical").mkdir(exist_ok=True)
    (tmp_path / "raw").mkdir(exist_ok=True)
    return ADNIConverter(
        dataset_dir=tmp_path / "raw",
        clinical_data_dir=tmp_path / "clinical",
        external_clinical_dir=None,
        bids_dir=tmp_path / "bids",
        modalities=["PET_FDG"],
        visit_match_mode="scan_driven_dxsum",
        session_match_policy="same_session_neg7_post90",
        **kwargs,
    )


def test_clean_target_outputs_clears_all_pet_dirs_but_not_anat(tmp_path: Path) -> None:
    """PET overwrite removes stale PET selections but preserves sibling anat/."""
    from types import SimpleNamespace

    converter = _converter(tmp_path, overwrite=True)
    bids = tmp_path / "bids"
    pet = bids / "sub-A" / "ses-M000" / "pet"
    anat = bids / "sub-A" / "ses-M000" / "anat"
    other = bids / "sub-B" / "ses-M000" / "pet"
    for d, fname in ((pet, "old_rec.nii.gz"), (anat, "T1w.nii.gz"), (other, "keep.nii.gz")):
        d.mkdir(parents=True)
        (d / fname).write_text("x", encoding="utf-8")

    converter._clean_target_outputs(
        [SimpleNamespace(bids_subject="A", bids_session="M000", modality="PET_FDG")]  # type: ignore[list-item]
    )

    assert not pet.exists()  # this run's PET dir cleared
    assert anat.exists()  # sibling MRI anat/ in the same session untouched
    assert not other.exists()  # PET from an unselected stale delivery cleared
