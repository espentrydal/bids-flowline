from __future__ import annotations

from pathlib import Path

import pytest

from clinical_fixtures import explicit_loader
from adni_dicom2bids.metadata.csv_loader import CSVLoader


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _clinical_without_mrilist(tmp_path: Path) -> Path:
    """Clinical dir with the always-required tables but no MRILIST (mirrors the
    ADNI FDG-PET snapshot, which ships PETMETA/MRIMETA but not MRILIST)."""
    clinical = tmp_path / "clinical"
    clinical.mkdir()
    _write(clinical / "DXSUM_09Feb2026.csv", "PTID,EXAMDATE\n999_S_0010,2005-01-01\n")
    _write(clinical / "PTDEMOG_09Feb2026.csv", "PTID,PHASE\n999_S_0010,ADNI1\n")
    return clinical


def test_validate_pet_only_does_not_require_mrilist(tmp_path: Path) -> None:
    """FDG-PET conversion reads the PET image index, not MRILIST, so a PET-only
    run must validate without an MRILIST CSV present."""
    loader = explicit_loader(_clinical_without_mrilist(tmp_path))
    loader.validate_required_files(["PET_FDG"])  # should not raise


def test_validate_mri_modalities_still_require_mrilist(tmp_path: Path) -> None:
    """FLAIR/DWI selection reads MRILIST, so it stays required for those."""
    loader = explicit_loader(_clinical_without_mrilist(tmp_path))
    for modality in ("FLAIR", "DWI"):
        with pytest.raises(FileNotFoundError, match="MRILIST"):
            loader.validate_required_files([modality])


def test_validate_default_is_strict_all_modalities(tmp_path: Path) -> None:
    """No modalities argument keeps the original strict behaviour."""
    loader = explicit_loader(_clinical_without_mrilist(tmp_path))
    with pytest.raises(FileNotFoundError, match="MRILIST"):
        loader.validate_required_files()


def test_validate_always_requires_dxsum_and_ptdemog(tmp_path: Path) -> None:
    """DXSUM/PTDEMOG are required even for a PET-only run."""
    clinical = tmp_path / "clinical"
    clinical.mkdir()
    _write(clinical / "PTDEMOG_09Feb2026.csv", "PTID,PHASE\n999_S_0010,ADNI1\n")
    loader = explicit_loader(clinical)
    with pytest.raises(FileNotFoundError, match="DXSUM"):
        loader.validate_required_files(["PET_FDG"])


def test_get_dxsum_does_not_filter_by_phase(tmp_path: Path) -> None:
    """De-leak guard: conversion loads all ADNI phases; phase selection is a
    cohort-side concern, so CSVLoader must not drop rows by PHASE."""
    clinical = tmp_path / "clinical"
    clinical.mkdir()
    _write(
        clinical / "DXSUM_09Feb2026.csv",
        "PTID,VISCODE,VISCODE2,EXAMDATE,PHASE,ORIGPROT\n"
        "999_S_0010,bl,bl,2005-01-01,ADNI1,ADNI1\n"
        "999_S_0011,bl,bl,2012-01-01,ADNI2,ADNI2\n"
        "999_S_0012,bl,bl,2018-01-01,ADNI3,ADNI3\n"
        "999_S_0013,bl,bl,2022-01-01,ADNI4,ADNI4\n",
    )
    _write(clinical / "PTDEMOG_09Feb2026.csv", "PTID,PHASE\n999_S_0010,ADNI1\n")
    _write(clinical / "MRILIST_09Feb2026.csv", "PTID,EXAMDATE\n999_S_0010,2005-01-01\n")

    loader = explicit_loader(clinical)
    phases = set(loader.get_dxsum().get_column("PHASE").to_list())
    assert phases == {"ADNI1", "ADNI2", "ADNI3", "ADNI4"}


def test_get_adnimerge_available_for_validation_only(tmp_path: Path) -> None:
    clinical = tmp_path / "clinical"
    clinical.mkdir()

    _write(
        clinical / "DXSUM_09Feb2026.csv",
        "PTID,VISCODE,VISCODE2,EXAMDATE,PHASE,ORIGPROT\n"
        "999_S_0001,bl,bl,2010-01-01,ADNI3,ADNI3\n",
    )
    _write(
        clinical / "PTDEMOG_09Feb2026.csv",
        "PTID,PHASE\n"
        "999_S_0001,ADNI3\n",
    )
    _write(
        clinical / "MRILIST_09Feb2026.csv",
        "PTID,EXAMDATE\n"
        "999_S_0001,2010-01-01\n",
    )
    _write(
        clinical / "ADNIMERGE_09Feb2026.csv",
        "PTID,VISCODE,EXAMDATE,COLPROT\n"
        "999_S_0001,m06,2010-07-01,ADNI3\n",
    )

    loader = explicit_loader(clinical)
    adnimerge = loader.get_adnimerge()
    assert adnimerge is not None
    assert adnimerge.height == 1


def test_visit_reference_and_sessions_do_not_depend_on_adnimerge(tmp_path: Path) -> None:
    clinical = tmp_path / "clinical"
    clinical.mkdir()

    _write(
        clinical / "DXSUM_09Feb2026.csv",
        "PTID,VISCODE,VISCODE2,EXAMDATE,PHASE,ORIGPROT\n"
        "999_S_0001,bl,bl,2010-01-01,ADNI3,ADNI3\n",
    )
    _write(
        clinical / "PTDEMOG_09Feb2026.csv",
        "PTID,PHASE\n"
        "999_S_0001,ADNI3\n",
    )
    _write(
        clinical / "MRILIST_09Feb2026.csv",
        "PTID,EXAMDATE\n"
        "999_S_0001,2010-01-01\n",
    )
    _write(
        clinical / "ADNIMERGE_09Feb2026.csv",
        "PTID,VISCODE,EXAMDATE,COLPROT\n"
        "999_S_0001,m06,2010-07-01,ADNI3\n",
    )

    loader = explicit_loader(clinical)

    ref = loader.get_visit_reference()
    assert "VISCODE" in ref.columns
    assert set(ref.get_column("VISCODE").to_list()) == {"bl"}

    sessions = loader.get_subject_sessions("999_S_0001")
    assert sessions == ["bl"]


def test_absent_optional_file_is_resolved_once(tmp_path: Path) -> None:
    """A missing optional table is a fact about the delivery, so it must be
    looked up once, not re-globbed and re-logged for every subject.

    Current ADNI exports ship no MPRAGEMETA/MRILIST and renamed the Mayo image
    QC table, so scan selection hit these three misses per subject and buried
    the debug log under thousands of identical lines.
    """
    clinical = _clinical_without_mrilist(tmp_path)
    loader = explicit_loader(clinical, imaging_data_dir=clinical)
    # Stand in for the ZIP-derived index so the optional fallbacks are reached.
    import polars as pl

    loader._cache["mri_index_derived"] = pl.DataFrame({"Modality": ["T1", "DWI"]})

    lookups = 0
    original = loader._find_file

    def counted(pattern: str):
        nonlocal lookups
        lookups += 1
        return original(pattern)

    loader._find_file = counted  # type: ignore[method-assign]

    loader.validate_required_files(["T1w", "DWI"])
    after_startup = lookups
    assert after_startup > 0, "startup must resolve the substituted sources"

    for _ in range(25):
        loader.get_mprage_meta()
        loader.get_mri_list()
        loader._load_csv("mri_qc", CSVLoader.OPTIONAL_FILES["mri_qc"], required=False)

    assert lookups == after_startup, "absent optional files were looked up again per subject"


def test_absent_required_file_still_raises_after_optional_lookup(tmp_path: Path) -> None:
    """Caching the miss must not soften the strict failure: with no MRILIST and
    no raw imaging root to derive one from, get_mri_list still raises."""
    loader = explicit_loader(_clinical_without_mrilist(tmp_path))
    loader._load_csv("mrilist", CSVLoader.REQUIRED_FILES["mrilist"], required=False)
    with pytest.raises(FileNotFoundError):
        loader.get_mri_list()
