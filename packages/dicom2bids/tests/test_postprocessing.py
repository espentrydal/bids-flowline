"""Tests for postprocessing generators."""

from pathlib import Path

import polars as pl  # type: ignore[import-not-found]

from adni_dicom2bids.postprocessing.participants import (  # type: ignore[import-not-found]
    ParticipantsGenerator,
)
from adni_dicom2bids.postprocessing.sessions import (  # type: ignore[import-not-found]
    SessionsGenerator,
)


def _read_tsv(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, separator="\t")


def test_participants_generator(
    temp_dir,
    sample_dxsum_csv,
    sample_ptdemog_csv,
    sample_apoeres_csv,
):
    bids_dir = temp_dir / "bids"
    bids_dir.mkdir(parents=True, exist_ok=True)

    dxsum = pl.read_csv(sample_dxsum_csv)
    ptdemog = pl.read_csv(sample_ptdemog_csv)
    apoeres = pl.read_csv(sample_apoeres_csv)

    ParticipantsGenerator().generate(
        bids_dir,
        dxsum,
        ptdemog,
        apoeres,
        ["ADNI999S0001", "ADNI999S0002"],
    )

    tsv_path = bids_dir / "participants.tsv"
    assert tsv_path.exists()

    df = _read_tsv(tsv_path)
    rows = {row["participant_id"]: row for row in df.to_dicts()}

    sub1 = rows["sub-ADNI999S0001"]
    assert sub1["diagnosis_sc"] == "CN"
    assert sub1["sex"] == "M"
    assert int(sub1["education_level"]) == 16
    assert int(sub1["apoe4"]) == 0

    sub2 = rows["sub-ADNI999S0002"]
    assert sub2["diagnosis_sc"] == "MCI"
    assert sub2["sex"] == "F"
    assert int(sub2["education_level"]) == 18
    assert int(sub2["apoe4"]) == 1


def test_sessions_generator(
    temp_dir,
    sample_dxsum_csv,
    sample_mmse_csv,
    sample_cdr_csv,
):
    bids_dir = temp_dir / "bids"
    subject_dir = bids_dir / "sub-ADNI999S0001"
    subject_dir.mkdir(parents=True, exist_ok=True)
    (subject_dir / "ses-M000").mkdir()
    (subject_dir / "ses-M006").mkdir()

    dxsum = pl.read_csv(sample_dxsum_csv)
    mmse = pl.read_csv(sample_mmse_csv)
    cdr = pl.read_csv(sample_cdr_csv)

    SessionsGenerator().generate_for_subject(
        subject_dir,
        dxsum,
        mmse,
        cdr,
        "999_S_0001",
    )

    tsv_path = subject_dir / "sub-ADNI999S0001_sessions.tsv"
    assert tsv_path.exists()

    df = _read_tsv(tsv_path)
    rows = {row["session_id"]: row for row in df.to_dicts()}

    bl = rows["ses-M000"]
    assert bl["diagnosis"] == "CN"
    assert int(bl["mmse"]) == 29
    assert float(bl["cdr_sum_of_boxes"]) == 0.0

    m06 = rows["ses-M006"]
    assert m06["diagnosis"] == "CN"
    assert int(m06["mmse"]) == 28


def test_postprocessing_maps_legacy_phase_diagnosis_codes(temp_dir):
    bids_dir = temp_dir / "bids"
    subject_dir = bids_dir / "sub-ADNI999S0001"
    subject_dir.mkdir(parents=True, exist_ok=True)
    (subject_dir / "ses-M000").mkdir()
    (subject_dir / "ses-M006").mkdir()

    dxsum = pl.DataFrame(
        {
            "PTID": ["999_S_0001", "999_S_0001"],
            "VISCODE2": ["bl", "m06"],
            "EXAMDATE": ["2010-01-01", "2010-07-01"],
            "PHASE": ["ADNI1", "ADNIGO"],
            "DXCURREN": [2, None],
            "DXCHANGE": [None, 5],
            "DIAGNOSIS": [None, None],
        }
    )

    SessionsGenerator().generate_for_subject(
        subject_dir,
        dxsum,
        None,
        None,
        "999_S_0001",
    )

    tsv_path = subject_dir / "sub-ADNI999S0001_sessions.tsv"
    df = _read_tsv(tsv_path)
    rows = {row["session_id"]: row for row in df.to_dicts()}
    assert rows["ses-M000"]["diagnosis"] == "MCI"
    assert rows["ses-M006"]["diagnosis"] == "AD"
