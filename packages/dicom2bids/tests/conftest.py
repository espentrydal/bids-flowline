from __future__ import annotations

from pathlib import Path

import pytest  # type: ignore[import-not-found]


@pytest.fixture()
def temp_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture()
def sample_dxsum_csv(tmp_path: Path) -> Path:
    path = tmp_path / "dxsum.csv"
    path.write_text(
        "RID,PTID,VISCODE,VISCODE2,EXAMDATE,PHASE,DIAGNOSIS\n"
        "498,999_S_0001,bl,bl,2010-01-01,ADNI3,1\n"
        "498,999_S_0001,m06,m06,2010-07-01,ADNI3,1\n"
        "74,999_S_0002,bl,bl,2011-01-01,ADNI3,2\n"
    )
    return path


@pytest.fixture()
def sample_ptdemog_csv(tmp_path: Path) -> Path:
    path = tmp_path / "ptdemog.csv"
    path.write_text(
        "RID,PTID,VISCODE2,VISDATE,PTGENDER,PTEDUCAT,PTDOB,PHASE\n"
        "498,999_S_0001,bl,2010-01-01,1,16,1930-01-01,ADNI3\n"
        "74,999_S_0002,bl,2011-01-01,2,18,1932-06-01,ADNI3\n"
    )
    return path


@pytest.fixture()
def sample_apoeres_csv(tmp_path: Path) -> Path:
    path = tmp_path / "apoeres.csv"
    path.write_text(
        "RID,PTID,VISCODE,APTESTDT,GENOTYPE\n"
        "498,999_S_0001,bl,2010-01-01,3/3\n"
        "74,999_S_0002,bl,2011-01-01,3/4\n"
    )
    return path


@pytest.fixture()
def sample_mmse_csv(tmp_path: Path) -> Path:
    path = tmp_path / "mmse.csv"
    path.write_text(
        "RID,PTID,VISCODE,VISCODE2,VISDATE,MMSCORE\n"
        "498,999_S_0001,bl,bl,2010-01-01,29\n"
        "498,999_S_0001,m06,m06,2010-07-01,28\n"
    )
    return path


@pytest.fixture()
def sample_cdr_csv(tmp_path: Path) -> Path:
    path = tmp_path / "cdr.csv"
    path.write_text(
        "RID,PTID,VISCODE,VISCODE2,VISDATE,CDRSB\n"
        "498,999_S_0001,bl,bl,2010-01-01,0.0\n"
        "498,999_S_0001,m06,m06,2010-07-01,0.0\n"
    )
    return path
