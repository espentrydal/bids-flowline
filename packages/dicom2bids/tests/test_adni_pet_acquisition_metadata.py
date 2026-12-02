from __future__ import annotations

from datetime import date
from pathlib import Path

from clinical_fixtures import explicit_loader


def test_adni1_fdg_acquisition_metadata_maps_to_pet_bids(tmp_path: Path) -> None:
    (tmp_path / "PETMETA_ADNI1.csv").write_text(
        "PTID,VISCODE2,EXAMDATE,PMFDGDOS,PMINJTIME,PMSCTIME,PMFRAME,PMSUBSET,PMITERAT,PMSMOOTH\n"
        "999_S_0004,bl,2006-01-11,5.3,09:50:00,10:21:00,1,-4,-4,1\n",
        encoding="utf-8",
    )
    loader = explicit_loader(tmp_path)

    metadata = loader.get_fdg_pet_acquisition_metadata(
        "999_S_0004",
        "bl",
        date(2006, 1, 11),
    )

    assert metadata["InjectedRadioactivity"] == 196.1
    assert metadata["InjectedRadioactivityUnits"] == "MBq"
    assert metadata["TimeZero"] == "10:21:00"
    assert metadata["ScanStart"] == 0.0
    assert metadata["InjectionStart"] == -1860.0
    assert metadata["FrameTimesStart"] == [0, 300, 600, 900, 1200, 1500]
    assert metadata["FrameDuration"] == [300] * 6
    assert metadata["AcquisitionMode"] == "dynamic"
    assert metadata["ReconMethodParameterLabels"] == ["none"]
    assert metadata["ReconFilterType"] == "none"
    assert metadata["ReconFilterSize"] == 0
    assert metadata["ADNIPETReconFilterMetadataSource"] == "PETMETA_ADNI1.PMSMOOTH=1"
    assert metadata["ADNIPETAcquisitionMetadataSource"] == "PETMETA_ADNI1"


def test_adni2_fdg_acquisition_metadata_maps_iterative_parameters(tmp_path: Path) -> None:
    (tmp_path / "PETMETA_ADNIGO2.csv").write_text(
        "PTID,VISCODE2,EXAMDATE,PMFDGDOS,PMINJTIME,PMSCTIME,PMFRAME,PMSUBSET,PMITERAT\n"
        "999_S_0004,m72,2012-03-15,5.0,08:59:00,09:29:00,1,21,4\n",
        encoding="utf-8",
    )
    loader = explicit_loader(tmp_path)

    metadata = loader.get_fdg_pet_acquisition_metadata(
        "999_S_0004",
        "m72",
        date(2012, 3, 15),
    )

    assert metadata["ReconMethodParameterLabels"] == ["subsets", "iterations"]
    assert metadata["ReconMethodParameterUnits"] == ["none", "none"]
    assert metadata["ReconMethodParameterValues"] == [21, 4]
