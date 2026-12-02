from __future__ import annotations

from pathlib import Path

import polars as pl

from adni_dicom2bids.modalities.dwi import DWIHandler
from adni_dicom2bids.pet.handler import PETHandler


def test_dwi_select_scans_from_candidates_sets_match_provenance() -> None:
    handler = DWIHandler()
    candidates = pl.DataFrame(
        {
            "SUBJECT": ["999_S_0001"],
            "VISIT": ["m06"],
            "SEQUENCE": ["DTI AXIAL"],
            "IMAGEUID": [1234],
            "SERIESID": [5678],
            "SCANDATE": ["2010-07-01"],
            "MAGSTRENGTH": [3.0],
            "_match_window": ["W1"],
            "_match_delta_days": [10],
            "_match_confidence": ["high"],
            "_assignment_reason": ["nearest_dxsum_anchor"],
        }
    )

    scans = handler.select_scans_from_candidates("999_S_0001", "m06", candidates)

    assert len(scans) == 1
    assert scans[0].bids_session == "M006"
    assert scans[0].match_strategy == "scan_driven_registry_dxsum"
    assert scans[0].match_window == "W1"


def test_pet_select_scans_from_candidates_uses_qc_loniuid() -> None:
    handler = PETHandler("FDG")
    candidates = pl.DataFrame(
        {
            "Subject": ["999_S_0001", "999_S_0001"],
            "Image ID": [1001, 1002],
            "IMAGEID": [1001, 1002],
            "Series ID": [11, 12],
            "SERIESID": [11, 12],
            "Sequence": ["Co-registered, Averaged", "Co-registered, Averaged"],
            "Scan Date": ["2010-07-01", "2010-07-01"],
            "_match_window": ["W1", "W1"],
            "_match_delta_days": [5, 5],
            "_match_confidence": ["high", "high"],
            "_assignment_reason": ["nearest_dxsum_anchor", "nearest_dxsum_anchor"],
        }
    )
    qc = pl.DataFrame(
        {
            "RID": [1],
            "VISCODE2": ["m06"],
            "LONIUID": ["I1002"],
        }
    )

    scans = handler.select_scans_from_candidates("999_S_0001", "m06", candidates, qc)

    assert len(scans) == 1
    assert scans[0].image_id == "1002"
    assert scans[0].match_strategy == "scan_driven_registry_dxsum"


def test_pet_select_scans_prefers_averaged_derivative_for_qc_series() -> None:
    handler = PETHandler("FDG")
    candidates = pl.DataFrame(
        {
            "Subject": ["999_S_0004", "999_S_0004"],
            "Image ID": [9000009, 9000005],
            "IMAGEID": [9000009, 9000005],
            "Series ID": [10870, 10870],
            "SERIESID": [10870, 10870],
            "Sequence": ["Co-registered Dynamic", "Co-registered, Averaged"],
            "Scan Date": ["2006-01-11", "2006-01-11"],
            "TRACER": ["FDG", "FDG"],
            "_zip_path": ["/tmp/adni-pet.zip", "/tmp/adni-pet.zip"],
            "_zip_member_dir": ["ADNI/999_S_0004/dyn/I9000009", "ADNI/999_S_0004/avg/I9000005"],
            "_match_window": ["W1", "W1"],
            "_match_delta_days": [1, 1],
            "_match_confidence": ["high", "high"],
            "_assignment_reason": ["post_scan_90d", "post_scan_90d"],
        }
    )
    qc = pl.DataFrame(
        {
            "RID": [4],
            "VISCODE2": ["bl"],
            "LONIUID": ["I9000009"],
        }
    )

    scans = handler.select_scans_from_candidates("999_S_0004", "bl", candidates, qc)

    assert len(scans) == 1
    assert scans[0].image_id == "9000005"
    assert scans[0].sequence_name == "Co-registered, Averaged"
    assert scans[0].dicom_zip_path == Path("/tmp/adni-pet.zip")
    assert scans[0].dicom_zip_member_dir == "ADNI/999_S_0004/avg/I9000005"


def test_pet_select_scans_from_candidates_filters_derived_tracer() -> None:
    handler = PETHandler("FBB")
    candidates = pl.DataFrame(
        {
            "Subject": ["999_S_0007", "999_S_0007"],
            "Image ID": [1, 2],
            "Series ID": [1, 2],
            "Sequence": ["Co-registered, Averaged", "FBB Co-registered Dynamic"],
            "Scan Date": ["2021-07-28", "2021-07-28"],
            "TRACER": ["FDG", "FBB"],
        }
    )

    scans = handler.select_scans_from_candidates("999_S_0007", "m72", candidates)

    assert len(scans) == 1
    assert scans[0].image_id == "2"
    assert scans[0].tracer == "FBB"


def test_pet_select_scans_does_not_fallback_from_unknown_authoritative_tracer() -> None:
    handler = PETHandler("FDG")
    candidates = pl.DataFrame(
        {
            "Subject": ["999_S_0007"],
            "Image ID": [1],
            "Series ID": [1],
            "Sequence": ["FDG-looking protocol name"],
            "Scan Date": ["2021-07-28"],
            "TRACER": ["UNKNOWN"],
        }
    )

    assert handler.select_scans_from_candidates("999_S_0007", "m72", candidates) == []


def test_pet_scan_info_keeps_tracer_accounting_provenance() -> None:
    handler = PETHandler("FDG")
    scans = handler.select_scans_from_candidates(
        "999_S_0001",
        "m06",
        pl.DataFrame(
            {
                "Subject": ["999_S_0001"],
                "Image ID": [1001],
                "Series ID": [11],
                "Sequence": ["raw"],
                "Scan Date": ["2010-07-01"],
                "TRACER": ["FDG"],
                "Tracer Accounting Status": ["evidence_override_fdg"],
                "Tracer Evidence ZIP": ["pre.zip"],
                "Tracer Evidence Member": ["ADNI/999_S_0001/pre/I1"],
                "Tracer Evidence Stage": [3],
            }
        ),
    )

    assert scans[0].tracer_accounting_status == "evidence_override_fdg"
    assert scans[0].tracer_evidence_stage == 3


def test_pet_scan_info_reads_title_case_pet_meta_fields() -> None:
    handler = PETHandler("FDG")
    scans = handler.select_scans_from_candidates(
        "999_S_0001",
        "m06",
        pl.DataFrame(
            {
                "Subject": ["999_S_0001"],
                "Image ID": [1001],
                "Series ID": [11],
                "Sequence": ["Co-registered, Averaged"],
                "Scan Date": ["2010-07-01"],
            }
        ),
    )

    assert len(scans) == 1
    assert scans[0].image_id == "1001"
    assert scans[0].series_id == "11"
    assert scans[0].sequence_name == "Co-registered, Averaged"
    assert scans[0].scan_date is not None
