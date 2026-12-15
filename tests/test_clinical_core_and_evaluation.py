"""Tests for clinical_core, source_hash_cache, evaluate_dataset, and conformance helpers."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

from dicom2bids import heuristics
from dicom2bids.heuristics.base import RunOptions
from flowline.datasets.conformance import (
    assert_acquisition_table_conforms,
    assert_clinical_core_conforms,
    assert_evaluation_conforms,
    assert_raw_adapter_conforms,
)
from flowline.datasets.data_products.candidate_rows import COLUMNS as CANDIDATE_COLUMNS, acquisition_id
from flowline.datasets.data_products.clinical_core import write_clinical_core
from flowline.datasets.data_products.qc_projection import QC_COLUMNS
from flowline.datasets.data_products.source_hash_cache import build, read_source_hashes, write_table


def test_source_hash_cache_roundtrip_and_reuse(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    with zipfile.ZipFile(raw / "sub-SYN001.zip", "w") as zf:
        zf.writestr("a.txt", "hello")
    cache = tmp_path / "cache.json"
    table = tmp_path / "hashes.tsv"

    hashes_1, hashed_1, reused_1 = build(raw, cache)
    assert hashed_1 == 1 and reused_1 == 0
    write_table(table, hashes_1)
    assert read_source_hashes(table) == hashes_1

    hashes_2, hashed_2, reused_2 = build(raw, cache)
    assert hashed_2 == 0 and reused_2 == 1 and hashes_2 == hashes_1


def test_conformance_helpers_cover_synthetic_mri_and_evaluation(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    opts = RunOptions(
        raw_root=repo_root / "fixtures/synthetic/synthetic-mri/raw",
        bids_dir=tmp_path / "bids",
        modalities=("T1w", "DWI"),
        overwrite=True,
        subjects_tsv=None,
        report_json=None,
    )
    subjects = assert_raw_adapter_conforms(heuristics.get("synthetic-mri"), opts, expect_streaming=True)
    assert subjects == ["sub-SYN001", "sub-SYN002"]

    clin_tsv = tmp_path / "clinical-core.tsv"
    write_clinical_core(
        clin_tsv,
        [
            {
                "source_dataset": "synthetic-mri",
                "site": "syn",
                "subject_id": "sub-SYN001",
                "session_id": "ses-01",
                "visit_code": "01",
                "sex": "M",
                "age": "72.5",
                "diagnosis_raw": "CN",
                "diagnosis_coarse": "cn",
                "visit_date": "2026-01-15",
                "scan_date": "2026-01-15",
                "approval_status": "approved",
                "clinical_source": "synthetic",
            },
            {
                "source_dataset": "synthetic-mri",
                "site": "syn",
                "subject_id": "sub-SYN002",
                "session_id": "ses-01",
                "visit_code": "01",
                "sex": "F",
                "age": "74.0",
                "diagnosis_raw": "AD",
                "diagnosis_coarse": "ad",
                "visit_date": "2026-01-16",
                "scan_date": "2026-01-16",
                "approval_status": "approved",
                "clinical_source": "synthetic",
            },
        ],
    )
    assert_clinical_core_conforms(clin_tsv)

    sha = "b" * 64
    id1 = acquisition_id(
        "synthetic-mri", "raw/sub-SYN001.zip", sha, "provider-image/1", participant_id="sub-SYN001", session_id="ses-01"
    )
    id2 = acquisition_id(
        "synthetic-mri", "raw/sub-SYN002.zip", sha, "provider-image/2", participant_id="sub-SYN002", session_id="ses-01"
    )
    pre_tsv = tmp_path / "candidates.tsv"
    with pre_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CANDIDATE_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for acq_id, sub, img in sorted(((id1, "sub-SYN001", 1), (id2, "sub-SYN002", 2))):
            writer.writerow(
                {
                    "acquisition_id": acq_id,
                    "participant_id": sub,
                    "session_id": "ses-01",
                    "acquisition_type": "t1",
                    "role": "t1",
                    "source_ref": f"raw/{sub}.zip",
                    "source_sha256": sha,
                    "series_ref": f"provider-image/{img}",
                    "selected": "true",
                    "selection_rank": "1",
                    "reason": "selected",
                    "header_fields_json": "{}",
                    "open_unknowns_json": "[]",
                }
            )

    post_tsv = tmp_path / "synthetic-mri-scans.tsv"
    post_cols = (*QC_COLUMNS, "acquisition_id", "scanner_source", "manufacturer", "scanner_model")
    with post_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=post_cols, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow(
            {
                **dict.fromkeys(QC_COLUMNS, ""),
                "record_id": "synthetic-mri/sub-SYN001/ses-01/T1w",
                "source_dataset": "synthetic-mri",
                "site": "syn",
                "subject_id": "sub-SYN001",
                "session_id": "ses-01",
                "modality": "t1",
                "sequence": "T1w",
                "membership": "both",
                "status": "included",
                "release_asset_path": "data/bids/sub-SYN001.tar.zst",
                "acquisition_id": id1,
                "scanner_source": "bids_sidecar",
                "manufacturer": "Siemens",
                "scanner_model": "Prisma",
            }
        )
        writer.writerow(
            {
                **dict.fromkeys(QC_COLUMNS, ""),
                "record_id": "synthetic-mri/sub-SYN002/ses-01/T1w",
                "source_dataset": "synthetic-mri",
                "site": "syn",
                "subject_id": "sub-SYN002",
                "session_id": "ses-01",
                "modality": "t1",
                "sequence": "T1w",
                "membership": "both",
                "status": "excluded",
                "exclusion_stage": "structural_qc",
                "reason": "conversion_failed",
                "acquisition_id": id2,
                "scanner_source": "not_checked",
                "manufacturer": "",
                "scanner_model": "",
            }
        )

    assert_acquisition_table_conforms(post_tsv)
    summary = assert_evaluation_conforms(
        pre_path=pre_tsv,
        post_path=post_tsv,
        clinical_path=clin_tsv,
        tmp_path=tmp_path,
        dataset_id="synthetic-mri",
        forbidden_subject_ids=("sub-SYN001", "sub-SYN002"),
    )
    assert summary["pre_vs_post"]["transitions"] == {
        "selected_to_excluded": 1,
        "selected_to_included": 1,
    }
    assert summary["clinical"]["by_modality_diagnosis"] == {"t1|cn": 1}

    from flowline.datasets.data_products.evaluate_summary import (
        assert_aggregate_text_clean,
        evaluate_aggregate_only,
    )

    compact = evaluate_aggregate_only(
        dataset_id="synthetic-mri",
        pre_path=pre_tsv,
        post_path=post_tsv,
        clinical_path=clin_tsv,
    )
    assert compact["pre_vs_post"]["transitions"] == {
        "selected_to_excluded": 1,
        "selected_to_included": 1,
    }
    try:
        assert_aggregate_text_clean('{"leak": "sub-SYN001"}')
    except RuntimeError as exc:
        assert "participant-ID safety guard" in str(exc)
    else:
        raise AssertionError("expected participant-ID guard failure")
