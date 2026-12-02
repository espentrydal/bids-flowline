"""Tests for the clean public QC v3 contract and extra grade-source extension."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from flowline.datasets.data_products.qc_report import main as report_main
from flowline.datasets.data_products.validate_qc_table import (
    QcTableError,
    validate_qc_table,
)

ROW = {
    "record_id": "synthetic-mri/sub-SYN001/ses-01/t1",
    "source_dataset": "synthetic-mri",
    "site": "synthetic-mri",
    "subject_id": "sub-SYN001",
    "session_id": "ses-01",
    "modality": "t1",
    "sequence": "T1w",
    "membership": "both",
    "status": "included",
    "exclusion_stage": "",
    "reason": "",
    "release_asset_path": "data/bids/sub-SYN001.tar.zst",
    "qc_grade": "pass",
    "qc_grade_source": "t1_minimal_qc",
    "flags": "",
}


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ROW.keys()), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_qc_v3_accepts_valid_synthetic_table_and_rejects_unknown_source(tmp_path: Path) -> None:
    table = _write(tmp_path / "qc.tsv", [ROW])
    summary = validate_qc_table(table)
    assert summary["rows"] == 1

    bad = _write(tmp_path / "bad.tsv", [{**ROW, "qc_grade": "5", "qc_grade_source": "custom_cohort_rating"}])
    with pytest.raises(QcTableError, match="is not in contracts/qc-grade-sources.tsv"):
        validate_qc_table(bad)

    # Extra site/cohort grade sources can be supplied externally without editing public contracts.
    extra = tmp_path / "extra_sources.tsv"
    extra.write_text(
        "source\tmodalities\temitted_by\tscale\tmeaning\n"
        "custom_cohort_rating\tt1;dwi\tdatasets\tnum:5..1\tExternal 5-point scale\n",
        encoding="utf-8",
    )
    assert validate_qc_table(bad, extra_grade_sources=extra)["rows"] == 1


def test_qc_v3_report_runs_on_synthetic_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    table = _write(tmp_path / "qc.tsv", [ROW])
    assert report_main([str(table)]) == 0
    out = capsys.readouterr().out
    assert "synthetic-mri" in out
