"""QC table contract: column requirements, row rules, and the PHI backstop."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from flowline.datasets.data_products.validate_qc_table import (
    REQUIRED_COLUMNS,
    QcTableError,
    validate_qc_table,
)

REPO_ROOT = Path(__file__).absolute().parents[1]

INCLUDED_ROW = {
    "record_id": "hc/sub-HCA0000002/ses-V1/acq-dir98_dir-AP_dwi",
    "source_dataset": "hc",
    "site": "umn_cmrr",
    "subject_id": "sub-HCA0000002",
    "session_id": "ses-V1",
    "modality": "dwi",
    "sequence": "dMRI_dir98_AP",
    "membership": "both",
    "status": "included",
    "exclusion_stage": "",
    "reason": "",
    "release_asset_path": "data/bids/sub-HCA0000002.tar.zst",
    "qc_grade": "usable",
    "qc_grade_source": "hcp_session_report",
}

EXCLUDED_ROW = {
    **INCLUDED_ROW,
    "record_id": "hc/sub-HCA0000002/ses-V2/acq-dir99_dir-PA_dwi",
    "session_id": "ses-V2",
    "status": "excluded",
    "exclusion_stage": "selection",
    "reason": "bundle present in delivery with no corresponding scan",
    "release_asset_path": "",
    "qc_grade": "",
    "qc_grade_source": "",
}


def _write(path: Path, rows: list[dict[str, str]], columns: list[str] | None = None) -> Path:
    fieldnames = columns if columns is not None else sorted(REQUIRED_COLUMNS)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_accepts_a_table_with_included_and_excluded_rows(tmp_path: Path) -> None:
    summary = validate_qc_table(_write(tmp_path / "qc.tsv", [INCLUDED_ROW, EXCLUDED_ROW]))
    assert summary["rows"] == 2
    assert summary["included"] == 1
    assert summary["excluded"] == 1


def test_rejects_a_missing_required_column(tmp_path: Path) -> None:
    columns = sorted(REQUIRED_COLUMNS - {"qc_grade"})
    row = {key: value for key, value in INCLUDED_ROW.items() if key != "qc_grade"}
    with pytest.raises(QcTableError, match="missing required columns"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row], columns))


def test_allows_cohort_specific_optional_columns(tmp_path: Path) -> None:
    """Producers extend the table; consumers tolerate absence."""
    columns = [*sorted(REQUIRED_COLUMNS), "device_serial_number", "conversion_software_version"]
    row = {**INCLUDED_ROW, "device_serial_number": "166007", "conversion_software_version": "v1.0.20230411"}
    summary = validate_qc_table(_write(tmp_path / "qc.tsv", [row], columns))
    assert "device_serial_number" in summary["columns"]


@pytest.mark.parametrize(
    "column",
    ["patient_name_raw", "patient_id_raw", "clinical_sex", "clinical_age", "scan_date", "birth_year"],
)
def test_rejects_columns_indicating_prohibited_content(tmp_path: Path, column: str) -> None:
    """Backstop against a mis-wired projection.

    A clinical PET inventory really does carry patient_name_raw beside its QC
    columns, so selecting the wrong source column would put a patient name in a
    retained release artifact.
    """
    columns = [*sorted(REQUIRED_COLUMNS), column]
    with pytest.raises(QcTableError, match="prohibited content"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [{**INCLUDED_ROW, column: "x"}], columns))


@pytest.mark.parametrize(
    "column", ["station_name", "institution_name", "sequence_name", "validated_on", "storage_tier"]
)
def test_permits_legitimate_columns_that_merely_look_like_the_denylist(
    tmp_path: Path, column: str
) -> None:
    """Token matching, not substring: 'storage' is not 'age', 'validated' is not 'date'."""
    columns = [*sorted(REQUIRED_COLUMNS), column]
    validate_qc_table(_write(tmp_path / "qc.tsv", [{**INCLUDED_ROW, column: "x"}], columns))


def test_permits_acquisition_time_of_day(tmp_path: Path) -> None:
    columns = [*sorted(REQUIRED_COLUMNS), "acquisition_time_of_day"]
    row = {**INCLUDED_ROW, "acquisition_time_of_day": "10:17:39.652500"}
    validate_qc_table(_write(tmp_path / "qc.tsv", [row], columns))


def test_rejects_a_duplicate_record_id(tmp_path: Path) -> None:
    duplicate = {**EXCLUDED_ROW, "record_id": INCLUDED_ROW["record_id"]}
    with pytest.raises(QcTableError, match="duplicate record_id"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [INCLUDED_ROW, duplicate]))


def test_rejects_an_included_row_without_a_release_asset_path(tmp_path: Path) -> None:
    row = {**INCLUDED_ROW, "release_asset_path": ""}
    with pytest.raises(QcTableError, match="release_asset_path"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_rejects_an_asset_path_outside_data(tmp_path: Path) -> None:
    row = {**INCLUDED_ROW, "release_asset_path": "metadata/qc/elsewhere.tsv"}
    with pytest.raises(QcTableError, match="under data/"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_accepts_only_canonical_exclusion_stages(tmp_path: Path) -> None:
    for stage in ("membership", "selection", "structural_qc"):
        validate_qc_table(
            _write(
                tmp_path / f"{stage}.tsv",
                [{**EXCLUDED_ROW, "exclusion_stage": stage}],
            )
        )


@pytest.mark.parametrize("stage", ["", "included", "not_yet_converted", "content"])
def test_rejects_an_excluded_row_with_noncanonical_stage(
    tmp_path: Path, stage: str
) -> None:
    row = {**EXCLUDED_ROW, "exclusion_stage": stage}
    with pytest.raises(QcTableError, match="exclusion_stage"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_rejects_an_excluded_row_without_a_reason(tmp_path: Path) -> None:
    row = {**EXCLUDED_ROW, "reason": ""}
    with pytest.raises(QcTableError, match="reason"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_rejects_an_included_row_with_an_exclusion_stage(tmp_path: Path) -> None:
    row = {**INCLUDED_ROW, "exclusion_stage": "selection"}
    with pytest.raises(QcTableError, match="exclusion_stage"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_rejects_an_excluded_row_with_a_release_asset_path(tmp_path: Path) -> None:
    row = {**EXCLUDED_ROW, "release_asset_path": "data/bids/subject.tar.zst"}
    with pytest.raises(QcTableError, match="release_asset_path"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_rejects_an_invalid_status(tmp_path: Path) -> None:
    with pytest.raises(QcTableError, match="status must be one of"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [{**INCLUDED_ROW, "status": "maybe"}]))


def test_accepts_a_graded_row_that_is_still_included(tmp_path: Path) -> None:
    """A poor scan that ships is included+poor, never excluded to encode the grade."""
    row = {**INCLUDED_ROW, "qc_grade": "poor", "qc_grade_source": "hcp_session_report"}
    summary = validate_qc_table(_write(tmp_path / "qc.tsv", [row]))
    assert summary["included"] == 1


def test_rejects_a_grade_without_a_source(tmp_path: Path) -> None:
    row = {**INCLUDED_ROW, "qc_grade": "fair", "qc_grade_source": ""}
    with pytest.raises(QcTableError, match="qc_grade_source"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_rejects_a_grade_source_without_a_grade(tmp_path: Path) -> None:
    row = {**INCLUDED_ROW, "qc_grade": "", "qc_grade_source": "hcp_session_report"}
    with pytest.raises(QcTableError, match="qc_grade must be set"):
        validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_permits_an_ungraded_cohort(tmp_path: Path) -> None:
    """Some cohorts grade nothing today; empty must stay valid."""
    row = {**INCLUDED_ROW, "qc_grade": "", "qc_grade_source": ""}
    validate_qc_table(_write(tmp_path / "qc.tsv", [row]))


def test_rejects_an_empty_table(tmp_path: Path) -> None:
    with pytest.raises(QcTableError, match="at least one"):
        validate_qc_table(_write(tmp_path / "qc.tsv", []))


def _published_qc_tables() -> list[tuple[str, Path]]:
    tables = []
    for files_tsv in sorted(REPO_ROOT.glob("products/*/files.tsv")):
        with files_tsv.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        for row in rows:
            if row["role"] != "qc" or not row["path"].endswith("-scans.tsv"):
                continue
            tables.append((files_tsv.parent.name, REPO_ROOT / row["source_path"]))
    return tables


@pytest.mark.parametrize(
    "source",
    [pytest.param(source, id=product) for product, source in _published_qc_tables()],
)
def test_every_published_qc_table_satisfies_the_contract(source: Path) -> None:
    """Validate materialized sources; Git-only checkouts lack local DVC data."""
    if not source.exists():
        pytest.skip(f"local DVC QC table is not materialized: {source.relative_to(REPO_ROOT)}")
    assert source.is_file(), f"QC table source is not a regular file: {source}"
    validate_qc_table(source)
