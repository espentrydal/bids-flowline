from __future__ import annotations

import csv
from pathlib import Path

import pytest

from flowline.datasets.data_products.qc_projection import (
    canonical_exclusion_stage,
    project_rows,
    write_qc_table,
)


def test_projection_normalizes_stages_and_keeps_excluded_rows(tmp_path: Path) -> None:
    rows = project_rows(
        [
            {
                "site": "site_a",
                "subject": "sub-001",
                "session": "ses-v1",
                "status": "included",
                "stage": "included",
                "sequence": "DT_64dirn",
            },
            {
                "site": "site_a",
                "subject": "sub-001",
                "session": "ses-v1",
                "status": "excluded",
                "stage": "ac_quarantined",
                "sequence": "DT_64dirn",
            },
        ],
        source_dataset="demo-mri",
        row_builder=lambda row: {
            "site": row["site"],
            "subject_id": row["subject"],
            "session_id": row["session"],
            "modality": "dwi",
            "sequence": row["sequence"],
            "membership": "both",
            "status": row["status"],
            "exclusion_stage": row["stage"],
            "reason": "AC failed" if row["status"] == "excluded" else "",
            "release_asset_path": (
                "data/bids/sub-001.tar.zst" if row["status"] == "included" else ""
            ),
            "qc_grade": "",
            "qc_grade_source": "",
        },
    )

    output = tmp_path / "qc.tsv"
    write_qc_table(output, rows)
    with output.open(encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle, delimiter="\t"))
    assert len(written) == 2
    assert {row["exclusion_stage"] for row in written} == {"", "selection"}
    assert written[0]["record_id"] != written[1]["record_id"]


def test_known_unconvertible_pet_rows_are_structural_qc() -> None:
    assert canonical_exclusion_stage("pre_filtered_known_unconvertible", "excluded") == "structural_qc"


def test_projection_requires_an_explicit_mapping_for_unknown_stage() -> None:
    with pytest.raises(ValueError, match="unmapped excluded"):
        project_rows(
            [{"status": "excluded", "stage": "invented"}],
            source_dataset="example",
            row_builder=lambda row: {
                "subject_id": "sub-001",
                "session_id": "",
                "modality": "t1",
                "sequence": "t1",
                "membership": "raw_only",
                "status": row["status"],
                "exclusion_stage": row["stage"],
                "reason": "not selected",
                "release_asset_path": "",
                "qc_grade": "",
                "qc_grade_source": "",
            },
        )


def test_write_qc_table_emits_only_contract_columns(tmp_path: Path) -> None:
    output = tmp_path / "qc.tsv"
    write_qc_table(
        output,
        [
            {
                "record_id": "example/sub-001//t1",
                "source_dataset": "example",
                "site": "",
                "subject_id": "sub-001",
                "session_id": "",
                "modality": "t1",
                "sequence": "t1",
                "membership": "both",
                "status": "included",
                "exclusion_stage": "",
                "reason": "",
                "release_asset_path": "data/bids/sub-001.tar.zst",
                "qc_grade": "",
                "qc_grade_source": "",
            }
        ],
    )
    with output.open(encoding="utf-8") as handle:
        assert "patient_name_raw" not in handle.readline()


def _builder(row: dict[str, str]) -> dict[str, str]:
    return {
        "subject_id": "sub-001",
        "session_id": "ses-M000",
        "modality": "pet",
        "sequence": row["sequence"],
        "membership": "both",
        "status": row["status"],
        "exclusion_stage": row["stage"],
        "reason": row.get("reason", ""),
        "release_asset_path": "data/bids/sub-001.tar.zst" if row["status"] == "included" else "",
        "flags": row.get("flags", ""),
    }


def test_projection_writes_sorted_registered_flags_as_v2(tmp_path: Path) -> None:
    rows = project_rows(
        [{"sequence": "fdg", "status": "included", "stage": "included",
          "flags": "uptake_time_unknown;ac_image_verified;uptake_time_unknown"}],
        source_dataset="demo-pet",
        row_builder=_builder,
    )
    assert rows[0]["flags"] == "ac_image_verified;uptake_time_unknown"
    write_qc_table(tmp_path / "qc.tsv", rows)
    with (tmp_path / "qc.tsv").open(encoding="utf-8") as handle:
        assert "flags" in handle.readline().rstrip("\n").split("\t")


def test_excluded_rows_without_a_reason_get_the_stage_reason() -> None:
    rows = project_rows(
        [
            {"sequence": "a", "status": "excluded", "stage": "no_image_session_found"},
            {"sequence": "b", "status": "excluded", "stage": "not_selected", "reason": "kept the AC series"},
        ],
        source_dataset="demo-pet",
        row_builder=_builder,
    )
    reasons = {row["sequence"]: row["reason"] for row in rows}
    assert reasons == {
        "a": "clinical entry has no matching image session in the delivery",
        "b": "kept the AC series",
    }


def test_every_mapped_exclusion_stage_has_a_default_reason() -> None:
    from flowline.datasets.data_products import qc_projection

    stages = {stage for stage in qc_projection._EXCLUSION_STAGE if stage != "included"}
    assert stages == set(qc_projection._DEFAULT_REASON)
