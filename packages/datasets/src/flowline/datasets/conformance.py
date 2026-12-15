"""Reusable conformance assertions for cohort and modality adapters.

Call these helpers from any dataset or modality test suite to verify the shared
pipeline contracts in a few lines: heuristic protocol, deterministic subject
discovery, zero clinical/date leakage in acquisition tables, normalized clinical
core validity, and pre/post evaluation count conservation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .data_products.clinical_core import validate_clinical_core
from .data_products.evaluate_dataset import evaluate_dataset
from .data_products.validate_qc_table import validate_qc_table

VALID_SCANNER_SOURCES = frozenset({"", "bids_sidecar", "dicom_header", "missing_in_sidecar", "not_checked"})


def assert_raw_adapter_conforms(
    heuristic: Any,
    opts: Any,
    *,
    expect_streaming: bool = True,
) -> list[str]:
    """Verify a raw-to-BIDS heuristic implements the shared contract cleanly."""
    name = getattr(heuristic, "name", "")
    assert isinstance(name, str) and name.strip(), "heuristic must declare a non-empty name"
    modalities = getattr(heuristic, "default_modalities", ())
    assert modalities and all(isinstance(m, str) and m.strip() for m in modalities), (
        "heuristic must declare non-empty default_modalities"
    )
    assert callable(getattr(heuristic, "run", None)), "heuristic must expose callable run(opts)"

    subjects: list[str] = []
    if expect_streaming:
        list_fn = getattr(heuristic, "list_subjects", None)
        assert callable(list_fn), f"streaming heuristic {name!r} must implement list_subjects(opts)"
        first = list(list_fn(opts))
        second = list(list_fn(opts))
        assert first == second, f"heuristic {name!r} list_subjects(opts) is not deterministic"
        assert first, f"heuristic {name!r} list_subjects(opts) returned no subjects"
        subjects = first

    rc = heuristic.run(opts)
    assert rc == 0, f"heuristic {name!r} run(opts) returned non-zero exit code: {rc}"
    return subjects


def assert_clinical_core_conforms(path: Path) -> dict[str, Any]:
    """Verify a cohort clinical adapter output satisfies the normalized clinical core."""
    return validate_clinical_core(path)


def assert_acquisition_table_conforms(path: Path) -> dict[str, Any]:
    """Verify a post-conversion QC/acquisition table satisfies QC v2/v3 and scanner provenance."""
    summary = validate_qc_table(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for idx, row in enumerate(reader, start=2):
            if "scanner_source" in row:
                src = (row["scanner_source"] or "").strip()
                assert src in VALID_SCANNER_SOURCES, (
                    f"{path.name}:{idx}: invalid scanner_source {src!r}"
                )
    return summary


def assert_evaluation_conforms(
    *,
    pre_path: Path | None,
    post_path: Path | None,
    clinical_path: Path | None,
    tmp_path: Path,
    dataset_id: str,
    forbidden_subject_ids: tuple[str, ...] = (),
    min_cell_size: int = 5,
) -> dict[str, Any]:
    """Run ``evaluate_dataset`` and verify count conservation and zero ID leakage in summary JSON."""
    diff_path = tmp_path / "pre-post-diff.tsv" if (pre_path and post_path) else None
    audit_path = tmp_path / "local-audit.tsv"
    summary = evaluate_dataset(
        pre_path=pre_path,
        post_path=post_path,
        clinical_path=clinical_path,
        dataset_id=dataset_id,
        output_diff=diff_path,
        output_local_audit=audit_path,
        min_cell_size=min_cell_size,
    )
    summary_text = json.dumps(summary, sort_keys=True)
    for subject_id in forbidden_subject_ids:
        assert subject_id not in summary_text, (
            f"non-identifying summary JSON leaked participant identifier {subject_id!r}"
        )

    if pre_path is not None and post_path is not None:
        transitions = summary["pre_vs_post"]["transitions"]
        accounted_selected = (
            transitions.get("selected_to_included", 0)
            + transitions.get("selected_to_excluded", 0)
            + transitions.get("selected_missing_in_post", 0)
        )
        assert accounted_selected == summary["counts"]["pre_selected"], (
            "pre-conversion selected acquisitions not conserved in pre_vs_post transitions"
        )
        assert diff_path is not None and diff_path.is_file()

    assert audit_path.is_file()
    return summary
