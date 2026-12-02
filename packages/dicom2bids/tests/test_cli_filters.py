"""ADNI CLI option tests.

These assert the conversion CLI's *structural* session-assignment policies stay
explicit, and that cohort-selection knobs (scanner/field-strength/manufacturer/
phase filters) have been removed from the converter — they belong to the
downstream cohort/manifest build, not DICOM→BIDS conversion.
"""

from __future__ import annotations

import inspect

from adni_dicom2bids.converter import ADNIConverter
from dicom2bids.cli import run as unified_run
from dicom2bids.heuristics import adni as adni_heuristic


def test_session_assignment_policies_are_pinned_by_the_heuristic() -> None:
    assert adni_heuristic._VISIT_MATCH_MODE == "scan_driven_dxsum"
    assert adni_heuristic._SESSION_MATCH_POLICY == "nearest_session_180d"
    names = {param.name for param in unified_run.params}
    assert "visit_match_mode" not in names
    assert "session_match_policy" not in names


def test_cohort_selection_knobs_removed_from_cli() -> None:
    """Scanner/phase filters are cohort concerns and must not be CLI options."""
    names = {param.name for param in unified_run.params}
    for removed in (
        "phase_groups",
        "phases",
        "field_strength_min",
        "manufacturer_allowlist",
        "scanner_model_allowlist",
    ):
        assert removed not in names, f"{removed} should be a cohort-side knob, not a CLI option"


def test_cohort_selection_knobs_removed_from_converter() -> None:
    """The converter no longer accepts scanner/phase filtering parameters."""
    params = set(inspect.signature(ADNIConverter.__init__).parameters)
    for removed in (
        "phases",
        "field_strength_min",
        "manufacturer_allowlist",
        "scanner_model_allowlist",
    ):
        assert removed not in params
