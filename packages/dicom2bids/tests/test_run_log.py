"""Unit tests for the shared conversion-logging banners.

These lock the *format* of the start/summary banners and the ``[<dataset>]``
tag so the operator-facing logs stay uniform across every heuristic. The
cross-heuristic wiring is checked in ``test_conversion_logging_consistency.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from dicom2bids.heuristics.base import RunOptions
from dicom2bids.run_log import conversion_logger, log_start, log_summary


def _opts(**overrides: object) -> RunOptions:
    base: dict[str, object] = dict(
        raw_root=Path("/raw/src"),
        bids_dir=Path("/work/bids"),
        modalities=("T1w", "DWI"),
        overwrite=False,
        subjects_tsv=None,
        report_json=None,
    )
    base.update(overrides)
    return RunOptions(**base)  # type: ignore[arg-type]


def test_dataset_tag_prefix(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("synthetic-mri")
    with caplog.at_level(logging.INFO):
        log.info("hello")
    assert caplog.records[-1].getMessage() == "[synthetic-mri] hello"


def test_logger_name_is_namespaced() -> None:
    assert conversion_logger("hc").logger.name == "dicom2bids.hc"


def test_start_banner_includes_core_fields(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("adni")
    with caplog.at_level(logging.INFO):
        log_start(log, _opts())
    msg = caplog.records[-1].getMessage()
    assert msg == (
        "[adni] start: raw=/raw/src bids=/work/bids modalities=T1w,DWI mode=convert"
    )


def test_start_banner_reports_mode_and_optional_fields(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("synthetic-mri")
    with caplog.at_level(logging.INFO):
        log_start(log, _opts(dry_run=True, sites=("site_a",), max_subjects=5))
    msg = caplog.records[-1].getMessage()
    assert "sites=site_a" in msg
    assert "max_subjects=5" in msg
    assert msg.endswith("mode=dry-run")


def test_start_banner_overwrite_mode(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("acid")
    with caplog.at_level(logging.INFO):
        log_start(log, _opts(overwrite=True))
    assert caplog.records[-1].getMessage().endswith("mode=overwrite")


def test_summary_done_with_counts(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("hc")
    with caplog.at_level(logging.INFO):
        log_summary(log, converted=12, total=13, unit="bundles", failures=1)
    assert caplog.records[-1].getMessage() == "[hc] done: 12/13 bundles, 1 failed"


def test_summary_done_without_total(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("synthetic-mri")
    with caplog.at_level(logging.INFO):
        log_summary(log, converted=40, unit="subjects")
    assert caplog.records[-1].getMessage() == "[synthetic-mri] done: 40 subjects"


def test_summary_dry_run(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("adni")
    with caplog.at_level(logging.INFO):
        log_summary(log, dry_run=True, converted=8, unit="DICOMs")
    assert caplog.records[-1].getMessage() == "[adni] dry-run complete: 8 DICOMs"


def test_summary_without_counts(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("adni")
    with caplog.at_level(logging.INFO):
        log_summary(log)
    assert caplog.records[-1].getMessage() == "[adni] done"


def test_summary_errors_state(caplog: pytest.LogCaptureFixture) -> None:
    log = conversion_logger("synthetic-mri")
    with caplog.at_level(logging.INFO):
        log_summary(log, ok=False, converted=10, unit="subjects", failures=2)
    expected = "[synthetic-mri] completed with errors: 10 subjects, 2 failed"
    assert caplog.records[-1].getMessage() == expected
