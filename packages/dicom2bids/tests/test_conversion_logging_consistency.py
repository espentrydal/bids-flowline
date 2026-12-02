"""Cross-dataset conversion-logging consistency.

Every heuristic must:
  * expose its conversion logger as the module attribute ``logger``,
  * tag it with the dataset name (``dicom2bids.<dataset>``), and
  * emit the uniform ``[<dataset>] start: ...`` banner at the top of ``run()``.

This guards against a new (or edited) heuristic regressing to an ad-hoc
``logging.getLogger(__name__)`` with bespoke start/end lines or a differently
named logger.
"""

from __future__ import annotations

import importlib
import logging
import zipfile
from pathlib import Path

import pytest

from dicom2bids import heuristics
from dicom2bids.heuristics.base import RunOptions
from dicom2bids.heuristics.hc import HEURISTIC as HC_HEURISTIC
from dicom2bids.run_log import _DatasetAdapter  # type: ignore[attr-defined]


def _module(dataset: str) -> object:
    return importlib.import_module("dicom2bids.heuristics." + dataset.replace("-", "_"))


@pytest.mark.parametrize("dataset", heuristics.KNOWN_DATASETS)
def test_every_heuristic_exposes_dataset_tagged_logger(dataset: str) -> None:
    module = _module(dataset)
    # Convention: the module-level logger is named exactly ``logger``.
    logger = getattr(module, "logger", None)
    assert isinstance(logger, _DatasetAdapter), (
        f"{dataset}: module must expose `logger = conversion_logger(...)`"
    )
    assert logger.extra is not None
    assert logger.extra["dataset"] == dataset
    assert logger.logger.name == f"dicom2bids.{dataset}"


@pytest.mark.parametrize("dataset", heuristics.KNOWN_DATASETS)
def test_every_heuristic_emits_start_banner(
    dataset: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """run() must log the uniform start banner before doing any work.

    Each heuristic is driven down a fail-fast path (a non-existent raw root),
    which every heuristic rejects only *after* emitting ``log_start``. This
    exercises the real ``run()`` entry for all datasets without needing DICOM
    fixtures or the per-dataset converter backends to succeed.
    """
    heuristic = heuristics.get(dataset)
    opts = RunOptions(
        raw_root=tmp_path / "does-not-exist",
        bids_dir=tmp_path / "bids",
        modalities=("T1w", "DWI", "PET"),
        overwrite=False,
        subjects_tsv=None,
        report_json=None,
    )
    with caplog.at_level(logging.INFO):
        rc = heuristic.run(opts)
    assert rc != 0  # fail-fast: missing raw root
    messages = [r.getMessage() for r in caplog.records]
    starts = [m for m in messages if m.startswith(f"[{dataset}] start:")]
    assert starts, f"{dataset}: no start banner emitted; got {messages}"
    assert "mode=convert" in starts[0]


def _make_struc_zip(raw_root: Path, sid: str = "HCA0000001", visit: str = "1") -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    zpath = raw_root / f"{sid}_V{visit}_MR_UnprocStruc.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(f"{sid}_V{visit}_MR/unprocessed/T1w/{sid}_V{visit}_MR_T1w.nii.gz", b"x")
        zf.writestr(f"{sid}_V{visit}_MR/unprocessed/T1w/{sid}_V{visit}_MR_T1w.json", b"{}")


def _hc_opts(raw_root: Path, bids_dir: Path, *, dry_run: bool = False) -> RunOptions:
    bids_dir.mkdir(parents=True, exist_ok=True)
    return RunOptions(
        raw_root=raw_root,
        bids_dir=bids_dir,
        modalities=("T1w", "DWI"),
        overwrite=False,
        subjects_tsv=None,
        report_json=None,
        dry_run=dry_run,
    )


def test_hc_run_emits_start_and_summary_banners(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw_root = tmp_path / "raw"
    _make_struc_zip(raw_root)
    with caplog.at_level(logging.INFO):
        assert HC_HEURISTIC.run(_hc_opts(raw_root, tmp_path / "bids")) == 0

    messages = [r.getMessage() for r in caplog.records]
    start = [m for m in messages if m.startswith("[hc] start:")]
    done = [m for m in messages if m.startswith("[hc] done:")]
    assert start, f"missing start banner in {messages}"
    assert done, f"missing summary banner in {messages}"
    assert "mode=convert" in start[0]
    assert "bundles" in done[0]


def test_hc_dry_run_emits_dry_run_summary(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw_root = tmp_path / "raw"
    _make_struc_zip(raw_root)
    with caplog.at_level(logging.INFO):
        assert HC_HEURISTIC.run(_hc_opts(raw_root, tmp_path / "bids", dry_run=True)) == 0

    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("[hc] dry-run complete:") for m in messages), messages
