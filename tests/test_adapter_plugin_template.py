"""Verify templates/adapter-plugin registers and runs as an external dicom2bids plugin."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

from dicom2bids import heuristics
from dicom2bids.heuristics.base import RunOptions
from scripts.git.check_public_hygiene import check_tree

REPO_ROOT = Path(__file__).absolute().parents[1]
PLUGIN_ROOT = REPO_ROOT / "templates/adapter-plugin"


def test_adapter_plugin_template_loads_via_entry_point_and_is_public_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (PLUGIN_ROOT / "pyproject.toml").is_file()
    assert check_tree(PLUGIN_ROOT, mode="public", tracked_only=False) == []

    monkeypatch.syspath_prepend(str(PLUGIN_ROOT / "src"))
    fake_ep = importlib_metadata.EntryPoint(
        name="custom-study",
        value="custom_study_adapter.heuristic:HEURISTIC",
        group=heuristics.ENTRY_POINT_GROUP,
    )
    orig_eps = heuristics.metadata.entry_points

    def _patched_eps(*, group: str | None = None):
        base = list(orig_eps(group=group)) if group is not None else list(orig_eps())
        if group == heuristics.ENTRY_POINT_GROUP:
            return [*base, fake_ep]
        return base

    monkeypatch.setattr(heuristics.metadata, "entry_points", _patched_eps)
    try:
        loaded = heuristics.get("custom-study")
        raw = tmp_path / "raw"
        ses = raw / "sub-SYN001" / "ses-01"
        ses.mkdir(parents=True)
        (ses / "T1w.nii.gz").write_bytes(b"fake-nifti")
        (ses / "T1w.json").write_text('{"Modality": "MR"}\n', encoding="utf-8")

        bids = tmp_path / "bids"
        opts = RunOptions(
            raw_root=raw,
            bids_dir=bids,
            modalities=("T1w",),
            overwrite=False,
            subjects_tsv=None,
            report_json=None,
            dataset_config=MappingProxyType({"dataset_name": "custom-plugin-smoke"}),
        )
        assert loaded.list_subjects(opts) == ["sub-SYN001"]
        assert loaded.run(opts) == 0
        assert (bids / "sub-SYN001/ses-01/anat/sub-SYN001_ses-01_T1w.nii.gz").is_file()
    finally:
        sys.modules.pop("custom_study_adapter", None)
        sys.modules.pop("custom_study_adapter.heuristic", None)
