"""Smoke test for the external adapter plugin template."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from custom_study_adapter.heuristic import HEURISTIC
from dicom2bids.heuristics.base import RunOptions


def test_custom_study_heuristic_converts_synthetic_subject(tmp_path: Path) -> None:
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
        dataset_config=MappingProxyType({"dataset_name": "synthetic-custom"}),
    )
    assert HEURISTIC.list_subjects(opts) == ["sub-SYN001"]
    assert HEURISTIC.run(opts) == 0
    assert (bids / "sub-SYN001/ses-01/anat/sub-SYN001_ses-01_T1w.nii.gz").is_file()
