from __future__ import annotations

import stat
from pathlib import Path

from adni_dicom2bids.utils import dcm2niix as wrapper


def _fake_dcm2niix(tmp_path: Path, message: str) -> Path:
    script = tmp_path / "fake-dcm2niix"
    script.write_text(f"#!/bin/sh\necho '{message}'\necho \"$@\" > {tmp_path}/args\nexit 0\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_skipped_slices_fail_closed_even_on_exit_zero(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "series"
    source.mkdir()
    (source / "not-dicom.txt").write_text("x", encoding="utf-8")
    monkeypatch.setenv(
        "DICOM2BIDS_DCM2NIIX_BIN",
        str(_fake_dcm2niix(tmp_path, "Warning: Unsupported transfer syntax '1.2.840.10008.1.2.4.90'")),
    )
    assert wrapper.run_dcm2niix(source, tmp_path, "out", compress=False, bids_sidecar=True) is False


def test_series_without_jpeg2000_is_passed_through_unchanged(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "series"
    source.mkdir()
    (source / "not-dicom.txt").write_text("x", encoding="utf-8")
    monkeypatch.setenv("DICOM2BIDS_DCM2NIIX_BIN", str(_fake_dcm2niix(tmp_path, "Convert 1 DICOM as out")))
    assert wrapper.run_dcm2niix(source, tmp_path, "out", compress=False, bids_sidecar=True) is True
    # dcm2niix received the original directory, not a decoded copy.
    assert (tmp_path / "args").read_text(encoding="utf-8").split()[-1] == str(source)


def test_jpeg2000_detection_ignores_non_dicom(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    assert wrapper._jpeg2000_files(tmp_path) == []
