from __future__ import annotations

import json
import subprocess
from pathlib import Path

from dicom2bids_utils.bids_validation import run_bids_validator


def test_bids_validator_uses_frozen_dependency_lock(monkeypatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def _run(command, **_kwargs):
        calls.append(command)
        if command[1:] == ["--version"]:
            return subprocess.CompletedProcess(command, 0, stdout="deno 2.9.0\n", stderr="")
        return subprocess.CompletedProcess(
            command,
            16,
            stdout=json.dumps({"issues": {"issues": []}, "summary": {}}),
            stderr="",
        )

    monkeypatch.setattr("dicom2bids_utils.bids_validation.shutil.which", lambda _: "/deno")
    monkeypatch.setattr("dicom2bids_utils.bids_validation.subprocess.run", _run)
    bids = tmp_path / "bids"
    bids.mkdir()
    report = tmp_path / "report.json"

    assert run_bids_validator(bids, report) == 16

    validator_command = calls[1]
    assert "--frozen" in validator_command
    assert "--lock" in validator_command
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["outcome"] == "invalid_dataset"
    assert len(result["validator_lock_sha256"]) == 64


def test_bids_validator_distinguishes_execution_failure(monkeypatch, tmp_path: Path) -> None:
    def _run(command, **_kwargs):
        if command[1:] == ["--version"]:
            return subprocess.CompletedProcess(command, 0, stdout="deno 2.9.0\n", stderr="")
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="network failure")

    monkeypatch.setattr("dicom2bids_utils.bids_validation.shutil.which", lambda _: "/deno")
    monkeypatch.setattr("dicom2bids_utils.bids_validation.subprocess.run", _run)
    bids = tmp_path / "bids"
    bids.mkdir()
    report = tmp_path / "report.json"

    assert run_bids_validator(bids, report) == 1
    assert json.loads(report.read_text(encoding="utf-8"))["outcome"] == (
        "validator_execution_error"
    )
