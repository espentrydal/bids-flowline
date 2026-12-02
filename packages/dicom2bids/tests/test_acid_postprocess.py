from __future__ import annotations

from pathlib import Path
import subprocess

from acid_dicom2bids.postprocess import normalize_bids_sessions, validate_bids_dataset


def test_normalize_bids_sessions_renames_date_sessions(tmp_path: Path) -> None:
    bids_dir = tmp_path / "bids"
    old_session = bids_dir / "sub-ABC" / "ses-20200115" / "anat"
    old_session.mkdir(parents=True)
    old_file = old_session / "sub-ABC_ses-20200115_T1w.nii.gz"
    old_file.write_text("x")

    report = normalize_bids_sessions(bids_dir)

    new_file = bids_dir / "sub-ABC" / "ses-M000" / "anat" / "sub-ABC_ses-M000_T1w.nii.gz"
    assert new_file.exists()
    assert report["renamed_sessions"] == 1


def test_normalize_bids_sessions_merges_into_existing_target(tmp_path: Path) -> None:
    bids_dir = tmp_path / "bids"
    dwi_dir = bids_dir / "sub-ABC" / "ses-M000" / "dwi"
    dwi_dir.mkdir(parents=True)
    (dwi_dir / "sub-ABC_ses-M000_dwi.nii").write_text("dwi")

    date_dir = bids_dir / "sub-ABC" / "ses-20200115" / "anat"
    date_dir.mkdir(parents=True)
    (date_dir / "sub-ABC_ses-20200115_T1w.nii.gz").write_text("anat")

    normalize_bids_sessions(bids_dir)

    merged = bids_dir / "sub-ABC" / "ses-M000" / "anat" / "sub-ABC_ses-M000_T1w.nii.gz"
    assert merged.exists()
    assert (bids_dir / "sub-ABC" / "ses-M000" / "dwi" / "sub-ABC_ses-M000_dwi.nii").exists()


def test_validate_bids_dataset_uses_docker_image(monkeypatch, tmp_path: Path) -> None:
    bids_dir = tmp_path / "bids"
    bids_dir.mkdir(parents=True)
    report_path = tmp_path / "validator.json"
    called: dict[str, object] = {}

    def _fake_run(command, capture_output, text, check):
        called["command"] = command
        called["capture_output"] = capture_output
        called["text"] = text
        called["check"] = check
        return subprocess.CompletedProcess(command, 0, stdout='{"issues": {}}', stderr="")

    monkeypatch.setattr("acid_dicom2bids.postprocess.subprocess.run", _fake_run)
    monkeypatch.setattr("acid_dicom2bids.postprocess.shutil.which", lambda name: "/usr/bin/docker")

    ok = validate_bids_dataset(
        bids_dir,
        json_output=report_path,
        validator_image="bids/validator:latest",
        container_runtime="docker",
    )

    assert ok is True
    command = called["command"]
    assert isinstance(command, list)
    assert command[:4] == ["docker", "run", "--rm", "-v"]
    assert command[5] == "bids/validator:latest"
    assert command[6:8] == ["/data", "--json"]
    assert report_path.exists()


def test_validate_bids_dataset_uses_singularity_run(monkeypatch, tmp_path: Path) -> None:
    bids_dir = tmp_path / "bids"
    bids_dir.mkdir(parents=True)
    called: dict[str, object] = {}

    def _fake_run(command, capture_output, text, check):
        called["command"] = command
        return subprocess.CompletedProcess(command, 0, stdout='{"issues": {}}', stderr="")

    monkeypatch.setattr("acid_dicom2bids.postprocess.subprocess.run", _fake_run)
    monkeypatch.setattr(
        "acid_dicom2bids.postprocess.shutil.which",
        lambda name: "/usr/bin/singularity" if name == "singularity" else None,
    )

    ok = validate_bids_dataset(bids_dir, container_runtime="auto")

    assert ok is True
    command = called["command"]
    assert isinstance(command, list)
    assert command[0:2] == ["singularity", "run"]
    assert command[2:6] == ["--cleanenv", "--pwd", "/src", "-B"]
    assert str(command[6]).endswith(":/data:ro")
    assert command[7] == "docker://bids/validator:latest"
    assert command[8:10] == ["/data", "--json"]
