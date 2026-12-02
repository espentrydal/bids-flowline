"""Regression tests for scripts/sge/submit_stage.sh and scripts/dvc/run_logged.sh."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).absolute().parents[1]
SUBMIT_STAGE = REPO_ROOT / "scripts/sge/submit_stage.sh"
RUN_LOGGED = REPO_ROOT / "scripts/dvc/run_logged.sh"


def test_submit_stage_and_run_logged_do_not_use_ionice() -> None:
    for path in (SUBMIT_STAGE, RUN_LOGGED):
        code_lines = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        ]
        assert not any("ionice" in line for line in code_lines), path


def test_submit_stage_reads_nested_limits_max_cpus_and_respects_env_override(tmp_path: Path) -> None:
    (tmp_path / "params").mkdir()
    (tmp_path / "params/active_host.yaml").write_text(
        "flowline_backend: local\nlimits:\n  max_mem_gb: 24\n  max_cpus: 2\n",
        encoding="utf-8",
    )
    job = tmp_path / "job.sge"
    job.write_text("echo NSLOTS=$NSLOTS\n", encoding="utf-8")

    env = {k: v for k, v in os.environ.items() if k not in {"FLOWLINE_BACKEND", "MAX_CPUS", "FLOWLINE_ALLOCATED_CPUS"}}
    res = subprocess.run(
        ["bash", str(SUBMIT_STAGE), str(job)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NSLOTS=2" in res.stdout

    env_override = {**env, "MAX_CPUS": "1"}
    res_override = subprocess.run(
        ["bash", str(SUBMIT_STAGE), str(job)],
        cwd=tmp_path,
        env=env_override,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NSLOTS=1" in res_override.stdout


def test_submit_stage_rejects_non_integer_max_cpus(tmp_path: Path) -> None:
    (tmp_path / "params").mkdir()
    (tmp_path / "params/active_host.yaml").write_text(
        "flowline_backend: local\nlimits:\n  max_cpus: four\n",
        encoding="utf-8",
    )
    job = tmp_path / "job.sge"
    job.write_text("echo NSLOTS=$NSLOTS\n", encoding="utf-8")

    env = {k: v for k, v in os.environ.items() if k not in {"FLOWLINE_BACKEND", "MAX_CPUS", "FLOWLINE_ALLOCATED_CPUS"}}
    res = subprocess.run(
        ["bash", str(SUBMIT_STAGE), str(job)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert "invalid CPU count" in res.stderr
