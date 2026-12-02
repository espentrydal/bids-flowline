"""Verify flowline-datasets and dicom2bids work when built and installed as standalone wheels."""

from __future__ import annotations

import subprocess
import sys
import venv
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).absolute().parents[3]


def test_standalone_wheel_install_works_outside_repo_checkout(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    for pkg_dir in (REPO_ROOT / "packages/datasets", REPO_ROOT / "packages/dicom2bids"):
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                str(wheelhouse),
                str(pkg_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr

    env_dir = tmp_path / "isolated-venv"
    venv.EnvBuilder(with_pip=True, system_site_packages=True).create(env_dir)
    vpy = env_dir / "bin" / "python"

    wheels = sorted(wheelhouse.glob("*.whl"))
    assert len(wheels) == 2

    root_license = (REPO_ROOT / "LICENSE").read_bytes()
    root_notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_bytes()
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as zf:
            entries = {
                Path(name).name: zf.read(name)
                for name in zf.namelist()
                if ".dist-info/licenses/" in name
            }
        assert entries.get("LICENSE") == root_license, f"{wheel.name} missing LICENSE"
        if wheel.name.startswith("dicom2bids-"):
            assert entries.get("THIRD_PARTY_NOTICES.md") == root_notices, (
                f"{wheel.name} missing THIRD_PARTY_NOTICES.md"
            )

    inst = subprocess.run(
        [str(vpy), "-m", "pip", "install", "--no-deps", "--force-reinstall", *[str(w) for w in wheels]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert inst.returncode == 0, inst.stderr

    # Run from an empty /tmp directory with ZERO access to REPO_ROOT or scripts/
    empty_cwd = tmp_path / "empty-cwd"
    empty_cwd.mkdir()
    probe = (
        "from pathlib import Path; "
        "import flowline.datasets.stage as st; "
        "import flowline.datasets.release_materialization as rm; "
        "from flowline.datasets.scaffolder import scaffold_dataset; "
        "from flowline.datasets.data_products import validate_qc_table as vqc; "
        "from flowline.datasets.data_products import validate_acquisition_audit as vaa; "
        "from flowline.datasets.data_products import build_archived_bids_inputs as babi; "
        "from dicom2bids import heuristics; "
        "assert 'site-packages' in st.__file__; "
        "assert callable(rm.launch); "
        "assert vqc.DEFAULT_FLAG_REGISTRY.is_file(); "
        "assert vqc.DEFAULT_GRADE_SOURCES.is_file(); "
        "assert vaa.DEFAULT_SCHEMA.is_file(); "
        "assert babi.BUNDLED_ACQUISITION_AUDIT_SCHEMA.is_file(); "
        "assert babi.BUNDLED_ACQUISITION_AUDIT_VALIDATOR.is_file(); "
        "assert heuristics.get('synthetic-mri').name == 'synthetic-mri'; "
        f"out = scaffold_dataset(repo_root=Path({str(empty_cwd)!r}), dataset_id='demo-mri', "
        "modalities=['T1w'], data_class='local_only', dry_run=True); "
        "assert len(out) == 3; "
        "print('WHEEL_ISOLATION=PASS')"
    )
    run = subprocess.run(
        [str(vpy), "-c", probe],
        cwd=empty_cwd,
        env={"PATH": str(env_dir / "bin") + ":/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, f"stdout={run.stdout}\nstderr={run.stderr}"
    assert "WHEEL_ISOLATION=PASS" in run.stdout
