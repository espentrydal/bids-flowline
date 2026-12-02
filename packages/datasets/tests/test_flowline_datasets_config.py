"""Unit tests for flowline.datasets config, scaffolder, DVC lint, and preflight compatibility."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from flowline.datasets import stage
from flowline.datasets.config import load_dataset_config, validate_dataset_config
from flowline.datasets.scaffolder import PLACEHOLDER_METHOD_REV, scaffold_dataset
from flowline.datasets.scaffolder import main as scaffolder_main
from flowline.datasets.stage import main as stage_main
from flowline.datasets import release_materialization as storage
from tests import test_dvc_lint_core as core_lint

REPO_ROOT = Path(__file__).absolute().parents[3]
REAL_REV = "2eaa8be2b49d353ed19d4172514689a99c5430c0"


def _base_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset_id": "demo-mri",
        "adapter": "dicom2bids.heuristics.synthetic_mri:HEURISTIC",
        "raw_root": "raw/demo-mri",
        "modalities": ["T1w", "DWI"],
        "data_class": "public_sync",
        "push": True,
        "remote": "minio-demo",
        "source_profile": "demo-mri-to-bids-v1",
        "bids_validation_mode": "strict",
        "adapter_options": {"nested": {"flag": True}, "items": [1, 2]},
    }
    payload.update(overrides)
    return payload


def test_validate_dataset_config_freezes_nested_options_and_infers_modality() -> None:
    cfg = validate_dataset_config(_base_payload())
    assert cfg.dataset_id == "demo-mri"
    assert cfg.release_modality == "multimodal"
    assert cfg.push is True
    assert cfg.remote == "minio-demo"
    with pytest.raises(TypeError):
        cfg.adapter_options["nested"]["flag"] = False  # type: ignore[index]
    assert isinstance(cfg.adapter_options["items"], tuple)

    t1_only = validate_dataset_config(_base_payload(modalities=["T1w"]))
    assert t1_only.release_modality == "t1"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"dataset_id": "Bad_Name"}, "dataset_id"),
        ({"clinical_dirr": "clinical/typo"}, "unknown dataset config key"),
        ({"raw_root": "/abs/path"}, "raw_root"),
        ({"raw_root": "../escape"}, "raw_root"),
        ({"data_class": "local_only", "push": True, "remote": None}, "cannot declare push"),
        ({"data_class": "local_only", "push": False, "remote": "minio-x"}, "must not declare a remote"),
        ({"data_class": "public_sync", "push": True, "remote": None}, "must declare remote"),
        ({"remote": 123}, "remote must be a non-empty string"),
        ({"bids_validation_mode": "lenient"}, "bids_validation_mode"),
        ({"modalities": []}, "modalities"),
        ({"modalities": ["T1w", "t1w"]}, "duplicates"),
        ({"streaming": {"compress_jobs": 2}}, "unknown streaming config key"),
        ({"streaming": {"max_failures": -1}}, "max_failures"),
    ],
)
def test_validate_dataset_config_rejects_invalid_inputs(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        validate_dataset_config(_base_payload(**overrides))


def test_stage_check_config_cli_and_adapter_resolution(tmp_path: Path) -> None:
    cfg_path = tmp_path / "demo.yaml"
    cfg_path.write_text(yaml.safe_dump(_base_payload()), encoding="utf-8")
    assert stage_main(["check-config", "--config", str(cfg_path)]) == 0
    assert stage_main(["check-config", "--check-adapter", "--config", str(cfg_path)]) == 0

    missing_adapter = tmp_path / "missing.yaml"
    missing_adapter.write_text(
        yaml.safe_dump(_base_payload(adapter="no_such_adapter_xyz")), encoding="utf-8"
    )
    assert stage_main(["check-config", "--check-adapter", "--config", str(missing_adapter)]) == 1

    bad = tmp_path / "bad.yaml"
    bad.write_text("dataset_id: INVALID\n", encoding="utf-8")
    assert stage_main(["check-config", "--config", str(bad)]) == 2


def test_scaffolder_renders_lint_clean_public_local_and_clinical_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    # 1. Public sync with clinical + adapter + custom clinical_dir.
    written = scaffold_dataset(
        repo_root=tmp_path,
        dataset_id="oasis-mri",
        modalities=["T1w", "DWI"],
        data_class="public_sync",
        remote="minio-oasis",
        clinical_dir="clinical/oasis-custom",
        with_clinical=True,
        with_adapter=True,
    )
    assert len(written) == 7
    assert (tmp_path / "scripts/clinical/build_oasis_mri_clinical.py").is_file()

    cfg = load_dataset_config(tmp_path / "params/datasets/oasis-mri.yaml")
    assert cfg.push is True and cfg.remote == "minio-oasis"
    assert cfg.clinical_dir == "clinical/oasis-custom"

    conv_text = (tmp_path / "pipelines/dicom2bids-oasis-mri/dvc.yaml").read_text(encoding="utf-8")
    assert "ionice" not in conv_text
    assert "- clinical/oasis-custom" in conv_text
    assert "- params/pixi-lock/dicom2bids-linux-64.json" in conv_text

    clin_text = (tmp_path / "pipelines/publish-oasis-mri-clinical-r1/dvc.yaml").read_text(encoding="utf-8")
    assert "- clinical/oasis-custom" in clin_text
    assert "- scripts/clinical/build_oasis_mri_clinical.py" in clin_text

    pub_text = (tmp_path / "pipelines/publish-oasis-mri-r1/dvc.yaml").read_text(encoding="utf-8")
    assert PLACEHOLDER_METHOD_REV in pub_text
    assert "0000000000000000000000000000000000000000" not in pub_text

    # 2. Local-only dataset with explicit real method_git_rev.
    scaffold_dataset(
        repo_root=tmp_path,
        dataset_id="local-mri",
        modalities=["T1w"],
        data_class="local_only",
        method_git_rev=REAL_REV,
        with_clinical=True,
    )

    # 3. Verify ALL core DVC lint invariants against the scaffolded tree directly (M6).
    monkeypatch.setattr(core_lint, "REPO_ROOT", tmp_path)
    core_lint.test_active_dataset_stages_are_rooted_and_do_not_train()
    core_lint.test_unfrozen_code_stages_track_their_pixi_environment()
    core_lint.test_validation_gates_short_circuit()
    core_lint.test_published_releases_have_explicit_cache_and_push_policy()
    core_lint.test_generated_manifest_release_stages_enforce_policy_and_paths()
    core_lint.test_outputs_follow_the_scratch_or_deliverable_shape()
    core_lint.test_packaged_stage_runners_declare_code_deps_and_match_descriptor_push_policy()
    core_lint.test_no_stage_deletes_its_own_persist_output()

    # 4. Reject all-zero placeholder method_git_rev (M5).
    with pytest.raises(ValueError, match="not all zeros"):
        scaffold_dataset(
            repo_root=tmp_path,
            dataset_id="bad-rev",
            modalities=["T1w"],
            data_class="local_only",
            method_git_rev="0" * 40,
            )

    # 5. Local-only dry-run succeeds without writing files; local_only + --remote fails with 2.
    rc = scaffolder_main(
        [
            "--id",
            "dry-study",
            "--modalities",
            "T1w",
            "--data-class",
            "local_only",
            "--repo-root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not (tmp_path / "params/datasets/dry-study.yaml").exists()

    rc_bad = scaffolder_main(
        [
            "--id",
            "dry-study",
            "--modalities",
            "T1w",
            "--data-class",
            "local_only",
            "--remote",
            "minio-bad",
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc_bad == 2

    # 6. L3: external adapter_dir and sibling helper package are declared under stream deps.
    (tmp_path / "packages/dicom2bids/src/custom_mri_dicom2bids").mkdir(parents=True)
    scaffold_dataset(
        repo_root=tmp_path,
        dataset_id="custom-mri",
        modalities=["T1w"],
        data_class="local_only",
        with_adapter=True,
        adapter_dir=Path("plugins/custom_adapters"),
    )
    custom_dvc = yaml.safe_load(
        (tmp_path / "pipelines/dicom2bids-custom-mri/dvc.yaml").read_text(encoding="utf-8")
    )
    stream_deps = custom_dvc["stages"]["stream-custom-mri"]["deps"]
    assert "plugins/custom_adapters/custom_mri.py" in stream_deps
    assert "packages/dicom2bids/src/custom_mri_dicom2bids" in stream_deps


def test_prepare_release_rejects_all_zero_method_git_rev(tmp_path: Path) -> None:
    cfg = validate_dataset_config(_base_payload(data_class="local_only", push=False, remote=None))
    with pytest.raises(ValueError, match="all-zero placeholder"):
        stage.run_prepare_release(
            cfg,
            repo_root=tmp_path,
            release_id="demo-mri-r1",
            data_class="local_only",
            method_git_rev="0" * 40,
            pipeline_lock="pipelines/dicom2bids-demo-mri/dvc.lock",
            output_dir=tmp_path / "output/release-inputs/demo-mri-r1",
        )


def test_flowline_datasets_release_materialization_imports_outside_repo_cwd() -> None:
    """M7 regression: importing flowline.datasets.release_materialization works from /tmp."""
    result = subprocess.run(
        [sys.executable, "-c", "import flowline.datasets.release_materialization as m; assert callable(m.launch)"],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_repro_safe_launch_recognizes_packaged_preflight_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = tmp_path / "pipelines/publish-demo-r1/dvc.yaml"
    pipeline.parent.mkdir(parents=True)
    pipeline.write_text(
        yaml.safe_dump(
            {
                "stages": {
                    "preflight-demo-r1": {
                        "wdir": "../..",
                        "cmd": (
                            "pixi run --locked -e default python -m "
                            "flowline.datasets.release_materialization preflight "
                            "--template output/release-inputs/demo-r1/release-template.json "
                            "--source-root . "
                            "--file-list output/release-inputs/demo-r1/files.tsv "
                            "--output-dir output/releases/demo-r1 "
                            "--policy params/release-materialization.yaml "
                            "--marker workdir/release-preflight/demo-r1.ok"
                        ),
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    seen_preflight: list[dict[str, object]] = []
    seen_cmd: list[list[str]] = []

    def fake_preflight(**kwargs: object) -> dict[str, object]:
        seen_preflight.append(kwargs)
        return {"require_reflink": True, "reserve_bytes": 1024, "cache_dir": None}

    def fake_call(cmd: list[str], cwd: Path) -> int:
        seen_cmd.append(cmd)
        return 0

    monkeypatch.setattr(storage, "preflight", fake_preflight)
    monkeypatch.setattr(storage.subprocess, "call", fake_call)

    rc = storage.launch("pipelines/publish-demo-r1/dvc.yaml", ["--dry"], tmp_path)
    assert rc == 0
    assert len(seen_preflight) == 1
    assert "marker" not in seen_preflight[0]
    assert seen_cmd and "repro" in seen_cmd[0]
