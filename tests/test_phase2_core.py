"""Unit tests for Phase 2 core modules: v4 modalities, ASL/fMRI scanning,
compact evaluation output, ADNI list_subjects, release_delta, and job_runner.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from dicom2bids import heuristics
from dicom2bids.heuristics.base import RunOptions
from flowline.datasets.data_products.evaluate_dataset import compact_summary
from flowline.datasets.data_products.modalities import (
    load_modality_registry,
    preview_tags_for_modality,
    registered_modalities,
)
from flowline.datasets.data_products.release_delta import (
    materialize_release_delta,
    plan_release_delta,
)
from flowline.datasets.data_products.validate_release import ContractError
from flowline.datasets.data_products.validate_release_v4 import validate_release_any_version
from flowline.datasets.job_runner import (
    HardwareJobSpec,
    build_dispatch_command,
    load_job_spec,
    resolve_backend,
)
from flowline.datasets.stage import BIDS_SCAN_RE, _scan_modality


def test_modality_registry_and_asl_fmri_tags() -> None:
    registry = load_modality_registry()
    assert {"t1", "dwi", "pet", "asl", "fmri", "flair", "fmap", "multimodal", "clinical"} <= set(
        registry
    )
    assert "asl" in registered_modalities()
    assert "fmri" in registered_modalities()

    asl_tags = preview_tags_for_modality("asl")
    assert "LabelingDuration" in asl_tags
    assert "PostLabelingDelay" in asl_tags
    assert "ArterialSpinLabelingType" in asl_tags

    fmri_tags = preview_tags_for_modality("fmri")
    assert "RepetitionTime" in fmri_tags
    assert "SliceTiming" in fmri_tags
    assert "MultibandAccelerationFactor" in fmri_tags


def test_bids_scan_regex_and_modality_mapping_supports_asl_fmri_fmap_flair() -> None:
    cases = [
        ("data/bids/sub-SYN001/ses-M000/perf/sub-SYN001_ses-M000_asl.nii.gz", "asl", "asl"),
        ("data/bids/sub-SYN001/ses-M000/perf/sub-SYN001_ses-M000_m0scan.nii.gz", "asl", "m0scan"),
        (
            "data/bids/sub-SYN001/ses-M000/func/sub-SYN001_ses-M000_task-rest_bold.nii.gz",
            "fmri",
            "bold",
        ),
        ("data/bids/sub-SYN001/ses-M000/fmap/sub-SYN001_ses-M000_epi.nii.gz", "fmap", "epi"),
        ("data/bids/sub-SYN001/ses-M000/anat/sub-SYN001_ses-M000_FLAIR.nii.gz", "flair", "FLAIR"),
        ("data/bids/sub-SYN001/ses-M000/anat/sub-SYN001_ses-M000_T1w.nii.gz", "t1", "T1w"),
    ]
    for path_str, expected_mod, expected_suffix in cases:
        match = BIDS_SCAN_RE.match(path_str)
        assert match is not None, f"failed to match {path_str}"
        _, _, subdir, stem = match.groups()
        assert _scan_modality(subdir, stem) == (expected_mod, expected_suffix)


def _write_v4_release(release_dir: Path, modality: str) -> None:
    (release_dir / "data" / "bids").mkdir(parents=True)
    (release_dir / "metadata").mkdir(parents=True)
    archive = release_dir / "data" / "bids" / "sub-SYN001.tar.zst"
    archive.write_bytes(b"synthetic-archive-payload")
    assets = release_dir / "metadata" / "assets.tsv"
    assets.write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        f"data/bids/sub-SYN001.tar.zst\tsubject_archive\tsub-SYN001\tses-M000\tsyn-asl\t{modality}\tbids\n",
        encoding="utf-8",
    )
    inv_files = []
    for rel, role in (("data/bids/sub-SYN001.tar.zst", "data"), ("metadata/assets.tsv", "asset_index")):
        raw = (release_dir / rel).read_bytes()
        inv_files.append(
            {
                "path": rel,
                "role": role,
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    inv_bytes = (
        json.dumps(
            {"schema_version": 1, "release_id": "syn-asl-r1", "files": inv_files},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    (release_dir / "inventory.json").write_bytes(inv_bytes)
    release_doc = {
        "schema_version": 4,
        "release_id": "syn-asl-r1",
        "producer_repository": "datasets",
        "product_type": "bids",
        "method_git_rev": "a" * 40,
        "dvc_output_path": "output/releases/syn-asl-r1",
        "data_class": "public_sync",
        "push_allowed": True,
        "dataset_ids": ["syn-asl"],
        "upstream_products": [],
        "source_profiles": ["syn-asl-v1"],
        "restore_set_ids": [],
        "modality": modality,
        "representation": "bids",
        "qc_policy": {"policy_id": "qc-v1", "decision": "accepted", "evidence": []},
        "asset_index_schema_version": 4,
        "path_root": "data/bids",
        "inventory_sha256": hashlib.sha256(inv_bytes).hexdigest(),
        "subject_count": 1,
        "session_count": 1,
        "asset_count": 1,
    }
    (release_dir / "release.json").write_text(json.dumps(release_doc, indent=2), encoding="utf-8")


def test_validate_release_v4_accepts_asl_and_rejects_unregistered(tmp_path: Path) -> None:
    asl_rel = tmp_path / "syn-asl-r1"
    _write_v4_release(asl_rel, modality="asl")
    doc = validate_release_any_version(asl_rel)
    assert doc["schema_version"] == 4
    assert doc["modality"] == "asl"

    bad_rel = tmp_path / "syn-bad-r1"
    _write_v4_release(bad_rel, modality="unregistered_mod")
    with pytest.raises(ContractError, match="not registered"):
        validate_release_any_version(bad_rel)


def test_compact_summary_omits_high_cardinality_site_tables() -> None:
    full = {
        "schema_version": 1,
        "dataset_id": "syn-mri",
        "primary_stage": "post_conversion",
        "counts": {"post_included": 100},
        "by_modality_status": {"t1|included": 100},
        "by_scanner_source": {"bids_sidecar": 100},
        "small_cells_flagged": [{"table": "by_site_modality_diagnosis", "key": "001|t1|ad", "count": 1}],
        "pre_vs_post": {"transitions": {"selected_to_included": 100}},
        "clinical": {
            "subject_membership": {"both": 100, "clinical_only": 0, "image_only": 0},
            "usable_clinical_match": {"exact_session": 100},
            "by_modality_diagnosis": {"t1|ad": 50, "t1|cn": 50},
            "subjects_by_modality_diagnosis": {"t1|ad": 50, "t1|cn": 50},
            "by_modality_sex": {"t1|F": 50, "t1|M": 50},
            "age_summary_by_diagnosis": {"ad": {"n": 50, "mean": 75.0}},
            "by_site_modality_diagnosis": {"001|t1|ad": 1, "002|t1|ad": 49},
        },
    }
    compact = compact_summary(full)
    assert compact["small_cells_count"] == 1
    assert "small_cells_flagged" not in compact
    assert "by_site_modality_diagnosis" not in compact["clinical"]
    assert compact["clinical"]["site_cells_count"] == 2
    assert compact["pre_vs_post"]["transitions"] == {"selected_to_included": 100}


def test_adni_heuristic_list_subjects_from_zips_and_allowlist(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw-adni"
    raw_root.mkdir()
    with zipfile.ZipFile(raw_root / "batch1.zip", "w") as zf:
        zf.writestr("ADNI/SYN999_S_0001/MPRAGE/2024-01-01/I1/scan.dcm", b"dcm")
        zf.writestr("ADNI/SYN999_S_0002/MPRAGE/2024-01-01/I2/scan.dcm", b"dcm")
    (raw_root / "ADNI" / "SYN999_S_0003").mkdir(parents=True)

    adni = heuristics.get("adni")
    opts = RunOptions(
        raw_root=raw_root,
        bids_dir=tmp_path / "bids",
        modalities=("T1w",),
        overwrite=False,
        subjects_tsv=None,
        report_json=None,
    )
    assert adni.list_subjects(opts) == [
        "sub-ADNISYN999S0001",
        "sub-ADNISYN999S0002",
        "sub-ADNISYN999S0003",
    ]

    allow = tmp_path / "allow.tsv"
    allow.write_text("PTID\nSYN999_S_0002\n", encoding="utf-8")
    narrowed = RunOptions(
        raw_root=raw_root,
        bids_dir=tmp_path / "bids",
        modalities=("T1w",),
        overwrite=False,
        subjects_tsv=allow,
        report_json=None,
    )
    assert adni.list_subjects(narrowed) == ["sub-ADNISYN999S0002"]


def test_release_delta_reuses_unchanged_and_stages_updated(tmp_path: Path) -> None:
    prev_rel = tmp_path / "prev-r1"
    (prev_rel / "data" / "bids").mkdir(parents=True)
    sub1_bytes = b"sub1-v1"
    sub2_bytes = b"sub2-v1"
    sub3_bytes = b"sub3-v1"
    for name, payload in (
        ("sub-SYN001.tar.zst", sub1_bytes),
        ("sub-SYN002.tar.zst", sub2_bytes),
        ("sub-SYN003.tar.zst", sub3_bytes),
    ):
        (prev_rel / "data" / "bids" / name).write_bytes(payload)
    inv = {
        "schema_version": 1,
        "release_id": "syn-r1",
        "files": [
            {
                "path": f"data/bids/{name}",
                "role": "data",
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            for name, payload in (
                ("sub-SYN001.tar.zst", sub1_bytes),
                ("sub-SYN002.tar.zst", sub2_bytes),
                ("sub-SYN003.tar.zst", sub3_bytes),
            )
        ],
    }
    (prev_rel / "inventory.json").write_text(json.dumps(inv), encoding="utf-8")

    cur_bids = tmp_path / "bids-cur"
    cur_bids.mkdir()
    (cur_bids / "dataset_description.json").write_text('{"Name": "syn"}\n', encoding="utf-8")
    (cur_bids / "participants.tsv").write_text("participant_id\nsub-SYN001\n", encoding="utf-8")
    (cur_bids / "sub-SYN001.tar.zst").write_bytes(sub1_bytes)  # unchanged -> reused
    (cur_bids / "sub-SYN002.tar.zst").write_bytes(b"sub2-v2-changed")  # changed -> updated
    (cur_bids / "sub-SYN004.tar.zst").write_bytes(b"sub4-new")  # new -> added
    # sub-SYN003 absent -> removed

    plan = plan_release_delta(previous_release_dir=prev_rel, current_bids_dir=cur_bids)
    assert plan.reused == ("sub-SYN001.tar.zst",)
    assert plan.updated == ("sub-SYN002.tar.zst",)
    assert plan.added == ("sub-SYN004.tar.zst",)
    assert plan.removed == ("sub-SYN003.tar.zst",)

    staging = tmp_path / "staging"
    plan_json = tmp_path / "delta-plan.json"
    materialize_release_delta(
        previous_release_dir=prev_rel,
        current_bids_dir=cur_bids,
        staging_dir=staging,
        plan_json=plan_json,
    )
    assert (staging / "sub-SYN001.tar.zst").read_bytes() == sub1_bytes
    assert (staging / "sub-SYN002.tar.zst").read_bytes() == b"sub2-v2-changed"
    assert (staging / "sub-SYN004.tar.zst").read_bytes() == b"sub4-new"
    assert not (staging / "sub-SYN003.tar.zst").exists()
    assert (staging / "dataset_description.json").is_file()
    assert json.loads(plan_json.read_text(encoding="utf-8"))["counts"]["reused"] == 1


def test_job_runner_enforces_walltime_and_builds_local_or_qsub(tmp_path: Path) -> None:
    bad_spec = tmp_path / "bad.yaml"
    bad_spec.write_text("job_name: long\ncpus: 4\nmemory_gb: 16\nwalltime_hours: 48\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds policy limit"):
        load_job_spec(bad_spec)

    good_spec_file = tmp_path / "good.yaml"
    good_spec_file.write_text("job_name: adni-mri\ncpus: 4\nmemory_gb: 32\nwalltime_hours: 24\n", encoding="utf-8")
    spec = load_job_spec(good_spec_file)
    assert isinstance(spec, HardwareJobSpec)

    assert resolve_backend("auto", hostname="workstation", has_qsub=False) == "local"
    assert (
        resolve_backend(
            "auto",
            hostname="hpc-login",
            has_qsub=True,
            qsub_hosts=frozenset({"hpc-login"}),
        )
        == "qsub"
    )
    assert (
        resolve_backend(
            "auto",
            hostname="workstation",
            has_qsub=True,
            qsub_hosts=frozenset({"hpc-login"}),
        )
        == "local"
    )

    local_argv, local_env = build_dispatch_command(spec, ["python", "-m", "demo"], backend="local")
    assert local_argv[:3] == ["nice", "-n", "19"]
    assert "ionice" not in local_argv
    assert int(local_env["NSLOTS"]) >= 1

    qsub_argv, _ = build_dispatch_command(
        spec, ["python", "-m", "demo"], backend="qsub", log_path=tmp_path / "job.log"
    )
    assert qsub_argv[0] == "qsub"
    assert "h_rt=24:00:00" in qsub_argv
    assert "h_vmem=8G" in qsub_argv
