"""Tests for scripts/git/check_public_hygiene.py using synthetic temp trees."""

from __future__ import annotations

import subprocess
from pathlib import Path

from scripts.git.check_public_hygiene import check_synthetic_fixture_bytes, check_tree

REPO_ROOT = Path(__file__).absolute().parents[1]


def test_public_mode_accepts_clean_tree_and_allowlisted_synthetic_tables(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Clean public core\n", encoding="utf-8")
    (tmp_path / "fixtures" / "synthetic").mkdir(parents=True)
    (tmp_path / "fixtures" / "synthetic" / "participants.tsv").write_text(
        "participant_id\nsub-SYN001\n", encoding="utf-8"
    )
    (tmp_path / "fixtures" / "synthetic" / "phantom.nii.gz").write_bytes(b"\x1f\x8bFAKE")
    (tmp_path / "fixtures" / "synthetic" / "slice.dcm").write_bytes(b"DICM")
    assert check_tree(tmp_path, mode="public", tracked_only=False) == []


def test_public_mode_rejects_personal_paths_cohort_ids_private_names_and_secrets(tmp_path: Path) -> None:
    (tmp_path / ".dvc").mkdir()
    (tmp_path / ".dvc" / "config.local").write_text("[core]\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text(
        "stored at /home/" + "alice/project with " + "p" + "hd-workspace and " + "002" + "_S_1234 on node.example.invalid\n",
        encoding="utf-8",
    )
    (tmp_path / "private_terms.md").write_text(
        "title: " + "P" + "hD study\n"
        "cohort: " + "E" + "-DLB\n",
        encoding="utf-8",
    )
    (tmp_path / "private_cache.txt").write_text(
        "cache: .cache/" + "p" + "hdw-file-sha256\n",
        encoding="utf-8",
    )
    (tmp_path / "products").mkdir()
    (tmp_path / "products" / "files.tsv").write_text("path\n", encoding="utf-8")
    (tmp_path / "products" / "table.tsv.gz").write_bytes(b"fake-gz")
    (tmp_path / "products" / "sheet.ods").write_bytes(b"fake-ods")
    (tmp_path / "products" / "_archive_map.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "leak.txt").write_text(
        "aws_secret_access" + "_key = SYNTHETICFAKEKEY1234567890\n", encoding="utf-8"
    )
    extra_cfg = tmp_path / "extra_patterns.yaml"
    extra_cfg.write_text(
        "patterns:\n  - label: custom domain\n    regex: 'example\\.invalid'\n",
        encoding="utf-8",
    )

    findings = check_tree(
        tmp_path, mode="public", tracked_only=False, extra_patterns_file=extra_cfg
    )
    joined = "\n".join(findings)
    assert ".dvc/config.local: forbidden secret/local config file" in joined
    assert "products/files.tsv: disallowed tabular file in public tree" in joined
    assert "products/table.tsv.gz: disallowed tabular file in public tree" in joined
    assert "products/sheet.ods: disallowed tabular file in public tree" in joined
    assert "products/_archive_map.json: disallowed source manifest in public tree" in joined
    assert "leak.txt:1: hardcoded secret access key" in joined
    assert "notes.md:1: personal home path" in joined
    assert "notes.md:1: private workspace name" in joined
    assert "notes.md:1: real-looking cohort ID" in joined
    assert "notes.md:1: custom domain" in joined
    assert "private_terms.md:1: private workspace name" in joined
    assert "private_terms.md:2: restricted cohort reference" in joined
    assert "private_cache.txt:1: private workspace name" in joined


def test_public_untracked_mode_flags_data_dirs_and_imaging_archives_without_reading(
    tmp_path: Path,
) -> None:
    (tmp_path / "bids-compressed" / "demo").mkdir(parents=True)
    (tmp_path / "bids-compressed" / "demo" / "sub-FAKE01.json").write_text("ok\n", encoding="utf-8")
    (tmp_path / "clinical" / "demo").mkdir(parents=True)
    (tmp_path / "clinical" / "demo" / "table.tsv").write_text("id\n", encoding="utf-8")
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports" / "scan.nii.gz").write_bytes(b"fake-nifti")
    (tmp_path / "exports" / "archive.tar.zst").write_bytes(b"fake-zst")

    findings = check_tree(tmp_path, mode="public", tracked_only=False)
    joined = "\n".join(findings)
    assert "bids-compressed/: disallowed data or scratch directory in public tree" in joined
    assert "clinical/: disallowed data or scratch directory in public tree" in joined
    assert "sub-FAKE01" not in joined
    assert "exports/scan.nii.gz: disallowed imaging or archive file in public tree" in joined
    assert "exports/archive.tar.zst: disallowed imaging or archive file in public tree" in joined


def test_tracked_only_default_ignores_untracked_dvc_config_local(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "README.md").write_text("# Private\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=tmp_path, check=True)
    (tmp_path / ".dvc").mkdir()
    (tmp_path / ".dvc" / "config.local").write_text("[core]\n", encoding="utf-8")
    assert check_tree(tmp_path, mode="private") == []


def test_synthetic_fixtures_enforce_subject_id_pattern_and_size_cap(tmp_path: Path) -> None:
    bad_sub = tmp_path / "fixtures" / "synthetic" / "demo" / "sub-REAL01" / "T1w.nii.gz"
    bad_sub.parent.mkdir(parents=True)
    bad_sub.write_bytes(b"tiny")

    oversized = tmp_path / "fixtures" / "synthetic" / "demo" / "sub-SYN001" / "huge.nii.gz"
    oversized.parent.mkdir(parents=True)
    oversized.write_bytes(b"\x00" * (1_048_576 + 1))

    bad_table = tmp_path / "fixtures" / "synthetic" / "demo" / "participants.tsv"
    bad_table.write_text("participant_id\n" + "HCA" + "1234567\n", encoding="utf-8")

    findings = check_tree(tmp_path, mode="public", tracked_only=False)
    joined = "\n".join(findings)
    assert "sub-REAL01/T1w.nii.gz: non-synthetic subject ID in fixtures/synthetic" in joined
    assert "huge.nii.gz: synthetic fixture exceeds 1048576 byte limit" in joined
    assert "participants.tsv: 1 non-synthetic participant ID cell(s) in fixtures/synthetic" in joined


def test_repo_synthetic_fixtures_all_pass_synthetic_content_guard() -> None:
    synth_root = REPO_ROOT / "fixtures" / "synthetic"
    assert synth_root.is_dir()
    files = sorted(p for p in synth_root.rglob("*") if p.is_file())
    assert files
    findings: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        findings.extend(check_synthetic_fixture_bytes(rel, path.read_bytes()))
    assert findings == []
