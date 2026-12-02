from __future__ import annotations

import json
from pathlib import Path

import pytest

from flowline.datasets.dvc import validate_archived_bids as archived


def _archive_set(tmp_path: Path) -> Path:
    root = tmp_path / "archives"
    root.mkdir()
    (root / "dataset_description.json").write_text('{"Name":"example"}\n', encoding="utf-8")
    (root / "participants.tsv").write_text("participant_id\nsub-001\n", encoding="utf-8")
    (root / "sub-001.tar.zst").write_bytes(b"archive")
    return root


def test_validates_each_archive_in_a_bounded_staging_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _archive_set(tmp_path)
    monkeypatch.setattr(
        archived, "_archive_members", lambda _: ["data/bids/sub-001/", "data/bids/sub-001/anat/x"]
    )
    monkeypatch.setattr(archived, "_extract_archive", lambda _, destination: (destination / "sub-001").mkdir())

    def fake_validator(bids_dir: Path, report_path: Path) -> int:
        assert (bids_dir / "dataset_description.json").is_file()
        assert (bids_dir / "participants.tsv").read_text(encoding="utf-8") == "participant_id\nsub-001\n"
        assert (bids_dir / "sub-001").is_dir()
        report_path.write_text('{"outcome":"valid","valid":true}', encoding="utf-8")
        return 0

    monkeypatch.setattr(archived, "run_bids_validator", fake_validator)
    report_path = tmp_path / "report.json"
    report = archived.validate_archived_bids(root, report_path, tmp_path / "work")

    assert report["valid"] is True
    assert report["archive_count"] == 1
    assert report["full_archive_set"] is True
    assert json.loads(report_path.read_text(encoding="utf-8"))["archives"][0]["subject_id"] == "sub-001"


def test_refuses_participant_archive_mismatch(tmp_path: Path) -> None:
    root = _archive_set(tmp_path)
    (root / "participants.tsv").write_text("participant_id\nsub-002\n", encoding="utf-8")

    with pytest.raises(archived.ArchiveValidationError, match="participants/archive mismatch"):
        archived.validate_archived_bids(root, tmp_path / "report.json", tmp_path / "work")


def test_reuses_matching_checkpoint_and_continues_to_next_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _archive_set(tmp_path)
    (root / "participants.tsv").write_text("participant_id\nsub-001\nsub-002\n", encoding="utf-8")
    (root / "sub-002.tar.zst").write_bytes(b"second")
    monkeypatch.setattr(
        archived,
        "_archive_members",
        lambda path: [f"data/bids/{path.name[: -len('.tar.zst')]}/"],
    )
    monkeypatch.setattr(
        archived,
        "_extract_archive",
        lambda path, destination: (destination / path.name[: -len(".tar.zst")]).mkdir(),
    )
    calls: list[str] = []

    def fake_validator(bids_dir: Path, report_path: Path) -> int:
        subject = next(bids_dir.glob("sub-*"))
        calls.append(subject.name)
        report_path.write_text('{"outcome":"valid","valid":true}', encoding="utf-8")
        return 0

    monkeypatch.setattr(archived, "run_bids_validator", fake_validator)
    checkpoints = tmp_path / "checkpoints"
    first = archived.validate_archived_bids(
        root, tmp_path / "first.json", tmp_path / "work", archive_limit=1, checkpoint_dir=checkpoints
    )
    second = archived.validate_archived_bids(
        root, tmp_path / "second.json", tmp_path / "work", archive_limit=1, checkpoint_dir=checkpoints
    )

    assert first["archive_count"] == 1
    assert second["archive_count"] == 2
    assert calls == ["sub-001", "sub-002"]


def test_checkpoint_binding_covers_method_runtime_and_archive_location(tmp_path, monkeypatch):
    root = _archive_set(tmp_path)
    archive = root / "sub-001.tar.zst"
    before = archived._checkpoint_fingerprint(archive, root)
    monkeypatch.setattr(archived.bids_validation, "BIDS_VALIDATOR_SPEC", "changed-validator")
    assert archived._checkpoint_fingerprint(archive, root) != before
    monkeypatch.setattr(archived, "_runtime_identity", lambda: "new-runtime")
    assert archived._checkpoint_fingerprint(archive, root) != before
    replacement = root / "replacement"
    replacement.write_bytes(archive.read_bytes())
    replacement.replace(archive)
    assert archived._checkpoint_fingerprint(archive, root) != before


@pytest.mark.parametrize("saved", [[], {"result": {}}, {"fingerprint": {}, "result": {"valid": False}}])
def test_invalid_or_failed_checkpoints_are_not_reused(tmp_path, saved):
    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps(saved))
    assert archived._read_checkpoint(path, {}) is None
