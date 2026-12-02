from __future__ import annotations

from pathlib import Path

from flowline.datasets.dvc.sync_archived_bids_metadata import sync_archived_bids_metadata


def test_derives_participants_from_accumulated_archives(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    output = tmp_path / "archives"
    staging.mkdir()
    output.mkdir()
    (staging / "dataset_description.json").write_text('{"Name":"HC"}\n', encoding="utf-8")
    (staging / "participants.tsv").write_text("participant_id\nsub-HCA0000002\n", encoding="utf-8")
    (output / "sub-HCA0000002.tar.zst").write_bytes(b"two")
    (output / "sub-HCA0000001.tar.zst").write_bytes(b"one")

    assert sync_archived_bids_metadata(staging, output) == 2
    assert (output / "dataset_description.json").read_text(encoding="utf-8") == '{"Name":"HC"}\n'
    assert (output / "participants.tsv").read_text(encoding="utf-8") == (
        "participant_id\tsource_dataset\nsub-HCA0000001\thc\nsub-HCA0000002\thc\n"
    )
