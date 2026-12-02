"""Explicit clinical inputs: no wildcard, mtime, or archive selection."""
import json

import pytest

from adni_dicom2bids.metadata.csv_loader import CSVLoader
from dicom2bids_utils.clinical_sources import load_sources


def manifest(root, inputs):
    path = root / "sources.json"
    path.write_text(json.dumps({"schema_version": 1, "inputs": inputs}))
    return path


def test_adni_ignores_newer_unselected_csv(tmp_path):
    chosen = tmp_path / "DXSUM_approved.csv"
    chosen.write_text("PTID\nexample\n")
    (tmp_path / "DXSUM_newer.csv").write_text("PTID\nwrong\n")
    manifest(tmp_path, {"dxsum": chosen.name})
    loader = CSVLoader(tmp_path)
    assert loader._find_file("DXSUM*.csv") == chosen
    assert loader._find_file("PTDEMOG*.csv") is None


def test_missing_manifest_never_falls_back_to_glob(tmp_path):
    (tmp_path / "DXSUM.csv").write_text("example")
    with pytest.raises(FileNotFoundError):
        CSVLoader(tmp_path)._find_file("DXSUM*.csv")


@pytest.mark.parametrize("relative", ["../escape.csv", "/absolute.csv", "archive/old.csv", "a/../old.csv", "a\\old.csv"])
def test_paths_cannot_escape_or_select_archive(tmp_path, relative):
    with pytest.raises(ValueError):
        load_sources(manifest(tmp_path, {"clinical": relative}), tmp_path)


def test_duplicate_and_missing_sources_fail(tmp_path):
    (tmp_path / "table.csv").write_text("synthetic")
    with pytest.raises(ValueError, match="Duplicate clinical source path"):
        load_sources(manifest(tmp_path, {"first": "table.csv", "second": "table.csv"}), tmp_path)
    with pytest.raises(ValueError, match="missing"):
        load_sources(manifest(tmp_path, {"clinical": "missing.csv"}), tmp_path)
    path = tmp_path / "sources.json"
    path.write_text('{"schema_version":1,"inputs":{"x":"table.csv","x":"table.csv"}}')
    with pytest.raises(ValueError, match="Duplicate key"):
        load_sources(path, tmp_path)


def test_symlink_sources_fail(tmp_path):
    (tmp_path / "target.csv").write_text("synthetic")
    (tmp_path / "link.csv").symlink_to(tmp_path / "target.csv")
    with pytest.raises(ValueError, match="symlinks"):
        load_sources(manifest(tmp_path, {"clinical": "link.csv"}), tmp_path)
