"""DVC metadata discovery inspects tracked definitions without walking payload trees."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from flowline.datasets.dvc.metadata_files import repository_dvc_files


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "datasets"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root


def _write(root: Path, name: str, content: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_metadata_discovery_preserves_definitions_without_recursive_walk(
    repository: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracked = _write(repository, "clinical/demo/pinned.dvc", "outs: []\n")
    deleted = _write(repository, "deleted.dvc", "outs: []\n")
    subprocess.run(
        ["git", "add", "--", "clinical/demo/pinned.dvc", "deleted.dvc"],
        cwd=repository, check=True,
    )
    deleted.unlink()
    _write(repository, ".gitignore", "clinical/\nworkdir/\n.pixi/\n")
    _write(repository, "workdir/extracted/payload/dvc.yaml", "not a definition\n")
    _write(repository, ".pixi/environment/hidden.dvc", "outs: []\n")
    root_stage = _write(repository, "dvc.yaml", "stages: {}\n")
    draft = _write(repository, "pipeline-drafts/new/dvc.yaml", "stages: {}\n")
    new_pointer = _write(repository, "raw-compressed/new data\nset.dvc", "outs: []\n")
    archived = _write(repository, "archive/old.dvc", "outs: []\n")

    def forbid_walk(*args: object, **kwargs: object) -> None:
        pytest.fail("metadata discovery must not recursively walk payload trees")

    monkeypatch.setattr(Path, "rglob", forbid_walk)
    expected = {tracked, root_stage, draft, new_pointer, archived}
    assert set(repository_dvc_files(repository)) == expected


def test_metadata_discovery_fails_closed_outside_git(repository: Path) -> None:
    outside = repository.parent / "not-a-repository"
    outside.mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        repository_dvc_files(outside)
