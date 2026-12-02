"""Explicit clinical inputs shared by dataset loaders; no file discovery."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath


def load_sources(manifest: Path, root: Path) -> dict[str, Path]:
    """Read schema v1. Paths are relative to the dataset's clinical directory."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate key in clinical source manifest")
            result[key] = value
        return result
    data = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {"schema_version", "inputs"} or type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Invalid clinical source manifest schema")
    inputs = data["inputs"]
    if not isinstance(inputs, dict):
        raise ValueError("Clinical source manifest inputs must be an object")
    result = {}
    for role, relative in inputs.items():
        if not isinstance(role, str) or not role or not isinstance(relative, str):
            raise ValueError("Invalid clinical source role or path")
        path = PurePosixPath(relative)
        if not relative or path.is_absolute() or "\\" in relative or any(p in {"", ".", "..", "archive"} for p in relative.split("/")):
            raise ValueError("Clinical source path must stay in the active directory")
        current = root
        for part in path.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("Clinical source files must not escape through symlinks")
        if not current.is_file():
            raise ValueError("Selected clinical source file is missing")
        if current in result.values():
            raise ValueError("Duplicate clinical source path")
        result[role] = current
    return result


def source_manifest(root: Path, dataset: str) -> Path:
    """Repo manifests live outside DVC payloads; standalone inputs use sources.json."""
    repository_manifest = root.parent / "sources" / (dataset + ".json")
    return repository_manifest if repository_manifest.is_file() else root / "sources.json"
