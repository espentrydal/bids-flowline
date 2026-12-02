"""Find repository DVC definitions without walking ignored data trees."""

from __future__ import annotations

import subprocess
from pathlib import Path


def repository_dvc_files(root: Path) -> list[Path]:
    """Include tracked definitions and new, non-ignored definitions.

    Git's index retains tracked metadata inside ignored data directories.
    Its untracked-file discovery respects ignore rules and prunes payload trees.
    Ignored, untracked files are not repository definitions.
    """
    result = subprocess.run(
        [
            "git", "ls-files", "--cached", "--others", "--exclude-standard", "-z",
            "--", "*.dvc", "**/dvc.yaml", "dvc.yaml",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [
        path
        for name in sorted(set(result.stdout.split("\0")) - {""})
        if not {".git", ".pixi", ".dvc"}.intersection(Path(name).parts)
        if (path := root / name).is_file()
    ]
