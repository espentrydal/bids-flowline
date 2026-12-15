"""Refuse CSV, TSV and Excel files in Git; they belong in DVC.

Tabular files can hold participant-level data, and Git history is pushed and
hard to purge. Files tracked before the guard are listed in
``config/git-tabular-legacy.txt`` until they move to DVC; that list may only
shrink. ``--staged`` checks the index (pre-commit); the default checks every
tracked file (CI).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SUFFIXES = (".csv", ".tsv", ".xlsx", ".xls")
SYNTHETIC_FIXTURE_PREFIX = "fixtures/synthetic/"
SYNTHETIC_TABULAR_SUFFIXES = (".csv", ".tsv")
PUBLIC_VOCABULARY_TABLES = frozenset(
    {
        "packages/datasets/src/flowline/datasets/contracts/modalities.tsv",
        "packages/datasets/src/flowline/datasets/contracts/qc-flags.tsv",
        "packages/datasets/src/flowline/datasets/contracts/qc-grade-sources.tsv",
    }
)
LEGACY = Path("config/git-tabular-legacy.txt")


def _is_exempt_synthetic_fixture(name: str) -> bool:
    return name.startswith(SYNTHETIC_FIXTURE_PREFIX) and name.lower().endswith(
        SYNTHETIC_TABULAR_SUFFIXES
    )


def tabular(names: list[str]) -> list[str]:
    return sorted(
        name
        for name in names
        if (
            name.lower().endswith(SUFFIXES)
            and not _is_exempt_synthetic_fixture(name)
            and name not in PUBLIC_VOCABULARY_TABLES
        )
    )


def _entries(text: str | None) -> set[str]:
    return {line for line in (text or "").splitlines() if line and not line.startswith("#")}


def legacy() -> set[str]:
    return _entries(LEGACY.read_text(encoding="utf-8") if LEGACY.is_file() else None)


def _git_show(spec: str) -> str | None:
    result = subprocess.run(["git", "show", spec], capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def git_names(*args: str) -> list[str]:
    output = subprocess.run(["git", *args, "-z"], capture_output=True, text=True, check=True).stdout
    return [name for name in output.split("\0") if name]


def _grown(allowed: set[str], baseline: str | None) -> list[str]:
    if baseline is None:
        return []
    return [f"legacy list may only shrink; entry not in {LEGACY} before: {name}"
            for name in sorted(allowed - _entries(baseline))]


def _git_show_bytes(spec: str) -> bytes | None:
    result = subprocess.run(["git", "show", spec], capture_output=True)
    return result.stdout if result.returncode == 0 else None


def _ensure_repo_on_sys_path() -> None:
    """Allow importing sibling ``scripts.git.*`` when invoked by file path."""
    repo_root = str(Path(__file__).absolute().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _synthetic_fixture_problems(names: list[str], *, staged: bool) -> list[str]:
    """Enforce synthetic-ID, size-cap, and hygiene bounds on exempt fixtures/synthetic/ tables."""
    _ensure_repo_on_sys_path()
    from scripts.git.check_public_hygiene import check_synthetic_fixture_bytes

    issues: list[str] = []
    for name in sorted(names):
        if not _is_exempt_synthetic_fixture(name):
            continue
        if staged:
            data = _git_show_bytes(f":{name}")
            if data is None:
                continue
        else:
            path = Path(name)
            if not path.is_file():
                continue
            data = path.read_bytes()
        issues.extend(check_synthetic_fixture_bytes(name, data))
    return issues


def problems(staged: bool) -> list[str]:
    if staged:
        # Check the list being committed, not an unstaged edit, against the list at HEAD.
        allowed = _entries(_git_show(f":{LEGACY}"))
        # Added, copied or renamed files: a legacy file may change or be deleted, never be created.
        names = git_names("diff", "--cached", "--name-only", "--diff-filter=ACR")
        new = [name for name in tabular(names) if name not in allowed]
        # Also validate modified synthetic fixtures (ACM) so bounds hold on edits too.
        syn_names = git_names("diff", "--cached", "--name-only", "--diff-filter=ACMR")
        return (
            [f"new tabular file staged for Git (track it with DVC): {name}" for name in new]
            + _grown(allowed, _git_show(f"HEAD:{LEGACY}"))
            + _synthetic_fixture_problems(syn_names, staged=True)
        )
    allowed = legacy()
    # The first committed list is the baseline; its content survives a history rewrite.
    first = subprocess.run(["git", "log", "--diff-filter=A", "--reverse", "--format=%H", "--", str(LEGACY)],
                           capture_output=True, text=True).stdout.split()
    all_tracked = git_names("ls-files")
    tracked = set(tabular(all_tracked))
    messages = _grown(allowed, _git_show(f"{first[0]}:{LEGACY}") if first else None)
    messages += [f"tabular file tracked by Git (track it with DVC): {name}" for name in sorted(tracked - allowed)]
    messages += [f"legacy entry no longer tracked; remove it from {LEGACY}: {name}"
                 for name in sorted(allowed - tracked)]
    messages += _synthetic_fixture_problems(all_tracked, staged=False)
    return messages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="check the staged index only")
    found = problems(parser.parse_args(argv).staged)
    for message in found:
        print(message, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
