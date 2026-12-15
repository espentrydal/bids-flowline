"""Hygiene guard preventing credential, personal-path, cohort-ID, data-directory, and tabular leaks.

Two modes:
- ``--mode public``: enforces strict public-core boundaries (no personal home
  paths, private workspace names, real cohort IDs, credentials/secrets, or
  non-allowlisted tabular/data files).
- ``--mode private``: enforces private-repo hygiene (no committed host-local
  DVC credentials, ``.env`` files, or embedded secret values).

By default, only Git-tracked files are inspected (``tracked_only=True``) so the
guard never walks gitignored real research data or host-local ``.dvc/config.local``.
Use ``--allow-untracked`` for non-Git export directories: ``--mode private`` skips
data and scratch directories, while ``--mode public`` flags their presence without
descending into or reading them.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

TABULAR_SUFFIXES = (
    ".csv",
    ".tsv",
    ".csv.gz",
    ".tsv.gz",
    ".csv.zst",
    ".tsv.zst",
    ".xlsx",
    ".xls",
    ".xlsm",
    ".ods",
    ".parquet",
    ".feather",
    ".sav",
    ".dta",
    ".pkl",
    ".npy",
)
FORBIDDEN_PUBLIC_DATA_SUFFIXES = (
    ".nii",
    ".nii.gz",
    ".dcm",
    ".zip",
    ".tar",
    ".tar.gz",
    ".tar.zst",
    ".tgz",
    ".tbz2",
    ".gz",
    ".zst",
)
FORBIDDEN_PUBLIC_BASENAMES = {"_archive_map.json"}
PUBLIC_ALLOWED_TABULAR_PATTERNS = (
    re.compile(r"^packages/datasets/src/flowline/datasets/contracts/(?:modalities|qc-(?:flags|grade-sources))\.tsv$"),
    re.compile(r"^fixtures/synthetic/.+\.(csv|tsv)$"),
)
PUBLIC_SYNTHETIC_FIXTURE_PATTERN = re.compile(r"^fixtures/synthetic/")
SYNTHETIC_SUBJECT_RE = re.compile(r"^sub-SYN\d+$")
SYNTHETIC_TABLE_ID_RE = re.compile(r"^(?:sub-)?SYN\d+$")
NON_SYNTHETIC_SUB_TOKEN_RE = re.compile(r"\bsub-(?!SYN\d+\b)[A-Za-z0-9]+\b")
REAL_COHORT_ID_RE = re.compile(
    r"\b(?:(?!HCA0000\d{3}\b)HCA\d{7}|(?!ADNI999S\d{4}\b)ADNI\d{3}S\d{4}|(?!999_S_\d{4}\b)\d{3}_S_\d{4}|AMP_\d+)\b",
    re.IGNORECASE,
)
# Clinica (MIT, ARAMIS Lab) public known-conversion-error list; see THIRD_PARTY_NOTICES.md.
COHORT_ID_EXEMPT_FILES = frozenset(
    {"packages/dicom2bids/src/adni_dicom2bids/metadata/known_errors.py"}
)
MAX_SYNTHETIC_FIXTURE_BYTES = 1_048_576
FORBIDDEN_TRACKED_FILES = (
    re.compile(r"(^|/)\.dvc/config\.local$"),
    re.compile(r"(^|/)\.env(\..+)?$"),
)
COMMON_UNTRACKED_SKIP_DIRS = {".git", ".pixi"}
DATA_AND_SCRATCH_DIRS = {
    "bids-compressed",
    "clinical",
    "derivatives-compressed-restore",
    "output",
    "raw",
    "raw-compressed",
    "workdir",
}
SECRET_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key header", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "hardcoded secret access key",
        re.compile(r"(?i)(?:aws_secret_access_key|secret_access_key)\s*[:=]\s*['\"]?[A-Za-z0-9/+=_-]{16,}"),
    ),
    ("GitHub personal access token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
)
PUBLIC_FORBIDDEN_CONTENT: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("personal home path", re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+/")),
    (
        "private workspace name",
        re.compile(r"\b[p]hd\b|\b[p]hd[-_][a-z0-9]+|\b[p]hdw(?:\b|[-_])", re.IGNORECASE),
    ),
    ("restricted cohort reference", re.compile(r"\b[e]-?dlb\b|\b[e]dlb[-_]", re.IGNORECASE)),
    ("real-looking cohort ID", REAL_COHORT_ID_RE),
)
BINARY_SKIP_SUFFIXES = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".gz",
    ".zst",
    ".zip",
    ".tar",
    ".tgz",
    ".tbz2",
    ".nii",
    ".dcm",
    ".woff",
    ".woff2",
    ".ttf",
    ".xlsx",
    ".xls",
    ".xlsm",
    ".ods",
    ".parquet",
    ".feather",
    ".sav",
    ".dta",
    ".pkl",
    ".npy",
)


def _iter_files(
    root: Path, *, mode: str, tracked_only: bool
) -> tuple[list[str], list[str]]:
    """Return ``(files, forbidden_public_dirs)`` relative to ``root``."""
    if tracked_only:
        output = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return sorted(name for name in output.split("\0") if name), []

    files: list[str] = []
    forbidden_dirs: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        rel_dir = Path(dirpath).relative_to(root)
        kept_dirs: list[str] = []
        for dirname in dirnames:
            if dirname in COMMON_UNTRACKED_SKIP_DIRS:
                continue
            if dirname in DATA_AND_SCRATCH_DIRS:
                rel_child = (rel_dir / dirname).as_posix() if rel_dir != Path(".") else dirname
                if mode == "public" and _is_synthetic_fixture(rel_child + "/"):
                    kept_dirs.append(dirname)
                    continue
                if mode == "public":
                    forbidden_dirs.append(rel_child)
                # Never descend into non-synthetic data/scratch dirs (avoids walking participant filenames).
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for filename in filenames:
            rel_file = (rel_dir / filename).as_posix() if rel_dir != Path(".") else filename
            files.append(rel_file)
    return sorted(files), sorted(forbidden_dirs)


def _is_allowed_public_tabular(rel_path: str) -> bool:
    return any(pattern.search(rel_path) for pattern in PUBLIC_ALLOWED_TABULAR_PATTERNS)


def _is_synthetic_fixture(rel_path: str) -> bool:
    return bool(PUBLIC_SYNTHETIC_FIXTURE_PATTERN.search(rel_path))


def _matches_tabular(lower_rel: str) -> bool:
    return lower_rel.endswith(TABULAR_SUFFIXES)


def _matches_forbidden_public_data_suffix(lower_rel: str) -> bool:
    return lower_rel.endswith(FORBIDDEN_PUBLIC_DATA_SUFFIXES)


def _load_extra_patterns(path: Path | None) -> tuple[tuple[str, re.Pattern[str]], ...]:
    if path is None:
        return ()
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get('patterns') if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        raise ValueError("extra patterns file must contain a top-level patterns list")
    loaded: list[tuple[str, re.Pattern[str]]] = []
    for entry in entries:
        label = str(entry['label'])
        regex = str(entry['regex'])
        flags = re.IGNORECASE if entry.get('ignore_case', True) else 0
        loaded.append((label, re.compile(regex, flags)))
    return tuple(loaded)


def check_synthetic_fixture_bytes(rel: str, data: bytes) -> list[str]:
    """Validate synthetic fixture path, size cap, UTF-8, IDs, and public hygiene."""
    findings: list[str] = []
    rel_parts = Path(rel).parts
    lower = rel.lower()

    bad_sub = []
    for part in rel_parts:
        token = re.split(r"[._]", part, maxsplit=1)[0]
        if part.startswith("sub-") and not SYNTHETIC_SUBJECT_RE.fullmatch(token):
            bad_sub.append(token)
        elif REAL_COHORT_ID_RE.search(part):
            bad_sub.append(token)
    if bad_sub:
        return [f"{rel}: non-synthetic subject ID in fixtures/synthetic"]

    if len(data) > MAX_SYNTHETIC_FIXTURE_BYTES:
        return [f"{rel}: synthetic fixture exceeds {MAX_SYNTHETIC_FIXTURE_BYTES} byte limit"]

    if lower.endswith((".tsv", ".csv")):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return [f"{rel}: non-UTF-8 tabular file in fixtures/synthetic"]
        delimiter = "\t" if lower.endswith(".tsv") else ","
        import io

        reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
        id_cols = {
            c
            for c in (reader.fieldnames or [])
            if c.strip().lower() in {"participant_id", "subject_id", "subject"}
        }
        bad_cells = 0
        for row in reader:
            for col, raw_val in row.items():
                val = (raw_val or "").strip()
                if not val:
                    continue
                if col in id_cols and not SYNTHETIC_TABLE_ID_RE.fullmatch(val):
                    bad_cells += 1
                elif NON_SYNTHETIC_SUB_TOKEN_RE.search(val) or REAL_COHORT_ID_RE.search(val):
                    bad_cells += 1
        if bad_cells:
            findings.append(
                f"{rel}: {bad_cells} non-synthetic participant ID cell(s) in fixtures/synthetic"
            )
            return findings
        for label, pattern in SECRET_CONTENT_PATTERNS + PUBLIC_FORBIDDEN_CONTENT:
            for line_no, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    findings.append(f"{rel}:{line_no}: {label}")
                    break
    return findings


def check_tree(
    root: Path,
    *,
    mode: str = "public",
    tracked_only: bool = True,
    extra_patterns_file: Path | None = None,
) -> list[str]:
    """Return human-readable violation messages for ``root``."""
    if mode not in {"public", "private"}:
        raise ValueError(f"unsupported mode: {mode!r}")

    findings: list[str] = []
    files, forbidden_dirs = _iter_files(root, mode=mode, tracked_only=tracked_only)
    for rel_dir in forbidden_dirs:
        findings.append(f"{rel_dir}/: disallowed data or scratch directory in public tree")

    for rel in files:
        for pattern in FORBIDDEN_TRACKED_FILES:
            if pattern.search(rel):
                findings.append(f"{rel}: forbidden secret/local config file")

        rel_parts = Path(rel).parts
        lower = rel.lower()
        basename = rel_parts[-1]
        is_tabular = _matches_tabular(lower)

        if mode == "public":
            in_synthetic = _is_synthetic_fixture(rel)
            if in_synthetic:
                full_syn = root / rel
                if full_syn.is_file():
                    syn_findings = check_synthetic_fixture_bytes(rel, full_syn.read_bytes())
                    if syn_findings:
                        findings.extend(syn_findings)
                        continue
            if any(part in DATA_AND_SCRATCH_DIRS for part in rel_parts[:-1]) and not in_synthetic:
                findings.append(f"{rel}: disallowed data or scratch directory in public tree")
                continue
            if basename in FORBIDDEN_PUBLIC_BASENAMES:
                findings.append(f"{rel}: disallowed source manifest in public tree")
                continue
            if is_tabular and not _is_allowed_public_tabular(rel):
                findings.append(f"{rel}: disallowed tabular file in public tree")
                continue
            if _matches_forbidden_public_data_suffix(lower) and not in_synthetic:
                findings.append(f"{rel}: disallowed imaging or archive file in public tree")
                continue
        elif is_tabular:
            # In private mode, never inspect tabular file contents (avoid reading research data).
            continue

        if lower.endswith(BINARY_SKIP_SUFFIXES):
            continue

        full_path = root / rel
        if not full_path.is_file():
            continue
        try:
            text = full_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        extra = _load_extra_patterns(extra_patterns_file) if mode == "public" else ()
        patterns = SECRET_CONTENT_PATTERNS + ((PUBLIC_FORBIDDEN_CONTENT + extra) if mode == "public" else ())
        for label, pattern in patterns:
            if label == "real-looking cohort ID" and rel in COHORT_ID_EXEMPT_FILES:
                continue
            for line_no, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    findings.append(f"{rel}:{line_no}: {label}")
                    break
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository or export root")
    parser.add_argument("--mode", choices=("public", "private"), default="public")
    parser.add_argument(
        "--extra-patterns-file",
        type=Path,
        default=None,
        help="Optional YAML file with extra site-specific {patterns: [{label, regex}]} checks",
    )
    parser.add_argument(
        "--allow-untracked",
        action="store_true",
        help=(
            "Scan untracked files in a non-Git export directory "
            "(private mode skips data/scratch dirs; public mode flags them without descending)"
        ),
    )
    args = parser.parse_args(argv)
    findings = check_tree(
        args.root,
        mode=args.mode,
        tracked_only=not args.allow_untracked,
        extra_patterns_file=args.extra_patterns_file,
    )
    for finding in findings:
        print(finding, file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
