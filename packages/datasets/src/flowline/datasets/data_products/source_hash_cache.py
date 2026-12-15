"""Per-archive SHA-256 table for metadata planners, with a local stat-keyed cache.

Writes ``archive<TAB>sha256`` rows, the format ``read_source_hashes`` reads.
An archive is hashed again only when its size, mtime, ctime or inode changed
since the cached entry, so a successor delivery hashes only new or replaced
ZIPs. Each finished archive is checkpointed before the next archive starts;
interrupted runs retain completed hashes. ``--rehash-all`` ignores the cache
and verifies every archive.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from .validate_release import ContractError

CACHE_VERSION = 1
SHA = re.compile(r"[0-9a-f]{64}\Z")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _is_archive_basename(name: str) -> bool:
    """A single archive file name: no separators, control characters or edge blanks."""
    return (
        name.endswith(".zip")
        and name not in {".", ".."}
        and name == name.strip()
        and not CONTROL.search(name)
        and "/" not in name
        and "\\" not in name
    )


def read_source_hashes(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["archive", "sha256"]:
            raise ContractError("source hashes need columns archive and sha256")
        hashes: dict[str, str] = {}
        for row in reader:
            if not _is_archive_basename(row["archive"]) or not SHA.fullmatch(row["sha256"]):
                raise ContractError("invalid source hash row")
            if hashes.setdefault(row["archive"], row["sha256"]) != row["sha256"]:
                raise ContractError(f"conflicting source hashes: {row['archive']}")
    return hashes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stamp(stat: os.stat_result) -> list[int]:
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_cache(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    if payload.get("version") != CACHE_VERSION or not isinstance(payload.get("entries"), dict):
        return {}
    return payload["entries"]


def build(
    raw: Path, cache_path: Path, *, rehash_all: bool = False
) -> tuple[dict[str, str], int, int]:
    """Return ``{archive basename: sha256}``, archives hashed and archives reused."""
    cached = {} if rehash_all else load_cache(cache_path)
    progress = dict(cached)
    entries: dict[str, dict] = {}
    by_name: dict[str, str] = {}
    hashed = reused = 0
    for path in sorted(raw.rglob("*.zip")):
        if not path.is_file():
            continue
        if not _is_archive_basename(path.name):
            raise ContractError(f"archive name cannot be represented in the table: {path}")
        relative = path.relative_to(raw).as_posix()
        stamp = _stamp(path.stat())
        entry = cached.get(relative)
        if (
            isinstance(entry, dict)
            and entry.get("stamp") == stamp
            and isinstance(entry.get("sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            sha = entry["sha256"]
            reused += 1
        else:
            sha = _sha256(path)
            hashed += 1
            if _stamp(path.stat()) != stamp:
                raise ContractError(f"archive changed while hashing: {path}")
        entries[relative] = {"stamp": stamp, "sha256": sha}
        if progress.get(relative) != entries[relative]:
            progress[relative] = entries[relative]
            _write_atomic(
                cache_path,
                json.dumps({"version": CACHE_VERSION, "entries": progress}, indent=1) + "\n",
            )
        if by_name.setdefault(path.name, sha) != sha:
            raise ContractError(f"two archives named {path.name!r} differ")
    _write_atomic(
        cache_path, json.dumps({"version": CACHE_VERSION, "entries": entries}, indent=1) + "\n"
    )
    return by_name, hashed, reused


def write_table(path: Path, hashes: dict[str, str]) -> None:
    lines = ["archive\tsha256", *(f"{name}\t{hashes[name]}" for name in sorted(hashes))]
    _write_atomic(path, "\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--raw", required=True, type=Path, help="raw archive tree, searched recursively"
    )
    parser.add_argument("--output", required=True, type=Path, help="archive/sha256 TSV")
    parser.add_argument(
        "--cache", type=Path, help="local cache (default: <output>.cache.json)"
    )
    parser.add_argument(
        "--rehash-all",
        action="store_true",
        help="ignore the cache and hash every archive",
    )
    args = parser.parse_args(argv)
    cache = args.cache or args.output.with_name(args.output.name + ".cache.json")
    hashes, hashed, reused = build(args.raw, cache, rehash_all=args.rehash_all)
    if not hashes:
        raise ContractError(f"no archives under {args.raw}; an empty table is not coverage")
    write_table(args.output, hashes)
    print(
        f"{len(hashes)} archives: {hashed} hashed, {reused} reused from cache",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
