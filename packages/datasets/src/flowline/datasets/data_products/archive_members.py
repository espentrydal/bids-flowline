"""Build and check the v3 archive-member inventory without extracting payloads."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from flowline.datasets.data_products.validate_release import ContractError

COLUMNS = ("archive_path", "member_path", "size_bytes", "sha256")


def _member_path(name: str) -> str:
    parts = name.split("/")
    path = PurePosixPath(name)
    if not name or "\\" in name or path.is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise ContractError(f"unsafe archive member path: {name!r}")
    return name


def _read_archive(path: Path, relative: str) -> list[tuple[str, str, int, str]]:
    rows = []
    seen = set()
    process = None
    try:
        if path.name.endswith(".tar.zst"):
            process = subprocess.Popen(["zstd", "-dc", "--", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            assert process.stdout is not None
            stream = process.stdout
            mode = "r|"
        else:
            stream = path.open("rb")
            mode = "r|*"
        with stream, tarfile.open(fileobj=stream, mode=mode) as archive:
            for member in archive:
                name = _member_path(member.name.rstrip("/") if member.isdir() else member.name)
                if name in seen:
                    raise ContractError(f"duplicate archive member: {relative}:{name}")
                seen.add(name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ContractError(f"archive contains a link or special member: {relative}:{name}")
                digest = hashlib.sha256()
                size = 0
                source = archive.extractfile(member)
                if source is None:
                    raise ContractError(f"archive member cannot be read: {relative}:{name}")
                with source:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        size += len(chunk)
                if size != member.size:
                    raise ContractError(f"archive member size mismatch: {relative}:{name}")
                rows.append((relative, name, size, digest.hexdigest()))
        if process is not None and process.wait() != 0:
            raise ContractError(f"zstd failed for archive: {relative}")
    except (OSError, tarfile.TarError, EOFError) as error:
        raise ContractError(f"cannot read archive {relative}: {error}") from error
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
    return sorted(rows)


def write_archive_members(release_dir: Path, archive_paths: list[str]) -> None:
    path = release_dir / "metadata/archive-members.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.writer(file_obj, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        for relative in sorted(archive_paths):
            writer.writerows(_read_archive(release_dir / relative, relative))


def validate_archive_members(release_dir: Path, archive_paths: list[str], *, check_content: bool) -> None:
    path = release_dir / "metadata/archive-members.tsv"
    with path.open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        if reader.fieldnames != list(COLUMNS):
            raise ContractError("archive-member table has incorrect columns")
        actual = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ContractError("archive-member row has incorrect columns")
            relative = row["archive_path"]
            _member_path(relative)
            _member_path(row["member_path"])
            if relative not in archive_paths or not row["size_bytes"].isdigit() or len(row["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in row["sha256"]):
                raise ContractError("invalid archive-member row")
            actual.append((relative, row["member_path"], int(row["size_bytes"]), row["sha256"]))
    if {row[0] for row in actual} != set(archive_paths):
        raise ContractError("archive-member table lacks rows for an inventoried archive")
    if actual != sorted(set(actual)) or len({(row[0], row[1]) for row in actual}) != len(actual):
        raise ContractError("archive-member rows must be unique and sorted")
    if check_content:
        expected = [row for relative in sorted(archive_paths) for row in _read_archive(release_dir / relative, relative)]
        if actual != expected:
            raise ContractError("archive-member content differs from the archive")
