#!/usr/bin/env python3
"""Build an immutable, self-contained BIDS or derivative product release."""

from __future__ import annotations

import argparse
import csv
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from flowline.datasets.data_products.validate_release import (
    ASSET_INDEX_COLUMNS,
    CANDIDATE_KEYS,
    INVENTORY_ROLES,
    RELEASE_KEYS,
    ContractError,
    _validate_relative_path,
    validate_release,
)

COMPUTED_RELEASE_KEYS = {
    "inventory_sha256",
    "subject_count",
    "session_count",
    "asset_count",
}
TEMPLATE_KEYS = RELEASE_KEYS - COMPUTED_RELEASE_KEYS
FILE_LIST_COLUMNS = {"source_path", "path", "role"}


class _AtomicNoReplaceUnavailable(Exception):
    """The filesystem cannot perform Linux RENAME_NOREPLACE."""


def _load_object(path: Path, context: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ContractError(f"missing {context}: {path}") from error
    except json.JSONDecodeError as error:
        raise ContractError(f"invalid JSON in {context} {path}: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"{context} must contain a JSON object")
    return value


def _normalized_source_path(value: str, context: str) -> str:
    if not value or "\\" in value:
        raise ContractError(f"{context} must be a non-empty relative POSIX path")
    parts = value.split("/")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise ContractError(f"{context} must be a normalized source-root-relative path: {value!r}")
    return path.as_posix()


def _read_file_list(path: Path) -> list[dict[str, str]]:
    try:
        file_obj = path.open("r", encoding="utf-8", newline="")
    except FileNotFoundError as error:
        raise ContractError(f"file list does not exist: {path}") from error
    with file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        if reader.fieldnames is None or set(reader.fieldnames) != FILE_LIST_COLUMNS:
            raise ContractError(
                f"file list columns must be exactly {sorted(FILE_LIST_COLUMNS)}"
            )
        rows = list(reader)
    if not rows:
        raise ContractError("file list must contain at least one product file")
    normalized: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    for index, row in enumerate(rows, start=2):
        source_path = _normalized_source_path(row["source_path"], f"file-list:{index}:source_path")
        release_path = _validate_relative_path(
            row["path"],
            f"file-list:{index}:path",
            roots={"data", "metadata"},
        )
        role = row["role"]
        if role not in INVENTORY_ROLES - {"asset_index"}:
            raise ContractError(f"file-list:{index}:role is invalid: {role!r}")
        if release_path == "metadata/assets.tsv":
            raise ContractError("metadata/assets.tsv is supplied separately with --asset-index")
        if release_path.startswith("data/") and role != "data":
            raise ContractError(f"data file must use role 'data': {release_path}")
        if release_path in seen_paths:
            raise ContractError(f"duplicate release path in file list: {release_path}")
        seen_paths.add(release_path)
        normalized.append({"source_path": source_path, "path": release_path, "role": role})
    return sorted(normalized, key=lambda row: row["path"])


def _read_asset_counts(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        if reader.fieldnames is None:
            raise ContractError("asset index has no header")
        missing = sorted(ASSET_INDEX_COLUMNS - set(reader.fieldnames))
        if missing:
            raise ContractError(f"asset index is missing required columns: {missing}")
        rows = list(reader)
    if not rows:
        raise ContractError("asset index must contain at least one asset")
    subjects = {row["subject_id"] for row in rows if row["subject_id"]}
    sessions = {
        (row["subject_id"], row["session_id"])
        for row in rows
        if row["subject_id"] and row["session_id"]
    }
    return {
        "subject_count": len(subjects),
        "session_count": len(sessions),
        "asset_count": len(rows),
    }


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _reject_symlink_components(path: Path, context: str) -> None:
    for component in reversed((path, *path.parents)):
        if component.is_symlink():
            raise ContractError(f"{context} traverses a symlink: {component}")


def _copy_regular_file(source_root: Path, source_path: str, target: Path) -> None:
    source = source_root / source_path
    _reject_symlink_components(source, f"source product file {source_path!r}")
    if not source.is_file():
        raise ContractError(f"source product file is missing or not regular: {source_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _paths_overlap(source_root: Path, output_dir: Path) -> bool:
    if (
        source_root == output_dir
        or source_root in output_dir.parents
        or output_dir in source_root.parents
    ):
        return True

    source_stat = source_root.stat()
    source_identity = (source_stat.st_dev, source_stat.st_ino)
    for ancestor in (output_dir, *output_dir.parents):
        try:
            ancestor_stat = ancestor.stat()
        except FileNotFoundError:
            continue
        except OSError as error:
            raise ContractError(
                f"could not verify promotion path identity for {ancestor}: {error}"
            ) from error
        if (ancestor_stat.st_dev, ancestor_stat.st_ino) == source_identity:
            return True
    return False


def _rename_noreplace(source: Path, target: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        renameat2 = libc.renameat2
    except AttributeError as error:
        raise ContractError("atomic no-replace publication is unavailable") from error
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(target),
        1,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(error_number, os.strerror(error_number), target)
    if error_number in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
        raise _AtomicNoReplaceUnavailable
    raise OSError(error_number, os.strerror(error_number), target)


@contextmanager
def _publication_lock(output_dir: Path) -> Iterator[None]:
    lock_dir = output_dir.parent / ".publication-locks"
    lock_dir.mkdir(exist_ok=True)
    lock_path = lock_dir / f"{output_dir.name}.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as error:
            raise ContractError(
                f"another builder is publishing release {output_dir.name!r}"
            ) from error
        yield
    finally:
        try:
            if locked:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


@contextmanager
def _nfs_publication_claim(
    output_dir: Path,
    staging_identity: tuple[int, int],
    expected_release: dict[str, Any],
) -> Iterator[Path]:
    """Claim an NFS publication name across hosts using atomic O_EXCL.

    The claim is removed only after the caller returns normally. A crash or an
    ambiguous/invalid publication deliberately leaves it behind for explicit
    operator reconciliation rather than allowing an automatic overwrite.
    """

    claim_dir = output_dir.parent / ".publication-locks"
    claim_dir.mkdir(exist_ok=True)
    claim_path = claim_dir / f"{output_dir.name}.claim"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(claim_path, flags, 0o600)
    except FileExistsError as error:
        raise ContractError(
            f"NFS publication claim already exists for release {output_dir.name!r}: "
            f"{claim_path}"
        ) from error

    completed = False
    try:
        claim = {
            "hostname": os.uname().nodename,
            "inventory_sha256": expected_release.get("inventory_sha256"),
            "pid": os.getpid(),
            "release_id": expected_release.get("release_id"),
            "staging_device": staging_identity[0],
            "staging_inode": staging_identity[1],
        }
        payload = (json.dumps(claim, indent=2, sort_keys=True) + "\n").encode("utf-8")
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        yield claim_path
        completed = True
    finally:
        if completed:
            claim_path.unlink()


def _publication_path_state(staging: Path, output_dir: Path) -> tuple[bool, bool]:
    staging_exists = staging.exists() or staging.is_symlink()
    output_is_directory = output_dir.is_dir() and not output_dir.is_symlink()
    return staging_exists, output_is_directory


def _refresh_publication_paths(staging: Path, output_dir: Path) -> None:
    for parent in {staging.parent, output_dir.parent}:
        try:
            parent.stat()
            with os.scandir(parent) as entries:
                next(entries, None)
        except FileNotFoundError:
            continue


def _reconcile_published_release(
    staging: Path,
    staging_identity: tuple[int, int],
    output_dir: Path,
    expected_release: dict[str, Any],
    publication_error: OSError,
) -> bool:
    validation_error: ContractError | OSError | None = None
    mismatched_output = False
    for attempt in range(6):
        staging_exists, output_is_directory = _publication_path_state(staging, output_dir)
        if not staging_exists and output_is_directory:
            try:
                _reject_symlink_components(output_dir, "published release output")
                output_stat = output_dir.stat(follow_symlinks=False)
                output_identity = (output_stat.st_dev, output_stat.st_ino)
                if output_identity != staging_identity:
                    mismatched_output = True
                else:
                    published_release = validate_release(output_dir, check_content=True)
                    if published_release == expected_release:
                        return True
                    mismatched_output = True
            except (ContractError, OSError) as error:
                validation_error = error
        if attempt < 5:
            _refresh_publication_paths(staging, output_dir)
            time.sleep(1.0)
    if validation_error is not None:
        raise ContractError(
            "release publication failed with an ambiguous invalid output"
        ) from validation_error
    if mismatched_output:
        raise ContractError(
            "release publication failed with an ambiguous mismatched output"
        ) from publication_error
    return False


def _publish_staging(
    staging: Path,
    output_dir: Path,
    expected_release: dict[str, Any],
) -> None:
    staging_stat = staging.stat(follow_symlinks=False)
    staging_identity = (staging_stat.st_dev, staging_stat.st_ino)
    try:
        with _publication_lock(output_dir):
            if output_dir.exists() or output_dir.is_symlink():
                raise ContractError(
                    f"release output already exists and is immutable: {output_dir}"
                )
            try:
                _rename_noreplace(staging, output_dir)
            except _AtomicNoReplaceUnavailable:
                # NFS commonly implements atomic rename but not Linux's
                # RENAME_NOREPLACE extension. The server-visible O_EXCL claim
                # and advisory publication lock serialize cooperating builders;
                # the second target check prevents replacing anything that
                # appeared before the fallback rename.
                with _nfs_publication_claim(
                    output_dir, staging_identity, expected_release
                ):
                    if output_dir.exists() or output_dir.is_symlink():
                        raise ContractError(
                            "release output appeared while acquiring the NFS "
                            f"publication claim and is immutable: {output_dir}"
                        )
                    try:
                        os.rename(staging, output_dir)
                    except OSError as error:
                        if _reconcile_published_release(
                            staging,
                            staging_identity,
                            output_dir,
                            expected_release,
                            error,
                        ):
                            return
                        raise
                    # Do not release the persistent claim until the renamed
                    # output is visible with the staging inode and validates in
                    # full. This also handles delayed NFS namespace visibility.
                    if not _reconcile_published_release(
                        staging,
                        staging_identity,
                        output_dir,
                        expected_release,
                        OSError(0, "NFS fallback publication verification"),
                    ):
                        raise ContractError(
                            "NFS fallback rename completed without a verifiable release"
                        )
    except OSError as error:
        if _reconcile_published_release(
            staging,
            staging_identity,
            output_dir,
            expected_release,
            error,
        ):
            return
        if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
            raise ContractError(
                f"release output already exists and is immutable: {output_dir}"
            ) from error
        raise ContractError(f"could not atomically publish release: {error}") from error


def _decode_mountinfo_path(value: str) -> str:
    return re.sub(
        r"\\([0-7]{3})",
        lambda match: chr(int(match.group(1), 8)),
        value,
    )


def _nested_mount_points(source_root: Path) -> list[Path]:
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ContractError("could not inspect Linux mount boundaries for promotion") from error
    nested: list[Path] = []
    for line in lines:
        fields = line.split()
        if len(fields) < 5:
            continue
        mount_point = Path(_decode_mountinfo_path(fields[4]))
        if source_root in mount_point.parents:
            nested.append(mount_point)
    return sorted(nested)


def _validate_promotable_tree(
    source_root: Path,
    output_dir: Path,
    asset_index_path: Path,
    file_rows: list[dict[str, str]],
) -> None:
    if source_root.stat().st_dev != output_dir.parent.stat().st_dev:
        raise ContractError("promotion source and release output must be on the same filesystem")
    nested_mounts = _nested_mount_points(source_root)
    if nested_mounts:
        raise ContractError(
            f"promotion source contains nested mount points: {nested_mounts}"
        )

    mismatched = [row for row in file_rows if row["source_path"] != row["path"]]
    if mismatched:
        raise ContractError(
            "promotion requires every source_path to equal its release-relative path"
        )

    staged_index = source_root / "metadata/assets.tsv"
    if asset_index_path != staged_index:
        raise ContractError(
            "promotion requires --asset-index to be <source-root>/metadata/assets.tsv"
        )
    if staged_index.is_symlink() or not staged_index.is_file():
        raise ContractError("promotion asset index must be a regular file inside the source tree")

    expected_files = {row["path"] for row in file_rows} | {"metadata/assets.tsv"}
    actual_files: set[str] = set()
    empty_directories: list[str] = []
    for entry in sorted(source_root.rglob("*")):
        relative = entry.relative_to(source_root).as_posix()
        if entry.is_symlink():
            raise ContractError(f"promotion source contains a symlink: {relative}")
        if entry.is_dir():
            if not any(entry.iterdir()):
                empty_directories.append(relative)
        elif entry.is_file():
            if entry.stat(follow_symlinks=False).st_nlink != 1:
                raise ContractError(
                    f"promotion source contains a hard-linked file: {relative}"
                )
            actual_files.add(relative)
        else:
            raise ContractError(f"promotion source contains a special file: {relative}")
    if empty_directories:
        raise ContractError(
            f"promotion source contains empty directories: {sorted(empty_directories)}"
        )

    missing = sorted(expected_files - actual_files)
    extra = sorted(actual_files - expected_files)
    if missing or extra:
        raise ContractError(
            f"promotion source file set mismatch: missing={missing}, uninventoried={extra}"
        )


class _PhaseProgress:
    """Emit a heartbeat line for the release build's three full data passes.

    Publishing copies the payload, hashes it for the inventory, then rereads it
    to verify those hashes -- three passes over the whole archive set. For an
    ADNI-sized product that is hours during which a silent stage is
    indistinguishable from a hung one, so each pass reports files, bytes, and
    rate at a fixed interval. Output goes to stderr: stdout stays the machine
    -readable one-line result the stage contract expects.
    """

    def __init__(self, phase: str, total_files: int, interval: float = 30.0) -> None:
        self._phase = phase
        self._total_files = total_files
        self._interval = interval
        self._started = time.monotonic()
        self._last = self._started

    @staticmethod
    def _gib(value: int) -> float:
        return value / (1024**3)

    def _emit(self, files: int, byte_count: int, *, final: bool) -> None:
        elapsed = max(time.monotonic() - self._started, 1e-6)
        rate = self._gib(byte_count) / elapsed
        tail = f" in {elapsed / 60:.1f} min" if final else ""
        print(
            f"[{self._phase}] {files}/{self._total_files} files, "
            f"{self._gib(byte_count):.1f} GiB, {rate:.2f} GiB/s{tail}",
            file=sys.stderr,
            flush=True,
        )

    def start(self) -> None:
        print(
            f"[{self._phase}] starting: {self._total_files} files",
            file=sys.stderr,
            flush=True,
        )

    def update(self, files: int, byte_count: int) -> None:
        now = time.monotonic()
        if now - self._last < self._interval:
            return
        self._last = now
        self._emit(files, byte_count, final=False)

    def done(self, files: int, byte_count: int) -> None:
        self._emit(files, byte_count, final=True)


def build_release(
    *,
    template_path: Path,
    source_root: Path,
    file_list_path: Path,
    asset_index_path: Path,
    output_dir: Path,
    materialization: str = "copy",
) -> dict[str, Any]:
    """Build, fully validate, and atomically publish a release directory."""

    template = _load_object(template_path.absolute(), "release template")
    template_keys = (TEMPLATE_KEYS | CANDIDATE_KEYS) if template.get("product_type") == "candidate-set" else TEMPLATE_KEYS
    missing = sorted(template_keys - template.keys())
    extra = sorted(template.keys() - template_keys)
    if missing or extra:
        raise ContractError(f"release template has invalid fields: missing={missing}, unknown={extra}")
    release_id = template.get("release_id")
    if not isinstance(release_id, str) or not release_id:
        raise ContractError("release template release_id must be a non-empty string")
    output_dir = output_dir.absolute()
    _reject_symlink_components(output_dir, "release output")
    if output_dir.name != release_id:
        raise ContractError("output directory basename must equal release_id")
    if output_dir.exists():
        raise ContractError(f"release output already exists and is immutable: {output_dir}")
    source_root = source_root.absolute()
    _reject_symlink_components(source_root, "source root")
    if not source_root.is_dir():
        raise ContractError(f"source root does not exist: {source_root}")
    asset_index_path = asset_index_path.absolute()
    _reject_symlink_components(asset_index_path, "asset index")
    if not asset_index_path.is_file():
        raise ContractError(f"asset index does not exist or is not regular: {asset_index_path}")
    file_rows = _read_file_list(file_list_path.absolute())
    if materialization not in {"copy", "promote"}:
        raise ContractError(f"unsupported materialization mode: {materialization!r}")

    promoting = materialization == "promote"
    if promoting and _paths_overlap(source_root, output_dir):
        raise ContractError("promotion source and release output must not overlap")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if promoting:
        _validate_promotable_tree(source_root, output_dir, asset_index_path, file_rows)
        staging = source_root
    else:
        staging = Path(tempfile.mkdtemp(prefix=f".{release_id}.", dir=output_dir.parent))

    inventory_path = staging / "inventory.json"
    release_path = staging / "release.json"
    generated_member_table = False
    try:
        if not promoting:
            copied = _PhaseProgress("copy", len(file_rows))
            copied.start()
            copied_bytes = 0
            for index, row in enumerate(file_rows, start=1):
                target = staging / row["path"]
                _copy_regular_file(source_root, row["source_path"], target)
                copied_bytes += target.stat().st_size
                copied.update(index, copied_bytes)
            copied.done(len(file_rows), copied_bytes)
            staged_index = staging / "metadata/assets.tsv"
            staged_index.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset_index_path, staged_index)
        else:
            staged_index = asset_index_path

        if template["schema_version"] == 3:
            from flowline.datasets.data_products.archive_members import write_archive_members

            with staged_index.open(encoding="utf-8", newline="") as file_obj:
                archive_paths = [row["path"] for row in csv.DictReader(file_obj, delimiter="\t") if row["asset_kind"] == "subject_archive"]
            if archive_paths:
                write_archive_members(staging, archive_paths)
                generated_member_table = True
                file_rows.append({"path": "metadata/archive-members.tsv", "role": "metadata"})

        inventory_entries: list[dict[str, Any]] = []
        hashed = _PhaseProgress("inventory-hash", len(file_rows))
        hashed.start()
        hashed_bytes = 0
        for index, row in enumerate(file_rows, start=1):
            materialized = staging / row["path"]
            size_bytes = materialized.stat().st_size
            inventory_entries.append(
                {
                    "path": row["path"],
                    "role": row["role"],
                    "size_bytes": size_bytes,
                    "sha256": _hash_file(materialized),
                }
            )
            hashed_bytes += size_bytes
            hashed.update(index, hashed_bytes)
        hashed.done(len(file_rows), hashed_bytes)
        inventory_entries.append(
            {
                "path": "metadata/assets.tsv",
                "role": "asset_index",
                "size_bytes": staged_index.stat().st_size,
                "sha256": _hash_file(staged_index),
            }
        )
        inventory_entries.sort(key=lambda entry: entry["path"])
        inventory = {
            "schema_version": 1,
            "release_id": release_id,
            "files": inventory_entries,
        }
        _write_json(inventory_path, inventory)

        release = dict(template)
        asset_counts = _read_asset_counts(staged_index)
        if template["product_type"] == "candidate-set":
            asset_counts = {"asset_count": asset_counts["asset_count"]}
        release.update(asset_counts)
        release["inventory_sha256"] = _hash_file(inventory_path)
        _write_json(release_path, release)
        verified = _PhaseProgress("verify", len(inventory_entries))
        verified.start()
        verified_state = (0, 0)

        def _on_verified(files: int, byte_count: int) -> None:
            nonlocal verified_state
            verified_state = (files, byte_count)
            verified.update(files, byte_count)

        validate_release(staging, check_content=True, progress=_on_verified)
        verified.done(*verified_state)
        _publish_staging(staging, output_dir, release)
    except BaseException:
        if promoting:
            release_path.unlink(missing_ok=True)
            inventory_path.unlink(missing_ok=True)
            if generated_member_table:
                (staging / "metadata/archive-members.tsv").unlink(missing_ok=True)
        elif staging.exists():
            shutil.rmtree(staging)
        raise
    return release


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--file-list", required=True, type=Path)
    parser.add_argument("--asset-index", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--materialization",
        choices=("copy", "promote"),
        default="copy",
        help=(
            "copy payloads (default), or atomically promote a dedicated same-filesystem "
            "release-shaped source tree"
        ),
    )
    args = parser.parse_args()
    try:
        release = build_release(
            template_path=args.template,
            source_root=args.source_root,
            file_list_path=args.file_list,
            asset_index_path=args.asset_index,
            output_dir=args.output_dir,
            materialization=args.materialization,
        )
    except ContractError as error:
        parser.exit(1, f"failed to build data-product release: {error}\n")
    print(f"built: {args.output_dir.absolute()} ({release['asset_count']} assets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
