#!/usr/bin/env python3
"""Validate a per-subject archived BIDS dataset without expanding the cohort.

The dataset-level files stay in ``--archives-dir``.  Each subject archive is
checked, extracted into a fresh bounded-size temporary BIDS root, and validated
with the pinned BIDS Validator.  This makes an archive set a first-class DVC
acceptance artifact while retaining the streaming pipeline's disk bound.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any

from dicom2bids_utils import bids_validation
from dicom2bids_utils.bids_validation import run_bids_validator

ARCHIVE_SUFFIX = ".tar.zst"
ROOT_FILES = ("dataset_description.json", "participants.tsv")


class ArchiveValidationError(ValueError):
    """An archive set cannot be represented as a safe, complete BIDS dataset."""


def _archive_subject(path: Path) -> str:
    if not path.name.startswith("sub-") or not path.name.endswith(ARCHIVE_SUFFIX):
        raise ArchiveValidationError(f"invalid subject archive name: {path.name}")
    return path.name[: -len(ARCHIVE_SUFFIX)]


def _participant_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8", newline="") as file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        if reader.fieldnames is None or "participant_id" not in reader.fieldnames:
            raise ArchiveValidationError("participants.tsv must contain participant_id")
        result = {row["participant_id"] for row in reader}
    if not result or "" in result:
        raise ArchiveValidationError("participants.tsv has an empty participant_id")
    return result


def _stage_participant(path: Path, subject: str, destination: Path) -> None:
    """Write the one participant represented by a bounded validation fixture."""

    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames is None or "participant_id" not in reader.fieldnames:
            raise ArchiveValidationError("participants.tsv must contain participant_id")
        matches = [row for row in reader if row["participant_id"] == subject]
    if len(matches) != 1:
        raise ArchiveValidationError(f"expected exactly one participants.tsv row for {subject}")
    with destination.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow(matches[0])


def _archive_members(path: Path) -> list[str]:
    result = subprocess.run(
        ["tar", "--list", "--file", str(path), "--use-compress-program=zstd"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ArchiveValidationError(f"archive integrity check failed for {path.name}: {result.stderr}")
    return [line for line in result.stdout.splitlines() if line]


def _validate_members(path: Path, subject: str) -> None:
    expected_prefix = PurePosixPath("data") / "bids" / subject
    members = _archive_members(path)
    if not members:
        raise ArchiveValidationError(f"archive has no members: {path.name}")
    for member in members:
        member_path = PurePosixPath(member)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise ArchiveValidationError(f"unsafe archive member in {path.name}: {member}")
        if member_path.parts[: len(expected_prefix.parts)] != expected_prefix.parts:
            raise ArchiveValidationError(
                f"archive member is outside its subject root in {path.name}: {member}"
            )


def _extract_archive(path: Path, destination: Path) -> None:
    result = subprocess.run(
        [
            "tar",
            "--extract",
            "--file",
            str(path),
            "--use-compress-program=zstd",
            "--directory",
            str(destination),
            "--strip-components=2",
            "--no-same-owner",
            "--no-same-permissions",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ArchiveValidationError(f"could not extract {path.name}: {result.stderr}")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_fingerprint(archive: Path, archives_dir: Path) -> dict[str, str | int]:
    stat = archive.stat()
    return {
        "archive_path": str(archive.absolute()),
        "archive_device": stat.st_dev,
        "archive_inode": stat.st_ino,
        "archive_size": stat.st_size,
        "archive_mtime_ns": stat.st_mtime_ns,
        "archive_ctime_ns": stat.st_ctime_ns,
        "checkpoint_schema": 2,
        "wrapper_sha256": _file_sha256(Path(__file__)),
        "validator_wrapper_sha256": _file_sha256(Path(bids_validation.__file__)),
        "validator_lock_sha256": _file_sha256(bids_validation.BIDS_VALIDATOR_LOCK),
        "validator_spec": bids_validation.BIDS_VALIDATOR_SPEC,
        "validator_max_rows": bids_validation.BIDS_VALIDATOR_MAX_ROWS,
        "runtime_identity": _runtime_identity(),
        "dataset_description_sha256": _file_sha256(archives_dir / "dataset_description.json"),
        "participants_sha256": _file_sha256(archives_dir / "participants.tsv"),
    }


def _runtime_identity() -> str:
    runtime = shutil.which("deno")
    if runtime is None:
        return "missing"
    stat = Path(runtime).stat()
    return f"{runtime}:{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"


def _read_checkpoint(path: Path, fingerprint: dict[str, str | int]) -> dict[str, Any] | None:
    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    result = checkpoint.get("result") if isinstance(checkpoint, dict) else None
    if not isinstance(checkpoint, dict) or checkpoint.get("fingerprint") != fingerprint or not isinstance(result, dict):
        return None
    if result.get("valid") is not True:
        return None
    return result


def _write_checkpoint(path: Path, fingerprint: dict[str, str | int], result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump({"fingerprint": fingerprint, "result": result}, handle, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


FAILURE_LOG_SUFFIX = ".failures.tsv"


def _progress(message: str) -> None:
    """Report to stderr so the report on stdout/disk stays the machine-readable audit."""

    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def _format_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _failure_reason(result: dict[str, Any]) -> str:
    """Condense a validator report into one short human-readable reason."""

    validator = result.get("validator_report") or {}
    report = validator.get("report")
    codes: list[str] = []
    if isinstance(report, dict):
        issues = report.get("issues")
        if isinstance(issues, dict):
            issues = issues.get("issues")
        if isinstance(issues, list):
            issues = [issue for issue in issues if isinstance(issue, dict)]
            # Prefer blocking errors; a valid dataset still emits many warnings.
            issues = [issue for issue in issues if issue.get("severity") == "error"] or issues
            for issue in issues:
                code = issue.get("code") or issue.get("key") or issue.get("issueMessage")
                if code and code not in codes:
                    codes.append(str(code))
                if len(codes) == 5:
                    break
    if codes:
        return f"{result['outcome']}: {', '.join(codes)}"
    stderr = (validator.get("stderr") or "").strip().splitlines()
    if stderr:
        return f"{result['outcome']}: {stderr[-1][:200]}"
    return f"{result['outcome']} (returncode {result.get('returncode')})"


def _write_failure_log(path: Path, results: list[dict[str, Any]]) -> int:
    """Write subject -> reason for every invalid archive; remove the log when all pass."""

    invalid = [result for result in results if not result["valid"]]
    if not invalid:
        path.unlink(missing_ok=True)
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("subject_id", "archive", "outcome", "reason"))
        for result in invalid:
            writer.writerow(
                (result["subject_id"], result["archive"], result["outcome"], _failure_reason(result))
            )
    return len(invalid)


def validate_archived_bids(
    archives_dir: Path,
    report_path: Path,
    work_dir: Path,
    archive_limit: int = 0,
    subject_ids: set[str] | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Return and write a complete validation report for an archived BIDS set."""

    archives_dir = archives_dir.absolute()
    if archives_dir.is_symlink() or not archives_dir.is_dir():
        raise ArchiveValidationError(f"archive directory does not exist or is linked: {archives_dir}")
    for name in ROOT_FILES:
        path = archives_dir / name
        if path.is_symlink() or not path.is_file():
            raise ArchiveValidationError(f"missing required root BIDS file: {path}")

    all_archives = sorted(archives_dir.glob(f"sub-*{ARCHIVE_SUFFIX}"))
    if not all_archives:
        raise ArchiveValidationError(f"no subject archives in {archives_dir}")
    subjects = {_archive_subject(path) for path in all_archives}
    if len(subjects) != len(all_archives):
        raise ArchiveValidationError("duplicate subject archive names")
    participants = _participant_ids(archives_dir / "participants.tsv")
    if subjects != participants:
        missing_archives = sorted(participants - subjects)
        missing_participants = sorted(subjects - participants)
        raise ArchiveValidationError(
            "participants/archive mismatch: "
            f"without_archive={missing_archives[:10]}, without_participant={missing_participants[:10]}"
        )
    if archive_limit < 0:
        raise ArchiveValidationError("archive_limit must be >= 0")
    archives = all_archives
    if subject_ids is not None:
        unknown = subject_ids - subjects
        if unknown:
            raise ArchiveValidationError(f"requested subjects have no archive: {sorted(unknown)}")
        archives = [path for path in archives if _archive_subject(path) in subject_ids]
    work_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    newly_validated = 0
    failed = 0
    resumed = 0
    work_started = 0.0
    total = len(archives)
    started = time.monotonic()
    _progress(f"validating {total} archives from {archives_dir}")
    for index, archive in enumerate(archives, start=1):
        subject = _archive_subject(archive)
        fingerprint = _checkpoint_fingerprint(archive, archives_dir)
        checkpoint = (
            _read_checkpoint(checkpoint_dir / f"{subject}.json", fingerprint)
            if checkpoint_dir is not None
            else None
        )
        if checkpoint is not None:
            results.append(checkpoint)
            if not checkpoint["valid"]:
                failed += 1
            resumed += 1
            continue
        if archive_limit and newly_validated >= archive_limit:
            continue
        if not newly_validated:
            # The resume scan is silent by nature; say what it skipped, and time
            # the ETA from real validation work rather than from checkpoint reads.
            _progress(f"resumed {resumed}/{total} archives from checkpoints, {failed} of them invalid")
            work_started = time.monotonic()
        _validate_members(archive, subject)
        with tempfile.TemporaryDirectory(prefix=f"{subject}-", dir=work_dir) as temporary:
            staging = Path(temporary) / "bids"
            staging.mkdir()
            shutil.copyfile(archives_dir / "dataset_description.json", staging / "dataset_description.json")
            _stage_participant(archives_dir / "participants.tsv", subject, staging / "participants.tsv")
            _extract_archive(archive, staging)
            report_file = Path(temporary) / "validator.json"
            returncode = run_bids_validator(staging, report_file)
            validator = json.loads(report_file.read_text(encoding="utf-8"))
            result = {
                "archive": archive.name,
                "subject_id": subject,
                "returncode": returncode,
                "outcome": validator["outcome"],
                "valid": validator["valid"],
                "validator_report": validator,
            }
            results.append(result)
            if fingerprint != _checkpoint_fingerprint(archive, archives_dir):
                raise ArchiveValidationError(f"inputs changed during archive validation: {archive}")
            if checkpoint_dir is not None and result["valid"]:
                _write_checkpoint(checkpoint_dir / f"{subject}.json", fingerprint, result)
            newly_validated += 1
            if not result["valid"]:
                failed += 1
                _progress(f"  FAILED {subject}: {_failure_reason(result)}")
            elapsed = time.monotonic() - work_started
            remaining = (total - index) * elapsed / newly_validated
            _progress(
                f"{index}/{total} ({100 * index / total:.1f}%) {subject} "
                f"{result['outcome']} new={newly_validated} failed={failed} "
                f"elapsed={_format_duration(elapsed)} eta={_format_duration(remaining)}"
            )

    invalid = [result for result in results if not result["valid"]]
    report = {
        "archives_dir": str(archives_dir),
        "archive_count": len(results),
        "total_archive_count": len(all_archives),
        "participant_count": len(participants),
        "full_archive_set": len(results) == len(all_archives),
        "valid": not invalid,
        "outcome": "valid" if not invalid else "invalid_dataset",
        "archives": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    failure_log = report_path.with_name(report_path.stem + FAILURE_LOG_SUFFIX)
    _write_failure_log(failure_log, results)
    _progress(
        f"done: {len(results)}/{len(all_archives)} archives "
        f"({resumed} resumed, {newly_validated} validated now), {len(invalid)} invalid, "
        f"{_format_duration(time.monotonic() - started)} elapsed"
    )
    if invalid:
        _progress(f"per-subject failures: {failure_log}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="persist per-archive results and reuse them when archive/root metadata fingerprints match",
    )
    parser.add_argument(
        "--archive-limit",
        type=int,
        default=0,
        help="validate at most N unchecked archives after checking complete archive/participant coverage",
    )
    parser.add_argument(
        "--subject-id",
        action="append",
        default=[],
        help="validate only this archived subject (repeatable); complete coverage is still checked first",
    )
    args = parser.parse_args()
    try:
        report = validate_archived_bids(
            args.archives_dir,
            args.report,
            args.work_dir,
            args.archive_limit,
            set(args.subject_id) if args.subject_id else None,
            args.checkpoint_dir,
        )
    except ArchiveValidationError as error:
        parser.exit(1, f"archived BIDS validation failed: {error}\n")
    print(
        f"validated {report['archive_count']} archives / {report['participant_count']} participants: "
        f"{report['outcome']}"
    )
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
