#!/usr/bin/env python3
"""Run the pinned BIDS validator and persist a machine-readable acceptance report."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from dicom2bids_utils.bids_validation import run_bids_validator


FAILURE_LOG_SUFFIX = ".failures.tsv"
SUBJECT_PATTERN = re.compile(r"(sub-[A-Za-z0-9]+)")


def _progress(message: str) -> None:
    """Report to stderr so the report file stays the machine-readable audit."""

    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def _iter_issues(report: object) -> list[dict[str, Any]]:
    if isinstance(report, dict):
        issues = report.get("issues")
        if isinstance(issues, dict):
            issues = issues.get("issues")
        if isinstance(issues, list):
            return [issue for issue in issues if isinstance(issue, dict)]
    return []


def _issue_subject(issue: dict[str, Any]) -> str:
    """The validator reports locations, not subjects; recover sub-* from the path."""

    for key in ("location", "path", "file"):
        value = issue.get(key)
        if isinstance(value, dict):
            value = value.get("path")
        if isinstance(value, str):
            match = SUBJECT_PATTERN.search(value)
            if match:
                return match.group(1)
    return "<dataset>"


def _write_failure_log(path: Path, report: dict[str, Any]) -> int:
    """Write subject -> issue codes for a failed run; remove the log when the run passes."""

    issues = [] if report.get("valid") else _iter_issues(report.get("report"))
    # A passing dataset still carries tens of thousands of warnings; the log is
    # for blockers, so keep errors when the validator marked severity at all.
    errors = [issue for issue in issues if issue.get("severity") == "error"]
    issues = errors or issues
    if not issues:
        path.unlink(missing_ok=True)
        return 0
    by_subject: dict[str, list[str]] = defaultdict(list)
    for issue in issues:
        code = issue.get("code") or issue.get("key") or "unknown"
        subject = _issue_subject(issue)
        if code not in by_subject[subject]:
            by_subject[subject].append(str(code))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("subject_id", "issue_count", "issue_codes"))
        for subject in sorted(by_subject):
            codes = by_subject[subject]
            writer.writerow((subject, len(codes), ", ".join(codes[:10])))
    return len(by_subject)


def validate_bids(bids_dir: Path, report_path: Path) -> int:
    subjects = sum(1 for path in bids_dir.glob("sub-*") if path.is_dir())
    _progress(f"validating {subjects} subjects in {bids_dir} (single validator pass, no resume)")
    started = time.monotonic()
    returncode = run_bids_validator(bids_dir, report_path)
    elapsed = int(time.monotonic() - started)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    failure_log = report_path.with_name(report_path.stem + FAILURE_LOG_SUFFIX)
    affected = _write_failure_log(failure_log, report)
    _progress(f"{report['outcome']} in {elapsed // 60}m{elapsed % 60:02d}s -> {report_path}")
    if affected:
        _progress(f"{affected} subjects with issues: {failure_log}")
    return returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bids-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not args.bids_dir.is_dir():
        raise SystemExit(f"BIDS directory does not exist: {args.bids_dir}")
    raise SystemExit(validate_bids(args.bids_dir, args.report))


if __name__ == "__main__":
    main()
