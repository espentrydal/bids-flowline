#!/usr/bin/env python3
"""Refuse to compress PET/MRI cohorts unless every validator error is a declared reconstruction gap.

Some legacy clinical scans are converted with PET-BIDS reconstruction or timing fields
omitted because the source DICOM does not record them, or records an
implausible uptake (never guessed). Each such sidecar declares
``ReconMetadataComplete: false`` / ``TimingMetadataComplete: false`` and lists
the omitted keys in ``ReconMetadataMissing`` / ``TimingMetadataMissing``. The
BIDS validator reports those omissions as required-key errors. This gate
passes when:

- the report is "valid", or
- every error is a required-sidecar-key error (``ALLOWED_CODES``) for a
  reconstruction or timing key that the file's own sidecar declares missing.

Anything else (execution errors, other codes, undeclared keys) fails, matching
the strict BIDS report gate. That strict gate is left unchanged for cohorts
without declared metadata gaps.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ALLOWED_CODES = frozenset({"SIDECAR_KEY_REQUIRED"})
TIMING_KEYS = frozenset(
    {
        "TimeZero",
        "ScanStart",
        "InjectionStart",
        "FrameTimesStart",
        "FrameDuration",
        "ImageDecayCorrectionTime",
        "InjectedRadioactivity",
        "InjectedRadioactivityUnits",
    }
)
RECONSTRUCTION_KEYS = frozenset(
    {
        "ReconMethodName",
        "ReconMethodParameterLabels",
        "ReconMethodParameterUnits",
        "ReconMethodParameterValues",
        "ReconFilterType",
        "ReconFilterSize",
    }
)


def _sidecar_for(bids_dir: Path, location: str) -> Path:
    relative = location.lstrip("/")
    for suffix in (".nii.gz", ".nii", ".json"):
        if relative.endswith(suffix):
            return bids_dir / (relative[: -len(suffix)] + ".json")
    return bids_dir / relative


def undeclared_errors(report: dict, bids_dir: Path) -> list[str]:
    problems: list[str] = []
    declared: dict[Path, set[str]] = {}
    for issue in report.get("report", {}).get("issues", {}).get("issues", []) or []:
        if issue.get("severity") != "error":
            continue
        code, key, location = issue.get("code", ""), issue.get("subCode", ""), issue.get("location", "")
        if code not in ALLOWED_CODES or key not in RECONSTRUCTION_KEYS | TIMING_KEYS:
            problems.append(f"{code} {key} {location}")
            continue
        sidecar = _sidecar_for(bids_dir, location)
        if sidecar not in declared:
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            declared[sidecar] = set()
            if data.get("ReconMetadataComplete") is False:
                declared[sidecar] |= set(data.get("ReconMetadataMissing") or []) & RECONSTRUCTION_KEYS
            if data.get("TimingMetadataComplete") is False:
                declared[sidecar] |= set(data.get("TimingMetadataMissing") or []) & TIMING_KEYS
        if key not in declared[sidecar]:
            problems.append(f"{code} {key} {location} (not declared in sidecar)")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--bids-dir", type=Path, required=True)
    args = ap.parse_args()

    if not args.report.is_file():
        print(f"Refusing to compress: no validator report at {args.report}", file=sys.stderr)
        return 1
    report = json.loads(args.report.read_text(encoding="utf-8"))
    outcome = report.get("outcome", "missing")
    if outcome == "valid" and report.get("valid") is True:
        print(f"Validator report {args.report}: outcome=valid, proceeding to compress.")
        return 0
    if outcome != "invalid_dataset":
        print(f"Refusing to compress: {args.report} reports outcome={outcome}", file=sys.stderr)
        return 1

    problems = undeclared_errors(report, args.bids_dir)
    if problems:
        print(f"Refusing to compress: {len(problems)} undeclared validator errors in {args.report}", file=sys.stderr)
        for line, count in Counter(p.split(" ", 2)[0] + " " + p.split(" ", 2)[1] for p in problems).most_common():
            print(f"  {count}  {line}", file=sys.stderr)
        for line in problems[:20]:
            print(f"    {line}", file=sys.stderr)
        return 1
    errors = sum(1 for i in report["report"]["issues"]["issues"] if i.get("severity") == "error")
    print(
        f"Validator report {args.report}: {errors} errors, all declared reconstruction/timing gaps "
        "(Recon/TimingMetadataMissing); proceeding to compress."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
