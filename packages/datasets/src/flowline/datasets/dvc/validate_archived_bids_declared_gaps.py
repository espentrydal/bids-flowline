#!/usr/bin/env python3
"""Archived-BIDS validation for clinical cohorts that accepts declared metadata gaps.

Wraps ``flowline.datasets.dvc.validate_archived_bids`` unchanged (it is shared
with ADNI and multi-site MRI). Each archive is still validated in isolation; when the validator
reports the archive invalid only because of required keys that the archive's
own sidecars declare missing (ReconMetadataMissing / TimingMetadataMissing,
see ``require_bids_report_declared_gaps.py``), that archive is recorded as
``valid`` with outcome ``valid_declared_gaps`` and the error count kept as
evidence. Any other error leaves the archive invalid.
"""

from __future__ import annotations

import json
from pathlib import Path

from flowline.datasets.dvc import require_bids_report_declared_gaps as gaps
from flowline.datasets.dvc import validate_archived_bids as base

MODE = "declared-gaps-v1"
_run_bids_validator = base.run_bids_validator
_checkpoint_fingerprint = base._checkpoint_fingerprint


def run_bids_validator_with_declared_gaps(bids_dir: Path, report_path: Path) -> int:
    returncode = _run_bids_validator(bids_dir, report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("outcome") != "invalid_dataset":
        return returncode
    if gaps.undeclared_errors(report, bids_dir):
        return returncode
    issues = report.get("report", {}).get("issues", {}).get("issues", []) or []
    report["declared_gap_errors"] = sum(1 for issue in issues if issue.get("severity") == "error")
    report["outcome"] = "valid_declared_gaps"
    report["valid"] = True
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def checkpoint_fingerprint_with_mode(archive: Path, archives_dir: Path) -> dict[str, str | int]:
    # Results checkpointed by the plain validator must not be reused.
    return {**_checkpoint_fingerprint(archive, archives_dir), "mode": MODE}


base.run_bids_validator = run_bids_validator_with_declared_gaps
base._checkpoint_fingerprint = checkpoint_fingerprint_with_mode

if __name__ == "__main__":
    raise SystemExit(base.main())
