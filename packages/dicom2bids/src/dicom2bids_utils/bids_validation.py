"""Pinned BIDS Validator execution shared by converters and DVC gates."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path


BIDS_VALIDATOR_SPEC = "jsr:@bids/validator@3.0.1"
BIDS_VALIDATOR_LOCK = Path(__file__).with_name("bids-validator-deno.lock")


# The validator's --max-rows defaults to 1000: only the first 1000 rows of each
# TSV are read. rules.checks.dataset.ParticipantIDMismatch compares
# participants.tsv's participant_id column against the subject directories, so
# any dataset with more than 1000 subjects fails that check on truncation alone.
# Validate every row instead.
BIDS_VALIDATOR_MAX_ROWS = "-1"


def run_bids_validator(bids_dir: Path, report_path: Path) -> int:
    deno = shutil.which("deno")
    if deno is None:
        raise RuntimeError("deno is required for the pinned BIDS Validator but is not installed")
    if not BIDS_VALIDATOR_LOCK.is_file():
        raise RuntimeError(f"BIDS Validator dependency lock is missing: {BIDS_VALIDATOR_LOCK}")
    runtime_version = subprocess.run(
        [deno, "--version"], capture_output=True, text=True, check=False
    )
    result = subprocess.run(
        [
            deno,
            "run",
            "--frozen",
            "--lock",
            str(BIDS_VALIDATOR_LOCK.absolute()),
            "-ERWN",
            BIDS_VALIDATOR_SPEC,
            "--format",
            "json",
            "--max-rows",
            BIDS_VALIDATOR_MAX_ROWS,
            str(bids_dir.absolute()),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    parsed_json = True
    try:
        validator_report: object = json.loads(result.stdout)
    except json.JSONDecodeError:
        parsed_json = False
        validator_report = {"raw_stdout": result.stdout}
    dataset_invalid = (
        result.returncode == 16
        and parsed_json
        and isinstance(validator_report, dict)
        and "issues" in validator_report
    )
    if result.returncode == 0:
        outcome = "valid"
    elif dataset_invalid:
        outcome = "invalid_dataset"
    else:
        outcome = "validator_execution_error"
    lock_sha256 = hashlib.sha256(BIDS_VALIDATOR_LOCK.read_bytes()).hexdigest()
    report = {
        "bids_dir": str(bids_dir.absolute()),
        "runtime": deno,
        "runtime_version": runtime_version.stdout.strip(),
        "validator": BIDS_VALIDATOR_SPEC,
        "validator_lock": str(BIDS_VALIDATOR_LOCK.absolute()),
        "validator_lock_sha256": lock_sha256,
        "validator_max_rows": BIDS_VALIDATOR_MAX_ROWS,
        "returncode": result.returncode,
        "valid": result.returncode == 0,
        "outcome": outcome,
        "report": validator_report,
        "stderr": result.stderr,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result.returncode
