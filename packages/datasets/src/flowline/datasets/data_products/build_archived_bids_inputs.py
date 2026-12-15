#!/usr/bin/env python3
"""Build deterministic release-builder inputs for compressed BIDS subjects."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

import yaml

from flowline.datasets.data_products.validate_acquisition_audit import validate_acquisition_audit
from flowline.datasets.dvc.require_bids_report_declared_gaps import undeclared_errors
from flowline.datasets.data_products.validate_qc_table import QcTableError, validate_qc_table
from flowline.datasets.data_products.validate_release import (
    DATA_CLASS_RANK,
    GIT_REV_RE,
    MODALITIES,
    RELEASE_ID_RE,
    ContractError,
)

ARCHIVE_SUFFIX = ".tar.zst"
BIDS_VALIDATOR_REPORT_DESTINATION = "metadata/qc/bids-validator-report.json"
LIVE_BIDS_VALIDATOR_REPORT_DESTINATION = "metadata/qc/live-bids-validator-report.json"
BIDS_VALIDATION_EVIDENCE_DESTINATION = "metadata/qc/bids-validation-evidence.json"
ARCHIVE_SESSION_INVENTORY_DESTINATION = "metadata/qc/archive-session-inventory.json"
PKG_DIR = Path(__file__).absolute().parents[1]
BUNDLED_ACQUISITION_AUDIT_SCHEMA = (
    PKG_DIR / "contracts/data-product-acquisition-audit-v1.schema.json"
)
BUNDLED_ACQUISITION_AUDIT_VALIDATOR = (
    PKG_DIR / "data_products/validate_acquisition_audit.py"
)
ACQUISITION_AUDIT_SCHEMA = "contracts/data-product-acquisition-audit-v1.schema.json"
ACQUISITION_AUDIT_VALIDATOR = "scripts/data_products/validate_acquisition_audit.py"
ACQUISITION_AUDIT_MODULE = "flowline.datasets.data_products.validate_acquisition_audit"


def _relative_path(value: str, context: str) -> str:
    if not value or "\\" in value:
        raise ContractError(f"{context} must be a non-empty relative POSIX path")
    parts = value.split("/")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise ContractError(f"{context} must be a normalized repository-relative path")
    return path.as_posix()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_qc_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dvc_directory_md5(directory: Path) -> str:
    """Return DVC's MD5 for a directory from its sorted file manifest."""
    entries = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ContractError(f"archive source contains a symlink: {path}")
        if path.is_file():
            entries.append({"md5": _md5(path), "relpath": path.relative_to(directory).as_posix()})
    encoded = json.dumps(entries, sort_keys=True).encode("utf-8")
    return hashlib.md5(encoded).hexdigest() + ".dir"


def _validated_bids_report(
    repository_root: Path, value: str, allow_declared_gaps: bool = False
) -> tuple[Path, dict[str, object]]:
    relative = _relative_path(value, "bids_validator_report")
    path = repository_root / relative
    if path.is_symlink() or not path.is_file():
        raise ContractError(f"BIDS validator report is missing or linked: {relative}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ContractError(f"BIDS validator report is not valid JSON: {relative}") from error
    if not isinstance(report, dict):
        raise ContractError(f"BIDS validator report must be a JSON object: {relative}")
    if (
        allow_declared_gaps
        and report.get("outcome") == "invalid_dataset"
        and not undeclared_errors(report, Path(str(report.get("bids_dir", ""))))
    ):
        # Every error is a required key the scan's own sidecar declares
        # missing (flowline.datasets.dvc.require_bids_report_declared_gaps).
        return path, report
    if report.get("outcome") != "valid" or report.get("valid") is not True:
        raise ContractError(
            "BIDS validator report must declare outcome='valid' and valid=true: "
            f"{relative}"
        )
    return path, report


def _error_count(report: dict[str, object]) -> int:
    issues = (report.get("report") or {}).get("issues", {})  # type: ignore[union-attr]
    issues = issues.get("issues", []) if isinstance(issues, dict) else []
    return sum(1 for issue in issues or [] if isinstance(issue, dict) and issue.get("severity") == "error")


def _validated_archived_report(
    repository_root: Path,
    value: str,
    archive_path: str,
    allow_relocation: bool = False,
) -> tuple[Path, dict[str, object]]:
    relative = _relative_path(value, "archived_bids_validator_report")
    path = repository_root / relative
    if path.is_symlink() or not path.is_file():
        raise ContractError(f"archived BIDS validator report is missing or linked: {relative}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ContractError(f"archived BIDS validator report is not valid JSON: {relative}") from error
    if not isinstance(report, dict):
        raise ContractError(f"archived BIDS validator report must be a JSON object: {relative}")
    if report.get("outcome") != "valid" or report.get("valid") is not True:
        raise ContractError(
            "archived BIDS validator report must declare outcome='valid' and valid=true: "
            f"{relative}"
        )
    if report.get("full_archive_set") is not True:
        raise ContractError("archived BIDS validator report must cover the full archive set")
    if report.get("archive_count") != report.get("total_archive_count"):
        raise ContractError("archived BIDS validator report has incomplete archive coverage")
    expected_archives_dir = str((repository_root / archive_path).absolute())
    reported_dir = report.get("archives_dir")
    relocated = (
        allow_relocation and isinstance(reported_dir, str)
        and PurePosixPath(reported_dir).is_absolute()
        and PurePosixPath(reported_dir).parts[-len(PurePosixPath(archive_path).parts):] == PurePosixPath(archive_path).parts
    )
    if reported_dir != expected_archives_dir and not relocated:
        raise ContractError(
            "archived BIDS validator report archives_dir does not lexically match "
            "the locked archive output"
        )
    return path, report


def _lock_entry(stage: object, section: str, path: str, context: str) -> dict[str, object]:
    if not isinstance(stage, dict):
        raise ContractError(f"{context} must be an object")
    entries = stage.get(section)
    if not isinstance(entries, list):
        raise ContractError(f"{context}.{section} must be a list")
    matches = [entry for entry in entries if isinstance(entry, dict) and entry.get("path") == path]
    if len(matches) != 1:
        raise ContractError(f"{context}.{section} must contain exactly one entry for {path}")
    entry = matches[0]
    if entry.get("hash") != "md5" or not isinstance(entry.get("md5"), str):
        raise ContractError(f"{context}.{section} entry for {path} must have an MD5 hash")
    return entry


def _locked_environment_pin(
    compression: object, repository_root: Path, compress_stage: str
) -> dict[str, object]:
    """Verify the compression stage locks a Pixi environment manifest.

    In downstream study repositories that install ``flowline-datasets`` from a
    pinned Git SHA or wheel, ``pixi.lock`` / ``params/pixi-lock/*.json``
    cryptographically binds the bundled validator and schema revision. Local
    editable path installs (``./packages/datasets``) do not embed source hashes
    in ``pixi.lock``; production releases must use a pinned package revision or
    repo-local control dependencies.
    """
    if not isinstance(compression, dict):
        raise ContractError(f"compression stage {compress_stage} must be an object")
    entries = compression.get("deps")
    if not isinstance(entries, list):
        raise ContractError(f"compression stage {compress_stage}.deps must be a list")
    pin_entries = [
        entry
        for entry in entries
        if isinstance(entry, dict)
        and isinstance(entry.get("path"), str)
        and (
            entry["path"] == "pixi.lock"
            or (
                entry["path"].startswith("params/pixi-lock/")
                and entry["path"].endswith(".json")
            )
        )
    ]
    if not pin_entries:
        raise ContractError(
            f"compression stage {compress_stage} must lock pixi.lock or a params/pixi-lock/*.json file "
            "when using the packaged acquisition audit validator"
        )
    pin = pin_entries[0]
    if pin.get("hash") != "md5" or not isinstance(pin.get("md5"), str):
        raise ContractError(
            f"compression stage {compress_stage}.deps entry for {pin['path']} must have an MD5 hash"
        )
    pin_path = repository_root / _relative_path(str(pin["path"]), "environment lock")
    if pin_path.is_symlink() or not pin_path.is_file():
        raise ContractError(f"environment lock is missing or linked: {pin['path']}")
    if pin["md5"] != _md5(pin_path):
        raise ContractError(
            f"current environment lock does not match the compression lock: {pin['path']}"
        )
    return pin


def _validated_acquisition_audit_chain(
    *,
    repository_root: Path,
    stages: dict[str, object],
    compress_stage: str,
    audit_stage: str,
    report_relative: str,
    tsv_relative: str,
    expected_dataset: str,
) -> dict[str, object]:
    report_path = repository_root / report_relative
    tsv_path = repository_root / tsv_relative
    for path, context in (
        (report_path, "acquisition audit report"),
        (tsv_path, "acquisition audit TSV"),
    ):
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"{context} is missing or linked: {path.relative_to(repository_root)}")

    audit = stages.get(audit_stage)
    if audit is None:
        raise ContractError(f"pipeline lock has no acquisition audit stage: {audit_stage}")
    compression = stages.get(compress_stage)
    if compression is None:
        raise ContractError(f"pipeline lock has no compression stage: {compress_stage}")

    command = compression.get("cmd") if isinstance(compression, dict) else None
    use_packaged = isinstance(command, str) and ACQUISITION_AUDIT_MODULE in command
    if use_packaged:
        schema_path = BUNDLED_ACQUISITION_AUDIT_SCHEMA
        validator_path = BUNDLED_ACQUISITION_AUDIT_VALIDATOR
        for path, context in (
            (schema_path, "bundled acquisition audit schema"),
            (validator_path, "bundled acquisition audit validator"),
        ):
            if path.is_symlink() or not path.is_file():
                raise ContractError(f"{context} is missing or linked: {path.name}")
    else:
        schema_path = repository_root / ACQUISITION_AUDIT_SCHEMA
        validator_path = repository_root / ACQUISITION_AUDIT_VALIDATOR
        for path, context in (
            (schema_path, "acquisition audit schema"),
            (validator_path, "acquisition audit validator"),
        ):
            if path.is_symlink() or not path.is_file():
                raise ContractError(
                    f"{context} is missing or linked: {path.relative_to(repository_root)}"
                )

    try:
        report = validate_acquisition_audit(report_path, tsv_path, schema_path)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ContractError(f"acquisition audit evidence is invalid: {error}") from error
    if report.get("source_dataset") != expected_dataset:
        raise ContractError(
            "acquisition audit source_dataset does not match the release dataset: "
            f"{report.get('source_dataset')!r} != {expected_dataset!r}"
        )

    audit_report = _lock_entry(
        audit, "outs", report_relative, f"acquisition audit stage {audit_stage}"
    )
    audit_tsv = _lock_entry(
        audit, "outs", tsv_relative, f"acquisition audit stage {audit_stage}"
    )
    compression_report = _lock_entry(
        compression, "deps", report_relative, f"compression stage {compress_stage}"
    )
    compression_tsv = _lock_entry(
        compression, "deps", tsv_relative, f"compression stage {compress_stage}"
    )
    controls: dict[str, dict[str, object]] = {}
    if use_packaged:
        pin = _locked_environment_pin(compression, repository_root, compress_stage)
        if not isinstance(command, str) or any(
            required not in command
            for required in (ACQUISITION_AUDIT_MODULE, report_relative, tsv_relative)
        ):
            raise ContractError(
                f"compression stage {compress_stage} does not execute the locked acquisition audit gate"
            )
        controls = {
            "environment_lock": {"md5": pin["md5"], "path": pin["path"]},
            "schema": {
                "md5": _md5(schema_path),
                "path": f"bundled:{ACQUISITION_AUDIT_SCHEMA}",
            },
            "validator": {
                "md5": _md5(validator_path),
                "path": f"module:{ACQUISITION_AUDIT_MODULE}",
            },
        }
    else:
        for relative, label in (
            (ACQUISITION_AUDIT_SCHEMA, "schema"),
            (ACQUISITION_AUDIT_VALIDATOR, "validator"),
        ):
            path = repository_root / relative
            entry = _lock_entry(
                compression, "deps", relative, f"compression stage {compress_stage}"
            )
            if entry["md5"] != _md5(path):
                raise ContractError(
                    f"current acquisition audit {label} does not match the compression lock"
                )
            controls[label] = {"md5": entry["md5"], "path": relative}
        if not isinstance(command, str) or any(
            required not in command
            for required in (ACQUISITION_AUDIT_VALIDATOR, report_relative, tsv_relative)
        ):
            raise ContractError(
                f"compression stage {compress_stage} does not execute the locked acquisition audit gate"
            )
    for label, entry, path in (
        ("report", audit_report, report_path),
        ("TSV", audit_tsv, tsv_path),
    ):
        current_md5 = _md5(path)
        if entry["md5"] != current_md5:
            raise ContractError(
                f"current acquisition audit {label} does not match the producing "
                f"stage lock: {path.relative_to(repository_root)}"
            )
    if audit_report["md5"] != compression_report["md5"]:
        raise ContractError("acquisition audit report lock and compression dependency disagree")
    if audit_tsv["md5"] != compression_tsv["md5"]:
        raise ContractError("acquisition audit TSV lock and compression dependency disagree")
    return {
        "audit_stage": audit_stage,
        "controls": controls,
        "report": {"md5": audit_report["md5"], "path": report_relative},
        "tsv": {"md5": audit_tsv["md5"], "path": tsv_relative},
    }


def _validated_dvc_chain(
    *,
    repository_root: Path,
    pipeline_lock: str,
    validate_stage: str,
    compress_stage: str,
    bids_dir: str,
    live_report_path: Path,
    live_report: dict[str, object],
    archived_report_path: Path,
    archived_report: dict[str, object],
    archive_validate_stage: str,
    acquisition_audit_report: str | None = None,
    acquisition_audit_tsv: str | None = None,
    acquisition_audit_stage: str | None = None,
    expected_dataset: str = "",
) -> dict[str, object]:
    lock_relative = _relative_path(pipeline_lock, "pipeline_lock")
    lock_path = repository_root / lock_relative
    if lock_path.is_symlink() or not lock_path.is_file():
        raise ContractError(f"pipeline lock is missing or linked: {lock_relative}")
    try:
        lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ContractError(f"pipeline lock is not valid YAML: {lock_relative}") from error
    if not isinstance(lock, dict) or not isinstance(lock.get("stages"), dict):
        raise ContractError(f"pipeline lock has no stages mapping: {lock_relative}")
    stages = lock["stages"]
    validation = stages.get(validate_stage)
    compression = stages.get(compress_stage)
    if validation is None:
        raise ContractError(f"pipeline lock has no validation stage: {validate_stage}")
    if compression is None:
        raise ContractError(f"pipeline lock has no compression stage: {compress_stage}")

    validation_deps = validation.get("deps") if isinstance(validation, dict) else None
    if not isinstance(validation_deps, list):
        raise ContractError(f"validation stage {validate_stage} has no dependency list")
    bids_entries = [
        entry
        for entry in validation_deps
        if isinstance(entry, dict)
        and isinstance(entry.get("path"), str)
        and entry["path"].endswith("/bids")
    ]
    if len(bids_entries) != 1:
        raise ContractError(f"validation stage {validate_stage} must have exactly one BIDS-tree dependency")
    bids_entry = bids_entries[0]
    bids_path = bids_entry["path"]
    if bids_entry.get("hash") != "md5" or not isinstance(bids_entry.get("md5"), str):
        raise ContractError(f"validation BIDS-tree dependency must have an MD5 hash: {bids_path}")
    compression_bids = _lock_entry(
        compression, "deps", bids_path, f"compression stage {compress_stage}"
    )
    if compression_bids["md5"] != bids_entry["md5"]:
        raise ContractError("validation and compression stages disagree on the BIDS-tree MD5")

    live_report_relative = live_report_path.relative_to(repository_root).as_posix()
    validation_report = _lock_entry(
        validation, "outs", live_report_relative, f"validation stage {validate_stage}"
    )
    compression_report = _lock_entry(
        compression, "deps", live_report_relative, f"compression stage {compress_stage}"
    )
    current_report_md5 = _md5(live_report_path)
    if validation_report["md5"] != compression_report["md5"]:
        raise ContractError("validation output and compression dependency disagree on the report MD5")
    if current_report_md5 != validation_report["md5"]:
        raise ContractError("current BIDS validator report MD5 does not match the pipeline lock")
    expected_report_bids_dir = str((repository_root / bids_path).absolute())
    if live_report.get("bids_dir") != expected_report_bids_dir:
        raise ContractError(
            "BIDS validator report bids_dir does not lexically match the locked BIDS-tree path"
        )

    compression_archive = _lock_entry(
        compression, "outs", bids_dir, f"compression stage {compress_stage}"
    )
    if not compression_archive["md5"].endswith(".dir"):
        raise ContractError("compression archive output must be a DVC directory hash")
    current_archive_md5 = _dvc_directory_md5(repository_root / bids_dir)
    if current_archive_md5 != compression_archive["md5"]:
        raise ContractError("current archive directory MD5 does not match the compression output lock")

    archive_validation = stages.get(archive_validate_stage)
    if archive_validation is None:
        raise ContractError(f"pipeline lock has no archived validation stage: {archive_validate_stage}")
    archive_validation_deps = archive_validation.get("deps") if isinstance(archive_validation, dict) else None
    if not isinstance(archive_validation_deps, list):
        raise ContractError("archived validation stage has no dependency list")
    archive_entry = _lock_entry(
        archive_validation,
        "deps",
        bids_dir,
        f"archived validation stage {archive_validate_stage}",
    )
    if archive_entry["md5"] != compression_archive["md5"]:
        raise ContractError("archived validation and compression disagree on archive directory MD5")
    archived_report_relative = archived_report_path.relative_to(repository_root).as_posix()
    archived_report_entry = _lock_entry(
        archive_validation,
        "outs",
        archived_report_relative,
        f"archived validation stage {archive_validate_stage}",
    )
    if _md5(archived_report_path) != archived_report_entry["md5"]:
        raise ContractError("current archived validator report does not match the pipeline lock")

    audit_chain = None
    if any(
        value is not None
        for value in (
            acquisition_audit_report,
            acquisition_audit_tsv,
            acquisition_audit_stage,
        )
    ):
        if not all(
            value
            for value in (
                acquisition_audit_report,
                acquisition_audit_tsv,
                acquisition_audit_stage,
            )
        ):
            raise ContractError(
                "acquisition audit report, TSV, and producing stage must be supplied together"
            )
        audit_chain = _validated_acquisition_audit_chain(
            repository_root=repository_root,
            stages=stages,
            compress_stage=compress_stage,
            audit_stage=acquisition_audit_stage,
            report_relative=_relative_path(
                acquisition_audit_report, "acquisition_audit_report"
            ),
            tsv_relative=_relative_path(acquisition_audit_tsv, "acquisition_audit_tsv"),
            expected_dataset=expected_dataset,
        )

    result = {
        "compression_stage": {
            "archive_output": {"md5": compression_archive["md5"], "path": bids_dir},
            "bids_tree": {"md5": compression_bids["md5"], "path": bids_path},
            "name": compress_stage,
            "report_dependency": {"md5": compression_report["md5"], "path": live_report_relative},
        },
        "lock": {"path": lock_relative, "sha256": _sha256(lock_path)},
        "archived_validation_stage": {
            "archive_set": {"md5": archive_entry["md5"], "path": bids_dir},
            "name": archive_validate_stage,
            "report_output": {"md5": archived_report_entry["md5"], "path": archived_report_relative},
        },
        "validation_stage": {
            "bids_tree": {"md5": bids_entry["md5"], "path": bids_path},
            "name": validate_stage,
            "report_output": {"md5": validation_report["md5"], "path": live_report_relative},
        },
    }
    if audit_chain is not None:
        result["acquisition_audit_stage"] = audit_chain
    return result


def _validated_streaming_chain(
    *, repository_root: Path, pipeline_lock: str, stream_stage: str,
    archive_validate_stage: str, inventory_stage: str, bids_dir: str,
    archived_report_path: Path, archived_report: dict[str, object],
    evidence_paths: list[Path],
    allow_declared_gaps: bool = False,
) -> dict[str, object]:
    """Bind a streaming producer directly to archived validation and inventory."""
    lock_relative = _relative_path(pipeline_lock, "pipeline_lock")
    lock_path = repository_root / lock_relative
    if lock_path.is_symlink() or not lock_path.is_file():
        raise ContractError(f"pipeline lock is missing or linked: {lock_relative}")
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    stages = lock.get("stages", {}) if isinstance(lock, dict) else {}
    archive = _lock_entry(stages.get(stream_stage), "outs", bids_dir, stream_stage)
    if not archive["md5"].endswith(".dir"):
        raise ContractError("stream archive output must have a directory MD5")
    validation = _lock_entry(
        stages.get(archive_validate_stage), "deps", bids_dir, archive_validate_stage
    )
    inventory = _lock_entry(stages.get(inventory_stage), "deps", bids_dir, inventory_stage)
    if archive["md5"] != validation["md5"] or archive["md5"] != inventory["md5"]:
        raise ContractError("stream, archived validation and inventory disagree on archive MD5")
    report_relative = archived_report_path.relative_to(repository_root).as_posix()
    report = _lock_entry(
        stages.get(archive_validate_stage), "outs", report_relative, archive_validate_stage
    )
    if _md5(archived_report_path) != report["md5"]:
        raise ContractError("current archived validator report does not match the pipeline lock")
    evidence = []
    for entry in stages[inventory_stage].get("deps", []):
        if entry.get("path", "").startswith("raw-compressed/"):
            raw = _lock_entry(stages.get(stream_stage), "deps", entry["path"], stream_stage)
            if raw["md5"] != entry["md5"]:
                raise ContractError("stream and inventory disagree on raw source MD5")
    for path in evidence_paths:
        relative = path.relative_to(repository_root).as_posix()
        # Evidence is a locked output of the inventory stage or, for facts the
        # producer records about the archive set (e.g. a successor
        # reconciliation), of the streaming stage itself.
        owners = [
            name for name in (inventory_stage, stream_stage)
            if any(isinstance(item, dict) and item.get("path") == relative
                   for item in (stages.get(name) or {}).get("outs", []))
        ]
        if len(owners) != 1:
            raise ContractError(
                f"evidence must be a locked output of exactly one of {inventory_stage} "
                f"or {stream_stage}: {relative}"
            )
        entry = _lock_entry(stages.get(owners[0]), "outs", relative, owners[0])
        if _md5(path) != entry["md5"]:
            raise ContractError(f"current inventory evidence does not match the pipeline lock: {relative}")
        record = {"path": relative, "md5": entry["md5"]}
        if owners[0] != inventory_stage:
            record["stage"] = owners[0]
        evidence.append(record)
    if not evidence:
        raise ContractError("streaming release requires locked inventory/QC evidence")
    expected = {p.name for p in (repository_root / bids_dir).glob("sub-*.tar.zst")}
    items = archived_report.get("archives")
    if not isinstance(items, list) or len(items) != len(expected):
        raise ContractError("archived report must contain one result per subject archive")
    allowed_outcomes = {"valid", "valid_declared_gaps"} if allow_declared_gaps else {"valid"}
    names = []
    for item in items:
        if not isinstance(item, dict) or item.get("valid") is not True or item.get("outcome") not in allowed_outcomes:
            raise ContractError("every streamed archive must have a valid individual verdict")
        names.append(item.get("archive"))
    if set(names) != expected or len(set(names)) != len(names):
        raise ContractError("archived report subject identities do not match the archive set")
    if archived_report.get("participant_count") != len(expected):
        raise ContractError("archived report participant count does not match the archive set")
    participants_path = repository_root / bids_dir / "participants.tsv"
    if participants_path.is_symlink() or not participants_path.is_file():
        raise ContractError("streamed archive set requires participants.tsv")
    participants = [row.get("participant_id") for row in _read_qc_rows(participants_path)]
    subjects = {name.removesuffix(ARCHIVE_SUFFIX) for name in expected}
    if set(participants) != subjects or len(participants) != len(subjects):
        raise ContractError("participants.tsv must name every archived subject exactly once")
    if _dvc_directory_md5(repository_root / bids_dir) != archive["md5"]:
        raise ContractError("current archive directory MD5 does not match the stream output lock")
    validation_record: dict[str, object] = {
        "name": archive_validate_stage,
        "archive_set": {"path": bids_dir, "md5": validation["md5"]},
        "report_output": {"path": report_relative, "md5": report["md5"]},
    }
    if allow_declared_gaps:
        validation_record["allow_declared_gaps"] = True
    return {
        "lock": {"path": lock_relative, "sha256": _sha256(lock_path)},
        "streaming_stage": {"name": stream_stage, "archive_output": {"path": bids_dir, "md5": archive["md5"]}},
        "archived_validation_stage": validation_record,
        "inventory_stage": {"name": inventory_stage, "outputs": evidence},
    }


def verify_streaming_release_inputs(repository_root: Path, inputs_dir: Path) -> None:
    """Refuse publication if locked bytes changed after input preparation."""
    root = repository_root.absolute()
    path = inputs_dir / "bids-validation-evidence.json"
    if path.is_symlink() or not path.is_file():
        raise ContractError("prepared streaming evidence is missing or linked")
    evidence = json.loads(path.read_text(encoding="utf-8"))
    chain = evidence["dvc_chain"]
    stream = chain["streaming_stage"]
    validation = chain["archived_validation_stage"]
    inventory = chain["inventory_stage"]
    archive_path = stream["archive_output"]["path"]
    report_path, report = _validated_archived_report(
        root, validation["report_output"]["path"], archive_path, allow_relocation=True
    )
    current = _validated_streaming_chain(
        repository_root=root,
        pipeline_lock=chain["lock"]["path"],
        stream_stage=stream["name"],
        archive_validate_stage=validation["name"],
        inventory_stage=inventory["name"],
        bids_dir=_relative_path(archive_path, "archive source"),
        archived_report_path=report_path,
        archived_report=report,
        evidence_paths=[
            root / _relative_path(item["path"], "inventory source")
            for item in inventory["outputs"]
        ],
        allow_declared_gaps=bool(validation.get("allow_declared_gaps", False)),
    )
    if current != chain:
        raise ContractError("prepared streaming evidence no longer matches the producer lock")
    _verify_file_list_sources(root, inputs_dir, chain)


def _verify_file_list_sources(root: Path, inputs_dir: Path, chain: dict) -> None:
    """Require the publication file list to ship the bytes the evidence chain verified."""
    inputs = (inputs_dir if inputs_dir.is_absolute() else root / inputs_dir).relative_to(root).as_posix()
    archive = chain["streaming_stage"]["archive_output"]["path"]
    evidence = {item["path"] for item in chain["inventory_stage"]["outputs"]}
    evidence.add(chain["archived_validation_stage"]["report_output"]["path"])
    with (root / inputs / "files.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    for row in rows:
        source, destination = row["source_path"], row["path"]
        if destination.startswith("data/"):
            if source != f"{archive}/{destination.removeprefix('data/bids/')}" or not destination.startswith("data/bids/"):
                raise ContractError(f"file list ships data from outside the locked archive set: {destination}")
        elif source not in evidence and source.rpartition("/")[0] != inputs and row["role"] != "clinical":
            raise ContractError(f"file list ships unverified evidence: {destination}")
    if missing := evidence - {row["source_path"] for row in rows}:
        raise ContractError(f"file list omits locked evidence: {sorted(missing)}")


def build_archived_bids_inputs(
    *,
    repository_root: Path,
    bids_dir: str,
    release_id: str,
    dataset_id: str,
    modality: str,
    method_git_rev: str,
    data_class: str,
    source_profiles: list[str],
    clinical_files: list[str],
    bids_validator_report: str | None = None,
    live_bids_validator_report: str | None = None,
    archived_bids_validator_report: str | None = None,
    archive_validate_stage: str | None = None,
    pipeline_lock: str = "",
    validate_stage: str,
    compress_stage: str,
    output_dir: Path,
    subject_limit: int = 0,
    session_id: str = "",
    metadata_files: list[str] | None = None,
    qc_files: list[str] | None = None,
    acquisition_audit_report: str | None = None,
    acquisition_audit_tsv: str | None = None,
    acquisition_audit_stage: str | None = None,
    allow_declared_gaps: bool = False,
    streaming: bool = False,
    inventory_stage: str = "",
) -> dict[str, int]:
    """Create template JSON and TSV inputs consumed by ``build_release``."""

    if not RELEASE_ID_RE.fullmatch(release_id):
        raise ContractError("release_id has an invalid immutable release ID")
    if not dataset_id:
        raise ContractError("dataset_id must be non-empty")
    if modality not in MODALITIES:
        raise ContractError(f"unsupported release modality: {modality!r}")
    if not GIT_REV_RE.fullmatch(method_git_rev):
        raise ContractError("method_git_rev must be a full 40-character Git SHA")
    if data_class not in DATA_CLASS_RANK:
        raise ContractError(f"unsupported data class: {data_class!r}")
    if not source_profiles or any(not profile for profile in source_profiles):
        raise ContractError("at least one non-empty source profile is required")
    if subject_limit < 0:
        raise ContractError("subject_limit must be >= 0")
    if "\t" in session_id or "\n" in session_id:
        raise ContractError("session_id must not contain tabs or newlines")
    if live_bids_validator_report is None:
        live_bids_validator_report = bids_validator_report
    if not live_bids_validator_report and not streaming:
        raise ContractError("live_bids_validator_report is required")
    if streaming and (live_bids_validator_report or validate_stage or session_id or acquisition_audit_report or acquisition_audit_tsv or acquisition_audit_stage):
        raise ContractError("streaming releases require archived validation and per-scan sessions, without live-tree or acquisition gates")
    if streaming and (not inventory_stage or not qc_files):
        raise ContractError("streaming release requires inventory_stage and qc_files")
    if not archived_bids_validator_report:
        raise ContractError("archived_bids_validator_report is required")
    if not archive_validate_stage:
        raise ContractError("archive_validate_stage is required")

    repository_root = repository_root.absolute()
    bids_dir = _relative_path(bids_dir, "bids_dir")
    source_dir = repository_root / bids_dir
    if source_dir.is_symlink() or not source_dir.is_dir():
        raise ContractError(f"BIDS archive directory is missing or linked: {bids_dir}")
    output_dir = output_dir.absolute()
    if output_dir.exists():
        raise ContractError(f"release input directory already exists: {output_dir}")
    try:
        output_dir.relative_to(repository_root)
    except ValueError as error:
        raise ContractError("release input directory must be inside repository_root") from error
    live_report_path, live_report = (None, {}) if streaming else _validated_bids_report(
        repository_root, live_bids_validator_report, allow_declared_gaps
    )
    archived_report_path, archived_report = _validated_archived_report(
        repository_root, archived_bids_validator_report, bids_dir, allow_relocation=streaming
    )
    dvc_chain = {} if streaming else _validated_dvc_chain(
        repository_root=repository_root,
        pipeline_lock=pipeline_lock,
        validate_stage=validate_stage,
        compress_stage=compress_stage,
        bids_dir=bids_dir,
        live_report_path=live_report_path,
        live_report=live_report,
        archived_report_path=archived_report_path,
        archived_report=archived_report,
        archive_validate_stage=archive_validate_stage,
        acquisition_audit_report=acquisition_audit_report,
        acquisition_audit_tsv=acquisition_audit_tsv,
        acquisition_audit_stage=acquisition_audit_stage,
        expected_dataset=dataset_id,
    )

    payload_files: list[Path] = []
    archives: list[Path] = []
    for path in sorted(source_dir.rglob("*")):
        if path.is_symlink():
            raise ContractError(f"BIDS archive source contains a symlink: {path}")
        if not path.is_file():
            continue
        if path.name.startswith("sub-") and path.name.endswith(ARCHIVE_SUFFIX):
            archives.append(path)
        else:
            payload_files.append(path)
    if archived_report.get("archive_count") != len(archives):
        raise ContractError(
            "archived BIDS validator report archive_count does not match the locked archive set"
        )
    if subject_limit:
        archives = archives[:subject_limit]
    if not archives:
        raise ContractError("BIDS archive directory contains no subject archives")
    payload_files.extend(archives)

    normalized_clinical: list[Path] = []
    clinical_names: set[str] = set()
    for value in clinical_files:
        relative = _relative_path(value, "clinical_file")
        path = repository_root / relative
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"clinical source is missing or linked: {relative}")
        if path.name in clinical_names:
            raise ContractError(f"duplicate clinical basename: {path.name}")
        clinical_names.add(path.name)
        normalized_clinical.append(path)

    normalized_metadata: list[tuple[Path, str]] = []
    metadata_destinations: set[str] = set()
    for value in metadata_files or []:
        source, separator, destination = value.partition("=")
        if not separator:
            raise ContractError("metadata_file must be SOURCE=DEST")
        source_relative = _relative_path(source, "metadata_file source")
        source_path = repository_root / source_relative
        if source_path.is_symlink() or not source_path.is_file():
            raise ContractError(f"metadata source is missing or linked: {source_relative}")
        destination_relative = _relative_path(destination, "metadata_file destination")
        parts = PurePosixPath(destination_relative).parts
        if not parts or parts[0] != "metadata":
            raise ContractError(
                f"metadata_file destination must live under metadata/: {destination_relative}"
            )
        if destination_relative.startswith("metadata/qc/"):
            raise ContractError(
                "metadata_file destination under metadata/qc/ is reserved for generated QC evidence"
            )
        if destination_relative in metadata_destinations:
            raise ContractError(f"duplicate metadata destination: {destination_relative}")
        metadata_destinations.add(destination_relative)
        normalized_metadata.append((source_path, destination_relative))

    # QC tables are a separate input class rather than general metadata. A
    # source-only value gets a deterministic metadata/qc/ basename; SOURCE=DEST
    # is also accepted when callers need to disambiguate duplicate basenames.
    normalized_qc: list[tuple[Path, str]] = []
    qc_destinations: set[str] = set()
    qc_rows_by_destination: dict[str, list[dict[str, str]]] = {}
    for value in qc_files or []:
        source, separator, destination = value.partition("=")
        if separator:
            source_relative = _relative_path(source, "qc_file source")
            destination_relative = _relative_path(destination, "qc_file destination")
        else:
            source_relative = _relative_path(value, "qc_file source")
            destination_relative = f"metadata/qc/{Path(source_relative).name}"
        source_path = repository_root / source_relative
        if source_path.is_symlink() or not source_path.is_file():
            raise ContractError(f"QC source is missing or linked: {source_relative}")
        if not destination_relative.startswith("metadata/qc/"):
            raise ContractError(
                "qc_file destination must live under metadata/qc/: "
                f"{destination_relative}"
            )
        if destination_relative in {
            BIDS_VALIDATOR_REPORT_DESTINATION,
            LIVE_BIDS_VALIDATOR_REPORT_DESTINATION,
            BIDS_VALIDATION_EVIDENCE_DESTINATION,
            ARCHIVE_SESSION_INVENTORY_DESTINATION,
        }:
            raise ContractError(
                "qc_file destination is reserved for generated QC evidence: "
                f"{destination_relative}"
            )
        if destination_relative in qc_destinations:
            raise ContractError(f"duplicate QC destination: {destination_relative}")
        try:
            validate_qc_table(source_path)
        except QcTableError as error:
            raise ContractError(f"invalid QC table {source_relative}: {error}") from error
        qc_destinations.add(destination_relative)
        qc_rows_by_destination[destination_relative] = _read_qc_rows(source_path)
        normalized_qc.append((source_path, destination_relative))

    normalized_audit: list[tuple[Path, str]] = []
    if acquisition_audit_report and acquisition_audit_tsv:
        for source_relative, expected_suffix in (
            (acquisition_audit_report, ".json"),
            (acquisition_audit_tsv, ".tsv"),
        ):
            source_relative = _relative_path(
                source_relative, "acquisition audit source"
            )
            source_path = repository_root / source_relative
            if source_path.is_symlink() or not source_path.is_file():
                raise ContractError(
                    f"acquisition audit source is missing or linked: {source_relative}"
                )
            if source_path.suffix != expected_suffix:
                raise ContractError(
                    f"acquisition audit source must end in {expected_suffix}: "
                    f"{source_relative}"
                )
            destination = f"metadata/qc/{source_path.name}"
            if destination in qc_destinations or destination in {
                BIDS_VALIDATOR_REPORT_DESTINATION,
                LIVE_BIDS_VALIDATOR_REPORT_DESTINATION,
                BIDS_VALIDATION_EVIDENCE_DESTINATION,
                ARCHIVE_SESSION_INVENTORY_DESTINATION,
            }:
                raise ContractError(
                    f"duplicate or reserved acquisition audit destination: {destination}"
                )
            normalized_audit.append((source_path, destination))

    release_asset_paths = {
        f"data/bids/{archive.relative_to(source_dir).as_posix()}" for archive in archives
    }
    for destination, rows in qc_rows_by_destination.items():
        for row in rows:
            if row["source_dataset"].strip() != dataset_id:
                raise ContractError(
                    f"QC table {destination} contains source_dataset {row['source_dataset']!r}, "
                    f"expected {dataset_id!r}"
                )
            if row["status"].strip() == "included" and row["release_asset_path"].strip() not in release_asset_paths:
                raise ContractError(
                    f"QC table {destination} names an included asset outside this release: "
                    f"{row['release_asset_path']!r}"
                )

    if qc_rows_by_destination:
        included_assets = {
            row["release_asset_path"].strip()
            for rows in qc_rows_by_destination.values()
            for row in rows
            if row["status"].strip() == "included"
        }
        if included_assets != release_asset_paths:
            raise ContractError(
                "QC table must cover every released subject archive "
                "(unapproved or excluded archive present)"
            )

    if streaming:
        dvc_chain = _validated_streaming_chain(
            repository_root=repository_root, pipeline_lock=pipeline_lock,
            stream_stage=compress_stage, archive_validate_stage=archive_validate_stage,
            inventory_stage=inventory_stage, bids_dir=bids_dir,
            archived_report_path=archived_report_path, archived_report=archived_report,
            evidence_paths=[p for p, _ in normalized_qc] + [p for p, _ in normalized_metadata],
            allow_declared_gaps=allow_declared_gaps,
        )

    archive_evidence = [
        {
            "archive_path": f"data/bids/{archive.relative_to(source_dir).as_posix()}",
            "sha256": _sha256(archive),
            "size_bytes": archive.stat().st_size,
        }
        for archive in archives
    ]
    sessions_by_asset: dict[str, set[str]] = {}
    for rows in qc_rows_by_destination.values():
        for row in rows:
            if row["status"] == "included" and row["session_id"]:
                sessions_by_asset.setdefault(row["release_asset_path"], set()).add(row["session_id"])

    output_dir.mkdir(parents=True)
    _write_json(
        output_dir / "bids-validation-evidence.json",
        {
            "archive_set": archive_evidence,
            "dvc_chain": dvc_chain,
            "method_git_rev": method_git_rev,
            "schema_version": 1,
            "validation_scope": "bids_structural",
            "validator_report": {
                "outcome": "valid",
                "path": BIDS_VALIDATOR_REPORT_DESTINATION,
                "sha256": _sha256(archived_report_path),
                "valid": True,
                **(
                    {
                        "declared_gap_archives": sum(
                            1
                            for item in archived_report.get("archives", [])  # type: ignore[union-attr]
                            if isinstance(item, dict) and item.get("outcome") == "valid_declared_gaps"
                        )
                    }
                    if allow_declared_gaps
                    else {}
                ),
            },
            **({} if streaming else {"live_validator_report": (
                {
                    "outcome": "valid",
                    "path": LIVE_BIDS_VALIDATOR_REPORT_DESTINATION,
                    "sha256": _sha256(live_report_path),
                    "valid": True,
                }
                if live_report.get("outcome") == "valid"
                else {
                    "declared_gap_errors": _error_count(live_report),
                    "outcome": "valid_declared_gaps",
                    "path": LIVE_BIDS_VALIDATOR_REPORT_DESTINATION,
                    "sha256": _sha256(live_report_path),
                    "valid": True,
                }
            )}),
        },
    )
    _write_json(
        output_dir / "archive-session-inventory.json",
        {
            "archives": [
                {
                    "archive_path": item["archive_path"],
                    "session_id": session_id,
                    "subject_id": archive.name[: -len(ARCHIVE_SUFFIX)],
                    **({"sessions": sorted(sessions_by_asset.get(item["archive_path"], set()))} if streaming else {}),
                }
                for archive, item in zip(archives, archive_evidence, strict=True)
            ],
            "session_assignment": {
                "source": "locked_scan_inventory" if streaming else "caller_declared_uniform_label",
                "value": session_id,
            },
            "longitudinal_coverage": "not_established_from_subject_archives",
            "schema_version": 1,
        },
    )
    with (output_dir / "files.tsv").open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(
            file_obj,
            fieldnames=("source_path", "path", "role"),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for source in sorted(payload_files):
            relative = source.relative_to(source_dir).as_posix()
            writer.writerow(
                {
                    "source_path": source.relative_to(repository_root).as_posix(),
                    "path": f"data/bids/{relative}",
                    "role": "data",
                }
            )
        for source in sorted(normalized_clinical):
            writer.writerow(
                {
                    "source_path": source.relative_to(repository_root).as_posix(),
                    "path": f"metadata/clinical/{source.name}",
                    "role": "clinical",
                }
            )
        for source, destination in sorted(normalized_metadata, key=lambda item: item[1]):
            writer.writerow(
                {
                    "source_path": source.relative_to(repository_root).as_posix(),
                    "path": destination,
                    "role": "metadata",
                }
            )
        for source, destination in sorted(normalized_qc, key=lambda item: item[1]):
            writer.writerow(
                {
                    "source_path": source.relative_to(repository_root).as_posix(),
                    "path": destination,
                    "role": "qc",
                }
            )
        for source, destination in normalized_audit:
            writer.writerow(
                {
                    "source_path": source.relative_to(repository_root).as_posix(),
                    "path": destination,
                    "role": "qc",
                }
            )
        for source, destination in (
            (archived_report_path, BIDS_VALIDATOR_REPORT_DESTINATION),
            *(((live_report_path, LIVE_BIDS_VALIDATOR_REPORT_DESTINATION),) if not streaming else ()),
            (output_dir / "bids-validation-evidence.json", BIDS_VALIDATION_EVIDENCE_DESTINATION),
            (output_dir / "archive-session-inventory.json", ARCHIVE_SESSION_INVENTORY_DESTINATION),
        ):
            writer.writerow(
                {
                    "source_path": source.relative_to(repository_root).as_posix(),
                    "path": destination,
                    "role": "qc",
                }
            )

    with (output_dir / "assets.tsv").open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(
            file_obj,
            fieldnames=(
                "path",
                "asset_kind",
                "subject_id",
                "session_id",
                "source_dataset",
                "modality",
                "representation",
            ),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for archive in archives:
            relative = archive.relative_to(source_dir).as_posix()
            writer.writerow(
                {
                    "path": f"data/bids/{relative}",
                    "asset_kind": "subject_archive",
                    "subject_id": archive.name[: -len(ARCHIVE_SUFFIX)],
                    "session_id": session_id,
                    "source_dataset": dataset_id,
                    "modality": modality,
                    "representation": "bids-archive",
                }
            )

    template = {
        "schema_version": 1,
        "release_id": release_id,
        "producer_repository": "datasets",
        "product_type": "bids",
        "method_git_rev": method_git_rev,
        "dvc_output_path": f"output/releases/{release_id}",
        "data_class": data_class,
        "push_allowed": data_class == "public_sync",
        "dataset_ids": [dataset_id],
        "upstream_products": [],
        "source_profiles": source_profiles,
        "restore_set_ids": [],
        "modality": modality,
        "representation": "bids-archive",
        "qc_policy": {
            "policy_id": (
                "bids-structural-and-acquisition-audit-bound-v1"
                if normalized_audit
                else "bids-structural-validation-bound-v1"
            ),
            "decision": "applied",
            "evidence": [
                ARCHIVE_SESSION_INVENTORY_DESTINATION,
                BIDS_VALIDATION_EVIDENCE_DESTINATION,
                BIDS_VALIDATOR_REPORT_DESTINATION,
                *([LIVE_BIDS_VALIDATOR_REPORT_DESTINATION] if not streaming else []),
                *(destination for _source, destination in normalized_qc),
                *(destination for _source, destination in normalized_audit),
            ],
        },
        "asset_index_schema_version": 1,
        "path_root": ".",
    }
    _write_json(output_dir / "release-template.json", template)
    return {
        "subject_count": len(archives),
        "payload_file_count": len(payload_files),
        "clinical_file_count": len(normalized_clinical),
        "metadata_file_count": len(normalized_metadata),
        "qc_file_count": (3 if streaming else 4) + len(normalized_qc) + len(normalized_audit),
    }


def main() -> int:
    if sys.argv[1:2] == ["verify-streaming"]:
        parser = argparse.ArgumentParser(description="Verify prepared streaming evidence against locked source bytes.")
        parser.add_argument("--repository-root", type=Path, default=Path.cwd())
        parser.add_argument("--inputs-dir", type=Path, required=True)
        args = parser.parse_args(sys.argv[2:])
        try:
            verify_streaming_release_inputs(args.repository_root, args.inputs_dir)
        except (ContractError, OSError, ValueError, KeyError, TypeError) as error:
            parser.exit(1, f"streaming release evidence verification failed: {error}\n")
        print("Prepared streaming evidence matches the locked source bytes.")
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--bids-dir", required=True)
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--modality", required=True, choices=sorted(MODALITIES))
    parser.add_argument("--method-git-rev", required=True)
    parser.add_argument("--data-class", default="local_only", choices=sorted(DATA_CLASS_RANK))
    parser.add_argument("--source-profile", action="append", required=True)
    parser.add_argument("--clinical-file", action="append", default=[])
    parser.add_argument(
        "--bids-validator-report",
        required=False,
        help="validated live-tree BIDS report used as the pre-compression gate",
    )
    parser.add_argument(
        "--archived-bids-validator-report",
        required=True,
        help="validated report for the compressed archive artifact",
    )
    parser.add_argument("--pipeline-lock", required=True)
    parser.add_argument("--validate-stage", default="")
    parser.add_argument("--compress-stage", required=True)
    parser.add_argument("--archive-validate-stage", required=True)
    parser.add_argument("--streaming", action="store_true", help="bind a streaming producer to archived validation without a live-tree gate")
    parser.add_argument("--inventory-stage", default="")
    parser.add_argument(
        "--metadata-file",
        action="append",
        default=[],
        help="additional non-imaging file, SOURCE=DEST with DEST under metadata/",
    )
    parser.add_argument(
        "--qc-file",
        action="append",
        default=[],
        help=(
            "validated acquisition-QC TSV, SOURCE or SOURCE=metadata/qc/DEST; "
            "source-only values use the source basename"
        ),
    )
    parser.add_argument(
        "--session-id",
        default="",
        help="BIDS session label recorded for every subject archive (e.g. ses-M000)",
    )
    parser.add_argument("--acquisition-audit-report")
    parser.add_argument("--acquisition-audit-tsv")
    parser.add_argument("--acquisition-audit-stage")
    parser.add_argument(
        "--allow-declared-gaps",
        action="store_true",
        help=(
            "accept a live report whose only errors are required keys the sidecars "
            "declare missing (Recon/TimingMetadataMissing); recorded as valid_declared_gaps"
        ),
    )
    parser.add_argument("--subject-limit", type=int, default=0)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = build_archived_bids_inputs(
            repository_root=args.repository_root,
            bids_dir=args.bids_dir,
            release_id=args.release_id,
            dataset_id=args.dataset_id,
            modality=args.modality,
            method_git_rev=args.method_git_rev,
            data_class=args.data_class,
            source_profiles=args.source_profile,
            clinical_files=args.clinical_file,
            bids_validator_report=args.bids_validator_report,
            archived_bids_validator_report=args.archived_bids_validator_report,
            pipeline_lock=args.pipeline_lock,
            validate_stage=args.validate_stage,
            compress_stage=args.compress_stage,
            archive_validate_stage=args.archive_validate_stage,
            output_dir=args.output_dir,
            subject_limit=args.subject_limit,
            session_id=args.session_id,
            metadata_files=args.metadata_file,
            qc_files=args.qc_file,
            acquisition_audit_report=args.acquisition_audit_report,
            acquisition_audit_tsv=args.acquisition_audit_tsv,
            acquisition_audit_stage=args.acquisition_audit_stage,
            allow_declared_gaps=args.allow_declared_gaps,
            streaming=args.streaming,
            inventory_stage=args.inventory_stage,
        )
    except ContractError as error:
        parser.exit(1, f"failed to build archived-BIDS release inputs: {error}\n")
    print(
        f"built release inputs: {args.output_dir.absolute()} "
        f"({result['subject_count']} subjects, {result['clinical_file_count']} clinical files)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
