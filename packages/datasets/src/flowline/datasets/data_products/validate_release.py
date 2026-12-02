#!/usr/bin/env python3
"""Validate a materialized BIDS, clinical or derivative data-product release.

Release schema v1 covers BIDS and derivative products. v2 adds the datasets-owned
`clinical` product type and asset index v2 (contracts/data-product-assets-v2.md).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import stat
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

CANDIDATE_KEYS = {"stage", "open_unknowns", "derived_after_conversion", "candidate_participant_count", "candidate_session_count", "candidate_acquisition_count", "candidate_visit_count", "selected_participant_count", "selected_session_count", "selected_acquisition_count", "selected_visit_count"}

RELEASE_KEYS = {
    "schema_version",
    "release_id",
    "producer_repository",
    "product_type",
    "method_git_rev",
    "dvc_output_path",
    "data_class",
    "push_allowed",
    "dataset_ids",
    "upstream_products",
    "source_profiles",
    "restore_set_ids",
    "modality",
    "representation",
    "qc_policy",
    "asset_index_schema_version",
    "path_root",
    "inventory_sha256",
    "subject_count",
    "session_count",
    "asset_count",
}
UPSTREAM_KEYS = {
    "release_id",
    "producer_repository",
    "product_type",
    "git_rev",
    "dvc_hash",
    "data_class",
}
QC_POLICY_KEYS = {"policy_id", "decision", "evidence"}
INVENTORY_KEYS = {"schema_version", "release_id", "files"}
INVENTORY_FILE_KEYS = {"path", "role", "size_bytes", "sha256"}
ASSET_INDEX_COLUMNS = {
    "path",
    "asset_kind",
    "subject_id",
    "session_id",
    "source_dataset",
    "modality",
    "representation",
}

RELEASE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*[a-z0-9]$")
GIT_REV_RE = re.compile(r"^[0-9a-f]{40}$")
DVC_HASH_RE = re.compile(r"^[0-9a-f]{32,64}(?:\.dir)?$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# v1 pairing, kept for consumers that import it; use PRODUCT_TYPES_BY_VERSION.
PRODUCER_PRODUCT_TYPES = {"datasets": "bids", "preprocessing": "derivative"}
PRODUCT_TYPES_BY_VERSION = {
    1: {"datasets": {"bids"}, "preprocessing": {"derivative"}},
    2: {"datasets": {"bids", "clinical"}, "preprocessing": {"derivative"}},
    3: {"datasets": {"bids", "clinical", "candidate-set"}, "preprocessing": {"derivative", "candidate-set"}, "training": {"candidate-set"}},
}
DATA_CLASS_RANK = {"public_sync": 0, "local_only": 1, "mixed_sensitive": 2}
MODALITIES = {"t1", "pet", "dwi", "multimodal"}
MODALITIES_BY_VERSION = {1: MODALITIES, 2: MODALITIES | {"clinical"}, 3: MODALITIES | {"clinical"}}
INVENTORY_ROLES = {"data", "asset_index", "clinical", "qc", "metadata"}
ASSET_KINDS = {"image", "subject_archive", "tensor", "table"}
BIDS_ROOT_SUPPORT_FILES = {
    "CHANGES",
    "LICENSE",
    "README",
    "dataset_description.json",
    "participants.json",
    "participants.tsv",
}


class ContractError(ValueError):
    """A release violates the versioned cross-repository contract."""


def _load_json(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError as error:
        raise ContractError(f"missing required file: {path}") from error
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ContractError(f"invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"{path} must contain a JSON object")
    return value, raw


def _require_exact_keys(value: dict[str, Any], expected: set[str], context: str) -> None:
    missing = sorted(expected - value.keys())
    extra = sorted(value.keys() - expected)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"unknown={extra}")
        raise ContractError(f"{context} has invalid fields: {', '.join(details)}")


def _require_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{context} must be a non-empty string")
    return value


def _require_string_list(value: Any, context: str, *, nonempty: bool = False) -> list[str]:
    if not isinstance(value, list):
        raise ContractError(f"{context} must be a list")
    if nonempty and not value:
        raise ContractError(f"{context} must not be empty")
    strings = [_require_string(item, f"{context}[{index}]") for index, item in enumerate(value)]
    if len(strings) != len(set(strings)):
        raise ContractError(f"{context} must not contain duplicates")
    return strings


def _require_nonnegative_int(value: Any, context: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError(f"{context} must be an integer >= {minimum}")
    return value


def _validate_relative_path(value: Any, context: str, *, roots: set[str]) -> str:
    path_text = _require_string(value, context)
    if "\\" in path_text:
        raise ContractError(f"{context} must use POSIX separators: {path_text!r}")
    raw_parts = path_text.split("/")
    path = PurePosixPath(path_text)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in raw_parts):
        raise ContractError(f"{context} must be a normalized release-relative path: {path_text!r}")
    if not path.parts or path.parts[0] not in roots:
        raise ContractError(f"{context} must be under one of {sorted(roots)}: {path_text!r}")
    return path.as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_regular_unlinked_file(release_dir: Path, relative_path: str) -> Path:
    current = release_dir
    for component in PurePosixPath(relative_path).parts:
        current = current / component
        if current.is_symlink():
            raise ContractError(f"release path must not traverse a symlink: {relative_path}")
    if not current.is_file():
        raise ContractError(f"inventory path is not a regular file: {relative_path}")
    return current


def _validate_physical_tree(
    release_dir: Path,
    inventory: dict[str, dict[str, Any]],
) -> None:
    """Require the release tree to be precisely its metadata and inventory."""

    expected_files = set(inventory) | {"release.json", "inventory.json"}
    actual_files: set[str] = set()
    directories = [release_dir]
    while directories:
        directory = directories.pop()
        try:
            entries = sorted(directory.iterdir(), key=lambda entry: entry.name)
        except OSError as error:
            raise ContractError(f"cannot inspect release directory: {directory}") from error
        if directory != release_dir and not entries:
            relative = directory.relative_to(release_dir).as_posix()
            raise ContractError(f"release contains an empty directory: {relative}")
        for entry in entries:
            relative = entry.relative_to(release_dir).as_posix()
            try:
                entry_stat = entry.lstat()
            except OSError as error:
                raise ContractError(f"cannot inspect release entry: {relative}") from error
            mode = entry_stat.st_mode
            if stat.S_ISLNK(mode):
                raise ContractError(f"release contains a symlink: {relative}")
            if stat.S_ISDIR(mode):
                directories.append(entry)
            elif stat.S_ISREG(mode):
                actual_files.add(relative)
            else:
                raise ContractError(f"release contains a special entry: {relative}")

    missing = sorted(expected_files - actual_files)
    extra = sorted(actual_files - expected_files)
    if missing or extra:
        raise ContractError(
            f"release physical tree does not match inventory: missing={missing}, extra={extra}"
        )


def _product_type_allowed(producer: Any, product_type: Any, schema_version: int) -> bool:
    return product_type in PRODUCT_TYPES_BY_VERSION[schema_version].get(producer, set())


def _validate_upstream_products(release: dict[str, Any]) -> list[dict[str, Any]]:
    upstream = release["upstream_products"]
    if not isinstance(upstream, list):
        raise ContractError("release.upstream_products must be a list")
    seen: set[tuple[str, str]] = set()
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(upstream):
        context = f"release.upstream_products[{index}]"
        if not isinstance(item, dict):
            raise ContractError(f"{context} must be an object")
        _require_exact_keys(item, UPSTREAM_KEYS, context)
        release_id = _require_string(item["release_id"], f"{context}.release_id")
        producer = item["producer_repository"]
        product_type = item["product_type"]
        if not _product_type_allowed(producer, product_type, release["schema_version"]):
            raise ContractError(
                f"{context} has invalid producer/product pair: {producer!r}/{product_type!r}"
            )
        git_rev = _require_string(item["git_rev"], f"{context}.git_rev")
        if not GIT_REV_RE.fullmatch(git_rev):
            raise ContractError(f"{context}.git_rev must be a full 40-character Git SHA")
        dvc_hash = _require_string(item["dvc_hash"], f"{context}.dvc_hash")
        if not DVC_HASH_RE.fullmatch(dvc_hash):
            raise ContractError(f"{context}.dvc_hash has an invalid content-hash form")
        data_class = item["data_class"]
        if data_class not in DATA_CLASS_RANK:
            raise ContractError(f"{context}.data_class is invalid: {data_class!r}")
        identity = (producer, release_id)
        if identity in seen:
            raise ContractError(f"duplicate upstream product: {producer}/{release_id}")
        seen.add(identity)
        normalized.append(item)
    return normalized


def _validate_release_metadata(release: dict[str, Any]) -> None:
    candidate = release.get("product_type") == "candidate-set"
    _require_exact_keys(release, (RELEASE_KEYS - {"subject_count", "session_count"} | CANDIDATE_KEYS) if candidate else RELEASE_KEYS, "release.json")
    schema_version = release["schema_version"]
    if type(schema_version) is not int or schema_version not in PRODUCT_TYPES_BY_VERSION:
        raise ContractError("release.schema_version must be 1, 2 or 3")
    release_id = _require_string(release["release_id"], "release.release_id")
    if candidate and (schema_version != 3 or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*-c[1-9][0-9]*", release_id)):
        raise ContractError("candidate-set requires schema v3 and a c-series release ID")
    if not RELEASE_ID_RE.fullmatch(release_id):
        raise ContractError("release.release_id must contain only lowercase letters, numbers, '.', '_' or '-'")

    producer = release["producer_repository"]
    product_type = release["product_type"]
    if not _product_type_allowed(producer, product_type, schema_version):
        raise ContractError(f"invalid producer/product pair: {producer!r}/{product_type!r}")

    method_git_rev = _require_string(release["method_git_rev"], "release.method_git_rev")
    if not GIT_REV_RE.fullmatch(method_git_rev):
        raise ContractError("release.method_git_rev must be a full 40-character Git SHA")
    expected_output = f"output/releases/{release_id}"
    if release["dvc_output_path"] != expected_output:
        raise ContractError(f"release.dvc_output_path must be {expected_output!r}")

    data_class = release["data_class"]
    if data_class not in DATA_CLASS_RANK:
        raise ContractError(f"release.data_class is invalid: {data_class!r}")
    if type(release["push_allowed"]) is not bool:
        raise ContractError("release.push_allowed must be true or false")
    expected_push = data_class == "public_sync"
    if release["push_allowed"] is not expected_push:
        raise ContractError(
            f"release.push_allowed must be {str(expected_push).lower()} for {data_class}"
        )

    _require_string_list(release["dataset_ids"], "release.dataset_ids", nonempty=True)
    upstream = _validate_upstream_products(release)
    _require_string_list(release["source_profiles"], "release.source_profiles")
    _require_string_list(release["restore_set_ids"], "release.restore_set_ids")
    if candidate:
        if release["stage"] != {"datasets": "acquisition", "preprocessing": "preprocessing", "training": "cohort"}.get(producer):
            raise ContractError("candidate-set stage does not match producer")
        _require_string_list(release["open_unknowns"], "release.open_unknowns")
        if type(release["derived_after_conversion"]) is not bool:
            raise ContractError("candidate-set derived_after_conversion must be boolean")
        if release["modality"] == "clinical" and release["stage"] != "acquisition":
            raise ContractError("clinical candidate payload belongs to datasets acquisition")
        if release["modality"] == "clinical" and release["data_class"] == "public_sync":
            raise ContractError("clinical candidate evidence stays local without governance approval")
        if release["stage"] != "acquisition" and not any(item["product_type"] == "candidate-set" for item in upstream):
            raise ContractError("downstream candidate-set must pin an upstream candidate set")
        for unit in ("participant", "session", "acquisition", "visit"):
            total = _require_nonnegative_int(release[f"candidate_{unit}_count"], f"release.candidate_{unit}_count")
            selected = _require_nonnegative_int(release[f"selected_{unit}_count"], f"release.selected_{unit}_count")
            if selected > total:
                raise ContractError(f"selected_{unit}_count exceeds candidate_{unit}_count")
            if (
                (release["modality"] == "clinical" and unit in {"session", "acquisition"})
                or (release["modality"] != "clinical" and unit == "visit")
            ) and (total or selected):
                raise ContractError(f"candidate-set {unit} counts must be zero for {release['modality']}")
    if product_type == "derivative" and not any(
        item["producer_repository"] == "datasets" and item["product_type"] == "bids"
        for item in upstream
    ):
        raise ContractError("a derivative release must pin at least one datasets-owned BIDS release")
    if upstream:
        upstream_rank = max(DATA_CLASS_RANK[item["data_class"]] for item in upstream)
        if DATA_CLASS_RANK[data_class] < upstream_rank:
            raise ContractError("release.data_class is less restrictive than an upstream product")

    if release["modality"] not in MODALITIES_BY_VERSION[schema_version]:
        raise ContractError(f"release.modality is invalid: {release['modality']!r}")
    clinical = product_type == "clinical"
    if not candidate and clinical != (release["modality"] == "clinical"):
        raise ContractError("release.modality is 'clinical' exactly for a clinical product")
    if clinical and upstream:
        raise ContractError("a clinical release must not pin upstream products")
    _require_string(release["representation"], "release.representation")
    if release["asset_index_schema_version"] != schema_version:
        raise ContractError(f"release.asset_index_schema_version must be {schema_version}")
    if release["path_root"] != ".":
        raise ContractError("release.path_root must be '.'")
    inventory_sha = _require_string(release["inventory_sha256"], "release.inventory_sha256")
    if not SHA256_RE.fullmatch(inventory_sha):
        raise ContractError("release.inventory_sha256 must be a lowercase SHA-256 digest")
    # Clinical tables cover many subjects, so they carry no subject rows.
    if not candidate:
        _require_nonnegative_int(release["subject_count"], "release.subject_count", minimum=0 if clinical else 1)
        _require_nonnegative_int(release["session_count"], "release.session_count")
    _require_nonnegative_int(release["asset_count"], "release.asset_count", minimum=1)

    qc_policy = release["qc_policy"]
    if not isinstance(qc_policy, dict):
        raise ContractError("release.qc_policy must be an object")
    _require_exact_keys(qc_policy, QC_POLICY_KEYS, "release.qc_policy")
    _require_string(qc_policy["policy_id"], "release.qc_policy.policy_id")
    if qc_policy["decision"] not in {"applied", "not_applicable"}:
        raise ContractError("release.qc_policy.decision must be 'applied' or 'not_applicable'")
    evidence = _require_string_list(qc_policy["evidence"], "release.qc_policy.evidence")
    for index, path in enumerate(evidence):
        _validate_relative_path(path, f"release.qc_policy.evidence[{index}]", roots={"metadata"})
        if not path.startswith("metadata/qc/"):
            raise ContractError("QC evidence paths must be under metadata/qc/")
    if qc_policy["decision"] == "applied" and not evidence:
        raise ContractError("an applied QC policy must name at least one evidence file")
    if qc_policy["decision"] == "not_applicable" and evidence:
        raise ContractError("a not-applicable QC policy must have an empty evidence list")


def _validate_inventory(
    release_dir: Path,
    release: dict[str, Any],
    inventory: dict[str, Any],
    *,
    check_content: bool,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, dict[str, Any]]:
    _require_exact_keys(inventory, INVENTORY_KEYS, "inventory.json")
    if inventory["schema_version"] != 1:
        raise ContractError("inventory.schema_version must be 1")
    if inventory["release_id"] != release["release_id"]:
        raise ContractError("inventory.release_id does not match release.release_id")
    files = inventory["files"]
    if not isinstance(files, list) or len(files) < 2:
        raise ContractError("inventory.files must contain the asset index and at least one data file")

    by_path: dict[str, dict[str, Any]] = {}
    ordered_paths: list[str] = []
    verified_files = 0
    verified_bytes = 0
    for index, entry in enumerate(files):
        context = f"inventory.files[{index}]"
        if not isinstance(entry, dict):
            raise ContractError(f"{context} must be an object")
        _require_exact_keys(entry, INVENTORY_FILE_KEYS, context)
        relative_path = _validate_relative_path(entry["path"], f"{context}.path", roots={"data", "metadata"})
        if relative_path in by_path:
            raise ContractError(f"duplicate inventory path: {relative_path}")
        role = entry["role"]
        if role not in INVENTORY_ROLES:
            raise ContractError(f"{context}.role is invalid: {role!r}")
        if relative_path.startswith("data/") and role != "data":
            raise ContractError(f"data path must use role 'data': {relative_path}")
        size_bytes = _require_nonnegative_int(entry["size_bytes"], f"{context}.size_bytes")
        expected_sha = _require_string(entry["sha256"], f"{context}.sha256")
        if not SHA256_RE.fullmatch(expected_sha):
            raise ContractError(f"{context}.sha256 must be a lowercase SHA-256 digest")
        materialized = _require_regular_unlinked_file(release_dir, relative_path)
        actual_size = materialized.stat().st_size
        if actual_size != size_bytes:
            raise ContractError(
                f"size mismatch for {relative_path}: inventory={size_bytes}, actual={actual_size}"
            )
        if check_content:
            actual_sha = _sha256(materialized)
            if actual_sha != expected_sha:
                raise ContractError(
                    f"SHA-256 mismatch for {relative_path}: inventory={expected_sha}, actual={actual_sha}"
                )
            if progress is not None:
                verified_files += 1
                verified_bytes += size_bytes
                progress(verified_files, verified_bytes)
        by_path[relative_path] = entry
        ordered_paths.append(relative_path)
    if ordered_paths != sorted(ordered_paths):
        raise ContractError("inventory.files must be sorted by path for deterministic publication")
    asset_index = by_path.get("metadata/assets.tsv")
    if not asset_index or asset_index["role"] != "asset_index":
        raise ContractError("inventory must contain metadata/assets.tsv with role 'asset_index'")
    return by_path


def _validate_asset_index(
    release_dir: Path,
    release: dict[str, Any],
    inventory: dict[str, dict[str, Any]],
) -> None:
    index_path = release_dir / "metadata/assets.tsv"
    try:
        file_obj = index_path.open("r", encoding="utf-8", newline="")
    except FileNotFoundError as error:
        raise ContractError("missing required asset index: metadata/assets.tsv") from error
    with file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        columns = reader.fieldnames
        if columns is None:
            raise ContractError("metadata/assets.tsv has no header")
        if len(columns) != len(set(columns)):
            raise ContractError("metadata/assets.tsv has duplicate column names")
        missing = sorted(ASSET_INDEX_COLUMNS - set(columns))
        if missing:
            raise ContractError(f"metadata/assets.tsv is missing required columns: {missing}")
        rows = list(reader)
    if not rows:
        raise ContractError("metadata/assets.tsv must contain at least one asset")
    if release["product_type"] == "candidate-set" and (release["stage"] != "acquisition" or release["modality"] == "clinical"):
        clinical = release["modality"] == "clinical"
        payload_path = "data/metadata/visits.tsv" if clinical else "data/metadata/downstream-candidates.tsv"
        if len(release["dataset_ids"]) != 1 or {row["path"] for row in rows} != {payload_path}:
            raise ContractError("candidate-set requires one dataset and its canonical payload table")
        from flowline.datasets.data_products.candidate_payloads import (
            read_payload,
            validate_payload_counts,
        )
        validate_payload_counts(read_payload(release_dir / payload_path, release), release)
    if release["product_type"] == "candidate-set" and release["stage"] == "acquisition" and release["modality"] != "clinical":
        paths = {row["path"] for row in rows}
        if len(release["dataset_ids"]) != 1 or paths not in ({"data/metadata/candidates.tsv"}, {"data/metadata/candidates.tsv", "data/metadata/planning-evidence-v1.tsv"}):
            raise ContractError("acquisition candidate-set requires candidates.tsv and optional planning evidence")
        from flowline.datasets.data_products.candidate_rows import read_candidate_rows
        candidates = read_candidate_rows(release_dir / "data/metadata/candidates.tsv", release["dataset_ids"][0])
        if "data/metadata/planning-evidence-v1.tsv" in paths:
            from flowline.datasets.data_products.planning_evidence import read_evidence
            read_evidence(release_dir / "data/metadata/planning-evidence-v1.tsv", candidates)
        for prefix, chosen in (("candidate", candidates), ("selected", [row for row in candidates if row["selected"] == "true"])):
            counts = {
                "participant": len({row["participant_id"] for row in chosen}),
                "session": len({(row["participant_id"], row["session_id"]) for row in chosen}),
                "acquisition": len(chosen),
            }
            for unit, count in counts.items():
                if release[f"{prefix}_{unit}_count"] != count:
                    raise ContractError(f"release.{prefix}_{unit}_count differs from candidate rows")
    if release["schema_version"] == 3:
        archive_paths = [row["path"] for row in rows if row["asset_kind"] == "subject_archive"]
        if archive_paths:
            if inventory.get("metadata/archive-members.tsv", {}).get("role") != "metadata":
                raise ContractError("v3 archives require inventoried metadata/archive-members.tsv")
            from flowline.datasets.data_products.archive_members import validate_archive_members
            validate_archive_members(release_dir, archive_paths, check_content=False)

    asset_paths: set[str] = set()
    subjects: set[str] = set()
    sessions: set[tuple[str, str]] = set()
    source_datasets: set[str] = set()
    row_modalities: set[str] = set()
    row_representations: set[str] = set()
    for index, row in enumerate(rows, start=2):
        context = f"metadata/assets.tsv:{index}"
        relative_path = _validate_relative_path(row["path"], f"{context}:path", roots={"data"})
        if relative_path in asset_paths:
            raise ContractError(f"duplicate asset-index path: {relative_path}")
        asset_paths.add(relative_path)
        entry = inventory.get(relative_path)
        if not entry or entry["role"] != "data":
            raise ContractError(f"asset-index path is not inventoried as data: {relative_path}")
        asset_kind = _require_string(row["asset_kind"], f"{context}:asset_kind")
        if asset_kind not in ASSET_KINDS:
            raise ContractError(f"{context}:asset_kind is invalid: {asset_kind!r}")
        session = row["session_id"]
        if not isinstance(session, str):
            raise ContractError(f"{context}:session_id must be a string")
        if release["asset_index_schema_version"] >= 2 and asset_kind == "table" and row["subject_id"] == "":
            # Asset index v2: a cohort-level table names no single subject.
            if session:
                raise ContractError(f"{context}:session_id must be empty without a subject_id")
            subject = ""
        else:
            subject = _require_string(row["subject_id"], f"{context}:subject_id")
        if release["product_type"] == "candidate-set" and (
            asset_kind != "table" or not relative_path.startswith("data/metadata/")
        ):
            raise ContractError(f"{context}:candidate-set contains only metadata tables")
        if release["product_type"] == "clinical":
            if asset_kind != "table":
                raise ContractError(f"{context}:a clinical release contains only table assets")
            if not relative_path.startswith("data/clinical/"):
                raise ContractError(f"{context}:clinical assets must live under data/clinical/")
        source_dataset = _require_string(row["source_dataset"], f"{context}:source_dataset")
        modality = _require_string(row["modality"], f"{context}:modality")
        representation = _require_string(row["representation"], f"{context}:representation")
        if subject:
            subjects.add(subject)
        if session:
            sessions.add((subject, session))
        source_datasets.add(source_dataset)
        row_modalities.add(modality)
        row_representations.add(representation)

    if not source_datasets.issubset(set(release["dataset_ids"])):
        raise ContractError(
            "metadata/assets.tsv contains source_dataset values absent from release.dataset_ids: "
            f"{sorted(source_datasets - set(release['dataset_ids']))}"
        )
    if "clinical" in row_modalities and release["modality"] != "clinical":
        raise ContractError("asset-index modality 'clinical' is only valid in a clinical release")
    if release["modality"] != "multimodal" and row_modalities != {release["modality"]}:
        raise ContractError(
            f"asset-index modalities {sorted(row_modalities)} do not match release.modality={release['modality']!r}"
        )
    if row_representations != {release["representation"]}:
        raise ContractError(
            "asset-index representations do not match release.representation: "
            f"{sorted(row_representations)}"
        )
    counts = {"asset_count": len(rows)}
    if release["product_type"] != "candidate-set":
        counts.update(subject_count=len(subjects), session_count=len(sessions))
    for key, actual in counts.items():
        if release[key] != actual:
            raise ContractError(f"release.{key}={release[key]} but asset index contains {actual}")

    for evidence_path in release["qc_policy"]["evidence"]:
        entry = inventory.get(evidence_path)
        if not entry or entry["role"] != "qc":
            raise ContractError(f"QC evidence is not inventoried with role 'qc': {evidence_path}")

    data_paths = {path for path, entry in inventory.items() if entry["role"] == "data"}
    permitted_support = {
        path
        for path in data_paths
        if release["product_type"] == "bids"
        and release["representation"] == "bids-archive"
        and PurePosixPath(path).parent == PurePosixPath("data/bids")
        and PurePosixPath(path).name in BIDS_ROOT_SUPPORT_FILES
    }
    unindexed_data = sorted(data_paths - asset_paths - permitted_support)
    if unindexed_data:
        raise ContractError(
            f"inventoried data files are missing from metadata/assets.tsv: {unindexed_data}"
        )


def validate_release(
    release_dir: Path,
    *,
    check_content: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Validate *release_dir* and return its normalized release metadata.

    ``progress`` is called as ``progress(files_done, bytes_done)`` after each
    content-hashed file. Content verification rereads the whole release, which
    for a multi-hundred-gigabyte archive set is an hour of silence otherwise.
    """

    release_dir = release_dir.absolute()
    if release_dir.is_symlink():
        raise ContractError(f"release directory must not be a symlink: {release_dir}")
    if not release_dir.is_dir():
        raise ContractError(f"release directory does not exist: {release_dir}")
    release, _ = _load_json(release_dir / "release.json")
    inventory, inventory_raw = _load_json(release_dir / "inventory.json")
    _validate_release_metadata(release)
    inventory_sha = hashlib.sha256(inventory_raw).hexdigest()
    if release["inventory_sha256"] != inventory_sha:
        raise ContractError(
            "release.inventory_sha256 does not match inventory.json: "
            f"declared={release['inventory_sha256']}, actual={inventory_sha}"
        )
    inventory_by_path = _validate_inventory(
        release_dir,
        release,
        inventory,
        check_content=check_content,
        progress=progress,
    )
    _validate_physical_tree(release_dir, inventory_by_path)
    _validate_asset_index(release_dir, release, inventory_by_path)
    if check_content and release["schema_version"] == 3:
        import csv as _csv

        from flowline.datasets.data_products.archive_members import validate_archive_members
        with (release_dir / "metadata/assets.tsv").open(encoding="utf-8", newline="") as file_obj:
            archives = [row["path"] for row in _csv.DictReader(file_obj, delimiter="\t") if row["asset_kind"] == "subject_archive"]
        if archives:
            validate_archive_members(release_dir, archives, check_content=True)
    return release


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_dir", type=Path)
    parser.add_argument(
        "--no-content-hash",
        action="store_true",
        help="check structure, paths, inventory digest, and file sizes without hashing payload files",
    )
    args = parser.parse_args()
    try:
        release = validate_release(args.release_dir, check_content=not args.no_content_hash)
    except ContractError as error:
        parser.exit(1, f"invalid data-product release: {error}\n")
    print(
        f"valid: {release['release_id']} "
        f"({release['producer_repository']}/{release['product_type']}, "
        f"{release['asset_count']} assets, {release['data_class']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
