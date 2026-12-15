"""Contract v4 release validator with open modality registry.

Delegates v1-v3 releases unchanged to frozen ``validate_release.py`` and validates
v4 releases against ``contracts/modalities.tsv`` so new modalities (such as ASL
and fMRI) do not require editing frozen v1-v3 validators.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from flowline.datasets.data_products.modalities import registered_modalities
from flowline.datasets.data_products.validate_release import (
    ASSET_INDEX_COLUMNS,
    ASSET_KINDS,
    DATA_CLASS_RANK,
    GIT_REV_RE,
    INVENTORY_FILE_KEYS,
    INVENTORY_KEYS,
    INVENTORY_ROLES,
    PRODUCT_TYPES_BY_VERSION,
    QC_POLICY_KEYS,
    RELEASE_ID_RE,
    RELEASE_KEYS,
    SHA256_RE,
    ContractError,
    validate_release as validate_release_v1_to_v3,
)

PRODUCT_TYPES_V4 = PRODUCT_TYPES_BY_VERSION[3]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_dict(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise ContractError(f"missing required file: {path}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ContractError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ContractError(f"{path} must contain a JSON object")
    return data, raw


def validate_release_any_version(
    release_dir: Path,
    *,
    verify_content_hashes: bool = True,
    modalities_path: Path | None = None,
) -> dict[str, Any]:
    """Validate a v1, v2, v3, or v4 data-product release directory."""
    release_root = release_dir.absolute()
    release_doc, _ = _load_json_dict(release_root / "release.json")
    version = release_doc.get("schema_version")
    if version in (1, 2, 3):
        return validate_release_v1_to_v3(
            release_root, verify_content_hashes=verify_content_hashes
        )
    if version != 4:
        raise ContractError(f"unsupported release schema_version: {version!r}")

    missing = sorted(RELEASE_KEYS - release_doc.keys())
    extra = sorted(release_doc.keys() - RELEASE_KEYS)
    if missing or extra:
        raise ContractError(f"release.json invalid keys: missing={missing} extra={extra}")

    allowed_modalities = registered_modalities(modalities_path)
    modality = str(release_doc["modality"])
    if modality not in allowed_modalities:
        raise ContractError(
            f"release.json modality {modality!r} is not registered in modalities.tsv "
            f"(registered: {sorted(allowed_modalities)})"
        )

    release_id = str(release_doc["release_id"])
    if not RELEASE_ID_RE.fullmatch(release_id):
        raise ContractError(f"invalid release_id: {release_id!r}")
    producer = str(release_doc["producer_repository"])
    product_type = str(release_doc["product_type"])
    if producer not in PRODUCT_TYPES_V4 or product_type not in PRODUCT_TYPES_V4[producer]:
        raise ContractError(f"invalid producer/product_type pair: {producer!r}/{product_type!r}")
    if not GIT_REV_RE.fullmatch(str(release_doc["method_git_rev"])):
        raise ContractError("method_git_rev must be a 40-char lowercase hex SHA")
    data_class = str(release_doc["data_class"])
    if data_class not in DATA_CLASS_RANK:
        raise ContractError(f"invalid data_class: {data_class!r}")
    if data_class != "public_sync" and release_doc["push_allowed"] is True:
        raise ContractError("non-public data_class cannot set push_allowed=true")
    qc_policy = release_doc["qc_policy"]
    if not isinstance(qc_policy, dict) or set(qc_policy.keys()) != QC_POLICY_KEYS:
        raise ContractError("qc_policy must declare policy_id, decision, and evidence")

    inv_path = release_root / "inventory.json"
    inv_doc, inv_raw = _load_json_dict(inv_path)
    if set(inv_doc.keys()) != INVENTORY_KEYS:
        raise ContractError("inventory.json has invalid keys")
    if inv_doc.get("release_id") != release_id:
        raise ContractError("inventory.json release_id mismatch")
    inv_sha = hashlib.sha256(inv_raw).hexdigest()
    if inv_sha != release_doc["inventory_sha256"]:
        raise ContractError("release.json inventory_sha256 mismatch")

    files = inv_doc.get("files")
    if not isinstance(files, list) or not files:
        raise ContractError("inventory.json files must be a non-empty list")
    indexed_paths: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict) or set(entry.keys()) != INVENTORY_FILE_KEYS:
            raise ContractError("inventory.json entry has invalid keys")
        rel = str(entry["path"])
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise ContractError(f"inventory path escapes release root: {rel!r}")
        if entry["role"] not in INVENTORY_ROLES:
            raise ContractError(f"invalid inventory role: {entry['role']!r}")
        if not SHA256_RE.fullmatch(str(entry["sha256"])):
            raise ContractError(f"invalid sha256 for {rel!r}")
        full = release_root / rel
        if not full.is_file() or full.is_symlink():
            raise ContractError(f"missing or symlinked release file: {rel!r}")
        if full.stat().st_size != int(entry["size_bytes"]):
            raise ContractError(f"size mismatch for {rel!r}")
        if verify_content_hashes and _sha256_file(full) != entry["sha256"]:
            raise ContractError(f"sha256 mismatch for {rel!r}")
        indexed_paths.add(rel)

    assets_rel = "metadata/assets.tsv"
    if assets_rel not in indexed_paths:
        raise ContractError("inventory.json must include metadata/assets.tsv")
    assets_path = release_root / assets_rel
    asset_count = 0
    with assets_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or not ASSET_INDEX_COLUMNS.issubset(set(reader.fieldnames)):
            raise ContractError("metadata/assets.tsv missing required columns")
        for idx, row in enumerate(reader, start=2):
            asset_count += 1
            if row["asset_kind"] not in ASSET_KINDS:
                raise ContractError(f"assets.tsv:{idx}: invalid asset_kind {row['asset_kind']!r}")
            row_mod = (row.get("modality") or "").strip()
            if row_mod not in allowed_modalities:
                raise ContractError(
                    f"assets.tsv:{idx}: unregistered modality {row_mod!r}"
                )
            if row["path"] not in indexed_paths:
                raise ContractError(f"assets.tsv:{idx}: asset path not in inventory: {row['path']!r}")

    if asset_count != int(release_doc["asset_count"]):
        raise ContractError(
            f"release.json asset_count={release_doc['asset_count']} != assets.tsv rows={asset_count}"
        )
    return release_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("release_dir", type=Path)
    parser.add_argument("--no-content-hash", action="store_true")
    args = parser.parse_args(argv)
    doc = validate_release_any_version(
        args.release_dir, verify_content_hashes=not args.no_content_hash
    )
    print(json.dumps({"release_id": doc["release_id"], "schema_version": doc["schema_version"], "modality": doc["modality"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
