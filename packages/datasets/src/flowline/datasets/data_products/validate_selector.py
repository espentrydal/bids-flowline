#!/usr/bin/env python3
"""Validate an immutable BIDS/clinical/derivative product selector and materialization.

Selector v1 pins BIDS and derivative products; v2 can also pin a clinical product.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from flowline.datasets.data_products.validate_release import (
    DATA_CLASS_RANK,
    DVC_HASH_RE,
    GIT_REV_RE,
    PRODUCT_TYPES_BY_VERSION,
    RELEASE_ID_RE,
    ContractError,
    validate_release,
)

SELECTOR_KEYS = {
    "schema_version",
    "release_id",
    "producer_repository",
    "product_type",
    "repository",
    "rev",
    "path",
    "expected_dvc_hash",
    "data_class",
    "import_path",
}


def _load_selector(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ContractError(f"selector does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ContractError(f"invalid JSON in selector {path}: {error}") from error
    if not isinstance(value, dict):
        raise ContractError("selector must contain a JSON object")
    return value


def _pointer_content_hash(output: dict[str, Any], pointer_path: Path) -> str:
    """Return the sole DVC output content hash from supported pointer forms."""

    candidates: list[tuple[str, Any]] = [
        (key, output[key]) for key in ("md5", "etag") if key in output
    ]
    if "hash_info" in output:
        hash_info = output["hash_info"]
        if not isinstance(hash_info, dict):
            raise ContractError(f"malformed output hash_info in import pointer: {pointer_path}")
        if set(hash_info) == {"name", "value"}:
            candidates.append((hash_info["name"], hash_info["value"]))
        elif len(hash_info) == 1:
            candidates.extend(hash_info.items())
        else:
            raise ContractError(f"malformed output hash_info in import pointer: {pointer_path}")
    if len(candidates) != 1:
        raise ContractError(
            f"import pointer must declare exactly one output content hash: {pointer_path}"
        )
    algorithm, value = candidates[0]
    if algorithm not in {"md5", "etag"} or not isinstance(value, str) or not value:
        raise ContractError(f"malformed output content hash in import pointer: {pointer_path}")
    return value


def _validate_import_pointer(repository_root: Path, selector: dict[str, Any]) -> None:
    """Validate the immutable DVC import pointer bound by *selector*.

    This deliberately parses the pointer as data and never invokes DVC.
    """

    pointer_path = repository_root / f"{selector['import_path']}.dvc"
    if pointer_path.is_symlink() or not pointer_path.is_file():
        raise ContractError(f"missing regular frozen import pointer: {pointer_path}")
    try:
        pointer = yaml.safe_load(pointer_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ContractError(f"invalid import pointer {pointer_path}: {error}") from error
    if not isinstance(pointer, dict):
        raise ContractError(f"import pointer must contain a YAML mapping: {pointer_path}")
    if pointer.get("frozen") is not True:
        raise ContractError(f"import pointer must be frozen: {pointer_path}")

    dependencies = pointer.get("deps")
    outputs = pointer.get("outs")
    if not isinstance(dependencies, list) or len(dependencies) != 1:
        raise ContractError(f"import pointer must contain exactly one dependency: {pointer_path}")
    if not isinstance(outputs, list) or len(outputs) != 1:
        raise ContractError(f"import pointer must contain exactly one output: {pointer_path}")
    dependency = dependencies[0]
    output = outputs[0]
    if not isinstance(dependency, dict) or not isinstance(output, dict):
        raise ContractError(f"import pointer dependency and output must be mappings: {pointer_path}")
    repo = dependency.get("repo")
    if not isinstance(repo, dict):
        raise ContractError(f"import pointer dependency must be a repository import: {pointer_path}")

    comparisons = {
        "repo.url": (repo.get("url"), selector["repository"]),
        "dep.path": (dependency.get("path"), selector["path"]),
        "repo.rev": (repo.get("rev"), selector["rev"]),
        "repo.rev_lock": (repo.get("rev_lock"), selector["rev"]),
        "out.path": (output.get("path"), Path(selector["import_path"]).name),
        "out.content_hash": (_pointer_content_hash(output, pointer_path), selector["expected_dvc_hash"]),
    }
    for field, (actual, expected) in comparisons.items():
        if actual != expected:
            raise ContractError(
                f"import pointer {field} mismatch: selector={expected!r}, pointer={actual!r}"
            )


def validate_selector(
    selector_path: Path,
    *,
    repository_root: Path | None = None,
    check_content: bool = True,
) -> dict[str, Any]:
    """Validate a selector and its materialization when *repository_root* is set."""

    selector = _load_selector(selector_path)
    missing = sorted(SELECTOR_KEYS - selector.keys())
    extra = sorted(selector.keys() - SELECTOR_KEYS)
    if missing or extra:
        raise ContractError(f"selector has invalid fields: missing={missing}, unknown={extra}")
    schema_version = selector["schema_version"]
    if selector["product_type"] == "candidate-set":
        raise ContractError("candidate-set cannot be selected as an image, compute or manifest input")
    if type(schema_version) is not int or schema_version not in {1, 2}:
        raise ContractError("selector.schema_version must be 1 or 2")
    release_id = selector["release_id"]
    if not isinstance(release_id, str) or not RELEASE_ID_RE.fullmatch(release_id):
        raise ContractError("selector.release_id has an invalid immutable release ID")
    producer = selector["producer_repository"]
    product_type = selector["product_type"]
    if product_type not in PRODUCT_TYPES_BY_VERSION[schema_version].get(producer, set()):
        raise ContractError(f"invalid selector producer/product pair: {producer!r}/{product_type!r}")
    repository = selector["repository"]
    if not isinstance(repository, str) or not repository.strip():
        raise ContractError("selector.repository must be a non-empty repository location")
    rev = selector["rev"]
    if not isinstance(rev, str) or not GIT_REV_RE.fullmatch(rev):
        raise ContractError("selector.rev must be a full 40-character Git SHA, not a branch or tag")
    if selector["path"] != f"output/releases/{release_id}":
        raise ContractError("selector.path must identify the release under output/releases/<release-id>")
    dvc_hash = selector["expected_dvc_hash"]
    if not isinstance(dvc_hash, str) or not DVC_HASH_RE.fullmatch(dvc_hash):
        raise ContractError("selector.expected_dvc_hash has an invalid DVC content-hash form")
    if selector["data_class"] not in DATA_CLASS_RANK:
        raise ContractError(f"selector.data_class is invalid: {selector['data_class']!r}")
    expected_import = f"data/releases/{release_id}"
    if selector["import_path"] != expected_import:
        raise ContractError(f"selector.import_path must be {expected_import!r}")

    if repository_root is not None:
        repository_root = repository_root.absolute()
        _validate_import_pointer(repository_root, selector)
        materialized = repository_root / selector["import_path"]
        release = validate_release(materialized, check_content=check_content)
        comparisons = {
            "release_id": release_id,
            "producer_repository": producer,
            "product_type": product_type,
            "data_class": selector["data_class"],
        }
        for field, expected in comparisons.items():
            if release[field] != expected:
                raise ContractError(
                    f"materialized release {field} mismatch: selector={expected!r}, release={release[field]!r}"
                )
    return selector


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selector", type=Path)
    parser.add_argument(
        "--repository-root",
        type=Path,
        help="also validate the release at <root>/<selector.import_path>",
    )
    parser.add_argument("--no-content-hash", action="store_true")
    args = parser.parse_args()
    try:
        selector = validate_selector(
            args.selector,
            repository_root=args.repository_root,
            check_content=not args.no_content_hash,
        )
    except ContractError as error:
        parser.exit(1, f"invalid data-product selector: {error}\n")
    print(
        f"valid: {selector['release_id']} "
        f"({selector['producer_repository']}/{selector['product_type']} @ {selector['rev']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
