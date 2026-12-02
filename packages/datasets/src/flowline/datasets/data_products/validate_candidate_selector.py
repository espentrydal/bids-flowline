"""Validate a metadata-only candidate-set pin; never accept it as an image selector."""

import re
from pathlib import Path
from typing import Any

from flowline.datasets.data_products.validate_release import (
    DATA_CLASS_RANK,
    DVC_HASH_RE,
    GIT_REV_RE,
    ContractError,
    validate_release,
)
from flowline.datasets.data_products.validate_selector import (
    SELECTOR_KEYS,
    _load_selector,
    _validate_import_pointer,
)


def validate_candidate_selector(selector_path: Path, *, repository_root: Path | None = None, check_content: bool = True) -> dict[str, Any]:
    selector = _load_selector(selector_path)
    if set(selector) != SELECTOR_KEYS:
        raise ContractError("candidate selector has invalid fields")
    if selector["schema_version"] != 1 or selector["product_type"] != "candidate-set":
        raise ContractError("candidate selector requires candidate-set and selector schema v1")
    if selector["producer_repository"] not in {"datasets", "preprocessing", "training"}:
        raise ContractError("candidate selector has invalid producer")
    release_id = selector["release_id"]
    if not isinstance(release_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*-c[1-9][0-9]*", release_id):
        raise ContractError("candidate selector requires a c-series release ID")
    if selector["path"] != f"output/releases/{release_id}" or selector["import_path"] != f"data/releases/{release_id}":
        raise ContractError("candidate selector paths do not match release ID")
    if not isinstance(selector["repository"], str) or not selector["repository"].strip():
        raise ContractError("candidate selector repository is missing")
    if not isinstance(selector["rev"], str) or not GIT_REV_RE.fullmatch(selector["rev"]):
        raise ContractError("candidate selector requires a full Git revision")
    if not isinstance(selector["expected_dvc_hash"], str) or not DVC_HASH_RE.fullmatch(selector["expected_dvc_hash"]):
        raise ContractError("candidate selector requires a DVC hash")
    if selector["data_class"] not in DATA_CLASS_RANK:
        raise ContractError("candidate selector has invalid data class")
    if repository_root is not None:
        _validate_import_pointer(repository_root.absolute(), selector)
        release = validate_release(repository_root / selector["import_path"], check_content=check_content)
        for key in ("release_id", "producer_repository", "product_type", "data_class"):
            if selector[key] != release[key]:
                raise ContractError(f"candidate selector {key} differs from release")
    return selector
