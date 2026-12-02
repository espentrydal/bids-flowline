"""Declarative dataset descriptor validation (params/datasets/<id>.yaml)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import yaml

DATASET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*[a-z0-9]$")
VALID_DATA_CLASSES = frozenset({"public_sync", "local_only"})
VALID_BIDS_VALIDATION_MODES = frozenset({"strict", "declared_gaps"})
VALID_RELEASE_MODALITIES = frozenset({"t1", "pet", "dwi", "multimodal"})
ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {
        "dataset_id",
        "adapter",
        "raw_root",
        "clinical_dir",
        "modalities",
        "data_class",
        "remote",
        "push",
        "source_profile",
        "bids_validation_mode",
        "release_modality",
        "streaming",
        "adapter_options",
    }
)
ALLOWED_STREAMING_KEYS = frozenset(
    {
        "min_available_gb",
        "min_swap_free_gb",
        "max_failures",
    }
)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _relative_posix(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\\" in value:
        raise ValueError(f"{field_name} must be a non-empty relative POSIX path")
    parts = value.strip().split("/")
    posix = PurePosixPath(value.strip())
    if posix.is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"{field_name} must be a normalized repository-relative path: {value!r}")
    return posix.as_posix()


def _infer_release_modality(modalities: tuple[str, ...]) -> str:
    normalized = {m.strip().lower() for m in modalities}
    mapped: set[str] = set()
    for token in normalized:
        if token in {"t1", "t1w"}:
            mapped.add("t1")
        elif token in {"dwi", "dmri"}:
            mapped.add("dwi")
        elif token in {"pet", "fdg", "fdg-pet"}:
            mapped.add("pet")
        else:
            mapped.add("multimodal")
    if len(mapped) == 1:
        return next(iter(mapped))
    return "multimodal"


@dataclass(frozen=True)
class StreamingConfig:
    """Bounded-footprint per-subject streaming runtime parameters.

    Deterministic archival always uses single-threaded ``zstd -3`` via
    ``deterministic_archive.write_archive``.
    """

    min_available_gb: float = 16.0
    min_swap_free_gb: float = 4.0
    max_failures: int = 0


@dataclass(frozen=True)
class DatasetConfig:
    """Validated declarative descriptor loaded from ``params/datasets/<id>.yaml``."""

    dataset_id: str
    adapter: str
    raw_root: str
    modalities: tuple[str, ...]
    data_class: str
    source_profile: str
    remote: str | None = None
    push: bool = False
    clinical_dir: str | None = None
    bids_validation_mode: str = "strict"
    release_modality: str = "multimodal"
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    adapter_options: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}),
        hash=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "adapter_options", _freeze(self.adapter_options))


def validate_dataset_config(payload: Any) -> DatasetConfig:
    """Validate a raw parsed YAML mapping into a frozen ``DatasetConfig``."""
    if not isinstance(payload, dict):
        raise ValueError("dataset config must be a YAML mapping")

    unknown_top = sorted(set(payload) - ALLOWED_TOP_LEVEL_KEYS)
    if unknown_top:
        raise ValueError(f"unknown dataset config key(s): {', '.join(unknown_top)}")

    dataset_id = payload.get("dataset_id")
    if not isinstance(dataset_id, str) or not DATASET_ID_RE.fullmatch(dataset_id):
        raise ValueError(
            "dataset_id must match ^[a-z0-9][a-z0-9-]*[a-z0-9]$ "
            f"(got {dataset_id!r})"
        )

    adapter = payload.get("adapter")
    if not isinstance(adapter, str) or not adapter.strip():
        raise ValueError("adapter must be a non-empty heuristic name or 'module:attr' spec")
    adapter = adapter.strip()

    raw_root = _relative_posix(payload.get("raw_root"), "raw_root")

    raw_clinical = payload.get("clinical_dir")
    clinical_dir = (
        None if raw_clinical in (None, "") else _relative_posix(raw_clinical, "clinical_dir")
    )

    raw_modalities = payload.get("modalities")
    if (
        not isinstance(raw_modalities, list)
        or not raw_modalities
        or not all(isinstance(m, str) and m.strip() for m in raw_modalities)
    ):
        raise ValueError("modalities must be a non-empty list of strings")
    modalities = tuple(m.strip() for m in raw_modalities)
    lowered = [m.lower() for m in modalities]
    if len(set(lowered)) != len(lowered):
        raise ValueError(f"modalities must not contain duplicates: {list(modalities)!r}")

    data_class = payload.get("data_class")
    if data_class not in VALID_DATA_CLASSES:
        raise ValueError(f"data_class must be one of {sorted(VALID_DATA_CLASSES)}: {data_class!r}")

    raw_remote = payload.get("remote")
    if raw_remote in (None, ""):
        remote: str | None = None
    elif isinstance(raw_remote, str) and raw_remote.strip():
        remote = raw_remote.strip()
    else:
        raise ValueError("remote must be a non-empty string or null")

    raw_push = payload.get("push")
    if raw_push is None:
        push = data_class == "public_sync" and remote is not None
    elif type(raw_push) is bool:
        push = raw_push
    else:
        raise ValueError("push must be a boolean when provided")

    if data_class == "local_only":
        if push:
            raise ValueError("local_only dataset cannot declare push: true")
        if remote is not None:
            raise ValueError("local_only dataset must not declare a remote")
    elif push and not remote:
        raise ValueError("public_sync dataset with push: true must declare remote")

    source_profile = payload.get("source_profile")
    if not isinstance(source_profile, str) or not source_profile.strip():
        raise ValueError("source_profile must be a non-empty string")
    source_profile = source_profile.strip()

    bids_validation_mode = payload.get("bids_validation_mode", "strict")
    if bids_validation_mode not in VALID_BIDS_VALIDATION_MODES:
        raise ValueError(
            f"bids_validation_mode must be one of {sorted(VALID_BIDS_VALIDATION_MODES)}: "
            f"{bids_validation_mode!r}"
        )

    raw_release_mod = payload.get("release_modality")
    if raw_release_mod is None:
        release_modality = _infer_release_modality(modalities)
    elif raw_release_mod in VALID_RELEASE_MODALITIES:
        release_modality = str(raw_release_mod)
    else:
        raise ValueError(
            f"release_modality must be one of {sorted(VALID_RELEASE_MODALITIES)}: {raw_release_mod!r}"
        )

    raw_streaming = payload.get("streaming")
    if raw_streaming is None:
        raw_streaming = {}
    elif not isinstance(raw_streaming, dict):
        raise ValueError("streaming must be a mapping when provided")

    unknown_streaming = sorted(set(raw_streaming) - ALLOWED_STREAMING_KEYS)
    if unknown_streaming:
        raise ValueError(f"unknown streaming config key(s): {', '.join(unknown_streaming)}")

    def _non_neg_float(key: str, default: float) -> float:
        val = raw_streaming.get(key, default)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
            raise ValueError(f"streaming.{key} must be a non-negative number")
        return float(val)

    def _non_neg_int(key: str, default: int) -> int:
        val = raw_streaming.get(key, default)
        if type(val) is not int or val < 0:
            raise ValueError(f"streaming.{key} must be an integer >= 0")
        return val

    streaming = StreamingConfig(
        min_available_gb=_non_neg_float("min_available_gb", 16.0),
        min_swap_free_gb=_non_neg_float("min_swap_free_gb", 4.0),
        max_failures=_non_neg_int("max_failures", 0),
    )

    raw_options = payload.get("adapter_options")
    if raw_options is None:
        adapter_options: dict[str, Any] = {}
    elif isinstance(raw_options, dict) and all(isinstance(k, str) for k in raw_options):
        adapter_options = raw_options
    else:
        raise ValueError("adapter_options must be a string-keyed mapping")

    return DatasetConfig(
        dataset_id=dataset_id,
        adapter=adapter,
        raw_root=raw_root,
        clinical_dir=clinical_dir,
        modalities=modalities,
        data_class=data_class,
        remote=remote,
        push=push,
        source_profile=source_profile,
        bids_validation_mode=bids_validation_mode,
        release_modality=release_modality,
        streaming=streaming,
        adapter_options=adapter_options,
    )


def load_dataset_config(path: Path) -> DatasetConfig:
    """Load and validate ``params/datasets/<id>.yaml``."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"could not parse dataset config {path}: {exc}") from exc
    return validate_dataset_config(raw)
