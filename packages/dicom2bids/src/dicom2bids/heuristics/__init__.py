"""Per-dataset heuristics registry with safe plugin discovery.

Each heuristic module exposes a ``Heuristic`` instance under ``HEURISTIC``.
Discovery combines:
1. Built-in modules under ``dicom2bids.heuristics.<name>`` (authoritative for
   built-in dataset names; external entry points cannot silently override them).
2. Python entry points registered under the ``dicom2bids.heuristics`` group
   (allowing external or private packages to register new adapters without
   editing core code; duplicate names raise ``RuntimeError``).
3. Explicit ``module.path:attr`` targets (for declarative dataset descriptors).

Registration is lazy: modules are imported only when ``get(dataset)`` is called.
"""

from __future__ import annotations

import importlib
from importlib import metadata
from typing import Any

from .base import Heuristic

ENTRY_POINT_GROUP = "dicom2bids.heuristics"

BUILTIN_DATASETS: tuple[str, ...] = (
    "adni",
    "acid",
    "hc",
    "synthetic-mri",
)


def _builtin_target(dataset: str) -> str:
    return f"dicom2bids.heuristics.{dataset.replace('-', '_')}:HEURISTIC"


def _entry_points() -> dict[str, Any]:
    discovered: dict[str, Any] = {}
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        key = ep.name.lower()
        if key in discovered:
            raise RuntimeError(
                f"duplicate {ENTRY_POINT_GROUP!r} entry point registered for {key!r}"
            )
        if key in BUILTIN_DATASETS:
            value = getattr(ep, "value", None)
            if value != _builtin_target(key):
                raise RuntimeError(
                    f"external entry point cannot override built-in dataset {key!r} "
                    f"(got {value!r}, expected {_builtin_target(key)!r})"
                )
        discovered[key] = ep
    return discovered


def available_datasets() -> tuple[str, ...]:
    """Return all known dataset names (built-ins plus installed entry points)."""
    names = list(BUILTIN_DATASETS)
    for name in sorted(_entry_points()):
        if name not in names:
            names.append(name)
    return tuple(names)


# Backwards-compatible constant for callers and tests importing KNOWN_DATASETS.
KNOWN_DATASETS: tuple[str, ...] = BUILTIN_DATASETS


def _validate_heuristic(obj: Any, label: str) -> Heuristic:
    run_fn = getattr(obj, "run", None)
    default_modalities = getattr(obj, "default_modalities", None)
    if not callable(run_fn) or not default_modalities:
        raise TypeError(
            f"heuristic target {label!r} must implement Heuristic "
            "(callable run() and non-empty default_modalities)"
        )
    return obj  # type: ignore[return-value]


def _resolve_target(spec: str) -> Heuristic:
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(f"invalid heuristic spec {spec!r}; expected 'module.path:attr'")
    mod = importlib.import_module(module_name)
    target = getattr(mod, attr, None)
    if target is None:
        raise RuntimeError(f"{module_name} does not expose attribute {attr!r}")
    return _validate_heuristic(target, spec)


def get(dataset: str) -> Heuristic:
    """Return the heuristic for ``dataset`` (name or ``module:attr`` spec)."""
    if ":" in dataset:
        return _resolve_target(dataset)

    key = dataset.lower()
    eps = _entry_points()

    if key in BUILTIN_DATASETS:
        module_name = "dicom2bids.heuristics." + key.replace("-", "_")
        mod = importlib.import_module(module_name)
        heuristic = getattr(mod, "HEURISTIC", None)
        if heuristic is None:
            raise RuntimeError(
                f"{module_name} must expose a `HEURISTIC: Heuristic` instance"
            )
        return _validate_heuristic(heuristic, key)

    if key in eps:
        heuristic = eps[key].load()
        if heuristic is None:
            raise RuntimeError(f"entry point {key!r} loaded None")
        return _validate_heuristic(heuristic, key)

    known = ", ".join(available_datasets())
    raise KeyError(f"unknown dataset: {dataset!r}. Known: {known}")


__all__ = [
    "BUILTIN_DATASETS",
    "ENTRY_POINT_GROUP",
    "Heuristic",
    "KNOWN_DATASETS",
    "available_datasets",
    "get",
]
