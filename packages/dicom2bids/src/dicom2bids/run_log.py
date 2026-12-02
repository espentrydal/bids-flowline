"""Uniform conversion logging across dataset heuristics.

Every heuristic does different work internally (HC unzips pre-made NIfTIs;
ADNI/ACID and plugin adapters delegate to dcm2niix-based converters), so their mid-run logs
differ. To keep the *operator-facing* logs consistent, each heuristic bookends
its ``run()`` with the same two lines emitted here:

    [<dataset>] start: raw=... bids=... modalities=... mode=convert|dry-run|overwrite
    [<dataset>] done: <n>/<total> <unit>[, <k> failed]

The ``[<dataset>]`` tag is added by :func:`conversion_logger`, so individual
log calls inside a heuristic never need to hand-prefix the dataset name (which
was previously inconsistent across adapters ("ADNI", "ACID", etc.).
"""

from __future__ import annotations

import logging
from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .heuristics.base import RunOptions

__all__ = ["conversion_logger", "log_start", "log_summary"]


class _DatasetAdapter(logging.LoggerAdapter):
    """LoggerAdapter that prefixes every message with ``[<dataset>] ``."""

    def process(
        self, msg: Any, kwargs: MutableMapping[str, Any]
    ) -> tuple[Any, MutableMapping[str, Any]]:
        dataset = (self.extra or {}).get("dataset", "?")
        return f"[{dataset}] {msg}", kwargs


def conversion_logger(dataset: str) -> logging.LoggerAdapter:
    """Return a dataset-tagged logger for a heuristic.

    All heuristics use this so their log lines share a ``[<dataset>]`` prefix
    and a consistent logger name (``dicom2bids.<dataset>``).
    """
    return _DatasetAdapter(logging.getLogger(f"dicom2bids.{dataset}"), {"dataset": dataset})


def _mode(opts: RunOptions) -> str:
    if opts.dry_run:
        return "dry-run"
    if opts.overwrite:
        return "overwrite"
    return "convert"


def log_start(log: logging.LoggerAdapter, opts: RunOptions) -> None:
    """Emit the uniform conversion-start banner."""
    parts = [
        f"raw={opts.raw_root}",
        f"bids={opts.bids_dir}",
        f"modalities={','.join(opts.modalities) or '<default>'}",
    ]
    if opts.sites:
        parts.append(f"sites={','.join(opts.sites)}")
    if opts.max_subjects is not None:
        parts.append(f"max_subjects={opts.max_subjects}")
    parts.append(f"mode={_mode(opts)}")
    log.info("start: %s", " ".join(parts))


def log_summary(
    log: logging.LoggerAdapter,
    *,
    ok: bool = True,
    dry_run: bool = False,
    converted: int | None = None,
    total: int | None = None,
    failures: int = 0,
    unit: str = "items",
) -> None:
    """Emit the uniform conversion-end banner.

    ``converted``/``total`` are optional because some converters do not return
    a count; when omitted the banner still reports the outcome and any failures.
    """
    head = "dry-run complete" if dry_run else ("done" if ok else "completed with errors")
    detail_parts: list[str] = []
    if converted is not None:
        count = f"{converted}/{total}" if total is not None else f"{converted}"
        detail_parts.append(f"{count} {unit}")
    if failures:
        detail_parts.append(f"{failures} failed")
    detail = f": {', '.join(detail_parts)}" if detail_parts else ""
    log.info("%s%s", head, detail)
