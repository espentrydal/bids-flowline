"""Sanctioned aggregate-only dataset summary guard helper (zero participant-level output).

Provides the shared participant-ID output filter and safe summary runner for
registered dataset configurations without accepting arbitrary file paths or
emitting participant-level diff/audit tables.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .evaluate_dataset import compact_summary, evaluate_dataset

_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsub-[A-Za-z0-9]{2,32}\b"),
    re.compile(r"\b\d{3}_S_\d{4}\b", re.IGNORECASE),
    re.compile(r"\bADNI\d{3}S\d{4}\b", re.IGNORECASE),
    re.compile(r"\bHCA\d{7}\b", re.IGNORECASE),
)


def contains_participant_id(text: str) -> bool:
    """Return True when ``text`` matches any participant-ID pattern."""
    return any(pattern.search(text) is not None for pattern in _LEAK_PATTERNS)


def assert_aggregate_text_clean(text: str) -> None:
    """Refuse to emit or write output if any participant-ID token appears."""
    if contains_participant_id(text):
        raise RuntimeError("output blocked by participant-ID safety guard")


def evaluate_aggregate_only(
    *,
    dataset_id: str,
    pre_path: Path | None = None,
    post_path: Path | None = None,
    clinical_path: Path | None = None,
    min_cell_size: int = 5,
    output_summary: Path | None = None,
) -> dict[str, Any]:
    """Run aggregate-only evaluation, verify leak-free output, and return compact summary."""
    full_summary = evaluate_dataset(
        pre_path=pre_path,
        post_path=post_path,
        clinical_path=clinical_path,
        dataset_id=dataset_id,
        output_diff=None,
        output_local_audit=None,
        min_cell_size=min_cell_size,
    )
    compact = compact_summary(full_summary)
    full_text = json.dumps(full_summary, indent=2, sort_keys=True) + "\n"
    compact_text = json.dumps(compact, indent=2, sort_keys=True) + "\n"
    assert_aggregate_text_clean(full_text)
    assert_aggregate_text_clean(compact_text)
    if output_summary is not None:
        output_summary.parent.mkdir(parents=True, exist_ok=True)
        output_summary.write_text(full_text, encoding="utf-8")
    return compact
