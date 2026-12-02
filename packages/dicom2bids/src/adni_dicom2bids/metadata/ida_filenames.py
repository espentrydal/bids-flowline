"""Parse the fields IDA encodes into ZIP member paths:

``<collection>/<subject>/<sequence>/<scan date>/<image id>/<file>_S<series>_I<image>.dcm``
"""

from __future__ import annotations

import re
from datetime import date, datetime


def _subject_part_index(parts: tuple[str, ...]) -> int | None:
    for idx, part in enumerate(parts):
        if re.fullmatch(r"\d{3}_S_\d+", part):
            return idx
    return None


def _normalize_sequence(value: str) -> str:
    text = value.replace("__", ", ").replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if text == "Co-registered Averaged":
        return "Co-registered, Averaged"
    return text


def _parse_scan_date(value: str) -> date | None:
    match = re.search(r"\d{4}-\d{2}-\d{2}", value)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(0), "%Y-%m-%d").date()
    except ValueError:
        return None


def _parse_image_id(parts: tuple[str, ...], member: str) -> int | None:
    for part in reversed(parts):
        match = re.fullmatch(r"I(\d+)", part)
        if match:
            return int(match.group(1))
    match = re.search(r"_I(\d+)(?:\.|_|$)", member)
    return int(match.group(1)) if match else None


def _parse_series_id(member: str) -> int | None:
    match = re.search(r"_S(\d+)_I\d+", member)
    if match:
        return int(match.group(1))
    match = re.search(r"_S(\d+)(?:\.|_|$)", member)
    return int(match.group(1)) if match else None
