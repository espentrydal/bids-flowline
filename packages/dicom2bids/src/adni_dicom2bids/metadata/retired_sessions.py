"""Retired ADNI (subject, session) exclusion list.

A small, human-editable TSV recording BIDS sessions intentionally retired from
the converted dataset — e.g. dropped by an ADNI clinical refresh because they
were retired for QC reasons. The converter filters these out of scan selection
so they are never re-converted, and ``reconcile-adni`` appends to the list when
it prunes surplus sessions from the BIDS tree.

Format (tab-separated, with header)::

    participant_id  session_id  retired_at            reason
    ADNI999S0001    M000        2026-06-11T13:00:00Z  not selected by current clinical+raw

Keys are stored without ``sub-``/``ses-`` prefixes; loading tolerates either
form so the file can be hand-edited from BIDS path names.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

# (participant_id, session_id), without sub-/ses- prefixes.
RetiredKey = tuple[str, str]

FIELDS = ("participant_id", "session_id", "retired_at", "reason")


def _strip(prefix: str, value: str) -> str:
    value = value.strip()
    return value[len(prefix):] if value.startswith(prefix) else value


def normalize_key(participant_id: str, session_id: str) -> RetiredKey:
    """Return a ``(participant_id, session_id)`` key with sub-/ses- prefixes removed."""
    return (_strip("sub-", participant_id), _strip("ses-", session_id))


def load_retired_sessions(path: Path | None) -> set[RetiredKey]:
    """Return the set of retired ``(participant_id, session_id)`` keys.

    A missing or empty file yields an empty set. A header row, blank lines and
    extra columns are ignored.
    """
    if path is None:
        return set()
    path = Path(path)
    if not path.exists():
        return set()
    retired: set[RetiredKey] = set()
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if not row:
                continue
            pid = row[0].strip()
            if not pid or pid.lower() == "participant_id":
                continue  # header / blank
            ses = row[1].strip() if len(row) > 1 else ""
            if not ses:
                continue
            retired.add(normalize_key(pid, ses))
    return retired


def append_retired_sessions(path: Path, keys: Iterable[RetiredKey], reason: str) -> int:
    """Append new keys to the retired list, creating it with a header if needed.

    Keys already present are skipped. Returns the number of rows actually added.
    """
    path = Path(path)
    existing = load_retired_sessions(path)
    new = sorted({normalize_key(pid, ses) for pid, ses in keys} - existing)
    if not new:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="\t")
        if write_header:
            writer.writerow(FIELDS)
        for pid, ses in new:
            writer.writerow([pid, ses, stamp, reason])
    return len(new)
