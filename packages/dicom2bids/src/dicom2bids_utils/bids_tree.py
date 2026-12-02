"""Structural maintenance of an accumulating BIDS tree.

The dicom2bids BIDS workdirs are ``persist: true`` and accumulate across runs so
a cohort can be edited in both directions: a previously excluded scan can be
added by a later run, and an included one can be removed. Removal is the harder
direction — deleting an image can empty the session and subject around it, and
the ``sessions.tsv`` describing them must follow. These helpers keep that
cleanup in one place, shared by the converter's pre-conversion clearing and by
the post-conversion QC prune.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path


def drop_sessions_row(sessions_tsv: Path, session: str) -> bool:
    """Remove a ``sessions.tsv`` row for a session that no longer exists."""
    if not sessions_tsv.is_file():
        return False
    with sessions_tsv.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = reader.fieldnames or []
        rows = [row for row in reader if row.get("session_id") != session]
    if not fieldnames:
        return False
    with sessions_tsv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return True


def prune_emptied_session(session_dir: Path) -> bool:
    """Remove a session directory left holding no datatype dirs.

    Drops the session's ``sessions.tsv`` row, and removes the subject directory
    when its last session goes. A session that still holds a datatype dir is
    left alone. Returns True when the session directory was removed.
    """
    if not session_dir.is_dir():
        return False
    if any(child.is_dir() for child in session_dir.iterdir()):
        return False
    subject_dir = session_dir.parent
    shutil.rmtree(session_dir)
    drop_sessions_row(subject_dir / f"{subject_dir.name}_sessions.tsv", session_dir.name)
    if not any(subject_dir.glob("ses-*")):
        shutil.rmtree(subject_dir)
    return True


def remove_session(session_dir: Path) -> bool:
    """Remove a session directory outright, along with any residue it holds.

    Unlike :func:`prune_emptied_session`, this does not require the session to
    be free of datatype dirs. Callers use it for sessions established to hold no
    imaging at all, where a leftover sidecar or an empty ``anat/`` is residue to
    clear rather than content to protect. Returns True when a directory went.
    """
    if not session_dir.is_dir():
        return False
    subject_dir = session_dir.parent
    shutil.rmtree(session_dir)
    drop_sessions_row(subject_dir / f"{subject_dir.name}_sessions.tsv", session_dir.name)
    if not any(subject_dir.glob("ses-*")):
        shutil.rmtree(subject_dir)
    return True


def session_has_imaging(session_dir: Path) -> bool:
    """True when a session directory holds at least one NIfTI image."""
    return any(session_dir.rglob("*.nii")) or any(session_dir.rglob("*.nii.gz"))


__all__ = [
    "drop_sessions_row",
    "prune_emptied_session",
    "remove_session",
    "session_has_imaging",
]
