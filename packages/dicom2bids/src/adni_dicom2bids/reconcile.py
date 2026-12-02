"""Reconcile a converted ADNI BIDS tree against the current selection.

When the ADNI clinical CSVs are refreshed, scans retired upstream (e.g. for QC)
silently disappear from selection but their already-converted folders linger in
the expensive ``persist: true`` BIDS workdir. This module computes which
``(participant_id, session_id)`` the *current* clinical CSVs + raw data select,
compares that to what is on disk, and reports/prunes the **surplus** (on disk
but no longer selected). It deletes only those specific session folders — never
the whole tree — and records pruned sessions in the retired-sessions list.

Pure functions only; the ``reconcile-adni`` CLI command wires these together.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from dicom2bids_utils.bids_tree import remove_session, session_has_imaging

from .metadata.retired_sessions import (
    RetiredKey,
    append_retired_sessions,
    load_retired_sessions,
    normalize_key,
)

# Reconcile deletes sessions the current clinical+raw selection no longer picks.
# A handful is routine cohort drift; hundreds means the raw delivery is missing.
DEFAULT_MAX_REMOVALS = 100


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReconcilePlan:
    """The diff between current selection and the on-disk BIDS tree."""

    selected: set[RetiredKey]  # selected by current clinical+raw, minus retired
    on_disk: set[RetiredKey]  # sub-*/ses-* present under the BIDS workdir
    retired: set[RetiredKey]  # already in the retired-sessions list
    surplus: set[RetiredKey]  # on disk but not selected → prune candidates
    missing: set[RetiredKey]  # selected but not on disk → convert will add


def scan_bids_sessions(bids_dir: Path) -> set[RetiredKey]:
    """Return ``(participant_id, session_id)`` for every converted ``sub-*/ses-*``.

    A session directory holding no NIfTI is not converted data — it is residue
    from a removal that did not finish cleaning up. Counting it as on-disk would
    under-report ``missing`` and hide a session the next convert run should
    restore, so imaging is what makes a session count as present.
    """
    found: set[RetiredKey] = set()
    bids_dir = Path(bids_dir)
    if not bids_dir.is_dir():
        return found
    for sub in bids_dir.glob("sub-*"):
        if not sub.is_dir():
            continue
        for ses in sub.glob("ses-*"):
            if ses.is_dir() and session_has_imaging(ses):
                found.add(normalize_key(sub.name, ses.name))
    return found


def compute_selected_sessions(
    raw_root: Path,
    clinical_dir: Path,
    modalities: list[str],
    *,
    visit_match_mode: str,
    session_match_policy: str,
) -> set[RetiredKey]:
    """Run ADNI scan selection and return the selected session keys.

    Uses the same selector + session-assignment policies as conversion, so the
    result matches what a convert run would produce (this is the expensive step
    — it scans the raw PET ZIP tree).
    """
    from .metadata.csv_loader import CSVLoader
    from .metadata.scan_selector import ScanSelector

    loader = CSVLoader(clinical_dir, None, imaging_data_dir=raw_root)
    selector = ScanSelector(
        loader,
        visit_match_mode=visit_match_mode,  # type: ignore[arg-type]
        session_match_policy=session_match_policy,  # type: ignore[arg-type]
    )
    subjects = loader.get_subjects()
    scans = selector.select_all_subjects(
        modalities=modalities,  # type: ignore[arg-type]
        subjects_list=subjects,
    )
    return {normalize_key(s.bids_subject, s.bids_session) for s in scans}


def build_plan(
    selected: set[RetiredKey],
    on_disk: set[RetiredKey],
    retired: set[RetiredKey],
) -> ReconcilePlan:
    """Diff selection vs disk. Retired keys are treated as not-selected."""
    selected_eff = selected - retired
    return ReconcilePlan(
        selected=selected_eff,
        on_disk=on_disk,
        retired=retired,
        surplus=on_disk - selected_eff,
        missing=selected_eff - on_disk,
    )


def session_dir(bids_dir: Path, key: RetiredKey) -> Path:
    participant_id, session_id = key
    return Path(bids_dir) / f"sub-{participant_id}" / f"ses-{session_id}"


def removal_commands(bids_dir: Path, surplus: set[RetiredKey]) -> list[str]:
    """Ready-to-run ``rm -rf`` commands for the surplus session folders."""
    return [f"rm -rf {session_dir(bids_dir, key)}" for key in sorted(surplus)]


def apply_prune(
    bids_dir: Path,
    surplus: set[RetiredKey],
    retired_list: Path,
    reason: str,
    max_removals: int = DEFAULT_MAX_REMOVALS,
) -> tuple[list[Path], int]:
    """Delete surplus session folders and append them to the retired list.

    Each session's ``sessions.tsv`` row goes with it, and a subject left with no
    sessions is removed too. Returns the removed session paths and the count of
    new retired-list rows.

    Surplus is ``on_disk - selected``, and ``selected`` is derived by scanning
    the raw delivery. If the raw tree is unmounted or only partly delivered,
    ``selected`` collapses and every session on disk looks surplus — so a large
    surplus is evidence the inputs are wrong, not that the cohort shrank. The
    BIDS workdir is ``cache: false``, so refuse rather than delete.
    """
    if len(surplus) > max_removals:
        raise SystemExit(
            f"Refusing to prune: {len(surplus)} surplus session(s) would be deleted, "
            f"over the limit of {max_removals}. That usually means the raw delivery "
            "is missing or incomplete, not that the cohort shrank. Re-run without "
            "--apply and confirm the surplus is real before raising --max-removals."
        )
    removed: list[Path] = []
    for key in sorted(surplus):
        target = session_dir(bids_dir, key)
        if target.is_dir():
            remove_session(target)
            removed.append(target)
    added = append_retired_sessions(retired_list, surplus, reason)
    return removed, added


__all__ = [
    "ReconcilePlan",
    "scan_bids_sessions",
    "compute_selected_sessions",
    "build_plan",
    "session_dir",
    "removal_commands",
    "apply_prune",
    "load_retired_sessions",
]
