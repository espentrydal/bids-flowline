"""Compare two candidate sets' selections to scope a successor release.

The comparison uses only the shared candidate-row contract, so it applies to
every pipeline that publishes candidate sets (MRI T1/DWI and FDG-PET alike).
It decides what to examine, never what to reuse: reuse needs a conversion
receipt that binds the existing output to the same source and method.
"""

from collections import defaultdict


def _slot(row):
    return row["participant_id"], row["session_id"], row["role"]


def selection_delta(before, after):
    """Return selected rows grouped as unchanged, added, removed and replaced.

    ``replaced`` pairs an old and a new selection when each is the only selection
    in its participant/session/role slot; other changes stay added or removed.
    """
    old = {row["acquisition_id"]: row for row in before if row["selected"] == "true"}
    new = {row["acquisition_id"]: row for row in after if row["selected"] == "true"}
    added = [new[key] for key in sorted(new.keys() - old.keys())]
    removed = [old[key] for key in sorted(old.keys() - new.keys())]
    by_slot = defaultdict(lambda: ([], []))
    for row in old.values():
        by_slot[_slot(row)][0].append(row)
    for row in new.values():
        by_slot[_slot(row)][1].append(row)
    replaced = [(gone[0], came[0]) for gone, came in by_slot.values()
                if len(gone) == len(came) == 1 and gone[0]["acquisition_id"] != came[0]["acquisition_id"]]
    paired = {row["acquisition_id"] for pair in replaced for row in pair}
    return {
        "unchanged": [new[key] for key in sorted(new.keys() & old.keys())],
        "added": [row for row in added if row["acquisition_id"] not in paired],
        "removed": [row for row in removed if row["acquisition_id"] not in paired],
        "replaced": replaced,
    }
