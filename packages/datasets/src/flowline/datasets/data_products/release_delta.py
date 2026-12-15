"""Compare two candidate sets' selections to scope a successor release.

The comparison uses only the shared candidate-row contract, so it applies to
every pipeline that publishes candidate sets (MRI T1/DWI and FDG-PET alike).
It decides what to examine, never what to reuse: reuse needs a conversion
receipt that binds the existing output to the same source and method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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


ARCHIVE_SUFFIX = ".tar.zst"
DATASET_LEVEL_FILES = ("dataset_description.json", "participants.tsv")


@dataclass(frozen=True)
class DeltaPlan:
    previous_release_id: str
    reused: tuple[str, ...]
    added: tuple[str, ...]
    updated: tuple[str, ...]
    removed: tuple[str, ...]
    revalidated_dataset_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "previous_release_id": self.previous_release_id,
            "counts": {
                "reused": len(self.reused),
                "added": len(self.added),
                "updated": len(self.updated),
                "removed": len(self.removed),
                "total_target_archives": len(self.reused) + len(self.added) + len(self.updated),
            },
            "revalidated_dataset_files": list(self.revalidated_dataset_files),
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_previous_archive_hashes(previous_release_dir: Path) -> tuple[str, dict[str, str]]:
    inv_path = previous_release_dir / "inventory.json"
    if not inv_path.is_file():
        raise FileNotFoundError(f"previous release lacks inventory.json: {inv_path}")
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    release_id = str(inv.get("release_id") or previous_release_dir.name)
    hashes: dict[str, str] = {}
    for entry in inv.get("files") or []:
        rel = str(entry.get("path") or "")
        if rel.startswith("data/bids/") and rel.endswith(ARCHIVE_SUFFIX):
            hashes[Path(rel).name] = str(entry["sha256"])
    return release_id, hashes


def plan_release_delta(
    *,
    previous_release_dir: Path,
    current_bids_dir: Path,
    drop_subjects: set[str] | None = None,
) -> DeltaPlan:
    """Compare previous release subject archives against ``current_bids_dir`` by SHA-256."""
    prev_id, prev_hashes = _load_previous_archive_hashes(previous_release_dir.absolute())
    cur_dir = current_bids_dir.absolute()
    if not cur_dir.is_dir():
        raise FileNotFoundError(f"current BIDS archive dir not found: {cur_dir}")

    drops = {
        (s if s.endswith(ARCHIVE_SUFFIX) else f"{s}{ARCHIVE_SUFFIX}")
        for s in (drop_subjects or set())
    }
    current_archives = {
        p.name: p
        for p in sorted(cur_dir.glob(f"sub-*{ARCHIVE_SUFFIX}"))
        if p.is_file() and p.name not in drops
    }
    if not current_archives:
        raise ValueError(f"no subject archives remain in {cur_dir}")

    reused: list[str] = []
    added: list[str] = []
    updated: list[str] = []
    for name, archive_path in sorted(current_archives.items()):
        cur_sha = _sha256_file(archive_path)
        prev_sha = prev_hashes.get(name)
        if prev_sha is None:
            added.append(name)
        elif prev_sha == cur_sha:
            reused.append(name)
        else:
            updated.append(name)

    removed = sorted(set(prev_hashes) - set(current_archives))
    dataset_files = tuple(name for name in DATASET_LEVEL_FILES if (cur_dir / name).is_file())
    if "dataset_description.json" not in dataset_files:
        raise ValueError(f"missing dataset_description.json in {cur_dir}")

    return DeltaPlan(
        previous_release_id=prev_id,
        reused=tuple(reused),
        added=tuple(added),
        updated=tuple(updated),
        removed=tuple(removed),
        revalidated_dataset_files=dataset_files,
    )


def materialize_release_delta(
    *,
    previous_release_dir: Path,
    current_bids_dir: Path,
    staging_dir: Path,
    drop_subjects: set[str] | None = None,
    plan_json: Path | None = None,
) -> DeltaPlan:
    """Stage a successor BIDS tree reusing verified unchanged archives and refreshing metadata."""
    plan = plan_release_delta(
        previous_release_dir=previous_release_dir,
        current_bids_dir=current_bids_dir,
        drop_subjects=drop_subjects,
    )
    stage = staging_dir.absolute()
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    prev_bids = previous_release_dir.absolute() / "data" / "bids"
    cur_bids = current_bids_dir.absolute()

    for name in plan.reused:
        src = prev_bids / name
        if not src.is_file():
            src = cur_bids / name
        shutil.copyfile(src, stage / name)
    for name in (*plan.added, *plan.updated):
        shutil.copyfile(cur_bids / name, stage / name)
    for meta in plan.revalidated_dataset_files:
        shutil.copyfile(cur_bids / meta, stage / meta)

    if plan_json is not None:
        plan_json.parent.mkdir(parents=True, exist_ok=True)
        plan_json.write_text(
            json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--previous-release", required=True, type=Path)
    parser.add_argument("--current-bids-dir", required=True, type=Path)
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--plan-json", type=Path, default=None)
    parser.add_argument("--drop-subject", action="append", default=[])
    args = parser.parse_args(argv)

    drops = set(args.drop_subject)
    if args.staging_dir is not None:
        plan = materialize_release_delta(
            previous_release_dir=args.previous_release,
            current_bids_dir=args.current_bids_dir,
            staging_dir=args.staging_dir,
            drop_subjects=drops,
            plan_json=args.plan_json,
        )
    else:
        plan = plan_release_delta(
            previous_release_dir=args.previous_release,
            current_bids_dir=args.current_bids_dir,
            drop_subjects=drops,
        )
        if args.plan_json is not None:
            args.plan_json.parent.mkdir(parents=True, exist_ok=True)
            args.plan_json.write_text(
                json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    print(json.dumps(plan.to_dict(), indent=2, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
