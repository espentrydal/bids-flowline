#!/usr/bin/env python3
"""Synchronize root BIDS metadata with a per-subject archive set."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ARCHIVE_SUFFIX = ".tar.zst"


def sync_archived_bids_metadata(bids_root: Path, output_dir: Path) -> int:
    """Copy immutable dataset metadata and derive participants from archives.

    Streaming conversion stages one subject at a time, so its transient
    ``participants.tsv`` cannot describe the durable accumulated archive set.
    The archive names are the authoritative list of materialized subjects.
    """

    description = bids_root / "dataset_description.json"
    if not description.is_file():
        raise ValueError(f"missing dataset_description.json in staging root: {bids_root}")
    archives = sorted(output_dir.glob(f"sub-*{ARCHIVE_SUFFIX}"))
    if not archives:
        raise ValueError(f"no subject archives in output directory: {output_dir}")
    subjects = [archive.name[: -len(ARCHIVE_SUFFIX)] for archive in archives]
    if len(subjects) != len(set(subjects)):
        raise ValueError("duplicate subject archives")

    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(description, output_dir / "dataset_description.json")
    participants = ["participant_id\tsource_dataset"]
    participants.extend(f"{subject}\thc" for subject in subjects)
    (output_dir / "participants.tsv").write_text("\n".join(participants) + "\n", encoding="utf-8")
    return len(subjects)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = sync_archived_bids_metadata(args.bids_root, args.output_dir)
    except ValueError as error:
        parser.exit(1, f"could not synchronize archived BIDS metadata: {error}\n")
    print(f"synchronized root metadata for {count} archived subjects")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
