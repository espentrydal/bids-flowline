"""Synthetic MRI golden-path heuristic (T1w + DWI) for zero-real-data CI testing."""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dicom2bids.heuristics.base import RunOptions
from dicom2bids.run_log import conversion_logger, log_start

logger = conversion_logger("synthetic-mri")


def _load_allowlist(subjects_tsv: Path | None) -> set[str] | None:
    if subjects_tsv is None:
        return None
    allowed: set[str] = set()
    with subjects_tsv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for idx, row in enumerate(reader):
            if not row:
                continue
            token = row[0].strip()
            if idx == 0 and token.lower() in {"participant_id", "subject_id", "subject"}:
                continue
            if token:
                allowed.add(token if token.startswith("sub-") else f"sub-{token}")
    return allowed


def _atomic_copy(src: Path, dst: Path, *, overwrite: bool, resume: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if resume and not overwrite:
            return
        if not overwrite:
            raise FileExistsError(f"target already exists: {dst}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        tmp_path.replace(dst)
    finally:
        tmp_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class SyntheticMRIHeuristic:
    """Copy minimal synthetic NIfTI/JSON/gradient fixtures into valid BIDS layout."""

    name: str = "synthetic-mri"
    default_modalities: tuple[str, ...] = ("T1w", "DWI")

    def list_subjects(self, opts: RunOptions) -> list[str]:
        if not opts.raw_root.is_dir():
            return []
        allowlist = _load_allowlist(opts.subjects_tsv)
        subjects = sorted(
            p.name for p in opts.raw_root.iterdir() if p.is_dir() and p.name.startswith("sub-")
        )
        if allowlist is not None:
            subjects = [sub for sub in subjects if sub in allowlist]
        if opts.max_subjects is not None:
            subjects = subjects[: opts.max_subjects]
        return subjects

    def run(self, opts: RunOptions) -> int:
        log_start(logger, opts)
        if not opts.raw_root.is_dir():
            logger.error("raw_root does not exist: %s", opts.raw_root)
            return 2

        subjects = self.list_subjects(opts)
        if not subjects:
            logger.error("no synthetic subjects found under %s", opts.raw_root)
            return 2

        if opts.dry_run:
            logger.info("dry-run: would convert %d synthetic subject(s)", len(subjects))
            return 0

        opts.bids_dir.mkdir(parents=True, exist_ok=True)
        desc_path = opts.bids_dir / "dataset_description.json"
        if not desc_path.exists() or opts.overwrite:
            desc_path.write_text(
                json.dumps(
                    {
                        "Name": "Synthetic MRI Golden Path",
                        "BIDSVersion": "1.9.0",
                        "DatasetType": "raw",
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

        wanted = {m.strip().upper() for m in opts.modalities}
        session = str(opts.dataset_config.get("session_id", "ses-01"))

        for sub in subjects:
            sub_raw = opts.raw_root / sub / session
            if not sub_raw.is_dir():
                logger.error("missing synthetic session directory: %s", sub_raw)
                return 1

            if "T1W" in wanted:
                anat_dir = opts.bids_dir / sub / session / "anat"
                for ext in ("nii.gz", "json"):
                    src = sub_raw / f"T1w.{ext}"
                    if not src.is_file():
                        logger.error("missing synthetic T1w source: %s", src)
                        return 1
                    _atomic_copy(
                        src,
                        anat_dir / f"{sub}_{session}_T1w.{ext}",
                        overwrite=opts.overwrite,
                        resume=opts.resume,
                    )

            if "DWI" in wanted:
                dwi_dir = opts.bids_dir / sub / session / "dwi"
                for ext in ("nii.gz", "bval", "bvec", "json"):
                    src = sub_raw / f"dwi.{ext}"
                    if not src.is_file():
                        logger.error("missing synthetic DWI source: %s", src)
                        return 1
                    _atomic_copy(
                        src,
                        dwi_dir / f"{sub}_{session}_dwi.{ext}",
                        overwrite=opts.overwrite,
                        resume=opts.resume,
                    )

        participants_lines = [
            "participant_id\tsource_dataset",
            *(f"{sub}\t{self.name}" for sub in subjects),
        ]
        (opts.bids_dir / "participants.tsv").write_text(
            "\n".join(participants_lines) + "\n", encoding="utf-8"
        )
        return 0


HEURISTIC = SyntheticMRIHeuristic()
