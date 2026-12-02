"""Example out-of-tree streaming heuristic registered via entry points."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from dicom2bids.heuristics.base import RunOptions


def _read_allowlist(subjects_tsv: Path | None) -> set[str] | None:
    if subjects_tsv is None:
        return None
    lines = [line.strip() for line in subjects_tsv.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return set()
    return {line.split("\t", 1)[0] for line in lines[1:] if line.split("\t", 1)[0]}


@dataclass(frozen=True)
class CustomStudyHeuristic:
    """Minimal streaming adapter demonstrating dataset_config and list_subjects."""

    name: str = "custom-study"
    default_modalities: tuple[str, ...] = ("T1w",)

    def list_subjects(self, opts: RunOptions) -> list[str]:
        allowlist = _read_allowlist(opts.subjects_tsv)
        subjects = sorted(p.name for p in opts.raw_root.glob("sub-*") if p.is_dir())
        if allowlist is not None:
            subjects = [sub for sub in subjects if sub in allowlist]
        return subjects

    def run(self, opts: RunOptions) -> int:
        opts.bids_dir.mkdir(parents=True, exist_ok=True)
        dataset_name = str(opts.dataset_config.get("dataset_name", self.name))
        desc = opts.bids_dir / "dataset_description.json"
        if not desc.exists():
            desc.write_text(
                json.dumps({"Name": dataset_name, "BIDSVersion": "1.9.0"}, indent=2) + "\n",
                encoding="utf-8",
            )
        for sub in self.list_subjects(opts):
            src_sub = opts.raw_root / sub
            dst_anat = opts.bids_dir / sub / "ses-01" / "anat"
            dst_anat.mkdir(parents=True, exist_ok=True)
            for suffix in (".nii.gz", ".json"):
                src = src_sub / "ses-01" / f"T1w{suffix}"
                if src.is_file():
                    shutil.copyfile(src, dst_anat / f"{sub}_ses-01_T1w{suffix}")
        return 0


HEURISTIC = CustomStudyHeuristic()
