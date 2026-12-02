"""ACID heuristic: ACID DICOM → BIDS via ``AcidConverter``.

Maps the unified :class:`RunOptions` onto the ACID converter. Session
normalization (``ses-M###``) is a structural BIDS choice declared here. BIDS
validation is off by default (it requires a container runtime); enable it in a
dedicated downstream QC step. No scanner/phase filtering happens during
conversion — those are cohort-selection concerns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..run_log import conversion_logger, log_start, log_summary
from .base import RunOptions

logger = conversion_logger("acid")

# ACID converter modality vocabulary (BIDS-ish): anat suffixes capitalized,
# dwi datatype lowercase. Normalize the unified modality tokens onto it.
_MODALITY_MAP = {"t1w": "T1w", "flair": "FLAIR", "dwi": "dwi"}

# Structural BIDS choices, declared explicitly (not cohort-scientific knobs).
_NORMALIZE_SESSIONS = True


@dataclass(frozen=True)
class AcidHeuristic:
    name: str = "acid"
    default_modalities: tuple[str, ...] = ("T1w", "FLAIR", "dwi")

    def run(self, opts: RunOptions) -> int:
        from acid_dicom2bids.converter import ACIDConverter

        log_start(logger, opts)
        if not opts.raw_root.exists():
            logger.error("raw root not found: %s", opts.raw_root)
            return 2

        modalities = [_MODALITY_MAP.get(m.strip().lower()) for m in opts.modalities]
        modalities = [m for m in modalities if m is not None]
        if not modalities:
            logger.error(
                "no supported modalities in %s; supported: %s",
                opts.modalities,
                sorted(set(_MODALITY_MAP.values())),
            )
            return 2

        try:
            converter = ACIDConverter(
                dataset_dir=opts.raw_root,
                bids_dir=opts.bids_dir,
                modalities=modalities,
                normalize_sessions=_NORMALIZE_SESSIONS,
                validate=False,
            )
            converter.convert(dry_run=opts.dry_run)
        except FileNotFoundError as exc:
            logger.error("conversion input error: %s", exc)
            return 2
        except Exception:
            logger.exception("conversion failed")
            return 1

        _write_report(opts, modalities, status="dry-run" if opts.dry_run else "ok")
        log_summary(logger, dry_run=opts.dry_run)
        return 0


def _write_report(opts: RunOptions, modalities: list[str], status: str) -> None:
    if opts.report_json is None:
        return
    report = {
        "dataset": "acid",
        "status": status,
        "raw_root": str(opts.raw_root),
        "bids_dir": str(opts.bids_dir),
        "modalities": modalities,
    }
    Path(opts.report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(opts.report_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


HEURISTIC = AcidHeuristic()
