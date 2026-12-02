"""Base contract for dataset heuristics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol


def _freeze_config_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_config_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_config_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_config_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_config_value(item) for item in value)
    return value


@dataclass(frozen=True)
class RunOptions:
    """Args passed from the unified CLI to a heuristic.

    `raw_root` is dataset-relative (typically `datasets/raw-compressed/<source>/`).
    `bids_dir` is the expanded BIDS workdir target — heuristics write there,
    not into compressed storage. Compression to `bids-compressed/<dataset>/`
    is a separate downstream step.
    """

    raw_root: Path
    bids_dir: Path
    modalities: tuple[str, ...]
    overwrite: bool
    subjects_tsv: Path | None
    report_json: Path | None
    # Resume into a non-empty BIDS directory, retaining complete scan outputs.
    resume: bool = False
    max_subjects: int | None = None
    dry_run: bool = False
    # Optional site filter for datasets partitioned by site (for multi-site studies).
    # Empty = all sites the heuristic discovers. Heuristics without sites ignore it.
    sites: tuple[str, ...] = ()
    # Optional TSV of retired (participant_id, session_id) pairs to exclude from
    # selection (ADNI; see reconcile-adni). Heuristics that ignore it are unaffected.
    retired_sessions_tsv: Path | None = None
    # Explicit, protocol-reviewed absolute DWI phase-encoding polarity.
    dwi_pe_polarity: str | None = None
    # Evidence level for dwi_pe_polarity: measured, assumed_relative_only or placeholder.
    dwi_pe_polarity_evidence: str | None = None
    # Governed PET facts absent from source DICOM; ignored by non-PET heuristics.
    pet_metadata_overrides: Path | None = None
    # Explicit archive membership and provenance for ADNI PET deliveries.
    delivery_manifest: Path | None = None
    # Audited scanner-native PET tracer decisions derived from an explicit delivery.
    pet_tracer_accounting: Path | None = None
    # Immutable per-dataset configuration loaded from params/datasets/<id>.yaml (or JSON).
    # New dataset adapters read custom options here instead of adding global CLI flags.
    dataset_config: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}),
        hash=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_config", _freeze_config_value(self.dataset_config))


class Heuristic(Protocol):
    """A per-dataset conversion driver."""

    name: str
    default_modalities: tuple[str, ...]

    def run(self, opts: RunOptions) -> int:
        """Convert raw → expanded BIDS under `opts.bids_dir`.

        Returns process-style exit code (0 = success).
        """
        ...
