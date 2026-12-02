"""Unified CLI: `dicom2bids run --dataset <name>`."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import click
import yaml

from . import __version__
from . import heuristics
from .heuristics.base import RunOptions


def _load_dataset_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        click.echo(f"error: invalid YAML/JSON in --dataset-config {path}: {exc}", err=True)
        sys.exit(2)
    if payload is None:
        return {}
    if not isinstance(payload, dict) or not all(isinstance(k, str) for k in payload):
        click.echo(
            f"error: --dataset-config {path} must contain a string-keyed YAML/JSON mapping.",
            err=True,
        )
        sys.exit(2)
    return payload


def _resolve_heuristic(dataset: str) -> heuristics.Heuristic:
    key = dataset if ":" in dataset else dataset.lower()
    try:
        return heuristics.get(key)
    except (KeyError, ValueError, ImportError, RuntimeError, TypeError) as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(2)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


@click.group()
@click.version_option(__version__, prog_name="dicom2bids")
def main() -> None:
    """DICOM → BIDS converter with per-dataset heuristics."""


@main.command("list-datasets")
def list_datasets() -> None:
    """List the dataset names dispatchable via `run --dataset`."""
    for name in heuristics.available_datasets():
        click.echo(name)


@main.command("list-subjects")
@click.option(
    "--dataset",
    required=True,
    type=str,
    help="Source dataset name (registered heuristic) or explicit 'module:attr' spec.",
)
@click.option(
    "--raw-root",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Raw DICOM/zip source root (e.g. datasets/raw-compressed/<source>/).",
)
@click.option(
    "--subjects-tsv",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional subject allowlist TSV (one subject id per row, first column).",
)
@click.option(
    "--site",
    "sites",
    multiple=True,
    help="Restrict to these site(s) for site-partitioned datasets (e.g. multi-site cohorts).",
)
@click.option(
    "--dataset-config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional YAML/JSON per-dataset configuration mapping passed to the heuristic.",
)
def list_subjects(
    dataset: str,
    raw_root: Path,
    subjects_tsv: Path | None,
    sites: tuple[str, ...],
    dataset_config: Path | None,
) -> None:
    """Print the subject ids a `run` would convert, one per line.

    Drives the per-subject streaming converter (convert -> compress -> free one
    subject at a time). Only datasets whose heuristic implements `list_subjects`
    are supported; others exit non-zero with a clear message.
    """
    h = _resolve_heuristic(dataset)
    lister = getattr(h, "list_subjects", None)
    if lister is None:
        click.echo(
            f"error: dataset {dataset!r} does not support list-subjects "
            "(no per-subject enumeration; stream support not implemented).",
            err=True,
        )
        sys.exit(2)
    opts = RunOptions(
        raw_root=raw_root,
        bids_dir=Path("/dev/null"),
        modalities=h.default_modalities,
        overwrite=False,
        subjects_tsv=subjects_tsv,
        report_json=None,
        sites=sites,
        dataset_config=_load_dataset_config(dataset_config),
    )
    for sid in lister(opts):
        click.echo(sid)


@main.command()
@click.option(
    "--dataset",
    required=True,
    type=str,
    help="Source dataset name (registered heuristic) or explicit 'module:attr' spec.",
)
@click.option(
    "--raw-root",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Raw DICOM/zip source root (e.g. datasets/raw-compressed/<source>/).",
)
@click.option(
    "--bids-dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Expanded BIDS output directory (workdir/dicom2bids/<name>/bids).",
)
@click.option(
    "--modalities",
    default="",
    help="Comma-separated modality filter (T1w,DWI,...). Empty = dataset default.",
)
@click.option(
    "--overwrite/--no-overwrite",
    default=False,
    help="Overwrite existing files under --bids-dir.",
)
@click.option(
    "--resume",
    is_flag=True,
    help=(
        "Resume into a non-empty --bids-dir, skipping files that already "
        "exist (rather than erroring). Heuristics write each file atomically "
        "(tempfile + move), so already-present files are complete and safe to "
        "skip. Mutually exclusive with --overwrite."
    ),
)
@click.option(
    "--subjects-tsv",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional subject allowlist TSV (one subject id per row, first column).",
)
@click.option(
    "--report-json",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional path to write a JSON audit of extracted/converted items.",
)
@click.option(
    "--max-subjects",
    type=int,
    default=None,
    help="Optional cap on subjects converted (per site, where applicable). "
    "For debugging/smoke runs. Empty = no limit.",
)
@click.option(
    "--site",
    "sites",
    multiple=True,
    help="Restrict conversion to these site(s), for datasets partitioned by "
    "site (e.g. site-a, site-b). Repeatable. Empty = all sites.",
)
@click.option(
    "--retired-sessions-tsv",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional TSV of retired (participant_id, session_id) pairs to exclude "
    "from selection (ADNI; maintained by `reconcile-adni`).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Plan/list conversions without writing BIDS output.",
)
@click.option(
    "--dwi-pe-polarity",
    type=click.Choice(["+", "-"]),
    default=None,
    help="Protocol-verified absolute DWI phase-encoding polarity (site-specific DWI protocols).",
)
@click.option(
    "--dwi-pe-polarity-evidence",
    type=click.Choice(["measured", "assumed_relative_only", "placeholder"]),
    default=None,
    help="How the DWI phase-encoding polarity is known; written to the DWI and fmap sidecars (site-specific DWI protocols).",
)
@click.option(
    "--pet-metadata-overrides",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Governed JSON metadata facts absent from PET DICOM exports.",
)
@click.option(
    "--delivery-manifest",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Explicit source-delivery manifest (currently supported by ADNI PET).",
)
@click.option(
    "--pet-tracer-accounting",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Audited ADNI scanner-native PET tracer accounting Parquet.",
)
@click.option(
    "--dataset-config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional YAML/JSON per-dataset configuration mapping passed to the heuristic.",
)
@click.option("--verbose", is_flag=True, help="Verbose logging.")
def run(
    dataset: str,
    raw_root: Path,
    bids_dir: Path,
    modalities: str,
    overwrite: bool,
    resume: bool,
    subjects_tsv: Path | None,
    report_json: Path | None,
    max_subjects: int | None,
    sites: tuple[str, ...],
    retired_sessions_tsv: Path | None,
    dry_run: bool,
    dwi_pe_polarity: str | None,
    dwi_pe_polarity_evidence: str | None,
    pet_metadata_overrides: Path | None,
    delivery_manifest: Path | None,
    pet_tracer_accounting: Path | None,
    dataset_config: Path | None,
    verbose: bool,
) -> None:
    """Dispatch to the per-dataset heuristic."""
    _setup_logging(verbose)
    h = _resolve_heuristic(dataset)
    requested = tuple(m.strip() for m in modalities.split(",") if m.strip())
    if not requested:
        requested = h.default_modalities
    if overwrite and resume:
        click.echo("error: --overwrite and --resume are mutually exclusive.", err=True)
        sys.exit(2)
    loaded_config = _load_dataset_config(dataset_config)
    if not dry_run:
        if not overwrite and not resume and bids_dir.exists() and any(bids_dir.iterdir()):
            existing = sorted(p.name for p in bids_dir.iterdir())[:5]
            click.echo(
                f"error: --bids-dir {bids_dir} is non-empty (e.g. {existing}); "
                "pass --overwrite to replace it or --resume to skip already-written files.",
                err=True,
            )
            sys.exit(2)
        bids_dir.mkdir(parents=True, exist_ok=True)
    opts = RunOptions(
        raw_root=raw_root,
        bids_dir=bids_dir,
        modalities=requested,
        overwrite=overwrite,
        subjects_tsv=subjects_tsv,
        report_json=report_json,
        resume=resume,
        max_subjects=max_subjects,
        dry_run=dry_run,
        sites=sites,
        retired_sessions_tsv=retired_sessions_tsv,
        dwi_pe_polarity=dwi_pe_polarity,
        dwi_pe_polarity_evidence=dwi_pe_polarity_evidence,
        pet_metadata_overrides=pet_metadata_overrides,
        delivery_manifest=delivery_manifest,
        pet_tracer_accounting=pet_tracer_accounting,
        dataset_config=loaded_config,
    )
    sys.exit(h.run(opts))


@main.command("reconcile-adni")
@click.option(
    "--raw-root",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Raw ADNI PET zip root (e.g. datasets/raw-compressed/adni-pet).",
)
@click.option(
    "--bids-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Converted BIDS workdir to reconcile (workdir/dicom2bids/<name>/bids).",
)
@click.option(
    "--clinical",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="ADNI clinical CSV dir (default: <raw-root>/../../clinical/adni).",
)
@click.option(
    "--retired-list",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Retired-sessions TSV: read here, and appended to on --apply.",
)
@click.option(
    "--modalities",
    default="fdg",
    help="Comma-separated modality filter (default: fdg).",
)
@click.option(
    "--apply",
    "apply_",
    is_flag=True,
    help="Delete surplus session folders and append them to the retired list "
    "(default: report only, deletes nothing).",
)
@click.option(
    "--yes",
    is_flag=True,
    help="Skip the confirmation prompt when using --apply.",
)
@click.option(
    "--max-removals",
    type=int,
    default=None,
    help="Refuse to prune more surplus sessions than this in one run (default: "
    "100). A large surplus usually means the raw delivery is missing, not that "
    "the cohort shrank.",
)
@click.option("--verbose", is_flag=True, help="Verbose logging.")
def reconcile_adni(
    raw_root: Path,
    bids_dir: Path,
    clinical: Path | None,
    retired_list: Path,
    modalities: str,
    apply_: bool,
    yes: bool,
    max_removals: int | None,
    verbose: bool,
) -> None:
    """Reconcile a converted ADNI BIDS tree against the current selection.

    Reports sessions on disk that the current clinical CSVs + raw data no longer
    select (surplus, e.g. QC-retired upstream) and sessions newly selected but
    not yet converted. Default is report-only; --apply prunes the surplus session
    folders and records them in the retired list. The compressed mirror is
    rebuilt by the compress stage, so it is left untouched here.
    """
    from adni_dicom2bids import reconcile as rec
    from .heuristics.adni import (
        _SESSION_MATCH_POLICY,
        _MODALITY_MAP,
        _VISIT_MATCH_MODE,
        _clinical_dir,
    )

    _setup_logging(verbose)
    clinical_dir = clinical or _clinical_dir(raw_root)
    if not clinical_dir.is_dir():
        click.echo(f"error: clinical CSV dir not found: {clinical_dir}", err=True)
        sys.exit(2)

    adni_modalities: list[str] = []
    for token in (m.strip().lower() for m in modalities.split(",") if m.strip()):
        adni_modalities.extend(_MODALITY_MAP.get(token, ()))
    adni_modalities = list(dict.fromkeys(adni_modalities))
    if not adni_modalities:
        click.echo(f"error: no supported modalities in '{modalities}'", err=True)
        sys.exit(2)

    retired = rec.load_retired_sessions(retired_list)
    on_disk = rec.scan_bids_sessions(bids_dir)
    click.echo(f"Computing current selection ({','.join(adni_modalities)}); this scans the raw tree...")
    selected = rec.compute_selected_sessions(
        raw_root,
        clinical_dir,
        adni_modalities,
        visit_match_mode=_VISIT_MATCH_MODE,
        session_match_policy=_SESSION_MATCH_POLICY,
    )
    plan = rec.build_plan(selected, on_disk, retired)

    click.echo(
        f"\nselected={len(plan.selected)}  on_disk={len(plan.on_disk)}  "
        f"already_retired={len(plan.retired)}\n"
        f"surplus (on disk, not selected) = {len(plan.surplus)}\n"
        f"missing (selected, not yet converted) = {len(plan.missing)}"
    )
    for key in sorted(plan.surplus):
        click.echo(f"  surplus  sub-{key[0]} ses-{key[1]}")
    for key in sorted(plan.missing):
        click.echo(f"  missing  sub-{key[0]} ses-{key[1]}")

    if not plan.surplus:
        click.echo("\nNothing to prune.")
        return

    if not apply_:
        click.echo(
            "\nReport only — nothing deleted. Surplus may also indicate raw "
            "temporarily missing; review before applying. To prune, re-run with "
            "--apply, or run these commands:"
        )
        for cmd in rec.removal_commands(bids_dir, plan.surplus):
            click.echo(f"  {cmd}")
        return

    if not yes and sys.stdin.isatty():
        click.confirm(
            f"\nDelete {len(plan.surplus)} surplus session folder(s) under {bids_dir} "
            "and append them to the retired list?",
            abort=True,
        )
    removed, added = rec.apply_prune(
        bids_dir,
        plan.surplus,
        retired_list,
        reason="not selected by current clinical+raw",
        max_removals=rec.DEFAULT_MAX_REMOVALS if max_removals is None else max_removals,
    )
    click.echo(
        f"\nPruned {len(removed)} session folder(s); added {added} entry(ies) to "
        f"{retired_list}.\nRe-run the convert + compress stages "
        "(dvc repro) to refresh outputs."
    )


@main.command("build-mri-index")
@click.option(
    "--raw-root",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Raw ADNI MRI zip root (e.g. datasets/raw-compressed/adni-mri).",
)
@click.option(
    "--clinical",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="ADNI clinical CSV dir (default: <raw-root>/../../clinical/adni). Read "
    "for the MRIQC field-strength/SeriesType join.",
)
@click.option(
    "--out",
    "out_path",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output parquet path for the derived T1/DWI scan index.",
)
@click.option("--verbose", is_flag=True, help="Verbose logging.")
def build_mri_index(
    raw_root: Path,
    clinical: Path | None,
    out_path: Path,
    verbose: bool,
) -> None:
    """Scan the ADNI MRI ZIP delivery once and cache the T1/DWI scan index.

    Reading every ZIP central directory is the slow part of an MRI convert, so
    this is split into its own (DVC-cached) stage: the parquet carries each
    scan's ``_zip_path``/``_zip_member_dir``, so ``run`` consumes it (via
    ``ADNI_MRI_INDEX``) without re-scanning the archives.
    """
    from adni_dicom2bids.metadata.csv_loader import CSVLoader
    from adni_dicom2bids.metadata.mri_image_index import build_mri_image_index
    from .heuristics.adni import _clinical_dir

    _setup_logging(verbose)
    clinical_dir = clinical or _clinical_dir(raw_root)
    mri_qc = None
    if clinical_dir.is_dir():
        mri_qc = CSVLoader(clinical_dir, imaging_data_dir=raw_root).get_mri_imageqc()
    else:
        click.echo(f"warning: clinical dir not found ({clinical_dir}); MRIQC join skipped", err=True)

    index = build_mri_image_index(raw_root, mri_qc=mri_qc)
    if index is None:
        click.echo(f"error: no T1/DWI scans found under {raw_root}", err=True)
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    index.write_parquet(out_path)
    by_mod = dict(index.group_by("Modality").len().iter_rows())
    click.echo(
        f"wrote {index.height} scans ({by_mod}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
