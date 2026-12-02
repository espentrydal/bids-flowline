"""Option 1 static dataset scaffolder (``pixi run new-dataset``)."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

from .config import (
    DATASET_ID_RE,
    VALID_BIDS_VALIDATION_MODES,
    VALID_DATA_CLASSES,
    validate_dataset_config,
)

PLACEHOLDER_METHOD_REV = "REPLACE_WITH_40_CHAR_METHOD_GIT_SHA"
GIT_REV_RE = re.compile(r"^[0-9a-f]{40}$")
ZERO_GIT_REV = "0" * 40
REMOTE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _render(template_text: str, tokens: dict[str, str]) -> str:
    rendered = template_text
    for key, value in tokens.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    leftover = re.findall(r"\{\{[A-Z0-9_]+\}\}", rendered)
    if leftover:
        raise ValueError(f"unsubstituted template token(s): {sorted(set(leftover))}")
    return rendered


def _format_dvc_push_block(push: bool, remote: str | None, indent: str = "          ") -> str:
    lines = [f"{indent}push: {'true' if push else 'false'}"]
    if push and remote:
        lines.append(f"{indent}remote: {remote}")
    return "\n".join(lines)


def scaffold_dataset(
    *,
    repo_root: Path,
    dataset_id: str,
    modalities: list[str],
    data_class: str,
    remote: str | None = None,
    push: bool | None = None,
    adapter: str | None = None,
    raw_root: str | None = None,
    clinical_dir: str | None = None,
    source_profile: str | None = None,
    bids_validation_mode: str = "strict",
    method_git_rev: str | None = None,
    with_clinical: bool = False,
    with_adapter: bool = False,
    adapter_dir: Path | None = None,
    template_dir: Path | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> list[Path]:
    """Render static Option 1 config and DVC pipelines from bundled dataset templates."""
    if not DATASET_ID_RE.fullmatch(dataset_id):
        raise ValueError(f"invalid dataset_id {dataset_id!r}; expected lowercase slug (e.g. oasis-mri)")
    if not modalities or any(not m.strip() for m in modalities):
        raise ValueError("at least one modality is required (e.g. T1w,DWI)")
    clean_modalities = [m.strip() for m in modalities]
    if data_class not in VALID_DATA_CLASSES:
        raise ValueError(f"data_class must be one of {sorted(VALID_DATA_CLASSES)}")
    if bids_validation_mode not in VALID_BIDS_VALIDATION_MODES:
        raise ValueError(f"bids_validation_mode must be one of {sorted(VALID_BIDS_VALIDATION_MODES)}")

    if method_git_rev is None:
        resolved_rev = PLACEHOLDER_METHOD_REV
    else:
        if method_git_rev == ZERO_GIT_REV or not GIT_REV_RE.fullmatch(method_git_rev):
            raise ValueError(
                "method_git_rev must be a real 40-character lowercase hex Git SHA (not all zeros)"
            )
        resolved_rev = method_git_rev

    clean_remote = remote.strip() if remote else None
    if clean_remote and not REMOTE_RE.fullmatch(clean_remote):
        raise ValueError(f"invalid remote name: {clean_remote!r}")

    effective_push = (data_class == "public_sync" and clean_remote is not None) if push is None else push
    if data_class == "local_only":
        if effective_push:
            raise ValueError("local_only dataset cannot enable push")
        if clean_remote is not None:
            raise ValueError("local_only dataset must not specify --remote")
    elif effective_push and not clean_remote:
        raise ValueError("public_sync dataset with push enabled requires --remote (or pass --no-push)")

    root = repo_root.absolute()
    tmpl_root = (template_dir or (Path(__file__).absolute().parent / "templates" / "dataset")).absolute()
    if not tmpl_root.is_dir():
        raise FileNotFoundError(f"dataset template directory not found: {tmpl_root}")

    id_snake = dataset_id.replace("-", "_")
    resolved_adapter = adapter or f"dicom2bids.heuristics.{id_snake}:HEURISTIC"
    resolved_raw = raw_root or f"raw/{dataset_id}"
    resolved_profile = source_profile or f"{dataset_id}-to-bids-v1"
    release_id = f"{dataset_id}-r1"
    clinical_release_id = f"{dataset_id}-clinical-r1"
    resolved_clinical_source = clinical_dir or f"clinical/{dataset_id}/sources"

    target_adapter_dir = (
        adapter_dir
        if adapter_dir is not None and adapter_dir.is_absolute()
        else (
            root / adapter_dir
            if adapter_dir is not None
            else root / "packages/dicom2bids/src/dicom2bids/heuristics"
        )
    )
    extra_adapter_deps: list[str] = []
    if with_adapter:
        adapter_file = (target_adapter_dir / f"{id_snake}.py").absolute()
        in_core_dicom2bids = (root / "packages/dicom2bids/src/dicom2bids").absolute()
        try:
            adapter_file.relative_to(in_core_dicom2bids)
        except ValueError:
            try:
                extra_adapter_deps.append(adapter_file.relative_to(root).as_posix())
            except ValueError:
                pass
    helper_pkg = root / f"packages/dicom2bids/src/{id_snake}_dicom2bids"
    if helper_pkg.is_dir():
        extra_adapter_deps.append(f"packages/dicom2bids/src/{id_snake}_dicom2bids")
    extra_adapter_dep_yaml = "".join(f"      - {dep}\n" for dep in dict.fromkeys(extra_adapter_deps))

    tokens = {
        "DATASET_ID": dataset_id,
        "DATASET_ID_SNAKE": id_snake,
        "ADAPTER": resolved_adapter,
        "RAW_ROOT": resolved_raw,
        "CLINICAL_DIR_YAML": (
            f"clinical_dir: {clinical_dir}"
            if clinical_dir
            else f"# clinical_dir: clinical/{dataset_id}/sources"
        ),
        "CLINICAL_DEP_YAML": f"      - {clinical_dir}\n" if clinical_dir else "",
        "EXTRA_ADAPTER_DEP_YAML": extra_adapter_dep_yaml,
        "CLINICAL_SOURCE_DIR": resolved_clinical_source,
        "MODALITIES_YAML": "[" + ", ".join(clean_modalities) + "]",
        "MODALITIES_TUPLE": ", ".join(repr(m) for m in clean_modalities)
        + ("," if len(clean_modalities) == 1 else ""),
        "DATA_CLASS": data_class,
        "PUSH_YAML": "true" if effective_push else "false",
        "REMOTE_YAML": f"remote: {clean_remote}" if clean_remote else "remote: null",
        "SOURCE_PROFILE": resolved_profile,
        "BIDS_VALIDATION_MODE": bids_validation_mode,
        "RELEASE_ID": release_id,
        "CLINICAL_RELEASE_ID": clinical_release_id,
        "METHOD_GIT_REV": resolved_rev,
        "DVC_PUSH_BLOCK": _format_dvc_push_block(effective_push, clean_remote, indent="          "),
    }

    plan: list[tuple[Path, str]] = [
        (root / f"params/datasets/{dataset_id}.yaml", "params.yaml.tmpl"),
        (root / f"pipelines/dicom2bids-{dataset_id}/dvc.yaml", "dicom2bids.dvc.yaml.tmpl"),
        (root / f"pipelines/publish-{release_id}/dvc.yaml", "publish-imaging.dvc.yaml.tmpl"),
    ]
    if with_clinical:
        plan.append(
            (
                root / f"pipelines/publish-{clinical_release_id}/dvc.yaml",
                "publish-clinical.dvc.yaml.tmpl",
            )
        )
        plan.append(
            (
                root / f"scripts/clinical/build_{id_snake}_clinical.py",
                "clinical_builder.py.tmpl",
            )
        )
    if with_adapter:
        plan.append(
            (
                target_adapter_dir / f"{id_snake}.py",
                "adapter.py.tmpl",
            )
        )
        plan.append(
            (
                root / f"tests/test_dataset_{id_snake}.py",
                "test_dataset.py.tmpl",
            )
        )

    rendered_files: list[tuple[Path, str]] = []
    for target, template_name in plan:
        if target.exists() and not force:
            raise FileExistsError(f"target already exists (use --force to overwrite): {target}")
        content = _render((tmpl_root / template_name).read_text(encoding="utf-8"), tokens)
        if target.suffix == ".yaml":
            parsed = yaml.safe_load(content)
            if template_name == "params.yaml.tmpl":
                validate_dataset_config(parsed)
            elif not isinstance(parsed, dict) or not parsed.get("stages"):
                raise ValueError(f"rendered pipeline template has no stages: {template_name}")
        rendered_files.append((target, content))

    written: list[Path] = []
    for target, content in rendered_files:
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        written.append(target)
    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", dest="dataset_id", required=True, help="Dataset slug (e.g. oasis-mri)")
    parser.add_argument(
        "--modalities",
        required=True,
        help="Comma-separated modality list (e.g. T1w,DWI)",
    )
    parser.add_argument(
        "--data-class",
        required=True,
        choices=sorted(VALID_DATA_CLASSES),
        help="public_sync (pushable with remote) or local_only (push forbidden)",
    )
    parser.add_argument("--remote", default=None, help="DVC remote name for pushable public_sync datasets")
    parser.add_argument(
        "--no-push",
        action="store_true",
        help="Set push: false even for a public_sync dataset (e.g. local synthetic fixture)",
    )
    parser.add_argument("--adapter", default=None, help="Heuristic name or module:attr target")
    parser.add_argument("--raw-root", default=None, help="Repo-relative raw input directory")
    parser.add_argument("--clinical-dir", default=None, help="Optional repo-relative clinical directory")
    parser.add_argument("--source-profile", default=None, help="Source profile identifier")
    parser.add_argument(
        "--method-git-rev",
        default=None,
        help="Optional 40-char commit SHA for release stages (default writes a non-publishable placeholder)",
    )
    parser.add_argument(
        "--bids-validation-mode",
        default="strict",
        choices=sorted(VALID_BIDS_VALIDATION_MODES),
    )
    parser.add_argument("--with-clinical", action="store_true", help="Also scaffold clinical release pipeline")
    parser.add_argument("--with-adapter", action="store_true", help="Also scaffold adapter and test stubs")
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Optional directory for --with-adapter (e.g. out-of-tree private adapter package)",
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--template-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate and list target files without writing")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    modalities = [m.strip() for m in args.modalities.split(",") if m.strip()]
    push = False if args.no_push else None
    try:
        targets = scaffold_dataset(
            repo_root=args.repo_root,
            dataset_id=args.dataset_id,
            modalities=modalities,
            data_class=args.data_class,
            remote=args.remote,
            push=push,
            adapter=args.adapter,
            raw_root=args.raw_root,
            clinical_dir=args.clinical_dir,
            source_profile=args.source_profile,
            bids_validation_mode=args.bids_validation_mode,
            method_git_rev=args.method_git_rev,
            with_clinical=args.with_clinical,
            with_adapter=args.with_adapter,
            adapter_dir=args.adapter_dir,
            template_dir=args.template_dir,
            dry_run=args.dry_run,
            force=args.force,
        )
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    verb = "Would create" if args.dry_run else "Created"
    for target in targets:
        print(f"{verb}: {target}")
    adapter_note = (
        ""
        if args.with_adapter or args.adapter
        else "  0. Implement or register the heuristic adapter (or re-run with --with-adapter).\n"
    )
    print(
        "\nNext steps:\n"
        f"{adapter_note}"
        f"  1. Validate config: pixi run -e dicom2bids python -m flowline.datasets.stage check-config --check-adapter --config params/datasets/{args.dataset_id}.yaml\n"
        f"  2. Run tests/lint:  pixi run test\n"
        f"  3. Run conversion:  nice -n 19 pixi run dvc repro pipelines/dicom2bids-{args.dataset_id}/dvc.yaml\n"
        f"  4. Set real --method-git-rev in pipelines/publish-{args.dataset_id}-r1/dvc.yaml, then run:\n"
        f"     pixi run repro-safe pipelines/publish-{args.dataset_id}-r1/dvc.yaml"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
