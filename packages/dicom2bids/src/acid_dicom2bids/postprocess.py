"""Post-conversion tools for ACID BIDS datasets."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from datetime import date
from pathlib import Path
import re

import click

from dicom2bids_utils.session_naming import format_bids_session, months_between

logger = logging.getLogger(__name__)
DATE_SESSION_RE = re.compile(r"^ses-(\d{8})$")


def validate_bids_dataset(
    bids_dir: Path,
    json_output: Path | None = None,
    validator_image: str = "bids/validator:latest",
    container_runtime: str = "auto",
) -> bool:
    """Run bids-validator in a container and optionally write JSON output."""
    bids_abs = bids_dir.absolute()
    runtime = _resolve_container_runtime(container_runtime)
    if runtime in {"singularity", "apptainer"}:
        image_ref = validator_image
        if not any(image_ref.startswith(prefix) for prefix in ("docker://", "library://", "oras://")):
            image_ref = f"docker://{image_ref}"
        command = [
            runtime,
            "run",
            "--cleanenv",
            "--pwd",
            "/src",
            "-B",
            f"{bids_abs}:/data:ro",
            image_ref,
            "/data",
            "--json",
        ]
    else:
        command = [
            runtime,
            "run",
            "--rm",
            "-v",
            f"{bids_abs}:/data:ro",
            validator_image,
            "/data",
            "--json",
        ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "container runtime not found in PATH (expected singularity/apptainer, podman, or docker)"
        ) from exc

    payload: dict[str, object]
    try:
        payload = json.loads(result.stdout) if result.stdout.strip() else {}
    except json.JSONDecodeError:
        payload = {}

    if not payload:
        payload = {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }

    if json_output is not None:
        json_output.parent.mkdir(parents=True, exist_ok=True)
        json_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return result.returncode == 0


def normalize_bids_sessions(bids_dir: Path, dry_run: bool = False) -> dict[str, object]:
    """Normalize ses-YYYYMMDD sessions to ADNI-style ses-M###."""
    renamed = 0
    skipped = 0
    collisions = 0
    mapping: dict[str, dict[str, str]] = {}

    for subject_dir in sorted(p for p in bids_dir.glob("sub-*") if p.is_dir()):
        dated_sessions: list[tuple[Path, date, str]] = []
        for session_dir in sorted(p for p in subject_dir.glob("ses-*") if p.is_dir()):
            match = DATE_SESSION_RE.match(session_dir.name)
            if not match:
                continue
            session_date = _parse_date(match.group(1))
            if session_date is None:
                continue
            dated_sessions.append((session_dir, session_date, session_dir.name))

        if not dated_sessions:
            continue

        dated_sessions.sort(key=lambda item: item[1])
        baseline = dated_sessions[0][1]
        subject_mapping: dict[str, str] = {}

        for session_dir, session_date, old_name in dated_sessions:
            new_name = f"ses-{format_bids_session(months_between(baseline, session_date))}"
            subject_mapping[old_name] = new_name
            if old_name == new_name:
                skipped += 1
                continue
            rename_collisions = _move_session_contents(
                session_dir=session_dir,
                new_session_name=new_name,
                dry_run=dry_run,
            )
            collisions += rename_collisions
            renamed += 1

        mapping[subject_dir.name] = subject_mapping

    return {
        "bids_root": str(bids_dir),
        "renamed_sessions": renamed,
        "skipped_sessions": skipped,
        "collisions": collisions,
        "dry_run": dry_run,
        "session_mapping": mapping,
    }


def _move_session_contents(session_dir: Path, new_session_name: str, dry_run: bool) -> int:
    source_name = session_dir.name
    target_dir = session_dir.parent / new_session_name
    collisions = 0

    for source_file in sorted(path for path in session_dir.rglob("*") if path.is_file()):
        rel = source_file.relative_to(session_dir)
        renamed_file = rel.name.replace(source_name, new_session_name)
        target_file = target_dir / rel.parent / renamed_file
        if target_file.exists():
            collisions += 1
            logger.warning("Target already exists, skipping: %s", target_file)
            continue
        if dry_run:
            continue
        target_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_file), str(target_file))

    if dry_run:
        return collisions

    for directory in sorted((p for p in session_dir.rglob("*") if p.is_dir()), reverse=True):
        if not any(directory.iterdir()):
            directory.rmdir()
    if session_dir.exists() and not any(session_dir.iterdir()):
        session_dir.rmdir()

    return collisions


def _parse_date(value: str) -> date | None:
    if len(value) != 8 or not value.isdigit():
        return None
    try:
        return date(int(value[:4]), int(value[4:6]), int(value[6:8]))
    except ValueError:
        return None


def _resolve_container_runtime(requested: str) -> str:
    if requested != "auto":
        if shutil.which(requested):
            return requested
        raise FileNotFoundError(f"requested container runtime not found: {requested}")

    for candidate in ("singularity", "apptainer", "podman", "docker"):
        if shutil.which(candidate):
            return candidate

    raise FileNotFoundError("no supported container runtime found")


@click.group()
def main() -> None:
    """ACID post-conversion helper commands."""


@main.command("normalize-sessions")
@click.argument("bids_directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, help="Print planned normalization without changing files.")
@click.option(
    "--report-json",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional JSON report path.",
)
def normalize_sessions_command(bids_directory: Path, dry_run: bool, report_json: Path | None) -> None:
    report = normalize_bids_sessions(bids_directory, dry_run=dry_run)
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    click.echo(json.dumps(report, indent=2))


@main.command("validate-bids")
@click.argument("bids_directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--json-out",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional path to store bids-validator JSON output.",
)
@click.option(
    "--validator-image",
    default="bids/validator:latest",
    show_default=True,
    help="Container image to use for BIDS validation.",
)
@click.option(
    "--container-runtime",
    default="auto",
    show_default=True,
    help="Container runtime: auto, singularity, apptainer, podman, or docker.",
)
def validate_bids_command(
    bids_directory: Path,
    json_out: Path | None,
    validator_image: str,
    container_runtime: str,
) -> None:
    ok = validate_bids_dataset(
        bids_directory,
        json_output=json_out,
        validator_image=validator_image,
        container_runtime=container_runtime,
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
