#!/usr/bin/env python3
"""Validate a data-product QC table against contracts/data-product-qc-table-v{1,3}.md.

The QC table is the cross-cohort record of what a producer decided about each
source acquisition. It is a TSV rather than JSON, so it is specified in prose
and enforced here, the same split the asset index already uses
(contracts/data-product-assets-v1.md validated inside validate_release.py).

A table with a ``flags`` column is v3 and is additionally checked against the
shared registries contracts/qc-flags.tsv and contracts/qc-grade-sources.tsv
(with optional ``extra_grade_sources`` for downstream study extensions).
This file, both registries, the v3 contract and qc_report.py are pinned by
contracts/data-product-qc-v3.sha256.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = {
    "record_id",
    "source_dataset",
    "site",
    "subject_id",
    "session_id",
    "modality",
    "sequence",
    "membership",
    "status",
    "exclusion_stage",
    "reason",
    "release_asset_path",
    "qc_grade",
    "qc_grade_source",
}
V2_REQUIRED_COLUMNS = REQUIRED_COLUMNS | {"flags"}
STATUSES = {"included", "excluded"}
EXCLUSION_STAGES = {"membership", "selection", "structural_qc"}
V2_EXCLUSION_STAGES = EXCLUSION_STAGES | {"processing"}
REGISTRY_COLUMNS = ["code", "modalities", "emitted_by", "added", "meaning"]
GRADE_SOURCE_COLUMNS = ["source", "modalities", "emitted_by", "scale", "meaning"]
CONTRACTS = Path(__file__).absolute().parents[1] / "contracts"
DEFAULT_FLAG_REGISTRY = CONTRACTS / "qc-flags.tsv"
DEFAULT_GRADE_SOURCES = CONTRACTS / "qc-grade-sources.tsv"

# Column-name tokens that indicate content the contract prohibits: direct
# identifiers, participant attributes, and dates. Matched on "_"-separated
# tokens rather than as substrings so that legitimate names survive --
# "station_name" and "institution_name" are fine, "patient_name_raw" is not;
# "validated_on" is fine, "scan_date" is not; "storage" is fine, "age" is not.
#
# Projections must never carry direct-identifier columns alongside QC columns
# into a retained release artifact.
FORBIDDEN_TOKENS = {
    "age",
    "birth",
    "date",
    "dob",
    "gender",
    "patient",
    "sex",
}


class QcTableError(ValueError):
    """A QC table violates data-product-qc-table-v1 or -v3."""


def load_flag_registry(path: Path = DEFAULT_FLAG_REGISTRY) -> dict[str, dict[str, Any]]:
    """Return ``{code: {"modalities": set, "emitted_by": set, "added": str, "meaning": str}}``."""
    try:
        file_obj = path.open("r", encoding="utf-8", newline="")
    except FileNotFoundError as error:
        raise QcTableError(f"missing QC flag registry: {path}") from error
    with file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        if reader.fieldnames != REGISTRY_COLUMNS:
            raise QcTableError(f"{path.name} header must be {REGISTRY_COLUMNS}")
        registry: dict[str, dict[str, Any]] = {}
        for index, row in enumerate(reader, start=2):
            code = (row["code"] or "").strip()
            if not code or code != code.lower() or ";" in code:
                raise QcTableError(f"{path.name}:{index}:code must be a lower-case token: {code!r}")
            if code in registry:
                raise QcTableError(f"{path.name}:{index}:duplicate flag code {code!r}")
            if not (row["meaning"] or "").strip():
                raise QcTableError(f"{path.name}:{index}:meaning must be non-empty")
            registry[code] = {
                "modalities": set(filter(None, (row["modalities"] or "").split(";"))),
                "emitted_by": set(filter(None, (row["emitted_by"] or "").split(";"))),
                "added": row["added"],
                "meaning": row["meaning"],
            }
    return registry


def load_grade_sources(path: Path = DEFAULT_GRADE_SOURCES) -> dict[str, dict[str, Any]]:
    """Return ``{source: {"modalities": set, "emitted_by": set, "scale": ..., "meaning": str}}``.

    ``scale`` is a list of allowed grades best first (``a;b;c`` in the file), a
    ``(best, worst)`` numeric range (``num:5..1``), or ``None`` (``*``) when the
    source's vocabulary is not fixed yet and any value is accepted.
    """
    try:
        file_obj = path.open("r", encoding="utf-8", newline="")
    except FileNotFoundError as error:
        raise QcTableError(f"missing QC grade-source registry: {path}") from error
    with file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        if reader.fieldnames != GRADE_SOURCE_COLUMNS:
            raise QcTableError(f"{path.name} header must be {GRADE_SOURCE_COLUMNS}")
        sources: dict[str, dict[str, Any]] = {}
        for index, row in enumerate(reader, start=2):
            source = (row["source"] or "").strip()
            if not source or source in sources:
                raise QcTableError(f"{path.name}:{index}:source must be unique and non-empty: {source!r}")
            scale = (row["scale"] or "").strip()
            if not scale:
                raise QcTableError(f"{path.name}:{index}:scale must be '*' or ';'-separated grades")
            parsed: list[str] | tuple[float, float] | None
            if scale == "*":
                parsed = None
            elif scale.startswith("num:"):
                try:
                    best, worst = (float(bound) for bound in scale.removeprefix("num:").split(".."))
                except ValueError as error:
                    raise QcTableError(f"{path.name}:{index}:numeric scale must be num:BEST..WORST") from error
                parsed = (best, worst)
            else:
                parsed = scale.split(";")
            sources[source] = {
                "modalities": set(filter(None, (row["modalities"] or "").split(";"))),
                "emitted_by": set(filter(None, (row["emitted_by"] or "").split(";"))),
                "scale": parsed,
                "scale_text": scale,
                "meaning": row["meaning"],
            }
    return sources


def _validate_grade(
    grade: str, source: str, modality: str, sources: dict[str, dict[str, Any]], context: str
) -> None:
    entry = sources.get(source)
    if entry is None:
        raise QcTableError(f"{context}:grade source {source!r} is not in contracts/qc-grade-sources.tsv")
    if "any" not in entry["modalities"] and modality not in entry["modalities"]:
        raise QcTableError(
            f"{context}:grade source {source!r} is registered for {sorted(entry['modalities'])}, "
            f"not modality {modality!r}"
        )
    scale = entry["scale"]
    if isinstance(scale, tuple):
        try:
            value = float(grade)
        except ValueError:
            value = None
        if value is None or not min(scale) <= value <= max(scale):
            raise QcTableError(f"{context}:grade {grade!r} is not on the {source!r} scale {entry['scale_text']}")
    elif scale is not None and grade not in scale:
        raise QcTableError(f"{context}:grade {grade!r} is not on the {source!r} scale {entry['scale_text']}")


def _forbidden_tokens(column: str) -> set[str]:
    return {token for token in column.lower().split("_") if token in FORBIDDEN_TOKENS}


def _validate_release_asset_path(value: str, context: str) -> None:
    if "\\" in value:
        raise QcTableError(f"{context} must use POSIX separators: {value!r}")
    parts = value.split("/")
    if parts[0] != "data":
        raise QcTableError(f"{context} must be under data/: {value!r}")
    if any(part in {"", ".", ".."} for part in parts):
        raise QcTableError(f"{context} must be a normalized release-relative path: {value!r}")


def _validate_flags(
    value: str, modality: str, registry: dict[str, dict[str, Any]], context: str
) -> None:
    if not value:
        return
    codes = value.split(";")
    if any(not code for code in codes):
        raise QcTableError(f"{context}:flags must not contain empty codes: {value!r}")
    if codes != sorted(set(codes)):
        raise QcTableError(f"{context}:flags must be sorted and unique: {value!r}")
    for code in codes:
        entry = registry.get(code)
        if entry is None:
            raise QcTableError(f"{context}:flag {code!r} is not in contracts/qc-flags.tsv")
        if "any" not in entry["modalities"] and modality not in entry["modalities"]:
            raise QcTableError(
                f"{context}:flag {code!r} is registered for {sorted(entry['modalities'])}, "
                f"not modality {modality!r}"
            )


def validate_qc_table(
    path: Path,
    *,
    flag_registry: dict[str, dict[str, Any]] | None = None,
    grade_sources: dict[str, dict[str, Any]] | None = None,
    extra_grade_sources: Path | None = None,
) -> dict[str, Any]:
    """Validate one QC table. Returns a summary; raises QcTableError on violation."""
    try:
        file_obj = path.open("r", encoding="utf-8", newline="")
    except FileNotFoundError as error:
        raise QcTableError(f"missing QC table: {path}") from error

    with file_obj:
        reader = csv.DictReader(file_obj, delimiter="\t")
        columns = reader.fieldnames
        if columns is None:
            raise QcTableError(f"{path.name} has no header")
        if len(columns) != len(set(columns)):
            raise QcTableError(f"{path.name} has duplicate column names")
        version = 2 if "flags" in columns else 1
        required = V2_REQUIRED_COLUMNS if version == 2 else REQUIRED_COLUMNS
        missing = sorted(required - set(columns))
        if missing:
            raise QcTableError(f"{path.name} is missing required columns: {missing}")
        for column in columns:
            hits = _forbidden_tokens(column)
            if hits:
                raise QcTableError(
                    f"{path.name} column {column!r} indicates prohibited content "
                    f"({', '.join(sorted(hits))}); participant attributes belong in a "
                    "metadata/clinical/ file with role 'clinical'"
                )
        rows = list(reader)

    if not rows:
        raise QcTableError(f"{path.name} must contain at least one acquisition decision")

    stages = V2_EXCLUSION_STAGES if version == 2 else EXCLUSION_STAGES
    registry = None
    sources = None
    if version == 2:
        registry = flag_registry if flag_registry is not None else load_flag_registry()
        sources = dict(grade_sources) if grade_sources is not None else load_grade_sources()
        if extra_grade_sources is not None:
            sources.update(load_grade_sources(extra_grade_sources))

    record_ids: set[str] = set()
    included = 0
    for index, row in enumerate(rows, start=2):
        context = f"{path.name}:{index}"

        record_id = (row["record_id"] or "").strip()
        if not record_id:
            raise QcTableError(f"{context}:record_id must be non-empty")
        if record_id in record_ids:
            raise QcTableError(
                f"duplicate record_id {record_id!r} at {context}; the discriminator is "
                "too coarse for this cohort (see data-product-qc-table-v1.md)"
            )
        record_ids.add(record_id)

        for column in ("source_dataset", "subject_id", "modality"):
            if not (row[column] or "").strip():
                raise QcTableError(f"{context}:{column} must be non-empty")

        if version == 2:
            parts = record_id.split("/")
            if (
                len(parts) != 4
                or parts[0] != row["source_dataset"]
                or parts[1] != row["subject_id"]
                or parts[2] != row["session_id"]
                or not parts[3]
            ):
                raise QcTableError(
                    f"{context}:record_id must be source_dataset/subject_id/session_id/discriminator"
                )

        status = (row["status"] or "").strip()
        if status not in STATUSES:
            raise QcTableError(f"{context}:status must be one of {sorted(STATUSES)}: {status!r}")

        asset_path = (row["release_asset_path"] or "").strip()
        exclusion_stage = (row["exclusion_stage"] or "").strip()
        if status == "included":
            included += 1
            if exclusion_stage:
                raise QcTableError(
                    f"{context}:exclusion_stage must be empty on an included row"
                )
            if not asset_path:
                raise QcTableError(f"{context}:release_asset_path must be set on an included row")
            _validate_release_asset_path(asset_path, f"{context}:release_asset_path")
        else:
            if exclusion_stage not in stages:
                raise QcTableError(
                    f"{context}:exclusion_stage must be one of "
                    f"{sorted(stages)} on an excluded row: {exclusion_stage!r}"
                )
            if asset_path:
                raise QcTableError(
                    f"{context}:release_asset_path must be empty on an excluded row"
                )
            if not (row["reason"] or "").strip():
                raise QcTableError(f"{context}:reason must be set on an excluded row")

        # Grading is additive to status, so a grade is never required -- but an
        # ungrounded grade is, since a consumer cannot weigh a verdict whose
        # origin it cannot see.
        for prefix in ("", "upstream_"):
            grade = (row.get(f"{prefix}qc_grade") or "").strip()
            grade_source = (row.get(f"{prefix}qc_grade_source") or "").strip()
            if grade and not grade_source:
                raise QcTableError(f"{context}:{prefix}qc_grade_source must be set when {prefix}qc_grade is set")
            if grade_source and not grade:
                raise QcTableError(f"{context}:{prefix}qc_grade must be set when {prefix}qc_grade_source is set")
            if sources is not None and grade:
                _validate_grade(grade, grade_source, row["modality"], sources, f"{context}:{prefix}qc_grade")

        if registry is not None:
            _validate_flags((row["flags"] or "").strip(), row["modality"], registry, context)

        if "consumer_decision" in row:
            decision = (row["consumer_decision"] or "").strip()
            consumer_reason = (row.get("consumer_reason") or "").strip()
            if status == "excluded" and decision:
                raise QcTableError(f"{context}:consumer_decision must be empty on an excluded row")
            if status == "included" and decision not in {"kept", "dropped"}:
                raise QcTableError(f"{context}:consumer_decision must be kept or dropped: {decision!r}")
            if (decision == "dropped") != bool(consumer_reason):
                raise QcTableError(f"{context}:consumer_reason must be set exactly when dropped")

    return {
        "path": str(path),
        "version": version,
        "rows": len(rows),
        "included": included,
        "excluded": len(rows) - included,
        "columns": list(columns),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qc_table", type=Path, nargs="+")
    parser.add_argument("--flag-registry", type=Path, default=DEFAULT_FLAG_REGISTRY)
    parser.add_argument("--grade-sources", type=Path, default=DEFAULT_GRADE_SOURCES)
    args = parser.parse_args()
    failures = 0
    registry = None
    sources = None
    for path in args.qc_table:
        try:
            if registry is None or sources is None:
                registry = load_flag_registry(args.flag_registry)
                sources = load_grade_sources(args.grade_sources)
            summary = validate_qc_table(path, flag_registry=registry, grade_sources=sources)
        except QcTableError as error:
            failures += 1
            print(f"INVALID {path}: {error}")
            continue
        print(
            f"OK {path} (v{summary['version']}): {summary['rows']} rows "
            f"({summary['included']} included, {summary['excluded']} excluded)"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
