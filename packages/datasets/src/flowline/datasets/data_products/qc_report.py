#!/usr/bin/env python3
"""Summarise data-product QC tables for review.

Accepts QC tables (contracts/data-product-qc-table-v{1,3}.md) or release
directories, whose QC tables are found through release.json. Every table is
validated first. The summary answers, per site: how many acquisitions were
considered, how many were included, at which stage the rest were excluded,
which grades they carry, and which flags (with their registered meaning).
``--list`` prints the matching rows instead, so any number in the summary can
be traced to record IDs.

    python -m flowline.datasets.data_products.qc_report output/releases/synthetic-mri-r1
    python -m flowline.datasets.data_products.qc_report table.tsv --list --flag uptake_time_unknown
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from flowline.datasets.data_products.validate_qc_table import (
    DEFAULT_FLAG_REGISTRY,
    DEFAULT_GRADE_SOURCES,
    QcTableError,
    load_flag_registry,
    load_grade_sources,
    validate_qc_table,
)

STAGE_ORDER = ["membership", "selection", "structural_qc", "processing", "consumer"]
LIST_COLUMNS = [
    "record_id", "site", "status", "exclusion_stage", "reason", "qc_grade", "flags",
    "consumer_decision", "consumer_reason",
]


def qc_tables(target: Path) -> list[Path]:
    """Resolve a QC table path or a release directory to its QC tables."""
    if target.is_file():
        return [target]
    release_json = target / "release.json"
    if not release_json.is_file():
        raise QcTableError(f"{target} is neither a QC table nor a release directory")
    release = json.loads(release_json.read_text(encoding="utf-8"))
    evidence = (release.get("qc_policy") or {}).get("evidence") or []
    tables = [target / path for path in evidence if path.endswith(".tsv") and path.startswith("metadata/qc/")]
    if not tables:
        raise QcTableError(f"{target} declares no QC table in release.json:qc_policy.evidence")
    return tables


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [{key: (value or "").strip() for key, value in row.items()} for row in csv.DictReader(handle, delimiter="\t")]


def _flags(row: dict[str, str]) -> list[str]:
    return [code for code in row.get("flags", "").split(";") if code]


def summarise(rows: list[dict[str, str]], group_by: str) -> dict[str, Any]:
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    grades: Counter[tuple[str, str, str]] = Counter()
    flags_all: Counter[str] = Counter()
    flags_included: Counter[str] = Counter()
    reasons: Counter[tuple[str, str]] = Counter()
    for row in rows:
        key = row.get(group_by) or "(none)"
        groups[key]["considered"] += 1
        if row["status"] == "included":
            groups[key]["included"] += 1
            if "consumer_decision" in row:
                groups[key]["kept by consumer"] += row["consumer_decision"] == "kept"
            if row.get("consumer_decision") == "dropped":
                reasons[("consumer", row["consumer_reason"])] += 1
        else:
            groups[key][row["exclusion_stage"]] += 1
            reasons[(row["exclusion_stage"], row["reason"])] += 1
        if row.get("qc_grade"):
            grades[("qc_grade", row["qc_grade_source"], row["qc_grade"])] += 1
        if row.get("upstream_qc_grade"):
            grades[("upstream_qc_grade", row["upstream_qc_grade_source"], row["upstream_qc_grade"])] += 1
        for code in _flags(row):
            flags_all[code] += 1
            if row["status"] == "included":
                flags_included[code] += 1
    return {
        "groups": groups,
        "grades": grades,
        "flags_all": flags_all,
        "flags_included": flags_included,
        "reasons": reasons,
    }


def _reason_order(item: tuple[tuple[str, str], int]) -> tuple[int, int]:
    (stage, _reason), n = item
    return (STAGE_ORDER.index(stage) if stage in STAGE_ORDER else len(STAGE_ORDER), -n)


def _table(header: list[str], body: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in body]
    return lines


def render(
    path: Path,
    summary: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    sources: dict[str, dict[str, Any]],
    group_by: str,
    version: int,
) -> str:
    groups = summary["groups"]
    stages = [stage for stage in STAGE_ORDER if any(stage in counts for counts in groups.values())]
    consumer = ["kept by consumer"] if any("kept by consumer" in counts for counts in groups.values()) else []
    body = [
        [key, counts["considered"], counts["included"], *[counts[stage] for stage in stages], *[counts[c] for c in consumer]]
        for key, counts in sorted(groups.items())
    ]
    total = Counter()
    for counts in groups.values():
        total.update(counts)
    body.append(["**total**", total["considered"], total["included"], *[total[stage] for stage in stages], *[total[c] for c in consumer]])
    lines = [f"## {path} (v{version})", ""]
    lines += _table([group_by, "considered", "included", *[f"excluded: {stage}" for stage in stages], *consumer], body)

    if summary["reasons"]:
        lines += ["", "### Exclusion reasons", ""]
        lines += _table(
            ["stage", "reason", "n"],
            [[stage, reason, n] for (stage, reason), n in sorted(summary["reasons"].items(), key=_reason_order)],
        )
    if summary["grades"]:
        lines += ["", "### Grades (never change status)", ""]
        lines += _table(
            ["column", "source", "grade", "n", "scale (best first)"],
            [
                [column, source, grade, n, sources.get(source, {}).get("scale_text", "?")]
                for (column, source, grade), n in sorted(summary["grades"].items())
            ],
        )
    if summary["flags_all"]:
        lines += ["", "### Flags (never change status)", ""]
        lines += _table(
            ["flag", "included", "all rows", "emitted by", "meaning"],
            [
                [code, summary["flags_included"][code], n,
                 ";".join(sorted(registry.get(code, {}).get("emitted_by", ()))) or "?",
                 registry.get(code, {}).get("meaning", "NOT REGISTERED")]
                for code, n in sorted(summary["flags_all"].items(), key=lambda item: -item[1])
            ],
        )
    return "\n".join(lines) + "\n"


def matches(row: dict[str, str], args: argparse.Namespace) -> bool:
    if args.flag and args.flag not in _flags(row):
        return False
    if args.dropped and row.get("consumer_decision") != "dropped":
        return False
    if args.stage and row["exclusion_stage"] != args.stage:
        return False
    if args.status and row["status"] != args.status:
        return False
    if args.site and row.get("site") != args.site:
        return False
    return not args.grade or args.grade in {row.get("qc_grade"), row.get("upstream_qc_grade")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", type=Path, nargs="+", help="QC table(s) or release directories")
    parser.add_argument("--group-by", default="site", help="column to group the summary by (default: site)")
    parser.add_argument("--flag-registry", type=Path, default=DEFAULT_FLAG_REGISTRY)
    parser.add_argument("--grade-sources", type=Path, default=DEFAULT_GRADE_SOURCES)
    parser.add_argument("--list", action="store_true", help="print matching rows instead of the summary")
    parser.add_argument("--flag")
    parser.add_argument("--stage", choices=STAGE_ORDER[:-1])
    parser.add_argument("--dropped", action="store_true", help="only rows the consumer dropped")
    parser.add_argument("--status", choices=["included", "excluded"])
    parser.add_argument("--site")
    parser.add_argument("--grade")
    args = parser.parse_args(argv)

    registry = load_flag_registry(args.flag_registry)
    sources = load_grade_sources(args.grade_sources)
    if args.flag and args.flag not in registry:
        parser.error(f"--flag {args.flag!r} is not in {args.flag_registry}")
    try:
        tables = [table for target in args.targets for table in qc_tables(target)]
        validated = [(table, validate_qc_table(table, flag_registry=registry, grade_sources=sources)) for table in tables]
    except QcTableError as error:
        print(f"INVALID: {error}")
        return 1

    for table, info in validated:
        rows = read_rows(table)
        if args.list:
            writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
            writer.writerow(["table", *LIST_COLUMNS])
            for row in rows:
                if matches(row, args):
                    writer.writerow([table, *[row.get(column, "") for column in LIST_COLUMNS]])
            continue
        print(render(table, summarise(rows, args.group_by), registry, sources, args.group_by, info["version"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
