"""Account for scanner-native ADNI PET tracer identity by Series ID."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from .delivery import load_pet_delivery
from .image_index import UNKNOWN_TRACER, build_pet_image_index


ACCOUNTING_KEY = ("Raw ZIP", "Raw Member", "Series ID")
ACCOUNTING_REQUIRED_COLUMNS = {
    *ACCOUNTING_KEY,
    "Resolved Tracer",
    "Tracer Status",
}


def apply_tracer_accounting(index: pl.DataFrame, path: Path) -> pl.DataFrame:
    """Apply audited tracer decisions to a scanner-native PET image index.

    Every indexed raw record must match exactly one accounting row by its source
    ZIP, member directory, and ADNI Series ID. This deliberately prevents an
    accounting artifact from being reused with a different delivery.
    """
    accounting = pl.read_parquet(path)
    missing = ACCOUNTING_REQUIRED_COLUMNS.difference(accounting.columns)
    if missing:
        raise ValueError(f"PET tracer accounting missing columns: {sorted(missing)}")
    if accounting.select(pl.struct(ACCOUNTING_KEY).is_duplicated().any()).item():
        raise ValueError("PET tracer accounting has duplicate raw-record keys")

    joined = index.join(
        accounting.select(
            [
                pl.col("Raw ZIP").alias("_zip_path"),
                pl.col("Raw Member").alias("_zip_member_dir"),
                pl.col("Series ID"),
                pl.col("Resolved Tracer"),
                pl.col("Tracer Status").alias("Tracer Accounting Status"),
                pl.col("Evidence ZIP").alias("Tracer Evidence ZIP"),
                pl.col("Evidence Member").alias("Tracer Evidence Member"),
                pl.col("Evidence Processing Stage").alias("Tracer Evidence Stage"),
            ]
        ),
        on=["_zip_path", "_zip_member_dir", "Series ID"],
        how="left",
    )
    if joined.get_column("Resolved Tracer").null_count():
        unmatched = joined.filter(pl.col("Resolved Tracer").is_null()).select(
            ["_zip_path", "_zip_member_dir", "Series ID"]
        )
        raise ValueError(
            "PET tracer accounting has no exact raw-record match for "
            f"{unmatched.height} indexed series: {unmatched.head(3).to_dicts()}"
        )
    return joined.drop("TRACER").rename({"Resolved Tracer": "TRACER"})


def reconcile_tracer_accounting(raw: pl.DataFrame, evidence: pl.DataFrame) -> pl.DataFrame:
    """Return one reason-coded tracer decision for every raw series."""
    evidence_by_series: dict[int, list[dict[str, object]]] = {}
    for row in evidence.iter_rows(named=True):
        evidence_by_series.setdefault(int(row["Series ID"]), []).append(row)

    rows: list[dict[str, object]] = []
    for raw_row in raw.iter_rows(named=True):
        series_id = int(raw_row["Series ID"])
        raw_tracer = str(raw_row["TRACER"])
        matches = evidence_by_series.get(series_id, [])
        stated = sorted(
            {
                str(match["TRACER"])
                for match in matches
                if str(match["TRACER"]) != UNKNOWN_TRACER
            }
        )

        if raw_tracer != UNKNOWN_TRACER:
            contradictory = bool(stated and stated != [raw_tracer])
            status = "contradictory" if contradictory else (
                "direct_dicom_non_fdg" if raw_tracer != "FDG" else "direct_dicom_fdg"
            )
            tracer = UNKNOWN_TRACER if contradictory else raw_tracer
        elif len(stated) == 1:
            tracer = stated[0]
            status = "evidence_override_fdg" if tracer == "FDG" else "evidence_override_non_fdg"
        elif len(stated) > 1:
            tracer = UNKNOWN_TRACER
            status = "contradictory"
        else:
            tracer = UNKNOWN_TRACER
            status = "unresolved"

        preferred = sorted(
            matches,
            key=lambda row: (
                0 if row.get("Processing Stage") == 3 else 1,
                int(row.get("Processing Stage") or 99),
                str(row["_zip_path"]),
                str(row["_zip_member_dir"]),
            ),
        )
        source = preferred[0] if len(stated) == 1 and preferred else None
        rows.append(
            {
                "Subject": raw_row["Subject"],
                "Series ID": series_id,
                "Image ID": raw_row["Image ID"],
                "Raw Tracer": raw_tracer,
                "Resolved Tracer": tracer,
                "Tracer Status": status,
                "Raw ZIP": raw_row["_zip_path"],
                "Raw Member": raw_row["_zip_member_dir"],
                "Evidence Match Count": len(matches),
                "Evidence Tracers": ",".join(stated),
                "Evidence Series ID": source["Series ID"] if source else None,
                "Evidence ZIP": source["_zip_path"] if source else None,
                "Evidence Member": source["_zip_member_dir"] if source else None,
                "Evidence Processing Stage": source["Processing Stage"] if source else None,
            }
        )
    return pl.DataFrame(rows).sort(["Series ID", "Image ID"])


def build_accounting(raw_manifest: Path, evidence_manifest: Path) -> pl.DataFrame:
    raw_delivery = load_pet_delivery(raw_manifest)
    evidence_delivery = load_pet_delivery(evidence_manifest)
    if raw_delivery.delivery_type != "scanner_native":
        raise ValueError("Raw tracer-accounting delivery must be scanner_native")
    if evidence_delivery.delivery_type != "preprocessed":
        raise ValueError("Tracer evidence delivery must be preprocessed")
    raw = build_pet_image_index(raw_delivery.archives[0].parent, delivery=raw_delivery)
    evidence = build_pet_image_index(
        evidence_delivery.archives[0].parent, delivery=evidence_delivery
    )
    if raw is None or evidence is None:
        raise ValueError("Tracer accounting requires non-empty raw and evidence deliveries")
    return reconcile_tracer_accounting(raw, evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--evidence-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()

    accounting = build_accounting(args.raw_manifest, args.evidence_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    accounting.write_parquet(args.output)
    counts = {
        row["Tracer Status"]: row["len"]
        for row in accounting.group_by("Tracer Status").len().sort("Tracer Status").to_dicts()
    }
    summary = {
        "raw_series": accounting.height,
        "raw_subjects": accounting.get_column("Subject").n_unique(),
        "status_counts": counts,
        "publishable_fdg_series": accounting.filter(
            pl.col("Resolved Tracer") == "FDG"
        ).height,
        "quarantined_series": accounting.filter(
            pl.col("Resolved Tracer") == UNKNOWN_TRACER
        ).height,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
