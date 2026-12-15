"""Cohort-neutral dataset evaluation: pre/post conversion diff and clinical robustness report.

Joins pre-conversion candidate tables (``candidates.tsv``), post-conversion QC
tables (``*-scans.tsv``), and optional normalized clinical core tables
(``clinical_core.py``) without duplicating demographics, diagnoses, or dates into
acquisition or QC artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .candidate_rows import acquisition_id as candidate_acquisition_id
from .clinical_core import validate_clinical_core

_ZERO_SHA256 = "0" * 64

DIFF_COLUMNS: tuple[str, ...] = (
    "acquisition_id",
    "subject_id",
    "session_id",
    "site",
    "modality",
    "pre_selected",
    "pre_reason",
    "post_status",
    "post_exclusion_stage",
    "post_reason",
    "transition",
    "pre_scanner",
    "post_scanner",
    "scanner_discrepancy",
)

AUDIT_COLUMNS: tuple[str, ...] = (
    "acquisition_id",
    "subject_id",
    "session_id",
    "site",
    "modality",
    "stage_source",
    "status",
    "exclusion_stage",
    "reason",
    "qc_grade",
    "qc_grade_source",
    "scanner_source",
    "manufacturer",
    "scanner_model",
    "protocol_name",
    "clinical_match",
    "sex",
    "age",
    "diagnosis_coarse",
    "diagnosis_raw",
    "visit_date",
    "approval_status",
)


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _write_tsv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _extract_pre_scanner(row: dict[str, str]) -> dict[str, str]:
    out = {
        "manufacturer": (row.get("manufacturer") or "").strip(),
        "scanner_model": (row.get("scanner_model") or "").strip(),
        "protocol_name": (row.get("protocol_name") or "").strip(),
    }
    raw_json = (row.get("header_fields_json") or "").strip()
    if raw_json and raw_json != "{}":
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            parsed = {}
        if isinstance(parsed, dict):
            mapping = (
                ("manufacturer", "Manufacturer"),
                ("scanner_model", "ManufacturersModelName"),
                ("protocol_name", "ProtocolName"),
            )
            for col, tag in mapping:
                if not out[col] and isinstance(parsed.get(tag), dict):
                    val = parsed[tag].get("value")
                    if val is not None:
                        out[col] = str(val).strip()
    return out


def _scanner_label(manufacturer: str, model: str) -> str:
    parts = [p for p in (manufacturer.strip(), model.strip()) if p]
    return " / ".join(parts) if parts else "unknown"


def _infer_site(row: dict[str, str], subject_id: str) -> str:
    site = (row.get("site") or "").strip()
    if site:
        return site
    if subject_id.startswith("sub-ADNI") and "S" in subject_id[8:]:
        return subject_id[8:].split("S", 1)[0]
    return ""


def _pre_key(row: dict[str, str]) -> str:
    acq_id = (row.get("acquisition_id") or "").strip()
    if acq_id:
        return acq_id
    return "|".join(
        (
            (row.get("participant_id") or row.get("subject_id") or "").strip(),
            (row.get("session_id") or "").strip(),
            (row.get("acquisition_type") or row.get("modality") or "").strip().lower(),
            (row.get("series_ref") or "").strip(),
        )
    )


def _post_key(row: dict[str, str], dataset_id: str = "") -> str:
    acq_id = (row.get("acquisition_id") or "").strip()
    if acq_id:
        return acq_id
    subject_id = (row.get("subject_id") or "").strip()
    session_id = (row.get("session_id") or "").strip()
    seq = (row.get("sequence") or "").strip()
    if dataset_id and subject_id and session_id and seq.startswith("I") and seq[1:].isdigit() and int(seq[1:]) >= 1:
        return candidate_acquisition_id(
            dataset_id,
            f"{dataset_id}/source",
            _ZERO_SHA256,
            f"provider-image/{int(seq[1:])}",
            participant_id=subject_id,
            session_id=session_id,
        )
    return (row.get("record_id") or "").strip()


def _load_clinical_index(
    clinical_path: Path | None,
) -> tuple[dict[tuple[str, str], dict[str, str]], dict[str, dict[str, str]], set[str]]:
    if clinical_path is None:
        return {}, {}, set()
    validate_clinical_core(clinical_path)
    rows = _read_tsv(clinical_path)
    by_session: dict[tuple[str, str], dict[str, str]] = {}
    by_subject: dict[str, dict[str, str]] = {}
    subjects: set[str] = set()
    for row in rows:
        sub = row["subject_id"].strip()
        ses = row["session_id"].strip()
        subjects.add(sub)
        if ses:
            by_session[(sub, ses)] = row
        prior = by_subject.get(sub)
        if prior is None:
            by_subject[sub] = row
        else:
            prior_score = (bool(prior["diagnosis_coarse"]), bool(prior["sex"]), prior["visit_date"])
            cand_score = (bool(row["diagnosis_coarse"]), bool(row["sex"]), row["visit_date"])
            if cand_score > prior_score:
                by_subject[sub] = row
    return by_session, by_subject, subjects


def _flag_small_cells(
    table_name: str, counts: dict[str, int], min_cell_size: int, out: list[dict[str, Any]]
) -> None:
    for key, count in sorted(counts.items()):
        if 0 < count < min_cell_size:
            out.append({"table": table_name, "key": key, "count": count})


def evaluate_dataset(
    *,
    pre_path: Path | None = None,
    post_path: Path | None = None,
    clinical_path: Path | None = None,
    dataset_id: str | None = None,
    output_diff: Path | None = None,
    output_local_audit: Path | None = None,
    min_cell_size: int = 5,
) -> dict[str, Any]:
    """Evaluate pre/post acquisition accounting and optional clinical robustness."""
    if pre_path is None and post_path is None:
        raise ValueError("at least one of pre_path or post_path is required")
    if min_cell_size < 1:
        raise ValueError("min_cell_size must be >= 1")

    pre_rows = _read_tsv(pre_path) if pre_path is not None else []
    post_rows = _read_tsv(post_path) if post_path is not None else []
    clin_by_session, clin_by_subject, clin_subjects = _load_clinical_index(clinical_path)

    pre_by_key: dict[str, dict[str, str]] = {}
    for row in pre_rows:
        key = _pre_key(row)
        if key in pre_by_key:
            raise ValueError(f"duplicate pre-conversion key: {key}")
        pre_by_key[key] = row

    effective_dataset_id = dataset_id or ""
    if not effective_dataset_id and post_rows:
        effective_dataset_id = (post_rows[0].get("source_dataset") or "").strip()

    post_by_key: dict[str, dict[str, str]] = {}
    for row in post_rows:
        key = _post_key(row, effective_dataset_id)
        if key in post_by_key:
            raise ValueError(f"duplicate post-conversion key: {key}")
        post_by_key[key] = row

    diff_rows: list[dict[str, str]] = []
    transition_counts: Counter[str] = Counter()
    post_drop_by_stage: Counter[str] = Counter()
    post_drop_by_reason: Counter[str] = Counter()
    scanner_discrepancy_count = 0

    if pre_rows and post_rows:
        for key in sorted(set(pre_by_key) | set(post_by_key)):
            pre = pre_by_key.get(key)
            post = post_by_key.get(key)
            subject_id = (
                (post.get("subject_id") if post else None)
                or (pre.get("participant_id") if pre else None)
                or (pre.get("subject_id") if pre else None)
                or ""
            ).strip()
            session_id = (
                (post.get("session_id") if post else None)
                or (pre.get("session_id") if pre else None)
                or ""
            ).strip()
            site = _infer_site(post or pre or {}, subject_id)
            modality = (
                (post.get("modality") if post else None)
                or (pre.get("acquisition_type") if pre else None)
                or (pre.get("modality") if pre else None)
                or ""
            ).strip().lower()

            pre_sel = (pre.get("selected") or "").strip().lower() if pre else ""
            pre_reason = (pre.get("reason") or "").strip() if pre else ""
            post_status = (post.get("status") or "").strip().lower() if post else ""
            post_stage = (post.get("exclusion_stage") or "").strip() if post else ""
            post_reason = (post.get("reason") or "").strip() if post else ""

            if pre and post:
                if pre_sel == "true":
                    transition = (
                        "selected_to_included"
                        if post_status == "included"
                        else "selected_to_excluded"
                    )
                else:
                    transition = (
                        "unselected_to_included"
                        if post_status == "included"
                        else "unselected_to_excluded"
                    )
            elif pre:
                transition = (
                    "selected_missing_in_post"
                    if pre_sel == "true"
                    else "unselected_missing_in_post"
                )
            else:
                transition = (
                    "post_only_included"
                    if post_status == "included"
                    else "post_only_excluded"
                )

            transition_counts[transition] += 1
            if transition == "selected_to_excluded":
                post_drop_by_stage[post_stage or "unknown"] += 1
                post_drop_by_reason[post_reason or "unknown"] += 1

            pre_sc = (
                _extract_pre_scanner(pre)
                if pre
                else {"manufacturer": "", "scanner_model": "", "protocol_name": ""}
            )
            pre_sc_label = _scanner_label(pre_sc["manufacturer"], pre_sc["scanner_model"])
            post_sc_label = (
                _scanner_label(post.get("manufacturer", ""), post.get("scanner_model", ""))
                if post
                else "unknown"
            )
            discrepancy = (
                "true"
                if (
                    pre is not None
                    and post is not None
                    and pre_sc_label != "unknown"
                    and post_sc_label != "unknown"
                    and pre_sc_label.lower() != post_sc_label.lower()
                )
                else "false"
            )
            if discrepancy == "true":
                scanner_discrepancy_count += 1

            diff_rows.append(
                {
                    "acquisition_id": key,
                    "subject_id": subject_id,
                    "session_id": session_id,
                    "site": site,
                    "modality": modality,
                    "pre_selected": pre_sel,
                    "pre_reason": pre_reason,
                    "post_status": post_status,
                    "post_exclusion_stage": post_stage,
                    "post_reason": post_reason,
                    "transition": transition,
                    "pre_scanner": pre_sc_label,
                    "post_scanner": post_sc_label,
                    "scanner_discrepancy": discrepancy,
                }
            )
        if output_diff is not None:
            _write_tsv(output_diff, DIFF_COLUMNS, diff_rows)

    using_post = bool(post_rows)
    active_rows = post_rows if using_post else pre_rows
    stage_source = "post_conversion" if using_post else "pre_conversion"

    acq_subjects: set[str] = set()
    included_subjects: set[str] = set()
    audit_rows: list[dict[str, str]] = []

    by_modality_status: Counter[str] = Counter()
    by_scanner_source: Counter[str] = Counter()
    by_scanner: Counter[str] = Counter()
    by_modality_diagnosis: Counter[str] = Counter()
    by_site_modality_diagnosis: Counter[str] = Counter()
    by_scanner_diagnosis: Counter[str] = Counter()
    by_modality_sex: Counter[str] = Counter()
    clinical_match_counts: Counter[str] = Counter()
    ages_by_dx: dict[str, list[float]] = defaultdict(list)
    missing_age_by_dx: Counter[str] = Counter()
    subjects_by_modality_dx: dict[str, set[str]] = defaultdict(set)

    inferred_dataset = dataset_id or ""
    for row in active_rows:
        if using_post:
            key = _post_key(row, effective_dataset_id)
            subject_id = (row.get("subject_id") or "").strip()
            session_id = (row.get("session_id") or "").strip()
            site = _infer_site(row, subject_id)
            modality = (row.get("modality") or "").strip().lower()
            status = (row.get("status") or "").strip().lower()
            is_usable = status == "included"
            excl_stage = (row.get("exclusion_stage") or "").strip()
            reason = (row.get("reason") or "").strip()
            qc_grade = (row.get("qc_grade") or "").strip()
            qc_grade_source = (row.get("qc_grade_source") or "").strip()
            scanner_source = (row.get("scanner_source") or "").strip() or "not_recorded"
            manufacturer = (row.get("manufacturer") or "").strip()
            scanner_model = (row.get("scanner_model") or "").strip()
            protocol_name = (row.get("protocol_name") or "").strip()
            if not inferred_dataset:
                inferred_dataset = (row.get("source_dataset") or "").strip()
        else:
            key = _pre_key(row)
            subject_id = (row.get("participant_id") or row.get("subject_id") or "").strip()
            session_id = (row.get("session_id") or "").strip()
            site = _infer_site(row, subject_id)
            modality = (row.get("acquisition_type") or row.get("modality") or "").strip().lower()
            selected = (row.get("selected") or "").strip().lower() == "true"
            status = "planned_selected" if selected else "planned_unselected"
            is_usable = selected
            excl_stage = "" if selected else "selection"
            reason = (row.get("reason") or "").strip()
            qc_grade = (row.get("qc_grade") or "").strip()
            qc_grade_source = (row.get("qc_grade_source") or "").strip()
            sc = _extract_pre_scanner(row)
            manufacturer = sc["manufacturer"]
            scanner_model = sc["scanner_model"]
            protocol_name = sc["protocol_name"]
            scanner_source = (
                "dicom_header"
                if any((manufacturer, scanner_model, protocol_name))
                else "not_recorded"
            )

        if subject_id:
            acq_subjects.add(subject_id)
            if is_usable:
                included_subjects.add(subject_id)

        by_modality_status[f"{modality}|{status}"] += 1
        by_scanner_source[scanner_source] += 1
        scanner_lbl = _scanner_label(manufacturer, scanner_model)
        if is_usable:
            by_scanner[scanner_lbl] += 1

        clin_row: dict[str, str] | None = None
        match_kind = "no_clinical_table"
        if clinical_path is not None:
            if (subject_id, session_id) in clin_by_session:
                clin_row = clin_by_session[(subject_id, session_id)]
                match_kind = "exact_session"
            elif subject_id in clin_by_subject:
                clin_row = clin_by_subject[subject_id]
                match_kind = "subject_fallback"
            else:
                match_kind = "unmatched"

        sex = (clin_row.get("sex") or "").strip() if clin_row else ""
        age_str = (clin_row.get("age") or "").strip() if clin_row else ""
        dx = (clin_row.get("diagnosis_coarse") or "").strip() if clin_row else ""
        dx_raw = (clin_row.get("diagnosis_raw") or "").strip() if clin_row else ""
        visit_date = (clin_row.get("visit_date") or "").strip() if clin_row else ""
        approval = (clin_row.get("approval_status") or "").strip() if clin_row else ""

        if is_usable and clinical_path is not None:
            dx_bucket = dx or "unlabeled"
            sex_bucket = sex or "unknown"
            site_bucket = site or "unknown"
            clinical_match_counts[match_kind] += 1
            by_modality_diagnosis[f"{modality}|{dx_bucket}"] += 1
            by_site_modality_diagnosis[f"{site_bucket}|{modality}|{dx_bucket}"] += 1
            by_scanner_diagnosis[f"{scanner_lbl}|{dx_bucket}"] += 1
            by_modality_sex[f"{modality}|{sex_bucket}"] += 1
            if subject_id:
                subjects_by_modality_dx[f"{modality}|{dx_bucket}"].add(subject_id)
            if age_str:
                try:
                    ages_by_dx[dx_bucket].append(float(age_str))
                except ValueError:
                    missing_age_by_dx[dx_bucket] += 1
            else:
                missing_age_by_dx[dx_bucket] += 1

        audit_rows.append(
            {
                "acquisition_id": key,
                "subject_id": subject_id,
                "session_id": session_id,
                "site": site,
                "modality": modality,
                "stage_source": stage_source,
                "status": status,
                "exclusion_stage": excl_stage,
                "reason": reason,
                "qc_grade": qc_grade,
                "qc_grade_source": qc_grade_source,
                "scanner_source": scanner_source,
                "manufacturer": manufacturer,
                "scanner_model": scanner_model,
                "protocol_name": protocol_name,
                "clinical_match": match_kind,
                "sex": sex,
                "age": age_str,
                "diagnosis_coarse": dx,
                "diagnosis_raw": dx_raw,
                "visit_date": visit_date,
                "approval_status": approval,
            }
        )

    if output_local_audit is not None:
        _write_tsv(output_local_audit, AUDIT_COLUMNS, audit_rows)

    age_summary: dict[str, dict[str, Any]] = {}
    for dx_bucket in sorted(set(ages_by_dx) | set(missing_age_by_dx)):
        vals = ages_by_dx.get(dx_bucket, [])
        entry: dict[str, Any] = {
            "n": len(vals),
            "missing": missing_age_by_dx.get(dx_bucket, 0),
        }
        if vals:
            entry["mean"] = round(statistics.fmean(vals), 2)
            entry["median"] = round(statistics.median(vals), 2)
            if len(vals) >= min_cell_size:
                entry["min"] = round(min(vals), 2)
                entry["max"] = round(max(vals), 2)
            else:
                entry["min_max_suppressed_small_cell"] = True
        age_summary[dx_bucket] = entry

    small_cells: list[dict[str, Any]] = []
    _flag_small_cells("by_modality_status", dict(by_modality_status), min_cell_size, small_cells)
    _flag_small_cells("by_scanner", dict(by_scanner), min_cell_size, small_cells)
    if clinical_path is not None:
        _flag_small_cells("by_modality_diagnosis", dict(by_modality_diagnosis), min_cell_size, small_cells)
        _flag_small_cells(
            "by_site_modality_diagnosis", dict(by_site_modality_diagnosis), min_cell_size, small_cells
        )
        _flag_small_cells("by_scanner_diagnosis", dict(by_scanner_diagnosis), min_cell_size, small_cells)
        _flag_small_cells("by_modality_sex", dict(by_modality_sex), min_cell_size, small_cells)

    summary: dict[str, Any] = {
        "schema_version": 1,
        "dataset_id": inferred_dataset or "unknown",
        "primary_stage": stage_source,
        "min_cell_size": min_cell_size,
        "counts": {
            "pre_total": len(pre_rows),
            "pre_selected": sum(
                1 for r in pre_rows if (r.get("selected") or "").strip().lower() == "true"
            ),
            "pre_unselected": sum(
                1 for r in pre_rows if (r.get("selected") or "").strip().lower() != "true"
            ),
            "post_total": len(post_rows),
            "post_included": sum(
                1 for r in post_rows if (r.get("status") or "").strip().lower() == "included"
            ),
            "post_excluded": sum(
                1 for r in post_rows if (r.get("status") or "").strip().lower() != "included"
            ),
            "acquisition_subjects": len(acq_subjects),
            "usable_subjects": len(included_subjects),
        },
        "by_modality_status": dict(sorted(by_modality_status.items())),
        "by_scanner_source": dict(sorted(by_scanner_source.items())),
        "by_scanner_usable": dict(sorted(by_scanner.items())),
        "small_cells_flagged": small_cells,
    }

    if pre_rows and post_rows:
        summary["pre_vs_post"] = {
            "transitions": dict(sorted(transition_counts.items())),
            "selected_to_excluded_by_stage": dict(sorted(post_drop_by_stage.items())),
            "selected_to_excluded_by_reason": dict(sorted(post_drop_by_reason.items())),
            "scanner_discrepancy_count": scanner_discrepancy_count,
        }

    if clinical_path is not None:
        summary["clinical"] = {
            "subject_membership": {
                "both": len(acq_subjects & clin_subjects),
                "clinical_only": len(clin_subjects - acq_subjects),
                "image_only": len(acq_subjects - clin_subjects),
            },
            "usable_clinical_match": dict(sorted(clinical_match_counts.items())),
            "by_modality_diagnosis": dict(sorted(by_modality_diagnosis.items())),
            "subjects_by_modality_diagnosis": {
                k: len(v) for k, v in sorted(subjects_by_modality_dx.items())
            },
            "by_site_modality_diagnosis": dict(sorted(by_site_modality_diagnosis.items())),
            "by_scanner_diagnosis": dict(sorted(by_scanner_diagnosis.items())),
            "by_modality_sex": dict(sorted(by_modality_sex.items())),
            "age_summary_by_diagnosis": age_summary,
        }

    return summary


def compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Return a concise terminal-friendly view omitting high-cardinality per-site maps."""
    out: dict[str, Any] = {
        "schema_version": summary.get("schema_version"),
        "dataset_id": summary.get("dataset_id"),
        "primary_stage": summary.get("primary_stage"),
        "counts": summary.get("counts"),
        "by_modality_status": summary.get("by_modality_status"),
        "by_scanner_source": summary.get("by_scanner_source"),
        "small_cells_count": len(summary.get("small_cells_flagged") or []),
    }
    if "pre_vs_post" in summary:
        out["pre_vs_post"] = summary["pre_vs_post"]
    if "clinical" in summary:
        clin = summary["clinical"]
        out["clinical"] = {
            "subject_membership": clin.get("subject_membership"),
            "usable_clinical_match": clin.get("usable_clinical_match"),
            "by_modality_diagnosis": clin.get("by_modality_diagnosis"),
            "subjects_by_modality_diagnosis": clin.get("subjects_by_modality_diagnosis"),
            "by_modality_sex": clin.get("by_modality_sex"),
            "age_summary_by_diagnosis": clin.get("age_summary_by_diagnosis"),
            "site_cells_count": len(clin.get("by_site_modality_diagnosis") or {}),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pre", type=Path, default=None, help="Pre-conversion candidates.tsv")
    parser.add_argument("--post", type=Path, default=None, help="Post-conversion *-scans.tsv")
    parser.add_argument("--clinical", type=Path, default=None, help="Normalized clinical core TSV")
    parser.add_argument("--dataset-id", default=None, help="Dataset identifier label")
    parser.add_argument("--output-summary", required=True, type=Path, help="Non-identifying summary JSON")
    parser.add_argument("--output-diff", type=Path, default=None, help="Optional pre-vs-post diff TSV")
    parser.add_argument(
        "--output-local-audit",
        type=Path,
        default=None,
        help="Optional local-only joined acquisition + clinical TSV (workdir only; never push)",
    )
    parser.add_argument("--min-cell-size", type=int, default=5, help="Flag aggregate cells below this size")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Print concise terminal summary (full JSON is still written to --output-summary)",
    )
    args = parser.parse_args(argv)

    summary = evaluate_dataset(
        pre_path=args.pre,
        post_path=args.post,
        clinical_path=args.clinical,
        dataset_id=args.dataset_id,
        output_diff=args.output_diff,
        output_local_audit=args.output_local_audit,
        min_cell_size=args.min_cell_size,
    )
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    printed = compact_summary(summary) if args.compact else summary
    print(json.dumps(printed, indent=2, sort_keys=True), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
