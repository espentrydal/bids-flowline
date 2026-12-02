"""Datasets-owned ADNI clinical observations/profile v1; no study eligibility.

Source coding and descriptive histories only. Consumers choose cohort policy.
This file is mirrored byte-for-byte with its contract document and digest pin.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

DEFAULT_CONVERSION_MONTHS = (12, 18, 24, 36, 60, 120)
DEFAULT_FOLLOWUP_MONTHS = (0, 6, 12, 18, 24, 36, 60, 120)
DAYS_PER_MONTH = 365.25 / 12
COLUMNS = (
    "participant_id",
    "visit_id",
    "selected",
    "reason",
    "evidence_json",
    "open_unknowns_json",
)
PHASES = {"ADNI1", "ADNIGO", "ADNI2", "ADNI3", "ADNI4"}
FIELDS = {
    "visit_date",
    "diagnosis",
    "etiology",
    "identity_match_status",
    "visit_code",
    "phase",
    "diagnosis_source",
    "record_index",
}


def distribution(values: list[int]) -> dict:
    import numpy as np

    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0}
    return {
        "n": len(values),
        "min": float(values.min()),
        **{f"p{q}": float(np.quantile(values, q / 100)) for q in (10, 25, 75, 90)},
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def validate_cutoffs(values, *, allow_zero: bool) -> list[float]:
    if not values or any(
        not math.isfinite(v) or v < 0 or (not allow_zero and v == 0) for v in values
    ):
        raise ValueError(
            "cutoffs must be finite, nonempty and positive (follow-up may include zero)"
        )
    return sorted(set(values))


def followup_summary(rows: list[dict], cutoffs: list[float]) -> dict:
    return {
        "participants": len(rows),
        "no_diagnostic_dates": sum(row["dates"] == 0 for row in rows),
        "one_diagnostic_date": sum(row["dates"] == 1 for row in rows),
        "followup_days": distribution([row["days"] for row in rows]),
        "diagnostic_dates": distribution([row["dates"] for row in rows]),
        "at_least_two_dates_and_minimum_followup_months": {
            f"{months:g}": sum(
                row["dates"] >= 2 and row["days"] >= months * DAYS_PER_MONTH
                for row in rows
            )
            for months in cutoffs
        },
    }


def summarize(
    records: list[dict],
    *,
    conversion_months=DEFAULT_CONVERSION_MONTHS,
    followup_months=DEFAULT_FOLLOWUP_MONTHS,
) -> dict:
    conversion_months = validate_cutoffs(conversion_months, allow_zero=False)
    followup_months = validate_cutoffs(followup_months, allow_zero=True)
    people = defaultdict(lambda: defaultdict(list))
    excluded_rows = Counter()
    for row in records:
        if row["rid"] is None or row["examdate"] is None:
            excluded_rows["missing_identity_or_date"] += 1
            continue
        people[row["rid"]][row["examdate"]].append(row)
    conflicts, counts = Counter(), Counter()
    stable = {"cn": [], "ad": []}
    conversions = []
    for visits in people.values():
        if any(
            r.get("etiology") == "conflicting" for day in visits.values() for r in day
        ):
            conflicts["source_etiology_conflict"] += 1
            continue
        if any(len({r["diagnosis"] for r in day}) != 1 for day in visits.values()):
            conflicts["same_day_conflicting_stage"] += 1
            continue
        if any(
            len({r["dx"] for r in day if r["dx"] is not None}) > 1
            for day in visits.values()
            if day[0]["diagnosis"] == 3
        ):
            conflicts["same_day_conflicting_dementia_etiology"] += 1
            continue
        ordered = [
            {
                "date": dt,
                "diagnosis": day[0]["diagnosis"],
                "ad_supported": any(r["dx"] == "ad" for r in day),
            }
            for dt, day in sorted(visits.items())
        ]
        if any(v["diagnosis"] not in (1, 2, 3) for v in ordered):
            conflicts["unmapped_diagnostic_stage"] += 1
            continue
        counts["participants_without_conflicting_or_unmapped_stages"] += 1
        first = ordered[0]
        routine_dates = sorted(
            dt
            for dt, day in visits.items()
            if any(
                r.get("viscode2") and not str(r["viscode2"]).lower().startswith("sc")
                for r in day
            )
        )
        all_dates = sorted(visits)
        observation = {}
        for label, dates in (
            ("all_diagnostic_dates", all_dates),
            ("non_screening_diagnostic_dates", routine_dates),
        ):
            observation[label] = {
                "dates": len(dates),
                "days": (dates[-1] - dates[0]).days if dates else 0,
            }
        if all(v["diagnosis"] == 1 for v in ordered):
            stable["cn"].append(observation)
        if all(v["diagnosis"] == 3 for v in ordered):
            counts["stable_dementia_stage"] += 1
            if all(v["ad_supported"] for v in ordered):
                stable["ad"].append(observation)
            else:
                counts["stable_dementia_without_AD_support_at_every_date"] += 1
        mci = [v for v in ordered if v["diagnosis"] == 2]
        if not mci:
            continue
        first_mci = mci[0]
        if any(v["diagnosis"] == 3 and v["date"] <= first_mci["date"] for v in ordered):
            counts["MCI_with_prior_dementia_not_incident_conversion"] += 1
            continue
        future_ad = [
            v for v in ordered if v["ad_supported"] and v["date"] > first_mci["date"]
        ]
        if not future_ad:
            counts["MCI_without_later_AD_supported_record"] += 1
            continue
        first_ad = future_ad[0]
        # An earlier dementia visit with unknown etiology is not silently dated
        # as AD; the provisional transition remains visible but is flagged.
        earlier_dementia = any(
            v["diagnosis"] == 3 and first_mci["date"] < v["date"] < first_ad["date"]
            for v in ordered
        )
        last_mci = max(v["date"] for v in mci if v["date"] < first_ad["date"])
        following = [v for v in ordered if v["date"] > first_ad["date"]]
        conversions.append(
            {
                "first_mci_to_first_ad_days": (
                    first_ad["date"] - first_mci["date"]
                ).days,
                "last_mci_to_first_ad_days": (first_ad["date"] - last_mci).days,
                "first_observation_mci": first["diagnosis"] == 2,
                "earlier_dementia_without_AD_support": earlier_dementia,
                "later_CN_or_MCI": any(v["diagnosis"] in (1, 2) for v in following),
                "later_dementia_without_AD_support": any(
                    v["diagnosis"] == 3 and not v["ad_supported"] for v in following
                ),
            }
        )
    result = {
        "participants_with_dated_records": len(people),
        "excluded_rows": dict(excluded_rows),
        "excluded_participant_conflicts": dict(conflicts),
        "other_trajectory_counts": dict(counts),
        "conversions": {},
        "stable_groups": {},
    }
    groups = {
        "documented_MCI_to_AD_supported_record": conversions,
        "without_observed_later_CN_or_MCI": [
            r for r in conversions if not r["later_CN_or_MCI"]
        ],
        "without_later_reversion_or_unsupported_AD_followup": [
            r
            for r in conversions
            if not r["later_CN_or_MCI"] and not r["later_dementia_without_AD_support"]
        ],
        "without_intervening_or_later_unsupported_dementia_or_reversion": [
            r
            for r in conversions
            if not r["later_CN_or_MCI"]
            and not r["later_dementia_without_AD_support"]
            and not r["earlier_dementia_without_AD_support"]
        ],
    }
    for name, cohort in groups.items():
        result["conversions"][name] = {
            "participants": len(cohort),
            "first_observation_mci_participants": sum(
                row["first_observation_mci"] for row in cohort
            ),
            "earlier_dementia_without_AD_support_participants": sum(
                row["earlier_dementia_without_AD_support"] for row in cohort
            ),
            **{
                origin: distribution([r[origin] for r in cohort])
                for origin in (
                    "first_mci_to_first_ad_days",
                    "last_mci_to_first_ad_days",
                )
            },
            "within_months_from_first_observed_mci": {
                f"{months:g}": sum(
                    row["first_mci_to_first_ad_days"] <= months * DAYS_PER_MONTH
                    for row in cohort
                )
                for months in conversion_months
            },
            "within_months_from_last_observed_mci": {
                f"{months:g}": sum(
                    row["last_mci_to_first_ad_days"] <= months * DAYS_PER_MONTH
                    for row in cohort
                )
                for months in conversion_months
            },
        }
    for label, observations in stable.items():
        result["stable_groups"][label] = {
            measure: followup_summary(
                [row[measure] for row in observations], followup_months
            )
            for measure in ("all_diagnostic_dates", "non_screening_diagnostic_dates")
        }
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code(value: str) -> int | None:
    try:
        number = float(value)
        return int(number) if math.isfinite(number) and number.is_integer() else None
    except (ValueError, TypeError):
        return None


def _date(value: str) -> str | None:
    try:
        if "-" in value:
            year, month, day = map(int, value.split("-"))
        else:
            month, day, year = map(int, value.split("/"))
        return date(year, month, day).isoformat()
    except (TypeError, ValueError):
        return None


def normalize_dxsum(path: Path, source_ref: str) -> list[dict]:
    """Keep every source row, including stubs/conflicts, with content-bound IDs."""
    if (
        not source_ref
        or source_ref.startswith("/")
        or "\\" in source_ref
        or any(p in {"", ".", ".."} for p in source_ref.split("/"))
    ):
        raise ValueError("source reference must be normalized and release-relative")
    digest = sha256(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"RID", "PTID", "PHASE", "EXAMDATE"} <= set(reader.fieldnames or []):
            raise ValueError("DXSUM requires RID, PTID, PHASE and EXAMDATE")
        raw = [
            {k: (v or "").strip() for k, v in row.items() if k is not None}
            for row in reader
        ]
    if not raw:
        raise ValueError("DXSUM is empty")
    by_rid, by_ptid = defaultdict(set), defaultdict(set)
    for row in raw:
        by_rid[row["RID"]].add(row["PTID"])
        by_ptid[row["PTID"]].add(row["RID"])
    observations = []
    for index, row in enumerate(raw, start=1):
        ptid, rid, phase = row["PTID"], row["RID"], row["PHASE"]
        identity_ok = (
            bool(re.fullmatch(r"\d{3}_S_\d{4,}", ptid))
            and _code(rid) is not None
            and _code(rid) > 0
        )
        identity_ok = identity_ok and len(by_rid[rid]) == len(by_ptid[ptid]) == 1
        visit_id = (
            "vis-"
            + hashlib.sha256(
                json.dumps([digest, index], separators=(",", ":")).encode()
            ).hexdigest()[:24]
        )
        participant = (
            "sub-ADNI" + ptid.replace("_", "")
            if identity_ok
            else "unresolved-" + visit_id
        )
        source = {
            "kind": "clinical_table",
            "source_ref": source_ref,
            "source_sha256": digest,
            "locator": visit_id,
        }
        evidence, unknowns = {}, []

        def put(name, value, *, unknowns=unknowns, evidence=evidence, source=source):
            if value is None or value == "":
                unknowns.append(name)
            else:
                evidence[name] = {"value": value, "source": source}

        put("record_index", index)
        put(
            "identity_match_status",
            "source_consistent" if identity_ok else "unresolved",
        )
        if not identity_ok:
            unknowns.append("clinical_identity")
        put("phase", phase)
        put("visit_code", row.get("VISCODE2"))
        put("visit_date", _date(row["EXAMDATE"]))
        field = "DIAGNOSIS"
        diagnosis = _code(row.get(field, ""))
        # A nonblank malformed harmonized value is not replaced by a legacy code.
        if not row.get(field, ""):
            if phase == "ADNI1":
                field, diagnosis = "DXCURREN", _code(row.get("DXCURREN", ""))
            elif phase in {"ADNIGO", "ADNI2"}:
                field = "DXCHANGE"
                diagnosis = {1: 1, 7: 1, 9: 1, 2: 2, 4: 2, 8: 2, 3: 3, 5: 3, 6: 3}.get(
                    _code(row.get(field, ""))
                )
        if phase not in PHASES or diagnosis not in {1, 2, 3}:
            diagnosis = None
        put("diagnosis_source", field if diagnosis is not None else None)
        put("diagnosis", diagnosis)
        etiology = None
        if diagnosis == 3:
            if phase == "ADNI1":
                ad, other = (
                    _code(row.get("DXAD", "")) == 1,
                    _code(row.get("DXOTHDEM", "")) == 1,
                )
                etiology = (
                    "conflicting"
                    if ad and other
                    else "ad"
                    if ad
                    else "other"
                    if other
                    else None
                )
            else:
                etiology = {1: "ad", 2: "other"}.get(_code(row.get("DXDDUE", "")))
            put("etiology", etiology)
        observations.append(
            {
                "participant_id": participant,
                "visit_id": visit_id,
                "selected": "false",
                "reason": "source observations; cohort eligibility not evaluated",
                "evidence_json": json.dumps(
                    evidence, sort_keys=True, separators=(",", ":")
                ),
                "open_unknowns_json": json.dumps(
                    sorted(set(unknowns)), separators=(",", ":")
                ),
            }
        )
    return sorted(
        observations, key=lambda row: (row["participant_id"], row["visit_id"])
    )


def read_observations(path: Path, *, expected_source_sha256: str) -> list[dict]:
    """Validate the clinical-visit envelope and return source facts, not labels."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_source_sha256):
        raise ValueError("source SHA-256 required")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("clinical observation columns do not match v1")
        rows = list(reader)
    return decode_observations(rows, expected_source_sha256=expected_source_sha256)


def decode_observations(rows: list[dict], *, expected_source_sha256: str) -> list[dict]:
    """Validate the same envelope in memory for reproducible producer checks."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_source_sha256):
        raise ValueError("source SHA-256 required")
    if not rows:
        raise ValueError("clinical observations are empty")
    seen, facts = set(), []
    for row in rows:
        if None in row or any(
            value is None or "\n" in value or "\t" in value for value in row.values()
        ):
            raise ValueError("malformed clinical row")
        key = (row["participant_id"], row["visit_id"])
        if (
            not all(key)
            or key in seen
            or row["selected"] != "false"
            or not row["reason"]
        ):
            raise ValueError(
                "duplicate, incomplete or preselected clinical observation"
            )
        seen.add(key)
        evidence = json.loads(row["evidence_json"])
        unknowns = json.loads(row["open_unknowns_json"])
        if (
            not isinstance(unknowns, list)
            or any(type(u) is not str or not u for u in unknowns)
            or len(set(unknowns)) != len(unknowns)
        ):
            raise ValueError("invalid clinical unknowns")
        if (
            not isinstance(evidence, dict)
            or not evidence
            or not set(evidence) <= FIELDS
        ):
            raise ValueError("invalid clinical evidence fields")
        for name, field in evidence.items():
            if not isinstance(field, dict) or set(field) != {"value", "source"}:
                raise ValueError("invalid clinical evidence")
            source = field["source"]
            if (
                not isinstance(source, dict)
                or set(source) != {"kind", "source_ref", "source_sha256", "locator"}
                or source["kind"] != "clinical_table"
                or source["locator"] != row["visit_id"]
                or source["source_sha256"] != expected_source_sha256
            ):
                raise ValueError("clinical evidence source pin mismatch")
            ref = source["source_ref"]
            if (
                not isinstance(ref, str)
                or ref.startswith("/")
                or "\\" in ref
                or any(p in {"", ".", ".."} for p in ref.split("/"))
            ):
                raise ValueError("unsafe clinical source reference")
            value = field["value"]
            if type(value) not in (str, int) or value == "":
                raise ValueError("invalid clinical scalar")
            if name == "diagnosis" and (
                type(value) is not int or value not in {1, 2, 3}
            ):
                raise ValueError("invalid diagnosis stage")
            if name == "etiology" and value not in {"ad", "other", "conflicting"}:
                raise ValueError("invalid etiology")
            if name == "identity_match_status" and value not in {
                "source_consistent",
                "unresolved",
            }:
                raise ValueError("invalid identity status")
            if (
                name == "visit_date"
                and date.fromisoformat(str(value)).isoformat() != value
            ):
                raise ValueError("invalid diagnostic date")
        values = {name: field["value"] for name, field in evidence.items()}
        if not {"identity_match_status", "record_index"} <= values.keys():
            raise ValueError("clinical identity status and source row required")
        if type(values["record_index"]) is not int or values["record_index"] < 1:
            raise ValueError("invalid source record index")
        expected_id = (
            "vis-"
            + hashlib.sha256(
                json.dumps(
                    [expected_source_sha256, values["record_index"]],
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()[:24]
        )
        if row["visit_id"] != expected_id:
            raise ValueError(
                "source record locator does not match row index and source hash"
            )
        if values.get("diagnosis") is not None and values.get("phase") not in PHASES:
            raise ValueError("diagnosis cannot use an unsupported phase")
        if "etiology" in values and values.get("diagnosis") != 3:
            raise ValueError("dementia etiology requires a dementia stage")
        identity = values["identity_match_status"] == "source_consistent"
        facts.append(
            {
                "participant_id": row["participant_id"],
                "visit_id": row["visit_id"],
                "rid": row["participant_id"] if identity else None,
                "examdate": date.fromisoformat(values["visit_date"])
                if "visit_date" in values
                else None,
                "diagnosis": values.get("diagnosis"),
                "viscode2": values.get("visit_code"),
                "phase": values.get("phase"),
                "identity_consistent": identity,
                "dx": "ad"
                if values.get("etiology") == "ad"
                else "dementia_other"
                if values.get("etiology") == "other"
                else None,
                "etiology": values.get("etiology"),
                "unknowns": unknowns,
            }
        )
    if list(seen) and [
        (row["participant_id"], row["visit_id"]) for row in rows
    ] != sorted(seen):
        raise ValueError("clinical observations must be sorted")
    return facts


def load_profile(root: Path, expected_sha256: str) -> tuple[dict, list[dict]]:
    """Read a content-pinned local profile, or an inventoried clinical payload."""
    path = root / "metadata/clinical-profile.json"
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
        or sha256(path) != expected_sha256
    ):
        raise ValueError("clinical profile SHA-256 mismatch")
    value = json.loads(path.read_text())
    if (
        value.get("schema_version") != 1
        or value.get("artifact_type") != "adni-clinical-source-profile"
        or value.get("cohort_eligibility_evaluated") is not False
    ):
        raise ValueError("unsupported clinical source profile")
    if value.get("observations_artifact") != "data/clinical/observations.tsv":
        raise ValueError("unsupported clinical observations path")
    source_ref = value.get("source_ref")
    if (
        not isinstance(source_ref, str)
        or not source_ref.startswith("data/clinical/")
        or "\\" in source_ref
        or any(part in {"", ".", ".."} for part in source_ref.split("/"))
    ):
        raise ValueError("unsafe clinical profile source reference")
    observations = root / value["observations_artifact"]
    if sha256(observations) != value["observations_sha256"]:
        raise ValueError("clinical observations SHA-256 mismatch")
    return value, read_observations(
        observations, expected_source_sha256=value["source_sha256"]
    )
