"""Project rich cohort inventories into the common acquisition-QC table.

Inventory builders retain cohort-specific provenance for internal accounting.
This module contains only the release-facing projection: acquisition identity,
membership, inclusion status, and the canonical exclusion-stage vocabulary.
Participant attributes and raw identifiers must never be copied into this
projection.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from flowline.datasets.data_products.validate_qc_table import validate_qc_table

QC_COLUMNS = (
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
    "flags",
)

# Rich inventories deliberately use more descriptive states. Only this map is
# allowed to cross into release evidence, where consumers rely on three stages.
_EXCLUSION_STAGE = {
    "included": "",
    "admin_approval_missing": "membership",
    "clinical_acquisition_override": "selection",
    "identity_rejected": "membership",
    "not_in_clinical_index": "membership",
    "not_in_clinical_roster": "membership",
    "not_in_delivery": "membership",
    "image_only": "membership",
    "clinical_only": "membership",
    "pre_filtered_known_unconvertible": "structural_qc",
    "no_image_session_found": "membership",
    "canonical_missing": "membership",
    "subject_not_archived": "membership",
    "ac_quarantined": "selection",
    "selection_evidence_ambiguous": "selection",
    "selection_evidence_conflict": "selection",
    "selection_evidence_missing": "selection",
    "not_selected": "selection",
    "not_attempted": "selection",
    "not_yet_attempted": "selection",
    "not_yet_converted": "selection",
    "site_conversion_blocked": "selection",
    "unresolved_multi_session": "selection",
    "modality_not_supported": "selection",
    "conversion_failed": "structural_qc",
    "conversion_output_missing": "structural_qc",
    "dwi_polarity_unconfirmed": "selection",
    "dwi_missing_nifti": "structural_qc",
    "dwi_missing_gradients": "structural_qc",
}


# Plain-language reason for an excluded row whose inventory gave none, so no
# release row says only "excluded". Every stage in _EXCLUSION_STAGE has one.
_DEFAULT_REASON = {
    "admin_approval_missing": "participant has no admin approval in official clinical tables",
    "clinical_acquisition_override": "clinical record designates a different acquisition",
    "identity_rejected": "image and clinical identity could not be corroborated",
    "not_in_clinical_index": "image has no entry in the clinical index",
    "not_in_clinical_roster": "image has no matching clinical entry",
    "not_in_delivery": "clinical entry has no image in the delivery",
    "image_only": "image has no matching clinical entry",
    "clinical_only": "clinical entry has no matching image",
    "pre_filtered_known_unconvertible": "known unconvertible before conversion",
    "no_image_session_found": "clinical entry has no matching image session in the delivery",
    "canonical_missing": "selected series is missing from the canonical DICOM tree",
    "subject_not_archived": "subject was not archived into the release",
    "ac_quarantined": "attenuation correction not verified for this series",
    "selection_evidence_ambiguous": "selection evidence is ambiguous",
    "selection_evidence_conflict": "selection evidence conflicts",
    "selection_evidence_missing": "selection evidence is missing",
    "not_selected": "another acquisition of the same visit was selected",
    "not_attempted": "conversion was not attempted",
    "not_yet_attempted": "conversion has not been attempted yet",
    "not_yet_converted": "not converted yet",
    "site_conversion_blocked": "conversion is blocked for this site",
    "unresolved_multi_session": "acquisition could not be assigned to one session",
    "modality_not_supported": "modality is not converted for this cohort",
    "conversion_failed": "conversion failed",
    "conversion_output_missing": "conversion produced no output",
    "dwi_polarity_unconfirmed": "DWI phase-encoding polarity could not be confirmed",
    "dwi_missing_nifti": "DWI conversion produced no NIfTI",
    "dwi_missing_gradients": "DWI conversion produced no gradient files",
}


def _flags(value: object) -> str:
    if isinstance(value, str):
        value = value.replace(",", ";").split(";")
    return ";".join(sorted({str(code).strip() for code in value or () if str(code).strip()}))


def _slug(value: object, fallback: str = "acq") -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "").strip()).strip("_")
    return token or fallback


def pseudonymize(value: object, prefix: str = "unknown") -> str:
    """Return a stable release-safe token for an identifier absent from BIDS."""
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def canonical_exclusion_stage(stage: object, status: object) -> str:
    """Translate an inventory state to the QC contract's stage vocabulary."""
    if str(status).strip() == "included":
        return ""
    value = str(stage or "").strip()
    if value in _EXCLUSION_STAGE:
        return _EXCLUSION_STAGE[value]
    raise ValueError(f"unmapped excluded inventory stage: {value!r}")


def project_rows(
    source_rows: list[dict[str, str]],
    *,
    source_dataset: str,
    row_builder: Callable[[dict[str, str]], dict[str, str]],
) -> list[dict[str, str]]:
    """Build and validate common rows from cohort-specific inventory rows.

    ``row_builder`` returns source-independent fields (site, subject_id,
    session_id, modality, sequence, membership, status, reason, asset path,
    grade, grade source, and flags as a ``;``-string or iterable). An excluded
    row without a reason gets the plain-language reason of its inventory stage. The record discriminator is made unique per
    subject/session from the sequence and a deterministic ordinal, so no raw
    date or identifier is needed when the rich inventory has repeated rows.
    """
    counters: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    result: list[dict[str, str]] = []
    for source in source_rows:
        projected = row_builder(source)
        status = str(projected.get("status", "")).strip()
        subject_id = str(projected.get("subject_id", "")).strip()
        session_id = str(projected.get("session_id", "")).strip()
        modality = str(projected.get("modality", "")).strip()
        sequence = _slug(projected.get("sequence"), modality or "acq")
        if not subject_id or not modality:
            raise ValueError("QC projection requires subject_id and modality")
        stage = canonical_exclusion_stage(projected.get("exclusion_stage"), status)
        key = (subject_id, session_id, sequence)
        counters[key] += 1
        discriminator = sequence
        if counters[key] > 1:
            discriminator = f"{sequence}-{counters[key]:02d}"
        row = {
            "record_id": f"{source_dataset}/{subject_id}/{session_id}/{discriminator}",
            "source_dataset": source_dataset,
            "site": str(projected.get("site", "")),
            "subject_id": subject_id,
            "session_id": session_id,
            "modality": modality,
            "sequence": sequence,
            "membership": str(projected.get("membership", "")),
            "status": status,
            "exclusion_stage": stage,
            "reason": str(projected.get("reason", "")).strip()
            or (_DEFAULT_REASON.get(str(projected.get("exclusion_stage", "")).strip(), "") if stage else ""),
            "release_asset_path": str(projected.get("release_asset_path", "")),
            "qc_grade": str(projected.get("qc_grade", "")),
            "qc_grade_source": str(projected.get("qc_grade_source", "")),
            "flags": _flags(projected.get("flags", "")),
        }
        result.append(row)

    result.sort(key=lambda row: row["record_id"])
    return result


def write_qc_table(path: Path, rows: list[dict[str, str]]) -> None:
    """Write and contract-validate a deterministic QC table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QC_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    validate_qc_table(path)


__all__ = [
    "QC_COLUMNS",
    "canonical_exclusion_stage",
    "project_rows",
    "pseudonymize",
    "write_qc_table",
]
