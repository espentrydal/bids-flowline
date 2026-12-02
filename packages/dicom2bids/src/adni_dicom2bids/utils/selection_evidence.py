"""Acquisition-level evidence from the same MRI selection call used to convert."""
from __future__ import annotations

import re

import polars as pl

from ..metadata.known_errors import DWI_KNOWN_ERRORS, T1_KNOWN_ERRORS


def select_with_evidence(handler, subject_id, viscode, candidates, qc_df=None):
    """Return selected scans and a complete image-ID keyed decision map.

    Never infer a known-error rejection from field strength. Policy remains in
    the handlers; this function records their gates and calls their selector.
    """
    t1 = handler.modality_name == "T1"
    id_col = "ImageUID" if t1 else "IMAGEUID"
    strength_col = "MagStrength" if t1 else "MAGSTRENGTH"
    known = T1_KNOWN_ERRORS if t1 else DWI_KNOWN_ERRORS
    rows = candidates.to_dicts()
    if not rows:
        return [], {}
    if id_col not in candidates.columns:
        raise ValueError(f"Selection evidence requires {id_col}")
    ids = [str(row[id_col]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate acquisition IDs in selection candidates")
    if (subject_id, viscode) in known:
        return [], {image: {"reason_code": "known_error_session", "selection_rule": ""} for image in ids}
    eligible, tier = handler._select_t1_tier(candidates) if t1 else (handler._filter_dwi_sequences(candidates), None)
    eligible_ids = {str(row[id_col]) for row in eligible.to_dicts()}
    selected = handler._select_scans_from_candidates(subject_id, viscode, candidates, qc_df)
    selected_ids = {str(scan.image_id) for scan in selected}
    evidence = {}
    for row, image in zip(rows, ids):
        reason = ""
        if image not in selected_ids:
            strength = row.get(strength_col)
            if image not in eligible_ids:
                if t1 and str(row.get("Sequence", "")).lower().endswith(("_nd", " nd")):
                    reason = "uncorrected_nd_copy"
                elif t1 and row.get("Orig/Proc") != "Original":
                    reason = "non_original_acquisition"
                elif t1 and not re.search(r"mp[-_ ]?rage|spgr|ir[-_ ]?fspgr|t1", str(row.get("Sequence", "")).lower()):
                    reason = "sequence_not_eligible"
                elif strength_col in candidates.columns and strength is None:
                    reason = "field_strength_unknown"
                elif strength is not None and float(strength) < 2.9:
                    reason = "below_3t_selection_gate"
                elif t1 and selected:
                    reason = "lower_priority_t1_candidate"
                else:
                    reason = "sequence_not_eligible"
            elif strength_col in candidates.columns and strength is None:
                reason = "field_strength_unknown"
            elif strength is not None and float(strength) < 2.9:
                reason = "below_3t_selection_gate"
            elif selected:
                reason = "alternative_acquisition_selected"
            else:
                reason = "no_acceptable_qc_candidate"
                if not t1:
                    participant_qc = qc_df
                    if participant_qc is not None and "RID" in participant_qc.columns:
                        participant_qc = participant_qc.filter(pl.col("RID").cast(pl.String) == str(int(subject_id.split("_")[-1])))
                    if participant_qc is not None and "series_type" in participant_qc.columns:
                        participant_qc = participant_qc.filter(pl.col("series_type") == "DTI")
                    if participant_qc is None or participant_qc.is_empty():
                        reason = "multiple_candidates_without_qc"
        rule = ""
        if image in selected_ids:
            scan = next(scan for scan in selected if str(scan.image_id) == image)
            rule = scan.selection_tier or tier or "dwi_qc_selection"
        evidence[image] = {"reason_code": reason, "selection_rule": rule}
    return selected, evidence
