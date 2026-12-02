"""QC selection utilities aligned with Clinica.

``select_image_qc`` is a polars port of Clinica's ``select_image_qc`` (MIT,
Copyright (c) 2016-2026 ARAMIS Lab),
``clinica/converters/adni_to_bids/modality_converters/_qc_utils.py``. See
``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl


def select_image_qc(id_list: Sequence[str], mri_qc_subj: pl.DataFrame) -> int | None:
    """Select an image from several scans according to QC.

    Returns the chosen image ID (int) or None if no acceptable scan.
    """
    if not id_list:
        return None

    int_ids = [int(imageuid) for imageuid in id_list]
    image_ids = [f"I{imageuid}" for imageuid in id_list]

    if mri_qc_subj.is_empty():
        return max(int_ids)

    required_cols = {"loni_image", "series_selected", "series_quality"}
    if not required_cols.issubset(set(mri_qc_subj.columns)):
        return max(int_ids)

    images_qc = mri_qc_subj.filter(pl.col("loni_image").is_in(image_ids))

    if images_qc.is_empty():
        return max(int_ids)

    series_selected = images_qc.get_column("series_selected")
    if series_selected.sum() == 1:
        selected = images_qc.filter(pl.col("series_selected") == 1).head(1)
        return int(selected.get_column("loni_image")[0][1:])

    images_not_rejected = images_qc.filter(pl.col("series_quality") < 4)
    if images_not_rejected.is_empty():
        qc_ids = {int(qc_id[1:]) for qc_id in images_qc.get_column("loni_image").unique()}
        no_qc_ids = list(set(int_ids) - qc_ids)
        if not no_qc_ids:
            return None
        return max(no_qc_ids)

    series_quality = [q if q > 0 else 4 for q in images_not_rejected["series_quality"].to_list()]
    best_q = int(np.amin(series_quality))
    if best_q == 4:
        best_q = -1
    images_best_qc = images_not_rejected.filter(pl.col("series_quality") == best_q)
    if images_best_qc.height == 1:
        return int(images_best_qc.get_column("loni_image")[0][1:])

    best_ids = [int(x[1:]) for x in images_best_qc.get_column("loni_image").unique()]
    return max(best_ids) if best_ids else None
