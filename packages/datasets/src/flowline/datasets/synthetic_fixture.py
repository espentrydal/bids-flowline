"""Deterministic minimal synthetic MRI fixture generator (zero real research data)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np

DEFAULT_SUBJECTS = ("sub-SYN001", "sub-SYN002")


def _write_deterministic_nii_gz(image: nib.Nifti1Image, target: Path) -> None:
    """Write a deterministic gzip-compressed NIfTI (mtime=0, empty filename)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_nii = image.to_bytes()
    with target.open("wb") as raw_handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_handle, mtime=0) as gz:
            gz.write(raw_nii)


def generate_synthetic_mri_fixture(
    root: Path,
    *,
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS,
    session_id: str = "ses-01",
) -> tuple[Path, Path]:
    """Create tiny valid synthetic T1w + DWI NIfTI inputs and a clinical TSV.

    Returns ``(raw_dir, clinical_dir)`` under ``root``.
    """
    raw_dir = root / "raw"
    clinical_dir = root / "clinical"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clinical_dir.mkdir(parents=True, exist_ok=True)

    affine = np.eye(4, dtype=np.float32)
    t1_data = np.arange(4 * 4 * 4, dtype=np.int16).reshape((4, 4, 4))
    dwi_data = np.arange(4 * 4 * 4 * 2, dtype=np.int16).reshape((4, 4, 4, 2))

    t1_header = {
        "EchoTime": 0.003,
        "FlipAngle": 9,
        "MagneticFieldStrength": 3.0,
        "Manufacturer": "SyntheticVendor",
        "RepetitionTime": 2.3,
    }
    dwi_header = {
        "EchoTime": 0.089,
        "MagneticFieldStrength": 3.0,
        "Manufacturer": "SyntheticVendor",
        "PhaseEncodingDirection": "j-",
        "RepetitionTime": 8.5,
        "TotalReadoutTime": 0.05,
    }

    for sub in subjects:
        ses_dir = raw_dir / sub / session_id
        ses_dir.mkdir(parents=True, exist_ok=True)

        t1_img = nib.Nifti1Image(t1_data, affine)
        t1_img.header.set_xyzt_units("mm", "sec")
        _write_deterministic_nii_gz(t1_img, ses_dir / "T1w.nii.gz")
        (ses_dir / "T1w.json").write_text(
            json.dumps(t1_header, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        dwi_img = nib.Nifti1Image(dwi_data, affine)
        dwi_img.header.set_xyzt_units("mm", "sec")
        _write_deterministic_nii_gz(dwi_img, ses_dir / "dwi.nii.gz")
        (ses_dir / "dwi.bval").write_text("0 1000\n", encoding="utf-8")
        (ses_dir / "dwi.bvec").write_text("0 1\n0 0\n0 0\n", encoding="utf-8")
        (ses_dir / "dwi.json").write_text(
            json.dumps(dwi_header, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    rows = [
        "participant_id\tsource_dataset\tcohort_group",
        *(f"{sub}\tsynthetic-mri\tcontrol" for sub in subjects),
    ]
    (clinical_dir / "participants.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return raw_dir, clinical_dir
