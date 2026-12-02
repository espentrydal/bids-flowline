"""ADNI 3T-MRI ZIP delivery layout contract.

The MRI IDA delivery (``raw-compressed/adni-mri/3t-mri*.zip``) ships DICOMs in
the standard ADNI layout::

    ADNI/<PTID>/<sequence>/<timestamp>/I<image_id>/*.dcm

MRI is now converted straight from the ZIPs via ``build_mri_image_index``
(see test_adni_mri_image_index.py), which supplies each T1/DWI scan its
``_zip_path``/``_zip_member_dir`` for ``extract_zip_dicom_path``. The
``find_dicom_path`` lookup remains an *extracted-tree* fallback only — these
tests pin the member layout and that fallback's behaviour (it finds nothing in
a ZIP-only root, while the ``extract_zip_dicom_path`` primitive works).
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

from adni_dicom2bids.utils.path_finder import ADNIPathFinder

# Matches ADNI MRI DICOM member paths inside ZIP archives.
MEMBER_RE = re.compile(
    r"^ADNI/(?P<subject>[^/]+)/(?P<sequence>[^/]+)/"
    r"(?P<timestamp>[^/]+)/(?P<image>I\d+)/[^/]+\.dcm$"
)

# Real member shapes observed in the 3t-mri*.zip delivery (T1 MPRAGE + DWI DTI).
_T1_MEMBER = (
    "ADNI/999_S_0003/Sagittal_3D_Accelerated_MPRAGE/2019-04-15_10_00_00.0/"
    "I9000001/ADNI_999_S_0003_MR_Sagittal_3D_Accelerated_MPRAGE_br_raw_1.dcm"
)
_DWI_MEMBER = (
    "ADNI/999_S_0003/Axial_DTI/2019-04-15_10_30_00.0/"
    "I9000002/ADNI_999_S_0003_MR_Axial_DTI_br_raw_1.dcm"
)


def _dicom_bytes() -> bytes:
    return (b"\0" * 128) + b"DICM" + (b"\0" * 16)


def test_mri_member_layout_matches_adni_pattern() -> None:
    t1 = MEMBER_RE.match(_T1_MEMBER)
    assert t1 is not None
    assert t1["subject"] == "999_S_0003"
    assert t1["sequence"] == "Sagittal_3D_Accelerated_MPRAGE"
    assert t1["image"] == "I9000001"

    dwi = MEMBER_RE.match(_DWI_MEMBER)
    assert dwi is not None
    assert dwi["sequence"] == "Axial_DTI"


def test_path_finder_cannot_locate_mri_scan_from_zip_root(tmp_path: Path) -> None:
    """find_dicom_path is the extracted-tree fallback: with a ZIP-only raw root
    there is no ``ADNI/<PTID>/...`` tree, so it finds nothing. MRI conversion
    therefore relies on build_mri_image_index supplying _zip_path/_zip_member_dir
    (consumed by extract_zip_dicom_path), not on this fallback."""
    raw = tmp_path / "adni-mri"
    raw.mkdir()
    with zipfile.ZipFile(raw / "3t-mri.zip", "w") as archive:
        archive.writestr(_T1_MEMBER, _dicom_bytes())

    finder = ADNIPathFinder(raw, extraction_root=tmp_path / "extract")
    assert finder.find_dicom_path(
        subject_id="999_S_0003", image_id="9000001",
        sequence_name="Sagittal 3D Accelerated MPRAGE",
    ) is None


def test_extract_zip_dicom_path_recovers_mri_series(tmp_path: Path) -> None:
    """The extraction primitive works for MRI members — only the index wiring
    that supplies (zip_path, member_dir) for T1/DWI scans is missing."""
    raw = tmp_path / "adni-mri"
    raw.mkdir()
    zip_path = raw / "3t-mri.zip"
    member_dir = "ADNI/999_S_0003/Axial_DTI/2019-04-15_10_30_00.0/I9000002"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(f"{member_dir}/one.dcm", _dicom_bytes())
        archive.writestr(f"{member_dir}/two.dcm", _dicom_bytes())
        # an unrelated series in the same subject must not leak in
        archive.writestr(
            "ADNI/999_S_0003/Sagittal_3D_Accelerated_MPRAGE/"
            "2019-04-15_10_00_00.0/I9000001/t1.dcm",
            _dicom_bytes(),
        )

    finder = ADNIPathFinder(raw, extraction_root=tmp_path / "extract")
    extracted = finder.extract_zip_dicom_path(zip_path, member_dir)

    assert extracted is not None
    assert sorted(p.name for p in extracted.glob("*.dcm")) == ["one.dcm", "two.dcm"]
