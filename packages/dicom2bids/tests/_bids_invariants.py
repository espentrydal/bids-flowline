"""Shared BIDS output invariants for converter tests.

The central guard here, :func:`assert_dwi_grad_consistent`, catches the class
of bug where a converter collapses several distinct source images (separate
diffusion runs, single-band references, field maps) onto one BIDS ``_dwi``
filename. The tell-tale symptom is a ``_dwi.nii.gz`` whose 4th-dimension volume
count no longer matches its ``.bval`` / ``.bvec`` gradient table — e.g. a
1-volume SBReference paired with a 99-direction bval. Any converter that emits
DWI must keep each run's image and gradient table together, so this invariant
holds for all of them.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib


def find_dwi_niftis(bids_dir: Path) -> list[Path]:
    """Every ``*_dwi.nii.gz`` under a BIDS tree (any subject/session)."""
    return sorted(Path(bids_dir).glob("sub-*/**/dwi/*_dwi.nii.gz"))


def _nifti_volume_count(nii_path: Path) -> int:
    shape = nib.load(str(nii_path)).shape
    return int(shape[3]) if len(shape) > 3 else 1


def _bval_count(bval_path: Path) -> int:
    return len(bval_path.read_text().split())


def _bvec_columns(bvec_path: Path) -> int:
    rows = [line.split() for line in bvec_path.read_text().splitlines() if line.strip()]
    if not rows:
        return 0
    cols = {len(r) for r in rows}
    if len(cols) != 1:
        raise AssertionError(f"{bvec_path}: ragged bvec rows {sorted(cols)}")
    return cols.pop()


def assert_dwi_grad_consistent(bids_dir: Path) -> list[Path]:
    """Assert every emitted DWI image is gradient-consistent and not a stub.

    For each ``*_dwi.nii.gz``:
      - a sibling ``.bval`` and ``.bvec`` exist,
      - ``nvols == bval entries == bvec columns``,
      - ``nvols > 1`` (a single-volume "DWI" is an SBRef/field map that leaked
        into the diffusion slot — the original HC converter bug).

    Returns the list of validated DWI niftis (empty is allowed — a converter
    that emits no DWI trivially satisfies the invariant).
    """
    dwis = find_dwi_niftis(bids_dir)
    for nii in dwis:
        bval = nii.with_name(nii.name.replace(".nii.gz", ".bval"))
        bvec = nii.with_name(nii.name.replace(".nii.gz", ".bvec"))
        assert bval.exists(), f"missing bval for {nii}"
        assert bvec.exists(), f"missing bvec for {nii}"

        nvols = _nifti_volume_count(nii)
        nbval = _bval_count(bval)
        nbvec = _bvec_columns(bvec)

        assert nvols > 1, (
            f"{nii.name}: single-volume image in the DWI slot (nvols={nvols}); "
            "an SBRef or field map was mislabeled as DWI"
        )
        assert nvols == nbval == nbvec, (
            f"{nii.name}: gradient table does not match image — "
            f"nvols={nvols}, bval={nbval}, bvec={nbvec}. A different source file "
            "won the image slot than the one that supplied the gradients."
        )
    return dwis


def assert_no_dwi_outputs(bids_dir: Path) -> None:
    """Assert a converter produced no DWI at all (e.g. T1w-only multi-site MRI)."""
    dwis = find_dwi_niftis(bids_dir)
    assert not dwis, f"expected no DWI outputs, found: {[str(p) for p in dwis]}"
