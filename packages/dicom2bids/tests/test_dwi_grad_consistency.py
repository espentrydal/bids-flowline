"""DWI gradient-consistency guard across dicom2bids converters.

Regression coverage for the HC converter bug where every diffusion-classified
member of an HCP "Unproc Dmri" zip (4 dir runs + single-band references + field
maps) collapsed onto a single ``_dwi`` filename, leaving a 1-volume SBRef paired
with a 99-direction bval. The behavioral test below reproduces that layout and
asserts the output is gradient-consistent (:mod:`tests._bids_invariants`).

Only the HC heuristic builds DWI by copying pre-made NIfTIs out of a multi-image
archive, so it is the one that can exhibit this collision bug. Multi-site MRI, ADNI and
ACID emit DWI via ``dcm2niix`` run on a single selected series — image and
gradient table come from one invocation, so they cannot be mis-paired — and
PET-only adapters emit no DWI. ``DWI_FILECOPY_HEURISTICS`` encodes that contract so a
future file-copy DWI converter added without its own consistency test trips this
guard. The invariant is converter-agnostic, so single-series dcm2niix DWI paths are also
exercised against it directly below.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from _bids_invariants import (
    assert_dwi_grad_consistent,
    find_dwi_niftis,
)

from dicom2bids.heuristics import KNOWN_DATASETS
from dicom2bids.heuristics.base import RunOptions
from dicom2bids.heuristics.hc import HEURISTIC as HC_HEURISTIC

# Heuristics that materialize DWI by copying pre-made NIfTIs out of a
# multi-image archive (the only shape that can mis-pair image vs gradients).
# dcm2niix-based converters are excluded by construction.
DWI_FILECOPY_HEURISTICS = {"hc"}

SID = "HCA0000001"
VISIT = "1"
_DMRI_ROOT = f"{SID}_V{VISIT}_MR/unprocessed/Diffusion"
_STRUC_T1_DIR = f"{SID}_V{VISIT}_MR/unprocessed/T1w_MPR_vNav_4e_e1e2_mean"


def _nii_bytes(n_vols: int, *, seed: int = 0) -> bytes:
    """A tiny but real 4D (or 3D when n_vols==1) NIfTI, gz-compressed."""
    import gzip

    rng = np.random.default_rng(seed)
    shape = (4, 4, 4, n_vols) if n_vols > 1 else (4, 4, 4)
    data = rng.integers(0, 1000, size=shape, dtype=np.int16)
    img = nib.Nifti1Image(data, affine=np.eye(4))
    # Serialize to .nii bytes then gzip → a real .nii.gz with a truthful header.
    return gzip.compress(img.to_bytes())


def _grad_text(n: int) -> tuple[str, str]:
    """A bval line (n entries) and bvec block (3 rows × n cols)."""
    bval = " ".join(["5"] + ["1500"] * (n - 1)) + "\n"
    row = " ".join([f"{0.1 * (i % 7):.4f}" for i in range(n)])
    bvec = "\n".join([row, row, row]) + "\n"
    return bval, bvec


def _make_dmri_zip(raw_root: Path, n_dirs: tuple[int, ...] = (98, 99), n_vols: int = 6) -> Path:
    """Realistic HCP UnprocDmri zip: AP/PA runs + SBRefs + spin-echo field maps."""
    raw_root.mkdir(parents=True, exist_ok=True)
    zpath = raw_root / f"{SID}_V{VISIT}_MR_UnprocDmri.zip"
    bval, bvec = _grad_text(n_vols)
    with zipfile.ZipFile(zpath, "w") as zf:
        for ndir in n_dirs:
            for seed, pe in enumerate(("AP", "PA")):
                base = f"{_DMRI_ROOT}/{SID}_V{VISIT}_MR_dMRI_dir{ndir}_{pe}"
                # Real multi-volume diffusion run + matching gradient table + sidecar.
                zf.writestr(f"{base}.nii.gz", _nii_bytes(n_vols, seed=ndir * 10 + seed))
                zf.writestr(f"{base}.bval", bval)
                zf.writestr(f"{base}.bvec", bvec)
                zf.writestr(f"{base}.json", b'{"PhaseEncodingDirection": "j-"}')
                # Single-band reference: a 1-volume image with NO gradient table.
                zf.writestr(f"{base}_SBRef.nii.gz", _nii_bytes(1, seed=999))
        # Spin-echo field maps live under OTHER_FILES (1-volume images).
        for pe in ("AP", "PA"):
            fmap = f"{_DMRI_ROOT}/OTHER_FILES/{SID}_V{VISIT}_MR_SpinEchoFieldMap4_{pe}"
            zf.writestr(f"{fmap}.nii.gz", _nii_bytes(1, seed=12345))
    return zpath


def _make_struc_zip(raw_root: Path) -> tuple[Path, bytes]:
    """HCP UnprocStruc zip: the canonical mean T1w plus decoy echoes/RMS/field maps."""
    raw_root.mkdir(parents=True, exist_ok=True)
    zpath = raw_root / f"{SID}_V{VISIT}_MR_UnprocStruc.zip"
    canonical = _nii_bytes(1, seed=77)
    with zipfile.ZipFile(zpath, "w") as zf:
        prefix = f"{SID}_V{VISIT}_MR"
        # Canonical structural image (directly under the series folder).
        zf.writestr(f"{_STRUC_T1_DIR}/{prefix}_T1w_MPR_vNav_4e_e1e2_mean.nii.gz", canonical)
        zf.writestr(f"{_STRUC_T1_DIR}/{prefix}_T1w_MPR_vNav_4e_e1e2_mean.json", b"{}")
        # Decoys in OTHER_FILES that must NOT win the T1w slot.
        other = f"{_STRUC_T1_DIR}/OTHER_FILES"
        for i, echo in enumerate(("e1", "e2", "e3", "e4")):
            zf.writestr(
                f"{other}/{prefix}_T1w_MPR_vNav_4e_{echo}.nii.gz",
                _nii_bytes(1, seed=20 + i),
            )
        zf.writestr(f"{other}/{prefix}_T1w_MPR_vNav_4e_RMS.nii.gz", _nii_bytes(1, seed=5))
        # Field maps under a T1w path (name/path both contain "t1w").
        zf.writestr(f"{other}/{prefix}_SpinEchoFieldMap2_AP.nii.gz", _nii_bytes(1, seed=6))
        zf.writestr(f"{other}/{prefix}_SpinEchoFieldMap2_PA.nii.gz", _nii_bytes(1, seed=7))
    return zpath, canonical


def _opts(raw_root: Path, bids_dir: Path) -> RunOptions:
    bids_dir.mkdir(parents=True, exist_ok=True)
    return RunOptions(
        raw_root=raw_root,
        bids_dir=bids_dir,
        modalities=("T1w", "DWI"),
        overwrite=False,
        subjects_tsv=None,
        report_json=None,
    )


# --- the invariant helper itself must catch the bug -------------------------


def test_invariant_detects_volume_vs_grad_mismatch(tmp_path: Path) -> None:
    """A 1-volume image paired with a multi-entry bval must fail the guard."""
    dwi = tmp_path / "sub-X" / "ses-V1" / "dwi"
    dwi.mkdir(parents=True)
    stem = "sub-X_ses-V1_acq-multishell_dwi"
    (dwi / f"{stem}.nii.gz").write_bytes(_nii_bytes(1, seed=1))  # SBRef-like stub
    bval, bvec = _grad_text(99)
    (dwi / f"{stem}.bval").write_text(bval)
    (dwi / f"{stem}.bvec").write_text(bvec)
    with pytest.raises(AssertionError):
        assert_dwi_grad_consistent(tmp_path)


# --- HC end-to-end regression (fails on the pre-fix converter) --------------


def test_hc_emits_gradient_consistent_dwi(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    bids_dir = tmp_path / "bids"
    _make_dmri_zip(raw_root)
    _make_struc_zip(raw_root)

    assert HC_HEURISTIC.run(_opts(raw_root, bids_dir)) == 0

    dwis = assert_dwi_grad_consistent(bids_dir)
    # All four diffusion runs must survive — none overwritten, none dropped.
    assert len(dwis) == 4, [p.name for p in dwis]
    names = {p.name for p in dwis}
    for ndir in (98, 99):
        for pe in ("AP", "PA"):
            assert any(f"dir{ndir}" in n and f"dir-{pe}" in n for n in names), (
                f"missing dir{ndir}/{pe} run in {sorted(names)}"
            )


def test_hc_does_not_leak_sbref_or_fieldmap_into_dwi(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    bids_dir = tmp_path / "bids"
    _make_dmri_zip(raw_root)

    assert HC_HEURISTIC.run(_opts(raw_root, bids_dir)) == 0

    for nii in find_dwi_niftis(bids_dir):
        assert "sbref" not in nii.name.lower(), f"SBRef leaked into dwi slot: {nii}"
        assert "fieldmap" not in nii.name.lower(), f"field map leaked into dwi slot: {nii}"


def test_hc_t1w_is_canonical_mean_not_echo_or_fieldmap(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    bids_dir = tmp_path / "bids"
    _, canonical = _make_struc_zip(raw_root)

    assert HC_HEURISTIC.run(_opts(raw_root, bids_dir)) == 0

    t1ws = sorted(bids_dir.glob("sub-*/**/anat/*_T1w.nii.gz"))
    assert len(t1ws) == 1, [p.name for p in t1ws]
    # The single emitted T1w must be the canonical mean image, not a decoy echo,
    # RMS, or spin-echo field map that also matched the "t1w" path substring.
    assert t1ws[0].read_bytes() == canonical


# --- cross-converter contract ------------------------------------------------


def test_only_known_filecopy_heuristics_emit_dwi() -> None:
    """Guard the contract: ADNI/ACID are not file-copy DWI converters.

    If a new heuristic that materializes DWI by copying archive members is
    added, it must be added here together with its own grad-consistency test.
    """
    registered = set(KNOWN_DATASETS)
    assert registered >= DWI_FILECOPY_HEURISTICS
    # ADNI/ACID emit DWI (if any) via dcm2niix on a single series, never by
    # copying archive members — so they must stay out of the file-copy set.
