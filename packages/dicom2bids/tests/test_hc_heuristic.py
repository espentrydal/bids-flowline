"""HC heuristic: fresh convert + resume (skip already-written files).

HC extracts pre-made NIfTIs straight out of the HCP "Unproc" zips (no
dcm2niix), so these run end-to-end without stubbing.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from dicom2bids.heuristics.base import RunOptions
from dicom2bids.heuristics.hc import HEURISTIC


def _make_struc_zip(raw_root: Path, sid: str = "HCA0000001", visit: str = "1") -> Path:
    raw_root.mkdir(parents=True, exist_ok=True)
    zpath = raw_root / f"{sid}_V{visit}_MR_UnprocStruc.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(
            f"{sid}_V{visit}_MR/unprocessed/T1w/{sid}_V{visit}_MR_T1w.nii.gz",
            b"nifti-bytes",
        )
        zf.writestr(
            f"{sid}_V{visit}_MR/unprocessed/T1w/{sid}_V{visit}_MR_T1w.json",
            b"{}",
        )
    return zpath


def _opts(raw_root: Path, bids_dir: Path, overwrite: bool) -> RunOptions:
    bids_dir.mkdir(parents=True, exist_ok=True)  # the CLI does this before dispatch
    return RunOptions(
        raw_root=raw_root,
        bids_dir=bids_dir,
        modalities=("T1w", "DWI"),
        overwrite=overwrite,
        subjects_tsv=None,
        report_json=None,
    )


def test_hc_convert_then_resume(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    bids_dir = tmp_path / "bids"
    _make_struc_zip(raw_root)

    # Fresh convert.
    assert HEURISTIC.run(_opts(raw_root, bids_dir, overwrite=False)) == 0
    t1w = bids_dir / "sub-HCA0000001" / "ses-V1" / "anat" / "sub-HCA0000001_ses-V1_T1w.nii.gz"
    assert t1w.exists()
    original = t1w.read_bytes()

    # Resume: same bids-dir, output already present. Must not error and must
    # not rewrite the existing (atomic) file.
    assert HEURISTIC.run(_opts(raw_root, bids_dir, overwrite=False)) == 0
    assert t1w.read_bytes() == original


def test_hc_resume_adds_new_subject(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    bids_dir = tmp_path / "bids"
    _make_struc_zip(raw_root, sid="HCA0000001")

    assert HEURISTIC.run(_opts(raw_root, bids_dir, overwrite=False)) == 0

    # A second subject arrives; a resume run should stage it while skipping
    # the already-present one.
    _make_struc_zip(raw_root, sid="HCA0000002")
    assert HEURISTIC.run(_opts(raw_root, bids_dir, overwrite=False)) == 0
    assert (bids_dir / "sub-HCA0000001" / "ses-V1" / "anat").is_dir()
    assert (bids_dir / "sub-HCA0000002" / "ses-V1" / "anat").is_dir()


def test_hc_list_subjects(tmp_path: Path) -> None:
    """list_subjects enumerates unique subjects from zip names (sorted), and
    honours the --subjects-tsv allowlist — the contract the streaming driver
    relies on to loop over exactly what run() would convert."""
    raw_root = tmp_path / "raw"
    _make_struc_zip(raw_root, sid="HCA0000002", visit="1")
    _make_struc_zip(raw_root, sid="HCA0000001", visit="1")
    _make_struc_zip(raw_root, sid="HCA0000001", visit="2")  # same subject, 2nd visit

    opts = _opts(raw_root, tmp_path / "bids", overwrite=False)
    assert HEURISTIC.list_subjects(opts) == ["HCA0000001", "HCA0000002"]

    # Allowlist filters (accepts bare or sub- prefixed ids).
    allow = tmp_path / "allow.tsv"
    allow.write_text("participant_id\nsub-HCA0000002\n")
    filtered = RunOptions(
        raw_root=raw_root,
        bids_dir=tmp_path / "bids",
        modalities=("T1w", "DWI"),
        overwrite=False,
        subjects_tsv=allow,
        report_json=None,
    )
    assert HEURISTIC.list_subjects(filtered) == ["HCA0000002"]


def test_hc_resume_skips_md5_when_outputs_present(tmp_path: Path, monkeypatch) -> None:
    """_verify_md5 reads the whole (~1 GB) zip, so a resume over already-present
    output must not re-hash it. Verify it runs only when extraction happens."""
    import dicom2bids.heuristics.hc as hc

    raw_root = tmp_path / "raw"
    bids_dir = tmp_path / "bids"
    _make_struc_zip(raw_root)

    calls = {"n": 0}
    real_verify = hc._verify_md5
    monkeypatch.setattr(
        hc,
        "_verify_md5",
        lambda path: (calls.__setitem__("n", calls["n"] + 1), real_verify(path))[1],
    )

    # Fresh convert extracts -> the bundle is md5-verified exactly once.
    assert HEURISTIC.run(_opts(raw_root, bids_dir, overwrite=False)) == 0
    assert calls["n"] == 1

    # Resume with all outputs present -> nothing to extract -> no re-hash.
    assert HEURISTIC.run(_opts(raw_root, bids_dir, overwrite=False)) == 0
    assert calls["n"] == 1
