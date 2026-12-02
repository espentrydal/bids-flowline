"""Unified-CLI heuristic dispatch + RunOptions mapping tests.

These pin the behavior added when the per-dataset stubs (acid, adni, hc, synthetic-mri)
were ported into real heuristics: registry dispatch, ``--dry-run`` threading,
modality normalization, the ``RunOptions`` → converter argument mapping, and
process exit codes for input errors. Real DICOM conversion is covered by the
per-converter tests; here we substitute fake converters to assert wiring.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dicom2bids import heuristics
from dicom2bids.cli import run as unified_run
from dicom2bids.heuristics.base import RunOptions


def _opts(raw_root: Path, bids_dir: Path, **kw) -> RunOptions:
    defaults = dict(
        modalities=("T1w",),
        overwrite=True,
        subjects_tsv=None,
        report_json=None,
    )
    defaults.update(kw)
    return RunOptions(raw_root=raw_root, bids_dir=bids_dir, **defaults)


class _FakeConverter:
    """Records constructor kwargs and convert() calls."""

    instances: list["_FakeConverter"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.convert_calls: list[dict] = []
        # Capture subjects_list contents now; the heuristic may delete the
        # temp file (TemporaryDirectory) before the test asserts.
        self.subjects_list_contents: list[str] | None = None
        sl = kwargs.get("subjects_list")
        if sl is not None and Path(sl).exists():
            self.subjects_list_contents = Path(sl).read_text().split()
        _FakeConverter.instances.append(self)

    def convert(self, **kwargs):
        self.convert_calls.append(kwargs)
        # Mirror the real converters: a dry run plans 0; a real run reports a count.
        return 0 if kwargs.get("dry_run") else 1


@pytest.fixture(autouse=True)
def _reset_fake():
    _FakeConverter.instances = []
    yield


# --- registry / dispatch -------------------------------------------------

def test_known_datasets_complete() -> None:
    assert set(heuristics.KNOWN_DATASETS) == {
        "adni",
        "acid",
        "hc",
        "synthetic-mri",
    }


@pytest.mark.parametrize("name", list(heuristics.KNOWN_DATASETS))
def test_each_dataset_has_a_heuristic(name: str) -> None:
    h = heuristics.get(name)
    assert h.name == name
    assert h.default_modalities  # non-empty


def test_run_options_has_dry_run_default_false() -> None:
    opts = _opts(Path("/x"), Path("/y"))
    assert opts.dry_run is False


def test_unified_cli_exposes_dry_run() -> None:
    assert any(p.name == "dry_run" for p in unified_run.params)


# --- acid ----------------------------------------------------------------

def test_acid_normalizes_modalities(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("acid_dicom2bids.converter.ACIDConverter", _FakeConverter)
    raw = tmp_path / "raw"
    raw.mkdir()
    rc = heuristics.get("acid").run(
        _opts(raw, tmp_path / "bids", modalities=("T1w", "DWI"))
    )
    assert rc == 0
    assert _FakeConverter.instances[-1].kwargs["modalities"] == ["T1w", "dwi"]


def test_acid_unsupported_modality_returns_2(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("acid_dicom2bids.converter.ACIDConverter", _FakeConverter)
    raw = tmp_path / "raw"
    raw.mkdir()
    rc = heuristics.get("acid").run(_opts(raw, tmp_path / "bids", modalities=("PET",)))
    assert rc == 2


# --- adni ----------------------------------------------------------------

def test_adni_maps_clinical_dir_modalities_and_policies(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("adni_dicom2bids.converter.ADNIConverter", _FakeConverter)
    # raw_root.parent.parent / "clinical" / "adni" must exist
    raw = tmp_path / "raw-compressed" / "adni"
    raw.mkdir(parents=True)
    (tmp_path / "clinical" / "adni").mkdir(parents=True)
    rc = heuristics.get("adni").run(
        _opts(raw, tmp_path / "bids", modalities=("T1w", "FDG-PET"))
    )
    assert rc == 0
    kw = _FakeConverter.instances[-1].kwargs
    assert kw["clinical_data_dir"] == tmp_path / "clinical" / "adni"
    assert kw["modalities"] == ["T1", "PET_FDG"]
    assert kw["visit_match_mode"] == "scan_driven_dxsum"
    assert kw["session_match_policy"] == "nearest_session_180d"


def test_adni_pet_token_is_the_collective_not_a_synonym_for_fdg(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("adni_dicom2bids.converter.ADNIConverter", _FakeConverter)
    raw = tmp_path / "raw-compressed" / "adni"
    raw.mkdir(parents=True)
    (tmp_path / "clinical" / "adni").mkdir(parents=True)

    heuristics.get("adni").run(_opts(raw, tmp_path / "bids", modalities=("PET",)))

    assert _FakeConverter.instances[-1].kwargs["modalities"] == [
        "PET_FDG",
        "PET_AV45",
        "PET_FBB",
        "PET_AV1451",
        "PET_PIB",
    ]


def test_adni_missing_clinical_dir_returns_2(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("adni_dicom2bids.converter.ADNIConverter", _FakeConverter)
    raw = tmp_path / "raw-compressed" / "adni"
    raw.mkdir(parents=True)
    rc = heuristics.get("adni").run(_opts(raw, tmp_path / "bids"))
    assert rc == 2


def test_adni_normalizes_subjects_tsv_first_column_and_skips_header(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("adni_dicom2bids.converter.ADNIConverter", _FakeConverter)
    raw = tmp_path / "raw-compressed" / "adni"
    raw.mkdir(parents=True)
    (tmp_path / "clinical" / "adni").mkdir(parents=True)
    # Real TSV: header row + first-column PTIDs with extra tab-delimited columns.
    subjects = tmp_path / "subjects.tsv"
    subjects.write_text("ptid\tsite\n999_S_0001\tsite_a\n999_S_0015\tsite_b\n")
    rc = heuristics.get("adni").run(
        _opts(raw, tmp_path / "bids", subjects_tsv=subjects)
    )
    assert rc == 0
    assert _FakeConverter.instances[-1].subjects_list_contents == ["999_S_0001", "999_S_0015"]
