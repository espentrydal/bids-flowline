"""Tests for plugin heuristic discovery, collision guards, and --dataset-config."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import pytest
from click.testing import CliRunner

from dicom2bids import heuristics
from dicom2bids.cli import main
from dicom2bids.heuristics.base import RunOptions


@dataclass
class _DummyPluginHeuristic:
    name: str = "dummy-plugin"
    default_modalities: tuple[str, ...] = ("T1w",)
    seen_opts: list[RunOptions] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.seen_opts = []

    def list_subjects(self, opts: RunOptions) -> list[str]:
        self.seen_opts.append(opts)
        return ["SYN001", "SYN002"]

    def run(self, opts: RunOptions) -> int:
        self.seen_opts.append(opts)
        return 0


PLUGIN_INSTANCE = _DummyPluginHeuristic()
NOT_A_HEURISTIC = object()


class _FakeEntryPoint:
    def __init__(self, name: str, obj: object, value: str = "ext.mod:HEURISTIC") -> None:
        self.name = name
        self._obj = obj
        self.value = value

    def load(self) -> object:
        return self._obj


def test_entry_point_discovery_loads_external_heuristic(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = _DummyPluginHeuristic(name="external-study")
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *, group: [_FakeEntryPoint("external-study", plugin)]
        if group == heuristics.ENTRY_POINT_GROUP
        else [],
    )
    assert "external-study" in heuristics.available_datasets()
    assert heuristics.get("external-study") is plugin


def test_duplicate_entry_points_raise_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = _DummyPluginHeuristic(name="dup-study")
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *, group: [
            _FakeEntryPoint("dup-study", plugin, "pkg_a:HEURISTIC"),
            _FakeEntryPoint("dup-study", plugin, "pkg_b:HEURISTIC"),
        ]
        if group == heuristics.ENTRY_POINT_GROUP
        else [],
    )
    with pytest.raises(RuntimeError, match="duplicate"):
        heuristics.available_datasets()


def test_external_entry_point_cannot_override_builtin_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = _DummyPluginHeuristic(name="adni")
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *, group: [_FakeEntryPoint("adni", plugin, "rogue.pkg:HEURISTIC")]
        if group == heuristics.ENTRY_POINT_GROUP
        else [],
    )
    with pytest.raises(RuntimeError, match="cannot override built-in"):
        heuristics.get("adni")


def test_installed_distribution_entry_points_match_builtins() -> None:
    """Verify real importlib.metadata entry points are installed and match built-ins."""
    installed = list(metadata.entry_points(group=heuristics.ENTRY_POINT_GROUP))
    assert installed, f"expected installed {heuristics.ENTRY_POINT_GROUP!r} entry points"
    names = {ep.name for ep in installed}
    assert set(heuristics.BUILTIN_DATASETS) <= names


def test_explicit_module_attr_spec_resolves_heuristic() -> None:
    spec = f"{__name__}:PLUGIN_INSTANCE"
    assert heuristics.get(spec) is PLUGIN_INSTANCE


def test_run_options_dataset_config_is_recursively_immutable_and_hashable(tmp_path: Path) -> None:
    opts = RunOptions(
        raw_root=tmp_path / "raw",
        bids_dir=tmp_path / "bids",
        modalities=("T1w",),
        overwrite=False,
        subjects_tsv=None,
        report_json=None,
        dataset_config={
            "dataset_id": "synthetic",
            "nested": {"flag": True, "items": [{"k": "v"}]},
            "tags": {"a", "b"},
        },
    )
    assert isinstance(hash(opts), int)
    with pytest.raises(TypeError):
        opts.dataset_config["dataset_id"] = "mutated"  # type: ignore[index]
    with pytest.raises(TypeError):
        opts.dataset_config["nested"]["flag"] = False  # type: ignore[index]
    assert isinstance(opts.dataset_config["nested"]["items"], tuple)
    with pytest.raises(TypeError):
        opts.dataset_config["nested"]["items"][0]["k"] = "mutated"
    assert isinstance(opts.dataset_config["tags"], frozenset)


def test_cli_forwards_dataset_config_and_supports_module_spec(tmp_path: Path) -> None:
    PLUGIN_INSTANCE.seen_opts.clear()
    raw = tmp_path / "raw"
    raw.mkdir()
    bids = tmp_path / "bids"
    cfg = tmp_path / "dataset.yaml"
    cfg.write_text("dataset_id: synthetic-mri\nadapter_options:\n  flag: true\n", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "run",
            "--dataset",
            f"{__name__}:PLUGIN_INSTANCE",
            "--raw-root",
            str(raw),
            "--bids-dir",
            str(bids),
            "--dataset-config",
            str(cfg),
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(PLUGIN_INSTANCE.seen_opts) == 1
    assert dict(PLUGIN_INSTANCE.seen_opts[0].dataset_config) == {
        "dataset_id": "synthetic-mri",
        "adapter_options": {"flag": True},
    }


@pytest.mark.parametrize(
    ("dataset_arg", "expected_fragment"),
    [
        ("no-such-study", "unknown dataset"),
        ("no_such_module_xyz:HEURISTIC", "no module named"),
        (f"{__name__}:MISSING_ATTR_XYZ", "does not expose attribute"),
        (f"{__name__}:NOT_A_HEURISTIC", "must implement heuristic"),
    ],
)
def test_cli_invalid_dataset_or_target_exits_2_without_traceback(
    tmp_path: Path, dataset_arg: str, expected_fragment: str
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["run", "--dataset", dataset_arg, "--raw-root", str(raw), "--bids-dir", str(tmp_path / "bids")],
    )
    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert expected_fragment in result.output.lower()


def test_cli_malformed_dataset_config_exits_2_without_creating_bids_dir(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    bids = tmp_path / "bids"
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("key: [unclosed\n", encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "run",
            "--dataset",
            f"{__name__}:PLUGIN_INSTANCE",
            "--raw-root",
            str(raw),
            "--bids-dir",
            str(bids),
            "--dataset-config",
            str(bad_cfg),
        ],
    )
    assert result.exit_code == 2
    assert "invalid yaml/json" in result.output.lower()
    assert not bids.exists()


def test_cli_non_module_not_found_import_error_exits_2_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(
        heuristics,
        "get",
        lambda _key: (_ for _ in ()).throw(ImportError("broken transitive symbol")),
    )
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["run", "--dataset", "broken.mod:HEURISTIC", "--raw-root", str(raw), "--bids-dir", str(tmp_path / "bids")],
    )
    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "broken transitive symbol" in result.output.lower()
