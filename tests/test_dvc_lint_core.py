"""Generic, cohort-independent DVC authoring invariants for Public Core."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from scripts.pixi_lock_fragment import OUTPUT, fragments

REPO_ROOT = Path(__file__).absolute().parents[1]
REQUIRED_RELEASE_CONTROL_DEPS = {
    "contracts/data-product-inventory-v1.schema.json",
    "scripts/data_products/build_release.py",
    "scripts/data_products/validate_release.py",
}
STREAMING_CMD_MARKERS = (
    "stream_dicom2bids.sh",
    "flowline.datasets.stage stream",
)


def _required_release_control_deps(template: dict[str, Any]) -> set[str]:
    """Builder, validator and the schema versions the release template declares."""
    return REQUIRED_RELEASE_CONTROL_DEPS | {
        f"contracts/data-product-release-v{template['schema_version']}.schema.json",
        f"contracts/data-product-assets-v{template['asset_index_schema_version']}.md",
    }


def _pipelines() -> Iterator[tuple[Path, dict[str, Any]]]:
    for path in sorted(
        [
            *(REPO_ROOT / "pipelines").glob("*/dvc.yaml"),
            *(REPO_ROOT / "pipeline-drafts").glob("*/dvc.yaml"),
        ]
    ):
        yield path, yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _entries(stage: dict[str, Any], section: str) -> Iterator[tuple[str, Any]]:
    entries = stage.get(section) or []
    if isinstance(entries, (str, dict)):
        entries = [entries]
    for entry in entries:
        if isinstance(entry, str):
            yield entry, None
        elif isinstance(entry, dict):
            yield from entry.items()
        else:
            raise TypeError(f"unexpected {section} entry: {entry!r}")


def _outs(stage: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for declared, options in _entries(stage, "outs"):
        yield declared, options or {}


def _is_streaming_archive_output(stage: dict[str, Any], declared: str) -> bool:
    """Per-subject streaming stages append archives to ``bids-compressed/<dataset>``."""
    command = str(stage.get("cmd", ""))
    return declared.startswith("bids-compressed/") and any(
        marker in command for marker in STREAMING_CMD_MARKERS
    )


def _declared_data_class_for_inputs(
    payload: dict[str, Any], generated_input_dir: str
) -> str | None:
    """Extract ``--data-class`` from the stage producing ``generated_input_dir``."""
    for candidate in (payload.get("stages") or {}).values():
        outputs = {out for out, _ in _entries(candidate, "outs")}
        if generated_input_dir not in outputs:
            continue
        words = shlex.split(str(candidate.get("cmd", "")))
        if "--data-class" in words:
            idx = words.index("--data-class")
            if idx + 1 < len(words):
                return words[idx + 1]
    return None


def test_active_dataset_stages_are_rooted_and_do_not_train() -> None:
    for path, payload in _pipelines():
        assert payload.get("stages"), path
        text = path.read_text(encoding="utf-8")
        assert "pixi run -e training" not in text
        assert "output/manifests/" not in text
        assert "output/training/" not in text
        for name, stage in payload["stages"].items():
            assert stage.get("wdir") == "../..", f"{path}:{name}"


def test_pixi_lock_fragments_match_lock() -> None:
    expected = fragments(yaml.safe_load((REPO_ROOT / "pixi.lock").read_text()))
    assert {p.name for p in OUTPUT.glob("*.json")} == expected.keys()
    for name, content in expected.items():
        assert (OUTPUT / name).read_text() == content, name


def test_unfrozen_code_stages_track_their_pixi_environment() -> None:
    errors: list[str] = []
    for path, payload in _pipelines():
        for name, stage in payload["stages"].items():
            if stage.get("frozen"):
                continue  # Immutable published releases retain their historical dependencies.
            deps = {entry for entry, _ in _entries(stage, "deps")}
            envs = set(re.findall(r"pixi run (?:--locked )?-e ([\w-]+)", str(stage.get("cmd", ""))))
            required = {f"params/pixi-lock/{env}-linux-64.json" for env in envs}
            if not required <= deps or "pixi.lock" in deps:
                errors.append(f"{path.relative_to(REPO_ROOT)}:{name}: {required - deps}")
    assert not errors, "incorrect Pixi environment dependencies:\n" + "\n".join(errors)


def test_validation_gates_short_circuit() -> None:
    patterns = {
        "require_valid_bids_report.sh": re.compile(r"require_valid_bids_report\.sh\s+\S+\s+&&\s+"),
        "require_bids_report_declared_gaps.py": re.compile(
            r"require_bids_report_declared_gaps\.py(\s+--\S+\s+\S+)+\s+&&\s+"
        ),
    }
    for path, payload in _pipelines():
        for name, stage in (payload.get("stages") or {}).items():
            command = stage.get("cmd", "")
            gates = [gate for gate in patterns if gate in command]
            if stage.get("frozen") or not gates:
                continue
            assert all(patterns[gate].search(command) for gate in gates), (
                f"{path}:{name} must short-circuit after a failed validation gate"
            )


def test_lockfiles_do_not_retain_removed_stages() -> None:
    errors: list[str] = []
    for path in sorted((REPO_ROOT / "pipelines").glob("*/dvc.yaml")):
        lock_path = path.with_name("dvc.lock")
        if not lock_path.exists():
            continue
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        lock = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
        stale = sorted(set(lock.get("stages") or {}) - set(payload.get("stages") or {}))
        if stale:
            errors.append(f"{lock_path.relative_to(REPO_ROOT)}: {stale}")
    assert not errors, "stale DVC lock stages:\n" + "\n".join(errors)


def test_published_releases_have_explicit_cache_and_push_policy() -> None:
    for path, payload in _pipelines():
        for name, stage in payload.get("stages", {}).items():
            for declared, options in _entries(stage, "outs"):
                if declared.startswith("output/releases/"):
                    context = f"{path.relative_to(REPO_ROOT)}:{name}"
                    assert isinstance(options, dict) and options.get("cache") is True, context
                    assert isinstance(options.get("push"), bool), context


def test_locked_release_stages_are_frozen() -> None:
    """A locked release is published. Freeze it, because a rerun removes it first."""
    unfrozen = []
    for path, payload in _pipelines():
        lock_path = path.with_name("dvc.lock")
        if not lock_path.is_file():
            continue
        locked = (yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}).get("stages", {})
        for name, stage in payload.get("stages", {}).items():
            releases = any(out.startswith("output/releases/") for out, _ in _entries(stage, "outs"))
            if releases and name in locked and not stage.get("frozen"):
                unfrozen.append(f"{path.relative_to(REPO_ROOT)}:{name}")
    assert unfrozen == []


def test_generated_manifest_release_stages_enforce_policy_and_paths() -> None:
    """Generated-input releases (2026-11-19 policy) enforce data class, schemas, and safe paths."""
    produced_data = {
        output
        for _, definition in _pipelines()
        for candidate in definition.get("stages", {}).values()
        for output, _ in _entries(candidate, "outs")
        if output.startswith("output/")
    }
    for path, payload in _pipelines():
        for name, stage in payload.get("stages", {}).items():
            release_entries = [
                (declared, options)
                for declared, options in _entries(stage, "outs")
                if declared.startswith("output/releases/")
            ]
            if not release_entries:
                continue
            dependencies = {declared for declared, _ in _entries(stage, "deps")}
            for declared in dependencies:
                assert not Path(declared).is_absolute(), f"{path}:{name}:{declared}"
                assert ".." not in Path(declared).parts, f"{path}:{name}:{declared}"

            file_lists = [
                d for d in dependencies if d.startswith("products/") and d.endswith("/files.tsv")
            ]
            templates = [
                d for d in dependencies if d.startswith("products/") and d.endswith("/release-template.json")
            ]
            generated = sorted(
                d for d in dependencies if d.startswith("output/release-inputs/") and d in produced_data
            )
            if file_lists or templates or not generated:
                continue

            assert len(generated) == 1, f"{path}:{name}: expected one generated input set"
            assert len(release_entries) == 1, f"{path}:{name}: expected one release output"
            _, output_options = release_entries[0]
            assert isinstance(output_options, dict), f"{path}:{name}: output policy"
            assert type(output_options.get("push")) is bool, f"{path}:{name}: explicit push policy"

            data_class = _declared_data_class_for_inputs(payload, generated[0])
            assert data_class in {"local_only", "public_sync"}, (
                f"{path}:{name}: prepare stage must declare --data-class local_only|public_sync"
            )
            if data_class == "local_only":
                assert output_options["push"] is False, (
                    f"{path}:{name}: local_only release must declare push: false"
                )
                assert not output_options.get("remote"), (
                    f"{path}:{name}: local_only release must not declare a push remote"
                )
            elif output_options["push"] is True:
                assert output_options.get("remote"), (
                    f"{path}:{name}: pushable public_sync release must declare remote"
                )

            command = str(stage.get("cmd", ""))
            uses_packaged_runner = (
                "python -m flowline.datasets.stage publish-release" in command
                or "python -m flowline.datasets.data_products.build_release" in command
            )
            is_clinical_v2 = "contracts/data-product-release-v2.schema.json" in dependencies
            if uses_packaged_runner:
                assert any(d.startswith("params/pixi-lock/") for d in dependencies), (
                    f"{path}:{name}: packaged release runner must pin its pixi-lock fragment"
                )
            elif is_clinical_v2:
                assert {
                    "contracts/data-product-inventory-v1.schema.json",
                    "contracts/data-product-release-v2.schema.json",
                    "contracts/data-product-assets-v2.md",
                    "scripts/data_products/build_release.py",
                    "scripts/data_products/validate_release.py",
                } <= dependencies, f"{path}:{name}: clinical v2 release deps missing"
            else:
                assert "verify-streaming" in command, (
                    f"{path}:{name}: generated-input release must verify streaming inputs"
                )
                assert {
                    "contracts/data-product-inventory-v1.schema.json",
                    "contracts/data-product-release-v1.schema.json",
                    "contracts/data-product-assets-v1.md",
                    "scripts/data_products/build_release.py",
                    "scripts/data_products/validate_release.py",
                    "scripts/data_products/build_archived_bids_inputs.py",
                } <= dependencies, f"{path}:{name}: release builder, validator, and schemas must be deps"


def test_outputs_follow_the_scratch_or_deliverable_shape() -> None:
    for path, payload in _pipelines():
        for name, stage in (payload.get("stages") or {}).items():
            for declared, options in _outs(stage):
                cache = options.get("cache", True)
                persist = options.get("persist", False)
                where = f"{path}:{name}:{declared}"
                if declared.startswith("workdir/"):
                    assert cache is False, f"{where}: workdir outputs are regenerable scratch"
                if declared.startswith(("output/", "bids-compressed/")):
                    assert cache is True, f"{where}: deliverables are cached"
                if cache and persist:
                    assert _is_streaming_archive_output(stage, declared), (
                        f"{where}: cache+persist is allowed only on streaming bids-compressed outputs"
                    )


def _rm_rf_targets(text: str) -> Iterator[re.Pattern[str]]:
    for match in re.finditer(r"rm\s+-rf\s+(\"[^\"]+\"|\S+)", text):
        target = match.group(1).strip('"').rstrip("/")
        parts = re.split(r"(\$\{?\w+\}?)", target)
        if parts[0] == "":
            continue
        pattern = "".join("[^/]+" if part.startswith("$") else re.escape(part) for part in parts)
        yield re.compile(pattern)


def test_packaged_stage_runners_declare_code_deps_and_match_descriptor_push_policy() -> None:
    """Every packaged flowline.datasets.stage command pins code deps and matches its YAML descriptor."""
    required_by_subcommand: dict[str, set[str]] = {
        "stream": {"params/pixi-lock/dicom2bids-linux-64.json"},
        "validate-archived": {"params/pixi-lock/dicom2bids-linux-64.json"},
        "inventory": {"params/pixi-lock/dicom2bids-linux-64.json"},
        "prepare-release": {"params/pixi-lock/default-linux-64.json"},
        "publish-release": {"params/pixi-lock/default-linux-64.json"},
    }
    for path, payload in _pipelines():
        for name, stage in (payload.get("stages") or {}).items():
            if stage.get("frozen"):
                continue
            words = shlex.split(str(stage.get("cmd", "")))
            if "flowline.datasets.stage" not in words:
                continue
            idx = words.index("flowline.datasets.stage")
            if idx + 1 >= len(words):
                continue
            subcmd = words[idx + 1]
            deps = {declared for declared, _ in _entries(stage, "deps")}
            expected_deps = required_by_subcommand.get(subcmd, set())
            missing = expected_deps - deps
            assert not missing, f"{path}:{name}: missing packaged runner deps: {sorted(missing)}"

            if "--config" in words:
                cfg_idx = words.index("--config")
                if cfg_idx + 1 < len(words):
                    cfg_rel = words[cfg_idx + 1]
                    assert cfg_rel in deps, f"{path}:{name}: must declare {cfg_rel} in deps"
                    cfg_path = REPO_ROOT / cfg_rel
                    if cfg_path.is_file():
                        cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                        cfg_push = bool(cfg_data.get("push", False))
                        cfg_remote = cfg_data.get("remote")
                        if subcmd == "inventory" and cfg_data.get("clinical_dir"):
                            assert cfg_data["clinical_dir"] in deps, (
                                f"{path}:{name}: inventory must declare clinical_dir dep"
                            )
                        for out_path, options in _outs(stage):
                            if out_path.startswith(("bids-compressed/", "output/dicom2bids/", "output/releases/")):
                                assert options.get("push") is cfg_push, (
                                    f"{path}:{name}:{out_path}: push does not match {cfg_rel}"
                                )
                                if cfg_push:
                                    assert options.get("remote") == cfg_remote, (
                                        f"{path}:{name}:{out_path}: remote does not match {cfg_rel}"
                                    )
                                else:
                                    assert not options.get("remote"), (
                                        f"{path}:{name}:{out_path}: non-pushable output must not declare remote"
                                    )


def test_no_stage_deletes_its_own_persist_output() -> None:
    """persist: true promises accumulation; a wipe belongs in persist: false."""
    for path, payload in _pipelines():
        for name, stage in (payload.get("stages") or {}).items():
            persisted = [d for d, options in _outs(stage) if options.get("persist")]
            if not persisted:
                continue
            texts = [stage.get("cmd", "")]
            for declared, _ in _entries(stage, "deps"):
                if declared.endswith((".sh", ".sge")) and (REPO_ROOT / declared).is_file():
                    texts.append((REPO_ROOT / declared).read_text(encoding="utf-8"))
            for text in texts:
                for target in _rm_rf_targets(text):
                    for out in persisted:
                        assert not target.fullmatch(out.rstrip("/")), (
                            f"{path}:{name} wipes its persist: true output {out}"
                        )
