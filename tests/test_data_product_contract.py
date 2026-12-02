from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

import pytest
import yaml

import flowline.datasets.data_products.build_release as build_release_module
from flowline.datasets.data_products.build_release import build_release
from flowline.datasets.data_products.validate_release import ContractError, validate_release
from flowline.datasets.data_products.validate_selector import validate_selector

REPO_ROOT = Path(__file__).absolute().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _refresh_inventory(release_dir: Path) -> None:
    inventory_path = release_dir / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    for entry in inventory["files"]:
        materialized = release_dir / entry["path"]
        entry["size_bytes"] = materialized.stat().st_size
        entry["sha256"] = _sha256(materialized)
    inventory["files"].sort(key=lambda entry: entry["path"])
    _write_json(inventory_path, inventory)
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["inventory_sha256"] = _sha256(inventory_path)
    _write_json(release_path, release)


def _write_release(
    tmp_path: Path,
    *,
    producer: str = "datasets",
    data_class: str = "public_sync",
) -> Path:
    product_type = "bids" if producer == "datasets" else "derivative"
    representation = "bids" if product_type == "bids" else "t1-minimal"
    release_id = f"adni-{representation}-fixture-r1"
    release_dir = tmp_path / release_id
    data_path = release_dir / "data/sub-001/ses-M000/anat/sub-001_ses-M000_T1w.nii.gz"
    data_path.parent.mkdir(parents=True)
    data_path.write_bytes(b"test-image-content")
    index_path = release_dir / "metadata/assets.tsv"
    index_path.parent.mkdir(parents=True)
    index_path.write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        f"{data_path.relative_to(release_dir).as_posix()}\timage\tsub-001\tses-M000\tadni\tt1\t{representation}\n",
        encoding="utf-8",
    )
    inventory = {
        "schema_version": 1,
        "release_id": release_id,
        "files": [
            {
                "path": data_path.relative_to(release_dir).as_posix(),
                "role": "data",
                "size_bytes": data_path.stat().st_size,
                "sha256": _sha256(data_path),
            },
            {
                "path": "metadata/assets.tsv",
                "role": "asset_index",
                "size_bytes": index_path.stat().st_size,
                "sha256": _sha256(index_path),
            },
        ],
    }
    inventory["files"].sort(key=lambda entry: entry["path"])
    inventory_path = release_dir / "inventory.json"
    _write_json(inventory_path, inventory)
    upstream = []
    if producer == "preprocessing":
        upstream = [
            {
                "release_id": "adni-bids-fixture-r1",
                "producer_repository": "datasets",
                "product_type": "bids",
                "git_rev": "b" * 40,
                "dvc_hash": "c" * 32 + ".dir",
                "data_class": data_class,
            }
        ]
    release = {
        "schema_version": 1,
        "release_id": release_id,
        "producer_repository": producer,
        "product_type": product_type,
        "method_git_rev": "a" * 40,
        "dvc_output_path": f"output/releases/{release_id}",
        "data_class": data_class,
        "push_allowed": data_class == "public_sync",
        "dataset_ids": ["adni"],
        "upstream_products": upstream,
        "source_profiles": ["fixture"],
        "restore_set_ids": [],
        "modality": "t1",
        "representation": representation,
        "qc_policy": {
            "policy_id": "not-required-for-fixture-v1",
            "decision": "not_applicable",
            "evidence": [],
        },
        "asset_index_schema_version": 1,
        "path_root": ".",
        "inventory_sha256": _sha256(inventory_path),
        "subject_count": 1,
        "session_count": 1,
        "asset_count": 1,
    }
    _write_json(release_dir / "release.json", release)
    return release_dir


def test_contract_schemas_are_valid_json() -> None:
    for name in (
        "data-product-release-v1.schema.json",
        "data-product-release-v2.schema.json",
        "data-product-inventory-v1.schema.json",
        "data-product-selector-v1.schema.json",
        "data-product-selector-v2.schema.json",
    ):
        schema = json.loads((REPO_ROOT / "packages/datasets/src/flowline/datasets/contracts" / name).read_text(encoding="utf-8"))
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_validates_datasets_bids_product(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)

    release = validate_release(release_dir)

    assert release["producer_repository"] == "datasets"
    assert release["product_type"] == "bids"


def test_validates_preprocessing_derivative_with_bids_upstream(tmp_path: Path) -> None:
    release_dir = _write_release(
        tmp_path,
        producer="preprocessing",
        data_class="local_only",
    )

    release = validate_release(release_dir)

    assert release["product_type"] == "derivative"
    assert release["push_allowed"] is False


def test_rejects_payload_content_hash_mismatch(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    image_path = next((release_dir / "data").rglob("*.nii.gz"))
    image_path.write_bytes(b"changed-image-content")

    with pytest.raises(ContractError, match="mismatch"):
        validate_release(release_dir)


def test_rejects_asset_index_path_outside_release(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    index_path = release_dir / "metadata/assets.tsv"
    index_path.write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        "../outside.nii.gz\timage\tsub-001\tses-M000\tadni\tt1\tbids\n",
        encoding="utf-8",
    )
    _refresh_inventory(release_dir)

    with pytest.raises(ContractError, match="release-relative"):
        validate_release(release_dir)


def test_rejects_derivative_without_bids_upstream(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path, producer="preprocessing")
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["upstream_products"] = []
    _write_json(release_path, release)

    with pytest.raises(ContractError, match="must pin at least one datasets-owned BIDS release"):
        validate_release(release_dir)


def test_rejects_locality_downgrade(tmp_path: Path) -> None:
    release_dir = _write_release(
        tmp_path,
        producer="preprocessing",
        data_class="local_only",
    )
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["data_class"] = "public_sync"
    release["push_allowed"] = True
    _write_json(release_path, release)

    with pytest.raises(ContractError, match="less restrictive"):
        validate_release(release_dir)


def _write_selector(path: Path, release_id: str, **overrides: object) -> Path:
    selector = {
        "schema_version": 1,
        "release_id": release_id,
        "producer_repository": "datasets",
        "product_type": "bids",
        "repository": "../datasets",
        "rev": "d" * 40,
        "path": f"output/releases/{release_id}",
        "expected_dvc_hash": "e" * 32 + ".dir",
        "data_class": "public_sync",
        "import_path": f"data/releases/{release_id}",
    }
    selector.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, selector)
    return path


def _write_import_pointer(repository_root: Path, selector_path: Path, **overrides: object) -> Path:
    selector = json.loads(selector_path.read_text(encoding="utf-8"))
    pointer = {
        "md5": "a" * 32,
        "frozen": True,
        "deps": [
            {
                "path": selector["path"],
                "repo": {
                    "url": selector["repository"],
                    "rev": selector["rev"],
                    "rev_lock": selector["rev"],
                },
            }
        ],
        "outs": [
            {
                "md5": selector["expected_dvc_hash"],
                "path": Path(selector["import_path"]).name,
            }
        ],
    }
    pointer.update(overrides)
    pointer_path = repository_root / f"{selector['import_path']}.dvc"
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    pointer_path.write_text(yaml.safe_dump(pointer, sort_keys=False), encoding="utf-8")
    return pointer_path


def test_validates_selector_and_materialized_release(tmp_path: Path) -> None:
    repository_root = tmp_path / "training"
    release_dir = _write_release(repository_root / "data/releases")
    selector_path = _write_selector(
        repository_root / "params/data-release/adni-bids.json",
        release_dir.name,
    )
    _write_import_pointer(repository_root, selector_path)

    selector = validate_selector(selector_path, repository_root=repository_root)

    assert selector["import_path"] == f"data/releases/{release_dir.name}"


@pytest.mark.parametrize(
    "output",
    [
        {"etag": "e" * 32 + ".dir", "path": "adni-bids-fixture-r1"},
        {
            "hash_info": {"md5": "e" * 32 + ".dir"},
            "path": "adni-bids-fixture-r1",
        },
        {
            "hash_info": {"name": "md5", "value": "e" * 32 + ".dir"},
            "path": "adni-bids-fixture-r1",
        },
    ],
)
def test_selector_accepts_supported_dvc_output_hash_conventions(
    tmp_path: Path,
    output: dict[str, object],
) -> None:
    repository_root = tmp_path / "training"
    release_dir = _write_release(repository_root / "data/releases")
    selector_path = _write_selector(repository_root / "selector.json", release_dir.name)
    _write_import_pointer(repository_root, selector_path, outs=[output])

    assert validate_selector(selector_path, repository_root=repository_root)["release_id"] == release_dir.name


def test_selector_rejects_branch_instead_of_full_revision(tmp_path: Path) -> None:
    selector_path = tmp_path / "selector.json"
    _write_selector(selector_path, "adni-bids-fixture-r1", rev="main")

    with pytest.raises(ContractError, match="full 40-character Git SHA"):
        validate_selector(selector_path)


def test_selector_rejects_materialized_product_mismatch(tmp_path: Path) -> None:
    repository_root = tmp_path / "training"
    release_dir = _write_release(repository_root / "data/releases")
    selector_path = repository_root / "selector.json"
    _write_selector(
        selector_path,
        release_dir.name,
        producer_repository="preprocessing",
        product_type="derivative",
    )
    _write_import_pointer(repository_root, selector_path)

    with pytest.raises(ContractError, match="materialized release producer_repository mismatch"):
        validate_selector(selector_path, repository_root=repository_root)


def test_selector_rejects_missing_import_pointer(tmp_path: Path) -> None:
    repository_root = tmp_path / "training"
    release_dir = _write_release(repository_root / "data/releases")
    selector_path = _write_selector(repository_root / "selector.json", release_dir.name)

    with pytest.raises(ContractError, match="missing regular frozen import pointer"):
        validate_selector(selector_path, repository_root=repository_root)


@pytest.mark.parametrize(
    ("pointer_overrides", "error"),
    [
        ({"frozen": False}, "must be frozen"),
        ({"deps": []}, "exactly one dependency"),
        ({"outs": []}, "exactly one output"),
        (
            {
                "deps": [
                    {
                        "path": "output/releases/wrong-release",
                        "repo": {
                            "url": "../datasets",
                            "rev": "d" * 40,
                            "rev_lock": "d" * 40,
                        },
                    }
                ]
            },
            "dep.path mismatch",
        ),
        (
            {
                "deps": [
                    {
                        "path": "output/releases/adni-bids-fixture-r1",
                        "repo": {
                            "url": "../wrong-datasets",
                            "rev": "d" * 40,
                            "rev_lock": "d" * 40,
                        },
                    }
                ]
            },
            "repo.url mismatch",
        ),
        (
            {
                "deps": [
                    {
                        "path": "output/releases/adni-bids-fixture-r1",
                        "repo": {
                            "url": "../datasets",
                            "rev": "a" * 40,
                            "rev_lock": "d" * 40,
                        },
                    }
                ]
            },
            "repo.rev mismatch",
        ),
        (
            {
                "deps": [
                    {
                        "path": "output/releases/adni-bids-fixture-r1",
                        "repo": {
                            "url": "../datasets",
                            "rev": "d" * 40,
                            "rev_lock": "a" * 40,
                        },
                    }
                ]
            },
            "repo.rev_lock mismatch",
        ),
        (
            {"outs": [{"md5": "a" * 32 + ".dir", "path": "wrong-release"}]},
            "out.path mismatch",
        ),
        (
            {"outs": [{"md5": "a" * 32 + ".dir", "path": "adni-bids-fixture-r1"}]},
            "out.content_hash mismatch",
        ),
    ],
)
def test_selector_rejects_mismatched_import_pointer(
    tmp_path: Path,
    pointer_overrides: dict[str, object],
    error: str,
) -> None:
    repository_root = tmp_path / "training"
    release_dir = _write_release(repository_root / "data/releases")
    selector_path = _write_selector(repository_root / "selector.json", release_dir.name)
    _write_import_pointer(repository_root, selector_path, **pointer_overrides)

    with pytest.raises(ContractError, match=error):
        validate_selector(selector_path, repository_root=repository_root)


def test_release_allows_inventoried_metadata_without_asset_row(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    note_path = release_dir / "metadata/notes.txt"
    note_path.write_text("supporting metadata", encoding="utf-8")
    inventory_path = release_dir / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    inventory["files"].append(
        {
            "path": "metadata/notes.txt",
            "role": "metadata",
            "size_bytes": note_path.stat().st_size,
            "sha256": _sha256(note_path),
        }
    )
    inventory["files"].sort(key=lambda entry: entry["path"])
    _write_json(inventory_path, inventory)
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["inventory_sha256"] = _sha256(inventory_path)
    _write_json(release_path, release)

    assert validate_release(release_dir)["release_id"] == release_dir.name


def test_archived_bids_release_allows_known_root_support_file_without_asset_row(
    tmp_path: Path,
) -> None:
    release_dir = _write_release(tmp_path)
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["representation"] = "bids-archive"
    index_path = release_dir / "metadata/assets.tsv"
    index = index_path.read_text(encoding="utf-8").replace("\tbids\n", "\tbids-archive\n")
    index_path.write_text(index, encoding="utf-8")
    support_path = release_dir / "data/bids/dataset_description.json"
    support_path.parent.mkdir(parents=True)
    support_path.write_text('{"Name": "fixture"}\n', encoding="utf-8")
    inventory_path = release_dir / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    inventory["files"].append(
        {
            "path": "data/bids/dataset_description.json",
            "role": "data",
            "size_bytes": support_path.stat().st_size,
            "sha256": _sha256(support_path),
        }
    )
    _write_json(inventory_path, inventory)
    _write_json(release_path, release)
    _refresh_inventory(release_dir)

    assert validate_release(release_dir)["representation"] == "bids-archive"


@pytest.mark.parametrize(
    ("relative_path", "contents"),
    [
        ("unexpected.txt", b"unexpected"),
        ("metadata/uninventoried.txt", b"unexpected metadata"),
    ],
)
def test_release_rejects_uninventoried_physical_file(
    tmp_path: Path,
    relative_path: str,
    contents: bytes,
) -> None:
    release_dir = _write_release(tmp_path)
    extra_path = release_dir / relative_path
    extra_path.parent.mkdir(parents=True, exist_ok=True)
    extra_path.write_bytes(contents)

    with pytest.raises(ContractError, match="physical tree does not match inventory"):
        validate_release(release_dir)


def test_release_rejects_inventoried_data_missing_asset_index_row(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    data_path = release_dir / "data/sub-002/ses-M000/anat/sub-002_ses-M000_T1w.nii.gz"
    data_path.parent.mkdir(parents=True)
    data_path.write_bytes(b"another image")
    inventory_path = release_dir / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    inventory["files"].append(
        {
            "path": data_path.relative_to(release_dir).as_posix(),
            "role": "data",
            "size_bytes": data_path.stat().st_size,
            "sha256": _sha256(data_path),
        }
    )
    inventory["files"].sort(key=lambda entry: entry["path"])
    _write_json(inventory_path, inventory)
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["inventory_sha256"] = _sha256(inventory_path)
    _write_json(release_path, release)

    with pytest.raises(ContractError, match="missing from metadata/assets.tsv"):
        validate_release(release_dir)


def test_release_rejects_nested_symlink(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    (release_dir / "data/sub-001/escape").symlink_to(tmp_path, target_is_directory=True)

    with pytest.raises(ContractError, match="contains a symlink"):
        validate_release(release_dir)


def test_release_rejects_special_entry(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    os.mkfifo(release_dir / "metadata/release.fifo")

    with pytest.raises(ContractError, match="contains a special entry"):
        validate_release(release_dir)


def test_release_rejects_empty_directory(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    (release_dir / "metadata/empty").mkdir()

    with pytest.raises(ContractError, match="contains an empty directory"):
        validate_release(release_dir)


class _ReleaseBuildInputs(TypedDict):
    template_path: Path
    source_root: Path
    file_list_path: Path
    asset_index_path: Path
    output_dir: Path


def _write_release_build_inputs(
    tmp_path: Path,
    *,
    release_shaped: bool = False,
) -> _ReleaseBuildInputs:
    source_root = tmp_path / "source"
    source_relative = (
        "data/sub-001/anat/sub-001_T1w.nii.gz"
        if release_shaped
        else "images/sub-001_T1w.nii.gz"
    )
    source_image = source_root / source_relative
    source_image.parent.mkdir(parents=True)
    source_image.write_bytes(b"source-image")
    release_id = "adni-bids-builder-fixture-r1"
    template = {
        "schema_version": 1,
        "release_id": release_id,
        "producer_repository": "datasets",
        "product_type": "bids",
        "method_git_rev": "a" * 40,
        "dvc_output_path": f"output/releases/{release_id}",
        "data_class": "public_sync",
        "push_allowed": True,
        "dataset_ids": ["adni"],
        "upstream_products": [],
        "source_profiles": ["fixture"],
        "restore_set_ids": [],
        "modality": "t1",
        "representation": "bids",
        "qc_policy": {
            "policy_id": "fixture-not-applicable-v1",
            "decision": "not_applicable",
            "evidence": [],
        },
        "asset_index_schema_version": 1,
        "path_root": ".",
    }
    template_path = tmp_path / "release-template.json"
    _write_json(template_path, template)
    file_list = tmp_path / "files.tsv"
    file_list.write_text(
        "source_path\tpath\trole\n"
        f"{source_relative}\tdata/sub-001/anat/sub-001_T1w.nii.gz\tdata\n",
        encoding="utf-8",
    )
    asset_index = (
        source_root / "metadata/assets.tsv" if release_shaped else tmp_path / "assets.tsv"
    )
    asset_index.parent.mkdir(parents=True, exist_ok=True)
    asset_index.write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        "data/sub-001/anat/sub-001_T1w.nii.gz\timage\tsub-001\t\tadni\tt1\tbids\n",
        encoding="utf-8",
    )
    return {
        "template_path": template_path,
        "source_root": source_root,
        "file_list_path": file_list,
        "asset_index_path": asset_index,
        "output_dir": tmp_path / "output/releases" / release_id,
    }


def test_builds_and_validates_self_contained_release(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path)

    release = build_release(**inputs)

    assert release["subject_count"] == 1
    assert release["session_count"] == 0
    assert validate_release(inputs["output_dir"])["release_id"] == release["release_id"]


def test_builder_copies_payload_to_an_independent_inode(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    source = inputs["source_root"] / "images/sub-001_T1w.nii.gz"

    build_release(**inputs)

    materialized = inputs["output_dir"] / "data/sub-001/anat/sub-001_T1w.nii.gz"
    assert source.stat().st_ino != materialized.stat().st_ino
    source.write_bytes(b"mutated-source")
    assert materialized.read_bytes() == b"source-image"
    assert validate_release(inputs["output_dir"])["asset_count"] == 1


def test_builder_promotes_release_shaped_tree_without_copying_payload(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    source_root = inputs["source_root"]
    source = source_root / "data/sub-001/anat/sub-001_T1w.nii.gz"
    source_inode = source.stat().st_ino

    build_release(**inputs, materialization="promote")

    materialized = inputs["output_dir"] / "data/sub-001/anat/sub-001_T1w.nii.gz"
    assert not source_root.exists()
    assert materialized.stat().st_ino == source_inode
    assert validate_release(inputs["output_dir"])["asset_count"] == 1


def test_builder_rejects_promotion_of_mapped_source_tree(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path)

    with pytest.raises(ContractError, match="source_path to equal"):
        build_release(**inputs, materialization="promote")

    assert inputs["source_root"].is_dir()
    assert not inputs["output_dir"].exists()


def test_builder_rejects_hardlinked_file_before_promotion(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    source = inputs["source_root"] / "data/sub-001/anat/sub-001_T1w.nii.gz"
    external_link = tmp_path / "mutable-scratch-link.nii.gz"
    os.link(source, external_link)

    with pytest.raises(ContractError, match="hard-linked file"):
        build_release(**inputs, materialization="promote")

    assert source.is_file()
    assert external_link.is_file()
    assert not inputs["output_dir"].exists()


def test_builder_rejects_nested_mount_before_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    nested_mount = inputs["source_root"] / "data/mounted-payload"
    monkeypatch.setattr(
        build_release_module,
        "_nested_mount_points",
        lambda _source_root: [nested_mount],
    )

    with pytest.raises(ContractError, match="contains nested mount points"):
        build_release(**inputs, materialization="promote")

    assert inputs["source_root"].is_dir()
    assert not inputs["output_dir"].exists()


def test_builder_rejects_uninventoried_file_before_promotion(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    extra = inputs["source_root"] / "data/uninventoried.txt"
    extra.write_text("unexpected", encoding="utf-8")

    with pytest.raises(ContractError, match="uninventoried"):
        build_release(**inputs, materialization="promote")

    assert inputs["source_root"].is_dir()
    assert not inputs["output_dir"].exists()


@pytest.mark.parametrize("failing_name", ["inventory.json", "release.json"])
def test_builder_removes_partial_metadata_after_failed_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_name: str,
) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    original_write_json = build_release_module._write_json

    def fail_during_write(path: Path, value: object) -> None:
        if path.name == failing_name:
            path.write_text("{", encoding="utf-8")
            raise OSError("simulated partial metadata write")
        original_write_json(path, value)

    monkeypatch.setattr(build_release_module, "_write_json", fail_during_write)

    with pytest.raises(OSError, match="partial metadata write"):
        build_release(**inputs, materialization="promote")

    assert inputs["source_root"].is_dir()
    assert not (inputs["source_root"] / "inventory.json").exists()
    assert not (inputs["source_root"] / "release.json").exists()
    assert not inputs["output_dir"].exists()


def test_builder_preserves_staging_after_failed_promotion(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    inputs["asset_index_path"].write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        "data/missing.nii.gz\timage\tsub-001\t\tadni\tt1\tbids\n",
        encoding="utf-8",
    )

    with pytest.raises(ContractError, match="asset-index path is not inventoried"):
        build_release(**inputs, materialization="promote")

    assert inputs["source_root"].is_dir()
    assert (inputs["source_root"] / "data/sub-001/anat/sub-001_T1w.nii.gz").is_file()
    assert not (inputs["source_root"] / "inventory.json").exists()
    assert not (inputs["source_root"] / "release.json").exists()
    assert not inputs["output_dir"].exists()


def test_builder_does_not_replace_output_created_during_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    original_rename = build_release_module._rename_noreplace
    marker = inputs["output_dir"] / "created-by-other-builder"

    def create_destination_then_rename(source: Path, target: Path) -> None:
        target.mkdir()
        marker.write_text("keep", encoding="utf-8")
        original_rename(source, target)

    monkeypatch.setattr(
        build_release_module,
        "_rename_noreplace",
        create_destination_then_rename,
    )

    with pytest.raises(ContractError, match="already exists and is immutable"):
        build_release(**inputs, materialization="promote")

    assert marker.read_text(encoding="utf-8") == "keep"
    assert inputs["source_root"].is_dir()
    assert not (inputs["source_root"] / "inventory.json").exists()
    assert not (inputs["source_root"] / "release.json").exists()


def test_builder_uses_locked_claim_fallback_when_noreplace_is_unsupported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path)

    def unsupported(_source: Path, _target: Path) -> None:
        raise build_release_module._AtomicNoReplaceUnavailable

    monkeypatch.setattr(build_release_module, "_rename_noreplace", unsupported)

    release = build_release(**inputs)

    assert release["release_id"] == inputs["output_dir"].name
    assert validate_release(inputs["output_dir"])["asset_count"] == 1
    claim = (
        inputs["output_dir"].parent
        / ".publication-locks"
        / f"{inputs['output_dir'].name}.claim"
    )
    assert not claim.exists()


def test_builder_nfs_fallback_preserves_stale_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    claim = (
        inputs["output_dir"].parent
        / ".publication-locks"
        / f"{inputs['output_dir'].name}.claim"
    )
    claim.parent.mkdir(parents=True)
    claim.write_text("stale claim\n", encoding="utf-8")

    def unsupported(_source: Path, _target: Path) -> None:
        raise build_release_module._AtomicNoReplaceUnavailable

    monkeypatch.setattr(build_release_module, "_rename_noreplace", unsupported)

    with pytest.raises(ContractError, match="NFS publication claim already exists"):
        build_release(**inputs)

    assert claim.read_text(encoding="utf-8") == "stale claim\n"
    assert not inputs["output_dir"].exists()


def test_builder_nfs_fallback_does_not_replace_racing_nonempty_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    original_rename = os.rename
    marker = inputs["output_dir"] / "created-by-other-builder"

    def unsupported(_source: Path, _target: Path) -> None:
        raise build_release_module._AtomicNoReplaceUnavailable

    def create_destination_then_rename(source: Path, target: Path) -> None:
        target.mkdir()
        marker.write_text("keep", encoding="utf-8")
        original_rename(source, target)

    monkeypatch.setattr(build_release_module, "_rename_noreplace", unsupported)
    monkeypatch.setattr(build_release_module.os, "rename", create_destination_then_rename)

    with pytest.raises(ContractError, match="already exists and is immutable"):
        build_release(**inputs)

    assert marker.read_text(encoding="utf-8") == "keep"
    claim = (
        inputs["output_dir"].parent
        / ".publication-locks"
        / f"{inputs['output_dir'].name}.claim"
    )
    assert claim.is_file()


def test_builder_reconciles_ambiguous_successful_nfs_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    original_rename = os.rename

    def unsupported(_source: Path, _target: Path) -> None:
        raise build_release_module._AtomicNoReplaceUnavailable

    def rename_then_report_error(source: Path, target: Path) -> None:
        original_rename(source, target)
        raise OSError(errno.ESTALE, "simulated ambiguous NFS fallback rename")

    monkeypatch.setattr(build_release_module, "_rename_noreplace", unsupported)
    monkeypatch.setattr(build_release_module.os, "rename", rename_then_report_error)

    release = build_release(**inputs)

    assert release["release_id"] == inputs["output_dir"].name
    assert validate_release(inputs["output_dir"])["asset_count"] == 1
    claim = (
        inputs["output_dir"].parent
        / ".publication-locks"
        / f"{inputs['output_dir'].name}.claim"
    )
    assert not claim.exists()


@pytest.mark.parametrize("reported_errno", [errno.EIO, errno.EEXIST])
def test_builder_reconciles_successful_rename_that_reports_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reported_errno: int,
) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)

    def rename_then_report_error(source: Path, target: Path) -> None:
        os.rename(source, target)
        raise OSError(reported_errno, "simulated ambiguous NFS rename")

    monkeypatch.setattr(
        build_release_module,
        "_rename_noreplace",
        rename_then_report_error,
    )

    release = build_release(**inputs, materialization="promote")

    assert release["release_id"] == inputs["output_dir"].name
    assert not inputs["source_root"].exists()
    assert validate_release(inputs["output_dir"])["asset_count"] == 1


def test_builder_reconciles_successful_rename_when_lock_cleanup_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)

    @contextmanager
    def lock_then_fail(_output_dir: Path):
        yield
        raise OSError(errno.EIO, "simulated publication-lock cleanup failure")

    monkeypatch.setattr(build_release_module, "_publication_lock", lock_then_fail)

    release = build_release(**inputs, materialization="promote")

    assert release["release_id"] == inputs["output_dir"].name
    assert not inputs["source_root"].exists()
    assert validate_release(inputs["output_dir"])["asset_count"] == 1


def test_builder_retries_stale_nfs_namespace_during_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    observed_states = iter([(True, False), (False, False)])
    original_state = build_release_module._publication_path_state

    def rename_then_report_error(source: Path, target: Path) -> None:
        os.rename(source, target)
        raise OSError(errno.ESTALE, "simulated ambiguous NFS rename")

    def stale_then_current(staging: Path, output_dir: Path) -> tuple[bool, bool]:
        return next(observed_states, original_state(staging, output_dir))

    monkeypatch.setattr(build_release_module, "_rename_noreplace", rename_then_report_error)
    monkeypatch.setattr(build_release_module, "_publication_path_state", stale_then_current)
    monkeypatch.setattr(build_release_module, "_refresh_publication_paths", lambda *_: None)
    monkeypatch.setattr(build_release_module.time, "sleep", lambda _: None)

    release = build_release(**inputs, materialization="promote")

    assert release["release_id"] == inputs["output_dir"].name
    assert not inputs["source_root"].exists()
    assert validate_release(inputs["output_dir"])["asset_count"] == 1


def test_builder_does_not_reconcile_another_builders_identical_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)

    def publish_copy_then_report_exists(source: Path, target: Path) -> None:
        shutil.copytree(source, target)
        raise OSError(errno.EEXIST, "simulated concurrent identical publication")

    monkeypatch.setattr(
        build_release_module,
        "_rename_noreplace",
        publish_copy_then_report_exists,
    )
    monkeypatch.setattr(
        build_release_module,
        "_publication_path_state",
        lambda _staging, _output: (False, True),
    )
    monkeypatch.setattr(build_release_module, "_refresh_publication_paths", lambda *_: None)
    monkeypatch.setattr(build_release_module.time, "sleep", lambda _: None)

    with pytest.raises(ContractError, match="ambiguous mismatched output"):
        build_release(**inputs, materialization="promote")

    assert inputs["source_root"].is_dir()
    assert validate_release(inputs["output_dir"])["asset_count"] == 1


def test_builder_rejects_promotion_through_symlinked_output_ancestor(
    tmp_path: Path,
) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    alias = tmp_path / "source-alias"
    alias.symlink_to(inputs["source_root"], target_is_directory=True)
    inputs["output_dir"] = alias / inputs["output_dir"].name

    with pytest.raises(ContractError, match="release output traverses a symlink"):
        build_release(**inputs, materialization="promote")

    assert inputs["source_root"].is_dir()


@pytest.mark.parametrize("materialization", ["copy", "promote"])
def test_builder_rejects_unrelated_symlinked_output_ancestor(
    tmp_path: Path,
    materialization: str,
) -> None:
    inputs = _write_release_build_inputs(
        tmp_path,
        release_shaped=materialization == "promote",
    )
    real_parent = tmp_path / "redirected-output"
    real_parent.mkdir()
    alias_parent = tmp_path / "output-alias"
    alias_parent.symlink_to(real_parent, target_is_directory=True)
    inputs["output_dir"] = alias_parent / inputs["output_dir"].name

    with pytest.raises(ContractError, match="release output traverses a symlink"):
        build_release(**inputs, materialization=materialization)

    assert not (real_parent / inputs["output_dir"].name).exists()
    assert inputs["source_root"].is_dir()


def test_builder_rejects_promotion_through_dotdot_output_path(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    inputs["output_dir"] = (
        inputs["source_root"] / "data" / ".." / inputs["output_dir"].name
    )

    with pytest.raises(ContractError, match="must not overlap"):
        build_release(**inputs, materialization="promote")

    assert inputs["source_root"].is_dir()


def test_builder_rejects_nested_output_without_mutating_staging(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path, release_shaped=True)
    new_parent = inputs["source_root"] / "new-parent"
    inputs["output_dir"] = new_parent / inputs["output_dir"].name

    with pytest.raises(ContractError, match="must not overlap"):
        build_release(**inputs, materialization="promote")

    assert not new_parent.exists()
    assert inputs["source_root"].is_dir()


def test_builder_rejects_symlinked_asset_index_parent(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    real_parent = tmp_path / "real-index-parent"
    real_parent.mkdir()
    real_index = real_parent / "assets.tsv"
    inputs["asset_index_path"].replace(real_index)
    alias_parent = tmp_path / "index-parent-alias"
    alias_parent.symlink_to(real_parent, target_is_directory=True)
    inputs["asset_index_path"] = alias_parent / "assets.tsv"

    with pytest.raises(ContractError, match="traverses a symlink"):
        build_release(**inputs)

    assert not inputs["output_dir"].exists()


def test_builder_rejects_symlinked_asset_index(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    asset_index = inputs["asset_index_path"]
    real_index = asset_index.with_name("real-assets.tsv")
    asset_index.rename(real_index)
    asset_index.symlink_to(real_index.name)

    with pytest.raises(ContractError, match="traverses a symlink"):
        build_release(**inputs)

    assert not inputs["output_dir"].exists()


def test_builder_rejects_symlinked_source_parent(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    images = inputs["source_root"] / "images"
    real_images = tmp_path / "real-images"
    images.rename(real_images)
    images.symlink_to(real_images, target_is_directory=True)

    with pytest.raises(ContractError, match="traverses a symlink"):
        build_release(**inputs)

    assert not inputs["output_dir"].exists()


def test_builder_rejects_symlinked_source_payload(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    source = inputs["source_root"] / "images/sub-001_T1w.nii.gz"
    real_source = source.with_name("real.nii.gz")
    source.rename(real_source)
    source.symlink_to(real_source.name)

    with pytest.raises(ContractError, match="traverses a symlink"):
        build_release(**inputs)


def test_release_builder_refuses_to_replace_immutable_output(tmp_path: Path) -> None:
    inputs = _write_release_build_inputs(tmp_path)
    build_release(**inputs)

    with pytest.raises(ContractError, match="already exists and is immutable"):
        build_release(**inputs)


def _write_clinical_build_inputs(
    tmp_path: Path,
    *,
    asset_rows: str = "data/clinical/DXSUM.csv\ttable\t\t\tadni\tclinical\tclinical-tables\n",
    **template_overrides: object,
) -> _ReleaseBuildInputs:
    source_root = tmp_path / "source"
    table = source_root / "clinical/adni/DXSUM.csv"
    table.parent.mkdir(parents=True)
    table.write_text("RID,EXAMDATE,DIAGNOSIS\n1,2020-01-01,1\n", encoding="utf-8")
    release_id = "adni-clinical-fixture-r1"
    template = {
        "schema_version": 2,
        "release_id": release_id,
        "producer_repository": "datasets",
        "product_type": "clinical",
        "method_git_rev": "a" * 40,
        "dvc_output_path": f"output/releases/{release_id}",
        "data_class": "public_sync",
        "push_allowed": True,
        "dataset_ids": ["adni"],
        "upstream_products": [],
        "source_profiles": ["fixture"],
        "restore_set_ids": [],
        "modality": "clinical",
        "representation": "clinical-tables",
        "qc_policy": {
            "policy_id": "fixture-not-applicable-v1",
            "decision": "not_applicable",
            "evidence": [],
        },
        "asset_index_schema_version": 2,
        "path_root": ".",
    }
    template.update(template_overrides)
    template_path = tmp_path / "release-template.json"
    _write_json(template_path, template)
    file_list = tmp_path / "files.tsv"
    file_list.write_text(
        "source_path\tpath\trole\n"
        "clinical/adni/DXSUM.csv\tdata/clinical/DXSUM.csv\tdata\n",
        encoding="utf-8",
    )
    asset_index = tmp_path / "assets.tsv"
    asset_index.write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        + asset_rows,
        encoding="utf-8",
    )
    return {
        "template_path": template_path,
        "source_root": source_root,
        "file_list_path": file_list,
        "asset_index_path": asset_index,
        "output_dir": tmp_path / "output/releases" / release_id,
    }


def test_builds_and_validates_clinical_release_of_cohort_tables(tmp_path: Path) -> None:
    inputs = _write_clinical_build_inputs(tmp_path)

    release = build_release(**inputs)

    assert (release["schema_version"], release["product_type"]) == (2, "clinical")
    assert (release["subject_count"], release["session_count"], release["asset_count"]) == (0, 0, 1)
    assert validate_release(inputs["output_dir"])["release_id"] == release["release_id"]


@pytest.mark.parametrize(
    ("asset_rows", "overrides", "message"),
    [
        (
            "data/clinical/DXSUM.csv\timage\t\t\tadni\tclinical\tclinical-tables\n",
            {},
            "non-empty string",
        ),
        (
            "data/clinical/DXSUM.csv\timage\tsub-001\t\tadni\tclinical\tclinical-tables\n",
            {},
            "only table assets",
        ),
        (
            "data/clinical/DXSUM.csv\ttable\t\tses-M000\tadni\tclinical\tclinical-tables\n",
            {},
            "session_id must be empty",
        ),
        (None, {"modality": "t1"}, "exactly for a clinical product"),
        (None, {"schema_version": 1, "asset_index_schema_version": 1}, "producer/product pair"),
        (None, {"asset_index_schema_version": 1}, "asset_index_schema_version must be 2"),
        (
            None,
            {
                "upstream_products": [
                    {
                        "release_id": "adni-bids-fixture-r1",
                        "producer_repository": "datasets",
                        "product_type": "bids",
                        "git_rev": "b" * 40,
                        "dvc_hash": "c" * 32 + ".dir",
                        "data_class": "public_sync",
                    }
                ]
            },
            "must not pin upstream products",
        ),
    ],
)
def test_rejects_malformed_clinical_release(
    tmp_path: Path,
    asset_rows: str | None,
    overrides: dict[str, object],
    message: str,
) -> None:
    kwargs: dict[str, object] = dict(overrides)
    if asset_rows is not None:
        kwargs["asset_rows"] = asset_rows
    inputs = _write_clinical_build_inputs(tmp_path, **kwargs)  # type: ignore[arg-type]

    with pytest.raises(ContractError, match=message):
        build_release(**inputs)


def test_v1_release_still_requires_a_subject_on_every_asset(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    index_path = release_dir / "metadata/assets.tsv"
    index_path.write_text(
        index_path.read_text(encoding="utf-8").replace("\timage\tsub-001\t", "\ttable\t\t"),
        encoding="utf-8",
    )
    _refresh_inventory(release_dir)

    with pytest.raises(ContractError, match="subject_id must be a non-empty string"):
        validate_release(release_dir)


def test_clinical_modality_rows_are_rejected_outside_clinical_releases(tmp_path: Path) -> None:
    release_dir = _write_release(tmp_path)
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release.update({"schema_version": 2, "asset_index_schema_version": 2, "modality": "multimodal"})
    _write_json(release_path, release)
    index_path = release_dir / "metadata/assets.tsv"
    index_path.write_text(
        index_path.read_text(encoding="utf-8").replace("\tadni\tt1\t", "\tadni\tclinical\t"),
        encoding="utf-8",
    )
    _refresh_inventory(release_dir)

    with pytest.raises(ContractError, match="only valid in a clinical release"):
        validate_release(release_dir)


def test_selector_v2_pins_a_materialized_clinical_release(tmp_path: Path) -> None:
    repository_root = tmp_path / "training"
    inputs = _write_clinical_build_inputs(tmp_path)
    inputs["output_dir"] = repository_root / "data/releases/adni-clinical-fixture-r1"
    build_release(**inputs)
    selector_path = _write_selector(
        repository_root / "params/data-release/adni-clinical.json",
        "adni-clinical-fixture-r1",
        schema_version=2,
        product_type="clinical",
    )
    _write_import_pointer(repository_root, selector_path)

    selector = validate_selector(selector_path, repository_root=repository_root)

    assert selector["product_type"] == "clinical"


def test_selector_v1_cannot_pin_a_clinical_product(tmp_path: Path) -> None:
    selector_path = _write_selector(
        tmp_path / "selector.json", "adni-clinical-fixture-r1", product_type="clinical"
    )

    with pytest.raises(ContractError, match="producer/product pair"):
        validate_selector(selector_path)


@pytest.mark.parametrize("producer", ["datasets", "preprocessing"])
def test_v2_preserves_image_product_validation(tmp_path: Path, producer: str) -> None:
    release_dir = _write_release(tmp_path, producer=producer)
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release.update(schema_version=2, asset_index_schema_version=2)
    _write_json(release_path, release)

    assert validate_release(release_dir)["producer_repository"] == producer


def test_clinical_assets_must_live_in_the_declared_directory(tmp_path: Path) -> None:
    inputs = _write_clinical_build_inputs(tmp_path)
    for key in ("file_list_path", "asset_index_path"):
        path = inputs[key]
        path.write_text(
            path.read_text(encoding="utf-8").replace("data/clinical/", "data/tables/"),
            encoding="utf-8",
        )

    with pytest.raises(ContractError, match="clinical assets must live under data/clinical/"):
        build_release(**inputs)


def _write_candidate_fixture_rows(path: Path, selected: tuple[bool, ...]) -> None:
    import csv

    from flowline.datasets.data_products.candidate_rows import COLUMNS, acquisition_id

    rows = []
    for index, chosen in enumerate(selected, start=1):
        source_ref = f"source/session/scan-{index}.tar"
        source_sha = hashlib.sha256(source_ref.encode()).hexdigest()
        rows.append({
            "acquisition_id": acquisition_id("adni", source_ref, source_sha, "archive"),
            "participant_id": "sub-001", "session_id": "ses-M000", "acquisition_type": "t1",
            "role": "t1", "source_ref": source_ref, "source_sha256": source_sha,
            "series_ref": "archive",
            "selected": str(chosen).lower(), "selection_rank": str(index),
            "reason": "synthetic selection", "header_fields_json": "{}",
            "open_unknowns_json": '["conversion","image_qc"]',
        })
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["acquisition_id"]))


def test_candidate_set_fixture_and_image_selector_rejection(tmp_path: Path) -> None:
    inputs = _write_clinical_build_inputs(tmp_path)
    release_id = "adni-mri-candidates-c1"
    inputs["output_dir"] = tmp_path / "output/releases" / release_id
    template = json.loads(inputs["template_path"].read_text())
    template.update(
        schema_version=3, asset_index_schema_version=3, release_id=release_id,
        dvc_output_path=f"output/releases/{release_id}", product_type="candidate-set",
        modality="t1", representation="candidate-metadata", stage="acquisition",
        open_unknowns=["conversion", "image_qc"], derived_after_conversion=False,
        candidate_participant_count=1,
        candidate_session_count=1, candidate_acquisition_count=2, candidate_visit_count=0,
        selected_participant_count=1, selected_session_count=1, selected_acquisition_count=1,
        selected_visit_count=0,
    )
    _write_json(inputs["template_path"], template)
    inputs["file_list_path"].write_text(
        "source_path\tpath\trole\nclinical/adni/DXSUM.csv\tdata/metadata/candidates.tsv\tdata\n"
    )
    inputs["asset_index_path"].write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        "data/metadata/candidates.tsv\ttable\t\t\tadni\tt1\tcandidate-metadata\n"
    )
    _write_candidate_fixture_rows(inputs["source_root"] / "clinical/adni/DXSUM.csv", (True, False))
    assert build_release(**inputs)["selected_acquisition_count"] == 1
    assert validate_release(inputs["output_dir"])["stage"] == "acquisition"
    selector = _write_selector(tmp_path / "selector.json", release_id, product_type="candidate-set")
    with pytest.raises(ContractError, match="cannot be selected"):
        validate_selector(selector)


def test_archive_members_reject_links_and_unsafe_paths(tmp_path: Path) -> None:
    import io
    import tarfile

    from flowline.datasets.data_products.archive_members import _read_archive

    for name, kind in (("../escape", tarfile.REGTYPE), ("safe", tarfile.SYMTYPE)):
        path = tmp_path / f"{kind!r}.tar"
        with tarfile.open(path, "w") as archive:
            member = tarfile.TarInfo(name)
            member.type = kind
            if kind == tarfile.REGTYPE:
                member.size = 1
                archive.addfile(member, io.BytesIO(b"x"))
            else:
                member.linkname = "target"
                archive.addfile(member)
        with pytest.raises(ContractError, match="unsafe|link"):
            _read_archive(path, f"data/{path.name}")


def test_archive_members_are_stable_and_hash_uncompressed_bytes(tmp_path: Path) -> None:
    import io
    import tarfile

    from flowline.datasets.data_products.archive_members import _read_archive

    path = tmp_path / "fixture.tar"
    with tarfile.open(path, "w") as archive:
        for name, content in (("b.txt", b"beta"), ("a.txt", b"alpha")):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    rows = _read_archive(path, "data/fixture.tar")
    assert rows == sorted(rows)
    assert rows[0] == ("data/fixture.tar", "a.txt", 5, hashlib.sha256(b"alpha").hexdigest())


def test_v3_builder_inventories_archive_members(tmp_path: Path) -> None:
    import io
    import tarfile

    inputs = _write_release_build_inputs(tmp_path)
    source = inputs["source_root"] / "images/sub-001_T1w.nii.gz"
    source.unlink()
    archive_path = source.with_name("sub-001.tar")
    with tarfile.open(archive_path, "w") as archive:
        member = tarfile.TarInfo("sub-001/anat/sub-001_T1w.nii.gz")
        member.size = 5
        archive.addfile(member, io.BytesIO(b"image"))
    destination = "data/bids/sub-001.tar"
    inputs["file_list_path"].write_text(f"source_path\tpath\trole\nimages/sub-001.tar\t{destination}\tdata\n")
    inputs["asset_index_path"].write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        f"{destination}\tsubject_archive\tsub-001\t\tadni\tt1\tbids\n"
    )
    template = json.loads(inputs["template_path"].read_text())
    template.update(schema_version=3, asset_index_schema_version=3)
    _write_json(inputs["template_path"], template)
    build_release(**inputs)
    table = inputs["output_dir"] / "metadata/archive-members.tsv"
    assert hashlib.sha256(b"image").hexdigest() in table.read_text()
    assert validate_release(inputs["output_dir"])["asset_count"] == 1
    table.write_text(table.read_text().replace(hashlib.sha256(b"image").hexdigest(), "0" * 64))
    _refresh_inventory(inputs["output_dir"])
    with pytest.raises(ContractError, match="archive-member content differs"):
        validate_release(inputs["output_dir"])


def test_retrospective_candidate_accepts_known_checks_without_ambiguous_counts(tmp_path: Path) -> None:
    inputs = _write_clinical_build_inputs(tmp_path)
    release_id = "adni-mri-candidates-c2"
    inputs["output_dir"] = tmp_path / "output/releases" / release_id
    template = json.loads(inputs["template_path"].read_text())
    template.update(
        schema_version=3, asset_index_schema_version=3, release_id=release_id,
        dvc_output_path=f"output/releases/{release_id}", product_type="candidate-set",
        modality="t1", representation="candidate-metadata", stage="acquisition",
        open_unknowns=[], derived_after_conversion=True,
        candidate_participant_count=1, candidate_session_count=1, candidate_acquisition_count=1,
        candidate_visit_count=0, selected_visit_count=0,
        selected_participant_count=1, selected_session_count=1, selected_acquisition_count=1,
    )
    _write_json(inputs["template_path"], template)
    inputs["file_list_path"].write_text(
        "source_path\tpath\trole\nclinical/adni/DXSUM.csv\tdata/metadata/candidates.tsv\tdata\n"
    )
    inputs["asset_index_path"].write_text(
        "path\tasset_kind\tsubject_id\tsession_id\tsource_dataset\tmodality\trepresentation\n"
        "data/metadata/candidates.tsv\ttable\t\t\tadni\tt1\tcandidate-metadata\n"
    )
    _write_candidate_fixture_rows(inputs["source_root"] / "clinical/adni/DXSUM.csv", (True,))
    release = build_release(**inputs)
    assert "subject_count" not in release and "session_count" not in release
    assert validate_release(inputs["output_dir"])["derived_after_conversion"] is True
    release["subject_count"] = 0
    _write_json(inputs["output_dir"] / "release.json", release)
    with pytest.raises(ContractError, match="unknown"):
        validate_release(inputs["output_dir"])


def test_candidate_rows_reject_identity_and_provenance_drift(tmp_path: Path) -> None:
    import csv

    from flowline.datasets.data_products.candidate_rows import read_candidate_rows

    path = tmp_path / "candidates.tsv"
    _write_candidate_fixture_rows(path, (True,))
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    rows[0]["header_fields_json"] = '{"Modality":{"value":"MR"}}'
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ContractError, match="value and source"):
        read_candidate_rows(path, "adni")
    rows[0]["header_fields_json"] = '{}'
    rows[0]["source_ref"] = "../escape"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ContractError, match="normalized relative"):
        read_candidate_rows(path, "adni")


def test_two_series_in_one_source_archive_have_distinct_stable_ids() -> None:
    from flowline.datasets.data_products.candidate_rows import acquisition_id

    source_sha = hashlib.sha256(b"one ZIP archive").hexdigest()
    first = acquisition_id("adni", "raw/session.zip", source_sha, "series/1.2.3", participant_id="sub-001", session_id="ses-M000")
    second = acquisition_id("adni", "raw/session.zip", source_sha, "series/1.2.4", participant_id="sub-001", session_id="ses-M000")
    assert first != second
    assert first == acquisition_id("adni", "renamed/extended.zip", hashlib.sha256(b"two series").hexdigest(), "series/1.2.3", participant_id="sub-001", session_id="ses-M000")


def test_archive_member_table_requires_each_archive_even_without_hashing(tmp_path: Path) -> None:
    from flowline.datasets.data_products.archive_members import validate_archive_members

    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "archive-members.tsv").write_text(
        "archive_path\tmember_path\tsize_bytes\tsha256\n"
        f"data/one.tar\tscan.dcm\t1\t{'a' * 64}\n"
    )
    with pytest.raises(ContractError, match="lacks rows"):
        validate_archive_members(tmp_path, ["data/one.tar", "data/two.tar"], check_content=False)


def test_candidate_rows_reject_patient_header_and_absolute_evidence(tmp_path: Path) -> None:
    import csv

    from flowline.datasets.data_products.candidate_rows import read_candidate_rows

    path = tmp_path / "candidates.tsv"
    _write_candidate_fixture_rows(path, (True,))
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for field, error in (
        ('{"PatientName":{"value":"secret","source":{"kind":"dicom_header","locator":"archive"}}}', "allow-listed"),
        ('{"SeriesDescription":{"value":"T1","source":{"kind":"dicom_header","locator":"/raw/secret"}}}', "typed provenance"),
    ):
        rows[0]["header_fields_json"] = field
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ContractError, match=error):
            read_candidate_rows(path, "adni")


def test_clinical_candidate_payload_is_gated_until_visit_contract_exists(tmp_path: Path) -> None:
    inputs = _write_clinical_build_inputs(tmp_path)
    template = json.loads(inputs["template_path"].read_text())
    template.update(
        schema_version=3, asset_index_schema_version=3, product_type="candidate-set",
        release_id="adni-clinical-candidates-c1",
        dvc_output_path="output/releases/adni-clinical-candidates-c1",
        stage="acquisition", open_unknowns=[], derived_after_conversion=False,
        candidate_participant_count=1, selected_participant_count=1,
        candidate_visit_count=1, selected_visit_count=1,
        candidate_session_count=0, selected_session_count=0,
        candidate_acquisition_count=0, selected_acquisition_count=0,
    )
    _write_json(inputs["template_path"], template)
    inputs["output_dir"] = tmp_path / "output/releases/adni-clinical-candidates-c1"
    template["data_class"] = "local_only"
    template["push_allowed"] = False
    _write_json(inputs["template_path"], template)
    with pytest.raises(ContractError, match="canonical payload table"):
        build_release(**inputs)


def test_candidate_rows_accept_two_series_in_one_archive(tmp_path: Path) -> None:
    import csv

    from flowline.datasets.data_products.candidate_rows import acquisition_id, read_candidate_rows

    path = tmp_path / "candidates.tsv"
    _write_candidate_fixture_rows(path, (True,))
    with path.open(encoding="utf-8", newline="") as stream:
        first = next(csv.DictReader(stream, delimiter="\t"))
    first["series_ref"] = "series/1.2.3"
    first["acquisition_id"] = acquisition_id("adni", first["source_ref"], first["source_sha256"], first["series_ref"], participant_id=first["participant_id"], session_id=first["session_id"])
    second = dict(first, series_ref="series/1.2.4", selected="false")
    second["acquisition_id"] = acquisition_id("adni", second["source_ref"], second["source_sha256"], second["series_ref"], participant_id=second["participant_id"], session_id=second["session_id"])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted((first, second), key=lambda row: row["acquisition_id"]))
    assert len(read_candidate_rows(path, "adni")) == 2


@pytest.mark.parametrize("strength", [float("nan"), float("inf"), -1.0, 0.0, True, "3.0"])
def test_candidate_rows_reject_invalid_magnetic_field_strength(tmp_path: Path, strength: object) -> None:
    import csv

    from flowline.datasets.data_products.candidate_rows import read_candidate_rows

    path = tmp_path / "candidates.tsv"
    _write_candidate_fixture_rows(path, (True,))
    with path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    row["header_fields_json"] = json.dumps({
        "MagneticFieldStrength": {"value": strength, "source": {"kind": "dicom_header", "locator": "archive"}},
    })
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ContractError, match="value or typed provenance"):
        read_candidate_rows(path, "adni")


def test_candidate_rows_accept_finite_header_field_strength(tmp_path: Path) -> None:
    import csv

    from flowline.datasets.data_products.candidate_rows import read_candidate_rows

    path = tmp_path / "candidates.tsv"
    _write_candidate_fixture_rows(path, (True,))
    with path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    row["header_fields_json"] = json.dumps({
        "MagneticFieldStrength": {"value": 3.0, "source": {"kind": "dicom_header", "locator": "archive"}},
    })
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    assert len(read_candidate_rows(path, "adni")) == 1


@pytest.mark.parametrize(
    ("producer", "stage"),
    [("preprocessing", "preprocessing"), ("training", "cohort")],
)
def test_v3_rejects_downstream_candidate_even_with_valid_upstream_pin(
    tmp_path: Path, producer: str, stage: str
) -> None:
    release_dir = _write_release(tmp_path)
    release_path = release_dir / "release.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release_id = f"adni-mri-{stage}-c1"
    release.update(
        schema_version=3, asset_index_schema_version=3,
        release_id=release_id, dvc_output_path=f"output/releases/{release_id}",
        producer_repository=producer, product_type="candidate-set", stage=stage,
        open_unknowns=["conversion"], derived_after_conversion=False,
        candidate_participant_count=1, selected_participant_count=1,
        candidate_session_count=1, selected_session_count=1,
        candidate_acquisition_count=1, selected_acquisition_count=1,
        candidate_visit_count=0, selected_visit_count=0,
        upstream_products=[{
            "release_id": "adni-mri-candidates-c1", "producer_repository": "datasets",
            "product_type": "candidate-set", "git_rev": "b" * 40,
            "dvc_hash": "c" * 32 + ".dir", "data_class": "public_sync",
        }],
    )
    release.pop("subject_count")
    release.pop("session_count")
    _write_json(release_path, release)
    inventory_path = release_dir / "inventory.json"
    inventory = json.loads(inventory_path.read_text())
    inventory["release_id"] = release_id
    _write_json(inventory_path, inventory)
    release["inventory_sha256"] = _sha256(inventory_path)
    _write_json(release_path, release)
    with pytest.raises(ContractError, match="canonical payload table"):
        validate_release(release_dir)


def test_v3_schema_gates_unsupported_downstream_candidate_stages() -> None:
    schema = json.loads((REPO_ROOT / "packages/datasets/src/flowline/datasets/contracts/data-product-release-v3.schema.json").read_text())
    gate = next(item for item in schema["allOf"] if item.get("if", {}).get("properties", {}).get("product_type", {}).get("const") == "candidate-set")
    assert gate["then"]["properties"]["stage"] == {"enum": ["acquisition", "preprocessing", "cohort"]}
