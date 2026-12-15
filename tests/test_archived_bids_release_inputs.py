from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from flowline.datasets.data_products.build_archived_bids_inputs import (
    build_archived_bids_inputs,
    verify_streaming_release_inputs,
)
from flowline.datasets.data_products.build_release import build_release
from flowline.datasets.data_products.validate_release import ContractError, validate_release


def _fixture_repository(tmp_path: Path) -> Path:
    root = tmp_path / "datasets"
    bids = root / "bids-compressed/example"
    bids.mkdir(parents=True)
    (bids / "dataset_description.json").write_text("{}\n", encoding="utf-8")
    (bids / "participants.tsv").write_text("participant_id\n", encoding="utf-8")
    (bids / "sub-001.tar.zst").write_bytes(b"first")
    (bids / "sub-002.tar.zst").write_bytes(b"second")
    clinical = root / "clinical/example/DXSUM.csv"
    clinical.parent.mkdir(parents=True)
    clinical.write_text("RID,DX\n1,CN\n", encoding="utf-8")
    schema = root / "contracts/data-product-acquisition-audit-v1.schema.json"
    schema.parent.mkdir(parents=True)
    schema.write_text(
        (
            Path(__file__).parents[1]
            / "packages/datasets/src/flowline/datasets/contracts/data-product-acquisition-audit-v1.schema.json"
        ).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    validator = root / "scripts/data_products/validate_acquisition_audit.py"
    validator.parent.mkdir(parents=True)
    validator.write_text(
        (
            Path(__file__).parents[1]
            / "packages/datasets/src/flowline/datasets/data_products/validate_acquisition_audit.py"
        ).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return root


def _valid_bids_report(root: Path) -> str:
    bids_tree = root / "workdir/conversion/bids"
    bids_tree.mkdir(parents=True, exist_ok=True)
    (bids_tree / "dataset_description.json").write_text("{}\n", encoding="utf-8")
    report = root / "workdir/validator/report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {"bids_dir": str(bids_tree.absolute()), "outcome": "valid", "valid": True}
        ),
        encoding="utf-8",
    )
    return report.relative_to(root).as_posix()


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _dvc_directory_md5(directory: Path) -> str:
    entries = [
        {"md5": _md5(path), "relpath": path.relative_to(directory).as_posix()}
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]
    return hashlib.md5(json.dumps(entries, sort_keys=True).encode()).hexdigest() + ".dir"


def _write_qc_table(
    root: Path,
    name: str = "example-scans.tsv",
    subjects: tuple[str, ...] = ("sub-001", "sub-002"),
) -> str:
    path = root / "workdir/qc" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "record_id\tsource_dataset\tsite\tsubject_id\tsession_id\tmodality\t"
        "sequence\tmembership\tstatus\texclusion_stage\treason\t"
        "release_asset_path\tqc_grade\tqc_grade_source\n"
    )
    rows = "".join(
        f"example/{sub}//t1\texample\t\t{sub}\t\tt1\tt1\tboth\t"
        f"included\t\t\tdata/bids/{sub}.tar.zst\t\t\n"
        for sub in subjects
    )
    path.write_text(header + rows, encoding="utf-8")
    return path.relative_to(root).as_posix()


def _write_acquisition_audit(root: Path) -> tuple[str, str]:
    report_relative = "output/audit/acquisition-audit.json"
    tsv_relative = "output/audit/acquisition-audit.tsv"
    report = root / report_relative
    tsv = root / tsv_relative
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "audit_type": "example-acquisition-v1",
                "source_dataset": "example",
                "outcome": "valid",
                "valid": True,
                "considered_count": 1,
                "passed_count": 1,
                "failed_count": 0,
                "site_counts": {"site-a": 1},
                "failure_counts": {},
                "global_errors": [],
            }
        ),
        encoding="utf-8",
    )
    tsv.write_text(
        "record_id\tsource_dataset\tsite\tsubject_id\tsession_id\tmodality\t"
        "audit_status\taudit_reason\n"
        "example/sub-001\texample\tsite-a\tsub-001\t\tt1\tpass\t\n",
        encoding="utf-8",
    )
    return report_relative, tsv_relative


def _add_acquisition_audit_to_chain(
    root: Path, chain: dict[str, str], *, report_relative: str, tsv_relative: str
) -> None:
    lock_path = root / chain["pipeline_lock"]
    lock = json.loads(lock_path.read_text())
    audit_report = root / report_relative
    audit_tsv = root / tsv_relative
    audit_stage = {
        "outs": [
            {"path": report_relative, "hash": "md5", "md5": _md5(audit_report)},
            {"path": tsv_relative, "hash": "md5", "md5": _md5(audit_tsv)},
        ]
    }
    lock["stages"]["audit-example"] = audit_stage
    compression = lock["stages"]["compress-example"]
    compression_deps = compression["deps"]
    compression_deps.extend(audit_stage["outs"])
    for relative in (
        "contracts/data-product-acquisition-audit-v1.schema.json",
        "scripts/data_products/validate_acquisition_audit.py",
    ):
        compression_deps.append(
            {"path": relative, "hash": "md5", "md5": _md5(root / relative)}
        )
    compression["cmd"] = (
        "python scripts/data_products/validate_acquisition_audit.py "
        f"--report {report_relative} --evidence-tsv {tsv_relative}"
    )
    lock_path.write_text(json.dumps(lock), encoding="utf-8")


def _chain_args(root: Path, report_relative: str) -> dict[str, str]:
    bids_tree = root / "workdir/conversion/bids"
    report = root / report_relative
    archive_dir = root / "bids-compressed/example"
    archived_report_relative = "workdir/validator/archive-report.json"
    archived_report = root / archived_report_relative
    archived_report.write_text(
        json.dumps(
            {
                "archives_dir": str(archive_dir.absolute()),
                "archive_count": 2,
                "total_archive_count": 2,
                "participant_count": 2,
                "full_archive_set": True,
                "outcome": "valid",
                "valid": True,
            }
        ),
        encoding="utf-8",
    )
    lock = root / "pipelines/example/dvc.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        json.dumps(
            {
                "schema": "2.0",
                "stages": {
                    "validate-example": {
                        "deps": [
                            {
                                "path": "workdir/conversion/bids",
                                "hash": "md5",
                                "md5": _dvc_directory_md5(bids_tree),
                            }
                        ],
                        "outs": [
                            {
                                "path": report_relative,
                                "hash": "md5",
                                "md5": _md5(report),
                            }
                        ],
                    },
                    "validate-archived-example": {
                        "deps": [
                            {
                                "path": "bids-compressed/example",
                                "hash": "md5",
                                "md5": _dvc_directory_md5(archive_dir),
                            }
                        ],
                        "outs": [
                            {
                                "path": archived_report_relative,
                                "hash": "md5",
                                "md5": _md5(archived_report),
                            }
                        ],
                    },
                    "compress-example": {
                        "deps": [
                            {
                                "path": "workdir/conversion/bids",
                                "hash": "md5",
                                "md5": _dvc_directory_md5(bids_tree),
                            },
                            {
                                "path": report_relative,
                                "hash": "md5",
                                "md5": _md5(report),
                            },
                        ],
                        "outs": [
                            {
                                "path": "bids-compressed/example",
                                "hash": "md5",
                                "md5": _dvc_directory_md5(archive_dir),
                            }
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "pipeline_lock": lock.relative_to(root).as_posix(),
        "validate_stage": "validate-example",
        "compress_stage": "compress-example",
        "archived_bids_validator_report": archived_report_relative,
        "archive_validate_stage": "validate-archived-example",
    }


def test_builds_inputs_and_release_from_real_repository_shape(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    inputs_dir = root / "products/example-pilot-r1"
    summary = build_archived_bids_inputs(
        repository_root=root,
        bids_dir="bids-compressed/example",
        release_id="example-bids-pilot-r1",
        dataset_id="example",
        modality="multimodal",
        method_git_rev="a" * 40,
        data_class="local_only",
        source_profiles=["fixture-v1"],
        clinical_files=["clinical/example/DXSUM.csv"],
        bids_validator_report=report,
        **_chain_args(root, report),
        output_dir=inputs_dir,
        subject_limit=1,
    )

    assert summary == {
        "subject_count": 1,
        "payload_file_count": 3,
        "clinical_file_count": 1,
        "metadata_file_count": 0,
        "qc_file_count": 4,
    }
    with (inputs_dir / "assets.tsv").open(encoding="utf-8", newline="") as file_obj:
        assets = list(csv.DictReader(file_obj, delimiter="\t"))
    assert assets[0]["asset_kind"] == "subject_archive"
    assert assets[0]["subject_id"] == "sub-001"
    assert assets[0]["session_id"] == ""

    output_dir = root / "output/releases/example-bids-pilot-r1"
    build_release(
        template_path=inputs_dir / "release-template.json",
        source_root=root,
        file_list_path=inputs_dir / "files.tsv",
        asset_index_path=inputs_dir / "assets.tsv",
        output_dir=output_dir,
        materialization="copy",
    )
    release = validate_release(output_dir)
    assert release["subject_count"] == 1
    assert release["data_class"] == "local_only"
    inventory = json.loads((output_dir / "inventory.json").read_text(encoding="utf-8"))
    assert any(item["role"] == "clinical" for item in inventory["files"])
    assert {
        item["path"] for item in inventory["files"] if item["role"] == "qc"
    } == {
        "metadata/qc/archive-session-inventory.json",
        "metadata/qc/bids-validation-evidence.json",
        "metadata/qc/bids-validator-report.json",
        "metadata/qc/live-bids-validator-report.json",
    }


def _streaming_fixture(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    args = _chain_args(root, report)
    qc = _write_qc_table(root)
    qc_path = root / qc
    lines = qc_path.read_text().splitlines()
    first = lines[1].replace("sub-001//t1", "sub-001/ses-V1/t1").replace("sub-001\t\tt1", "sub-001\tses-V1\tt1")
    second = first.replace("sub-001", "sub-002").replace("ses-V1", "ses-V2")
    qc_path.write_text('\n'.join([lines[0], first, second]) + '\n')
    (root / "bids-compressed/example/participants.tsv").write_text("participant_id\nsub-001\nsub-002\n")
    lock_path = root / args['pipeline_lock']
    lock = json.loads(lock_path.read_text())
    archive_entry = {"path": "bids-compressed/example", "hash": "md5", "md5": _dvc_directory_md5(root / "bids-compressed/example")}
    lock['stages'] = {
        'stream-example': {'outs': [archive_entry]},
        'inventory-example': {'deps': [archive_entry], 'outs': [{'path': qc, 'hash': 'md5', 'md5': _md5(qc_path)}]},
        'validate-archived-example': lock['stages']['validate-archived-example'],
    }
    archived_path = root / args['archived_bids_validator_report']
    archived = json.loads(archived_path.read_text())
    archived['archives'] = [{'archive': f'sub-{s}.tar.zst', 'valid': True, 'outcome': 'valid'} for s in ['001', '002']]
    archived_path.write_text(json.dumps(archived))
    validation = lock['stages']['validate-archived-example']
    validation['deps'] = [archive_entry]
    validation['outs'][0]['md5'] = _md5(archived_path)
    lock_path.write_text(json.dumps(lock))
    return root, {
        'repository_root': root, 'bids_dir': 'bids-compressed/example',
        'release_id': 'example-stream-r1', 'dataset_id': 'example', 'modality': 'multimodal',
        'method_git_rev': 'a' * 40, 'data_class': 'local_only', 'source_profiles': ['fixture-v1'],
        'clinical_files': [], 'pipeline_lock': args['pipeline_lock'], 'validate_stage': '',
        'compress_stage': 'stream-example', 'archive_validate_stage': 'validate-archived-example',
        'archived_bids_validator_report': args['archived_bids_validator_report'],
        'qc_files': [qc], 'streaming': True, 'inventory_stage': 'inventory-example',
        'output_dir': root / 'products/example-stream-r1',
    }


def test_streaming_release_binds_archives_and_preserves_visit_labels(tmp_path: Path) -> None:
    root, args = _streaming_fixture(tmp_path)
    build_archived_bids_inputs(**args)
    inputs = args['output_dir']
    evidence = json.loads((inputs / 'bids-validation-evidence.json').read_text())
    assert 'live_validator_report' not in evidence
    assert evidence['dvc_chain']['streaming_stage']['name'] == 'stream-example'
    sessions = json.loads((inputs / 'archive-session-inventory.json').read_text())
    assert [row['sessions'] for row in sessions['archives']] == [['ses-V1'], ['ses-V2']]
    output = root / 'output/releases/example-stream-r1'
    build_release(template_path=inputs / 'release-template.json', source_root=root,
                  file_list_path=inputs / 'files.tsv', asset_index_path=inputs / 'assets.tsv',
                  output_dir=output, materialization='copy')
    release = validate_release(output)
    assert release['subject_count'] == 2
    # Subject archives span visits; v1 counts only explicit asset-level labels.
    assert release['session_count'] == 0
    assert not release['push_allowed']
    verify_streaming_release_inputs(root, inputs)
    # Even --single-item publication must refuse a change after preparation.
    (root / 'bids-compressed/example/sub-001.tar.zst').write_bytes(b'changed after preparation')
    with pytest.raises(ContractError, match='current archive directory MD5'):
        verify_streaming_release_inputs(root, inputs)


def test_streaming_release_accepts_relocated_locked_report(tmp_path: Path) -> None:
    root, args = _streaming_fixture(tmp_path)
    report_path = root / args['archived_bids_validator_report']
    report = json.loads(report_path.read_text())
    report['archives_dir'] = '/original-host/datasets/bids-compressed/example'
    report_path.write_text(json.dumps(report))
    lock_path = root / args['pipeline_lock']
    lock = json.loads(lock_path.read_text())
    lock['stages']['validate-archived-example']['outs'][0]['md5'] = _md5(report_path)
    lock_path.write_text(json.dumps(lock))
    original_bytes = report_path.read_bytes()
    build_archived_bids_inputs(**args)
    verify_streaming_release_inputs(root, args['output_dir'])
    assert report_path.read_bytes() == original_bytes
    report['archives_dir'] = '/original-host/datasets/bids-compressed/wrong'
    report_path.write_text(json.dumps(report))
    with pytest.raises(ContractError):
        verify_streaming_release_inputs(root, args['output_dir'])


@pytest.mark.parametrize('mutation', ['archive_bytes', 'report_bytes', 'qc_bytes', 'report_subjects', 'participants'])
def test_streaming_release_refuses_unbound_evidence(tmp_path: Path, mutation: str) -> None:
    root, args = _streaming_fixture(tmp_path)
    if mutation == 'archive_bytes':
        (root / 'bids-compressed/example/sub-001.tar.zst').write_bytes(b'changed')
    elif mutation == 'qc_bytes':
        path = root / args['qc_files'][0]
        path.write_text(path.read_text().replace('ses-V1', 'ses-V3'))
    elif mutation == 'participants':
        (root / 'bids-compressed/example/participants.tsv').write_text('participant_id\nsub-001\nsub-001\n')
    else:
        path = root / args['archived_bids_validator_report']
        report = json.loads(path.read_text())
        if mutation == 'report_subjects':
            report['archives'][1]['archive'] = 'sub-001.tar.zst'
        else:
            report['participant_count'] = 1
        path.write_text(json.dumps(report))
        if mutation == 'report_subjects':
            lock_path = root / args['pipeline_lock']
            lock = json.loads(lock_path.read_text())
            lock['stages']['validate-archived-example']['outs'][0]['md5'] = _md5(path)
            lock_path.write_text(json.dumps(lock))
    with pytest.raises(ContractError):
        build_archived_bids_inputs(**args)
    assert not args['output_dir'].exists()


def test_refuses_linked_bids_source(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    linked = root / "bids-compressed/linked"
    linked.symlink_to("example", target_is_directory=True)

    with pytest.raises(ContractError, match="missing or linked"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/linked",
            release_id="example-bids-pilot-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **_chain_args(root, report),
            output_dir=root / "products/example-bids-pilot-r1",
        )


def test_acquisition_audit_is_validated_lock_bound_and_added_to_policy(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    chain = _chain_args(root, report)
    _add_acquisition_audit_to_chain(
        root, chain, report_relative=audit_report, tsv_relative=audit_tsv
    )
    inputs_dir = root / "products/example-audit-r1"

    summary = build_archived_bids_inputs(
        repository_root=root,
        bids_dir="bids-compressed/example",
        release_id="example-audit-r1",
        dataset_id="example",
        modality="t1",
        method_git_rev="a" * 40,
        data_class="local_only",
        source_profiles=["fixture-v1"],
        clinical_files=[],
        bids_validator_report=report,
        **chain,
        output_dir=inputs_dir,
        acquisition_audit_report=audit_report,
        acquisition_audit_tsv=audit_tsv,
        acquisition_audit_stage="audit-example",
    )

    assert summary["qc_file_count"] == 6
    with (inputs_dir / "files.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert {
        row["path"] for row in rows if row["role"] == "qc"
    } == {
        "metadata/qc/archive-session-inventory.json",
        "metadata/qc/bids-validation-evidence.json",
        "metadata/qc/bids-validator-report.json",
        "metadata/qc/live-bids-validator-report.json",
        "metadata/qc/acquisition-audit.json",
        "metadata/qc/acquisition-audit.tsv",
    }
    template = json.loads((inputs_dir / "release-template.json").read_text(encoding="utf-8"))
    assert {
        "metadata/qc/acquisition-audit.json",
        "metadata/qc/acquisition-audit.tsv",
    } <= set(template["qc_policy"]["evidence"])
    assert template["qc_policy"]["policy_id"] == (
        "bids-structural-and-acquisition-audit-bound-v1"
    )
    evidence = json.loads((inputs_dir / "bids-validation-evidence.json").read_text())
    assert evidence["dvc_chain"]["acquisition_audit_stage"] == {
        "audit_stage": "audit-example",
        "controls": {
            "schema": {
                "md5": _md5(
                    root / "contracts/data-product-acquisition-audit-v1.schema.json"
                ),
                "path": "contracts/data-product-acquisition-audit-v1.schema.json",
            },
            "validator": {
                "md5": _md5(
                    root / "scripts/data_products/validate_acquisition_audit.py"
                ),
                "path": "scripts/data_products/validate_acquisition_audit.py",
            },
        },
        "report": {"md5": _md5(root / audit_report), "path": audit_report},
        "tsv": {"md5": _md5(root / audit_tsv), "path": audit_tsv},
    }


def test_acquisition_audit_rejects_malformed_report(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    (root / audit_report).write_text('{"valid": false}', encoding="utf-8")
    chain = _chain_args(root, report)
    _add_acquisition_audit_to_chain(
        root, chain, report_relative=audit_report, tsv_relative=audit_tsv
    )

    with pytest.raises(ContractError, match="acquisition audit evidence is invalid"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-audit-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-audit-r1",
            acquisition_audit_report=audit_report,
            acquisition_audit_tsv=audit_tsv,
            acquisition_audit_stage="audit-example",
        )


def test_acquisition_audit_rejects_stale_output(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    chain = _chain_args(root, report)
    _add_acquisition_audit_to_chain(
        root, chain, report_relative=audit_report, tsv_relative=audit_tsv
    )
    (root / audit_tsv).write_text(
        (root / audit_tsv).read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )

    with pytest.raises(ContractError, match="does not match the producing stage lock"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-audit-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-audit-r1",
            acquisition_audit_report=audit_report,
            acquisition_audit_tsv=audit_tsv,
            acquisition_audit_stage="audit-example",
        )


def test_acquisition_audit_rejects_unlocked_output(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    chain = _chain_args(root, report)
    _add_acquisition_audit_to_chain(
        root, chain, report_relative=audit_report, tsv_relative=audit_tsv
    )
    lock_path = root / chain["pipeline_lock"]
    lock = json.loads(lock_path.read_text())
    lock["stages"]["audit-example"]["outs"] = [
        lock["stages"]["audit-example"]["outs"][0]
    ]
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    with pytest.raises(ContractError, match="must contain exactly one entry"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-audit-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-audit-r1",
            acquisition_audit_report=audit_report,
            acquisition_audit_tsv=audit_tsv,
            acquisition_audit_stage="audit-example",
        )


def test_acquisition_audit_rejects_mismatched_compression_dependency(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    chain = _chain_args(root, report)
    _add_acquisition_audit_to_chain(
        root, chain, report_relative=audit_report, tsv_relative=audit_tsv
    )
    lock_path = root / chain["pipeline_lock"]
    lock = json.loads(lock_path.read_text())
    compression_tsv = next(
        dependency
        for dependency in lock["stages"]["compress-example"]["deps"]
        if dependency["path"] == audit_tsv
    )
    compression_tsv["md5"] = "0" * 32
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    with pytest.raises(ContractError, match="lock and compression dependency disagree"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-audit-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-audit-r1",
            acquisition_audit_report=audit_report,
            acquisition_audit_tsv=audit_tsv,
            acquisition_audit_stage="audit-example",
        )


def test_acquisition_audit_rejects_wrong_release_dataset(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    report_payload = json.loads((root / audit_report).read_text())
    report_payload["source_dataset"] = "other"
    (root / audit_report).write_text(json.dumps(report_payload), encoding="utf-8")
    (root / audit_tsv).write_text(
        (root / audit_tsv).read_text(encoding="utf-8").replace(
            "\texample\t", "\tother\t"
        ),
        encoding="utf-8",
    )
    chain = _chain_args(root, report)
    _add_acquisition_audit_to_chain(
        root, chain, report_relative=audit_report, tsv_relative=audit_tsv
    )

    with pytest.raises(ContractError, match="does not match the release dataset"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-audit-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-audit-r1",
            acquisition_audit_report=audit_report,
            acquisition_audit_tsv=audit_tsv,
            acquisition_audit_stage="audit-example",
        )


def test_acquisition_audit_rejects_unlocked_validator(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    chain = _chain_args(root, report)
    _add_acquisition_audit_to_chain(
        root, chain, report_relative=audit_report, tsv_relative=audit_tsv
    )
    lock_path = root / chain["pipeline_lock"]
    lock = json.loads(lock_path.read_text())
    lock["stages"]["compress-example"]["deps"] = [
        dependency
        for dependency in lock["stages"]["compress-example"]["deps"]
        if dependency["path"] != "scripts/data_products/validate_acquisition_audit.py"
    ]
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    with pytest.raises(ContractError, match="must contain exactly one entry"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-audit-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-audit-r1",
            acquisition_audit_report=audit_report,
            acquisition_audit_tsv=audit_tsv,
            acquisition_audit_stage="audit-example",
        )


def test_acquisition_audit_rejects_compression_without_gate(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    chain = _chain_args(root, report)
    _add_acquisition_audit_to_chain(
        root, chain, report_relative=audit_report, tsv_relative=audit_tsv
    )
    lock_path = root / chain["pipeline_lock"]
    lock = json.loads(lock_path.read_text())
    lock["stages"]["compress-example"]["cmd"] = "echo not-a-gate"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    with pytest.raises(ContractError, match="does not execute the locked"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-audit-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-audit-r1",
            acquisition_audit_report=audit_report,
            acquisition_audit_tsv=audit_tsv,
            acquisition_audit_stage="audit-example",
        )


def test_acquisition_audit_works_in_packaged_wheel_mode_without_repo_contracts_or_scripts(
    tmp_path: Path,
) -> None:
    import shutil

    root = _fixture_repository(tmp_path)
    shutil.rmtree(root / "contracts")
    shutil.rmtree(root / "scripts")
    env_pin = root / "params/pixi-lock/default-linux-64.json"
    env_pin.parent.mkdir(parents=True, exist_ok=True)
    env_pin.write_text('{"packages": []}\n', encoding="utf-8")

    report = _valid_bids_report(root)
    audit_report, audit_tsv = _write_acquisition_audit(root)
    chain = _chain_args(root, report)
    lock_path = root / chain["pipeline_lock"]
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    audit_stage = {
        "outs": [
            {"path": audit_report, "hash": "md5", "md5": _md5(root / audit_report)},
            {"path": audit_tsv, "hash": "md5", "md5": _md5(root / audit_tsv)},
        ]
    }
    lock["stages"]["audit-example"] = audit_stage
    compression = lock["stages"]["compress-example"]
    compression["deps"].extend(audit_stage["outs"])
    compression["deps"].append(
        {"path": "params/pixi-lock/default-linux-64.json", "hash": "md5", "md5": _md5(env_pin)}
    )
    compression["cmd"] = (
        "python -m flowline.datasets.data_products.validate_acquisition_audit "
        f"--report {audit_report} --evidence-tsv {audit_tsv}"
    )
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    inputs_dir = root / "products/example-audit-packaged-r1"
    summary = build_archived_bids_inputs(
        repository_root=root,
        bids_dir="bids-compressed/example",
        release_id="example-audit-packaged-r1",
        dataset_id="example",
        modality="t1",
        method_git_rev="a" * 40,
        data_class="local_only",
        source_profiles=["fixture-v1"],
        clinical_files=[],
        bids_validator_report=report,
        **chain,
        output_dir=inputs_dir,
        acquisition_audit_report=audit_report,
        acquisition_audit_tsv=audit_tsv,
        acquisition_audit_stage="audit-example",
    )
    assert summary["qc_file_count"] == 6
    evidence = json.loads((inputs_dir / "bids-validation-evidence.json").read_text(encoding="utf-8"))
    controls = evidence["dvc_chain"]["acquisition_audit_stage"]["controls"]
    assert controls["environment_lock"]["path"] == "params/pixi-lock/default-linux-64.json"
    assert controls["schema"]["path"].startswith("bundled:")
    assert controls["validator"]["path"] == "module:flowline.datasets.data_products.validate_acquisition_audit"

    # Tampering with the environment lock must fail validation.
    env_pin.write_text('{"packages": ["changed"]}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="current environment lock does not match"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-audit-packaged-r2",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-audit-packaged-r2",
            acquisition_audit_report=audit_report,
            acquisition_audit_tsv=audit_tsv,
            acquisition_audit_stage="audit-example",
        )


def test_external_qc_file_is_validated_inventoried_and_added_to_policy(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    qc_source = _write_qc_table(root)
    inputs_dir = root / "products/example-r1"

    summary = build_archived_bids_inputs(
        repository_root=root,
        bids_dir="bids-compressed/example",
        release_id="example-r1",
        dataset_id="example",
        modality="t1",
        method_git_rev="a" * 40,
        data_class="local_only",
        source_profiles=["fixture-v1"],
        clinical_files=[],
        bids_validator_report=report,
        **_chain_args(root, report),
        output_dir=inputs_dir,
        qc_files=[qc_source],
    )

    assert summary["qc_file_count"] == 5
    with (inputs_dir / "files.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert {
        row["path"] for row in rows if row["role"] == "qc"
    } == {
        "metadata/qc/archive-session-inventory.json",
        "metadata/qc/bids-validation-evidence.json",
        "metadata/qc/bids-validator-report.json",
        "metadata/qc/live-bids-validator-report.json",
        "metadata/qc/example-scans.tsv",
    }
    template = json.loads((inputs_dir / "release-template.json").read_text(encoding="utf-8"))
    assert "metadata/qc/example-scans.tsv" in template["qc_policy"]["evidence"]


def test_external_qc_included_asset_must_survive_subject_limit(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    qc_source = _write_qc_table(root, name="subject-two.tsv", subjects=("sub-002",))
    with pytest.raises(ContractError, match="outside this release"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-subset-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **_chain_args(root, report),
            output_dir=root / "products/example-subset-r1",
            subject_limit=1,
            qc_files=[qc_source],
        )


def test_external_qc_rejects_unapproved_archive_in_bids_dir(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    qc_source = _write_qc_table(root, subjects=("sub-001",))
    with pytest.raises(ContractError, match="unapproved or excluded archive present"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **_chain_args(root, report),
            output_dir=root / "products/example-r1",
            qc_files=[qc_source],
        )


def test_external_qc_file_must_pass_the_common_contract(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    qc_source = root / "workdir/qc/invalid.tsv"
    qc_source.parent.mkdir(parents=True)
    qc_source.write_text("record_id\nnot-a-table\n", encoding="utf-8")

    with pytest.raises(ContractError, match="invalid QC table"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **_chain_args(root, report),
            output_dir=root / "products/example-r1",
            qc_files=[qc_source.relative_to(root).as_posix()],
        )


def test_qc_destination_must_remain_under_reserved_namespace(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    qc_source = _write_qc_table(root)

    with pytest.raises(ContractError, match="metadata/qc"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-r1",
            dataset_id="example",
            modality="t1",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **_chain_args(root, report),
            output_dir=root / "products/example-r1",
            qc_files=[f"{qc_source}=metadata/validation/example.tsv"],
        )


def test_session_id_flows_into_assets_and_counts(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    inputs_dir = root / "products/example-r1"
    summary = build_archived_bids_inputs(
        repository_root=root,
        bids_dir="bids-compressed/example",
        release_id="example-r1",
        dataset_id="example",
        modality="multimodal",
        method_git_rev="a" * 40,
        data_class="local_only",
        source_profiles=["fixture-v1"],
        clinical_files=[],
        bids_validator_report=report,
        **_chain_args(root, report),
        output_dir=inputs_dir,
        subject_limit=2,
        session_id="ses-M000",
    )
    with (inputs_dir / "assets.tsv").open(encoding="utf-8", newline="") as file_obj:
        assets = list(csv.DictReader(file_obj, delimiter="\t"))
    assert [row["session_id"] for row in assets] == ["ses-M000", "ses-M000"]
    assert summary["subject_count"] == 2
    session_inventory = json.loads((inputs_dir / "archive-session-inventory.json").read_text())
    assert session_inventory["session_assignment"] == {
        "source": "caller_declared_uniform_label",
        "value": "ses-M000",
    }
    assert session_inventory["longitudinal_coverage"] == "not_established_from_subject_archives"

    output_dir = root / "output/releases/example-r1"
    build_release(
        template_path=inputs_dir / "release-template.json",
        source_root=root,
        file_list_path=inputs_dir / "files.tsv",
        asset_index_path=inputs_dir / "assets.tsv",
        output_dir=output_dir,
        materialization="copy",
    )
    release = validate_release(output_dir)
    assert release["session_count"] == 2  # populated session ids, not zero


def test_bids_validation_evidence_binds_valid_report_archives_and_method(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    inputs_dir = root / "products/example-r1"

    summary = build_archived_bids_inputs(
        repository_root=root,
        bids_dir="bids-compressed/example",
        release_id="example-r1",
        dataset_id="example",
        modality="pet",
        method_git_rev="a" * 40,
        data_class="local_only",
        source_profiles=["fixture-v1"],
        clinical_files=[],
        bids_validator_report=report,
        **_chain_args(root, report),
        output_dir=inputs_dir,
    )
    assert summary["metadata_file_count"] == 0
    with (inputs_dir / "files.tsv").open(encoding="utf-8", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj, delimiter="\t"))
    qc_rows = [row for row in rows if row["role"] == "qc"]
    assert {row["path"] for row in qc_rows} == {
        "metadata/qc/archive-session-inventory.json",
        "metadata/qc/bids-validation-evidence.json",
        "metadata/qc/bids-validator-report.json",
        "metadata/qc/live-bids-validator-report.json",
    }
    evidence = json.loads((inputs_dir / "bids-validation-evidence.json").read_text())
    assert evidence["validation_scope"] == "bids_structural"
    assert evidence["validator_report"]["path"] == "metadata/qc/bids-validator-report.json"
    assert evidence["validator_report"]["valid"] is True
    assert evidence["method_git_rev"] == "a" * 40
    assert evidence["dvc_chain"] == {
        "compression_stage": {
            "archive_output": {
                "md5": _dvc_directory_md5(root / "bids-compressed/example"),
                "path": "bids-compressed/example",
            },
            "bids_tree": {
                "md5": _dvc_directory_md5(root / "workdir/conversion/bids"),
                "path": "workdir/conversion/bids",
            },
            "name": "compress-example",
            "report_dependency": {
                "md5": _md5(root / report),
                "path": report,
            },
        },
        "lock": {
            "path": "pipelines/example/dvc.lock",
            "sha256": hashlib.sha256((root / "pipelines/example/dvc.lock").read_bytes()).hexdigest(),
        },
        "validation_stage": {
            "bids_tree": {
                "md5": _dvc_directory_md5(root / "workdir/conversion/bids"),
                "path": "workdir/conversion/bids",
            },
            "name": "validate-example",
            "report_output": {"md5": _md5(root / report), "path": report},
        },
        "archived_validation_stage": {
            "archive_set": {
                "md5": _dvc_directory_md5(root / "bids-compressed/example"),
                "path": "bids-compressed/example",
            },
            "name": "validate-archived-example",
            "report_output": {
                "md5": _md5(root / "workdir/validator/archive-report.json"),
                "path": "workdir/validator/archive-report.json",
            },
        },
    }
    assert [entry["archive_path"] for entry in evidence["archive_set"]] == [
        "data/bids/sub-001.tar.zst",
        "data/bids/sub-002.tar.zst",
    ]
    assert [entry["sha256"] for entry in evidence["archive_set"]] == [
        hashlib.sha256(b"first").hexdigest(),
        hashlib.sha256(b"second").hexdigest(),
    ]
    session_inventory = json.loads((inputs_dir / "archive-session-inventory.json").read_text())
    assert session_inventory["longitudinal_coverage"] == "not_established_from_subject_archives"
    assert all(entry["session_id"] == "" for entry in session_inventory["archives"])

    output_dir = root / "output/releases/example-r1"
    build_release(
        template_path=inputs_dir / "release-template.json",
        source_root=root,
        file_list_path=inputs_dir / "files.tsv",
        asset_index_path=inputs_dir / "assets.tsv",
        output_dir=output_dir,
        materialization="copy",
    )
    release = validate_release(output_dir)
    assert release["session_count"] == 0  # no --session-id here: still blank
    assert release["qc_policy"]["decision"] == "applied"


def test_metadata_file_rejects_bad_sources_and_destinations(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)

    counter = [0]

    def _build(metadata_files: list[str]) -> None:
        counter[0] += 1
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-r1",
            dataset_id="example",
            modality="pet",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **_chain_args(root, report),
            output_dir=root / f"products/example-r{counter[0]}",
            metadata_files=metadata_files,
        )

    with pytest.raises(ContractError, match="metadata source is missing"):
        _build(["workdir/missing/report.json=metadata/validation/report.json"])
    with pytest.raises(ContractError, match="must be SOURCE=DEST"):
        _build(["workdir/validator/report.json"])
    with pytest.raises(ContractError, match="must live under metadata/"):
        _build(["workdir/validator/report.json=data/report.json"])
    with pytest.raises(ContractError, match="reserved for generated QC evidence"):
        _build(["workdir/validator/report.json=metadata/qc/another-report.json"])
    with pytest.raises(ContractError, match="repository-relative path|must live under metadata/"):
        _build(["workdir/validator/report.json=../escape/report.json"])
    _build(["workdir/validator/report.json=metadata/validation/report.json"])
    with pytest.raises(ContractError, match="duplicate metadata destination"):
        _build(
            [
                "workdir/validator/report.json=metadata/validation/report.json",
                "workdir/validator/report.json=metadata/validation/report.json",
            ]
        )


def test_rejects_archive_directory_that_drifted_from_the_compression_lock(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    chain = _chain_args(root, report)
    (root / "bids-compressed/example/sub-002.tar.zst").write_bytes(b"different")

    with pytest.raises(ContractError, match="archive directory MD5"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-r1",
            dataset_id="example",
            modality="pet",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-r1",
        )


def test_rejects_report_dependency_that_disagrees_between_locked_stages(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    chain = _chain_args(root, report)
    lock_path = root / chain["pipeline_lock"]
    lock = json.loads(lock_path.read_text())
    lock["stages"]["compress-example"]["deps"][1]["md5"] = "0" * 32
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    with pytest.raises(ContractError, match="disagree on the report MD5"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-r1",
            dataset_id="example",
            modality="pet",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-r1",
        )

def test_rejects_report_for_a_different_bids_tree_even_when_its_md5_is_locked(
    tmp_path: Path,
) -> None:
    root = _fixture_repository(tmp_path)
    report = _valid_bids_report(root)
    report_path = root / report
    payload = json.loads(report_path.read_text())
    payload["bids_dir"] = str((root / "workdir/other/bids").absolute())
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    chain = _chain_args(root, report)

    with pytest.raises(ContractError, match="bids_dir does not lexically match"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-r1",
            dataset_id="example",
            modality="pet",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report,
            **chain,
            output_dir=root / "products/example-r1",
        )


@pytest.mark.parametrize(
    "report", [{"outcome": "invalid_dataset", "valid": False}, {"outcome": "valid", "valid": False}],
)
def test_rejects_bids_report_without_a_valid_verdict(tmp_path: Path, report: dict[str, object]) -> None:
    root = _fixture_repository(tmp_path)
    bids_tree = root / "workdir/conversion/bids"
    bids_tree.mkdir(parents=True)
    (bids_tree / "dataset_description.json").write_text("{}\n", encoding="utf-8")
    path = root / "workdir/validator/report.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"bids_dir": str(bids_tree.absolute()), **report}), encoding="utf-8"
    )
    report_relative = path.relative_to(root).as_posix()

    with pytest.raises(ContractError, match="must declare outcome='valid' and valid=true"):
        build_archived_bids_inputs(
            repository_root=root,
            bids_dir="bids-compressed/example",
            release_id="example-r1",
            dataset_id="example",
            modality="pet",
            method_git_rev="a" * 40,
            data_class="local_only",
            source_profiles=["fixture-v1"],
            clinical_files=[],
            bids_validator_report=report_relative,
            **_chain_args(root, report_relative),
            output_dir=root / "products/example-r1",
        )


def _declared_gap_report(root: Path, sub_code: str) -> str:
    bids_tree = root / "workdir/conversion/bids"
    pet = bids_tree / "sub-001/ses-M000/pet"
    pet.mkdir(parents=True, exist_ok=True)
    (pet / "sub-001_ses-M000_trc-18FFDG_pet.json").write_text(
        json.dumps({"ReconMetadataComplete": False, "ReconMetadataMissing": ["ReconFilterType"]}),
        encoding="utf-8",
    )
    issue = {
        "severity": "error",
        "code": "SIDECAR_KEY_REQUIRED",
        "subCode": sub_code,
        "location": "/sub-001/ses-M000/pet/sub-001_ses-M000_trc-18FFDG_pet.nii.gz",
    }
    report = root / "workdir/validator/report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                "bids_dir": str(bids_tree.absolute()),
                "outcome": "invalid_dataset",
                "valid": False,
                "report": {"issues": {"issues": [issue]}},
            }
        ),
        encoding="utf-8",
    )
    return report.relative_to(root).as_posix()


def test_live_report_with_declared_gaps_needs_explicit_opt_in(tmp_path: Path) -> None:
    from flowline.datasets.data_products.build_archived_bids_inputs import _validated_bids_report

    root = _fixture_repository(tmp_path)
    relative = _declared_gap_report(root, "ReconFilterType")
    with pytest.raises(ContractError, match="must declare outcome='valid'"):
        _validated_bids_report(root, relative)
    _, report = _validated_bids_report(root, relative, allow_declared_gaps=True)
    assert report["outcome"] == "invalid_dataset"


def test_live_report_with_undeclared_gap_is_rejected_even_with_opt_in(tmp_path: Path) -> None:
    from flowline.datasets.data_products.build_archived_bids_inputs import _validated_bids_report

    root = _fixture_repository(tmp_path)
    relative = _declared_gap_report(root, "ReconFilterSize")
    with pytest.raises(ContractError, match="must declare outcome='valid'"):
        _validated_bids_report(root, relative, allow_declared_gaps=True)


def _with_reconciliation(root: Path, args: dict[str, object], owner: str) -> str:
    """Add a counts file as a locked output of ``owner`` and ship it as metadata."""
    relative = 'workdir/example.reconciliation.json'
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"subjects_copied": 2}\n')
    lock_path = root / args['pipeline_lock']
    lock = json.loads(lock_path.read_text())
    lock['stages'][owner].setdefault('outs', []).append({'path': relative, 'hash': 'md5', 'md5': _md5(path)})
    lock_path.write_text(json.dumps(lock))
    args['metadata_files'] = [f'{relative}=metadata/provenance/reconciliation.json']
    return relative


def test_streaming_release_ships_stream_stage_evidence(tmp_path: Path) -> None:
    root, args = _streaming_fixture(tmp_path)
    relative = _with_reconciliation(root, args, 'stream-example')
    build_archived_bids_inputs(**args)
    inputs = args['output_dir']
    outputs = json.loads((inputs / 'bids-validation-evidence.json').read_text())['dvc_chain']['inventory_stage']['outputs']
    assert {'path': relative, 'md5': _md5(root / relative), 'stage': 'stream-example'} in outputs
    assert 'metadata/provenance/reconciliation.json' in (inputs / 'files.tsv').read_text()
    verify_streaming_release_inputs(root, inputs)
    (root / relative).write_text('{"subjects_copied": 3}\n')
    with pytest.raises(ContractError, match='does not match the pipeline lock'):
        verify_streaming_release_inputs(root, inputs)


@pytest.mark.parametrize(('destination', 'message'), [
    ('metadata/provenance/reconciliation.json', 'unverified evidence'),
    ('data/bids/sub-001.tar.zst', 'outside the locked archive set'),
])
def test_streaming_release_refuses_a_redirected_file_list_row(
    tmp_path: Path, destination: str, message: str
) -> None:
    root, args = _streaming_fixture(tmp_path)
    _with_reconciliation(root, args, 'stream-example')
    build_archived_bids_inputs(**args)
    inputs = args['output_dir']
    verify_streaming_release_inputs(root, inputs)
    # The locked sources stay intact; only the list that publication reads changes.
    (root / 'workdir/other.json').write_text('{}\n')
    files = inputs / 'files.tsv'
    rows = files.read_text().splitlines()
    files.write_text('\n'.join(
        f'workdir/other.json\t{destination}\t{row.split(chr(9))[2]}' if row.split('\t')[1] == destination else row
        for row in rows
    ) + '\n')
    with pytest.raises(ContractError, match=message):
        verify_streaming_release_inputs(root, inputs)


def test_streaming_release_refuses_unlocked_metadata(tmp_path: Path) -> None:
    root, args = _streaming_fixture(tmp_path)
    (root / 'notes.md').write_text('procedure\n')
    args['metadata_files'] = ['notes.md=metadata/release-notes.md']
    with pytest.raises(ContractError, match='locked output of exactly one'):
        build_archived_bids_inputs(**args)
