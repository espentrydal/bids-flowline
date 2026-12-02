"""Visible, noninteractive release-copy preflight and reflink staging.

This operational wrapper preserves the versioned release builder unchanged.
"""

from __future__ import annotations

import argparse
import csv
import errno
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from flowline.datasets.data_products.build_release import (
    _read_file_list,
    _reject_symlink_components,
    build_release,
)
from flowline.datasets.data_products.validate_release import ContractError

CAPABILITY_ERRORS = {errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL, errno.ENOSYS}


def _reflink(source: Path, target: Path) -> None:
    """Clone only: never fall back to a byte copy or a hard link."""
    if not sys.platform.startswith("linux"):
        raise OSError(errno.ENOTSUP, "Linux FICLONE is required")
    import fcntl

    for attempt in range(16):
        created = False
        try:
            with source.open("rb") as src:
                with target.open("xb") as dst:
                    created = True
                    try:
                        fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())
                    except OSError as error:
                        if error.errno == errno.EAGAIN:
                            # A freshly written or cloned ZFS source may not
                            # yet have cloneable on-disk blocks. Flush only
                            # this file; never sync the whole pool or copy it.
                            os.fsync(src.fileno())
                        raise
            if target.stat().st_nlink != 1 or target.stat().st_size != source.stat().st_size:
                raise ContractError("clone is not an independent complete file")
            return
        except OSError as error:
            if created:
                target.unlink(missing_ok=True)
            if error.errno != errno.EAGAIN:
                raise
            if attempt == 15:
                raise OSError(errno.EAGAIN, f"clone still temporarily unavailable after 16 attempts: {source} -> {target}") from error
            print(f"Clone temporarily unavailable; source flushed; retry {attempt + 1}/15: {source} -> {target}", file=sys.stderr, flush=True)
            time.sleep(1)


def _clone_failure(error: OSError, boundary: str) -> ContractError:
    if error.errno == errno.EAGAIN:
        advice = "Transient clone retries exhausted. Wait for storage to settle and rerun repro-safe; this does not establish an unsupported clone boundary."
    elif error.errno in CAPABILITY_ERRORS:
        advice = "Place the source, release and cache on compatible storage or explicitly permit and budget full copies."
    else:
        advice = "Repair the storage/I/O failure before retrying; copy permission does not bypass it."
    return ContractError(f"STOPPED before materialization: {boundary} cloning failed: {error}. {advice}")


def _policy(template: dict, policy_path: Path) -> tuple[bool, int, bool]:
    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    required_keys = {"schema_version", "allow_full_copy", "reserve_bytes"}
    allowed_keys = required_keys | {"allow_full_copy_dataset_prefixes"}
    if not isinstance(policy, dict) or not required_keys <= set(policy) or not set(policy) <= allowed_keys:
        raise ContractError("materialization policy requires schema_version, allow_full_copy and reserve_bytes")
    if type(policy['schema_version']) is not int or policy["schema_version"] != 1 or type(policy["allow_full_copy"]) is not bool:
        raise ContractError("invalid materialization policy version or allow_full_copy boolean")
    reserve = policy["reserve_bytes"]
    if type(reserve) is not int or reserve < 0:
        raise ContractError("reserve_bytes must be a nonnegative integer")
    datasets = template.get("dataset_ids", [])
    if not isinstance(datasets, list) or not all(isinstance(value, str) for value in datasets):
        raise ContractError("template dataset_ids must be a string list")
    prefixes = policy.get("allow_full_copy_dataset_prefixes") or []
    if not isinstance(prefixes, list) or not all(isinstance(p, str) and p for p in prefixes):
        raise ContractError("allow_full_copy_dataset_prefixes must be a list of non-empty strings")
    # Mixed products take the stricter rule. An unknown dataset is strict.
    prefix_exempt = bool(datasets) and bool(prefixes) and all(
        any(value == p or value.startswith(f"{p}-") for p in prefixes) for value in datasets
    )
    return not (prefix_exempt or policy["allow_full_copy"]), reserve, policy["allow_full_copy"]


GUARD_ENV = 'FLOWLINE_RELEASE_DVC_POLICY'


def _cache_directory(repository_root: Path) -> Path | None:
    """Read the cache location without changing persistent link configuration."""
    if not (repository_root / '.dvc').is_dir():
        return None
    result = subprocess.run(
        ['pixi', 'run', 'dvc', 'cache', 'dir'], cwd=repository_root,
        capture_output=True, text=True, check=True,
    )
    cache = Path(result.stdout.strip())
    if not result.stdout.strip() or not cache.is_absolute():
        raise ContractError('DVC cache dir did not return an absolute path')
    _reject_symlink_components(cache, 'DVC cache')
    cache.mkdir(parents=True, exist_ok=True)
    print(f'DVC cache clone destination: {cache}', file=sys.stderr, flush=True)
    return cache


def _allocation_domain(path: Path) -> tuple:
    """ZFS datasets can have distinct devices but compete for one pool."""
    result = subprocess.run(
        ['findmnt', '--noheadings', '--output', 'FSTYPE,SOURCE', '--target', str(path)],
        capture_output=True, text=True, check=True,
    )
    fields = result.stdout.strip().split()
    if len(fields) != 2:
        raise ContractError(f'cannot identify allocation domain: {path}')
    if fields[0] == 'zfs':
        return ('zfs-pool', fields[1].split('/')[0])
    return ('device', path.stat().st_dev)


def _check_budgets(budgets: list[tuple[Path, int]], reserve: int) -> None:
    grouped = {}
    for path, allocation in budgets:
        free = shutil.disk_usage(path).free
        print(f'Allocation budget: {path}: {allocation:,} new bytes; {free:,} available', file=sys.stderr, flush=True)
        if free < allocation + reserve:
            raise ContractError(f'STOPPED: anticipated additional allocation {allocation:,} bytes plus reserve exceeds free space {free:,}: {path}')
        domain = _allocation_domain(path)
        total, minimum_free = grouped.get(domain, (0, free))
        grouped[domain] = (total + allocation, min(minimum_free, free))
    for domain, (total, free) in grouped.items():
        if free < total + reserve:
            raise ContractError(f'STOPPED: combined release/cache allocation {total:,} bytes plus reserve exceeds shared capacity {free:,}: {domain}')


def preflight(*, template_path: Path, source_root: Path, file_list_path: Path,
              output_dir: Path, policy_path: Path, marker: Path | None = None) -> dict:
    """Check every source filesystem pairing before any payload is copied."""
    template = json.loads(template_path.read_text(encoding="utf-8"))
    required, reserve, override = _policy(template, policy_path)
    source_root, output_dir = source_root.absolute(), output_dir.absolute()
    rows = _read_file_list(file_list_path)
    print("\n=== RELEASE STORAGE PREFLIGHT ===", file=sys.stderr, flush=True)
    print(f"Release: {template['release_id']}", file=sys.stderr, flush=True)
    print(f"Policy: {'REQUIRE REFLINK' if required else 'PREFER REFLINK; FULL COPY PERMITTED'}", file=sys.stderr, flush=True)
    print(f"Tracked override allow_full_copy: {override}", file=sys.stderr, flush=True)
    cache_dir = _cache_directory(source_root)
    if marker and cache_dir:
        mode = os.environ.get(GUARD_ENV)
        if mode not in ({'reflink'} if required else {'reflink', 'copy-permitted'}):
            raise ContractError('run named release stages with pixi run repro-safe; plain DVC does not enforce cache allocation policy')
    _reject_symlink_components(source_root, "source root")
    _reject_symlink_components(output_dir, "release output")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    sources = []
    for row in rows:
        source = source_root / row["source_path"]
        _reject_symlink_components(source, "release source")
        if not source.is_file():
            # Generated metadata can be absent at the pipeline's initial check.
            if row["role"] != "data":
                continue
            raise ContractError(f"required release payload missing: {source}")
        sources.append((source, row["role"]))
    payload_bytes = sum(path.stat().st_size for path, role in sources if role == "data")
    total_bytes = sum(path.stat().st_size for path, _ in sources)
    free = shutil.disk_usage(output_dir.parent).free
    print(f"Payload: {payload_bytes:,} bytes; available: {free:,}; required reserve: {reserve:,}", file=sys.stderr, flush=True)
    # Sources on different mounts can have different cloning support. Probe
    # each source directory (also catches distinct ZFS recordsize settings).
    groups: dict[Path, list[Path]] = {}
    for path, role in sources:
        if role == "data" and path.stat().st_size:
            groups.setdefault(path.parent, []).append(path)
    fallback_bytes = total_bytes - payload_bytes
    cache_sources = []
    with tempfile.TemporaryDirectory(prefix=".reflink-preflight-", dir=output_dir.parent) as temporary:
        for number, (directory, paths) in enumerate(groups.items()):
            sample = min(paths, key=lambda p: p.stat().st_size)
            target = Path(temporary) / str(number)
            try:
                _reflink(sample, target)
            except OSError as error:
                print(f"Clone unavailable: {directory} -> {output_dir.parent}: {error}", file=sys.stderr, flush=True)
                if required or error.errno not in CAPABILITY_ERRORS:
                    raise _clone_failure(error, f'{directory} -> {output_dir.parent}') from error
                fallback_bytes += sum(path.stat().st_size for path in paths)
                print(f"FULL COPY PERMITTED for {directory}", file=sys.stderr, flush=True)
            else:
                print(f"Clone supported: {directory} -> {output_dir.parent}", file=sys.stderr, flush=True)
                cache_sources.append(target)
        cache_clones = True
        if cache_dir:
            # Probe both directions: cache insertion and workspace checkout.
            # A tiny fsynced sentinel checks the release dataset even when the
            # source-to-release probe fell back to a permitted ordinary copy.
            sentinel = Path(temporary) / 'cache-boundary-source'
            with sentinel.open('xb') as handle:
                handle.write(b'release-cache-boundary-probe\n')
                handle.flush()
                os.fsync(handle.fileno())
            cache_sources.append(sentinel)
            with tempfile.TemporaryDirectory(prefix='.release-cache-preflight-', dir=cache_dir) as cache_probe:
                for number, source in enumerate(cache_sources):
                    cached = Path(cache_probe) / str(number)
                    try:
                        _reflink(source, cached)
                        _reflink(cached, Path(temporary) / f'cache-boundary-return-{number}')
                    except OSError as error:
                        if required or error.errno not in CAPABILITY_ERRORS:
                            raise _clone_failure(error, 'release/cache') from error
                        cache_clones = False
                        print(f'FULL COPY PERMITTED across release/cache boundary: {error}', file=sys.stderr, flush=True)
                    else:
                        print('Clone supported: release -> DVC cache -> release', file=sys.stderr, flush=True)
    # Assume all objects are missing. Reuse of existing cache objects reduces
    # actual allocation, but is not used to understate this initial budget.
    cache_bytes = total_bytes if cache_dir and not cache_clones else 0
    checkout_bytes = total_bytes if cache_dir and not cache_clones else 0
    budgets = [(output_dir.parent, fallback_bytes + checkout_bytes)]
    if cache_dir:
        budgets.append((cache_dir, cache_bytes))
    _check_budgets(budgets, reserve)
    print(f"Estimated new file data: {fallback_bytes:,} bytes, plus filesystem metadata. PREFLIGHT PASSED.\n", file=sys.stderr, flush=True)
    if marker:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("release-storage-preflight-v1: passed\n", encoding="utf-8")
    return {"require_reflink": required, "reserve_bytes": reserve, "cache_dir": cache_dir}


def publish(*, template_path: Path, source_root: Path, file_list_path: Path,
            asset_index_path: Path, output_dir: Path, policy_path: Path) -> dict:
    """Stage independent files, then use the unchanged v1 promotion builder."""
    if output_dir.exists():
        raise ContractError(f"immutable release already exists: {output_dir}")
    required, _, _ = _policy(json.loads(template_path.read_text()), policy_path)
    if (source_root.absolute() / '.dvc').is_dir():
        accepted = {'reflink'} if required else {'reflink', 'copy-permitted'}
        if os.environ.get(GUARD_ENV) not in accepted:
            raise ContractError('DVC release publication requires pixi run repro-safe so cache insertion and checkout share the enforced policy; host configuration alone is insufficient')
    settings = preflight(template_path=template_path, source_root=source_root,
                         file_list_path=file_list_path, output_dir=output_dir, policy_path=policy_path)
    rows = _read_file_list(file_list_path)
    _reject_symlink_components(asset_index_path.absolute(), "asset index")
    with tempfile.TemporaryDirectory(prefix=".release-materialization-", dir=output_dir.absolute().parent) as temporary:
        control = Path(temporary)
        staging = control / "tree"
        staging.mkdir()
        for row in rows:
            source = source_root.absolute() / row["source_path"]
            _reject_symlink_components(source, "release source")
            target = staging / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if row["role"] == "data" and source.stat().st_size:
                try:
                    _reflink(source, target)
                except OSError as error:
                    if settings["require_reflink"] or error.errno not in CAPABILITY_ERRORS:
                        raise ContractError(f"clone failed; no byte-copy fallback: {source}: {error}") from error
                    required = source.stat().st_size + settings["reserve_bytes"]
                    if shutil.disk_usage(staging).free < required:
                        raise ContractError(f"insufficient space for permitted full copy: {source}") from error
                    print(f"FULL COPY: {source} ({source.stat().st_size:,} bytes)", file=sys.stderr, flush=True)
                    shutil.copyfile(source, target)
            else:
                shutil.copyfile(source, target)
        staged_index = staging / "metadata/assets.tsv"
        staged_index.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(asset_index_path, staged_index)
        promoted_list = control / "files.tsv"
        with promoted_list.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["source_path", "path", "role"], delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows({**row, "source_path": row["path"]} for row in rows)
        return build_release(template_path=template_path, source_root=staging,
                             file_list_path=promoted_list, asset_index_path=staged_index,
                             output_dir=output_dir, materialization="promote")


def launch(target: str, dvc_args: list[str], repository_root: Path) -> int:
    """Print/run named storage checks before DVC can hash or execute stages."""
    path, separator, selected = target.partition(":")
    pipeline = repository_root / path
    definition = yaml.safe_load(pipeline.read_text(encoding="utf-8"))
    stages = definition.get("stages", {})
    if separator and selected not in stages:
        raise ContractError(f"unknown stage: {selected}")
    checks = [stage for name, stage in stages.items() if name.startswith("preflight-") and not stage.get("frozen")]
    if not checks:
        raise ContractError("pipeline has no storage preflight; wire a named preflight stage before using repro-safe")
    print("REPRO-SAFE: checking release storage BEFORE DVC starts.", file=sys.stderr, flush=True)
    required = False
    reserve = 0
    valid_modules = {
        "flowline.datasets.data_products.release_materialization",
        "flowline.datasets.release_materialization",
    }
    for stage in checks:
        words = shlex.split(stage["cmd"])
        if "preflight" not in words or not (valid_modules & set(words)):
            raise ContractError("invalid preflight command")
        args = words[words.index("preflight") + 1:]
        if "--marker" in args:
            offset = args.index("--marker")
            del args[offset:offset + 2]
        parsed = _parser().parse_args(["preflight", *args])
        root = (pipeline.parent / stage.get("wdir", ".")).absolute()
        values = {key: root / value for key, value in vars(parsed).items() if isinstance(value, Path)}
        settings = preflight(**values)
        required = required or settings['require_reflink']
        reserve = max(reserve, settings['reserve_bytes'])
    return subprocess.call([
        'pixi', 'run', '-e', 'default', 'python', '-m',
        'flowline.datasets.data_products.release_dvc',
        '--mode', 'reflink' if required else 'copy-permitted',
        '--reserve-bytes', str(reserve), '--', 'repro', target, *dvc_args,
    ], cwd=repository_root)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("preflight", "publish"):
        command = sub.add_parser(action)
        command.add_argument("--template", dest="template_path", type=Path, required=True)
        command.add_argument("--source-root", type=Path, required=True)
        command.add_argument("--file-list", dest="file_list_path", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--policy", dest="policy_path", type=Path, required=True)
        if action == "publish":
            command.add_argument("--asset-index", dest="asset_index_path", type=Path, required=True)
        else:
            command.add_argument("--marker", type=Path)
    command = sub.add_parser("repro")
    command.add_argument("target")
    command.add_argument("dvc_args", nargs=argparse.REMAINDER)
    return parser


def main() -> int:
    args = vars(_parser().parse_args())
    action = args.pop("action")
    try:
        if action == "repro":
            return launch(args["target"], args["dvc_args"], Path.cwd())
        if action == "preflight":
            preflight(**args)
        else:
            release = publish(**args)
            print(f"Published {release['release_id']} using independent staging files and promotion.")
    except (ContractError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(f"RELEASE MATERIALIZATION STOPPED: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
