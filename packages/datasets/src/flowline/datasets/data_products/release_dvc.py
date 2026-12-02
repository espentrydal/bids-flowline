"""Run DVC with an operation-scoped release allocation policy.

DVC cache.type controls checkout but not object insertion. Both must be
guarded in this process; persistent host configuration is left untouched.
"""

from __future__ import annotations

import argparse
import copy
import errno
import inspect
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from flowline.datasets.release_materialization import (
    GUARD_ENV,
    _check_budgets,
    _reflink,
)
from flowline.datasets.data_products.validate_release import ContractError


@contextmanager
def allocation_policy(mode: str, reserve_bytes: int):
    """Patch the pinned DVC adapter only for this CLI invocation, then restore."""
    from dvc.repo import Repo
    from dvc_objects.fs import generic
    from dvc_objects.fs.local import LocalFileSystem

    strict = mode == 'reflink'
    if mode not in {'reflink', 'copy-permitted'} or reserve_bytes < 0:
        raise ContractError('invalid release DVC allocation policy')
    original_init, original_transfer, original_copy = Repo.__init__, generic.transfer, generic.copy
    init_signature = inspect.signature(original_init)
    transfer_signature = inspect.signature(original_transfer)
    copy_signature = inspect.signature(original_copy)
    if 'config' not in init_signature.parameters or not {'links', 'hardlink', 'from_fs', 'to_fs'} <= set(transfer_signature.parameters):
        raise ContractError('unsupported DVC transfer API; refusing unguarded release reproduction')

    def scoped_init(self, *args, **kwargs):
        arguments = init_signature.bind(self, *args, **kwargs)
        config = copy.deepcopy(arguments.arguments.get('config') or {})
        config.setdefault('cache', {})['type'] = ['reflink'] if strict else ['reflink', 'copy']
        arguments.arguments['config'] = config
        return original_init(*arguments.args, **arguments.kwargs)

    def guarded_transfer(*args, **kwargs):
        arguments = transfer_signature.bind(*args, **kwargs)
        if isinstance(arguments.arguments['from_fs'], LocalFileSystem) and isinstance(arguments.arguments['to_fs'], LocalFileSystem):
            arguments.arguments['hardlink'] = False
            arguments.arguments['links'] = ['reflink'] if strict else ['reflink', 'copy']
        return original_transfer(*arguments.args, **arguments.kwargs)

    def guarded_copy(*args, **kwargs):
        arguments = copy_signature.bind(*args, **kwargs)
        values = arguments.arguments
        if isinstance(values['from_fs'], LocalFileSystem) and isinstance(values['to_fs'], LocalFileSystem):
            if strict:
                raise OSError(errno.EOPNOTSUPP, 'release DVC policy forbids local byte-copy fallback')
            sources = values['from_path']
            targets = values['to_path']
            sources = [sources] if isinstance(sources, str) else sources
            targets = [targets] if isinstance(targets, str) else targets
            budgets = {}
            for source, target in zip(sources, targets, strict=True):
                parent = Path(target).parent
                # DVC creates cache prefixes before transfer. Atomic checkout
                # parents also exist before requesting their link/copy.
                budgets[parent] = budgets.get(parent, 0) + Path(source).stat().st_size
            _check_budgets(list(budgets.items()), reserve_bytes)
            print('RELEASE DVC: permitted full copy after allocation check', file=sys.stderr, flush=True)
        return original_copy(*arguments.args, **arguments.kwargs)

    def clone(self, source, target):
        _reflink(Path(source), Path(target))

    def forbid_link(self, source, target):
        raise OSError(errno.EOPNOTSUPP, 'release DVC policy requires independent reflink files')

    with ExitStack() as stack:
        stack.enter_context(patch.object(Repo, '__init__', scoped_init))
        stack.enter_context(patch.object(generic, 'transfer', guarded_transfer))
        stack.enter_context(patch.object(generic, 'copy', guarded_copy))
        stack.enter_context(patch.object(LocalFileSystem, 'reflink', clone))
        stack.enter_context(patch.object(LocalFileSystem, 'hardlink', forbid_link))
        stack.enter_context(patch.object(LocalFileSystem, 'symlink', forbid_link))
        stack.enter_context(patch.dict(os.environ, {GUARD_ENV: mode}))
        yield


def run(command: list[str], mode: str, reserve_bytes: int) -> int:
    from dvc.cli import main as dvc_main, parse_args

    if not command or command[0] != 'repro':
        raise ContractError('release runner only supports target-scoped reproduction')
    if '--pull' in command or '--all-pipelines' in command or '-P' in command:
        raise ContractError('release runner refuses automatic pulls and all-pipeline reproduction')
    args = parse_args(command)
    if len(args.targets) != 1 or ':' not in args.targets[0] or not args.single_item or any((args.pipeline, args.recursive, args.downstream, args.force_downstream)):
        raise ContractError('release runner requires one named stage with --single-item and refuses pipeline expansion; run preflight, preparation and publication in order')
    print(f'RELEASE DVC: process-scoped {mode} policy; host configuration unchanged', file=sys.stderr, flush=True)
    with allocation_policy(mode, reserve_bytes):
        return dvc_main(command)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['reflink', 'copy-permitted'], required=True)
    parser.add_argument('--reserve-bytes', type=int, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    try:
        return run(command, args.mode, args.reserve_bytes)
    except (ContractError, OSError, TypeError, ValueError) as error:
        print(f'RELEASE DVC STOPPED: {error}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
