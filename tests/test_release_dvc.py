"""Exercise real DVC object insertion/checkout without reproducing data stages."""

import errno
import os
import shutil
from types import SimpleNamespace

import pytest

from flowline.datasets.data_products import release_dvc as runner
from flowline.datasets import release_materialization as storage
from flowline.datasets.data_products.validate_release import ContractError


def unavailable(source, target):
    raise OSError(errno.EXDEV, 'clone boundary unavailable')


def test_missing_cache_object_cannot_silently_copy(tmp_path, monkeypatch):
    from dvc_objects.db import ObjectDB
    from dvc_objects.fs.local import localfs
    source = tmp_path / 'source'
    source.write_bytes(b'payload')
    cache = ObjectDB(localfs, str(tmp_path / 'cache'))
    monkeypatch.setattr(runner, '_reflink', unavailable)
    with runner.allocation_policy('reflink', 0):
        with pytest.raises(OSError):
            cache.add(str(source), localfs, 'abcdef')
    assert not cache.exists('abcdef')
    assert source.read_bytes() == b'payload'


def test_checkout_alias_cannot_silently_copy_or_hardlink(tmp_path, monkeypatch):
    # The actual checkout implementation imports transfer before our scope.
    # Its alias must still be protected when cloning fails later in the run.
    from dvc_data.hashfile.checkout import transfer
    from dvc_objects.fs.local import localfs
    source, target = tmp_path / 'cache-object', tmp_path / 'workspace-file'
    source.write_bytes(b'payload')
    monkeypatch.setattr(runner, '_reflink', unavailable)
    with runner.allocation_policy('reflink', 0):
        with pytest.raises(OSError):
            transfer(localfs, str(source), localfs, str(target), hardlink=True)
    assert not target.exists() and source.stat().st_nlink == 1


def test_successful_cache_insertion_and_checkout_are_independent(tmp_path, monkeypatch):
    from dvc_objects.db import ObjectDB
    from dvc_objects.fs import generic
    from dvc_objects.fs.local import localfs
    source, target = tmp_path / 'source', tmp_path / 'workspace-file'
    source.write_bytes(b'payload')
    cache = ObjectDB(localfs, str(tmp_path / 'cache'))
    monkeypatch.setattr(runner, '_reflink', shutil.copyfile)
    with runner.allocation_policy('reflink', 0):
        cache.add(str(source), localfs, 'abcdef')
        generic.transfer(localfs, cache.oid_to_path('abcdef'), localfs, str(target))
    assert target.read_bytes() == b'payload'
    target.write_bytes(b'edit')
    assert source.read_bytes() == b'payload'
    assert localfs.cat_file(cache.oid_to_path('abcdef')) == b'payload'


@pytest.mark.parametrize('free,allowed', [(1000, True), (1, False)])
def test_copy_override_checks_cache_allocation_at_transfer(tmp_path, monkeypatch, free, allowed):
    from dvc_objects.db import ObjectDB
    from dvc_objects.fs.local import localfs
    source = tmp_path / 'source'
    source.write_bytes(b'payload')
    cache = ObjectDB(localfs, str(tmp_path / 'cache'))
    monkeypatch.setattr(runner, '_reflink', unavailable)
    monkeypatch.setattr(storage.shutil, 'disk_usage', lambda path: SimpleNamespace(free=free))
    with runner.allocation_policy('copy-permitted', 10):
        if allowed:
            cache.add(str(source), localfs, 'abcdef')
        else:
            with pytest.raises(ContractError, match='exceeds free space'):
                cache.add(str(source), localfs, 'abcdef')
    assert cache.exists('abcdef') is allowed


def test_scoped_config_and_hooks_restore_after_exception(tmp_path, monkeypatch):
    from dvc.repo import Repo
    from dvc_objects.fs import generic
    from dvc_objects.fs.local import LocalFileSystem
    captured = []
    def init(self, config=None):
        captured.append(config)
    monkeypatch.setattr(Repo, '__init__', init)
    original_transfer, original_copy, original_clone = generic.transfer, generic.copy, LocalFileSystem.reflink
    local_config = tmp_path / 'config.local'
    local_config.write_text('[cache]\n type = reflink,hardlink,symlink,copy\n')
    before = local_config.read_bytes()
    config = {'cache': {'type': ['copy'], 'dir': '/shared-cache'}, 'core': {'analytics': False}}
    monkeypatch.setenv(storage.GUARD_ENV, 'original')
    with pytest.raises(RuntimeError):
        with runner.allocation_policy('reflink', 0):
            Repo(config=config)
            assert os.environ[storage.GUARD_ENV] == 'reflink'
            raise RuntimeError('later run failed')
    assert captured[0]['cache'] == {'type': ['reflink'], 'dir': '/shared-cache'}
    assert captured[0]['core'] == {'analytics': False}
    assert config['cache']['type'] == ['copy']
    assert local_config.read_bytes() == before
    assert os.environ[storage.GUARD_ENV] == 'original'
    assert generic.transfer is original_transfer and generic.copy is original_copy
    assert LocalFileSystem.reflink is original_clone


def test_unknown_dvc_transfer_api_stops_before_installing_hooks(monkeypatch):
    from dvc_objects.fs import generic
    monkeypatch.setattr(generic, 'transfer', lambda *args, **kwargs: None)
    with pytest.raises(ContractError, match='unsupported DVC transfer API'):
        with runner.allocation_policy('reflink', 0):
            pytest.fail('unguarded reproduction was allowed')


def test_runner_scopes_cli_without_reproducing(monkeypatch):
    from dvc import cli
    seen = []
    def main(command):
        seen.append((command, os.environ[storage.GUARD_ENV]))
        return 7
    monkeypatch.setattr(cli, 'main', main)
    assert runner.run(['repro', 'pipeline.yaml:stage', '--single-item'], 'reflink', 0) == 7
    assert seen == [(['repro', 'pipeline.yaml:stage', '--single-item'], 'reflink')]
    with pytest.raises(ContractError, match='automatic pulls'):
        runner.run(['repro', 'pipeline.yaml', '--pull'], 'reflink', 0)
