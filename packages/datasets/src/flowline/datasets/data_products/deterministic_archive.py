"""Write and read subject archives whose bytes depend only on their content.

Members are sorted, owners are numeric 0, times are 0 and modes are fixed, so
the same files always give the same tar stream. zstd runs single-threaded at a
fixed level with the Pixi-pinned binary. Existing frozen archives are never
repacked to adopt this format; only new or changed subjects use it.
"""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from flowline.datasets.data_products.archive_members import _member_path
from flowline.datasets.data_products.validate_release import ContractError

ZSTD = ("zstd", "-3", "--single-thread", "-q", "--no-progress")


def _info(name: str, *, directory: bool, size: int = 0) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE if directory else tarfile.REGTYPE
    info.mode = 0o755 if directory else 0o644
    info.size = size
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def tar_bytes(files: dict[str, Path]) -> bytes:
    """Return an uncompressed tar stream for ``member path -> source file``."""
    for name in files:
        _member_path(name)
    if not files:
        raise ContractError("archive needs at least one file")
    # Directory entries start at the files' deepest common directory, as with
    # ``tar -C parent subject``: no entry for an ancestor such as ``data/``.
    common = PurePosixPath(os.path.commonpath([str(PurePosixPath(name).parent) for name in files]))
    directories = set()
    for name in files:
        parent = PurePosixPath(name).parent
        while str(parent) != "." and parent.is_relative_to(common):
            directories.add(str(parent))
            parent = parent.parent
    if directories & set(files):
        raise ContractError("archive member is both a file and a directory")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name in sorted(directories | set(files)):
            if name in directories:
                archive.addfile(_info(name + "/", directory=True))
                continue
            source = files[name]
            if source.is_symlink() or not source.is_file():
                raise ContractError("archive source must be a regular file")
            with source.open("rb") as handle:
                archive.addfile(_info(name, directory=False, size=os.fstat(handle.fileno()).st_size), handle)
    return buffer.getvalue()


def write_archive(files: dict[str, Path], output: Path) -> None:
    """Write a deterministic ``.tar.zst``; the target must not exist."""
    if output.exists() or not output.name.endswith(".tar.zst"):
        raise ContractError("archive output must be a new .tar.zst path")
    descriptor, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            subprocess.run([*ZSTD, "-c"], input=tar_bytes(files), stdout=handle, check=True)
        subprocess.run(["zstd", "-t", "-q", str(temporary)], check=True)
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def extract_files(archive: Path, staging: Path) -> dict[str, Path]:
    """Extract an archive's regular files into ``staging``; refuse links and special members."""
    stream = subprocess.run(["zstd", "-dc", "--", str(archive)], capture_output=True, check=True).stdout
    files = {}
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:") as source:
        for member in source:
            name = _member_path(member.name.rstrip("/"))
            if member.isdir():
                continue
            if not member.isfile() or name in files:
                raise ContractError("archive contains a link, special or duplicate member")
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as data, target.open("xb") as handle:
                while chunk := data.read(1024 * 1024):
                    handle.write(chunk)
            files[name] = target
    return files
