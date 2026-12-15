"""Declarative SGE/local hardware job runner.

Replaces per-cohort ``scripts/sge/*.sge`` wrappers with one declarative runner
reading CPUs, memory, walltime, and backend routing from YAML. Always applies
``nice -n 19`` locally (never ``ionice``) and enforces the 24-hour SGE walltime
policy unless an explicit exception flag is declared.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

MAX_POLICY_WALLTIME_HOURS = 24


def _env_qsub_hosts() -> frozenset[str]:
    raw = os.environ.get("FLOWLINE_QSUB_HOSTS", "")
    return frozenset(h.strip().lower() for h in raw.split(",") if h.strip())


@dataclass(frozen=True)
class HardwareJobSpec:
    job_name: str
    cpus: int
    memory_gb: int
    walltime_hours: int
    queue: str | None = None
    allow_walltime_exception: bool = False
    nice_level: int = 19


def load_job_spec(path: Path) -> HardwareJobSpec:
    """Load and validate a hardware job specification YAML file."""
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: hardware spec must be a YAML mapping")
    job_name = str(data.get("job_name") or path.stem).strip()
    cpus = int(data.get("cpus", 4))
    memory_gb = int(data.get("memory_gb", 16))
    walltime_hours = int(data.get("walltime_hours", 12))
    allow_exc = bool(data.get("allow_walltime_exception", False))
    queue = str(data["queue"]).strip() if data.get("queue") else None
    nice_level = int(data.get("nice_level", 19))
    if cpus < 1:
        raise ValueError(f"{path}: cpus must be >= 1")
    if memory_gb < 1:
        raise ValueError(f"{path}: memory_gb must be >= 1")
    if walltime_hours < 1:
        raise ValueError(f"{path}: walltime_hours must be >= 1")
    if walltime_hours > MAX_POLICY_WALLTIME_HOURS and not allow_exc:
        raise ValueError(
            f"{path}: walltime_hours={walltime_hours} exceeds policy limit "
            f"{MAX_POLICY_WALLTIME_HOURS}h without allow_walltime_exception: true"
        )
    if not (0 <= nice_level <= 19):
        raise ValueError(f"{path}: nice_level must be between 0 and 19")
    return HardwareJobSpec(
        job_name=job_name,
        cpus=cpus,
        memory_gb=memory_gb,
        walltime_hours=walltime_hours,
        queue=queue,
        allow_walltime_exception=allow_exc,
        nice_level=nice_level,
    )


def resolve_backend(
    requested: str = "auto",
    *,
    hostname: str | None = None,
    has_qsub: bool | None = None,
    qsub_hosts: frozenset[str] | None = None,
) -> str:
    """Resolve execution backend to ``qsub`` or ``local``."""
    mode = requested.strip().lower()
    host = (hostname or socket.gethostname().split(".")[0]).strip().lower()
    qsub_present = shutil.which("qsub") is not None if has_qsub is None else has_qsub
    allowed_hosts = _env_qsub_hosts() if qsub_hosts is None else qsub_hosts
    if mode == "auto":
        return "qsub" if (qsub_present and (not allowed_hosts or host in allowed_hosts)) else "local"
    if mode == "qsub":
        if not qsub_present:
            raise RuntimeError(f"backend='qsub' requested but qsub is unavailable on {host}")
        return "qsub"
    if mode == "local":
        return "local"
    raise ValueError(f"invalid backend {requested!r} (expected auto, qsub, or local)")


def build_dispatch_command(
    spec: HardwareJobSpec,
    command: list[str],
    *,
    backend: str,
    log_path: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build the argv list and environment additions for ``backend``."""
    if not command:
        raise ValueError("command must be non-empty")
    if backend == "local":
        host_cpus = os.cpu_count() or 1
        effective_cpus = max(1, min(spec.cpus, host_cpus))
        argv = ["nice", "-n", str(spec.nice_level), *command]
        env = {
            "NSLOTS": str(effective_cpus),
            "FLOWLINE_ALLOCATED_CPUS": str(effective_cpus),
        }
        return argv, env
    if backend == "qsub":
        per_slot_gb = max(1, (spec.memory_gb + spec.cpus - 1) // spec.cpus)
        argv = [
            "qsub",
            "-sync",
            "y",
            "-cwd",
            "-V",
            "-j",
            "y",
            "-N",
            spec.job_name,
            "-pe",
            "smp",
            str(spec.cpus),
            "-l",
            f"h_vmem={per_slot_gb}G",
            "-l",
            f"h_rt={spec.walltime_hours:02d}:00:00",
        ]
        if spec.queue:
            argv.extend(["-q", spec.queue])
        if log_path is not None:
            argv.extend(["-o", str(log_path)])
        argv.extend(["-b", "y", *command])
        return argv, {}
    raise ValueError(f"unsupported backend: {backend!r}")


def run_declarative_job(
    spec: HardwareJobSpec,
    command: list[str],
    *,
    backend: str = "auto",
    log_path: Path | None = None,
    dry_run: bool = False,
) -> int:
    """Execute or dry-run ``command`` using ``spec``."""
    resolved = resolve_backend(backend)
    argv, env_extra = build_dispatch_command(spec, command, backend=resolved, log_path=log_path)
    if dry_run:
        print(" ".join(argv), file=sys.stderr)
        return 0
    env = {**os.environ, **env_extra}
    if resolved == "local" and log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("wb") as handle:
            res = subprocess.run(argv, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
        return res.returncode
    res = subprocess.run(argv, env=env, check=False)
    return res.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", required=True, type=Path, help="Hardware YAML spec")
    parser.add_argument("--backend", default=os.environ.get("FLOWLINE_BACKEND", "auto"))
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("command is required after --")
    spec = load_job_spec(args.spec)
    return run_declarative_job(
        spec,
        cmd,
        backend=args.backend,
        log_path=args.log,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
