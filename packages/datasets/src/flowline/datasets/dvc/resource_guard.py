#!/usr/bin/env python3
"""Run a command with a simple Linux memory/swap guard.

The guard samples /proc/meminfo while the child process runs. If available
memory or free swap stays below configured floors for consecutive samples, the
child process group is terminated so DVC records a failed stage instead of
letting global OOM decide which process to kill.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple


class MemInfo(NamedTuple):
    mem_available_gb: float
    swap_free_gb: float


def read_meminfo() -> MemInfo:
    values: dict[str, int] = {}
    with Path("/proc/meminfo").open() as handle:
        for line in handle:
            key, rest = line.split(":", 1)
            fields = rest.split()
            if fields:
                values[key] = int(fields[0])
    return MemInfo(
        mem_available_gb=values.get("MemAvailable", 0) / (1024 * 1024),
        swap_free_gb=values.get("SwapFree", 0) / (1024 * 1024),
    )


def write_sample(log_file: Path | None, info: MemInfo, status: str) -> None:
    if log_file is None:
        return
    new_file = not log_file.exists()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a") as handle:
        if new_file:
            handle.write("timestamp\tmem_available_gb\tswap_free_gb\tstatus\n")
        handle.write(
            f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')}\t"
            f"{info.mem_available_gb:.3f}\t{info.swap_free_gb:.3f}\t{status}\n"
        )


def terminate_process_group(proc: subprocess.Popen[object], grace_seconds: float) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        proc.wait()


def run_guarded(args: argparse.Namespace) -> int:
    if not args.command:
        print("resource_guard.py run requires a command after --", file=sys.stderr)
        return 2

    initial = read_meminfo()
    write_sample(args.log_file, initial, "start")
    if initial.mem_available_gb < args.min_available_gb:
        print(
            f"Refusing to start: MemAvailable={initial.mem_available_gb:.1f} GiB "
            f"< {args.min_available_gb:.1f} GiB",
            file=sys.stderr,
        )
        return args.exit_code
    if initial.swap_free_gb < args.min_swap_free_gb:
        print(
            f"Refusing to start: SwapFree={initial.swap_free_gb:.1f} GiB "
            f"< {args.min_swap_free_gb:.1f} GiB",
            file=sys.stderr,
        )
        return args.exit_code

    proc = subprocess.Popen(args.command, start_new_session=True)

    # The child runs in its own session (start_new_session) so the memory-pressure
    # path can killpg the whole tree. That detachment also means the child does
    # NOT receive signals sent to this guard. Without forwarding, killing the
    # guard — e.g. interrupting `dvc repro` — leaves the child orphaned and still
    # running, which races a second copy into the same outputs on the next run.
    # Forward termination signals to the child group so stopping the stage stops
    # the work.
    def _terminate_and_exit(signum: int, _frame: object) -> None:
        terminate_process_group(proc, args.grace_seconds)
        write_sample(args.log_file, read_meminfo(), f"signal:{signum}")
        raise SystemExit(128 + signum)

    for _sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(_sig, _terminate_and_exit)

    low_samples = 0
    while True:
        try:
            rc = proc.wait(timeout=args.interval_seconds)
        except subprocess.TimeoutExpired:
            info = read_meminfo()
            low = (
                info.mem_available_gb < args.min_available_gb
                or info.swap_free_gb < args.min_swap_free_gb
            )
            low_samples = low_samples + 1 if low else 0
            write_sample(args.log_file, info, "low" if low else "ok")
            if low_samples >= args.low_samples:
                print(
                    "Resource guard terminating child: "
                    f"MemAvailable={info.mem_available_gb:.1f} GiB, "
                    f"SwapFree={info.swap_free_gb:.1f} GiB "
                    f"(floors: {args.min_available_gb:.1f}/{args.min_swap_free_gb:.1f} GiB)",
                    file=sys.stderr,
                )
                terminate_process_group(proc, args.grace_seconds)
                write_sample(args.log_file, read_meminfo(), "terminated")
                return args.exit_code
            continue
        write_sample(args.log_file, read_meminfo(), f"exit:{rc}")
        return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command_name", required=True)
    run = sub.add_parser("run")
    run.add_argument("--min-available-gb", type=float, default=16.0)
    run.add_argument("--min-swap-free-gb", type=float, default=4.0)
    run.add_argument("--interval-seconds", type=float, default=30.0)
    run.add_argument("--low-samples", type=int, default=2)
    run.add_argument("--grace-seconds", type=float, default=30.0)
    run.add_argument("--exit-code", type=int, default=75)
    run.add_argument("--log-file", type=Path, default=None)
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    return run_guarded(args)


if __name__ == "__main__":
    raise SystemExit(main())
