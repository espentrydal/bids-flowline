"""Commit stable, environment-specific DVC dependencies derived from pixi.lock.

Run from the repository root with `pixi run -e default python scripts/pixi_lock_fragment.py
write`; use `check` in CI. Never run `write` against a different branch's lock.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).absolute().parents[1]
OUTPUT = ROOT / "params" / "pixi-lock"


def fragments(lock: dict) -> dict[str, str]:
    """Resolve environment references to artifact identities, not global lock metadata."""
    records = {}
    for record in lock["packages"]:
        kind = "conda" if "conda" in record else "pypi"
        key = (kind, record[kind])
        if key in records:
            raise ValueError(f"duplicate lock package: {key}")
        records[key] = record

    platforms = {platform["name"]: platform for platform in lock.get("platforms", [])}
    result = {}
    for env, definition in lock["environments"].items():
        for platform, references in definition["packages"].items():
            packages = []
            for reference in references:
                kind, url = next(iter(reference.items()))
                record = records[(kind, url)]  # Fail closed on missing records.
                identity = {kind: url}
                for field in ("name", "version", "build", "build_number", "sha256", "md5"):
                    if field in record:
                        identity[field] = record[field]
                if url.startswith(("https://", "http://")) and not ("sha256" in identity or "md5" in identity):
                    raise ValueError(f"remote artifact without a hash: {url}")
                packages.append(identity)
            payload = {
                "environment": env,
                "platform": platform,
                "virtual_packages": platforms[platform]["virtual-packages"],
                "packages": sorted(packages, key=lambda item: json.dumps(item, sort_keys=True)),
            }
            result[f"{env}-{platform}.json"] = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "check"))
    args = parser.parse_args()
    expected = fragments(yaml.safe_load((ROOT / "pixi.lock").read_text(encoding="utf-8")))
    if args.mode == "write":
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name, text in expected.items():
            (OUTPUT / name).write_text(text, encoding="utf-8")
    else:
        actual = {path.name for path in OUTPUT.glob("*.json")}
        if actual != expected.keys():
            raise SystemExit(f"fragment inventory differs: missing={expected.keys() - actual}, extra={actual - expected.keys()}")
        for name, text in expected.items():
            if (OUTPUT / name).read_text(encoding="utf-8") != text:
                raise SystemExit(f"stale fragment: {OUTPUT / name}; run this script with 'write'")


if __name__ == "__main__":
    main()
