"""Method fingerprints for the units a persisted DVC stage keeps between runs.

A stage that keeps finished units (``persist: true``) and skips them on a rerun
may reuse a unit only if the current method made it. Each unit gets a JSON
sidecar. The sidecar's ``components`` decide reuse; its ``audit`` fields are
recorded but never decide.

A stage describes its method once per run (``describe``): named components
given as values, or as files hashed by content. A unit can also chain to an
upstream unit, such as the archive it was extracted from or the QSIPrep
subject a recon used. The upstream fingerprint then becomes the ``upstream``
component, so a reprocessed input invalidates everything made from it. An
upstream is either a sidecar (its ``fingerprint`` is used) or any other file
(its sha256, cached by size and mtime).

A mismatch means reprocessing, unless every differing component is listed in
the equivalences file (``component``, ``from``, ``to``, ``reason``,
``decided``) as a change that does not alter results. An accepted unit is
restamped: its sidecar takes the current components and records the accepted
change in ``history``.

A stage whose units are made or written by Python from the repository's Pixi
environment opts in to the ``python_env`` component (``describe
--python-env <env>``, or ``python_env_majors`` from Python). It records the
major version (Python itself: major.minor) of each direct dependency of that
environment that is a Python package, read from the committed ``pixi.lock``.
A minor bump keeps units; a major bump reprocesses them unless an
equivalence accepts it after verification. Tools such as GNU parallel are not
Python packages and are not recorded.

Commands:
  describe  write the stage's method description (once per run)
  check     exit 0 to reuse a unit (restamping accepted changes), 10 to
            reprocess, 2 on error (e.g. an upstream without a fingerprint)
  stamp     write a unit's sidecar after it is made
  plan      batch check: print "unit<TAB>verdict" per selected unit (reuse,
            reprocess or missing), restamping accepted changes; for
            scripts that would otherwise call check once per unit
  stamp-many  batch stamp: one sidecar per row of a units TSV
  adopt     one-off backfill: stamp existing units that have no sidecar as
            made by the current method, with a required --reason recorded in
            each sidecar's history. Use it only for results you trust to match
            the current method, e.g. made before fingerprinting existed by the
            code the DVC lock records. Units that already have a sidecar are
            left alone; --dry-run lists what would be adopted
  report    list what a run would reuse, restamp or reprocess (read-only)
  gate      fail if a selected unit was made by another method or a present
            unit is not selected

``report`` and ``gate`` read a units TSV with columns ``unit``, ``sidecar``,
``upstream`` (may be empty) and ``selected`` (1/0); a present unit is one
whose sidecar exists.

Keep this file identical in datasets and preprocessing.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import functools
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

import yaml

SCHEMA_VERSION = 1
REPROCESS = 10
ERROR = 2
CACHE_DIR = Path.home() / ".cache/flowline-file-sha256"


class FingerprintError(Exception):
    pass


def sha256_file(path: Path, cache_dir: Path = CACHE_DIR) -> str:
    """Content hash, cached per size and mtime (large archives, images)."""
    stat = path.stat()
    key = hashlib.sha256(str(path.absolute()).encode()).hexdigest()[:16]
    cache = cache_dir / f"{key}.{stat.st_size}.{stat.st_mtime_ns}"
    if cache.is_file():
        return cache.read_text().strip()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    value = digest.hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(value + "\n")
    return value


def fingerprint(components: dict) -> str:
    return hashlib.sha256(json.dumps(components, sort_keys=True).encode()).hexdigest()


def describe(components: dict, audit: dict) -> dict:
    return {"schema_version": SCHEMA_VERSION, "components": components,
            "fingerprint": fingerprint(components), "audit": audit}


@functools.lru_cache(maxsize=None)
def _inventory(path: Path) -> dict[str, str]:
    files = json.loads(path.read_text()).get("files") or []
    return {f["path"]: f["sha256"] for f in files if "sha256" in f}


def _released_sha256(path: Path) -> str | None:
    """sha256 from the nearest released data product's inventory.json."""
    for parent in list(path.absolute().parents)[:6]:
        inventory = parent / "inventory.json"
        if inventory.is_file():
            return _inventory(inventory).get(path.absolute().relative_to(parent).as_posix())
    return None


def upstream_fingerprint(path: Path) -> str:
    """Identify an upstream unit, cheapest source first: a sidecar (or the
    ``<name>.method.json`` next to an archive), the sha256 a released data
    product's inventory.json records, else the file's content hash."""
    if not path.is_file():
        raise FingerprintError(f"upstream missing: {path}")
    sidecar = path if path.suffix == ".json" else path.with_name(
        path.name.removesuffix(".tar.zst") + ".method.json")
    if sidecar.is_file():
        record = json.loads(sidecar.read_text())
        if "fingerprint" not in record:
            raise FingerprintError(f"upstream sidecar has no fingerprint: {sidecar}")
        return record["fingerprint"]
    if path.suffix == ".json":
        raise FingerprintError(f"upstream sidecar has no fingerprint: {path}")
    return _released_sha256(path) or sha256_file(path)


def _pixi_root(start: Path) -> Path:
    for parent in [start, *start.parents]:
        if (parent / "pixi.toml").is_file() and (parent / "pixi.lock").is_file():
            return parent
    raise FingerprintError(f"no pixi.toml with pixi.lock above {start}")


def python_env_majors(environment: str, root: Path | None = None) -> str:
    """``name=major`` for each direct Python-package dependency of a Pixi
    environment, from the committed lock (see the module docstring)."""
    root = root or _pixi_root(Path(__file__).absolute().parent)
    manifest = tomllib.loads((root / "pixi.toml").read_text())
    spec = manifest.get("environments", {}).get(environment)
    if spec is None:
        raise FingerprintError(f"unknown pixi environment: {environment}")
    features = spec.get("features", []) if isinstance(spec, dict) else spec
    direct = set(manifest.get("dependencies", {}))
    for feature in features:
        direct |= set(manifest.get("feature", {}).get(feature, {}).get("dependencies", {}))
    lock = yaml.safe_load((root / "pixi.lock").read_text())
    packages = lock["environments"][environment]["packages"]["linux-64"]
    versions: dict[str, str] = {}
    for entry in packages:
        match = re.search(r"/([^/]+)-([^-/]+)-([^-/]+)\.(?:conda|tar\.bz2)$", entry.get("conda", ""))
        if not match or match.group(1) not in direct:
            continue
        name, version, build = match.groups()
        if name == "python":
            versions[name] = ".".join(version.split(".")[:2])
        elif build.startswith("py"):
            versions[name] = version.split(".")[0]
    return ",".join(f"{name}={versions[name]}" for name in sorted(versions))


def unit_components(method: dict, upstream: Path | None) -> dict:
    components = dict(method["components"])
    if upstream is not None:
        components["upstream"] = upstream_fingerprint(upstream)
    return components


def _flatten(components: dict) -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in components.items():
        if isinstance(value, dict):
            flat.update({f"{key}.{k}": str(v) for k, v in value.items()})
        else:
            flat[key] = str(value)
    return flat


def load_equivalences(path: Path | None) -> list[dict]:
    if path is None or not str(path) or not path.is_file():
        return []
    entries = (yaml.safe_load(path.read_text()) or {}).get("equivalences") or []
    for entry in entries:
        missing = {"component", "from", "to", "reason", "decided"} - set(entry)
        if missing:
            raise SystemExit(f"equivalence entry missing {sorted(missing)}: {entry}")
    return entries


def classify(sidecar: Path, components: dict, equivalences: list[dict]) -> tuple[str, list[dict]]:
    """Return (reuse|restamp|reprocess, accepted changes) for one unit."""
    if not sidecar.is_file():
        return "reprocess", []
    recorded = json.loads(sidecar.read_text())
    if recorded.get("fingerprint") == fingerprint(components):
        return "reuse", []
    old, new = _flatten(recorded.get("components", {})), _flatten(components)
    accepted: list[dict] = []
    for key in sorted(set(old) | set(new)):
        if old.get(key) == new.get(key):
            continue
        match = [e for e in equivalences
                 if e["component"] == key and str(e["from"]) == old.get(key) and str(e["to"]) == new.get(key)]
        if not match:
            return "reprocess", []
        accepted.append({"component": key, "from": old.get(key), "to": new.get(key),
                         "reason": match[0]["reason"], "decided": str(match[0]["decided"])})
    return "restamp", accepted


def stamp(sidecar: Path, method: dict, components: dict, audit: dict, history: list[dict]) -> None:
    record = {"schema_version": SCHEMA_VERSION, "components": components,
              "fingerprint": fingerprint(components), "audit": {**method.get("audit", {}), **audit},
              "history": history}
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def check(sidecar: Path, method: dict, upstream: Path | None, equivalences: list[dict]) -> int:
    components = unit_components(method, upstream)
    verdict, accepted = classify(sidecar, components, equivalences)
    if verdict == "reprocess":
        return REPROCESS
    if verdict == "restamp":
        recorded = json.loads(sidecar.read_text())
        history = [*recorded.get("history", []), {
            "restamped": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "from_fingerprint": recorded["fingerprint"], "accepted": accepted,
        }]
        stamp(sidecar, method, components, recorded.get("audit", {}), history)
        print(f"restamped {sidecar.name}: " + "; ".join(
            f"{a['component']} {a['from']} -> {a['to']} ({a['reason']})" for a in accepted), file=sys.stderr)
    return 0


def report(units: list[dict], method: dict, equivalences: list[dict]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {"reuse": [], "restamp": [], "reprocess": [], "missing": [], "unselected": []}
    for unit in units:
        sidecar = Path(unit["sidecar"]) if unit.get("sidecar") else None
        if unit["selected"] != "1":
            if sidecar is not None and sidecar.is_file():
                result["unselected"].append(unit["unit"])
            continue
        if sidecar is None or not sidecar.is_file():
            result["missing"].append(unit["unit"])
            continue
        try:
            components = unit_components(method, Path(unit["upstream"]) if unit.get("upstream") else None)
        except FingerprintError:
            result["reprocess"].append(unit["unit"])
            continue
        result[classify(sidecar, components, equivalences)[0]].append(unit["unit"])
    return result


def gate_problems(result: dict[str, list[str]]) -> list[str]:
    problems = []
    for key in ("restamp", "reprocess"):
        if result[key]:
            problems.append(f"{len(result[key])} unit(s) not made by the current method: {' '.join(result[key])}")
    if result["unselected"]:
        problems.append(f"{len(result['unselected'])} unit(s) present but not selected: {' '.join(result['unselected'])}")
    return problems


def _pairs(values: list[str]) -> dict[str, str]:
    out = {}
    for value in values:
        key, sep, rest = value.partition("=")
        if not sep:
            raise SystemExit(f"expected name=value, got {value!r}")
        out[key] = rest
    return out


def _read_units(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--component", action="append", default=[], help="name=value")
    d.add_argument("--component-file", action="append", default=[], help="name=path (content hash; empty path = '')")
    d.add_argument("--audit", action="append", default=[], help="name=value (recorded, never decides)")
    d.add_argument("--python-env", help="add the python_env component for this Pixi environment")
    d.add_argument("--out", required=True, type=Path)
    for name in ("check", "stamp"):
        c = sub.add_parser(name)
        c.add_argument("--sidecar", required=True, type=Path)
        c.add_argument("--method", required=True, type=Path)
        c.add_argument("--upstream", type=Path)
        c.add_argument("--equivalences", type=Path)
        c.add_argument("--audit", action="append", default=[])
    for name in ("plan", "stamp-many"):
        b = sub.add_parser(name)
        b.add_argument("--units-tsv", required=True, type=Path)
        b.add_argument("--method", required=True, type=Path)
        b.add_argument("--equivalences", type=Path)
    a = sub.add_parser("adopt")
    a.add_argument("--units-tsv", required=True, type=Path)
    a.add_argument("--method", required=True, type=Path)
    a.add_argument("--reason", required=True, help="why these results match the current method")
    a.add_argument("--require-path", action="append", default=[],
                   help="only adopt a unit if this path exists; {unit} is replaced (repeatable)")
    a.add_argument("--dry-run", action="store_true")
    for name in ("report", "gate"):
        r = sub.add_parser(name)
        r.add_argument("--units-tsv", required=True, type=Path)
        r.add_argument("--method", required=True, type=Path)
        r.add_argument("--equivalences", type=Path)
    args = parser.parse_args(argv)

    if args.command == "describe":
        components = _pairs(args.component)
        for name, path in _pairs(args.component_file).items():
            components[name] = sha256_file(Path(path)) if path else ""
        if args.python_env:
            components["python_env"] = python_env_majors(args.python_env)
        record = describe(components, _pairs(args.audit))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(json.dumps(components, sort_keys=True))
        return 0
    method = json.loads(args.method.read_text())
    equivalences = load_equivalences(getattr(args, "equivalences", None))
    try:
        if args.command == "check":
            return check(args.sidecar, method, args.upstream, equivalences)
        if args.command == "stamp":
            stamp(args.sidecar, method, unit_components(method, args.upstream), _pairs(args.audit), [])
            return 0
    except FingerprintError as exc:
        print(f"unit fingerprint: {exc}", file=sys.stderr)
        return ERROR
    units = _read_units(args.units_tsv)
    if args.command == "adopt":
        if not args.reason.strip():
            raise SystemExit("--reason must explain why these results match the current method")
        adopted = skipped = 0
        for unit in units:
            sidecar = Path(unit["sidecar"])
            if unit["selected"] != "1" or sidecar.is_file():
                continue
            if not all(Path(p.replace("{unit}", unit["unit"])).exists() for p in args.require_path):
                skipped += 1
                continue
            if not args.dry_run:
                upstream = Path(unit["upstream"]) if unit.get("upstream") else None
                stamp(sidecar, method, unit_components(method, upstream), {}, [{
                    "adopted": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "reason": args.reason,
                }])
            adopted += 1
            print(f"{'would adopt' if args.dry_run else 'adopted'}\t{unit['unit']}")
        print(f"{adopted} unit(s) {'to adopt' if args.dry_run else 'adopted'}, "
              f"{skipped} without their result skipped", file=sys.stderr)
        return 0
    if args.command == "plan":
        for unit in units:
            if unit["selected"] != "1":
                continue
            sidecar = Path(unit["sidecar"]) if unit.get("sidecar") else None
            if sidecar is None or not sidecar.is_file():
                print(f"{unit['unit']}\tmissing")
                continue
            upstream = Path(unit["upstream"]) if unit.get("upstream") else None
            try:
                verdict = "reuse" if check(sidecar, method, upstream, equivalences) == 0 else "reprocess"
            except FingerprintError as exc:
                print(f"unit fingerprint: {unit['unit']}: {exc}", file=sys.stderr)
                verdict = "reprocess"
            print(f"{unit['unit']}\t{verdict}")
        return 0
    if args.command == "stamp-many":
        failed = 0
        for unit in units:
            upstream = Path(unit["upstream"]) if unit.get("upstream") else None
            try:
                stamp(Path(unit["sidecar"]), method, unit_components(method, upstream), {}, [])
            except FingerprintError as exc:
                print(f"unit fingerprint: {unit['unit']}: {exc}", file=sys.stderr)
                failed += 1
        return ERROR if failed else 0
    result = report(units, method, equivalences)
    if args.command == "report":
        for key, units in result.items():
            print(f"{key}\t{len(units)}\t{' '.join(units)}")
        return 0
    problems = gate_problems(result)
    for problem in problems:
        print(f"method gate: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
