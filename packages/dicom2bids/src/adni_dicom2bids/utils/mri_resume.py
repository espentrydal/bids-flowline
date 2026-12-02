"""Content-bound MRI conversion receipts; never silently adopt legacy outputs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from ..modalities.base import ScanInfo
from . import unit_fingerprint as uf


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def method_fingerprint() -> str:
    """Bind installed conversion code, distribution versions and dcm2niix bytes.

    Selection provenance is regenerated on resume, not recovered from receipts.
    Conservative code invalidation requires review, never automatic reconversion.
    """
    package = Path(__file__).absolute().parents[1]
    sources = sorted(package.rglob("*.py"))
    shared = package.parent / "dicom2bids_utils"
    sources += sorted(shared.rglob("*.py"))
    files = {str(p.relative_to(package.parent)): sha256(p) for p in sources}
    executable = shutil.which(os.environ.get("DICOM2BIDS_DCM2NIIX_BIN", "dcm2niix"))
    if executable is None:
        raise RuntimeError("MRI resume requires the configured dcm2niix executable")
    versions = sorted(
        (dist.metadata["Name"], dist.version)
        for dist in importlib.metadata.distributions()
    )
    candidates = [
        Path.cwd() / "params/pixi-lock/dicom2bids-linux-64.json",
        *[parent / "params/pixi-lock/dicom2bids-linux-64.json" for parent in Path(__file__).absolute().parents],
    ]
    fragment = next((p for p in candidates if p.is_file()), None)
    return hashlib.sha256(json.dumps(
        {"code": files, "environment": versions, "python": sys.version,
         "environment_fragment": sha256(fragment) if fragment is not None and fragment.is_file() else None,
         "dcm2niix": sha256(Path(executable)),
         "converter_environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("DICOM2BIDS_")}}, 
        sort_keys=True,
    ).encode()).hexdigest()


def source_fingerprint(scan: ScanInfo) -> dict:
    """Hash source DICOM bytes before conversion, without extracting new data."""
    if scan.dicom_path is None:
        raise RuntimeError("MRI resume requires a resolved source DICOM directory")
    root = scan.dicom_path
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != ".complete")
    if not files:
        raise RuntimeError(f"MRI source is empty: {root}")
    return source_identity(scan, {str(p.relative_to(root)): sha256(p) for p in files})


def source_identity(scan: ScanInfo, dicoms: dict[str, str]) -> dict:
    return {
        "subject": scan.subject_id, "session": scan.bids_session,
        "modality": scan.modality, "image_id": str(scan.image_id),
        "series_id": str(scan.series_id), "dicoms": dicoms,
    }


def output_hashes(base: Path, modality: str) -> dict[str, str]:
    images = [base.with_suffix(s) for s in (".nii", ".nii.gz") if base.with_suffix(s).is_file()]
    if len(images) != 1:
        raise RuntimeError(f"Expected exactly one MRI image: {base}")
    paths = images + [base.with_suffix(".json")]
    if modality == "DWI":
        paths += [base.with_suffix(".bvec"), base.with_suffix(".bval")]
    if any(p.is_symlink() or not p.is_file() or p.stat().st_size == 0 for p in paths):
        raise RuntimeError(f"Incomplete MRI output: {base}")
    # Verify readability, not just the existence of a JSON sidecar.
    if not isinstance(json.loads(base.with_suffix(".json").read_text()), dict):
        raise RuntimeError(f"Invalid MRI sidecar: {base}")
    return {p.name: sha256(p) for p in paths}


class MRISources:
    """Bind extracted DICOMs to current ZIP bytes; never trust a .complete marker."""

    def __init__(self):
        self.stack = ExitStack()
        self.archives = {}
        self.members = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def fingerprint(self, scan: ScanInfo) -> dict:
        extracted = source_fingerprint(scan)
        path = getattr(scan, "dicom_zip_path", None)
        directory = getattr(scan, "dicom_zip_member_dir", None)
        if path is None or not directory:
            return extracted
        path = Path(path)
        if path not in self.archives:
            archive = self.stack.enter_context(zipfile.ZipFile(path))
            self.archives[path] = archive
            grouped = defaultdict(list)
            for info in archive.infolist():
                if not info.is_dir():
                    grouped[str(Path(info.filename).parent)].append(info)
            self.members[path] = grouped
        dicoms = {}
        for info in self.members[path][directory.rstrip("/")]:
            name = Path(info.filename).name
            if name in dicoms:
                raise RuntimeError("Duplicate flattened MRI ZIP source name")
            with self.archives[path].open(info) as handle:
                dicoms[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        if not dicoms or dicoms != extracted["dicoms"]:
            raise RuntimeError(
                f"Extracted MRI DICOM cache differs from current ZIP bytes: {scan.dicom_path}; "
                "refresh this acquisition's extraction before conversion"
            )
        return extracted


class MRIReceipts:
    def __init__(self, bids: Path, method: str, equivalences: Path | None = None):
        self.bids = bids
        self.root = bids.parent / "mri-conversion-receipts"
        self.method = method
        self.equivalences = uf.load_equivalences(equivalences)

    def path(self, base: Path) -> Path:
        relative = base.relative_to(self.bids)
        if ".." in relative.parts:
            raise RuntimeError(f"Unsafe MRI output path: {base}")
        current = self.bids
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise RuntimeError(f"Symlink in MRI output path: {current}")
        key = str(relative)
        return self.root / (hashlib.sha256(key.encode()).hexdigest() + ".json")

    def reusable(self, scan: ScanInfo, base: Path, source: dict) -> bool:
        receipt = self.path(base)
        if not receipt.exists():
            if any(base.parent.glob(base.name + ".*")):
                raise RuntimeError(
                    f"Unverified legacy MRI output: {base}. "
                    "Review and adopt under its original method before resume; refusing deletion."
                )
            return False
        try:
            saved = json.loads(receipt.read_text())
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"Unreadable MRI receipt: {receipt}") from exc
        if saved.get("schema_version") != 1:
            raise RuntimeError(f"Unsupported MRI receipt: {receipt}")
        components = saved.get("components", {})
        if saved.get("fingerprint") != uf.fingerprint(components):
            raise RuntimeError(f"Corrupt MRI receipt: {receipt}")
        if components.get("source") != source:
            return False
        if saved.get("audit", {}).get("status") == "in_progress":
            return False
        current = {"method": self.method, "source": source}
        verdict, accepted = uf.classify(receipt, current, self.equivalences)
        if verdict == "reprocess":
            raise RuntimeError(
                f"MRI method changed for {base}; review output equivalence before reuse or reconversion"
            )
        try:
            complete = saved["audit"]["outputs"] == output_hashes(base, scan.modality)
        except (OSError, ValueError, RuntimeError):
            return False
        if complete and verdict == "restamp":
            self._stamp(base, source, saved["audit"]["outputs"], [
                *saved.get("history", []),
                {"from_fingerprint": saved["fingerprint"], "accepted": accepted},
            ])
        return complete

    def invalidate(self, base: Path) -> None:
        self.path(base).unlink(missing_ok=True)

    def begin(self, base: Path, source: dict) -> None:
        """Mark ownership before writing files so an interrupted unit can retry."""
        self._stamp(base, source, {}, [], status="in_progress")

    def save(self, scan: ScanInfo, base: Path, source: dict) -> None:
        self._stamp(base, source, output_hashes(base, scan.modality), [])

    def _stamp(
        self, base: Path, source: dict, outputs: dict, history: list, status: str = "complete",
    ) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.path(base)
        temporary = path.with_suffix(".tmp")
        components = {"method": self.method, "source": source}
        uf.stamp(temporary, uf.describe(components, {}), components,
                 {"outputs": outputs, "status": status}, history)
        temporary.replace(path)
