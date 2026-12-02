"""HC (HCP-Aging) heuristic.

Input shape: zips named `HCA{7digits}_V{1..4}_MR_Unproc{Struc|Dmri}.zip`
under `<raw_root>/`. Each zip contains the HCP unprocessed tree for one
subject-visit modality bundle. Sidecar `.md5` files (named e.g.
`HCA{id}_V{n}_MR_Unproc{Struc|Dmri}.zip.md5`) hold integrity hashes that
are verified before extraction when present.

Output BIDS layout (expanded under `--bids-dir`, before compression):
    sub-HCA{id}/
      ses-V{n}/
        anat/
          sub-HCA{id}_ses-V{n}_T1w.{nii.gz,json}
        dwi/
          sub-HCA{id}_ses-V{n}_acq-dir{N}_dir-{AP|PA}_dwi.{nii.gz,bval,bvec,json}

Notes:
- Sessions use HCP visit numbering (`ses-V1..V4`), not month codes.
- Subjects are labeled `cn` downstream by the manifest adapter, not here.
- HCP "Unproc Dmri" packages hold several distinct diffusion acquisitions per
  session — the dir98/dir99 runs in both AP and PA phase-encodings, each with
  its own gradient table, plus single-band references and spin-echo field maps.
  Each AP/PA run is emitted as its own BIDS DWI file with the matching
  bval/bvec; single-band references and field maps are dropped (QSIPrep derives
  TOPUP from the opposing-PE runs). Collapsing every diffusion file onto one
  `_dwi` name — the prior behavior — mismatched images and gradient tables.
- The structural package likewise holds many `t1w`-tagged decoys (per-echo
  volumes, RMS, field maps under `OTHER_FILES`); only the canonical series
  image (sitting directly in the `T1w_*` series folder) is taken.
- Discovery is structure-aware (series folder + `OTHER_FILES` gate), not
  substring-based. Unknown-shape inputs are skipped, not hard-failed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..run_log import conversion_logger, log_start, log_summary
from .base import RunOptions

logger = conversion_logger("hc")

# HCA{7digits}_V{1..4}_MR_Unproc{Struc|Dmri}.zip
ZIP_RE = re.compile(
    r"^HCA(?P<sid>\d{7})_V(?P<visit>[1-4])_MR_Unproc(?P<bundle>Struc|Dmri)\.zip$"
)


@dataclass(frozen=True)
class _HCBundle:
    """One zip file decoded into its identifying fields."""

    path: Path
    subject_id: str  # e.g. "HCA0000001"
    session_id: str  # e.g. "V1"
    bundle: str  # "Struc" | "Dmri"

    @classmethod
    def parse(cls, path: Path) -> _HCBundle | None:
        m = ZIP_RE.match(path.name)
        if not m:
            return None
        return cls(
            path=path,
            subject_id=f"HCA{m['sid']}",
            session_id=f"V{m['visit']}",
            bundle=m["bundle"],
        )


def _verify_md5(zip_path: Path) -> bool:
    """Verify zip against sidecar .md5 if present. Returns True if OK or no sidecar."""
    sidecar = zip_path.with_suffix(zip_path.suffix + ".md5")
    if not sidecar.exists():
        return True
    expected = sidecar.read_text().split()[0].lower()
    h = hashlib.md5()
    with zip_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected:
        logger.warning("md5 mismatch for %s: expected %s, got %s", zip_path.name, expected, actual)
        return False
    return True


# One HCP diffusion run: e.g. `..._dMRI_dir98_AP.nii.gz` (+ matching .bval/.bvec/.json).
# Anchored on the extension so the `_SBRef` variants do not match.
_DWI_RUN_RE = re.compile(
    r"_dMRI_dir(?P<ndir>\d+)_(?P<pe>AP|PA)\.(?P<ext>nii\.gz|bval|bvec|json)$"
)
_T1W_EXTS = (".nii.gz", ".json")


@dataclass(frozen=True)
class _Classified:
    """A zip member resolved to its BIDS destination (relative to sub/ses)."""

    modality: str  # "T1w" | "DWI"
    folder: str  # "anat" | "dwi"
    entities: str  # BIDS entities + suffix, e.g. "acq-dir98_dir-AP_dwi" or "T1w"
    ext: str  # ".nii.gz" | ".bval" | ".bvec" | ".json"


def _classify_member(name: str) -> _Classified | None:
    """Resolve one HCP "Unproc" zip member to a BIDS destination, or None.

    Structure-aware (not substring-based) so that each diffusion run keeps its
    own gradient table and the canonical structural image is chosen instead of
    one of the many decoys (per-echo volumes, RMS, single-band references,
    spin-echo field maps) that share a 't1w'/'dmri' path fragment. HCP layout:
    ``<sub>_V<n>_MR/unprocessed/<Series>/[OTHER_FILES/]<file>``; the primary
    images sit directly in ``<Series>``, derived/auxiliary files under
    ``OTHER_FILES``.
    """
    parts = name.split("/")
    if "unprocessed" not in parts:
        return None
    rest = parts[parts.index("unprocessed") + 1 :]
    if len(rest) < 2:
        return None
    series = rest[0]
    filename = rest[-1]
    direct = len(rest) == 2  # file sits directly in the series folder

    # --- Diffusion: emit each AP/PA run with its own image + gradient table. ---
    if series == "Diffusion" and direct:
        m = _DWI_RUN_RE.search(filename)
        if m is not None:
            entities = f"acq-dir{m['ndir']}_dir-{m['pe']}_dwi"
            return _Classified("DWI", "dwi", entities, "." + m["ext"])
        # Single-band references, spin-echo field maps and everything under
        # OTHER_FILES are intentionally dropped: not required by the QSIPrep DWI
        # workflow (opposing-PE TOPUP comes from the AP/PA runs themselves) and
        # historically the cause of image/gradient collisions.
        return None

    # --- Structural: the canonical T1w series image only. Per-echo volumes,
    # RMS, _setter and spin-echo field maps live under OTHER_FILES and are
    # excluded by the `direct` gate; T2w (series startswith "T2w") is skipped. ---
    if series.startswith("T1w") and direct:
        ext = _extract_ext(filename)
        if ext in _T1W_EXTS:
            return _Classified("T1w", "anat", "T1w", ext)
    return None


def _stage_bundle(
    bundle: _HCBundle,
    bids_dir: Path,
    modalities: tuple[str, ...],
    overwrite: bool,
) -> dict[str, int]:
    """Extract one zip into the BIDS tree. Returns per-modality file count."""
    counts: dict[str, int] = {}
    sub_ses = f"sub-{bundle.subject_id}_ses-{bundle.session_id}"
    sub_dir = bids_dir / f"sub-{bundle.subject_id}" / f"ses-{bundle.session_id}"
    with zipfile.ZipFile(bundle.path) as zf:
        # Decide what actually needs extracting *before* paying for integrity
        # verification. _verify_md5 reads the whole zip (often ~1 GB) to hash it,
        # so on a --resume run, bundles whose outputs are all present must not be
        # re-hashed — that turned resume into an all-night re-read of the corpus.
        # Opening the zip only reads its central directory (cheap).
        pending: list[tuple[str, _Classified, Path]] = []
        for member in zf.namelist():
            classified = _classify_member(member)
            if classified is None or classified.modality not in modalities:
                continue
            # Each (modality, run, ext) resolves to a distinct BIDS name, so
            # no member can overwrite another or split image vs gradients.
            dest = (
                sub_dir
                / classified.folder
                / f"{sub_ses}_{classified.entities}{classified.ext}"
            )
            if dest.exists() and not overwrite:
                logger.warning("exists, skipping: %s", dest)
                continue
            pending.append((member, classified, dest))

        if not pending:
            return counts

        # Integrity-gate the archive before extracting any of its members, so
        # every byte written is still verified against the .md5 sidecar.
        if not _verify_md5(bundle.path):
            logger.error("skipping %s due to md5 mismatch", bundle.path.name)
            return counts

        with tempfile.TemporaryDirectory(prefix="hc-stage-") as tmp:
            tmp_path = Path(tmp)
            for member, classified, dest in pending:
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Extract via a tempfile to avoid leaking the internal
                # path layout of the zip into the BIDS tree.
                with zf.open(member) as src, (tmp_path / "member").open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                shutil.move(str(tmp_path / "member"), str(dest))
                counts[classified.modality] = counts.get(classified.modality, 0) + 1
    return counts


def _extract_ext(member_path: str) -> str:
    """Return the BIDS-relevant extension (.nii.gz, .json, .bval, .bvec)."""
    lower = member_path.lower()
    for ext in (".nii.gz", ".nii", ".json", ".bval", ".bvec"):
        if lower.endswith(ext):
            return ext
    return Path(member_path).suffix


def _write_dataset_description(bids_dir: Path) -> None:
    desc = {
        "Name": "HCP-Aging (HCA) — BIDS-ified with bids-flowline",
        "BIDSVersion": "1.8.0",
        "DatasetType": "raw",
        "Authors": ["HCP-Aging consortium"],
        "Acknowledgements": (
            "Data were provided by the Lifespan Human Connectome Project in Aging "
            "(HCP-Aging) study (Bookheimer et al., NeuroImage 2019)."
        ),
    }
    out = bids_dir / "dataset_description.json"
    if not out.exists():
        out.write_text(json.dumps(desc, indent=2))


def _write_participants(bids_dir: Path, subjects: Iterable[str]) -> None:
    """Write a minimal participants.tsv. Demographics belong in clinical/."""
    out = bids_dir / "participants.tsv"
    rows = ["participant_id\tsource_dataset"]
    for sid in sorted(set(subjects)):
        rows.append(f"sub-{sid}\thc")
    out.write_text("\n".join(rows) + "\n")


def _filter_subjects(bundles: list[_HCBundle], subjects_tsv: Path | None) -> list[_HCBundle]:
    if subjects_tsv is None:
        return bundles
    allowed: set[str] = set()
    for line in subjects_tsv.read_text().splitlines():
        token = line.split("\t", 1)[0].strip()
        if not token or token.startswith("#"):
            continue
        # Accept either bare HCA{id} or `sub-HCA{id}`.
        allowed.add(token.removeprefix("sub-"))
    return [b for b in bundles if b.subject_id in allowed]


@dataclass(frozen=True)
class HCHeuristic:
    name: str = "hc"
    default_modalities: tuple[str, ...] = ("T1w", "DWI")

    def list_subjects(self, opts: RunOptions) -> list[str]:
        """Subject ids discoverable under ``opts.raw_root`` (sorted, unique).

        Reuses the same zip-name parsing as :meth:`run`, then applies the
        optional ``--subjects-tsv`` allowlist, so the per-subject streaming
        driver loops over exactly the subjects ``run`` would convert. Returns
        bare ``HCA{id}`` ids (the streaming driver prefixes ``sub-`` as needed).
        """
        zips = sorted(p for p in opts.raw_root.glob("*.zip"))
        bundles = [b for b in (_HCBundle.parse(z) for z in zips) if b is not None]
        bundles = _filter_subjects(bundles, opts.subjects_tsv)
        return sorted({b.subject_id for b in bundles})

    def run(self, opts: RunOptions) -> int:
        log_start(logger, opts)
        zips = sorted(p for p in opts.raw_root.glob("*.zip"))
        bundles = [b for b in (_HCBundle.parse(z) for z in zips) if b is not None]
        if not bundles:
            logger.error(
                "no HC zip bundles found under %s "
                "(expected HCA{7digits}_V{1..4}_MR_Unproc{Struc,Dmri}.zip)",
                opts.raw_root,
            )
            return 1
        bundles = _filter_subjects(bundles, opts.subjects_tsv)
        if not bundles:
            logger.error("subjects-tsv filter excluded every input bundle")
            return 1

        if opts.dry_run:
            for b in bundles:
                logger.info(
                    "would stage sub-%s ses-%s (%s) from %s",
                    b.subject_id,
                    b.session_id,
                    b.bundle,
                    b.path.name,
                )
            log_summary(logger, dry_run=True, converted=len(bundles), unit="bundles")
            return 0

        _write_dataset_description(opts.bids_dir)

        report: dict[str, dict[str, int]] = {}
        for b in bundles:
            key = f"sub-{b.subject_id}_ses-{b.session_id}_{b.bundle}"
            try:
                counts = _stage_bundle(b, opts.bids_dir, opts.modalities, opts.overwrite)
            except (zipfile.BadZipFile, OSError, EOFError) as exc:
                # A corrupt/truncated zip member must not abort the whole run
                # (HCP "Unproc" packages occasionally have bad CRCs). Skip the
                # bundle with a logged error, consistent with md5-mismatch handling.
                logger.error("skipping %s due to extraction error: %s", key, exc)
                counts = {}
            report[key] = counts
            logger.info("staged %s: %s", key, counts)

        _write_participants(opts.bids_dir, (b.subject_id for b in bundles))

        if opts.report_json is not None:
            opts.report_json.parent.mkdir(parents=True, exist_ok=True)
            opts.report_json.write_text(json.dumps(report, indent=2, sort_keys=True))

        successful = sum(1 for counts in report.values() if counts)
        # On a --resume run, already-staged bundles report no new files; treat
        # existing sub-* output as success so a fully-resumed run isn't a fail.
        already_present = any(opts.bids_dir.glob("sub-*"))
        if successful == 0 and not already_present:
            logger.error("no bundles were successfully staged; check md5 sidecars and modality filter")
            return 1
        # Already-staged bundles (resume) report no new files but are not failures.
        failures = sum(1 for counts in report.values() if not counts) if not already_present else 0
        log_summary(logger, converted=successful, total=len(report), unit="bundles", failures=failures)
        return 0


HEURISTIC = HCHeuristic()
