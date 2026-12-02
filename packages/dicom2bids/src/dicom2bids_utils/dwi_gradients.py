"""Structural gradient eligibility for diffusion series, not b0-only fieldmaps.

Only files classified as DWI are checked. The threshold matches the approved
QSIPrep b0 convention; signs of valid vectors are never summed or changed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import struct
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

B0_THRESHOLD = 100
MAX_GRADIENT_BYTES = 1024 * 1024


class DWIGradientError(ValueError):
    def __init__(self, result: dict):
        self.result = result
        self.reason = result["reason_code"]
        super().__init__(result["reason"])


def gradient_qc(shape: tuple, bval_text: str, bvec_text: str) -> dict:
    result = {"eligible": False, "reason": None, "reason_code": None,
              "image_shape": list(shape), "b0_threshold": B0_THRESHOLD}
    def reject(code, message):
        return {**result, "reason_code": code, "reason": message}
    try:
        bvals = [float(value) for value in bval_text.split()]
        bvecs = [[float(value) for value in row.split()]
                 for row in bvec_text.splitlines() if row.strip()]
    except ValueError:
        return reject("dwi_malformed_gradients", "malformed gradients")
    result.update(bval_count=len(bvals), bvec_shape=[len(bvecs), len(bvecs[0]) if bvecs else 0])
    if len(shape) != 4 or any(size <= 0 for size in shape) or shape[-1] < 2:
        return reject("dwi_invalid_dimensions", "DWI must be a multi-volume 4D image")
    if len(bvals) != shape[-1] or len(bvecs) != 3 or any(len(row) != shape[-1] for row in bvecs):
        return reject("dwi_gradient_count_mismatch", "DWI/bval/bvec dimensions mismatch")
    if not all(math.isfinite(value) for value in bvals + [v for row in bvecs for v in row]):
        return reject("dwi_nonfinite_gradients", "nonfinite gradients")
    if any(value < 0 for value in bvals):
        return reject("dwi_negative_bvals", "negative b-values")
    if not any(value > 0 for value in bvals):
        return reject("dwi_all_zero_bvals", "all-zero b-values")
    diffusion = [i for i, value in enumerate(bvals) if value > B0_THRESHOLD]
    if not diffusion:
        return reject("dwi_no_diffusion_volumes", "no diffusion-weighted volumes above the QSIPrep b0 threshold")
    if any(all(row[i] == 0 for row in bvecs) for i in diffusion):
        return reject("dwi_zero_diffusion_bvec", "zero b-vector for diffusion-weighted volume")
    return {**result, "eligible": True}


def nifti_shape(handle) -> tuple[int, ...]:
    """Read a NIfTI-1/2 header without loading image arrays."""
    header = handle.read(4)
    if len(header) != 4:
        raise ValueError("truncated NIfTI header")
    little = struct.unpack("<i", header)[0]
    endian = "<" if little in (348, 540) else ">"
    size = struct.unpack(endian + "i", header)[0]
    if size not in (348, 540):
        raise ValueError("invalid NIfTI header size")
    header += handle.read(size - 4)
    if len(header) != size:
        raise ValueError("truncated NIfTI header")
    dims = struct.unpack(endian + ("8h" if size == 348 else "8q"), header[40:56] if size == 348 else header[16:80])
    if not 1 <= dims[0] <= 7:
        raise ValueError("invalid NIfTI dimension count")
    return tuple(dims[1:dims[0] + 1])


def _failure(code: str, reason: str) -> dict:
    return {"eligible": False, "reason_code": code, "reason": reason}


def validate_dwi_files(image: Path) -> dict:
    extension = ".nii.gz" if image.name.endswith(".nii.gz") else ".nii"
    base = image.with_name(image.name.removesuffix(extension))
    companions = [base.with_suffix(ext) for ext in (".bval", ".bvec")]
    if not all(path.is_file() for path in companions):
        return _failure("dwi_missing_gradients", "missing gradient companions")
    if any(path.stat().st_size > MAX_GRADIENT_BYTES for path in companions):
        return _failure("dwi_malformed_gradients", "unexpectedly large gradient file")
    try:
        opener = gzip.open if extension == ".nii.gz" else open
        with opener(image, "rb") as handle:
            shape = nifti_shape(handle)
    except (ValueError, EOFError, gzip.BadGzipFile) as error:
        return _failure("dwi_invalid_nifti", str(error))
    try:
        return gradient_qc(shape, *(path.read_text(encoding="utf-8") for path in companions))
    except UnicodeError:
        return _failure("dwi_malformed_gradients", "gradient text is not UTF-8")


def archive_gradient_qc(archive: Path, stems: set[str] | None = None) -> dict[str, dict]:
    """Stream classified DWI headers/gradients; imported archives stay untouched."""
    payloads = {stem: {} for stem in sorted(stems or set())}
    seen = set()
    with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        with tarfile.open(fileobj=process.stdout, mode="r|") as stream:
            for member in stream:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                    raise ValueError(f"unsafe archive member: {member.name}")
                if path.parts[:2] == ("data", "bids"):
                    path = PurePosixPath(*path.parts[2:])
                ext = next((ext for ext in (".nii.gz", ".nii", ".bval", ".bvec") if path.name.endswith(ext)), None)
                if path.parent.name != "dwi" or not ext or not path.name.removesuffix(ext).endswith("_dwi"):
                    continue  # b0-only fmap/epi and other modalities are not diffusion series
                stem = path.as_posix().removesuffix(ext)
                if stems is not None and stem not in stems:
                    continue
                name = path.as_posix()
                if not member.isfile() or name in seen:
                    raise ValueError(f"invalid or duplicate DWI member: {name}")
                seen.add(name)
                values = payloads.setdefault(stem, {})
                handle = stream.extractfile(member)
                assert handle is not None
                if ext in (".nii", ".nii.gz"):
                    if "shape" in values:
                        raise ValueError(f"multiple images for DWI series: {stem}")
                    try:
                        if ext == ".nii.gz":
                            with gzip.GzipFile(fileobj=handle) as image:
                                values["shape"] = nifti_shape(image)
                        else:
                            values["shape"] = nifti_shape(handle)
                    except (ValueError, EOFError, gzip.BadGzipFile) as error:
                        values["header_error"] = str(error)
                else:
                    if member.size > MAX_GRADIENT_BYTES:
                        raise ValueError(f"unexpectedly large gradient file: {name}")
                    values[ext] = handle.read().decode("utf-8")
        process.stdout.close()
        if process.wait():
            raise ValueError(f"cannot decompress {archive}")
    results = {}
    for stem, values in sorted(payloads.items()):
        if "header_error" in values:
            results[stem] = _failure("dwi_invalid_nifti", values["header_error"])
        elif not {"shape", ".bval", ".bvec"} <= values.keys():
            results[stem] = _failure("dwi_missing_gradients", "missing gradient companions")
        else:
            results[stem] = gradient_qc(values["shape"], values[".bval"], values[".bvec"])
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bids-dir", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    args = parser.parse_args()
    if not args.subject.startswith("sub-") or Path(args.subject).name != args.subject:
        parser.error("subject must be a single sub-* identifier")
    root = args.bids_dir / args.subject
    images = sorted(set(root.glob("ses-*/dwi/*_dwi.nii.gz")) | set(root.glob("ses-*/dwi/*_dwi.nii")))
    if not images:
        print("No classified DWI images found", file=sys.stderr)
        return 1
    failed = False
    for image in images:
        result = validate_dwi_files(image)
        if not result["eligible"]:
            failed = True
            print(json.dumps({"path": image.relative_to(args.bids_dir).as_posix(), **result}), file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
