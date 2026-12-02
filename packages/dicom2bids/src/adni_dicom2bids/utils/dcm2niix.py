"""Utilities for dcm2niix conversion and NIfTI handling."""

from __future__ import annotations

import os
import shutil
import subprocess
import logging
from pathlib import Path

import numpy as np
import nibabel as nib


# dcm2niix (conda-forge build) cannot decode JPEG 2000; it then skips those
# slices and still exits 0, writing a silently incomplete volume. Such files are
# decompressed with pydicom+gdcm into a temporary copy first, and any remaining
# "unsupported"/"unable to decode" message fails the conversion.
JPEG2000_SYNTAXES = frozenset(
    {
        "1.2.840.10008.1.2.4.90",  # JPEG 2000 lossless
        "1.2.840.10008.1.2.4.91",  # JPEG 2000
        "1.2.840.10008.1.2.4.92",  # JPEG 2000 Part 2 multi-component lossless
        "1.2.840.10008.1.2.4.93",  # JPEG 2000 Part 2 multi-component
    }
)
SKIPPED_SLICE_MARKERS = ("unsupported transfer syntax", "unable to decode")


def _jpeg2000_files(input_dir: Path) -> list[Path]:
    import pydicom

    found: list[Path] = []
    for path in sorted(p for p in input_dir.rglob("*") if p.is_file()):
        try:
            meta = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=["Modality"]).file_meta
        except Exception:
            continue
        if str(meta.get("TransferSyntaxUID", "")) in JPEG2000_SYNTAXES:
            found.append(path)
    return found


def _decoded_copy(input_dir: Path, jpeg2000: list[Path]) -> Path:
    """Temporary copy of input_dir with JPEG 2000 files decompressed, others symlinked."""
    import tempfile

    import pydicom

    staging = Path(tempfile.mkdtemp(prefix="dcm2niix-decoded-"))
    targets = set(jpeg2000)
    for path in sorted(p for p in input_dir.rglob("*") if p.is_file()):
        destination = staging / path.relative_to(input_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path in targets:
            ds = pydicom.dcmread(str(path))
            ds.decompress()  # lossless re-encoding of the decoded pixels
            ds.save_as(str(destination), enforce_file_format=True)
        else:
            os.symlink(path.absolute(), destination)
    return staging


def run_dcm2niix(
    input_dir: Path,
    output_dir: Path,
    output_fmt: str,
    compress: bool,
    bids_sidecar: bool,
) -> bool:
    """Run dcm2niix with Clinica-compatible flags.

    Returns False (fail closed) when dcm2niix reports slices it could not
    decode, even though it exits 0 in that case.
    """
    dcm2niix_bin = os.environ.get("DICOM2BIDS_DCM2NIIX_BIN", "dcm2niix")
    dcm2niix_verbose = os.environ.get("DICOM2BIDS_DCM2NIIX_VERBOSE", "1")
    dcm2niix_progress = os.environ.get("DICOM2BIDS_DCM2NIIX_PROGRESS", "1")
    log_on_success = os.environ.get("DICOM2BIDS_DCM2NIIX_LOG_ON_SUCCESS", "false").strip().lower() == "true"
    stream_output = os.environ.get("DICOM2BIDS_DCM2NIIX_STREAM", "false").strip().lower() == "true"
    cmd = [
        dcm2niix_bin,
        "-v",
        dcm2niix_verbose,
        "--progress",
        dcm2niix_progress,
        "-w",
        "0",
        "-f",
        output_fmt,
        "-o",
        str(output_dir),
    ]

    if compress:
        cmd.extend(["-z", "y", "-9"])
    else:
        cmd.extend(["-z", "n"])

    if bids_sidecar:
        cmd.extend(["-b", "y", "-ba", "y"])
    else:
        cmd.extend(["-b", "n"])

    jpeg2000 = _jpeg2000_files(Path(input_dir))
    staging: Path | None = None
    source = Path(input_dir)
    if jpeg2000:
        try:
            staging = _decoded_copy(Path(input_dir), jpeg2000)
        except Exception as error:  # no decoder or corrupt data: never convert partially
            logger.error("cannot decode %d JPEG 2000 file(s) in %s: %s", len(jpeg2000), input_dir, error)
            return False
        source = staging
        logger.info("decoded %d JPEG 2000 file(s) from %s before dcm2niix", len(jpeg2000), input_dir)

    logger.info("Executing dcm2niix: %s", " ".join(cmd + [str(source)]))
    try:
        # Always capture: the skipped-slice check below needs the output.
        result = subprocess.run(cmd + [str(source)], capture_output=True, text=True)
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
    if stream_output:
        print(result.stdout, end="")
        print(result.stderr, end="")

    messages = f"{result.stdout}\n{result.stderr}"
    skipped = [
        line.strip()
        for line in messages.splitlines()
        if any(marker in line.lower() for marker in SKIPPED_SLICE_MARKERS)
    ]
    if result.returncode == 0 and skipped:
        logger.error(
            "dcm2niix skipped undecodable input (%d message(s)) input=%s output=%s; first: %s",
            len(skipped),
            input_dir,
            output_dir,
            skipped[0],
        )
        return False
    if result.returncode == 0:
        if log_on_success:
            logger.info("dcm2niix success input=%s output=%s", input_dir, output_dir)
            if result.stdout:
                logger.info("dcm2niix stdout:\n%s", result.stdout.strip())
            if result.stderr:
                logger.info("dcm2niix stderr:\n%s", result.stderr.strip())
        return True

    logger.error(
        "dcm2niix failed (code=%s) input=%s output=%s cmd=%s",
        result.returncode,
        input_dir,
        output_dir,
        " ".join(cmd + [str(source)]),
    )
    if result.stdout:
        logger.error("dcm2niix stdout:\n%s", result.stdout.strip())
    if result.stderr:
        logger.error("dcm2niix stderr:\n%s", result.stderr.strip())

    return False


def center_nifti_origin(input_path: Path, output_path: Path) -> Path:
    """Center NIfTI origin to image center and save as output_path."""
    img = nib.load(str(input_path))
    canonical = nib.as_closest_canonical(img)
    header = canonical.header
    qform = np.zeros((4, 4), dtype=float)
    for i in range(1, 4):
        qform[i - 1, i - 1] = float(header["pixdim"][i])
        qform[i - 1, 3] = -1.0 * float(header["pixdim"][i]) * float(header["dim"][i]) / 2.0
    new_image = nib.Nifti1Image(
        canonical.get_fdata(caching="unchanged"),
        affine=qform,
        header=header,
    )
    if output_path.exists():
        output_path.unlink()
    nib.save(new_image, str(output_path))
    return output_path


def isolate_dicoms(dicom_dir: Path, image_id: str, work_dir: Path) -> Path:
    """Copy DICOMs matching image_id into a temp folder if needed.

    Only isolates when the folder genuinely mixes images, i.e. some filenames
    embed ``image_id`` and others do not (the ADNI1/GO/2/3 ``_S<series>_I<image>``
    naming, where a single physical folder can hold several images). When *no*
    filename embeds ``image_id`` we cannot — and need not — isolate: the ADNI4
    ``*_dataset`` exports (MRI and PET) name files ``..._br_raw_<ts>_<instance>.dcm``
    with no image-id token, carrying the id only in the ``I<image_id>`` ZIP member
    dir, which already holds exactly one image — so the folder is converted as-is.
    (Previously an empty ``image_list`` still tripped isolation, copying zero files
    into the temp dir and failing dcm2niix with "Unable to find any DICOM images".)
    """
    dicom_list = list(dicom_dir.glob("*.dcm"))
    image_list = list(dicom_dir.glob(f"*{image_id}.dcm"))
    if image_list and len(dicom_list) != len(image_list):
        dest_path = work_dir / f"tmp_dcm_folder_{image_id.strip()}"
        if dest_path.exists():
            shutil.rmtree(dest_path)
        dest_path.mkdir(parents=True, exist_ok=True)
        for dcm in dicom_dir.glob(f"*{image_id}*.dcm"):
            shutil.copy(dcm, dest_path)
        return dest_path
    return dicom_dir


def cleanup_tmp_dicom_folder(work_dir: Path, image_id: str) -> None:
    """Remove temp DICOM folder if present."""
    tmp_dir = work_dir / f"tmp_dcm_folder_{image_id.strip()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)


def cleanup_dcm2niix_outputs(output_dir: Path, output_fmt: str) -> None:
    """Remove trigger-delay files and unsupported suffixes from dcm2niix outputs."""
    for trigger_file in output_dir.glob(f"{output_fmt}_t*.*"):
        if "_t" in trigger_file.name:
            parts = trigger_file.name.split("_t")
            if len(parts) > 1 and "." in parts[1]:
                suffix = parts[1].split(".", 1)[1]
                new_name = f"{parts[0]}.{suffix}"
                trigger_file.rename(output_dir / new_name)

    for suffix in ("ADC", "real", "imaginary"):
        for file_path in output_dir.glob(f"*{suffix}*"):
            file_path.unlink(missing_ok=True)

    # dcm2niix appends "_Eq_<n>" for a resliced-to-equidistant derivative it
    # produces alongside the plain-named file when it detects variable
    # inter-slice spacing (see FILENAMING.md). The plain-named file is the
    # geometrically-correct, authoritative volume and is what the pipeline
    # already selects; the "_Eq_" file is a secondary approximation with no
    # BIDS-compliant name, so it's discarded like the other byproducts above
    # rather than left behind as a stray non-BIDS file.
    for file_path in output_dir.glob(f"{output_fmt}_Eq_*.*"):
        file_path.unlink(missing_ok=True)
logger = logging.getLogger(__name__)
