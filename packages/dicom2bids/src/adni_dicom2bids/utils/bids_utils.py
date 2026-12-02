"""BIDS validation and utility helpers."""

import logging
from pathlib import Path

from dicom2bids_utils.bids_metadata import write_dataset_files

logger = logging.getLogger(__name__)


def create_dataset_description(
    bids_dir: Path,
    name: str = "ADNI BIDS Dataset",
    bids_version: str = "1.9.0",
) -> None:
    """
    Create dataset_description.json for the BIDS dataset.

    Args:
        bids_dir: BIDS output directory
        name: Dataset name
        bids_version: BIDS specification version
    """
    write_dataset_files(
        bids_dir,
        name=name,
        bids_version=bids_version,
        license_name="ADNI Data Use Agreement",
        authors=["ADNI Investigators"],
        acknowledgements=(
            "Data collection and sharing for this project was funded by the "
            "Alzheimer's Disease Neuroimaging Initiative (ADNI)."
        ),
        how_to_acknowledge=(
            "Follow the ADNI data-use and acknowledgement requirements at "
            "https://adni.loni.usc.edu/"
        ),
        references=["https://adni.loni.usc.edu/", "https://www.alz.org/"],
        source_url="https://adni.loni.usc.edu/",
        readme=_ADNI_README,
    )
    logger.info("Generated ADNI dataset metadata under %s", bids_dir)


def create_readme(bids_dir: Path) -> None:
    """Create README file for the BIDS dataset."""
    (bids_dir / "README").write_text(_ADNI_README, encoding="utf-8")
    logger.info("Generated %s", bids_dir / "README")


_ADNI_README = """\
# ADNI BIDS Dataset

This dataset was converted from the Alzheimer's Disease Neuroimaging Initiative (ADNI)
using the repository's cohort-aware dicom2bids converter and dcm2niix.

## Data Use Agreement

Use of ADNI data is subject to the ADNI Data Use Agreement. Please visit
https://adni.loni.usc.edu/ for more information.

## Acknowledgements

Data collection and sharing for this project was funded by the Alzheimer's Disease
Neuroimaging Initiative (ADNI) (National Institutes of Health Grant U01 AG024904)
and DOD ADNI (Department of Defense award number W81XWH-12-2-0012).

## Citation

Please cite ADNI according to the guidelines at:
https://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf
"""


def validate_bids_name(name: str) -> bool:
    """
    Validate that a string is a valid BIDS name component.

    BIDS names must be alphanumeric (no special characters except hyphen).
    """
    import re

    return bool(re.match(r"^[a-zA-Z0-9]+$", name))


def sanitize_bids_value(value: str) -> str:
    """
    Sanitize a value for use in BIDS filenames.

    Removes or replaces invalid characters.
    """
    import re

    # Replace common separators with nothing
    value = value.replace("_", "").replace("-", "").replace(" ", "")
    # Remove any remaining non-alphanumeric characters
    value = re.sub(r"[^a-zA-Z0-9]", "", value)
    return value
