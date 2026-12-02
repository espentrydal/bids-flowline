"""Map ADNI visit codes (VISCODE) to BIDS session IDs."""

import re

from dicom2bids_utils.session_naming import format_bids_session


class VisitMapper:
    """Map ADNI visit codes to BIDS session IDs."""

    # ADNI VISCODE to months mapping
    VISCODE_MAP: dict[str, int] = {
        # Screening visits (map to baseline)
        "sc": 0,
        "scmri": 0,
        "uns1": 0,  # Unscheduled visit
        # Baseline
        "bl": 0,
        "m0": 0,
        "m00": 0,
        # Follow-up visits
        "m03": 3,
        "m06": 6,
        "m12": 12,
        "m18": 18,
        "m24": 24,
        "m30": 30,
        "m36": 36,
        "m42": 42,
        "m48": 48,
        "m54": 54,
        "m60": 60,
        "m66": 66,
        "m72": 72,
        "m78": 78,
        "m84": 84,
        "m90": 90,
        "m96": 96,
        "m102": 102,
        "m108": 108,
        "m114": 114,
        "m120": 120,
        "m126": 126,
        "m132": 132,
        "m138": 138,
        "m144": 144,
        "m150": 150,
        "m156": 156,
        "m162": 162,
        "m168": 168,
    }

    # Pattern for numeric month codes like 'm90', 'm120'
    MONTH_PATTERN = re.compile(r"^m(\d+)$", re.IGNORECASE)
    YEAR_PATTERN = re.compile(r"^y(\d+)$", re.IGNORECASE)
    PHASE_PREFIX_PATTERN = re.compile(r"^\d+_(.+)$")

    @classmethod
    def normalize_viscode(cls, viscode: str) -> str:
        """Normalize ADNI/ADNI4 VISCODE variants to a canonical token."""
        code = viscode.lower().strip()
        match = cls.PHASE_PREFIX_PATTERN.match(code)
        if match:
            code = match.group(1)
        return code

    @classmethod
    def viscode_to_bids_session(cls, viscode: str) -> str:
        """
        Convert VISCODE/VISCODE2 to BIDS session.

        Examples:
            'bl' -> 'M000'
            'm24' -> 'M024'
            'm120' -> 'M120'

        Args:
            viscode: ADNI visit code

        Returns:
            BIDS session ID in format 'M###'

        Raises:
            ValueError: If viscode cannot be mapped
        """
        months = cls.viscode_to_months(viscode)
        return format_bids_session(months)

    @classmethod
    def bids_session_to_viscode(cls, bids_session: str) -> str:
        """
        Convert BIDS session ID back to VISCODE.

        Examples:
            'M000' -> 'bl'
            'ses-M000' -> 'bl'
            'M024' -> 'm24'
            'M120' -> 'm120'

        Args:
            bids_session: BIDS session ID

        Returns:
            ADNI VISCODE
        """
        # Remove 'ses-' prefix if present
        if bids_session.startswith("ses-"):
            bids_session = bids_session[4:]

        # Extract months from M### format
        if not bids_session.startswith("M"):
            raise ValueError(f"Invalid BIDS session format: {bids_session}")

        months = int(bids_session[1:])

        if months == 0:
            return "bl"
        else:
            return f"m{months:02d}" if months < 100 else f"m{months}"

    @classmethod
    def viscode_to_months(cls, viscode: str) -> int:
        """
        Get the number of months from baseline for a VISCODE.

        Args:
            viscode: ADNI visit code

        Returns:
            Number of months from baseline
        """
        viscode_lower = cls.normalize_viscode(viscode)

        # ADNI3/4 variants that Clinica-style pipelines typically treat as baseline
        if viscode_lower in {"init"}:
            return 0

        if viscode_lower in cls.VISCODE_MAP:
            return cls.VISCODE_MAP[viscode_lower]

        match = cls.MONTH_PATTERN.match(viscode_lower)
        if match:
            return int(match.group(1))

        match = cls.YEAR_PATTERN.match(viscode_lower)
        if match:
            return int(match.group(1)) * 12

        raise ValueError(f"Unknown VISCODE: {viscode}")

    @classmethod
    def is_valid_viscode(cls, viscode: str) -> bool:
        """
        Check if a string is a valid ADNI VISCODE.

        Args:
            viscode: String to validate

        Returns:
            True if valid VISCODE
        """
        try:
            cls.viscode_to_months(viscode)
            return True
        except ValueError:
            return False
