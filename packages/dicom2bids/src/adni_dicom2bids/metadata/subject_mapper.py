"""Map ADNI subject IDs (PTID) to BIDS-compliant subject IDs."""


class SubjectMapper:
    """Map ADNI PTID to BIDS subject IDs and vice versa."""

    @staticmethod
    def ptid_to_bids(ptid: str) -> str:
        """
        Convert PTID to BIDS subject ID.

        Examples:
            '999_S_0001' -> 'ADNI999S0001'
            '999_S_0002' -> 'ADNI999S0002'

        Args:
            ptid: ADNI participant ID in format XXX_S_YYYY

        Returns:
            BIDS-compliant subject ID with ADNI prefix
        """
        cleaned = ptid.replace("_", "")
        return f"ADNI{cleaned}"

    @staticmethod
    def bids_to_ptid(bids_subject: str) -> str:
        """
        Convert BIDS subject ID back to PTID.

        Examples:
            'ADNI999S0001' -> '999_S_0001'
            'sub-ADNI999S0001' -> '999_S_0001'

        Args:
            bids_subject: BIDS subject ID (with or without 'sub-' prefix)

        Returns:
            Original ADNI PTID format XXX_S_YYYY
        """
        # Remove 'sub-' prefix if present
        if bids_subject.startswith("sub-"):
            bids_subject = bids_subject[4:]

        # Remove 'ADNI' prefix
        raw = bids_subject.replace("ADNI", "")

        # Format: XXXSYYYY -> XXX_S_YYYY
        # The format is: 3 digits + 'S' + 4 digits
        return f"{raw[:3]}_S_{raw[4:]}"

    @staticmethod
    def is_valid_ptid(ptid: str) -> bool:
        """
        Check if a string is a valid ADNI PTID.

        Args:
            ptid: String to validate

        Returns:
            True if valid PTID format (XXX_S_YYYY)
        """
        if not ptid or len(ptid) != 10:
            return False

        parts = ptid.split("_")
        if len(parts) != 3:
            return False

        return (
            len(parts[0]) == 3
            and parts[0].isdigit()
            and parts[1] == "S"
            and len(parts[2]) == 4
            and parts[2].isdigit()
        )
