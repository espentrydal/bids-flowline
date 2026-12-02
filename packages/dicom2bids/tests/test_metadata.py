"""dicom2bids metadata tests."""

import pytest  # type: ignore[import-not-found]

from adni_dicom2bids.metadata.subject_mapper import SubjectMapper
from adni_dicom2bids.metadata.visit_mapper import VisitMapper
from dicom2bids_utils.session_naming import format_bids_session


class TestSubjectMapper:
    """Tests for SubjectMapper."""

    def test_ptid_to_bids(self):
        """Test PTID to BIDS subject ID conversion."""
        assert SubjectMapper.ptid_to_bids("999_S_0001") == "ADNI999S0001"
        assert SubjectMapper.ptid_to_bids("999_S_0002") == "ADNI999S0002"
        assert SubjectMapper.ptid_to_bids("999_S_0015") == "ADNI999S0015"

    def test_bids_to_ptid(self):
        """Test BIDS subject ID to PTID conversion."""
        assert SubjectMapper.bids_to_ptid("ADNI999S0001") == "999_S_0001"
        assert SubjectMapper.bids_to_ptid("sub-ADNI999S0002") == "999_S_0002"

    def test_is_valid_ptid(self):
        """Test PTID validation."""
        assert SubjectMapper.is_valid_ptid("999_S_0001") is True
        assert SubjectMapper.is_valid_ptid("999_S_0002") is True
        assert SubjectMapper.is_valid_ptid("invalid") is False
        assert SubjectMapper.is_valid_ptid("006S0498") is False
        assert SubjectMapper.is_valid_ptid("") is False


class TestVisitMapper:
    """Tests for VisitMapper."""

    def test_viscode_to_bids_session(self):
        """Test VISCODE to BIDS session conversion."""
        assert VisitMapper.viscode_to_bids_session("bl") == "M000"
        assert VisitMapper.viscode_to_bids_session("m06") == "M006"
        assert VisitMapper.viscode_to_bids_session("m24") == "M024"
        assert VisitMapper.viscode_to_bids_session("m120") == "M120"
        assert VisitMapper.viscode_to_bids_session("BL") == "M000"  # Case insensitive

    def test_bids_session_to_viscode(self):
        """Test BIDS session to VISCODE conversion."""
        assert VisitMapper.bids_session_to_viscode("M000") == "bl"
        assert VisitMapper.bids_session_to_viscode("ses-M024") == "m24"
        assert VisitMapper.bids_session_to_viscode("M120") == "m120"

    def test_viscode_to_months(self):
        """Test VISCODE to months conversion."""
        assert VisitMapper.viscode_to_months("bl") == 0
        assert VisitMapper.viscode_to_months("m06") == 6
        assert VisitMapper.viscode_to_months("m24") == 24
        assert VisitMapper.viscode_to_months("sc") == 0  # Screening maps to baseline

    def test_adni4_viscode_variants(self):
        """Test ADNI4 VISCODE variants and phase-prefixed values."""
        assert VisitMapper.viscode_to_months("init") == 0
        assert VisitMapper.viscode_to_months("y1") == 12
        assert VisitMapper.viscode_to_months("4_init") == 0
        assert VisitMapper.viscode_to_months("4_y2") == 24

    def test_invalid_viscode(self):
        """Test handling of invalid VISCODE."""
        with pytest.raises(ValueError):
            VisitMapper.viscode_to_bids_session("invalid")

    def test_is_valid_viscode(self):
        """Test VISCODE validation."""
        assert VisitMapper.is_valid_viscode("bl") is True
        assert VisitMapper.is_valid_viscode("m24") is True
        assert VisitMapper.is_valid_viscode("invalid") is False


class TestSessionNaming:
    """Tests for shared BIDS session naming."""

    def test_format_bids_session(self):
        """Test conversion from month offset to session token."""
        assert format_bids_session(0) == "M000"
        assert format_bids_session(24) == "M024"
        assert format_bids_session(120) == "M120"

    def test_format_bids_session_rejects_negative(self):
        """Negative month offsets are invalid for BIDS sessions."""
        with pytest.raises(ValueError):
            format_bids_session(-1)
