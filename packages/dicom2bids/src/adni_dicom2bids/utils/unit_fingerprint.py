"""Backwards-compatible re-export of ``dicom2bids_utils.unit_fingerprint``."""

from __future__ import annotations

import sys

from dicom2bids_utils import unit_fingerprint as _impl

sys.modules[__name__] = _impl
