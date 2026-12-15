"""Backwards-compatible re-export of ``dicom2bids_utils.dcm2niix``."""

from __future__ import annotations

import sys

from dicom2bids_utils import dcm2niix as _impl

sys.modules[__name__] = _impl
