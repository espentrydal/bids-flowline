"""Unified DICOM → BIDS converter with per-dataset heuristics.

This package is the v0.2 entry point. It dispatches `dicom2bids run
--dataset <name>` to a per-dataset heuristic module under
`dicom2bids.heuristics.<name>`. The legacy per-dataset packages
(`adni_dicom2bids`, `acid_dicom2bids`, etc.) remain installable and
are wrapped by the corresponding heuristic modules.
"""

__version__ = "0.2.0"
