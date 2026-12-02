"""Reusable stage runners, config validation, and scaffolding for BIDS datasets."""

from __future__ import annotations

from .config import DatasetConfig, StreamingConfig, load_dataset_config, validate_dataset_config

__version__ = "0.1.0"

__all__ = [
    "DatasetConfig",
    "StreamingConfig",
    "__version__",
    "load_dataset_config",
    "validate_dataset_config",
]
