"""Shared helpers for BIDS session naming."""

from __future__ import annotations

from datetime import date


def format_bids_session(months_from_baseline: int) -> str:
    """Format a month offset as a BIDS session token (e.g., ``M024``)."""
    if months_from_baseline < 0:
        raise ValueError("months_from_baseline must be >= 0")
    return f"M{months_from_baseline:03d}"


def months_between(start_date: date, end_date: date) -> int:
    """Compute whole-month offset from start_date to end_date."""
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date")

    months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
    if end_date.day < start_date.day:
        months -= 1
    return max(months, 0)


def date_to_bids_session(start_date: date, end_date: date) -> str:
    """Map two calendar dates to a canonical BIDS session token."""
    return format_bids_session(months_between(start_date, end_date))
