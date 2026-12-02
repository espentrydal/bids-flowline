"""Post-processing modules for BIDS metadata generation."""

from .participants import ParticipantsGenerator
from .sessions import SessionsGenerator

__all__ = ["ParticipantsGenerator", "SessionsGenerator"]
