"""Stage 1: per-recording quality checks."""
from __future__ import annotations

from .qrec import Recording


def find_dead_channels(rec: Recording) -> list[int]:
    """Return the indices of channels that hold one constant value for the whole recording."""
    raise NotImplementedError
