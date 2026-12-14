"""Stage 2: clean the signal and find the words."""
from __future__ import annotations

from .qrec import Recording


def detect_events(rec: Recording) -> list[tuple[float, float]]:
    """Return (start_s, end_s) of every word, in seconds from the first sample of the recording."""
    raise NotImplementedError
