"""Stage 3: group the detected events so that repetitions of the same word share a group id."""
from __future__ import annotations

from .qrec import Recording


def assign_clusters(items: list[tuple[Recording, float, float]]) -> list[int]:
    """Return one group id per (recording, start_s, end_s) item.

    The items come from all readable files of all participants, so the same word
    must get the same id everywhere.
    """
    raise NotImplementedError
