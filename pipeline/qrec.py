"""Stage 1: reader for the QREC v1 binary format (see README.md, section 3)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class QrecError(Exception):
    """Raised when a file is not a valid QREC v1 recording."""


@dataclass
class Recording:
    fs: float                 # sample rate, Hz
    samples: np.ndarray       # float, shape (n_samples, n_channels); NaN where a packet was dropped
    n_dropped_packets: int    # counters missing between the first and the last packet in the file


def read_qrec(path) -> Recording:
    """Parse one .qrec file. Raise QrecError if any validity rule is broken.

    Row i of `samples` is the sample taken at time i / fs, so dropped packets
    leave NaN rows instead of shifting everything after them.
    """
    raise NotImplementedError
