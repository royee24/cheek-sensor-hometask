"""A few public tests. The hidden evaluation is stricter; add your own tests too."""
import struct
import zlib

import numpy as np
import pytest

from pipeline.events import detect_events
from pipeline.qrec import QrecError, Recording, read_qrec
from pipeline.quality import find_dead_channels

P, C, FS = 50, 4, 1000.0


def make_qrec(counters, total_packets, version=1):
    """Write the bytes of a small QREC file. Sample value = 10 * sample_index + channel."""
    idx = np.arange(total_packets * P)
    samples = (10 * idx[:, None] + np.arange(C)[None, :]) % 30000
    head = struct.pack("<4sHHfIHHQ", b"QREC", version, C, FS, len(counters), P, 0, 0)
    out = bytearray(head + struct.pack("<I", zlib.crc32(head)))
    for k in counters:
        out += struct.pack("<I", k) + samples[k * P:(k + 1) * P].astype("<i2").tobytes()
    return bytes(out)


@pytest.fixture
def write(tmp_path):
    def _write(blob):
        path = tmp_path / "x.qrec"
        path.write_bytes(blob)
        return path
    return _write


def test_reads_a_clean_file(write):
    rec = read_qrec(write(make_qrec(range(4), 4)))
    assert rec.fs == FS
    assert rec.samples.shape == (4 * P, C)
    assert rec.n_dropped_packets == 0
    assert rec.samples[7, 2] == 72


def test_dropped_packets_leave_a_gap_and_keep_timing(write):
    rec = read_qrec(write(make_qrec([0, 1, 4, 5], 6)))
    assert rec.n_dropped_packets == 2
    assert rec.samples.shape == (6 * P, C)
    assert np.isnan(rec.samples[2 * P:4 * P]).all()
    assert rec.samples[4 * P, 0] == 10 * 4 * P          # the sample after the gap is at its true time


@pytest.mark.parametrize("damage", ["magic", "crc", "short", "version"])
def test_broken_files_raise_qrec_error(write, damage):
    blob = bytearray(make_qrec(range(4), 4))
    if damage == "magic":
        blob[0:4] = b"XREC"
    elif damage == "crc":
        blob[12] ^= 1
    elif damage == "short":
        blob = blob[:-10]
    elif damage == "version":
        blob = bytearray(make_qrec(range(4), 4, version=3))
    with pytest.raises(QrecError):
        read_qrec(write(bytes(blob)))


def test_dead_channel():
    x = np.random.default_rng(0).normal(size=(1000, C))
    x[:, 2] = -32768
    x[100:150] = np.nan
    assert find_dead_channels(Recording(FS, x, 1)) == [2]


def test_two_bursts_give_two_events():
    rng = np.random.default_rng(1)
    t = np.arange(10_000) / FS
    x = 500 + 20 * rng.normal(size=(len(t), C))
    for start in (2.0, 6.0):
        on = (t >= start) & (t < start + 0.5)
        x[on] += 150 * np.sin(2 * np.pi * 20 * t[on])[:, None]
    events = detect_events(Recording(FS, x, 0))
    assert len(events) == 2
    for (a, b), start in zip(events, (2.0, 6.0)):
        assert abs(a - start) < 0.1 and abs(b - (start + 0.5)) < 0.1
