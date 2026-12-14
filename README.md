# Home task: cheek-sensor recordings (2 hours)

A practice home task for a student software-engineering role on a team that builds
**silent-speech** wearables: a small sensor on the cheek picks up the muscle movement of words
that are mouthed but not spoken aloud. The data here is simulated, but it behaves like real
pilot data. It comes from a logger that drops packets, has glitches and disconnects, and
from people who all look different on the sensor.

You will build the small tool the algorithms team asked for (memo below). Python 3.10+,
`numpy`, `scipy`, `scikit-learn`. Internet search and documentation are fine; AI assistants
and other people are not.

*This is an independent practice exercise. It is not an official task of any company.*

---

## 1. The request from the algorithms team

> Hi, and welcome!
>
> We ran a pilot with the new cheek sensor: several participants, a few sessions each. In
> every session the participant silently mouthed the words from a short list, each word
> twice, in random order, with a rest between words. (We had the word list on paper and
> lost it. We think there were between 3 and 6 different words.)
>
> Before we can train anything we need three things, and we'd love a script for them:
>
> 1. **Which files can we use?** The logger sometimes writes broken files. For every file
>    we want to know if it is readable, how many packets were dropped, and which channels
>    were disconnected.
> 2. **When was each word?** Start and end of every word, in seconds from the first sample
>    of the recording. We cut training windows by these times, so timing must stay correct
>    *after* dropped packets too.
> 3. **Which events are the same word?** Group the events so that repetitions of the same
>    word get the same group id, across all files and all participants. Then we can label
>    a group with one click instead of hundreds of single events.
>
> What we know about the sensor and the data:
>
> - 4 channels, sampled at 1 kHz, int16. Each channel is a different spot on the cheek/jaw.
> - Big DC offsets and slow drift (well under 1 Hz). The absolute level means nothing.
> - Muscle activity during a word is roughly in the **5–50 Hz** band. At rest it is noise.
> - The ADC sometimes produces **single-sample glitches**, much larger than any real signal.
> - A channel can **disconnect**: it then reads one constant value for the whole file.
> - Some words contain a **short pause inside them** (up to about 0.2 s). That is still one
>   word, not two.
> - Between words there is **at least 1 s** of rest.
> - **Gain varies a lot** between people and strap positions. The same word can be twice
>   as strong on one person as on another, and the ratio differs per channel.
>
> We hand-labelled the files in `data/public/` so you can check yourself. We will run your
> script on **new participants** that we have not shared (a bit noisier, too), so please
> don't tune to the edge.
>
> Thanks! The algo team

---

## 2. What is in the repo

```
README.md          this file
run.py             entry point: python run.py --data data/public --out out   (don't change)
evaluate.py        scores your output: python evaluate.py --pred out --truth data/public
pipeline/
  qrec.py          Stage 1: file reader                 <- you write this
  quality.py       Stage 1: dead-channel check          <- you write this
  events.py        Stage 2: event detection             <- you write this
  cluster.py       Stage 3: grouping the events         <- you write this
tests/             a few public tests:  python -m pytest
data/public/       26 recordings (*.qrec), recordings.csv (who/which session),
                   labels.csv and quality_truth.csv (the team's hand labels)
NOTES.md           your short reply to the algo team    <- you write this
```

Setup:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
python run.py --data data/public --out out
python evaluate.py --pred out --truth data/public
```

`run.py` skips any stage that still raises `NotImplementedError`, so you can score
partial work at any time.

---

## 3. The QREC file format (version 1)

All numbers are **little-endian**. A file is a 32-byte header followed by packets.

**Header (32 bytes)**

| Offset | Type | Field | Notes |
|---|---|---|---|
| 0 | 4 bytes | `magic` | always `b"QREC"` |
| 4 | uint16 | `version` | only version `1` is supported |
| 6 | uint16 | `n_channels` | |
| 8 | float32 | `sample_rate_hz` | |
| 12 | uint32 | `n_packets` | packets actually stored in this file |
| 16 | uint16 | `samples_per_packet` | |
| 18 | uint16 | reserved | 0 |
| 20 | uint64 | `start_time_us` | Unix time of sample 0, microseconds (not needed for the task) |
| 28 | uint32 | `header_crc` | `zlib.crc32` of header bytes 0–27 |

**Packets.** Each packet is a `uint32 packet_counter`, then `samples_per_packet ×
n_channels` int16 values, interleaved by sample: `s0c0, s0c1, s0c2, s0c3, s1c0, s1c1, …`.

The device numbers its packets 0, 1, 2, … in the order it records them. A packet that
was **dropped** is simply missing from the file: its counter value never appears. Packet
`k` holds samples `k·P … k·P + P − 1`, where `P = samples_per_packet`.

**A file is valid only if all of these hold.** Otherwise it is unreadable:

1. the magic is `QREC`,
2. the header CRC matches,
3. the version is 1,
4. the file size is exactly `32 + n_packets · (4 + 2 · P · n_channels)` bytes,
5. the packet counters are strictly increasing.

---

## 4. The stages

The times are a guide for a 2-hour session; they add up to 2 h including reading.

### Stage 1: reader and file quality (about 35 min, 30 points)

Write `read_qrec(path)` in `pipeline/qrec.py`. It returns a `Recording` with:

- `samples`: a float array of shape `(n_samples, n_channels)`. Row `i` is the sample
  taken at time `i / fs`. Rows of dropped packets are `NaN`. Missing packets must leave
  a gap and must not shift the samples that follow.
- `n_dropped_packets`: the number of counters missing between the first and the last
  packet in the file.
- It raises `QrecError` for any file that breaks the rules above. It never crashes with
  a different exception.

Also write `find_dead_channels(rec)` in `pipeline/quality.py`.

### Stage 2: find the words (about 40 min, 40 points)

Write `detect_events(rec)` in `pipeline/events.py`. It returns a list of
`(start_s, end_s)`, one per word. Read the memo again; most of it is about this stage.
An event counts as found when it overlaps a labelled word with IoU ≥ 0.5 (intersection
over union of the two time intervals). Score: F1 over all events.

### Stage 3: group the words (about 25 min, 30 points)

Write `assign_clusters(items)` in `pipeline/cluster.py`. It receives every detected
event from every readable file, and returns one integer group id per event. You choose
the number of groups. Score: adjusted Rand index (ARI) between your ids and the true
words. Group ids are arbitrary; only which events share an id matters.

### Your reply to the team (about 10 min)

Fill in `NOTES.md`: 5–10 lines, written for the algo team, not for a grader.

---

## 5. What you hand in, and how it is judged

Hand in the repo with the four `pipeline/` files and `NOTES.md` filled in. Keep
`run.py` unchanged, and keep `python run.py --data <folder> --out <folder>` working
and under 2 minutes.

| Part | Weight | How |
|---|---|---|
| Score on the **hidden** participants | 60% | `evaluate.py` as above, on data you have not seen |
| Code | 25% | readable, small functions, errors handled where they should be, a test or two of your own |
| `NOTES.md` | 15% | clear, honest, useful to the algo team |

There is no single right method. A simple method that you can explain beats a clever
one that you can't. Partial solutions are scored too.

---

## 6. Hints (read only if stuck)

<details><summary>Stage 1</summary>

`struct.unpack_from("<4sHHfIHHQ", data)` reads the first 28 header bytes. `np.frombuffer`
with a structured dtype (a `uint32` counter followed by an `int16` block) reads all
packets in one go. Make the full-length array first, fill it with NaN, then put each
packet at row `counter · P`.
</details>

<details><summary>Stage 2</summary>

Fill the NaN gaps (interpolating is fine), remove glitches (a short median filter is
fine), and keep only the 5–50 Hz band (`scipy.signal.butter` + `sosfiltfilt`, or subtract
a moving average for a rough high-pass). Then smooth the signal energy over about 0.1 s,
compare it with a threshold relative to *this recording's own* noise level (for example a
multiple of the median), and turn the runs above the threshold into intervals. Join
intervals separated by less than the in-word pause, and drop tiny ones.
</details>

<details><summary>Stage 3</summary>

Describe each event by a few numbers that don't depend on amplitude: its duration, the
*share* of the energy on each channel, and a frequency measure (for example the
dominant frequency of the first half and of the second half). Standardize the features
and run `sklearn.cluster.KMeans`. To choose the number of groups, try several and compare
`sklearn.metrics.silhouette_score`.
</details>
