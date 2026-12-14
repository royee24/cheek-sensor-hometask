"""Command-line entry point. You should not need to change this file.

    python run.py --data data/public --out out

Reads every recording listed in <data>/recordings.csv and writes
<out>/quality_report.csv and <out>/events.csv. Stages that are not
implemented yet are skipped, so partial work still produces output.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from pipeline import cluster, events, quality
from pipeline.qrec import QrecError, read_qrec


def optional(stage, func, *args):
    """Call func; return None (and say so once) if that stage is not implemented yet."""
    try:
        return func(*args)
    except NotImplementedError:
        if stage not in optional.reported:
            optional.reported.add(stage)
            print(f"[skip] {stage} is not implemented yet")
        return None


optional.reported = set()


def main(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "recordings.csv", newline="") as f:
        recording_ids = [row["recording_id"] for row in csv.DictReader(f)]

    quality_rows, found = [], []          # found: (recording_id, recording, start_s, end_s)
    for rec_id in recording_ids:
        try:
            rec = read_qrec(data_dir / f"{rec_id}.qrec")
        except QrecError as err:
            print(f"{rec_id}: unreadable ({err})")
            quality_rows.append((rec_id, "unreadable", "", ""))
            continue
        except NotImplementedError:
            print("[stop] stage 1 (read_qrec) is not implemented yet: start there")
            return
        dead = optional("stage 1 (dead channels)", quality.find_dead_channels, rec) or []
        quality_rows.append((rec_id, "ok", rec.n_dropped_packets, ";".join(map(str, dead))))
        for start_s, end_s in optional("stage 2 (events)", events.detect_events, rec) or []:
            found.append((rec_id, rec, start_s, end_s))

    ids = optional("stage 3 (clustering)", cluster.assign_clusters, [(r, a, b) for _, r, a, b in found])
    ids = ids if ids is not None else [""] * len(found)
    event_rows = [(rec_id, f"{a:.3f}", f"{b:.3f}", cid) for (rec_id, _, a, b), cid in zip(found, ids)]

    for name, header, rows in (
        ("quality_report.csv", ("recording_id", "status", "n_dropped_packets", "dead_channels"), quality_rows),
        ("events.csv", ("recording_id", "start_s", "end_s", "cluster"), event_rows),
    ):
        with open(out_dir / name, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    print(f"wrote {len(quality_rows)} quality rows and {len(event_rows)} events to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with recordings.csv and *.qrec files")
    parser.add_argument("--out", type=Path, required=True, help="folder for the two output CSV files")
    args = parser.parse_args()
    main(args.data, args.out)
