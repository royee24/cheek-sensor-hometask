"""Score a results folder against ground truth.

    python evaluate.py --pred out --truth data/public

`--pred` holds your quality_report.csv and events.csv, `--truth` holds
quality_truth.csv and labels.csv. The same metrics are used on the hidden data.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import adjusted_rand_score

IOU_THRESHOLD = 0.5
F1_FOR_FULL_MARKS = 0.90
ARI_FOR_FULL_MARKS = 0.75


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def channel_set(text):
    return {int(tok) for tok in (text or "").replace(",", ";").split(";") if tok.strip()}


def score_quality(pred_rows, truth_rows):
    """Stage 1: status of every file, dropped-packet count and dead channels of the readable ones."""
    pred = {r["recording_id"]: r for r in pred_rows or []}
    readable = [r for r in truth_rows if r["status"] == "ok"]
    status_ok = dropped_ok = dead_ok = 0
    for t in truth_rows:
        p = pred.get(t["recording_id"])
        if p is None:
            continue
        status_ok += (p.get("status") or "").strip() == t["status"]
        if t["status"] != "ok":
            continue
        try:
            dropped_ok += int(float(p.get("n_dropped_packets") or -1)) == int(t["n_dropped_packets"])
            dead_ok += channel_set(p.get("dead_channels")) == channel_set(t["dead_channels"])
        except ValueError:
            pass
    return {
        "status_acc": status_ok / len(truth_rows),
        "dropped_acc": dropped_ok / len(readable),
        "dead_acc": dead_ok / len(readable),
    }


def iou(a, b):
    inter = min(a[1], b[1]) - max(a[0], b[0])
    union = max(a[1], b[1]) - min(a[0], b[0])
    return max(inter, 0.0) / union if union > 0 else 0.0


def group_events(rows):
    by_rec = defaultdict(list)
    for r in rows or []:
        try:
            label = r.get("word", r.get("cluster")) or ""
            by_rec[r["recording_id"]].append((float(r["start_s"]), float(r["end_s"]), label.strip()))
        except (KeyError, ValueError):
            continue
    return by_rec


def score_events(pred_rows, truth_rows):
    """Stages 2+3: one-to-one matching at IoU >= 0.5, then F1, and cluster agreement on the matches."""
    pred, truth = group_events(pred_rows), group_events(truth_rows)
    n_pred = sum(len(v) for v in pred.values())
    n_truth = sum(len(v) for v in truth.values())
    matched = 0
    true_words, pred_clusters = [], []
    for rec_id, t_events in truth.items():
        pairs = sorted(
            ((iou(t, p), i, j) for i, t in enumerate(t_events) for j, p in enumerate(pred.get(rec_id, []))),
            reverse=True,
        )
        used_t, used_p = set(), set()
        for score, i, j in pairs:
            if score < IOU_THRESHOLD:
                break
            if i in used_t or j in used_p:
                continue
            used_t.add(i)
            used_p.add(j)
            matched += 1
            true_words.append(t_events[i][2])
            pred_clusters.append(pred[rec_id][j][2])
    precision = matched / n_pred if n_pred else 0.0
    recall = matched / n_truth if n_truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if matched else 0.0
    has_clusters = any(c != "" for c in pred_clusters)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ari": adjusted_rand_score(true_words, pred_clusters) if has_clusters and matched > 1 else 0.0,
        "purity": purity(true_words, pred_clusters) if has_clusters else 0.0,
        "n_clusters": len(set(pred_clusters)) if has_clusters else 0,
        "n_matched": matched,
    }


def purity(true_words, clusters):
    """Fraction of events whose cluster's majority word is their own word."""
    by_cluster = defaultdict(list)
    for w, c in zip(true_words, clusters):
        by_cluster[c].append(w)
    return sum(max(ws.count(w) for w in set(ws)) for ws in by_cluster.values()) / len(true_words)


def evaluate(pred_dir, truth_dir):
    pred_dir, truth_dir = Path(pred_dir), Path(truth_dir)
    q = score_quality(read_rows(pred_dir / "quality_report.csv"), read_rows(truth_dir / "quality_truth.csv"))
    e = score_events(read_rows(pred_dir / "events.csv"), read_rows(truth_dir / "labels.csv"))
    stage1 = 10 * q["status_acc"] + 12 * q["dropped_acc"] + 8 * q["dead_acc"]
    stage2 = 40 * min(1.0, e["f1"] / F1_FOR_FULL_MARKS)
    stage3 = 30 * min(1.0, max(0.0, e["ari"] / ARI_FOR_FULL_MARKS))
    return {**q, **e, "stage1": stage1, "stage2": stage2, "stage3": stage3, "total": stage1 + stage2 + stage3}


def format_report(r):
    return "\n".join([
        f"Stage 1  loader + quality  {r['stage1']:5.1f} / 30   "
        f"status {r['status_acc']:.0%}, dropped packets {r['dropped_acc']:.0%}, dead channels {r['dead_acc']:.0%}",
        f"Stage 2  event detection   {r['stage2']:5.1f} / 40   "
        f"F1 {r['f1']:.3f} (precision {r['precision']:.3f}, recall {r['recall']:.3f})",
        f"Stage 3  clustering        {r['stage3']:5.1f} / 30   "
        f"ARI {r['ari']:.3f}, purity {r['purity']:.3f}, {r['n_clusters']} clusters "
        f"over {r['n_matched']} matched events",
        f"TOTAL                      {r['total']:5.1f} / 100",
    ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--truth", required=True)
    a = ap.parse_args()
    print(format_report(evaluate(a.pred, a.truth)))
