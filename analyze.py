"""Summarise run_eval.py results: accuracy per configuration and readout, by question type, with clip-level
bootstrap confidence intervals, plus the bias diagnostics from the baseline write-up.

    uv run analyze.py experiments/results.csv [more.csv ...] [--by type] [--readouts generate choice perm contrast]
"""
import argparse
import csv
from collections import defaultdict

import numpy as np

TEMPORAL = {"order_letter", "order_named", "order_open", "start_end"}
READOUTS = ["generate", "choice", "calibrated", "perm", "contrast", "pipeline"]


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                r.setdefault("selector", "uniform")
                r.setdefault("view", "squash")
                r.setdefault("pred_generate", r.get("pred", ""))
                rows.append(r)
    return rows


def add_calibrated(rows):
    """pred_calibrated: for yes/no questions, answer yes when log P(yes) - log P(no) is above a threshold
    learned on the OTHER clips of the same configuration (leave-one-clip-out); other questions keep
    pred_choice. Undoes the yes-bias without fitting a clip to its own answers."""
    import json

    groups = defaultdict(list)
    for r in rows:
        r["pred_calibrated"] = r.get("pred_choice", "")
        if r["choices"] == "yes|no" and r.get("scores"):
            s = json.loads(r["scores"])
            r["_margin"] = s[0] - s[1]
            groups[config(r)].append(r)
    for rs in groups.values():
        for clip in {r["clip"] for r in rs}:
            train = [r for r in rs if r["clip"] != clip]
            if not train:
                continue
            cands = sorted({r["_margin"] for r in train}) + [min(r["_margin"] for r in train) - 1]
            best = max(cands, key=lambda t: (np.mean([(r["_margin"] > t) == (r["answer"] == "yes") for r in train]), -abs(t)))
            for r in rs:
                if r["clip"] == clip:
                    r["pred_calibrated"] = "yes" if r["_margin"] > best else "no"


def add_pipeline(rows, temporal_csvs):
    """pred_pipeline, the combination that helped: start/end grounding (from run_temporal.py results) for
    start/end questions; the backwards-clip contrast for other time-direction questions; the calibrated
    threshold for yes/no; the best-scoring allowed answer otherwise. Chosen after looking at these same
    questions, so it is an in-sample estimate."""
    grounded = {}
    for path in temporal_csvs:
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["program"] == "start_end":
                    grounded[(r["selector"], r["budget"], r["view"], r["clip"], r["question"])] = r["pred_temporal"]
    for r in rows:
        key = (r["selector"], r["budget"], r["view"], r["clip"], r["question"])
        if key in grounded:
            r["pred_pipeline"] = grounded[key]
        elif r.get("time_directional") == "1":
            r["pred_pipeline"] = r["pred_contrast"]
        elif r["choices"] == "yes|no":
            r["pred_pipeline"] = r["pred_calibrated"]
        else:
            r["pred_pipeline"] = r["pred_choice"]


def config(r):
    return (r["selector"], int(r["budget"]), r["view"], r.get("model", ""))


def acc(rows, readout):
    return np.mean([r[f"pred_{readout}"] == r["answer"] for r in rows]) if rows else float("nan")


def bootstrap(rows, readout, n=2000, seed=0):
    """95% interval for accuracy, resampling clips (questions about one clip are not independent)."""
    by = defaultdict(list)
    for r in rows:
        by[r["clip"]].append(r[f"pred_{readout}"] == r["answer"])
    clips = list(by.values())
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        pick = rng.integers(0, len(clips), len(clips))
        v = np.concatenate([clips[i] for i in pick])
        stats.append(v.mean())
    return np.percentile(stats, [2.5, 97.5])


def pair_consistency(rows, readout):
    """Order questions asked in both option orders: how many pairs are right both times."""
    groups = defaultdict(list)
    for r in rows:
        if r["type"] in ("order_letter", "order_named"):  # the two orders use the same words, permuted
            words = tuple(sorted(r["question"].lower().replace("?", " ").replace(".", " ").split()))
            groups[(r["clip"], r["type"], words)].append(r[f"pred_{readout}"] == r["answer"])
    pairs = [g for g in groups.values() if len(g) == 2]
    return sum(all(g) for g in pairs), len(pairs)


def yes_rate(rows, readout):
    yn = [r for r in rows if r["choices"] == "yes|no"]
    return np.mean([r[f"pred_{readout}"] == "yes" for r in yn]) if yn else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--readouts", nargs="+", default=None)
    p.add_argument("--by", choices=["type", "clip"], default=None)
    p.add_argument("--temporal", nargs="*", default=[], help="run_temporal.py results, for the pipeline readout")
    args = p.parse_args()
    rows = load(args.csv)
    if "pred_choice" in rows[0]:
        add_calibrated(rows)
        add_pipeline(rows, args.temporal)
    readouts = args.readouts or [x for x in READOUTS if f"pred_{x}" in rows[0]]
    if not args.temporal and "pipeline" in readouts and not args.readouts:
        readouts.remove("pipeline")
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[config(r)].append(r)

    print(f"{'selector':9s} {'k':>3s} {'view':6s} {'readout':9s} {'all':>5s} {'95% CI':>13s} {'temporal':>8s} "
          f"{'non-temp':>8s} {'pairs':>6s} {'yes%':>5s} {'n':>4s}  {'latency':>7s}")
    for cfg in sorted(by_cfg):
        rs = by_cfg[cfg]
        temporal = [r for r in rs if r["type"] in TEMPORAL]
        other = [r for r in rs if r["type"] not in TEMPORAL]
        lat = np.mean([float(r.get("question_s") or r.get("latency_s") or 0) for r in rs])
        for ro in readouts:
            lo, hi = bootstrap(rs, ro)
            good, n = pair_consistency(rs, ro)
            print(f"{cfg[0]:9s} {cfg[1]:3d} {cfg[2]:6s} {ro:9s} {acc(rs, ro):5.0%} [{lo:4.0%}, {hi:4.0%}] "
                  f"{acc(temporal, ro):8.0%} {acc(other, ro):8.0%} {good:3d}/{n:<2d} {yes_rate(rs, ro):5.0%} "
                  f"{len(rs):4d}  {lat:6.2f}s")
        if args.by:
            groups = defaultdict(list)
            for r in rs:
                groups[r[args.by]].append(r)
            for g in sorted(groups):
                cells = "  ".join(f"{ro} {acc(groups[g], ro):4.0%}" for ro in readouts)
                print(f"      {g:14s} n={len(groups[g]):3d}  {cells}")
        print()


if __name__ == "__main__":
    main()
