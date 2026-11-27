"""Overall accuracy of the 500M final adaptive algorithm with its time questions answered by decomposition
(exp_decompose.py) wherever a question parses, and by the adaptive algorithm otherwise.

    uv run combine_decompose.py runs5/decompose.json [--frames 16]
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

import exp_decompose as D
import ladder as L


def main():
    p = argparse.ArgumentParser()
    p.add_argument("probes")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--runs", default="experiments/2026-11-25")
    args = p.parse_args()
    raw = L.load([f"{args.runs}/{f}" for f in ("uniform8.csv", "segments_stable8.csv", "split-ss.csv")])
    L.combine(raw, "ss2", "segments_stable/8.0 k=4 360p", "segments_stable/8.1 k=4 360p")
    cfgs = L.finish(raw)
    full = L.gated(cfgs, "segments_stable/8.0 k=4 360p", "ss2", "pipeline_nc")
    base = L.fixed(cfgs, "uniform k=8 360p", "generate")
    rows = cfgs["segments_stable k=8 360p"]
    store = json.load(open(args.probes))
    dec = {}
    for q in csv.DictReader(open("questions.csv")):
        pr = D.parse(q)
        if pr:
            P = store[q["clip"]]
            step = max(len(P["frames"]) // args.frames, 1)
            P = {k: (v[::step] if k != "frames" else v) for k, v in P.items()}
            dec[(q["clip"], q["question"])] = D.run_program(pr[0], pr[1], P, q) == q["answer"]
    by, tot = defaultdict(list), []
    for k in sorted(full):
        ok = dec.get(k, full[k][0])
        tot.append(ok)
        by[rows[k]["type"]].append(ok)
    ab, ba, pv = L.A.mcnemar([base[k][0] for k in sorted(full)], tot)
    print(f"{args.frames} probe frames: {np.mean(tot):.1%} ({sum(tot)}/{len(tot)}); vs baseline +{ba}/-{ab} p={pv:.4f}")
    for t in sorted(by):
        print(f"  {t:13s} {sum(by[t])}/{len(by[t])}")


if __name__ == "__main__":
    main()
