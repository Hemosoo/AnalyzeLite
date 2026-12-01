"""Score a held-out clip set with nothing re-tuned: baseline vs. the final method, with the second-look threshold
fixed at the dev clips' value.

    uv run score_heldout.py runs/fridge-k8.csv runs/fridge-k4.csv --probes runs/fridge-decompose.json \
        --questions fridge/questions.csv

Baseline: 8 uniform frames in one prompt, free text. Scene-aware + routing: 8 scene-aware frames in one prompt,
answered by the routing readout (pipeline_nc). Final method: the adaptive algorithm (8 scene-aware
frames, routing, second look when look 1's top two answers are within --threshold), with every question that
exp_decompose.py can parse answered by its per-frame checks instead.
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

import exp_decompose as D
import ladder as L


def fixed_gate(cfgs, cheap, rich, readout, t):
    c, r = cfgs[cheap], cfgs[rich]
    ok = lambda row: row[f"pred_{readout}"] == row["answer"]
    return {k: (ok(r[k]) if L.A.confidence(c[k], readout) < t else ok(c[k]), L.A.confidence(c[k], readout) < t)
            for k in sorted(set(c) & set(r))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--probes", nargs="*", default=[], help="exp_decompose.py outputs (merged); none = no per-frame checks")
    p.add_argument("--questions", nargs="+", required=True)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--pickup", default="table", choices=["table", "hold"], help="which probes the --probes files hold")
    args = p.parse_args()
    D.VARIANT.update(pickup=args.pickup)

    raw = L.load(args.csv)
    L.combine(raw, "ss2", "segments_stable/8.0 k=4 360p", "segments_stable/8.1 k=4 360p")
    cfgs = L.finish(raw)
    base = {k: r["pred_generate"] == r["answer"] for k, r in cfgs["uniform k=8 360p"].items()}
    adapt = fixed_gate(cfgs, "segments_stable/8.0 k=4 360p", "ss2", "pipeline_nc", args.threshold)
    routed = {k: r["pred_pipeline_nc"] == r["answer"] for k, r in cfgs["segments_stable k=8 360p"].items()}

    store = {}
    for f in args.probes:
        store.update(json.load(open(f)))
    dec = {}
    for q in (q for f in args.questions for q in csv.DictReader(open(f))):
        pr = D.parse(q)
        if pr and q["clip"] in store:
            P = store[q["clip"]]
            step = max(len(P["frames"]) // args.frames, 1)
            P = {k: (v[::step] if k != "frames" else v) for k, v in P.items()}
            dec[(q["clip"], q["question"])] = D.run_program(pr[0], pr[1], P, q) == q["answer"]

    keys = sorted(set(base) & set(adapt) & set(routed))
    types = {k: cfgs["uniform k=8 360p"][k]["type"] for k in keys}
    final = {k: dec.get(k, adapt[k][0]) for k in keys}
    second = np.mean([adapt[k][1] for k in keys])

    def line(label, res):
        ab, ba, pv = L.A.mcnemar([base[k] for k in keys], [res[k] for k in keys])
        t = [res[k] for k in keys if types[k] in L.A.TEMPORAL]
        o = [res[k] for k in keys if types[k] not in L.A.TEMPORAL]
        print(f"{label:40s} {np.mean([res[k] for k in keys]):5.1%} ({sum(res[k] for k in keys)}/{len(keys)})"
              f"  time {np.mean(t):4.0%} ({sum(t)}/{len(t)})  other {np.mean(o):4.0%} ({sum(o)}/{len(o)})"
              f"  vs baseline +{ba}/-{ab} p={pv:.3f}")

    print(f"{len(keys)} questions, {len({k[0] for k in keys})} clips; second-look threshold {args.threshold}"
          f" (second look on {second:.0%}); {len(dec)} questions answered by per-frame checks\n")
    line("baseline: 8 uniform frames, free text", base)
    line("adaptive algorithm", {k: adapt[k][0] for k in keys})
    line("scene-aware + routing, 8 frames", routed)
    if dec:
        line("FINAL: adaptive + per-frame checks", final)

    print("\nBy question type (baseline / adaptive / scene-aware + routing / adaptive + per-frame checks):")
    by = defaultdict(list)
    for k in keys:
        by[types[k]].append(k)
    for t in sorted(by):
        ks = by[t]
        print(f"  {t:13s} {sum(base[k] for k in ks):2d} / {sum(adapt[k][0] for k in ks):2d} / {sum(routed[k] for k in ks):2d}"
              f" / {sum(final[k] for k in ks):2d}  of {len(ks)}")

    if dec:
        print("\nPer-frame-check questions (clip, question, right?):")
    for k in sorted(dec):
        print(f"  {'✓' if dec[k] else '✗'} {k[0]}  {k[1]}")


if __name__ == "__main__":
    main()
