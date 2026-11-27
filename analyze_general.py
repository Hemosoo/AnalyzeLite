"""Score general.py runs: the plain baseline vs the general per-frame method, per question kind.

    uv run analyze_general.py runs6/ours.csv --ours     # our 129 questions (other kinds use the adaptive algorithm)
    uv run analyze_general.py runs6/tv*.csv             # TVBench subset

Readers are re-run from the logged curves, so variants can be compared without the model:
    --order onset|com     first/last by when each option's curve rises (onset) or by its centre of mass
    --throughout X        localize: call it "throughout" when the thirds of the curve differ by less than X
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

import analyze as A
import general as G


SUB = {"step": 1}


def regrade(r, order="onset", throughout=0.25):
    """The general readout from the logged curves (None for kinds it doesn't handle). SUB["step"] = 2 keeps
    every other frame (the 8 the baseline saw), to score the faster 8-frame version without re-running."""
    if not r["curves"]:
        return None
    S = np.array(json.loads(r["curves"]))[SUB["step"] - 1 :: SUB["step"]]
    choices = r["choices"].split("|")
    if r["kind"] == "order":
        which = "first" if " first" in r["question"].lower() or "first " in r["question"].lower() else "last"
        return choices[G.read_order(S, which, order)]
    if r["kind"] == "change":
        return choices[0 if G.read_change(S) else 1]
    if r["kind"] == "localize":
        return choices[G.read_localize(S[:, 0] - S[:, 1], G.candidates(r), throughout)]
    return None


def adaptive_results():
    """The final adaptive algorithm's right/wrong per question on our clips (experiments/2026-11-25)."""
    import ladder as L

    runs = "experiments/2026-11-25"
    raw = L.load([f"{runs}/{f}" for f in ("uniform8.csv", "segments_stable8.csv", "split-ss.csv")])
    L.combine(raw, "ss2", "segments_stable/8.0 k=4 360p", "segments_stable/8.1 k=4 360p")
    cfgs = L.finish(raw)
    full = L.gated(cfgs, "segments_stable/8.0 k=4 360p", "ss2", "pipeline_nc")
    base = L.fixed(cfgs, "uniform k=8 360p", "generate")
    return {k: v[0] for k, v in full.items()}, {k: v[0] for k, v in base.items()}


def strength(r, order="onset"):
    """How clear the per-frame evidence is (0 = no signal): order: how far apart the options' centres of mass
    are, as a fraction of the clip; change: how much the X-vs-Y score moves from start to end; localize: how
    uneven the curve is across thirds."""
    S = np.array(json.loads(r["curves"]))[SUB["step"] - 1 :: SUB["step"]]
    if r["kind"] == "order":
        P = np.exp(S - S.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        Z = np.stack([G.scaled(P[:, o]) for o in range(P.shape[1])], 1)
        t = np.arange(len(Z))
        com = sorted((Z[:, o] * t).sum() / max(Z[:, o].sum(), 1e-9) for o in range(Z.shape[1]))
        return (com[1] - com[0]) / max(len(Z) - 1, 1)
    if r["kind"] == "change":
        d = S[:, 0] - S[:, 1]
        k = max(len(d) // 3, 1)
        return abs(d[:k].mean() - d[-k:].mean())
    z = G.scaled(S[:, 0] - S[:, 1])
    n = len(z)
    th = [z[: n // 3].mean(), z[n // 3 : 2 * n // 3].mean(), z[2 * n // 3 :].mean()]
    return max(th) - min(th)


def combined(rows, order="onset", throughout=0.25, folds=5):
    """Per-frame answer when its evidence is clear, else the baseline's whole-clip answer. The threshold for
    "clear" (one per question kind) is chosen on the other folds (folds split by clip)."""
    clips = sorted({r["clip"] for r in rows})
    fold = {c: i % folds for i, c in enumerate(clips)}
    right = []
    for f in range(folds):
        train = [r for r in rows if fold[r["clip"]] != f and r["curves"]]
        test = [r for r in rows if fold[r["clip"]] == f]
        tau = {}
        for kd in {r["kind"] for r in train}:
            tr = [r for r in train if r["kind"] == kd]
            st = {id(r): strength(r, order) for r in tr}
            cands = sorted(set(st.values())) + [-1.0]
            acc = lambda t: np.mean([(regrade(r, order, throughout) if st[id(r)] >= t else r["pred_choice"]) == r["answer"] for r in tr])
            tau[kd] = max(cands, key=lambda t: (acc(t), -t))
        for r in test:
            if r["curves"] and r["kind"] in tau and strength(r, order) >= tau[r["kind"]]:
                right.append(regrade(r, order, throughout) == r["answer"])
            else:
                right.append(r["pred_choice"] == r["answer"])
    return right


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--ours", action="store_true")
    p.add_argument("--order", default="onset", choices=["onset", "com"])
    p.add_argument("--throughout", type=float, default=0.25)
    p.add_argument("--every", type=int, default=1, help="use every n-th logged frame (2: the 8-frame version)")
    p.add_argument("--states", nargs="*", default=[], help="general.py --states runs: verb-state answers for order questions")
    args = p.parse_args()
    SUB["step"] = args.every
    rows = [r for f in args.csv for r in csv.DictReader(open(f))]
    st = {(r["clip"], r["question"]): r["pred_state"] for f in args.states for r in csv.DictReader(open(f)) if r["pred_state"]}
    ok = lambda r, pred: pred == r["answer"]
    by = defaultdict(lambda: defaultdict(list))
    paired_base, paired_new = [], []
    if args.ours:
        adaptive, baseline = adaptive_results()
    for r in rows:
        k = (r["clip"], r["question"])
        g = regrade(r, args.order, args.throughout)
        if args.ours:
            base = baseline.get(k)
            mid = adaptive.get(k)
            new = ok(r, g) if g is not None else mid
            group = r["type"]
            by[group]["baseline (8 frames, free text)"].append(base)
            by[group]["adaptive algorithm"].append(mid)
            by[group]["+ general per-frame checks"].append(new)
            if args.states:
                by[group]["+ verb-state checks"].append(ok(r, st[k]) if k in st else new)
                new = by[group]["+ verb-state checks"][-1]
        else:
            base = ok(r, r["pred_choice"])
            new = ok(r, g) if g is not None else base
            group = r["type"]
            by[group]["baseline (8 frames)"].append(base)
            by[group]["baseline + forward/reversed"].append(ok(r, r["pred_contrast"]))
            by[group]["general per-frame checks"].append(new)
            if args.states:
                by[group]["+ verb-state checks"].append(ok(r, st[k]) if k in st else new)
                new = by[group]["+ verb-state checks"][-1]
        paired_base.append(base)
        paired_new.append(new)
    cols = list(next(iter(by.values())).keys())
    print(f"{'':22s}" + "".join(f"{c:>32s}" for c in cols) + "    n")
    for g in sorted(by):
        print(f"{g:22s}" + "".join(f"{np.mean(by[g][c]):31.0%} " for c in cols) + f"{len(by[g][cols[0]]):5d}")
    allc = {c: [x for g in by for x in by[g][c]] for c in cols}
    print(f"{'all':22s}" + "".join(f"{np.mean(allc[c]):31.1%} " for c in cols) + f"{len(allc[cols[0]]):5d}")
    if not args.ours:
        macro = {c: np.mean([np.mean(by[g][c]) for g in by]) for c in cols}
        print(f"{'task average':22s}" + "".join(f"{macro[c]:31.1%} " for c in cols))
    ab, ba, pv = A.mcnemar(paired_base, paired_new)
    print(f"\nlast column vs baseline: {ba} newly right, {ab} newly wrong, p={pv:.4f}")
    if not args.ours:
        c = combined(rows, args.order, args.throughout)
        print(f"per-frame when its evidence is clear, else baseline (threshold cross-validated by clip): {np.mean(c):.1%}")


if __name__ == "__main__":
    main()
