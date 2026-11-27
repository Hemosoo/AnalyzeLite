"""Summarise run_eval.py results: accuracy per configuration and readout, by question type, with clip-level
bootstrap confidence intervals, plus the bias diagnostics from the baseline write-up.

    uv run analyze.py runs/a.csv [more.csv ...] [--by type] [--readouts generate choice pipeline]
    uv run analyze.py runs/*.csv --subsets           # each special readout on the questions it applies to
    uv run analyze.py runs/*.csv --select pipeline_h # pick the best configuration on 10 clips, test on the 11th

Readouts computed here from the logged scores:
    calibrated   yes/no answered with a threshold learned on the other clips (leave-one-clip-out)
    pipeline     start/end grounding, then backwards contrast for time-direction questions, then calibrated
    pipeline_h   like pipeline, but first/last questions use the half-clip contrast (pred_halfc)
    pipeline_h1  like pipeline, but first/last questions use the half-clip question (pred_half)
    pipeline_nc  like pipeline, without the yes/no calibration
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

TEMPORAL = {"order_letter", "order_named", "order_open", "start_end"}
READOUTS = ["generate", "choice", "calibrated", "perm", "contrast", "pipeline", "pipeline_nc", "pipeline_h", "pipeline_h1"]


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                r.setdefault("selector", "uniform")
                r.setdefault("view", "squash")
                r.setdefault("pred_generate", r.get("pred", ""))
                r["model"] = r.get("model") or "SmolVLM2-500M"
                r["scale"] = r.get("scale") or "0"
                r["prompt"] = r.get("prompt") or "default"
                rows.append(r)
    return rows


def config(r):
    return (r["model"], r["selector"], int(r["budget"]), r["view"], int(r["scale"]), r["prompt"])


def cfg_name(c):
    model, sel, k, view, scale, prompt = c
    bits = [sel, f"k={k}"]
    if view != "squash":
        bits.append(view)
    if scale:
        bits.append(f"{scale}p")
    if prompt != "default":
        bits.append(prompt)
    if model != "SmolVLM2-500M":
        bits.append(model.replace("SmolVLM2-", "").replace("-Video-Instruct", "").replace("-Instruct", ""))
    return " ".join(bits)


def add_calibrated(rows, exclude_clip=None):
    """pred_calibrated: for yes/no questions, answer yes when log P(yes) - log P(no) is above a threshold
    learned on the OTHER clips of the same configuration (leave-one-clip-out); other questions keep
    pred_choice. Undoes the yes-bias without fitting a clip to its own answers."""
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
                    r["_thresh"] = best


def add_pipelines(rows):
    """The combined readouts. Start/end grounding comes from pred_ground. Chosen after looking at these
    questions, so they are in-sample estimates."""
    for r in rows:
        g = r.get("pred_ground", "")
        if g:
            base = g
        elif r.get("time_directional") == "1":
            base = r["pred_contrast"]
        elif r["choices"] == "yes|no":
            base = r["pred_calibrated"]
        else:
            base = r["pred_choice"]
        r["pred_pipeline"] = base
        r["pred_pipeline_nc"] = g or (r["pred_contrast"] if r.get("time_directional") == "1" else r["pred_choice"])
        r["pred_pipeline_h"] = r.get("pred_halfc") or base
        r["pred_pipeline_h1"] = r.get("pred_half") or base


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
        stats.append(np.concatenate([clips[i] for i in pick]).mean())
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


def mcnemar(a_right, b_right):
    """Exact two-sided McNemar test on paired right/wrong lists."""
    from math import comb

    ab = sum(x and not y for x, y in zip(a_right, b_right))
    ba = sum(y and not x for x, y in zip(a_right, b_right))
    n, k = ab + ba, min(ab, ba)
    return ab, ba, (min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0)


def select_loco(by_cfg, readout, baseline_cfg=None, baseline_readout="generate"):
    """Leave-one-clip-out selection: for each clip, choose the configuration with the best accuracy on the
    other clips, and score that choice on the held-out clip. The result estimates how well the procedure
    'try everything, keep the best' does on a new clip, without the optimism of picking on all clips."""
    complete = {c: rs for c, rs in by_cfg.items() if len(rs) == max(len(v) for v in by_cfg.values())}
    clips = sorted({r["clip"] for rs in complete.values() for r in rs})
    right, picks = [], defaultdict(int)
    for clip in clips:
        train = {c: [r for r in rs if r["clip"] != clip] for c, rs in complete.items()}
        best = max(train, key=lambda c: (acc(train[c], readout), -len(cfg_name(c))))
        picks[cfg_name(best)] += 1
        right += [r[f"pred_{readout}"] == r["answer"] for r in complete[best] if r["clip"] == clip]
    out = f"leave-one-clip-out pick by {readout}: {np.mean(right):.1%} ({sum(right)}/{len(right)}); picked " + ", ".join(
        f"{k} ×{v}" for k, v in sorted(picks.items(), key=lambda x: -x[1]))
    in_sample = max(complete, key=lambda c: acc(complete[c], readout))
    out += f"\nin-sample best: {cfg_name(in_sample)} {acc(complete[in_sample], readout):.1%}"
    if baseline_cfg in complete:
        base = complete[baseline_cfg]
        out += f"\nbaseline {cfg_name(baseline_cfg)} {baseline_readout}: {acc(base, baseline_readout):.1%}"
    return out, len(complete)


def confidence(r, readout):
    """How sure a row's answer is: the gap between the best and second-best option scores that the readout
    decided on. Yes/no under calibration: the distance of the yes-no margin from the learned threshold.
    Time-direction questions under the pipelines: the gap of the forward-minus-backward scores. Readouts
    whose scores aren't logged (start/end grounding, half-clip) fall back to the plain option scores."""
    s = np.array(json.loads(r["scores"]))
    pipe = readout.startswith("pipeline")
    if pipe and r.get("scores_ground"):
        s = np.array(json.loads(r["scores_ground"]))
    elif readout in ("pipeline_h", "pipeline_h1", "half", "halfc") and r.get("scores_half"):
        mine, other = (np.array(x) for x in json.loads(r["scores_half"]))
        s = mine if readout in ("pipeline_h1", "half") else mine - other
    elif (pipe or readout == "contrast") and not r.get("pred_ground") and r.get("time_directional") == "1" and r.get("scores_rev"):
        s = s - np.array(json.loads(r["scores_rev"]))
    elif readout in ("calibrated", "pipeline", "pipeline_h", "pipeline_h1") and r["choices"] == "yes|no" and "_thresh" in r:
        return abs(s[0] - s[1] - r["_thresh"])
    top = np.sort(s)[::-1]
    return float(top[0] - top[1]) if len(top) > 1 else float("inf")


def ensemble(groups):
    """One configuration from several: per question, sum each logged option-score vector across the
    configurations (a log-linear vote of the frame selections) and redo every readout from the sums.
    It sees the union of their frames."""
    keyed = [{(r["clip"], r["question"]): r for r in g} for g in groups]
    keys = [k for k in keyed[0] if all(k in g for g in keyed[1:])]
    name = "+".join(g[0]["selector"] for g in groups)
    out = []
    for k in keys:
        rs = [g[k] for g in keyed]
        r = dict(rs[0])
        r["selector"] = name
        r["frame_idx"] = " ".join(sorted({i for x in rs for i in x["frame_idx"].split()}, key=int))
        choices = r["choices"].split("|")
        best = lambda v: choices[int(np.argmax(v))]
        add = lambda col: np.sum([np.array(json.loads(x[col])) for x in rs], axis=0)
        s = add("scores")
        r["scores"] = json.dumps(s.tolist())
        r["pred_choice"] = r["pred_perm"] = r["pred_contrast"] = best(s)
        if r.get("scores_rev"):
            sr = add("scores_rev")
            r["scores_rev"] = json.dumps(sr.tolist())
            r["pred_contrast"] = best((s - sr) + 1e-3 * s)
        if r.get("scores_ground"):
            sg = add("scores_ground")
            r["scores_ground"] = json.dumps(sg.tolist())
            r["pred_ground"] = best(sg)
        if r.get("scores_half"):
            h = np.sum([np.array(json.loads(x["scores_half"])) for x in rs], axis=0)
            r["scores_half"] = json.dumps(h.tolist())
            r["pred_half"] = best(h[0])
            r["pred_halfc"] = best((h[0] - h[1]) + 1e-3 * h[0])
        r["pred_generate"] = ""
        out.append(r)
    return out


def select_joint(by_cfg, readouts, gates=()):
    """Leave-one-clip-out choice among every (configuration, readout) pair and every confidence gate
    (cheap configuration, rich configuration, readout; threshold fit on the training clips). For each
    held-out clip, the candidate with the best accuracy on the other clips is scored on that clip."""
    n = max(len(v) for v in by_cfg.values())
    complete = {c: {(r["clip"], r["question"]): r for r in rs} for c, rs in by_cfg.items() if len(rs) == n}
    keys = sorted(set.intersection(*(set(v) for v in complete.values())))
    clips = sorted({k[0] for k in keys})
    ok = lambda r, ro: r[f"pred_{ro}"] == r["answer"]

    def fixed(c, ro):
        return lambda train, test: ([ok(complete[c][k], ro) for k in test], np.mean([ok(complete[c][k], ro) for k in train]))

    def gated(cheap, rich, ro):
        conf = {k: confidence(complete[cheap][k], ro) for k in keys}
        pick = lambda ks, t: [ok(complete[rich][k], ro) if conf[k] < t else ok(complete[cheap][k], ro) for k in ks]

        def run(train, test):
            cands = sorted({conf[k] for k in train}) + [float("inf"), -float("inf")]
            t = max(cands, key=lambda t: (np.mean(pick(train, t)), -np.mean([conf[k] < t for k in train])))
            return pick(test, t), np.mean(pick(train, t))
        return run

    cands = {f"{cfg_name(c)} {ro}": fixed(c, ro) for c in complete for ro in readouts if f"pred_{ro}" in next(iter(complete[c].values()))}
    for cheap, rich in gates:
        for ro in readouts:
            cands[f"gate {cfg_name(cheap)} -> {cfg_name(rich)} {ro}"] = gated(cheap, rich, ro)
    right, picks = [], defaultdict(int)
    for clip in clips:
        train = [k for k in keys if k[0] != clip]
        test = [k for k in keys if k[0] == clip]
        scored = {name: fn(train, test) for name, fn in cands.items()}
        best = max(scored, key=lambda name: (scored[name][1], -len(name)))
        picks[best] += 1
        right += scored[best][0]
    print(f"joint leave-one-clip-out over {len(cands)} candidates: {np.mean(right):.1%} ({sum(right)}/{len(right)})")
    for name, v in sorted(picks.items(), key=lambda x: -x[1]):
        print(f"   picked x{v}: {name}")
    full = {name: fn(keys, keys)[1] for name, fn in cands.items()}
    print("in-sample top 8:")
    for name in sorted(full, key=lambda x: -full[x])[:8]:
        print(f"   {full[name]:.1%}  {name}")
    return right


def find_cfg(by_cfg, name):
    hits = [c for c in by_cfg if cfg_name(c) == name]
    if not hits:
        raise SystemExit(f"no configuration named {name!r}; have: " + ", ".join(sorted(map(cfg_name, by_cfg))))
    return hits[0]


def gate(by_cfg, cheap_cfg, rich_cfg, readout):
    """Confidence-gated budget: answer with the cheap configuration, and re-ask with the rich one only when
    the cheap answer's confidence is below a threshold. Cost counts frames the phone has to encode: the
    cheap frames, plus the rich frames that aren't among them when it escalates. Prints the
    accuracy-cost curve and a leave-one-clip-out threshold choice (best accuracy on the other clips;
    ties go to the threshold that escalates less)."""
    cheap = {(r["clip"], r["question"]): r for r in by_cfg[cheap_cfg]}
    rich = {(r["clip"], r["question"]): r for r in by_cfg[rich_cfg]}
    keys = sorted(set(cheap) & set(rich))
    conf = {k: confidence(cheap[k], readout) for k in keys}
    ok = lambda r: r[f"pred_{readout}"] == r["answer"]

    def cost(k, esc):
        a = set(cheap[k]["frame_idx"].split())
        return len(a) + (len(set(rich[k]["frame_idx"].split()) - a) if esc else 0)

    def evaluate(ks, tau):
        esc = [conf[k] < tau for k in ks]
        right = [ok(rich[k]) if e else ok(cheap[k]) for k, e in zip(ks, esc)]
        return right, esc, [cost(k, e) for k, e in zip(ks, esc)]

    print(f"gate {cfg_name(cheap_cfg)} -> {cfg_name(rich_cfg)} by {readout} ({len(keys)} questions)")
    print(f"   cheap alone {np.mean([ok(cheap[k]) for k in keys]):.1%} at {np.mean([cost(k, False) for k in keys]):.1f} frames;"
          f" rich alone {np.mean([ok(rich[k]) for k in keys]):.1%} at {np.mean([len(rich[k]['frame_idx'].split()) for k in keys]):.1f} frames")
    vals = np.array([conf[k] for k in keys])
    for frac in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75):
        tau = float(np.quantile(vals, frac))
        right, esc, c = evaluate(keys, tau)
        print(f"   escalate least-sure {frac:4.0%}: {np.mean(right):.1%}  re-asked {np.mean(esc):4.0%}  frames {np.mean(c):.1f}")
    clips = sorted({k[0] for k in keys})
    right, esc, c, taus = [], [], [], []
    for clip in clips:
        train = [k for k in keys if k[0] != clip]
        test = [k for k in keys if k[0] == clip]
        cands = sorted({conf[k] for k in train}) + [float("inf"), -float("inf")]
        tau = max(cands, key=lambda t: (np.mean(evaluate(train, t)[0]), -np.mean(evaluate(train, t)[1])))
        r_, e_, c_ = evaluate(test, tau)
        right += r_
        esc += e_
        c += c_
        taus.append(tau)
    print(f"   leave-one-clip-out threshold: {np.mean(right):.1%} ({sum(right)}/{len(right)})  re-asked {np.mean(esc):.0%}"
          f"  frames {np.mean(c):.1f}  thresholds {np.round(np.median(taus), 2)} (median)")
    return right, esc, c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--readouts", nargs="+", default=None)
    p.add_argument("--by", choices=["type", "clip"], default=None)
    p.add_argument("--subsets", action="store_true", help="special readouts on the questions they cover")
    p.add_argument("--select", default=None, help="readout for leave-one-clip-out configuration selection")
    p.add_argument("--model", default=None, help="only this model")
    p.add_argument("--k", type=int, default=None, help="only this frame budget")
    p.add_argument("--baseline", default="uniform k=4", help="configuration name to compare against")
    p.add_argument("--gate", nargs=2, metavar=("CHEAP", "RICH"), help="confidence-gated pair of configuration names")
    p.add_argument("--vs", nargs="*", default=[], help="McNemar of each named configuration against --baseline")
    p.add_argument("--joint", action="store_true", help="leave-one-clip-out choice over configurations x readouts (+ gates)")
    p.add_argument("--joint-gates", nargs="*", default=[], help='"cheap cfg -> rich cfg" gates to include in --joint')
    p.add_argument("--ensemble", nargs="*", default=[], help='"cfg A + cfg B": sum their option scores per question')
    p.add_argument("--baseline-readout", default=None, help="readout of the baseline in --vs (default: the same)")
    args = p.parse_args()
    rows = [r for r in load(args.csv) if (not args.model or args.model in r["model"]) and (not args.k or int(r["budget"]) == args.k)]
    by_cfg = defaultdict(list)
    seen = set()
    for r in rows:  # later files win when two runs cover the same configuration and question
        key = config(r) + (r["clip"], r["question"])
        if key in seen:
            by_cfg[config(r)] = [x for x in by_cfg[config(r)] if (x["clip"], x["question"]) != (r["clip"], r["question"])]
        seen.add(key)
        by_cfg[config(r)].append(r)
    for spec in args.ensemble:
        parts = [find_cfg(by_cfg, n.strip()) for n in spec.split("+")]
        new = ensemble([by_cfg[c] for c in parts])
        by_cfg[config(new[0])] = new
    rows = [r for rs in by_cfg.values() for r in rs]
    if "pred_choice" in rows[0]:
        add_calibrated(rows)
        add_pipelines(rows)
    readouts = args.readouts or [x for x in READOUTS if f"pred_{x}" in rows[0]]

    base_cfg = next((c for c in by_cfg if cfg_name(c) == args.baseline), None)
    if args.gate:
        for ro in readouts:
            gate(by_cfg, find_cfg(by_cfg, args.gate[0]), find_cfg(by_cfg, args.gate[1]), ro)
        return
    if args.vs:
        base = {(r["clip"], r["question"]): r for r in by_cfg[find_cfg(by_cfg, args.baseline)]}
        for name in args.vs:
            other = {(r["clip"], r["question"]): r for r in by_cfg[find_cfg(by_cfg, name)]}
            ks = sorted(set(base) & set(other))
            for ro in readouts:
                a = [base[k][f"pred_{(args.baseline_readout or ro)}"] == base[k]["answer"] for k in ks]
                b = [other[k][f"pred_{ro}"] == other[k]["answer"] for k in ks]
                ab, ba, pv = mcnemar(a, b)
                print(f"{name} {ro} vs {args.baseline} {(args.baseline_readout or ro)}: {np.mean(b):.1%} vs {np.mean(a):.1%}"
                      f"  (only new right {ba}, only baseline right {ab}, p={pv:.3f})")
        return
    if args.joint:
        gates = [tuple(find_cfg(by_cfg, x.strip()) for x in g.split("->")) for g in args.joint_gates]
        select_joint(by_cfg, readouts, gates)
        return
    if args.select:
        print(select_loco(by_cfg, args.select, base_cfg)[0])
        return

    print(f"{'configuration':34s} {'readout':12s} {'all':>5s} {'95% CI':>13s} {'temporal':>8s} {'non-temp':>8s} "
          f"{'pairs':>6s} {'yes%':>5s} {'n':>4s}")
    for cfg in sorted(by_cfg, key=cfg_name):
        rs = by_cfg[cfg]
        temporal = [r for r in rs if r["type"] in TEMPORAL]
        other = [r for r in rs if r["type"] not in TEMPORAL]
        for ro in readouts:
            if f"pred_{ro}" not in rs[0]:
                continue
            lo, hi = bootstrap(rs, ro)
            good, n = pair_consistency(rs, ro)
            print(f"{cfg_name(cfg):34s} {ro:12s} {acc(rs, ro):5.0%} [{lo:4.0%}, {hi:4.0%}] "
                  f"{acc(temporal, ro):8.0%} {acc(other, ro):8.0%} {good:3d}/{n:<2d} {yes_rate(rs, ro):5.0%} {len(rs):4d}")
        if args.subsets:
            for special, base, label in [("ground", "choice", "start/end"), ("half", "choice", "first/last"),
                                         ("halfc", "contrast", "first/last")]:
                sub = [r for r in rs if r.get(f"pred_{special}")]
                if sub:
                    print(f"      {label:10s} n={len(sub):2d}  {special} {acc(sub, special):4.0%}  vs {base} {acc(sub, base):4.0%}"
                          f"  vs generate {acc(sub, 'generate') if sub[0].get('pred_generate') else float('nan'):4.0%}")
        if args.by:
            groups = defaultdict(list)
            for r in rs:
                groups[r[args.by]].append(r)
            for g in sorted(groups):
                cells = "  ".join(f"{ro} {acc(groups[g], ro):4.0%}" for ro in readouts if f"pred_{ro}" in rs[0])
                print(f"      {g:14s} n={len(groups[g]):3d}  {cells}")
        print()


if __name__ == "__main__":
    main()
