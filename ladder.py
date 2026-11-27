"""The adaptive frame-selection algorithm, built up one idea at a time, then each idea taken back out of the
full algorithm, with accuracy, frames used and a McNemar test against the baseline.

    uv run ladder.py runs4/*.csv [--selector uniform|segments_stable]

Four related ideas, all about how the frames are chosen and used (SmolVLM2-500M, video at 360p):
    1 which frames    scene-aware frames (segments_stable: the stillest frame of each visual segment) or uniform
    2 where to look   route by the question: start/end -> that end's frame alone; time-direction questions ->
                      forward minus reversed scores; everything else -> the frames as they are
    3 how many        split the 8 frames into two interleaved looks of 4 (0,2,4,6 and 1,3,5,7); answer from
                      look 1 and add look 2's scores only when look 1's top two options are close. The
                      threshold is learned on the other clips (leave-one-clip-out), so it is never tuned on
                      the clip it is scored on.
    4 when to go      scene-aware frames need a scan of the whole clip. Look 1 uses uniform frames (header
      adaptive        only, no scan); only an unsure question scans the clip, and its look 2 is the 4
                      scene-aware frames.
"""
import argparse
from collections import defaultdict

import numpy as np

import analyze as A


def load(paths):
    by_cfg = defaultdict(dict)
    for r in A.load(paths):  # later files win
        by_cfg[A.config(r)][(r["clip"], r["question"])] = r
    return {A.cfg_name(c): list(d.values()) for c, d in by_cfg.items()}


def finish(cfgs):
    flat = [r for rs in cfgs.values() for r in rs]
    A.add_calibrated(flat)
    A.add_pipelines(flat)
    return {name: {(r["clip"], r["question"]): r for r in rs} for name, rs in cfgs.items()}


def combine(cfgs, name, a, b):
    """Add `name`: per question, the option scores of configurations a and b summed (two looks voted)."""
    if a in cfgs and b in cfgs:
        rows = A.ensemble([cfgs[a], cfgs[b]])
        for r in rows:
            r["selector"] = name
            r["_scan"] = any("uniform" not in c.split(" ")[0] for c in (a, b))
        cfgs[name] = rows


def scans(name):
    """Does this configuration need the thumbnail scan of the whole clip?"""
    return not name.startswith("uniform") or "+scenes" in name


def fixed(cfgs, name, readout):
    return {k: (r[f"pred_{readout}"] == r["answer"], len(r["frame_idx"].split()), False, scans(name))
            for k, r in cfgs[name].items()}


def gated(cfgs, cheap, rich, readout):
    """Leave-one-clip-out confidence gate. Returns {key: (right, frames encoded, escalated)}."""
    c, r = cfgs[cheap], cfgs[rich]
    keys = sorted(set(c) & set(r))
    conf = {k: A.confidence(c[k], readout) for k in keys}
    ok = lambda row: row[f"pred_{readout}"] == row["answer"]
    pick = lambda k, t: ok(r[k]) if conf[k] < t else ok(c[k])
    out, taus = {}, []
    for clip in sorted({k[0] for k in keys}):
        train = [k for k in keys if k[0] != clip]
        cands = sorted({conf[k] for k in train}) + [float("inf"), -float("inf")]
        t = max(cands, key=lambda t: (np.mean([pick(k, t) for k in train]), -np.mean([conf[k] < t for k in train])))
        taus.append(t)
        for k in keys:
            if k[0] == clip:
                esc = conf[k] < t
                a = set(c[k]["frame_idx"].split())
                out[k] = (pick(k, t), len(a) + (len(set(r[k]["frame_idx"].split()) - a) if esc else 0), esc,
                          scans(cheap) or (esc and scans(rich)))
    gated.last_thresholds = taus
    return out


def report(label, res, base, types):
    keys = sorted(set(res) & set(base))
    right = [res[k][0] for k in keys]
    temporal = [res[k][0] for k in keys if types[k] in A.TEMPORAL]
    other = [res[k][0] for k in keys if types[k] not in A.TEMPORAL]
    by_clip = defaultdict(list)
    for k in keys:
        by_clip[k[0]].append(res[k][0])
    rng = np.random.default_rng(0)
    clips = list(by_clip.values())
    boot = [np.concatenate([clips[i] for i in rng.integers(0, len(clips), len(clips))]).mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ab, ba, p = A.mcnemar([base[k][0] for k in keys], right)
    esc = np.mean([res[k][2] for k in keys])
    scan = np.mean([res[k][3] for k in keys])
    print(f"{label:46s} {np.mean(right):5.1%} [{lo:3.0%},{hi:4.0%}]  temporal {np.mean(temporal):4.0%}  other {np.mean(other):4.0%}"
          f"  frames {np.mean([res[k][1] for k in keys]):3.1f}  2nd look {esc:4.0%}  scanned {scan:4.0%}  vs baseline +{ba}/-{ab} p={p:.2f}")
    return np.mean(right)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--selector", default="segments_stable", help="idea 1's frames for the full algorithm")
    p.add_argument("--readout", default="pipeline_nc", help="idea 2's routing readout")
    args = p.parse_args()
    raw = load(args.csv)
    for sel in ("uniform", "segments_stable"):
        combine(raw, f"{sel} 2 looks", f"{sel}/8.0 k=4 360p", f"{sel}/8.1 k=4 360p")
        for v in ("contrast", "sharpen", "spotlight", "number"):
            combine(raw, f"{sel} 2 looks {v}", f"{sel}/8.0 k=4 {v} 360p", f"{sel}/8.1 k=4 {v} 360p")
    combine(raw, "uniform+scenes looks", "uniform/8.0 k=4 360p", "segments_stable k=4 360p")
    cfgs = finish(raw)
    S, R = args.selector, args.readout
    one8 = lambda sel: f"{sel} k=8 360p"
    look1 = lambda sel: f"{sel}/8.0 k=4 360p"
    both = lambda sel: f"{sel} 2 looks"
    base = fixed(cfgs, one8("uniform"), "generate")
    types = {k: r["type"] for k, r in cfgs[one8("uniform")].items()}
    print(f"{len(base)} questions, {len({k[0] for k in base})} clips\n\nBuilding up:")
    report("baseline: 8 uniform frames in one prompt", base, base, types)
    report("+1 which frames: 8 scene-aware frames", fixed(cfgs, one8(S), "choice"), base, types)
    report("+2 where to look: question routing", fixed(cfgs, one8(S), R), base, types)
    full = gated(cfgs, look1(S), both(S), R)
    report("+3 how many: look 1, look 2 only if unsure", full, base, types)
    taus = gated.last_thresholds
    print(f"   (threshold per held-out clip: median {np.median(taus):.2f}, range {min(taus):.2f}-{max(taus):.2f})")


    print("\nThe final algorithm (1+2+3) with one idea taken out:")
    report("final algorithm", full, base, types)
    report("  -1: uniform frames instead of scene-aware", gated(cfgs, look1("uniform"), both("uniform"), R), base, types)
    report("  -2: no routing (best-scoring answer)", gated(cfgs, look1(S), both(S), "choice"), base, types)
    report("  -3: all 8 frames in one prompt", fixed(cfgs, one8(S), R), base, types)
    report("  -3: always both looks", fixed(cfgs, both(S), R), base, types)
    report("  -3: first look only (4 frames)", fixed(cfgs, look1(S), R), base, types)

    print("\nSpeed option (4: when to go adaptive): first look from uniform frames, no scan; scan only when unsure")
    report("  4 uniform, then 4 scene-aware if unsure", gated(cfgs, look1("uniform"), "uniform+scenes looks", R), base, types)
    taus4 = gated.last_thresholds
    print(f"   (threshold per held-out clip: median {np.median(taus4):.2f}, range {min(taus4):.2f}-{max(taus4):.2f})")

    views = sorted({n.split(" ")[2] for n in cfgs if n.startswith(f"{S}/8.0 k=4") and len(n.split(" ")) > 3 and n.split(" ")[2] != "360p"})
    if views:
        print("\nImage processing on the first look (5):")
        for v in views:
            name = f"{S}/8.0 k=4 {v} 360p"
            report(f"  first look only, {v}", fixed(cfgs, name, R), base, types)
            if f"{S}/8.1 k=4 {v} 360p" in cfgs:
                combine_name = f"{S} 2 looks {v}"
                report(f"  final algorithm, {v}", gated(cfgs, name, combine_name, R), base, types)


if __name__ == "__main__":
    main()
