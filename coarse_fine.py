"""Look closer only where something changes: start with 8 of the 16 logged frames, add the in-between frames
only next to the places where an option's curve jumps (crosses half its range), and answer from those.
Simulated from general.py logs (each check looks at one frame, so a frame's answer doesn't depend on the others).

    uv run coarse_fine.py runs6/tv*.csv
"""
import argparse
import csv
import json

import numpy as np

import general as G


def crossings(Z):
    """Positions i where some column of Z crosses one half between rows i and i+1."""
    out = set()
    for o in range(Z.shape[1]):
        above = Z[:, o] >= 0.5
        out |= {i for i in range(len(above) - 1) if above[i] != above[i + 1]}
    return out


def answer(r, S, pos):
    """The general readout on frames at time positions pos (0..15 of the 16-frame grid)."""
    choices = r["choices"].split("|")
    if r["kind"] == "order":
        which = "first" if "first" in r["question"].lower() else "last"
        return choices[G.read_order(S, which)]
    if r["kind"] == "change":
        return choices[0 if G.read_change(S) else 1]
    m = S[:, 0] - S[:, 1]  # localize: thirds by time, not by count, since the frames are unevenly spaced
    z = G.scaled(m)
    pos = np.asarray(pos)
    thirds = [z[(pos >= a) & (pos < b)].mean() if ((pos >= a) & (pos < b)).any() else 0 for a, b in ((0, 16 / 3), (16 / 3, 32 / 3), (32 / 3, 16))]
    region = "throughout" if max(thirds) - min(thirds) < 0.25 else ["beginning", "middle", "end"][int(np.argmax(thirds))]
    cands = G.candidates(r)
    return choices[next((i for i, c in enumerate(cands) if any(w in c.lower() for w in G.REGIONS[region])), 0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    args = p.parse_args()
    rows = [r for f in args.csv for r in csv.DictReader(open(f)) if r["curves"]]
    res = {"8 frames": [], "8 + look closer": [], "16 frames": []}
    used = []
    for r in rows:
        S16 = np.array(json.loads(r["curves"]))
        coarse = list(range(1, 16, 2))
        S8 = S16[coarse]
        res["8 frames"].append(answer(r, S8, coarse) == r["answer"])
        res["16 frames"].append(answer(r, S16, list(range(16))) == r["answer"])
        if r["kind"] == "localize":
            P = (S8[:, :1] - S8[:, 1:2])
            Z = G.scaled(P[:, 0])[:, None]
        else:
            P = np.exp(S8 - S8.max(1, keepdims=True))
            P /= P.sum(1, keepdims=True)
            Z = np.stack([G.scaled(P[:, o]) for o in range(P.shape[1])], 1)
        extra = {coarse[i] + 1 for i in crossings(Z)}  # the fine frame between the two coarse ones
        pos = sorted(set(coarse) | extra)
        used.append(len(pos))
        res["8 + look closer"].append(answer(r, S16[pos], pos) == r["answer"])
    for k, v in res.items():
        print(f"{k:18s} {np.mean(v):.1%}")
    print(f"frames looked at with look-closer: mean {np.mean(used):.1f}, max {max(used)}")


if __name__ == "__main__":
    main()
