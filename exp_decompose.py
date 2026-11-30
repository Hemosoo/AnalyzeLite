"""Time questions answered by decomposition: the model only looks at one frame at a time, and code works out
the order.

The 500M model recognises things in a single picture well (presence questions: 20/20) but can't tell the order
of frames. So each time question is parsed into one-picture probes, the probes are asked on every frame, and a
small program turns the per-frame answers into the answer:

    pick-up order   "Which object did I pick up first/last, the X or the Y?"
                    probe "Is a hand holding the X?" on every frame; each object's curve is scaled to its own
                    range, and its onset is the first frame past half of that range. First = earliest onset,
                    last = latest onset among objects that were picked up at all.
    gesture order   "Which gesture comes first / last / right after the peace sign?"
                    probe "Is the hand showing a thumbs up?" etc.; same onsets.
    state change    "Is the hand counting up or down?", "Are cards added or removed?", "Did I open or close the
                    bottle?" probe a count or a state on the first and last frames and compare.

    uv run exp_decompose.py clips runs/decompose.json --frames 16          # probe (runs the model)
    uv run exp_decompose.py clips runs/decompose.json --score [--frames 8] # programs only, from saved probes
"""
import argparse
import csv
import json
import os
import re

import numpy as np

OBJECTS = {"wallet": "wallet", "can": "can", "bottle": "water bottle", "water bottle": "water bottle"}
GESTURES = {"thumbs up": "up", "thumbs down": "down", "peace sign": "peace", "open palm": "palm"}
NUM = [str(i) for i in range(7)]


def _name(x):
    return re.sub(r"^(the|a|an) ", "", x.strip().lower())


def parse(q):
    """The program for a time question, or None. Returns (kind, details). Objects, gestures and states come from
    the question's own wording and options, so new objects work without changes."""
    text = q["question"]
    low = text.lower()
    choices = q["choices"].split("|")
    letters = {k.lower(): v.strip() for k, v in re.findall(r"([A-D])\) ([^.?]+?)(?= [A-D]\)|\.)", text)}
    if "yes or no" in low or "how many" in low:
        return None
    if "pick up" in low and ("first" in low or "last" in low):
        which = "first" if "first" in low else "last"
        if letters:
            objs = {k: _name(v) for k, v in letters.items()}
        else:
            named = re.findall(r"the ([a-z ]+?) or the ([a-z ]+?)\?", low)
            full = [_name(x) for x in named[0]] if named else []
            objs = {c: next((f for f in full if f.endswith(c) or c in f.split()), c) for c in choices}
        return "pickup", {"which": which, "objs": objs}
    if "gesture" in low or "thumbs" in low:
        which = "after_peace" if "right after the peace sign" in low else "first" if "first" in low else "last" if "last" in low else None
        if not which:
            return None
        words = {"up": "thumbs up", "down": "thumbs down", "peace": "peace sign", "palm": "open palm"}
        gs = dict(letters) if letters else {c: words[c] for c in choices}
        return "gesture", {"which": which, "gestures": gs}
    m = re.search(r"number of ([a-z ]+?) (?:on the table )?(?:go|goes|change)", low)
    if ("finger" in low and "change" in low) or "counting up" in low or "counting down" in low:
        return "change", {"count": "fingers", "letters": letters}
    if m or ("cards" in low and ("added" in low or "removed" in low)):
        thing = "cards" if not m else m.group(1).replace("raised ", "")
        return "change", {"count": thing, "letters": letters}
    m = re.search(r"what happens to the ([a-z ]+?)\? it goes from", low)
    if m:
        return "change", {"state": m.group(1), "letters": letters}
    m = re.search(r"(?:open|close) the ([a-z ]+?) or|the ([a-z ]+?)\? a\) (?:took|put) the cap", low)
    if m:
        return "change", {"state": m.group(1) or m.group(2), "letters": letters}
    return None


VARIANT = {"pickup": "table", "place": "table"}


def probes_for(kind, d):
    """The one-picture questions a program needs: (key, question text, options)."""
    yn = [["Yes"], ["No"]]
    if kind == "pickup":
        objs = sorted(set(d["objs"].values()))
        if VARIANT["pickup"] == "table":  # picked up = gone from the table
            be = lambda o: "Are" if o.endswith("s") and not o.endswith("ss") else "Is"
            return [(f"table:{o}", f"{be(o)} the {o} on the {VARIANT['place']}? Answer yes or no.", yn) for o in objs]
        return [(f"hold:{o}", f"Is a hand holding the {o}? Answer yes or no.", yn) for o in objs]
    if kind == "gesture":
        gs = set(d["gestures"].values()) | ({"peace sign"} if d["which"] == "after_peace" else set())
        art = lambda g: "an" if g[0] in "aeiou" else "a"
        return [(f"gesture:{g}", f"Is the hand showing {art(g)} {g}? Answer yes or no.", yn) for g in sorted(gs)]
    if "count" in d:
        if d["count"] == "fingers":
            return [("count:fingers", "How many fingers are held up? Answer with a number.", [[n] for n in NUM])]
        return [(f"count:{d['count']}", f"How many {d['count']} are on the table? Answer with a number.", [[n] for n in NUM])]
    # a state that changes: is the thing open? (a bottle with its cap off is open)
    return [(f"open:{d['state']}", f"Is the {d['state']} open? Answer yes or no.", yn)]


def onset(curve):
    """First position where the curve, scaled to its own range, reaches one half."""
    c = np.asarray(curve, float)
    span = c.max() - c.min()
    if span <= 0:
        return len(c)
    z = (c - c.min()) / span
    return int(np.argmax(z >= 0.5))


def offset(curve):
    """Last position where the curve, scaled to its own range, is at least one half."""
    c = np.asarray(curve, float)
    span = c.max() - c.min()
    if span <= 0:
        return -1
    z = (c - c.min()) / span
    return int(len(z) - 1 - np.argmax(z[::-1] >= 0.5))


def run_program(kind, d, P, q):
    """P: probe key -> list over frames of score vectors. Returns the predicted choice."""
    choices = q["choices"].split("|")
    if kind in ("pickup", "gesture"):
        names = d["objs"] if kind == "pickup" else d["gestures"]
        pref = (VARIANT["pickup"] + ":") if kind == "pickup" else "gesture:"
        sign = -1 if pref == "table:" else 1  # off the table = picked up
        margin = {n: [sign * (s[0] - s[1]) for s in P[pref + n]] for n in set(names.values())}
        if pref == "table:":  # an object can only be picked up from the table if it was ever on it
            present = {n for n in margin if max(s[0] - s[1] for s in P[pref + n]) > 0}
            margin = {n: m for n, m in margin.items() if n in present} or margin
        on = {n: onset(m) for n, m in margin.items()}
        if d["which"] == "first":
            pick = min(on, key=lambda n: (on[n], -max(margin[n])))
        elif d["which"] == "last" and kind == "gesture":  # the gesture shown latest: latest end, not start
            off = {n: offset(m) for n, m in margin.items()}
            pick = max(off, key=lambda n: (off[n], max(margin[n])))
        elif d["which"] == "last":
            # the latest onset among items that clearly happen (their peak is above the median peak)
            peaks = {n: max(m) for n, m in margin.items()}
            seen = [n for n in on if peaks[n] >= np.median(list(peaks.values()))] or list(on)
            pick = max(seen, key=lambda n: (on[n], max(margin[n])))
        else:  # right after the peace sign
            t = onset([s[0] - s[1] for s in P["gesture:peace sign"]])
            later = {n: on[n] for n in on if n != "peace sign" and on[n] > t}
            pick = min(later, key=later.get) if later else min(on, key=lambda n: abs(on[n] - t) if n != "peace sign" else 99)
        key = next(k for k, v in names.items() if v == pick)
        if kind == "gesture" and not d.get("lettered") and key not in choices:
            key = {"thumbs up": "up", "thumbs down": "down", "peace sign": "peace", "open palm": "palm"}[pick]
        return key
    # state change: first frame vs last frame
    key = probes_for(kind, d)[0][0]
    first, last = P[key][0], P[key][-1]
    if "count" in d:
        soft = lambda s: np.exp(np.array(s) - max(s)) / np.exp(np.array(s) - max(s)).sum()
        up = float(soft(last) @ np.arange(len(last))) > float(soft(first) @ np.arange(len(first)))
        words = ("goes up", "added", "up") if up else ("goes down", "removed", "down")
        for k, v in d["letters"].items():
            if any(w in v for w in words):
                return k
        return next((c for c in choices if c in words), choices[0])
    opened = (last[0] - last[1]) > (first[0] - first[1])  # more "open" at the end than at the start
    open_words, closed_words = ("off", "open", "took the cap off"), ("on", "closed", "close", "put the cap on")
    for k, v in d["letters"].items():
        if v.startswith("took") or v.startswith("put"):  # "took the cap off" / "put the cap on"
            if (v.startswith("took")) == opened:
                return k
        else:  # "off to on", "open to closed": the end state
            end = v.split(" to ")[-1]
            if (end in open_words) == opened:
                return k
    return ("open" if opened else "close") if "open" in choices else choices[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips_dir")
    p.add_argument("out_json")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--scale", type=int, default=360)
    p.add_argument("--score", action="store_true", help="only run the programs on saved probes")
    p.add_argument("--questions", default="questions.csv")
    p.add_argument("--pickup", default="table", choices=["hold", "table"], help="holding probe (first try) or on-the-table probe")
    p.add_argument("--place", default="table", help='where objects stand, for the on-the-table probe ("shelf" for the fridge clips)')
    args = p.parse_args()
    VARIANT.update(pickup=args.pickup, place=args.place)
    qs = list(csv.DictReader(open(args.questions)))
    progs = [(q, parse(q)) for q in qs]
    progs = [(q, pr) for q, pr in progs if pr]

    if not args.score:
        import frames as F
        from engine import Engine, metadata
        from run_eval import Asker

        eng = Engine()
        store = json.load(open(args.out_json)) if os.path.exists(args.out_json) else {}
        for clip in sorted({q["clip"] for q, _ in progs}):
            need = {}
            for q, (kind, d) in progs:
                if q["clip"] == clip:
                    for key, text, opts in probes_for(kind, d):
                        need[key] = (text, opts)
            path = os.path.join(args.clips_dir, clip)
            total, fps = F.probe(path)
            idx = F.uniform(total, args.frames)
            fr, got = F.read_frames(path, idx)
            fr = F.downscale(fr, args.scale)
            meta = metadata(fps, total, got)
            a = Asker(eng, fr, meta, [(clip, i, "squash", args.scale) for i in got])
            store.setdefault(clip, {"frames": got})
            for key, (text, opts) in need.items():
                if key in store[clip]:
                    continue
                store[clip][key] = [np.round(a.scores(text, opts, js=[j])["scores"], 3).tolist() for j in range(len(got))]
                print(clip, key, [round(s[0] - s[1], 1) if len(s) == 2 else int(np.argmax(s)) for s in store[clip][key]], flush=True)
            json.dump(store, open(args.out_json, "w"))

    store = json.load(open(args.out_json))
    right = {}
    for q, (kind, d) in progs:
        P = store[q["clip"]]
        n = len(P["frames"])
        step = max(n // args.frames, 1)
        P = {k: (v[::step] if isinstance(v, list) and k != "frames" else v) for k, v in P.items()}
        pred = run_program(kind, d, P, q)
        right[(q["clip"], q["question"])] = pred == q["answer"]
        print(f"{'✓' if pred == q['answer'] else '✗'} {q['type']:12s} {q['clip']} {q['question'][:70]!r} -> {pred} (answer {q['answer']})")
    by = {}
    for (q, (kind, d)) in progs:
        by.setdefault(q["type"], []).append(right[(q["clip"], q["question"])])
    print({t: f"{sum(v)}/{len(v)}" for t, v in by.items()}, f"total {sum(right.values())}/{len(right)}")


if __name__ == "__main__":
    main()
