"""The general per-frame method: one-picture checks built from the question itself, for any video.

The 500M model recognises what is in one picture well but can't tell frame order. So a time question is turned
into the same question asked about one frame at a time, and code reads the answer off the curves:

    order        "What did the person do first? A) ... B) ..."  ->  ask "What did the person do? A) ... B) ..."
                 on each of N frames; each option's score over time, scaled to its own range, is that option's
                 curve; "first" = the option whose curve rises earliest, "last" = whose curve ends latest
    change       options "From X to Y" / "Y to X"  ->  ask "Which matches this moment? A) X B) Y" on each frame;
                 X more likely at the start and Y at the end -> "From X to Y"
    localize     "When does the action 'person reads a book' happen? beginning / middle / end / throughout"
                 ->  ask "Is this happening: person reads a book?" on each frame; where the curve is high
    start/end    "... at the end of the video?"  ->  the question without the time phrase, on the last frames
    otherwise    the normal answer from the whole clip (the adaptive algorithm's readouts)

Nothing names objects, gestures or places: the checks come from the question's own wording and options.

    uv run general.py ours runs/general-ours.csv                         # our 129 questions (clips/)
    uv run general.py tvbench runs/general-tv.csv --bench ~/bench/tvbench # TVBench subset
"""
import argparse
import csv
import json
import os
import re
import time
from collections import defaultdict

import numpy as np

import frames as F
from engine import Engine, metadata
from questions import options as choice_options
from run_eval import Asker, answer_question
from temporal import start_end, strip_first_last

LETTERED = re.compile(r"([A-D])\) (.+?)(?= [A-D]\) |\. Answer|\.$|\?$|$)")
REGIONS = {"beginning": ("beginning", "start"), "middle": ("middle",), "end": ("end",), "throughout": ("throughout", "entire", "whole")}


def candidates(q):
    """The answer options as text, in choice order: from 'A) x B) y' in the question, else the choices."""
    letters = dict(LETTERED.findall(q["question"]))
    choices = q["choices"].split("|")
    if letters and all(c.upper() in letters for c in choices):
        return [letters[c.upper()].strip().rstrip(".") for c in choices]
    # named options: "…, the wallet or the can?", "a thumbs up or a thumbs down first?" -> the full phrases
    m = re.search(r"\b(?:the|a|an) (\w+(?: \w+)?) or (?:the|a|an) (\w+(?: \w+)?)(?: first| last)?\?", q["question"].lower())
    if m:
        phrases = [m.group(1), m.group(2)]
        full = [next((p for p in phrases if c in p.split()), None) for c in choices]
        if all(full):
            return full
    # open questions: the fullest way of saying each allowed answer ("up" -> "thumbs up")
    from questions import surface_forms
    return [re.sub(r"^(?:the|a|an) ", "", max(surface_forms(c), key=len).lower()) for c in choices]


def split_change(c0, c1):
    """("x", "y") when the two options read "from x to y" and "from y to x" (any " to " split), else None."""
    clean = lambda c: re.sub(r"^(?:it goes )?(?:from )?", "", c.lower().rstrip("."))
    a, b = clean(c0), clean(c1)
    for m in re.finditer(r" to ", a):
        x, y = a[: m.start()], a[m.end() :]
        if b == f"{y} to {x}":
            return x, y
    return None


def kind(q):
    text, cands = q["question"], candidates(q)
    low = text.lower()
    stem = re.split(r" [A-D]\) ", text)[0]  # the question without its lettered options
    region = lambda c: next((r for r, ws in REGIONS.items() if any(w in c.lower() for w in ws)), None)
    if len(cands) >= 3 and all(region(c) for c in cands):
        return "localize"
    if start_end(stem):
        return "start_end"
    if len(cands) == 2 and split_change(*cands):
        return "change"
    if re.search(r"\b(first|last)\b", low) and "how many" not in low and "yes or no" not in low:
        return "order"
    return "other"


def frame_grid(path, n, t0=None, t1=None, scale=360):
    """n frames evenly spread over [t0, t1] seconds (the whole clip by default)."""
    total, fps = F.probe(path)
    a = 0 if t0 is None else max(int(t0 * fps), 0)
    b = total if t1 is None else min(int(t1 * fps), total)
    idx = F._distinct((a + (np.arange(n) + 0.5) * (b - a) / n).astype(int))
    fr, got = (F.read_frames_seek if max(idx) > 600 else F.read_frames)(path, idx)
    return F.downscale(fr, scale), metadata(fps, total, got), got


WINDOW = {"size": 1, "stride": 1}


def curves(a, question, opts, frames, size=None, stride=None):
    """Option scores for the question asked on each short stretch of frames: array (stretches, options). With
    size 1 every frame is asked about alone; with size 4, stride 2, each check sees 4 neighbouring frames, so
    it can see an action happen and not only what is visible."""
    size, stride = size or WINDOW["size"], stride or WINDOW["stride"]
    starts = range(0, max(len(frames) - size, 0) + 1, stride)
    return np.array([a.scores(question, opts, js=list(frames[s : s + size]))["scores"] for s in starts])


def scaled(c):
    span = c.max() - c.min()
    return (c - c.min()) / span if span > 0 else np.zeros_like(c)


def onset(z):
    return int(np.argmax(z >= 0.5))


def offset(z):
    return int(len(z) - 1 - np.argmax(z[::-1] >= 0.5))


def read_order(S, which, how="onset"):
    """S: (frames, options) log-probs. Each option's probability over time (softmax across options per frame),
    scaled to its own range. first = earliest onset (or centre of mass), last = latest offset."""
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    Z = np.stack([scaled(P[:, o]) for o in range(P.shape[1])], 1)
    t = np.arange(len(Z))
    if how == "com":
        com = [(Z[:, o] * t).sum() / max(Z[:, o].sum(), 1e-9) for o in range(Z.shape[1])]
        return int(np.argmin(com)) if which == "first" else int(np.argmax(com))
    if which == "first":
        on = [onset(Z[:, o]) for o in range(Z.shape[1])]
        return min(range(len(on)), key=lambda o: (on[o], -P[:, o].mean()))
    off = [offset(Z[:, o]) for o in range(Z.shape[1])]
    return max(range(len(off)), key=lambda o: (off[o], P[:, o].mean()))


def read_change(S, part=1 / 3):
    """S: (frames, 2) scores for states X, Y. X-ness at the start vs at the end."""
    d = S[:, 0] - S[:, 1]
    k = max(int(round(len(d) * part)), 1)
    return d[:k].mean() > d[-k:].mean()  # True: X at the start, Y at the end


def read_localize(m, cands, throughout=0.25):
    """m: yes-minus-no margin per frame. Throughout if the curve is about as high in every third (spread of the
    thirds' means under `throughout` of the curve's range), else the third where it is highest."""
    z = scaled(m)
    t = np.arange(len(z))  # thirds of the clip by time: frame i covers [i, i+1) of n equal steps
    n = len(z)
    thirds = [z[t < n / 3].mean(), z[(t >= n / 3) & (t < 2 * n / 3)].mean(), z[t >= 2 * n / 3].mean()]
    if max(thirds) - min(thirds) < throughout:
        region = "throughout"
    else:
        region = ["beginning", "middle", "end"][int(np.argmax(thirds))]
    for i, c in enumerate(cands):
        if any(w in c.lower() for w in REGIONS[region]):
            return i
    return 0


# Everyday verbs and the state each one leaves visible in a single frame. "onset": the action happens when the
# state starts (took X -> starts holding X); "offset": when it ends (put down X -> stops holding X). Objects
# come from the options or the question, so any object works; verbs not listed fall back to the general check.
VERBS = [
    (r"(?:took|take|takes|picked up|pick up|picks up|grabbed|grab|grabs|lifted|lift)", [("Is the person holding the {o}?", "onset"), ("Is the {o} on the table?", "offset")]),
    (r"(?:put on|puts on|wore|wear)", [("Is the person wearing the {o}?", "onset")]),
    (r"(?:put down|puts down|placed|place|set down)", [("Is the person holding the {o}?", "offset")]),
    (r"(?:opened|open|opens)", [("Is the {o} open?", "onset")]),
    (r"(?:closed|close|closes)", [("Is the {o} open?", "offset")]),
    (r"(?:sat|sit|sits)", [("Is the person sitting {p} the {o}?", "onset")]),
    (r"(?:lied|lay|lie|lies|lay down)", [("Is the person lying {p} the {o}?", "onset")]),
    (r"(?:held|hold|holds)", [("Is the person holding the {o}?", "onset")]),
    (r"(?:drank|drink|drinks)", [("Is the person drinking from the {o}?", "onset")]),
    (r"(?:make|makes|made|give|gives|gave|show|shows|showed)", [("Is the hand showing {a} {o}?", "onset")]),
    (r"(?:ate|eat|eats)", [("Is the person eating the {o}?", "onset")]),
]


def state_checks(q, cand):
    """[(probe text, 'onset'|'offset')] for one option, or None if its verb isn't known. The option is either a
    whole action ("Took the towel.") or an object whose verb is in the question ("Which object did I pick up
    first? A) wallet")."""
    text = cand.lower().rstrip(".")
    stem = re.split(r" [A-D]\) ", q["question"])[0].lower()  # the question without its options
    found = None
    for verb, checks in VERBS:  # the option names its own action
        m = re.match(rf"^{verb}\b\s*(on|at|in|from)?\s*(?:the |a |an )?(.+)$", text)
        if m:
            found = (checks, m.group(2), m.group(1))
            break
    if not found:
        for verb, checks in VERBS:  # the option is an object, the verb is in the question
            if re.search(rf"\b{verb}\b", stem):
                found = (checks, re.sub(r"^(?:the |a |an )", "", text), None)
                break
    if not found:
        return None
    checks, obj, prep = found
    obj = obj.replace("/", " or ")
    art = "an" if obj[:1] in "aeiou" else "a"
    return [(c.format(o=obj, p=prep or "on", a=art), pol) for c, pol in checks]


def read_states(per_option, which):
    """per_option: one list per option of (yes-no margins over frames, polarity), or None for options whose verb
    is unknown. Each option's event curve is the mean of its checks scaled to their own range (offset checks
    flipped); a check whose object never shows (margin never above 0) is dropped. first = the option whose
    curve starts earliest (first reaches one half), last = the one that ends latest (last at one half or more)."""
    times = []
    for checks in per_option:
        zs = []
        for m, pol in checks or []:
            m = np.asarray(m)
            if m.max() <= 0 and pol == "offset":  # never on the table: this cue says nothing
                continue
            z = scaled(m)
            zs.append(z if pol == "onset" else 1 - z)
        z = np.mean(zs, 0) if zs else None
        times.append(None if z is None else onset(z) if which == "first" else offset(z))
    if any(t is None for t in times):
        return None
    return int(np.argmin(times)) if which == "first" else int(np.argmax(times))


def states(a, q, frames):
    """The verb-state readout for an order question, or None. Returns (choice index, curves dict)."""
    if kind(q) != "order":
        return None, None
    which = "first" if re.search(r"\bfirst\b", q["question"], re.I) else "last"
    plan = [state_checks(q, cand) for cand in candidates(q)]
    if any(p is None for p in plan):
        return None, None
    probes = sorted({probe for checks in plan for probe, _ in checks})
    # frame by frame, every check on that frame: the frame's part of the prompt is computed once and reused
    margins = {p: [] for p in probes}
    for j in frames:
        for p in probes:
            s = a.scores(p + " Answer yes or no.", [["Yes"], ["No"]], js=[j])["scores"]
            margins[p].append(s[0] - s[1])
    per_option = [[(np.array(margins[p]), pol) for p, pol in checks] for checks in plan]
    log = {p: np.round(margins[p], 3).tolist() for p in probes}
    return read_states(per_option, which), log


def general(a, q, frames, how="onset", throughout=0.25):
    """The general readout. Returns (choice index or None, kind, detail)."""
    k = kind(q)
    cands = candidates(q)
    opts = choice_options(q["choices"])
    if k == "order":
        which = "first" if re.search(r"\bfirst\b", q["question"], re.I) else "last"
        S = curves(a, strip_first_last(q["question"]), opts, frames)
        return read_order(S, which, how), k, S
    if k == "change":
        x, y = split_change(*cands)  # option 0 goes from x to y
        context = q["question"].split("?")[0] + "? " if "?" in q["question"] else ""
        probe = f"{context}Which of these matches this moment of the video? A) {x} B) {y}. Answer with the letter."
        S = curves(a, probe, [["A"], ["B"]], frames)
        return (0 if read_change(S) else 1), k, S
    if k == "localize":
        m = re.search(r"'([^']+)'|\"([^\"]+)\"", q["question"])
        event = (m.group(1) or m.group(2)) if m else q["question"]
        S = curves(a, f"Is this happening: {event}? Answer yes or no.", [["Yes"], ["No"]], frames)
        return read_localize(S[:, 0] - S[:, 1], cands, throughout), k, S
    return None, k, None


PER_TASK = {"action_sequence": 80, "scene_transition": 60, "action_localization": 60}


def tvbench_rows(bench):
    """TVBench subset as questions.csv-style rows: lettered options in the question, letter answers. The first
    PER_TASK questions of each task in subset.json (a seeded random sample)."""
    rows, n = [], defaultdict(int)
    for x in json.load(open(os.path.join(bench, "subset.json"))):
        n[x["task"]] += 1
        if n[x["task"]] > PER_TASK.get(x["task"], 0):
            continue
        letters = "abcd"[: len(x["candidates"])]
        opts = " ".join(f"{l.upper()}) {c.rstrip('.')}" for l, c in zip(letters, x["candidates"]))
        rows.append({
            "clip": os.path.join(x["task"], x["video"]), "type": x["task"],
            "question": f"{x['question']} {opts}. Answer with the letter.",
            "choices": "|".join(letters), "answer": letters[x["candidates"].index(x["answer"])],
            "t0": x.get("start"), "t1": x.get("end"), "qid": f"{x['task']}:{x['idx']}",
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["ours", "tvbench"])
    p.add_argument("out_csv")
    p.add_argument("--clips", default="clips")
    p.add_argument("--bench", default="/home/claude/bench/tvbench")
    p.add_argument("--probe-frames", type=int, default=16)
    p.add_argument("--frames", type=int, default=8, help="frames for the whole-clip baseline")
    p.add_argument("--window", type=int, default=1, help="frames per check (1 = single frames)")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--only", default=None, help="only questions of this kind")
    p.add_argument("--states", action="store_true", help="only the verb-state readout (order questions), no baseline")
    p.add_argument("--part", type=int, default=0, help="this process's share (of --parts)")
    p.add_argument("--parts", type=int, default=1)
    args = p.parse_args()
    WINDOW.update(size=args.window, stride=args.stride)

    if args.which == "ours":
        rows = list(csv.DictReader(open("questions.csv")))
        root = args.clips
    else:
        rows = tvbench_rows(args.bench)
        root = os.path.join(args.bench, "videos")
    if args.only:
        rows = [r for r in rows if kind(r) == args.only]
    by_clip = defaultdict(list)
    for r in rows:
        by_clip[(r["clip"], r.get("t0"), r.get("t1"))].append(r)
    keys = sorted(by_clip, key=str)[args.part :: args.parts]

    done = set()
    if os.path.exists(args.out_csv):
        done = {(r["clip"], r["question"]) for r in csv.DictReader(open(args.out_csv))}
    eng = Engine()
    out = open(args.out_csv, "a", newline="")
    w = None
    for clip, t0, t1 in keys:
        qs = [q for q in by_clip[(clip, t0, t1)] if (q["clip"], q["question"]) not in done]
        if not qs:
            continue
        path = os.path.join(root, clip)
        eng.features.clear()  # one clip at a time: keep memory flat
        eng._prefix.clear()
        # per-frame checks: 16 frames across the clip (or the allowed interval); the whole-clip baseline sees
        # every other one of them (8 frames, evenly spread), so their encodings are shared
        fp, mp, gp = frame_grid(path, args.probe_frames, t0, t1)
        ap = Asker(eng, fp, mp, [(clip, i, "squash", 360) for i in gp])
        js = list(range(1, len(gp), max(len(gp) // args.frames, 1)))[: args.frames]
        fb, mb, kb = ap.sub(js)
        ab = Asker(eng, fb, mb, kb)
        for q in qs:
            t = time.perf_counter()
            tok0, enc0 = eng.tokens_run, eng.frames_encoded
            if args.states:
                pick, log = states(ap, q, list(range(len(gp))))
                row = {"clip": q["clip"], "type": q["type"], "question": q["question"], "choices": q["choices"],
                       "answer": q["answer"], "kind": kind(q),
                       "pred_state": q["choices"].split("|")[pick] if pick is not None else "",
                       "state_curves": json.dumps(log) if log else "", "seconds": round(time.perf_counter() - t, 2),
                       "tokens": eng.tokens_run - tok0, "encoded": eng.frames_encoded - enc0}
                if w is None:
                    w = csv.DictWriter(out, fieldnames=list(row))
                    if not done:
                        w.writeheader()
                w.writerow(row)
                out.flush()
                print(f"{'✓' if row['pred_state'] == q['answer'] else ('·' if not row['pred_state'] else '✗')} {clip} {q['question'][:60]!r}", flush=True)
                continue
            base = answer_question(ab, q, perm=False, contrast=True, generate=False, halves=False)
            pick, k, S = general(ap, q, list(range(len(gp))))
            choices = q["choices"].split("|")
            row = {
                "clip": q["clip"], "type": q["type"], "question": q["question"], "choices": q["choices"],
                "answer": q["answer"], "kind": k, "pred_choice": base["pred_choice"],
                "pred_contrast": base["pred_contrast"], "pred_ground": base["pred_ground"],
                "pred_general": choices[pick] if pick is not None else "",
                "scores": base["scores"], "scores_rev": base["scores_rev"], "scores_ground": base["scores_ground"],
                "curves": json.dumps(np.round(S, 3).tolist()) if S is not None else "",
                "time_directional": base["time_directional"], "seconds": round(time.perf_counter() - t, 2),
            }
            if w is None:
                w = csv.DictWriter(out, fieldnames=list(row))
                if not done:
                    w.writeheader()
            w.writerow(row)
            out.flush()
            mark = lambda c: "✓" if row[c] == q["answer"] else ("·" if not row[c] else "✗")
            print(f"{mark('pred_choice')}{mark('pred_contrast')}{mark('pred_general')} {k:10s} {clip} {q['question'][:60]!r}", flush=True)


if __name__ == "__main__":
    main()
