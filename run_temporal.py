"""Per-frame temporal readout (temporal.py) for the questions its rules cover, under given configurations.
Writes one row per covered question; analyze.py merges it with run_eval.py results as pred_temporal.

    uv run run_temporal.py clips runs/temporal.csv --selector uniform segments --frames 4 8 16
"""
import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np

import frames as F
from engine import Engine, metadata
from run_eval import clip_frames
from temporal import first_last, option_forms, order_from_scores, probe_question, start_end
from questions import options


def temporal_answer(eng, frames, meta, keys, q):
    """(program, prediction or "", detail) for one question, or None if no rule covers it."""
    choices = q["choices"].split("|")
    total, fps = meta.total_num_frames, meta.fps
    idx = list(meta.frames_indices)
    se = start_end(q["question"])
    if se:
        which, text = se
        j = 0 if which == "first" else len(idx) - 1
        r = eng.answer(frames[j : j + 1], metadata(fps, total, [idx[j]]), text, keys=[keys[j]],
                       options=options(q["choices"]), generate=False)
        return "start_end", choices[int(np.argmax(r["scores"]))], f"frame {idx[j]}: {text}"
    which = first_last(q["question"])
    if which:
        probe = probe_question(q["question"])
        forms = option_forms(q["question"], q["choices"])
        S = np.array([
            eng.answer(frames[j : j + 1], metadata(fps, total, [idx[j]]), probe, keys=[keys[j]], options=forms,
                       generate=False)["scores"]
            for j in range(len(idx))
        ])
        o = order_from_scores(S, which)
        if o is None:
            return "first_last", "", "no order"
        # lettered questions answer with the letter of the option; others with the option keyword
        return "first_last", choices[o], f"{which}: option {o}; {probe}"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips_dir")
    p.add_argument("out_csv")
    p.add_argument("--questions", default="questions.csv")
    p.add_argument("--frames", type=int, nargs="+", default=[8])
    p.add_argument("--selector", nargs="+", default=["uniform"])
    p.add_argument("--view", nargs="+", default=["squash"])
    p.add_argument("--only", choices=["start_end", "first_last"], default=None)
    args = p.parse_args()

    with open(args.questions) as f:
        by_clip = defaultdict(list)
        for q in csv.DictReader(f):
            se, fl = start_end(q["question"]), first_last(q["question"])
            if (se and args.only != "first_last") or (fl and args.only != "start_end"):
                by_clip[q["clip"]].append(q)
    eng = Engine()
    with open(args.out_csv, "w", newline="") as f:
        w = None
        for view in args.view:
            for selector in args.selector:
                for k in args.frames:
                    for clip, qs in by_clip.items():
                        frames, meta, got, _, _ = clip_frames(os.path.join(args.clips_dir, clip), selector, k, view, 3)
                        keys = [(clip, i, view) for i in got]
                        for q in qs:
                            t0 = time.perf_counter()
                            program, pred, detail = temporal_answer(eng, frames, meta, keys, q)
                            row = {"clip": clip, "question": q["question"], "type": q["type"], "answer": q["answer"],
                                   "selector": selector, "budget": k, "view": view, "program": program,
                                   "pred_temporal": pred, "detail": detail,
                                   "temporal_s": round(time.perf_counter() - t0, 3)}
                            if w is None:
                                w = csv.DictWriter(f, fieldnames=list(row))
                                w.writeheader()
                            w.writerow(row)
                            f.flush()
                            print(f"[{selector} k={k}] {'✓' if pred == q['answer'] else '✗'} {program} {clip} "
                                  f"{q['question'][:55]!r} -> {pred!r} ({detail})", flush=True)


if __name__ == "__main__":
    main()
