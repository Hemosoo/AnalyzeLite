"""Ask every question in questions.csv about its clip under each configuration, score it, and log timing.

    uv run run_eval.py ~/Downloads experiments/results.csv --frames 4 8 16
    uv run run_eval.py ~/Downloads out.csv --selector uniform segments --view squash roi --frames 8

A configuration is (selector, frame budget k, view). For each question one row records every readout:
    pred_generate  keyword match on the greedy free-text answer (the baseline readout)
    pred_choice    the allowed answer with the highest log-probability
    pred_perm      lettered questions: log-probabilities averaged over every cyclic order of the options
    pred_contrast  time-directional questions: log p(answer | clip) - log p(answer | clip played backwards),
                   on top of pred_perm's scores; other questions keep pred_perm
Rows are written as they finish, so a run that dies keeps its partial results. Use --resume to skip rows
already in the output file.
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
from engine import Engine, Memory, metadata
from questions import is_time_directional, letter_permutations, options

NUMBERS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}


def score(output, choices):
    """Return the first of the |-separated choices the output mentions, or "" if it mentions none."""
    opts = choices.split("|")
    for word in re.findall(r"[a-z0-9]+", output.lower()):
        word = NUMBERS.get(word, word)
        if word in opts:
            return word
    return ""


def clip_frames(path, selector, k, view, stride):
    """Pick and decode k frames. Returns (frames, metadata, indices, scan seconds, decode seconds)."""
    t0 = time.perf_counter()
    idx, s = F.select(path, selector, k, stride)
    t1 = time.perf_counter()
    frames, got = F.read_frames(path, idx)
    if view == "roi":
        if s is None:
            s = F.scan(path, stride)
        frames = F.apply_view(frames, "roi", F.roi_box(s, frames.shape[2], frames.shape[1]))
    else:
        frames = F.apply_view(frames, view)
    t2 = time.perf_counter()
    total, fps = F.probe(path)
    return frames, metadata(fps, total, got), got, t1 - t0, t2 - t1


def answer_question(eng, frames, meta, keys, q, contrast=True):
    """All readouts for one question. Returns a dict of row fields."""
    opts = options(q["choices"])
    choices = q["choices"].split("|")
    r = eng.answer(frames, meta, q["question"], keys=keys, options=opts, generate=True)
    out = {"output": r["output"], "encode_s": r["encode_s"], "prefill_s": r["prefill_s"]}
    s = r["scores"]
    out["pred_generate"] = score(r["output"], q["choices"])
    out["pred_choice"] = choices[int(np.argmax(s))]

    # permutation averaging for lettered options: score each cyclic order, map letters back to options
    perms = letter_permutations(q["question"])

    def perm_scores(fr, ks):
        if not perms:
            return eng.answer(fr, meta, q["question"], keys=ks, options=opts, generate=False)["scores"]
        acc = np.zeros(len(perms[0][1]))
        for text, perm in perms:
            sc = eng.answer(fr, meta, text, keys=ks, options=opts[: len(perm)], generate=False)["scores"]
            for j, orig in enumerate(perm):
                acc[orig] += sc[j]
        return acc / len(perms)

    sp = perm_scores(frames, keys) if perms else s
    out["pred_perm"] = choices[int(np.argmax(sp))]
    out["scores"] = json.dumps(np.round(s, 3).tolist())
    out["scores_perm"] = json.dumps(np.round(sp, 3).tolist())

    out["time_directional"] = int(is_time_directional(q["question"]))
    if contrast and out["time_directional"]:
        rev = frames[::-1].copy()
        rkeys = keys[::-1] if keys else None
        sr = perm_scores(rev, rkeys)
        c = (sp - sr) + 1e-3 * sp  # ties fall back to the plain scores
        out["pred_contrast"] = choices[int(np.argmax(c))]
        out["scores_rev"] = json.dumps(np.round(sr, 3).tolist())
    else:
        out["pred_contrast"] = out["pred_perm"]
        out["scores_rev"] = ""
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips_dir")
    p.add_argument("out_csv")
    p.add_argument("--questions", default="questions.csv")
    p.add_argument("--frames", type=int, nargs="+", default=[8])
    p.add_argument("--selector", nargs="+", default=["uniform"], choices=sorted(F.SELECTORS))
    p.add_argument("--view", nargs="+", default=["squash"], choices=sorted(F.VIEWS))
    p.add_argument("--model", default=None, help="Hugging Face id or local path (default SmolVLM2-500M)")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--stride", type=int, default=3, help="thumbnail stride for adaptive selectors")
    p.add_argument("--clips", nargs="*", help="only these clips")
    p.add_argument("--no-contrast", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    with open(args.questions) as f:
        questions = [q for q in csv.DictReader(f) if not args.clips or q["clip"] in args.clips]
    by_clip = defaultdict(list)
    for q in questions:
        by_clip[q["clip"]].append(q)

    import torch

    eng = Engine(**({"model_id": args.model} if args.model else {}), device=args.device, dtype=getattr(torch, args.dtype))
    model_name = (args.model or "SmolVLM2-500M").split("/")[-1]
    done = set()
    if args.resume and os.path.exists(args.out_csv):
        with open(args.out_csv) as f:
            done = {(r["selector"], r["budget"], r["view"], r["clip"], r["question"]) for r in csv.DictReader(f)}

    mode = "a" if done else "w"
    with open(args.out_csv, mode, newline="") as f:
        w = None
        for view in args.view:
            for selector in args.selector:
                for k in args.frames:
                    for clip, qs in by_clip.items():
                        todo = [q for q in qs if (selector, str(k), view, clip, q["question"]) not in done]
                        if not todo:
                            continue
                        path = os.path.join(args.clips_dir, clip)
                        frames, meta, got, scan_s, decode_s = clip_frames(path, selector, k, view, args.stride)
                        keys = [(clip, i, view) for i in got]
                        for q in todo:
                            t0 = time.perf_counter()
                            with Memory(eng.device) as mem:
                                res = answer_question(eng, frames, meta, keys, q, contrast=not args.no_contrast)
                            row = {
                                **q, "model": model_name, "selector": selector, "budget": k, "view": view, "frames": len(got),
                                "frame_idx": " ".join(map(str, got)), **res,
                                "correct": int(res["pred_generate"] == q["answer"]),
                                "scan_s": round(scan_s, 3), "decode_s": round(decode_s, 3),
                                "question_s": round(time.perf_counter() - t0, 3), "mem_gb": round(mem.gb, 2),
                            }
                            for key in ("encode_s", "prefill_s"):
                                row[key] = round(row[key], 3)
                            if w is None:
                                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                                if mode == "w":
                                    w.writeheader()
                            w.writerow(row)
                            f.flush()
                            marks = "".join(
                                "✓" if row[c] == q["answer"] else "✗"
                                for c in ("pred_generate", "pred_choice", "pred_perm", "pred_contrast")
                            )
                            print(f"[{selector} k={k} {view}] {marks} {clip} {q['question'][:60]!r} -> {res['output']!r}",
                                  flush=True)


if __name__ == "__main__":
    main()
