"""Ask every question in questions.csv about its clip under each configuration, score it, and log cost.

    uv run run_eval.py clips runs/results.csv --frames 4 8 16
    uv run run_eval.py clips runs/r.csv --selector uniform segments_stable --scale 0 360 --prompt default ordinal

A configuration is (selector, frame budget k, view, scale, prompt). For each question one row records every
readout computed in one pass:
    pred_generate  keyword match on the greedy free-text answer (the baseline readout)
    pred_choice    the allowed answer with the highest log-probability
    pred_perm      lettered questions: log-probabilities averaged over every cyclic order of the options
    pred_contrast  time-direction questions: log p(answer | clip) - log p(answer | clip played backwards)
    pred_ground    start/end questions: the question without "at the end of the video", asked about the
                   last (or first) chosen frame alone
    pred_half      first/last questions: the question without "first"/"last", asked about the chosen frames
                   in the first (or second) half of the clip
    pred_halfc     first/last questions: scores on the first half minus scores on the second (or the reverse),
                   so objects visible all through cancel out
scores_ground and scores_half (the asked half, then the other) log the option scores behind those readouts.
analyze.py adds pred_calibrated and pred_pipeline. Rows are written as they finish; --resume skips rows already
in the output file.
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
from temporal import first_last, start_end, strip_first_last

NUMBERS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}


def score(output, choices):
    """Return the first of the |-separated choices the output mentions, or "" if it mentions none."""
    opts = choices.split("|")
    for word in re.findall(r"[a-z0-9]+", output.lower()):
        word = NUMBERS.get(word, word)
        if word in opts:
            return word
    return ""


def clip_frames(path, selector, k, view, stride, scale=0):
    """Pick and decode k frames. Returns (frames, metadata, indices, scan seconds, decode seconds)."""
    t0 = time.perf_counter()
    idx, s = F.select(path, selector, k, stride)
    t1 = time.perf_counter()
    frames, got = F.read_frames(path, idx)
    frames = F.downscale(frames, scale)
    if view in ("roi", "spotlight"):
        if s is None:
            s = F.scan(path, stride)
        box = F.roi_box if view == "roi" else F.spotlight_mask
        frames = F.apply_view(frames, view, box(s, frames.shape[2], frames.shape[1]))
    else:
        frames = F.apply_view(frames, view)
    t2 = time.perf_counter()
    total, fps = F.probe(path)
    return frames, metadata(fps, total, got), got, t1 - t0, t2 - t1


class Asker:
    """Runs the readouts for one question about one set of frames."""

    def __init__(self, eng, frames, meta, keys, style="default"):
        self.eng, self.frames, self.meta, self.keys, self.style = eng, frames, meta, keys, style

    def sub(self, js):
        """The same clip restricted to frame positions js."""
        m = metadata(self.meta.fps, self.meta.total_num_frames, [self.meta.frames_indices[j] for j in js])
        return self.frames[js], m, [self.keys[j] for j in js]

    def scores(self, question, opts, js=None, reverse=False, generate=False):
        fr, m, ks = (self.frames, self.meta, self.keys) if js is None else self.sub(js)
        if reverse:
            fr, ks = fr[::-1].copy(), ks[::-1]
        return self.eng.answer(fr, m, question, keys=ks, options=opts, generate=generate, style=self.style)


def answer_question(a: Asker, q, perm=True, contrast=True, generate=True, halves=True):
    """All readouts for one question. Returns a dict of row fields."""
    opts = options(q["choices"])
    choices = q["choices"].split("|")
    best = lambda s: choices[int(np.argmax(s))]
    r = a.scores(q["question"], opts, generate=generate)
    out = {"output": r.get("output", ""), "encode_s": r["encode_s"], "prefill_s": r["prefill_s"]}
    s = r["scores"]
    out["pred_generate"] = score(out["output"], q["choices"]) if generate else ""
    out["pred_choice"] = best(s)

    perms = letter_permutations(q["question"]) if perm else []

    def perm_scores(reverse):
        if not perms:
            return a.scores(q["question"], opts, reverse=reverse)["scores"] if reverse else s
        acc = np.zeros(len(perms[0][1]))
        for text, order in perms:
            sc = a.scores(text, opts[: len(order)], reverse=reverse)["scores"]
            for j, orig in enumerate(order):
                acc[orig] += sc[j]
        return acc / len(perms)

    sp = perm_scores(False)
    out["pred_perm"] = best(sp)
    out["scores"] = json.dumps(np.round(s, 3).tolist())
    out["scores_perm"] = json.dumps(np.round(sp, 3).tolist())

    out["time_directional"] = int(is_time_directional(q["question"]))
    out["pred_contrast"], out["scores_rev"] = out["pred_perm"], ""
    if contrast and out["time_directional"]:
        sr = perm_scores(True)
        out["pred_contrast"] = best((sp - sr) + 1e-3 * sp)  # ties fall back to the plain scores
        out["scores_rev"] = json.dumps(np.round(sr, 3).tolist())

    n = len(a.meta.frames_indices)
    out["pred_ground"] = out["pred_half"] = out["pred_halfc"] = out["scores_ground"] = out["scores_half"] = ""
    se = start_end(q["question"])
    if se:
        which, text = se
        sg = a.scores(text, opts, js=[0 if which == "first" else n - 1])["scores"]
        out["pred_ground"] = best(sg)
        out["scores_ground"] = json.dumps(np.round(sg, 3).tolist())
    which = first_last(q["question"]) if halves else None
    if which:
        text = strip_first_last(q["question"])
        mid = a.meta.total_num_frames / 2
        first = [j for j, i in enumerate(a.meta.frames_indices) if i < mid] or [0]
        second = [j for j, i in enumerate(a.meta.frames_indices) if i >= mid] or [n - 1]
        s1 = a.scores(text, opts, js=first)["scores"]
        s2 = a.scores(text, opts, js=second)["scores"]
        mine, other = (s1, s2) if which == "first" else (s2, s1)
        out["pred_half"] = best(mine)
        out["pred_halfc"] = best((mine - other) + 1e-3 * mine)
        out["scores_half"] = json.dumps([np.round(mine, 3).tolist(), np.round(other, 3).tolist()])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips_dir")
    p.add_argument("out_csv")
    p.add_argument("--questions", default="questions.csv")
    p.add_argument("--frames", type=int, nargs="+", default=[8])
    p.add_argument("--selector", nargs="+", default=["uniform"], type=F.valid_selector,
                   help=f"one of {sorted(F.SELECTORS)}, or name/N.p for an interleaved part of an N-frame selection")
    p.add_argument("--view", nargs="+", default=["squash"], choices=sorted(F.VIEWS))
    p.add_argument("--scale", type=int, nargs="+", default=[0], help="downscale frames to this short side (0 = as is)")
    p.add_argument("--prompt", nargs="+", default=["default"], choices=["default", "ordinal"])
    p.add_argument("--model", default=None, help="Hugging Face id or local path (default SmolVLM2-500M)")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--stride", type=int, default=3, help="thumbnail stride for adaptive selectors")
    p.add_argument("--clips", nargs="*", help="only these clips")
    p.add_argument("--no-contrast", action="store_true")
    p.add_argument("--no-perm", action="store_true")
    p.add_argument("--no-generate", action="store_true")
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
    key = lambda sel, k, view, scale, prompt, clip, question: (sel, str(k), view, str(scale), prompt, clip, question)
    done = set()
    if args.resume and os.path.exists(args.out_csv):
        with open(args.out_csv) as f:
            done = {key(r["selector"], r["budget"], r["view"], r.get("scale", "0"), r.get("prompt", "default"),
                        r["clip"], r["question"]) for r in csv.DictReader(f)}
    mode = "a" if done else "w"
    with open(args.out_csv, mode, newline="") as f:
        w = None
        for prompt in args.prompt:
            for scale in args.scale:
                for view in args.view:
                    for selector in args.selector:
                        for k in args.frames:
                            for clip, qs in by_clip.items():
                                todo = [q for q in qs if key(selector, k, view, scale, prompt, clip, q["question"]) not in done]
                                if not todo:
                                    continue
                                path = os.path.join(args.clips_dir, clip)
                                frames, meta, got, scan_s, decode_s = clip_frames(path, selector, k, view, args.stride, scale)
                                keys = [(clip, i, view, scale) + ((j,) if view == "number" else ()) for j, i in enumerate(got)]
                                asker = Asker(eng, frames, meta, keys, prompt)
                                for q in todo:
                                    t0 = time.perf_counter()
                                    with Memory(eng.device) as mem:
                                        res = answer_question(asker, q, perm=not args.no_perm, contrast=not args.no_contrast,
                                                              generate=not args.no_generate)
                                    row = {
                                        **q, "model": model_name, "selector": selector, "budget": k, "view": view,
                                        "scale": scale, "prompt": prompt, "frames": len(got),
                                        "frame_idx": " ".join(map(str, got)), **res,
                                        "correct": int(res["pred_generate"] == q["answer"]),
                                        "scan_s": round(scan_s, 3), "decode_s": round(decode_s, 3),
                                        "question_s": round(time.perf_counter() - t0, 3), "mem_gb": round(mem.gb, 2),
                                    }
                                    for c in ("encode_s", "prefill_s"):
                                        row[c] = round(row[c], 3)
                                    if w is None:
                                        w = csv.DictWriter(f, fieldnames=list(row.keys()))
                                        if mode == "w":
                                            w.writeheader()
                                    w.writerow(row)
                                    f.flush()
                                    marks = "".join("✓" if row[c] == q["answer"] else ("·" if not row[c] else "✗")
                                                    for c in ("pred_generate", "pred_choice", "pred_contrast", "pred_ground",
                                                              "pred_half", "pred_halfc"))
                                    print(f"[{selector} k={k} {view} s={scale} {prompt}] {marks} {clip} {q['question'][:50]!r}",
                                          flush=True)


if __name__ == "__main__":
    main()
