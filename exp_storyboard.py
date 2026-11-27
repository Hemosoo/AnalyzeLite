"""Experiment: give the model the k frames as one numbered storyboard image instead of a video.

Each frame is squashed to 512x512 (as in video mode) and tiled in reading order (2x2 for k=4, 2x4 for k=8);
the image processor then splits the grid back into one 512 tile per frame plus a 512 overview of the whole grid,
so every frame keeps the same detail as in video mode and the overview shows all frames side by side.

    uv run exp_storyboard.py clips runs/storyboard.csv --frames 4
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import cv2
import numpy as np
import torch

import frames as F
from engine import Engine
from questions import is_time_directional, options
from run_eval import score

INTRO = ("The image is a storyboard of {k} frames from a video, numbered in time order from left to right and "
         "top to bottom. ")


def storyboard(frames, cols):
    tiles = []
    for j, f in enumerate(frames):
        t = cv2.resize(f, (512, 512), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, str(j + 1), (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 12, cv2.LINE_AA)
        cv2.putText(t, str(j + 1), (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 0), 4, cv2.LINE_AA)
        tiles.append(t)
    rows = [np.concatenate(tiles[r * cols : (r + 1) * cols], axis=1) for r in range(len(tiles) // cols)]
    return np.concatenate(rows, axis=0)


class Storyboard:
    def __init__(self, eng):
        self.eng = eng

    def answer(self, grid, question, key, opts, generate=True):
        eng = self.eng
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = eng.processor.apply_chat_template(messages, add_generation_prompt=True)
        side = max(grid.shape[:2])
        out = eng.processor(text=prompt, images=[[grid]], return_tensors="pt",
                            images_kwargs={"size": {"longest_edge": side}})
        ids, px = out["input_ids"], out["pixel_values"]
        feats = eng.encode(px, [key + (j,) for j in range(px.shape[1])])
        logits, cache, keep = eng.prompt_state(ids, feats, key)
        try:
            res = {"scores": eng.score(logits, cache, opts), "tokens": ids.shape[1]}
            if generate:
                res["output"] = eng.greedy(logits, cache)
        finally:
            eng.restore(cache, keep)
        return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips_dir")
    p.add_argument("out_csv")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--selector", default="uniform")
    args = p.parse_args()
    cols = {4: 2, 8: 4, 2: 2}[args.frames]
    with open("questions.csv") as f:
        by_clip = defaultdict(list)
        for q in csv.DictReader(f):
            by_clip[q["clip"]].append(q)
    eng = Engine()
    sb = Storyboard(eng)
    with open(args.out_csv, "w", newline="") as f:
        w = None
        for clip, qs in by_clip.items():
            path = os.path.join(args.clips_dir, clip)
            idx, _ = F.select(path, args.selector, args.frames)
            fr, got = F.read_frames(path, idx)
            grid, grid_rev = storyboard(fr, cols), storyboard(fr[::-1], cols)
            for q in qs:
                text = INTRO.format(k=args.frames) + q["question"]
                opts = options(q["choices"])
                choices = q["choices"].split("|")
                r = sb.answer(grid, text, (clip, "grid", tuple(got)), opts)
                row = {**q, "model": "SmolVLM2-500M", "selector": args.selector, "budget": args.frames, "view": "storyboard",
                       "output": r["output"], "pred_generate": score(r["output"], q["choices"]),
                       "pred_choice": choices[int(np.argmax(r["scores"]))], "scores": json.dumps(np.round(r["scores"], 3).tolist()),
                       "tokens": r["tokens"], "time_directional": int(is_time_directional(q["question"])), "pred_rev": ""}
                if row["time_directional"]:
                    rr = sb.answer(grid_rev, text, (clip, "grid-rev", tuple(got)), opts, generate=False)
                    row["pred_rev"] = choices[int(np.argmax(rr["scores"]))]
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                f.flush()
                print(f"{'✓' if row['pred_generate'] == q['answer'] else '✗'} {clip} {q['question'][:55]!r} -> {r['output']!r}"
                      f"{' rev ' + row['pred_rev'] if row['pred_rev'] else ''}", flush=True)
            cv2.imwrite(f"runs/storyboard-{clip}.jpg", cv2.cvtColor(cv2.resize(grid, None, fx=0.4, fy=0.4), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
