"""Controls: how much of the accuracy comes from the video at all?

    blind       the question alone, no frames (the language model's prior)
    wrong-clip  4 uniform frames from a different clip (the next clip in the list, same question)

    uv run exp_controls.py clips runs/controls.csv
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import torch

import frames as F
from engine import Engine, metadata
from questions import options
from run_eval import score


def blind(eng, q):
    messages = [{"role": "user", "content": [{"type": "text", "text": q["question"]}]}]
    prompt = eng.processor.apply_chat_template(messages, add_generation_prompt=True)
    ids = eng.tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    logits, cache = eng._run(ids)
    s = eng.score(logits, cache, options(q["choices"]))
    return eng.greedy(logits, cache), s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips_dir")
    p.add_argument("out_csv")
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    with open("questions.csv") as f:
        qs = list(csv.DictReader(f))
    clips = list(dict.fromkeys(q["clip"] for q in qs))
    other = {c: clips[(i + 1) % len(clips)] for i, c in enumerate(clips)}
    eng = Engine()
    frames = {}
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "type", "question", "choices", "answer", "control", "shown_clip",
                                          "output", "pred_generate", "pred_choice"])
        w.writeheader()
        for q in qs:
            choices = q["choices"].split("|")
            out, s = blind(eng, q)
            w.writerow({**q, "control": "blind", "shown_clip": "", "output": out,
                        "pred_generate": score(out, q["choices"]), "pred_choice": choices[int(np.argmax(s))]})
            shown = other[q["clip"]]
            if shown not in frames:
                path = os.path.join(args.clips_dir, shown)
                total, fps = F.probe(path)
                fr, got = F.read_frames(path, F.uniform(total, 4))
                frames[shown] = (fr, metadata(fps, total, got), [(shown, i, "squash") for i in got])
            fr, meta, keys = frames[shown]
            r = eng.answer(fr, meta, q["question"], keys=keys, options=options(q["choices"]))
            w.writerow({**q, "control": "wrong-clip", "shown_clip": shown, "output": r["output"],
                        "pred_generate": score(r["output"], q["choices"]), "pred_choice": choices[int(np.argmax(r["scores"]))]})
            f.flush()
            print(q["clip"], q["question"][:50], "| blind:", out[:30], "| wrong clip:", r["output"][:30], flush=True)


if __name__ == "__main__":
    main()
