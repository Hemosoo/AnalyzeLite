"""End-to-end latency and peak memory per question, as a user would see them on the device.

    uv run bench_latency.py clips experiments/latency-m1.csv --selector uniform segments --frames 2 4 8 16

For every clip and configuration, two measurements:
    cold      a new question about a new clip: probe the header (and scan the clip for adaptive selectors),
              decode the chosen frames, encode them, prefill the prompt, generate the answer
    follow-up a second question about the same clip, with the frame features and the frames' part of the
              prompt reused (only the new question's tokens are run)
Each is split into select / decode / encode+prefill / generate seconds. Memory is the peak of the
accelerator allocator (Apple GPU) during the question, or the process's peak RSS on CPU.
"""
import argparse
import csv
import os
import time

import torch

import frames as F
from engine import Engine, Memory, metadata

QUESTIONS = ["What object did I pick up first? Answer with one word.", "Did I pick up the can? Answer yes or no."]


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def one(eng, path, selector, k, question, keep=None):
    """One question. `keep` = (frames, meta, keys) from an earlier question on this clip: a follow-up reuses
    the decoded frames, their features and the frames' part of the prompt."""
    t0 = time.perf_counter()
    if keep is None:
        idx, _ = F.select(path, selector, k)
        t1 = time.perf_counter()
        frames, got = F.read_frames(path, idx)
        total, fps = F.probe(path)
        meta = metadata(fps, total, got)
        keys = [(path, i, selector) for i in got]
    else:
        frames, meta, keys = keep
        t1 = t0
    t2 = time.perf_counter()
    r = eng.answer(frames, meta, question, keys=keys, generate=True)
    sync(eng.device)
    t3 = time.perf_counter()
    return {"select_s": t1 - t0, "decode_s": t2 - t1, "prefill_s": r["encode_s"] + r["prefill_s"],
            "generate_s": r["answer_s"] - r["encode_s"] - r["prefill_s"], "total_s": t3 - t0,
            "output": r["output"], "keep": (frames, meta, keys)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips_dir")
    p.add_argument("out_csv")
    p.add_argument("--selector", nargs="+", default=["uniform", "segments"])
    p.add_argument("--frames", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--clips", nargs="*", default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    clips = args.clips or sorted(c for c in os.listdir(args.clips_dir) if c.lower().endswith((".mov", ".mp4")))

    eng = Engine(device=args.device)
    one(eng, os.path.join(args.clips_dir, clips[0]), "uniform", 4, QUESTIONS[0])  # warm up kernels
    with open(args.out_csv, "w", newline="") as f:
        w = None
        for selector in args.selector:
            for k in args.frames:
                for clip in clips:
                    path = os.path.join(args.clips_dir, clip)
                    eng.features.clear()
                    eng._prefix.clear()
                    if eng.device == "mps":
                        torch.mps.empty_cache()
                    keep = None
                    for kind, q in [("cold", QUESTIONS[0]), ("follow-up", QUESTIONS[1])]:
                        with Memory(eng.device) as mem:
                            r = one(eng, path, selector, k, q, keep)
                        keep = r["keep"]
                        row = {"device": eng.device, "clip": clip, "selector": selector, "budget": k, "kind": kind,
                               **{key: round(v, 3) for key, v in r.items() if key not in ("output", "keep")},
                               "peak_gb": round(mem.gb, 2), "output": r["output"]}
                        if w is None:
                            w = csv.DictWriter(f, fieldnames=list(row))
                            w.writeheader()
                        w.writerow(row)
                        f.flush()
                        print(f"{selector:8s} k={k:2d} {kind:9s} {clip}: {r['total_s']:.2f}s "
                              f"(select {r['select_s']:.2f}, decode {r['decode_s']:.2f}, prefill {r['prefill_s']:.2f}, "
                              f"generate {r['generate_s']:.2f}) {mem.gb:.2f} GB", flush=True)
                    if eng.device == "mps":
                        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
