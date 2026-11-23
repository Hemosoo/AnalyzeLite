"""Answer a question about a video with SmolVLM2-500M.

    uv run infer.py clip.mov "Is the person waving? Answer yes or no." --frames 4 --selector segments
    uv run infer.py              # interactive: the model stays loaded; follow-ups about the same clip reuse its
                                 # frames and the frames' part of the prompt, so only the new question is run

A question about the start or end of the video ("...at the end of the video?") is asked about the first or last
chosen frame alone (start/end grounding); pass --no-grounding to send it with all frames.
"""
import argparse
import os
import time

import frames as F
from engine import Engine, Memory, metadata
from temporal import start_end


class Session:
    """Frames of the current clip, kept for follow-up questions."""

    def __init__(self, eng):
        self.eng, self.key, self.clip = eng, None, None

    def ask(self, path, question, k, selector, grounding=True):
        t0 = time.perf_counter()
        key = (path, k, selector)
        if key != self.key:
            idx, _ = F.select(path, selector, k)
            fr, got = F.read_frames(path, idx)
            total, fps = F.probe(path)
            self.clip, self.key = (fr, got, total, fps), key
        fr, got, total, fps = self.clip
        t1 = time.perf_counter()
        se = start_end(question) if grounding else None
        if se:
            j = 0 if se[0] == "first" else len(got) - 1
            fr, got, question = fr[j : j + 1], got[j : j + 1], se[1]
        keys = [(path, i, "squash") for i in got]
        with Memory(self.eng.device) as mem:
            r = self.eng.answer(fr, metadata(fps, total, got), question, keys=keys)
        return r["output"], [i / fps for i in got], t1 - t0, time.perf_counter() - t0, mem.gb, bool(se)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?")
    p.add_argument("question", nargs="?", help="leave out to keep the model loaded and ask questions interactively")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--selector", default="uniform", choices=sorted(F.SELECTORS))
    p.add_argument("--no-grounding", action="store_true")
    args = p.parse_args()

    session = Session(Engine())

    def run(video, question):
        out, times, t_frames, t_total, gb, grounded = session.ask(
            os.path.expanduser(video), question, args.frames, args.selector, not args.no_grounding)
        print(out)
        print(f"{len(times)} frame{'s' * (len(times) != 1)} at {' '.join(f'{s:.1f}s' for s in times)}"
              f"{' (start/end grounding)' if grounded else ''}")
        print(f"end-to-end {t_total:.2f}s (frames {t_frames:.2f}s) | peak {gb:.2f} GB")

    if args.question:
        return run(args.video, args.question)
    video = args.video
    while True:
        try:
            # Enter keeps the last video; drag-and-drop pastes paths quoted or with escaped spaces
            video = input(f"video{f' [{video}]' if video else ''}: ").strip().strip("'\"").replace("\\ ", " ") or video
            question = input("question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if video and question:
            try:
                run(video, question)
            except SystemExit as e:  # unreadable video: say so and keep the model loaded
                print(e)


if __name__ == "__main__":
    main()
