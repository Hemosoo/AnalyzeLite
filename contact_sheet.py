"""Draw which frames each selector picks for a clip: the motion curve, a tick per chosen frame, and the frames.

    uv run contact_sheet.py clips/IMG_6524.MOV out.png --frames 8 --selector uniform motion segments diverse
"""
import argparse

import cv2
import numpy as np

import frames as F


def label(img, text, scale=1.0):
    cv2.putText(img, text, (8, int(28 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (8, int(28 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("out")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--selector", nargs="+", default=["uniform", "motion", "segments", "diverse"])
    p.add_argument("--view", default="squash")
    p.add_argument("--tile", type=int, default=150, help="tile height in pixels")
    args = p.parse_args()

    s = F.scan(args.video)
    total, fps = F.probe(args.video)
    m = s.motion
    rows = []
    width = None
    for sel in args.selector:
        idx, _ = F.select(args.video, sel, args.frames)
        fr, got = F.read_frames(args.video, idx)
        if args.view != "squash":
            box = F.roi_box(s, fr.shape[2], fr.shape[1]) if args.view == "roi" else None
            fr = F.apply_view(fr, args.view, box)
        h = args.tile
        w = int(round(h * fr.shape[2] / fr.shape[1]))
        tiles = []
        for f, i in zip(fr, got):
            t = cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_AREA)
            label(t, f"{i / fps:.1f}s", 0.7)
            tiles.append(t)
        strip = np.concatenate(tiles, axis=1)
        width = width or strip.shape[1]
        strip = cv2.resize(strip, (width, int(strip.shape[0] * width / strip.shape[1])))
        # timeline: motion curve and chosen frames
        tl = np.full((46, width, 3), 245, np.uint8)
        xs = (s.index / total * (width - 1)).astype(int)
        ys = (44 - 40 * m / (m.max() + 1e-9)).astype(int)
        cv2.polylines(tl, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, (40, 140, 240), 2, cv2.LINE_AA)
        for i in got:
            x = int(i / total * (width - 1))
            cv2.line(tl, (x, 0), (x, 45), (200, 60, 30), 3)
        name = np.full((34, width, 3), 255, np.uint8)
        cv2.putText(name, f"{sel}  (k={args.frames})", (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
        rows += [name, tl, strip, np.full((10, width, 3), 255, np.uint8)]
    cv2.imwrite(args.out, np.concatenate(rows, axis=0))


if __name__ == "__main__":
    main()
