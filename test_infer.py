"""Self-check for frame selection, scoring and question rules (no model): uv run python test_infer.py
Then, with the model: uv run python test_engine.py clips/IMG_6524.MOV"""
import os
import tempfile

import cv2
import numpy as np

import frames as F
from questions import is_time_directional, letter_permutations, options
from run_eval import score
from temporal import first_last, order_from_scores, start_end

assert score("The wallet, then the can.", "can|wallet") == "wallet"  # first mention wins
assert score("B)", "a|b") == "b"
assert score("Two.", "1|2|3") == "2"
assert score("I am not sure.", "yes|no") == ""

assert options("yes|no") == [["Yes"], ["No"]]
q = "Which object did I pick up first? A) wallet B) can. Answer with the letter."
assert [t for t, _ in letter_permutations(q)][1] == "Which object did I pick up first? A) can B) wallet. Answer with the letter."
assert is_time_directional(q) and not is_time_directional("Is there a can in the video? Answer yes or no.")
assert start_end("Is the cap on the bottle at the end of the video? Answer yes or no.") == (
    "last", "Is the cap on the bottle? Answer yes or no.")
assert first_last(q) == "first" and first_last("Is the cap on at the end of the video?") is None
# option 1 peaks in the first frame, option 0 in the last
assert order_from_scores(np.log(np.array([[0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])), "first") == 1

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "count.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    for i in range(120):
        img = np.full((64, 64, 3), i * 2, np.uint8)  # brightness encodes the frame index
        if 60 <= i < 90:
            cv2.circle(img, (10 + i - 60, 32), 6, (255, 255, 255), -1)  # something moves in the middle third
        w.write(img)
    w.release()
    idx = F.uniform(120, 8)
    assert idx == [7, 22, 37, 52, 67, 82, 97, 112], idx
    video, got = F.read_frames(path, idx)
    assert got == idx and video.shape == (8, 64, 64, 3)
    # the decoded frames are the ones we asked for, in order (the circle adds a little brightness in 60-89)
    assert np.allclose(video.mean(axis=(1, 2, 3)), np.array(idx) * 2, atol=6)
    for method in ["motion", "segments", "diverse"]:
        sel, s = F.select(path, method, 4)
        assert len(sel) == 4 and sel == sorted(set(sel)) and 0 <= sel[0] and sel[-1] < 120, (method, sel)
    box = F.roi_box(F.scan(path), 64, 64)
    assert 0 <= box[0] and box[0] + box[2] <= 64 and 0 <= box[1] and box[1] + box[2] <= 64, box
    assert F.apply_view(video, "pad").shape[1] == F.apply_view(video, "pad").shape[2]
print("ok")
