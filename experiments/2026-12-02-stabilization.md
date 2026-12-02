# Removing camera shake before choosing frames (2026-12-02)

**Question.** The scene-aware selector keeps the stillest frame of each visual segment, but the fridge clips
are handheld, so shake adds to every frame's motion score and a pan can look like a new scene. Does taking the
camera's movement out first (`segments_stable_mc` in `frames.py`: sub-pixel phase correlation between
neighbouring 64x36 thumbnails, each shifted back by the camera's cumulative movement, borders cropped) choose
better frames?

**Answer.** No. It removes about a quarter of the shake noise on the fridge clips and changes 3 to 7 of the 8
chosen frames per clip, but the answers don't improve: −1 point pooled over all three sets.

8 frames at 360p, routing readout (the app's default setting), same questions as before. Exploratory: all three
sets had been looked at before. Raw rows in `2026-12-02-stabilization/`.

| Set | Current scene-aware | Stabilized | Answers changed |
|---|---|---|---|
| Desk clips (tripod) | 63.6% | 62.8% | +12/−13, p = 1.0 |
| Your fridge (handheld) | 68.0% | 62.9% | +2/−7, p = 0.18 |
| Teammate's fridge (handheld) | 63.1% | 65.4% | +7/−4, p = 0.55 |
| All 356 questions | 64.6% | 63.8% | +21/−24, p = 0.77 |

Shake noise (20th percentile of the thumbnail differences, ×100) on the fridge clips falls from 0.96–1.58 to
0.74–1.11 on the first set and from 0.31–0.99 to 0.28–0.69 on the second; tripod clips stay as they were.

**Conclusion.** Shake is not what limits the scene-aware frames: different frames give about the same answers.
Not ported to the iPhone app.
