# Fridge clips

Eight handheld clips of one fridge shelf (yogurt, pickles, mustard, ketchup, lemon). Nothing was tuned on
them, so they are the held-out test of the methods in `experiments/2026-11-25-*.md`.

| Clip | Original | On the shelf | Action |
| --- | --- | --- | --- |
| F01 | IMG_7024 | yogurt, mustard, ketchup | take out the yogurt, then the ketchup |
| F02 | IMG_7025 | same as F01 | take out the ketchup, then the yogurt |
| F03 | IMG_7026 | pickles, mustard, lemon | take out only the mustard |
| F04 | IMG_7027 | yogurt, pickles, ketchup, lemon | take out the lemon, then the pickles, then the ketchup |
| F05 | IMG_7028 | yogurt, lid off | put the lid on |
| F06 | IMG_7030 | pickle jar, lid on | take the lid off |
| F07 | IMG_7031 | pickles, mustard, lemon | take out the pickles, then the lemon |
| F08 | IMG_7032 | same as F07 | take out the lemon, then the pickles |

Recorded 2026-11-29, handheld at shelf height (iPhone 13, 1080p 30 fps, 10-bit HDR). The files here are muted
720p copies (same HDR format, same frame count, all metadata removed; 89 MB -> 16 MB):

```
ffmpeg -i IN.MOV -map 0:v:0 -an -sn -dn -map_metadata -1 -vf scale=1280:720:flags=lanczos -c:v libx265 -crf 22 \
  -pix_fmt yuv420p10le -x265-params colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited \
  -color_primaries bt2020 -color_trc arib-std-b67 -colorspace bt2020nc -color_range tv -tag:v hvc1 -fps_mode passthrough OUT.MOV
```

At the model's 360p the copies differ from the originals by about 1.7/255 per pixel; uniform frames are identical,
and the scene-aware selector moves one of its 8 frames in F01, F03 and F07. The results in
`experiments/2026-11-30-fridge/` were run on the 1080p originals.

F01/F02 and F07/F08 are the same scene in opposite orders. `questions.csv` comes from `clips.csv` via
`uv run make_questions.py fridge/clips.csv fridge/questions.csv` ("Is there a ketchup/mustard" then fixed by
hand to "Is there ketchup/mustard").

## Adding the clips

Location is zeroed before anything is committed:

```
uv run strip_location.py ~/Downloads/F0*.MOV --out fridge
```

## The test (written down before any model run on these clips)

**Final method vs. baseline, on all fridge questions:**

- Baseline: 8 uniform frames in one prompt, free-text answer (`uniform k=8 360p`, `generate`).
- Final method: the adaptive algorithm of `experiments/2026-11-25-adaptive.md` (8 scene-aware frames, routing,
  second look when the top two answers are within **0.05**, the value the dev clips chose; not re-tuned here),
  with order questions answered by the per-frame checks of `experiments/2026-11-25-decompose.md` (16 frames,
  probes unchanged, including their "on the table" wording).

Everything else (each idea on its own, the speed option, re-tuned thresholds, other wordings) is exploratory.
