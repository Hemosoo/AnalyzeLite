# Fridge clips, second set (teammate)

Ten handheld clips of an almost empty fridge shelf in a second kitchen, recorded 2026-11-29 (iPhone 13). The
files are muted 720p copies, with the location zeroed (`strip_location.py`) and all metadata removed, made with
the same `ffmpeg` command as `fridge/`. Nothing was tuned on them. Unlike the first set, most clips put things *in*.

| Clip | Original | Start | What happens |
| --- | --- | --- | --- |
| T01 | IMG_1056 | banana, pear, orange | take out the banana, then the orange |
| T02 | IMG_1057 | pear, orange | put in a banana |
| T03 | IMG_1058 | banana, pear, orange | move the pear, then the orange (picked up and put back) |
| T04 | IMG_1059 | banana, orange, pear | take out the orange |
| T05 | IMG_1060 | banana, orange, pear | put in half a lime |
| T06 | IMG_1061 | empty | put in an orange, then a banana |
| T07 | IMG_1062 | empty | put in a banana, then an orange, then a pear (the camera pans midway) |
| T08 | IMG_1063 | banana, orange, pear | put in half a lime, hidden behind the pear (so "is there a lime on the shelf at the end?" is left out) |
| T09 | IMG_1064 | banana, orange, pear | put in a lime, take out the orange, then the banana |
| T10 | IMG_1065 | empty | put in 4 eggs, one at a time |

`questions.csv` comes from `uv run make_questions.py fridge2/clips.csv fridge2/questions.csv` (the `put` kind
was added for this set).

## The test (written down before any model run on these clips)

On the 720p files in this folder, all questions in `questions.csv`, scored by `score_heldout.py`:

1. **Main:** the adaptive algorithm (8 scene-aware frames, routing, second look when the top two answers are
   within 0.05, the dev clips' value) vs. the baseline (8 uniform frames in one prompt, free text).
2. **Second:** scene-aware frames + routing, 8 frames in one prompt (`segments_stable k=8 360p`, `pipeline_nc`)
   vs. the same baseline. This was the best configuration on the first fridge set, chosen after seeing it, so
   this set is its first clean test.

Per-frame checks, other wordings and anything else are exploratory.
