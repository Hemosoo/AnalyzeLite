# Fridge clips

Eight handheld clips of one fridge shelf (yogurt, pickles, mustard, ketchup, lemon). Nothing was tuned on
them, so they are the held-out test of the methods in `experiments/2026-11-25-*.md`.

| Clip | Original | On the shelf | Action |
| --- | --- | --- | --- |
| F01 | — | yogurt, mustard, ketchup | take out the yogurt, then the ketchup |
| F02 | — | same as F01 | take out the ketchup, then the yogurt |
| F03 | IMG_7026 | pickles, mustard, lemon | take out only the mustard |
| F04 | IMG_7027 | yogurt, pickles, ketchup, lemon | take out the lemon, then the pickles, then the ketchup |
| F05 | IMG_7028 | yogurt, lid off | put the lid on |
| F06 | IMG_7030 | pickle jar, lid on | take the lid off |
| F07 | IMG_7031 | pickles, mustard, lemon | take out the pickles, then the lemon |
| F08 | IMG_7032 | same as F07 | take out the lemon, then the pickles |

Recorded 2026-11-29, handheld at shelf height (iPhone 13, 1080p 30 fps), location zeroed with
`strip_location.py`. F01 and F02 are not recorded yet.

F01/F02 and F07/F08 are the same scene in opposite orders. `questions.csv` comes from `clips.csv` via
`uv run make_questions.py fridge/clips.csv fridge/questions.csv` ("Is there a ketchup/mustard" then fixed by
hand to "Is there ketchup/mustard").

## Adding the clips

Location is zeroed before anything is committed:

```
uv run strip_location.py ~/Downloads/F0*.MOV --out fridge
```
