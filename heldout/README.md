# Held-out clips

The methods in `experiments/2026-11-23-final.md` were chosen by looking at the 11 clips in `clips/`. These 10 new
clips test them on footage nobody tuned on. Record them, put them in `heldout/clips/`, then:

```
uv run make_questions.py heldout/clips.csv heldout/questions.csv
uv run run_eval.py heldout/clips runs/heldout.csv --questions heldout/questions.csv --selector uniform segments --frames 4 8
uv run run_temporal.py heldout/clips runs/heldout-startend.csv --questions heldout/questions.csv --only start_end --selector uniform segments --frames 4 8
uv run analyze.py runs/heldout.csv --temporal runs/heldout-startend.csv --by type
```

Decide before looking which comparison is the test: **segments + pipeline at 4 frames vs. uniform + free text
at 4 frames**. Everything else is exploratory.

## How to record

Phone on a stand (it must not move), good light, 6–15 s, about 1 s of stillness at the start and the end, one
action at a time with a short pause between actions. Landscape or portrait both work. Name the files exactly as
below, or change `clips.csv` to match.

| Clip | What to do | Why |
| --- | --- | --- |
| HO_01 | Mug, keys and phone on the desk. Pick up the mug, put it down; pick up the keys, put them down | Order with new objects |
| HO_02 | Same scene as HO_01, the other order: keys first, then the mug | Same frames, opposite answer: the strongest order test |
| HO_03 | Notebook, pen and cup on the desk. Pick up only the notebook | One object picked, two never touched |
| HO_04 | Pen, cup and notebook (phone in view). Pick them up in that order | Three steps |
| HO_05 | Facing the camera: open palm, hand down, thumbs up, hand down | Gestures in a new order |
| HO_06 | Thumbs down, peace sign, thumbs up, hand down between each | Starts with the gesture the model favours last |
| HO_07 | Bottle with the cap off beside it. Put the cap on | The reverse of the dev clip (cap off) |
| HO_08 | Open laptop. Close the lid | A new state change |
| HO_09 | Three coins on the table. Take two away, one at a time | Removing, the reverse of the cards clip |
| HO_10 | One card on the table. Slide in two more, one at a time | Adding, with new counts |
