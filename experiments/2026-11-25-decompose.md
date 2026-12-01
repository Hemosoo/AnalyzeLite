# Time questions by decomposition: 85% on the 500M (2026-11-25)

**Idea.** The 500M model recognises things in one picture well (presence questions: 20/20) but can't tell the
order of frames (time questions: 57% with the best adaptive algorithm). So each time question is broken into
one-picture questions, asked on every frame, and a few lines of code work out the order:

| Question | One-picture probe on each of 16 frames | Code |
|---|---|---|
| Which object did I pick up first / last? | "Is the wallet on the table?", "Is the can on the table?" | an object is picked up when it leaves the table; first = earliest, last = latest |
| Which gesture comes first / last / right after the peace sign? | "Is the hand showing a thumbs up?", one per gesture | first = earliest start, last = latest end, after = earliest start after the peace sign's |
| Fingers / cards / coins: up or down? | "How many cards are on the table?" | first frame vs last frame |
| Cap on/off, laptop open/closed | "Is the bottle open?" | first frame vs last frame |

Each object's or gesture's yes-no curve is scaled to its own range, so a model that always half-believes
"can" doesn't drown the signal. Objects and states come from the question's own wording, so new objects (mug,
keys, laptop, coins in `heldout/`) parse without changes: all 38 held-out order questions map to probes.

## Result

| | % right (129 questions) | Time questions (56 order + 7 start/end) |
|---|---|---|
| Baseline: 8 uniform frames, free text | 61% | 48% |
| Best adaptive algorithm (2026-11-25-adaptive.md) | 67% | 57% |
| **+ decomposition for order questions** | **85%** (110/129) | **94% on order** (55/56) |
| same, probes on 8 frames instead of 16 | 76% | 77% on order |

Against the baseline: 32 questions newly right, 1 newly wrong. The other question types are unchanged:
actions 29/37, presence 20/20, counting 2/9, start/end 4/7.

## How the rules got here (read this before quoting 85%)

The rules were built by looking at mistakes on these same clips, so 85% is optimistic:

1. "Is a hand holding the X?" — 31/56: the model says yes whenever the object is visible.
2. "Is the X on the table?" instead (an object off the table has been picked up) — 45/56.
3. An object that was never on the table can't have been picked up (the wallet in the can-only clip) — 51/56.
4. "Last gesture" means the one shown latest (latest end), not the one that started latest — 54/56.
5. One parser for all wordings, with grammar fixes ("Are the keys…", "an open palm") — 55/56.

Each step is a general rule, not a per-clip setting, but only the held-out clips can say how much carries over.
Record `heldout/clips.csv` and run:

```
uv run exp_decompose.py path/to/heldout-clips runs/heldout-decompose.json --questions heldout/questions.csv
```

(`heldout/questions.csv` had one broken row, HO_04's "What object did I pick up last?" listing pen|cup while
its answer is notebook; fixed 2026-12-01 in `make_questions.py`, which now offers the last two objects.)

## Cost

16 frames are decoded and encoded once per clip. Each probe is then a short one-frame prompt (about 90 tokens
instead of 530): 2 objects × 16 frames = 32 short prompts for a pick-up question. Phone timing still to be
measured. With 8 frames it is half the cost but 9 points lower, because finding *when* something happens needs
finer steps in time.

## Reproduce

```
uv run exp_decompose.py clips runs/decompose.json --frames 16      # probes (model), then programs
uv run combine_decompose.py runs/decompose.json --frames 16        # overall, with the adaptive algorithm
```

The probe answers used here are in `2026-11-25/decompose-probes.json`.
