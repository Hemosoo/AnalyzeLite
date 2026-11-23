# AnalyzeLite

On-device video question answering with SmolVLM2-500M: how many frames does a compact VLM need to keep its accuracy, and does choosing *which* frames help?

Final results: `experiments/2026-11-23-final.md`. iPhone app: `ios/` (see `ios/README.md`).

## Setup

Apple Silicon Mac (or any machine with Python for CPU runs). Install [uv](https://docs.astral.sh/uv/); everything else installs on the first `uv run`, and the first run downloads the model (about 1 GB). The 11 evaluation clips are in `clips/` (GPS location removed).

## Ask a question

```
uv run infer.py clips/IMG_0752.MOV "What object did I pick up first? Answer with one word." --frames 4 --selector segments
uv run infer.py      # interactive; follow-ups about the same clip reuse its frames and prompt cache
```

Questions about the start or end of the video ("…at the end of the video?") are asked about the first or last chosen frame only; `--no-grounding` turns that off.

## Evaluate

```
uv run run_eval.py clips runs/results.csv --selector uniform segments --frames 4 8 16
uv run analyze.py runs/results.csv --by type
```

`run_eval.py` asks every question in `questions.csv` under each configuration (selector × frame budget × view) and logs every readout in one pass: free text (`generate`), the best-scoring allowed answer (`choice`), options averaged over orders (`perm`) and the backwards-clip contrast (`contrast`). `analyze.py` adds the cross-validated yes/no threshold (`calibrated`) and prints accuracy with clip-level bootstrap intervals, order-pair consistency and the yes-rate.

Other experiments: `run_temporal.py` (start/end grounding, per-frame probing), `exp_controls.py` (no video, wrong clip), `exp_storyboard.py` (frames as one grid image), `bench_latency.py` (device latency and memory), `contact_sheet.py` (which frames each selector picks).

## Code

| File | What it does |
| --- | --- |
| `frames.py` | Decoding, the four selectors (uniform, motion, segments, diverse) and the views (squash, pad, motion crop) |
| `engine.py` | SmolVLM2 with cached frame features and prompt prefix, greedy decoding and option scoring |
| `questions.py`, `temporal.py` | Answer forms, option permutation, and the keyword rules for time questions |
| `run_eval.py`, `analyze.py` | The evaluation grid and its summary |
| `ios/AnalyzeLite` | The iPhone app (MLX Swift): same selectors, same prompt token for token |

## Test

```
uv run python test_infer.py                        # selectors, scoring, question rules (no model)
uv run python test_engine.py clips/IMG_6524.MOV    # cached engine == plain generate (loads the model)
```

## macOS 13 notes

torch is pinned to 2.8, the last version that can use the Apple GPU on macOS 13. The model runs in float32 because float16 output breaks down at 16 frames. After upgrading to macOS 14 or later, the pin and the `torch.isin` workaround in `engine.py` can go.
