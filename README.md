# AnalyzeLite

On-device video question answering with SmolVLM2-500M: how many frames does a compact VLM need to keep its accuracy, and does choosing *which* frames help?

Final results: `experiments/2026-11-23-final.md` (how many frames), `experiments/2026-11-25-adaptive.md` (the adaptive algorithm) `experiments/2026-11-25-decompose.md` (time questions by decomposition, 85%) and `experiments/2026-11-25-general.md` (the general per-frame method on other people's videos: TVBench 41% → 55%). Held-out test on new footage: `experiments/2026-11-30-fridge.md` (8 fridge clips in `fridge/`: the adaptive algorithm carries over, the per-frame checks don't) and `experiments/2026-12-01-fridge2.md` (10 clips from a second kitchen in `fridge2/`: it doesn't; only question routing helps on every set). iPhone app: `ios/` (see `ios/README.md`).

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

`ladder.py` builds the adaptive algorithm up one idea at a time and takes each idea back out (`uv run ladder.py experiments/2026-11-25/*.csv`). A selector written `name/8.0` or `name/8.1` is one interleaved half of an 8-frame selection (the algorithm's two looks); `--scale 360` decodes at 360p; `--view contrast|sharpen|spotlight|number` are the image variants.

Other experiments: `exp_controls.py` (no video, wrong clip), `exp_storyboard.py` (frames as one grid image), `bench_latency.py` (device latency and memory), `contact_sheet.py` (which frames each selector picks).

## Code

| File | What it does |
| --- | --- |
| `frames.py` | Decoding, the selectors (uniform, motion, segments, segments_stable, diverse, hybrid, …), downscaling and the views (squash, pad, motion crop, contrast, sharpen, spotlight, number) |
| `engine.py` | SmolVLM2 with cached frame features and prompt prefix, greedy decoding and option scoring |
| `questions.py`, `temporal.py` | Answer forms, option permutation, and the keyword rules for time questions |
| `run_eval.py`, `analyze.py` | The evaluation grid and its summary (plus confidence gates, score ensembles, leave-one-clip-out selection) |
| `ladder.py` | The adaptive algorithm step by step, and with each idea removed |
| `exp_decompose.py`, `combine_decompose.py` | Per-frame checks for time questions ("is the wallet on the table?"): the 85% result |
| `general.py`, `analyze_general.py`, `coarse_fine.py` | The automatic per-frame checks, the TVBench comparison and "look closer" |
| `ios/AnalyzeLite` | The iPhone app (MLX Swift): same selectors, same prompt token for token |

## Test

```
uv run python test_infer.py                        # selectors, scoring, question rules (no model)
uv run python test_engine.py clips/IMG_6524.MOV    # cached engine == plain generate (loads the model)
```

## macOS 13 notes

torch is pinned to 2.8, the last version that can use the Apple GPU on macOS 13. The model runs in float32 because float16 output breaks down at 16 frames. After upgrading to macOS 14 or later, the pin and the `torch.isin` workaround in `engine.py` can go.
