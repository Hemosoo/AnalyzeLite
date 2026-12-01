# AnalyzeLite for iPhone

SmolVLM2-500M answering questions about a video, entirely on the phone (MLX Swift). It uses the same frame
selectors as `frames.py` and builds the same prompt as the Python processor, so answers can be compared
question by question with the Mac runs.

- **Ask** tab: pick a video, choose a frame selector and budget, and ask a question. With "side by side" on, it
  runs uniform and the chosen selector, then shows each answer, the chosen frames on a timeline (with the
  motion curve), end-to-end latency split into select / decode / prefill / answer, and peak GPU memory.
- **Benchmark** tab: runs `questions.csv` (the 227 questions of the two fridge sets, `fridge/` and `fridge2/`)
  over the clips copied into the app's Documents folder and writes a results CSV you can share back to the Mac.

The app is scoped to the fridge clips: the Ask tab builds questions from their objects (yogurt, pickles,
mustard, ketchup, lemon, banana, orange, pear, lime, eggs) in the wording the evaluation sets use
(`Sources/FridgeQuestions.swift`). Open questions such as "What is the person doing?" still work, but the
500M model answers them loosely ("Opening the refrigerator." for the pickle-jar clip, in Python too).

**Default since the fridge tests:** 8 scene-aware frames in one look, with question routing ("Second look:
None"). The full adaptive algorithm below did not carry over to new footage; this part did
(`experiments/2026-12-01-fridge2.md`).

**Adaptive algorithm** (`Sources/Adaptive.swift`, write-up in `experiments/2026-11-25-adaptive.md`):
1. It picks 8 scene-aware frames.
2. It answers from 4 of them, routing by question: start/end questions use that end's frame, and time-order
   questions compare the clip forward and reversed.
3. Only if the top two answers are within 0.05 does it take a second look at the other 4 and add the scores.

Frames are decoded at 360p. The answer card shows the route, whether it took a second look, and each look's
frames. "First look: 4 of 8 uniform" with "Second look: 4 scene-aware frames (scan)" is the speed option,
which only scans the clip when unsure (set the threshold to 0.20 for it, its leave-one-clip-out value). The Benchmark tab's *Run the adaptive algorithm* times every question
cold and writes `phone-adaptive-*.csv`, with columns that line up with `ladder.py`.

## Build

Needs a Mac with Xcode 16+, an iPhone on iOS 18+, and [XcodeGen](https://github.com/yonaskolb/XcodeGen).

```
brew install xcodegen
cd ios/AnalyzeLite
xcodegen                       # writes AnalyzeLite.xcodeproj from project.yml
open AnalyzeLite.xcodeproj
```

In Xcode: select the AnalyzeLite target › Signing & Capabilities › choose your team, plug in the phone, pick it
as the run destination, and press Run. The first build asks you to trust the `MLXHuggingFace` macros: choose
Trust & Enable. (From the command line, add `-skipMacroValidation` to `xcodebuild`.) The first launch downloads the MLX weights
(`HuggingFaceTB/SmolVLM2-500M-Video-Instruct-mlx`, about 1 GB) and caches them.

MLX needs the GPU, so the app does not run in the Simulator.

### Older Xcode: 15.3 or 15.4 (needs macOS 14 Sonoma)

`project-xcode15.yml` builds the same sources against the oldest MLX stack that runs SmolVLM2
(mlx-swift-examples 2.25.4, mlx-swift 0.25.6, every package pinned) with an iOS 17 target. Xcode 15.2, the
last for macOS 13, is one step too old: mlx-swift 0.25 needs Swift 5.10. On macOS 13 the app can't be built. `Sources/Compat15.swift` fills in what that stack names
differently or lacks (it compiles to nothing with `project.yml`), including a KV cache that can be copied,
so follow-up questions and option scoring work as in the current build. Not yet built on a real Mac.

```
cd ios/AnalyzeLite
xcodegen --spec project-xcode15.yml      # writes AnalyzeLite-Xcode15.xcodeproj
open AnalyzeLite-Xcode15.xcodeproj
```

If several Xcodes are installed, open the project with Xcode 15.3 (right-click › Open With), or select it
for the command line with `sudo xcode-select -s /Applications/Xcode-15.3.app`. Signing and running are as
above. There are no macros to trust on this stack.

## Benchmark clips

Copy `fridge/F01.MOV`–`F08.MOV` and `fridge2/T01.MOV`–`T10.MOV` (the names in `questions.csv`) to Files › On My iPhone › AnalyzeLite (AirDrop to Files, or
drag them onto the app in Finder's iPhone view under Files). The Benchmark tab shows how many it found.
