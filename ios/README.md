# AnalyzeLite for iPhone

SmolVLM2-500M answering questions about a video, entirely on the phone (MLX Swift). It uses the same frame
selectors as `frames.py` and builds the same prompt as the Python processor, so answers can be compared
question by question with the Mac runs.

- **Ask** tab: pick a video, choose a frame selector and budget, and ask a question. With "side by side" on, it
  runs uniform and the chosen selector, then shows each answer, the chosen frames on a timeline (with the
  motion curve), end-to-end latency split into select / decode / prefill / answer, and peak GPU memory.
- **Benchmark** tab: runs `questions.csv` over the clips copied into the app's Documents folder and writes a
  results CSV you can share back to the Mac.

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

## Benchmark clips

Copy the `.MOV` files named in `questions.csv` to Files › On My iPhone › AnalyzeLite (AirDrop to Files, or
drag them onto the app in Finder's iPhone view under Files). The Benchmark tab shows how many it found.
