// SmolVLM2-500M on the phone with MLX. The prompt is built exactly as the Python processor builds it
// (same wording, timestamps and image tokens), from the frames our selector picked, so phone and Python
// answers can be compared question by question.

import CoreImage
import Foundation
import Observation
#if canImport(MLXHuggingFace)  // mlx-swift-lm (project.yml); without it, the Xcode 15 stack (see Compat15.swift)
import HuggingFace
import MLXHuggingFace
#endif
import MLX
import MLXLMCommon
import MLXVLM
import Tokenizers

enum QAError: LocalizedError {
    case unreadableVideo, notLoaded, unexpectedPrepare
    var errorDescription: String? {
        switch self {
        case .unreadableVideo: "Can't read that video."
        case .notLoaded: "The model isn't loaded yet."
        case .unexpectedPrepare: "The model didn't return logits for the prompt."
        }
    }
}

struct Timing: Sendable {
    var select = 0.0  // reading the header, plus the thumbnail scan for adaptive selectors
    var decode = 0.0  // decoding the chosen frames
    var prefill = 0.0  // vision encoder + language model over the prompt
    var answer = 0.0  // decoding the answer (or scoring the options)
    var total: Double { select + decode + prefill + answer }
}

struct QAResult: Sendable {
    let answer: String  // the free-text answer, or the best option when generation is off
    let generated: String?  // greedy free text, when generated
    let scores: [Double]?  // log-probability of each option, when options were given
    let frames: SelectedFrames  // the clip's whole selection
    let slots: [Int]  // which of its frames this pass looked at (positions in frames.indices)
    let reversed: Bool  // the frames were shown in reverse order
    let timing: Timing
    let peakMemoryMB: Double
    let promptTokens: Int
    var groundedFrame: Int? = nil  // set when a start/end question was asked about one frame
    /// The frames the model was actually shown: the grounded frame alone for a start/end question, else the slots.
    var usedSlots: [Int] {
        if let g = groundedFrame, let j = slots.first(where: { frames.indices[$0] == g }) { return [j] }
        return slots
    }
    var usedIndices: [Int] { usedSlots.map { frames.indices[$0] } }
    var usedTimes: [Double] { usedSlots.map { frames.times[$0] } }
}

/// The prompt text the Python SmolVLM processor builds for a video question (see processing_smolvlm.py).
func videoPrompt(question: String, times: [Double], duration: Double, imageSeqLen: Int = 64) -> String {
    let spell = NumberFormatter()
    spell.numberStyle = .spellOut
    spell.locale = Locale(identifier: "en_US")
    let count = spell.string(from: NSNumber(value: times.count)) ?? "\(times.count)"
    let d = Int(duration)
    let dur = String(format: "%d:%02d:%02d", d / 3600, (d % 3600) / 60, d % 60)
    var s = "<|im_start|>User: You are provided the following series of \(count) frames from a \(dur) [H:MM:SS] video.\n"
    let image =
        "<fake_token_around_image><global-img>" + String(repeating: "<image>", count: imageSeqLen)
        + "<fake_token_around_image>"
    for t in times {
        let sec = Int(t)
        s += String(format: "\nFrame from %02d:%02d:", sec / 60, sec % 60) + image
    }
    s += "\n\n" + question + "<end_of_utterance>\nAssistant:"
    return s
}

/// 512x512 pixels in [-1, 1], NHWC, as the SmolVLM video processor prepares frames: first fit the longest
/// side to 512 keeping the aspect ratio (1920x1080 -> 512x288), then stretch to 512x512. Bicubic, because
/// the Python environment's torchvision falls back from Lanczos to bicubic.
func framePixels(_ frames: [CIImage], side: CGFloat = 512) -> MLXArray {
    let square = CGSize(width: side, height: side)
    let arrays = frames.map { image -> MLXArray in
        let fit = MediaProcessing.bestFit(image.extent.size, in: square)
        return image.toSRGB()
            .resampled(to: CGSize(width: fit.width.rounded(), height: fit.height.rounded()), method: .bicubic)
            .resampled(to: square, method: .bicubic)
            .normalized(mean: (0.5, 0.5, 0.5), std: (0.5, 0.5, 0.5))
            .asMLXArray()
    }
    return concatenated(arrays, axis: 0).transposed(0, 2, 3, 1)
}

private func logSoftmax(_ x: MLXArray) -> MLXArray { x - x.logSumExp(axis: -1, keepDims: true) }

/// Holds MLX state between questions about the same clip. MLX arrays aren't Sendable; this box is only
/// touched inside `ModelContainer.perform`, one question at a time.
final class PromptCache: @unchecked Sendable {
    var ids: [Int] = []
    var kv: [any KVCache] = []
}

/// The clip, frames and prompt caches of the last question, so a follow-up skips frame selection, decoding,
/// the vision encoder and the frames' part of the prompt. Frames are decoded only when a pass first needs
/// them, so a question answered from the first 4 of 8 selected frames never decodes the other 4.
@MainActor
final class ClipSession {
    let url: URL
    let selector: FrameSelector
    let k: Int
    let frames: SelectedFrames
    var images: [Int: CIImage] = [:]  // decoded frames, by position in frames.indices
    var caches: [String: PromptCache] = [:]  // by which frames, in which order

    init(url: URL, selector: FrameSelector, k: Int, frames: SelectedFrames) {
        self.url = url
        self.selector = selector
        self.k = k
        self.frames = frames
    }
}

private let startEnd = #/(?i),?\s*\b(?:at|in) the (start|beginning|end) of the video\b/#

/// "Is the cap on at the end of the video?" -> ("last", "Is the cap on?"); nil for other questions.
func startEndGrounding(_ question: String) -> (last: Bool, question: String)? {
    guard let m = question.firstMatch(of: startEnd) else { return nil }
    return (m.1.lowercased() == "end", question.replacingCharacters(in: m.range, with: ""))
}

@MainActor
@Observable
final class VideoQA {
    var status = "Model not loaded"
    var progress = 0.0
    var isLoaded: Bool { container != nil }
    private var container: ModelContainer?
    private var sessions: [String: ClipSession] = [:]  // the last clip, per selector and budget

    func load() async {
        guard container == nil else { return }
        status = "Downloading SmolVLM2-500M (about 1 GB, first launch only)…"
        Memory.cacheLimit = 64 * 1024 * 1024
        do {
            #if canImport(MLXHuggingFace)
            container = try await VLMModelFactory.shared.loadContainer(
                from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
                configuration: VLMRegistry.smolvlm
            ) { p in
                Task { @MainActor in self.progress = p.fractionCompleted }
            }
            #else
            container = try await VLMModelFactory.shared.loadContainer(configuration: VLMRegistry.smolvlm) { p in
                Task { @MainActor in self.progress = p.fractionCompleted }
            }
            #endif
            status = "Ready"
        } catch {
            status = "Load failed: \(error.localizedDescription)"
        }
    }

    /// Ask one question about a clip. With `options` (surface forms per option, e.g. [["Yes"], ["No"]]) every
    /// option is scored by log-probability; with `generate`, greedy free text is decoded too. The answer is the
    /// free text if generated, else the best option.
    ///
    /// A follow-up about the same clip, selector and budget reuses the decoded frames and the language model's
    /// cache for the longest shared token prefix (the frames), so only the new question is run. With
    /// `grounding`, a question about the start or end of the video is asked about the first or last chosen
    /// frame alone, because the model can't tell frame order apart (see the report).
    ///
    /// `slots` asks about only some of the k selected frames (positions in the selection, e.g. [0, 2, 4, 6]);
    /// `reverse` shows them in reverse order under the same timestamps, as run_eval.py does for the
    /// backwards contrast.
    func ask(
        url: URL, question: String, selector: FrameSelector, k: Int, options: [[String]]? = nil,
        generate: Bool = true, grounding: Bool = true, reuse: Bool = true, maxTokens: Int = 64,
        slots: [Int]? = nil, reverse: Bool = false
    ) async throws -> QAResult {
        guard let container else { throw QAError.notLoaded }
        var timing = Timing()
        let clock = ContinuousClock()

        let current: ClipSession
        let key = "\(selector.rawValue)|\(k)"
        if reuse, let s = sessions[key], s.url == url {
            current = s
        } else {
            let t = clock.now
            let sel = try await selectFrames(url, selector: selector, k: k)
            timing.select = (clock.now - t).seconds
            current = ClipSession(url: url, selector: selector, k: k, frames: sel)
            if sessions.values.contains(where: { $0.url != url }) { sessions = [:] }  // a new clip: drop the old one
            sessions[key] = current
        }
        let all = Array(current.frames.indices.indices)
        let picked = (slots ?? all).filter { all.contains($0) }
        let missing = picked.filter { current.images[$0] == nil }
        if !missing.isEmpty {
            let t = clock.now
            let decoded = try await readFrames(
                url, indices: missing.map { current.frames.indices[$0] }, fps: current.frames.fps)
            for (j, image) in zip(missing, decoded) { current.images[j] = image }
            timing.decode = (clock.now - t).seconds
        }

        // Start/end grounding: one frame, the time phrase removed, no prompt cache (a short prompt anyway).
        var images = picked.map { current.images[$0]! }
        var times = picked.map { current.frames.times[$0] }
        var text = question
        var promptCache: PromptCache? = nil
        if reuse {
            let cacheKey = picked.map(String.init).joined(separator: ",") + (reverse ? " reversed" : "")
            let pc = current.caches[cacheKey] ?? PromptCache()
            current.caches[cacheKey] = pc
            promptCache = pc
        }
        var groundedFrame: Int? = nil
        if grounding, let g = startEndGrounding(question) {
            let j = g.last ? images.count - 1 : 0
            images = [images[j]]
            times = [times[j]]
            text = g.question
            promptCache = nil
            groundedFrame = current.frames.indices[picked[j]]
        }
        if reverse { images.reverse() }  // same timestamps, frames in reverse order

        let prompt = videoPrompt(
            question: text, times: times, duration: Double(current.frames.info.frameCount) / current.frames.fps)
        let promptCacheRef = promptCache
        let (generated, scores, prefill, answerTime, nTokens, peak) = try await container.perform(nonSendable: images) {
            context, images in
            Memory.peakMemory = 0  // resets the peak counter
            let clock = ContinuousClock()
            let model = context.model
            let tok = context.tokenizer
            var stop = Set<Int>()
            for s in ["<end_of_utterance>", "<|im_end|>"] { if let id = tok.convertTokenToId(s) { stop.insert(id) } }
            if let eos = tok.eosTokenId { stop.insert(eos) }

            var t = clock.now
            let ids = tok.encode(text: prompt, addSpecialTokens: true)
            var cache: [any KVCache] = []
            var out: LMOutput? = nil

            // Follow-up: reuse the cache up to where the token ids first differ, if that covers every frame.
            if let pc = promptCacheRef, !pc.ids.isEmpty, let imageId = tok.convertTokenToId("<image>") {
                let n = min(pc.ids.count, ids.count - 1)
                var lcp = 0
                while lcp < n && pc.ids[lcp] == ids[lcp] { lcp += 1 }
                let lastImage = (ids.lastIndex(of: imageId) ?? -1) + 1
                if lcp >= lastImage {
                    cache = pc.kv.map { $0.copy() }
                    for c in cache { _ = c.trim(pc.ids.count - lcp) }
                    let rest = MLXArray(ids[lcp...].map(Int32.init)).reshaped(1, -1)
                    out = model(LMInput.Text(tokens: rest), cache: cache, state: nil)
                }
            }
            if out == nil {
                let tokens = MLXArray(ids.map(Int32.init)).reshaped(1, -1)
                let pixels = framePixels(images)
                let input = LMInput(
                    text: .init(tokens: tokens, mask: ones(like: tokens)),
                    image: .init(pixels: pixels, frames: images.map { _ in THW(1, 512, 512) }))
                cache = model.newCache(parameters: nil)
                guard case .logits(let o) = try model.prepare(input, cache: cache, windowSize: nil) else {
                    throw QAError.unexpectedPrepare
                }
                out = o
                if let pc = promptCacheRef {
                    pc.ids = ids
                    pc.kv = cache.map { $0.copy() }
                }
            }
            let first = out!
            var logits = first.logits[0, -1]
            eval(logits)
            let prefill = (clock.now - t).seconds

            t = clock.now
            var scores: [Double]? = nil
            var text: String? = nil
            if let options {
                let lsm = logSoftmax(logits)
                scores = options.map { forms in
                    forms.map { form -> Double in
                        let fids = tok.encode(text: " " + form, addSpecialTokens: false)
                        var lp = Double(lsm[fids[0]].item(Float.self))
                        if fids.count > 1 {
                            let c = cache.map { $0.copy() }
                            let rest = MLXArray(fids.dropLast().map(Int32.init)).reshaped(1, -1)
                            let o = model(LMInput.Text(tokens: rest), cache: c, state: first.state)
                            let l = logSoftmax(o.logits[0])
                            for i in 1 ..< fids.count { lp += Double(l[i - 1, fids[i]].item(Float.self)) }
                        }
                        return lp
                    }.max() ?? -.infinity
                }
            }
            if generate {
                var outIds = [Int]()
                var state = first.state
                for _ in 0 ..< maxTokens {
                    let next = logits.argMax().item(Int.self)
                    if stop.contains(next) { break }
                    outIds.append(next)
                    let o = model(
                        LMInput.Text(tokens: MLXArray([Int32(next)]).reshaped(1, 1)), cache: cache, state: state)
                    state = o.state
                    logits = o.logits[0, -1]
                }
                text = tok.decode(tokenIds: outIds, skipSpecialTokens: true)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
            let answerTime = (clock.now - t).seconds
            return (text, scores, prefill, answerTime, ids.count, Double(Memory.peakMemory) / 1_048_576)
        }
        timing.prefill = prefill
        timing.answer = answerTime
        var answer = generated ?? ""
        if generated == nil, let options, let scores, let best = scores.indices.max(by: { scores[$0] < scores[$1] }) {
            answer = options[best][0]
        }
        return QAResult(
            answer: answer, generated: generated, scores: scores, frames: current.frames, slots: picked,
            reversed: reverse, timing: timing, peakMemoryMB: peak, promptTokens: nTokens, groundedFrame: groundedFrame)
    }

    /// Drop every clip's frames and prompt caches, so the next question is timed cold.
    func forgetClips() { sessions = [:] }

    /// Decode frames for display (small thumbnails), off the model's critical path.
    nonisolated func thumbnails(_ url: URL, indices: [Int], fps: Double) async -> [CGImage] {
        guard let images = try? await readFrames(url, indices: indices, fps: fps, maxSide: 240) else { return [] }
        let ctx = CIContext()
        return images.compactMap { ctx.createCGImage($0, from: $0.extent) }
    }
}

extension Duration {
    var seconds: Double {
        let c = components
        return Double(c.seconds) + Double(c.attoseconds) / 1e18
    }
}

// MARK: - answer options from the question text (same rules as questions.py)

/// Closed-set options a question implies: yes/no, lettered options, or nil for free text.
func impliedOptions(_ question: String) -> [[String]]? {
    let q = question.lowercased()
    if q.contains("yes or no") { return [["Yes"], ["No"]] }
    let letters = question.matches(of: #/([A-D])\) /#).map { String($0.1) }
    if letters.count >= 2 { return letters.map { [$0] } }
    // "…, the yogurt or the ketchup?" / "…, the pickle jar or the lemon?": the two named things
    if let m = q.firstMatch(of: #/\bthe ([a-z]+(?: [a-z]+)?) or the ([a-z]+(?: [a-z]+)?)\b/#) {
        return [surfaceForms(String(m.1)), surfaceForms(String(m.2))]
    }
    if q.contains("up or down") || q.contains("down or up") { return [["up"], ["down"]] }
    return nil
}
