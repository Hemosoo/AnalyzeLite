// The adaptive frame-selection algorithm (experiments/2026-11-25-adaptive.md, ladder.py). Three related
// ideas stacked (the defaults):
//   1. which frames      8 scene-aware frames (the stillest frame of each visual segment, `.scenes`)
//   2. where to look     route by the question: "at the start/end of the video" -> that end's frame alone;
//                        time-direction questions (first, before, after, up or down, ...) -> forward minus
//                        reversed scores; everything else -> the look's frames as they are
//   3. how many          split the 8 into two interleaved looks of 4 (positions 0,2,4,6 and 1,3,5,7); answer
//                        from look 1, and only when its top two options are closer than `threshold` (log-
//                        probability) take look 2 and add its scores (a vote). This model answers better from
//                        4 frames per prompt than from 8 in one prompt.
// Speed option (idea 4, when to go adaptive): first: .uniform, second: .scenes. Look 1 then needs no scan
// (header only) and only an unsure question scans the clip; 5 points less accurate in Python.
// Fridge clips (experiments/2026-11-30-fridge.md, 2026-12-01-fridge2.md): idea 3 did not carry over to new
// footage, while 8 scene-aware frames in one look with routing (ideas 1 + 2) did best pooled over both
// kitchens. That is the app's default now: second: .single.
// Frames are decoded at 360p (readFrames' default), which scored the same as full resolution.

import Foundation

/// The same word list as questions.py's TIME_DIRECTION.
private let timeDirection =
    #/(?i)\b(first|last|start|end|beginning|before|after|then|change|goes|go up|go down|counting|up or down|down or up|open or close|close or open|added|removed|took .* off|put .* on)\b/#

func isTimeDirectional(_ question: String) -> Bool { question.firstMatch(of: timeDirection) != nil }

enum Route: String, Sendable {
    case startEnd = "start/end question: that end's frame only"
    case timeDirection = "time-direction question: forward minus reversed"
    case plain = "all frames of the look"
    case freeText = "free text (no answer options)"
}

/// What the second look shows.
enum SecondLook: String, CaseIterable, Identifiable, Sendable {
    case single  // no second look: one look at all 8 frames (ideas 1 + 2 only; best on the fridge clips)
    case otherHalf  // the other 4 of look 1's 8-frame selection (positions 1,3,5,7)
    case scenes  // scan the clip and take its 4 scene-aware frames (the speed option, after a uniform look 1)
    var id: String { rawValue }
    var label: String {
        switch self {
        case .single: "None: all 8 frames in one look"
        case .otherHalf: "The other 4 of the 8"
        case .scenes: "4 scene-aware frames (scan)"
        }
    }
}

struct Look: Sendable {
    let forward: QAResult
    let reversed: QAResult?
    let scores: [Double]  // what the route decides on
}

struct AdaptiveAnswer: Sendable {
    let answer: String
    let route: Route
    let confidence: Double  // look 1's gap between its best and second-best option
    let threshold: Double
    let looks: [Look]
    let scores: [Double]
    var best = 0  // index of the chosen option
    var oneLook = false  // SecondLook.single: a single look at all 8 frames
    var escalated: Bool { looks.count > 1 }
    var frames: SelectedFrames { looks[0].forward.frames }
    var usedIndices: [Int] { Array(Set(looks.flatMap { $0.forward.usedIndices })).sorted() }
    var timing: Timing {
        var t = Timing()
        for r in looks.flatMap({ [$0.forward] + ($0.reversed.map { [$0] } ?? []) }) {
            t.select += r.timing.select
            t.decode += r.timing.decode
            t.prefill += r.timing.prefill
            t.answer += r.timing.answer
        }
        return t
    }
    var peakMemoryMB: Double { looks.flatMap { [$0.forward.peakMemoryMB, $0.reversed?.peakMemoryMB ?? 0] }.max() ?? 0 }
}

/// questions.py's letter_permutations: every cyclic shift of a lettered question's options, as (question text,
/// perm) where perm[j] is the original option shown as letter j. Empty for questions without lettered options.
/// "… first? A) orange B) banana." -> [("… A) orange B) banana.", [0, 1]), ("… A) banana B) orange.", [1, 0])]
func letterPermutations(_ question: String) -> [(text: String, perm: [Int])] {
    guard let m = question.firstMatch(of: #/((?:[A-D]\) [^.]*?)(?: [A-D]\) [^.]*?)+)\./#) else { return [] }
    let block = String(m.1)
    let items = block.matches(of: #/[A-D]\) (.*?)(?= [A-D]\) |$)/#).map { String($0.1) }
    let n = items.count
    guard n >= 2 else { return [] }
    let letters = ["A", "B", "C", "D"]
    return (0 ..< n).map { shift in
        let perm = (0 ..< n).map { ($0 + shift) % n }
        let text = perm.enumerated().map { "\(letters[$0.offset])) \(items[$0.element])" }.joined(separator: " ")
        return (question.replacingCharacters(in: m.1.startIndex ..< m.1.endIndex, with: text), perm)
    }
}

/// "A" -> "A) yogurt" when the question lists lettered options, so the answer reads as the thing chosen.
func spelledOut(_ answer: String, in question: String) -> String {
    guard answer.count == 1, let r = question.range(of: "\(answer)) ") else { return answer }
    let rest = question[r.upperBound...]
    let end = rest.firstRange(of: #/ [A-D]\) |\./#)?.lowerBound ?? rest.endIndex
    return "\(answer)) " + rest[..<end]
}

func topGap(_ s: [Double]) -> Double {
    let t = s.sorted(by: >)
    return t.count > 1 ? t[0] - t[1] : .infinity
}

extension VideoQA {
    /// The leave-one-clip-out threshold from ladder.py for the default algorithm (0.04-0.05 on every
    /// held-out clip): about 1 question in 12 gets a second look.
    static let defaultThreshold = 0.05
    /// The same for the speed option (uniform look 1, scene-aware look 2): 0.20, range 0.02-0.27.
    static let speedThreshold = 0.20
    static let lookSlots = [[0, 2, 4, 6], [1, 3, 5, 7]]

    /// `options` defaults to the ones the question's wording implies (yes/no, lettered); the benchmark passes
    /// the surface forms of questions.csv's choices, as run_eval.py does. `first` is the selector of look 1's
    /// 8 frames (uniform: no scan; scenes: always scan).
    func askAdaptive(
        url: URL, question: String, first: FrameSelector = .scenes, second: SecondLook = .single,
        threshold: Double = VideoQA.defaultThreshold, options: [[String]]? = nil
    ) async throws -> AdaptiveAnswer {
        let firstSlots: [Int]? = second == .single ? nil : Self.lookSlots[0]  // nil: all 8
        guard let options = options ?? impliedOptions(question) else {
            // No closed answer set to score: one look, greedy free text.
            let r = try await ask(url: url, question: question, selector: first, k: 8, slots: firstSlots)
            return AdaptiveAnswer(
                answer: r.answer, route: .freeText, confidence: .nan, threshold: threshold,
                looks: [Look(forward: r, reversed: nil, scores: [])], scores: [], oneLook: second == .single)
        }
        let route: Route =
            startEndGrounding(question) != nil ? .startEnd : isTimeDirectional(question) ? .timeDirection : .plain

        func look(_ selector: FrameSelector, k: Int, slots: [Int]?) async throws -> Look {
            let f = try await ask(
                url: url, question: question, selector: selector, k: k, options: options, generate: false,
                grounding: route == .startEnd, slots: slots)
            var s = f.scores ?? []
            var back: QAResult? = nil
            if route == .timeDirection {
                // As run_eval.py's contrast: each option's score averaged over every order of the lettered
                // options (cancels the model's preference for a letter), forward and reversed, then forward
                // minus reversed. Questions without lettered options are asked once each way.
                let perms = letterPermutations(question)
                func averaged(reverse: Bool) async throws -> (scores: [Double], first: QAResult) {
                    if perms.isEmpty {
                        if !reverse { return (f.scores ?? [], f) }
                        let r = try await ask(
                            url: url, question: question, selector: selector, k: k, options: options,
                            generate: false, grounding: false, slots: slots, reverse: true)
                        return (r.scores ?? [], r)
                    }
                    var acc = [Double](repeating: 0, count: options.count)
                    var firstResult: QAResult? = nil
                    for (text, perm) in perms {
                        let identity = perm == Array(0 ..< perm.count)
                        let r: QAResult
                        if identity && !reverse {
                            r = f  // the question as asked, already scored
                        } else {
                            r = try await ask(
                                url: url, question: text, selector: selector, k: k, options: options,
                                generate: false, grounding: false, slots: slots, reverse: reverse)
                        }
                        if identity { firstResult = r }
                        let sc = r.scores ?? []
                        for (j, orig) in perm.enumerated() where j < sc.count && orig < acc.count { acc[orig] += sc[j] }
                    }
                    return (acc.map { $0 / Double(perms.count) }, firstResult ?? f)
                }
                let sp = try await averaged(reverse: false).scores
                let rev = try await averaged(reverse: true)
                back = rev.first
                s = zip(sp, rev.scores).map { $0 - $1 + 1e-3 * $0 }  // ties fall back to the forward scores
            }
            return Look(forward: f, reversed: back, scores: s)
        }

        let look1 = try await look(first, k: 8, slots: firstSlots)
        var looks = [look1]
        let confidence = topGap(look1.scores)
        var scores = look1.scores
        if second != .single, confidence < threshold {
            var look2: Look? = nil
            switch second {
            case .single:
                break
            case .scenes:
                look2 = try await look(.scenes, k: 4, slots: nil)
            case .otherHalf:
                if look1.forward.frames.indices.count > 4 {
                    look2 = try await look(first, k: 8, slots: Self.lookSlots[1])
                }
            }
            if let look2 {
                looks.append(look2)
                scores = zip(scores, look2.scores).map(+)
            }
        }
        let best = scores.indices.max { scores[$0] < scores[$1] } ?? 0
        return AdaptiveAnswer(
            answer: spelledOut(options[best][0], in: question), route: route, confidence: confidence, threshold: threshold, looks: looks,
            scores: scores, best: best, oneLook: second == .single)
    }
}
