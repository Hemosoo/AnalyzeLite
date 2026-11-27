// On-phone evaluation: runs questions.csv over the clips copied into the app's Documents folder (Files app ›
// On My iPhone › AnalyzeLite) and writes a CSV with the same columns the Python runner uses, so phone and Mac
// results can be compared directly.

import Foundation
import Observation

struct Question: Sendable {
    let clip, type, question, choices, answer: String
}

func loadQuestions() -> [Question] {
    guard let url = Bundle.main.url(forResource: "questions", withExtension: "csv"),
        let text = try? String(contentsOf: url, encoding: .utf8)
    else { return [] }
    return parseCSV(text).dropFirst().compactMap { r in
        r.count >= 5 ? Question(clip: r[0], type: r[1], question: r[2], choices: r[3], answer: r[4]) : nil
    }
}

/// Minimal RFC 4180 parser: quoted fields with "" escapes and commas.
func parseCSV(_ text: String) -> [[String]] {
    var rows = [[String]](), row = [String](), field = "", quoted = false
    var it = Array(text).makeIterator()
    var pending: Character? = nil
    while let c = pending ?? it.next() {
        pending = nil
        if quoted {
            if c == "\"" {
                if let n = it.next() {
                    if n == "\"" { field.append("\"") } else { quoted = false; pending = n }
                } else {
                    quoted = false
                }
            } else {
                field.append(c)
            }
        } else if c == "\"" {
            quoted = true
        } else if c == "," {
            row.append(field); field = ""
        } else if c == "\n" || c == "\r\n" {
            row.append(field); rows.append(row); row = []; field = ""
        } else if c != "\r" {
            field.append(c)
        }
    }
    if !field.isEmpty || !row.isEmpty { row.append(field); rows.append(row) }
    return rows
}

func csvField(_ s: String) -> String {
    s.contains(where: { $0 == "," || $0 == "\"" || $0 == "\n" }) ? "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\"" : s
}

// MARK: - scoring, as in run_eval.py / questions.py

private let numberWords = ["zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"]

/// The first allowed answer the output mentions, or "".
func keywordScore(_ output: String, choices: String) -> String {
    let opts = Set(choices.split(separator: "|").map(String.init))
    for m in output.lowercased().matches(of: #/[a-z0-9]+/#) {
        let w = numberWords[String(m.0)] ?? String(m.0)
        if opts.contains(w) { return w }
    }
    return ""
}

private let forms: [String: [String]] = [
    "yes": ["Yes"], "no": ["No"], "wallet": ["Wallet", "The wallet"], "can": ["Can", "The can"],
    "bottle": ["Water bottle", "The water bottle", "Bottle"], "up": ["Up", "Thumbs up"],
    "down": ["Down", "Thumbs down"], "peace": ["Peace sign"], "palm": ["Open palm"], "open": ["Open"],
    "close": ["Close"],
]
private let spelled = ["Zero", "One", "Two", "Three", "Four", "Five", "Six"]

func surfaceForms(_ choice: String) -> [String] {
    if choice.count == 1, "abcd".contains(choice) { return [choice.uppercased()] }
    if let n = Int(choice) { return n < spelled.count ? [choice, spelled[n]] : [choice] }
    return forms[choice] ?? [choice.prefix(1).uppercased() + choice.dropFirst()]
}

// MARK: - runner

@MainActor
@Observable
final class Benchmark {
    var running = false
    var progress = 0.0
    var log = [String]()
    var summary = ""
    var resultURL: URL?

    static var documents: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }

    func availableClips() -> [String] {
        (try? FileManager.default.contentsOfDirectory(atPath: Self.documents.path))?.filter {
            ["mov", "mp4", "m4v"].contains(($0 as NSString).pathExtension.lowercased())
        } ?? []
    }

    /// The adaptive algorithm (Adaptive.swift) over questions.csv, each question cold (no frames or caches
    /// kept from the previous one), so latency is what a first question about a clip costs.
    func runAdaptive(qa: VideoQA, first: FrameSelector, second: SecondLook, threshold: Double) async {
        let clips = Set(availableClips())
        let qs = loadQuestions().filter { clips.contains($0.clip) }
        guard !qs.isEmpty else {
            summary = "No clips from questions.csv found in Documents. Copy them in with the Files app."
            return
        }
        running = true
        defer { running = false }
        let url = Self.documents.appendingPathComponent("phone-adaptive-\(Int(Date().timeIntervalSince1970)).csv")
        var lines = [
            "clip,type,question,choices,answer,first_look,second_look,threshold,route,confidence,escalated,frame_idx,pred,correct,select_s,decode_s,prefill_s,answer_s,latency_s,peak_mb"
        ]
        var n = 0, right = 0, escalated = 0, frames = 0, latency = 0.0
        for (i, q) in qs.enumerated() {
            if Task.isCancelled { break }
            let choices = q.choices.split(separator: "|").map(String.init)
            do {
                qa.forgetClips()
                let a = try await qa.askAdaptive(
                    url: Self.documents.appendingPathComponent(q.clip), question: q.question, first: first,
                    second: second, threshold: threshold, options: choices.map(surfaceForms))
                let pred = choices[a.best]
                let t = a.timing
                lines.append(
                    [
                        q.clip, q.type, q.question, q.choices, q.answer, first.rawValue, second.rawValue, "\(threshold)",
                        a.route.rawValue, String(format: "%.3f", a.confidence), a.escalated ? "1" : "0",
                        a.usedIndices.map(String.init).joined(separator: " "), pred, pred == q.answer ? "1" : "0",
                        String(format: "%.3f", t.select), String(format: "%.3f", t.decode),
                        String(format: "%.3f", t.prefill), String(format: "%.3f", t.answer),
                        String(format: "%.3f", t.total), String(format: "%.0f", a.peakMemoryMB),
                    ].map(csvField).joined(separator: ","))
                n += 1
                right += pred == q.answer ? 1 : 0
                escalated += a.escalated ? 1 : 0
                frames += a.usedIndices.count
                latency += t.total
                log.insert("\(pred == q.answer ? "✓" : "✗") adaptive \(q.clip): \(pred)\(a.escalated ? " (2 looks)" : "")", at: 0)
            } catch {
                log.insert("error \(q.clip): \(error.localizedDescription)", at: 0)
            }
            progress = Double(i + 1) / Double(qs.count)
            try? lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
        }
        resultURL = url
        let d = Double(max(n, 1))
        summary = String(
            format: "Adaptive (%@ then %@, threshold %.2f): %.0f%% right, second look on %.0f%%, %.1f frames, %.2f s/question",
            first.label, second.label, threshold, 100 * Double(right) / d, 100 * Double(escalated) / d, Double(frames) / d,
            latency / d)
    }

    func run(qa: VideoQA, selectors: [FrameSelector], budgets: [Int]) async {
        let clips = Set(availableClips())
        let qs = loadQuestions().filter { clips.contains($0.clip) }
        guard !qs.isEmpty else {
            summary = "No clips from questions.csv found in Documents. Copy them in with the Files app."
            return
        }
        running = true
        defer { running = false }
        let url = Self.documents.appendingPathComponent("phone-results-\(Int(Date().timeIntervalSince1970)).csv")
        var lines = [
            "clip,type,question,choices,answer,selector,budget,frame_idx,output,pred_generate,pred_choice,correct,correct_choice,select_s,decode_s,prefill_s,answer_s,latency_s,peak_mb"
        ]
        let total = Double(qs.count * selectors.count * budgets.count)
        var done = 0.0
        var stats = [String: (n: Int, gen: Int, choice: Int, latency: Double)]()
        for sel in selectors {
            for k in budgets {
                for q in qs {
                    if Task.isCancelled { return }
                    let opts = q.choices.split(separator: "|").map { surfaceForms(String($0)) }
                    do {
                        let r = try await qa.ask(
                            url: Self.documents.appendingPathComponent(q.clip), question: q.question, selector: sel,
                            k: k, options: opts, generate: true, grounding: false, reuse: false)  // cold, as in Python
                        let choices = q.choices.split(separator: "|").map(String.init)
                        let predGen = keywordScore(r.generated ?? "", choices: q.choices)
                        let best = r.scores.flatMap { s in s.indices.max { s[$0] < s[$1] } } ?? 0
                        let predChoice = choices[best]
                        let t = r.timing
                        lines.append(
                            [
                                q.clip, q.type, q.question, q.choices, q.answer, sel.rawValue, "\(k)",
                                r.frames.indices.map(String.init).joined(separator: " "), r.generated ?? "", predGen,
                                predChoice, predGen == q.answer ? "1" : "0", predChoice == q.answer ? "1" : "0",
                                String(format: "%.3f", t.select), String(format: "%.3f", t.decode),
                                String(format: "%.3f", t.prefill), String(format: "%.3f", t.answer),
                                String(format: "%.3f", t.total), String(format: "%.0f", r.peakMemoryMB),
                            ].map(csvField).joined(separator: ","))
                        let key = "\(sel.label) k=\(k)"
                        var s = stats[key] ?? (0, 0, 0, 0)
                        s.n += 1
                        s.gen += predGen == q.answer ? 1 : 0
                        s.choice += predChoice == q.answer ? 1 : 0
                        s.latency += t.total
                        stats[key] = s
                        log.insert("\(predGen == q.answer ? "✓" : "✗") \(key) \(q.clip): \(r.generated ?? "")", at: 0)
                    } catch {
                        log.insert("error \(q.clip): \(error.localizedDescription)", at: 0)
                    }
                    done += 1
                    progress = done / total
                    try? lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
                }
            }
        }
        resultURL = url
        summary = stats.keys.sorted().map { k in
            let s = stats[k]!
            return String(
                format: "%@: free text %.0f%%, choice %.0f%%, %.2f s/question", k, 100 * Double(s.gen) / Double(s.n),
                100 * Double(s.choice) / Double(s.n), s.latency / Double(s.n))
        }.joined(separator: "\n")
    }
}
