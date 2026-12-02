import AVKit
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct Movie: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { SentTransferredFile($0.url) } importing: { received in
            let dst = FileManager.default.temporaryDirectory.appendingPathComponent(
                UUID().uuidString + "." + received.file.pathExtension)
            try FileManager.default.copyItem(at: received.file, to: dst)
            return Movie(url: dst)
        }
    }
}

struct ContentView: View {
    @State private var qa = VideoQA()
    @State private var bench = Benchmark()

    var body: some View {
        TabView {
            AskView(qa: qa).tabItem { Label("Ask", systemImage: "questionmark.bubble") }
            BenchmarkView(qa: qa, bench: bench).tabItem { Label("Benchmark", systemImage: "chart.bar") }
        }
        .task { await qa.load() }
    }
}

// MARK: - Ask

struct Answered: Identifiable {
    let id = UUID()
    let selector: FrameSelector
    let result: QAResult
    let thumbs: [CGImage]
}

struct AskView: View {
    let qa: VideoQA
    @State private var pick: PhotosPickerItem?
    @State private var clip: URL?
    @State private var player = AVPlayer()
    @State private var selector = FrameSelector.segments
    @State private var k = 8
    @State private var compare = true
    @State private var adaptive = true
    @State private var adaptiveSelector = FrameSelector.scenes
    @State private var secondLook = SecondLook.single
    @State private var threshold = VideoQA.defaultThreshold
    @State private var adaptiveAnswer: AdaptiveAnswer?
    @State private var adaptiveThumbs = [CGImage]()
    @State private var question = "Which object did I pick up first? A) yogurt B) ketchup. Answer with the letter."
    @State private var objectA = "yogurt"
    @State private var objectB = "ketchup"
    @State private var answers = [Answered]()
    @State private var busy = false
    @State private var error: String?


    var body: some View {
        NavigationStack {
            Form {
                Section {
                    if let clip {
                        VideoPlayer(player: player).frame(height: 220)
                            .onAppear { player.replaceCurrentItem(with: AVPlayerItem(url: clip)) }
                    }
                    PhotosPicker(selection: $pick, matching: .videos) {
                        Label(clip == nil ? "Choose a video" : "Choose another video", systemImage: "video")
                    }
                    let docs = Benchmark().availableClips()
                    if !docs.isEmpty {
                        Menu("Clips in Documents") {
                            ForEach(docs, id: \.self) { name in
                                Button(name) { setClip(Benchmark.documents.appendingPathComponent(name)) }
                            }
                        }
                    }
                } header: { Text("Clip") }

                Section {
                    Toggle("Adaptive algorithm", isOn: $adaptive)
                    if adaptive {
                        Picker("8 frames", selection: $adaptiveSelector) {
                            ForEach([FrameSelector.uniform, .scenes]) { Text($0.label).tag($0) }
                        }
                        Picker("Second look", selection: $secondLook) {
                            ForEach(SecondLook.allCases) { Text($0.label).tag($0) }
                        }
                        if secondLook != .single {
                            Stepper(String(format: "Second look below a %.2f gap", threshold), value: $threshold, in: 0 ... 3, step: 0.05)
                        }
                    } else {
                        Picker("Frames", selection: $selector) {
                            ForEach(FrameSelector.allCases) { Text($0.label).tag($0) }
                        }
                        Picker("Budget", selection: $k) {
                            ForEach([4, 8, 16], id: \.self) { Text("\($0) frames").tag($0) }
                        }.pickerStyle(.segmented)
                        if selector != .uniform { Toggle("Also run uniform, side by side", isOn: $compare) }
                    }
                } header: { Text("Frame selection") } footer: {
                    if adaptive {
                        Text(secondLook == .single
                            ? "Start/end questions use that end's frame; time-order questions compare the clip forward and reversed. The best setting on the fridge clips."
                            : "Looks at 4 frames first; start/end questions use that end's frame, time-order questions compare the clip forward and reversed. Only if the top two answers are close does it take a second look and vote.")
                    }
                }

                Section {
                    HStack {
                        Picker("Object", selection: $objectA) {
                            ForEach(FridgeQuestions.objects, id: \.self) { Text($0).tag($0) }
                        }
                        Picker("and", selection: $objectB) {
                            ForEach(FridgeQuestions.objects, id: \.self) { Text($0).tag($0) }
                        }
                    }.pickerStyle(.menu)
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack {
                            ForEach(FridgeQuestions.templates(objectA, objectB), id: \.question) { t in
                                Button(t.label) { question = t.question }.buttonStyle(.bordered).font(.caption)
                            }
                        }
                    }
                    TextField("Question", text: $question, axis: .vertical).lineLimit(2 ... 4)
                    Button {
                        Task { await ask() }
                    } label: {
                        HStack {
                            Text(busy ? "Thinking…" : "Ask")
                            if busy { ProgressView() }
                        }
                    }
                    .disabled(busy || clip == nil || !qa.isLoaded)
                } header: { Text("Question") } footer: {
                    Text(qa.isLoaded
                        ? "Pick objects, tap a question, then Ask. Questions worded like these are the ones the method was tested on. Runs entirely on this phone."
                        : "\(qa.status) \(Int(qa.progress * 100))%")
                }

                if let error { Section { Text(error).foregroundStyle(.red) } }
                if let a = adaptiveAnswer { AdaptiveCard(a: a, thumbs: adaptiveThumbs) }
                ForEach(answers) { a in AnswerCard(a: a, duration: a.result.frames.info.duration) }
            }
            .navigationTitle("AnalyzeLite")
            .onChange(of: pick) { _, item in
                Task {
                    if let movie = try? await item?.loadTransferable(type: Movie.self) { setClip(movie.url) }
                }
            }
        }
    }

    private func setClip(_ url: URL) {
        clip = url
        answers = []
        adaptiveAnswer = nil
        player.replaceCurrentItem(with: AVPlayerItem(url: url))
    }

    private func ask() async {
        guard let clip else { return }
        busy = true
        error = nil
        defer { busy = false }
        answers = []
        adaptiveAnswer = nil
        if adaptive {
            do {
                let a = try await qa.askAdaptive(
                    url: clip, question: question, first: adaptiveSelector, second: secondLook, threshold: threshold)
                adaptiveThumbs = await qa.thumbnails(clip, indices: a.usedIndices, fps: a.frames.fps)
                adaptiveAnswer = a
            } catch {
                self.error = error.localizedDescription
            }
            return
        }
        let runs = selector != .uniform && compare ? [FrameSelector.uniform, selector] : [selector]
        for s in runs {
            do {
                let r = try await qa.ask(url: clip, question: question, selector: s, k: k)
                let thumbs = await qa.thumbnails(clip, indices: r.usedIndices, fps: r.frames.fps)
                answers.append(Answered(selector: s, result: r, thumbs: thumbs))
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}

struct AnswerCard: View {
    let a: Answered
    let duration: Double

    var body: some View {
        Section {
            Text(a.result.answer).font(.title3.weight(.semibold))
            if let f = a.result.groundedFrame {
                Text(String(format: "Start/end question: asked about the frame at %.1f s only", Double(f) / a.result.frames.fps))
                    .font(.caption).foregroundStyle(.secondary)
            }
            if a.result.timing.select == 0 && a.result.timing.decode == 0 {
                Text("Follow-up: reused this clip's frames and prompt cache").font(.caption).foregroundStyle(.secondary)
            }
            Timeline(frames: a.result.frames, duration: duration, used: a.result.usedIndices).frame(height: 44)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(Array(a.thumbs.enumerated()), id: \.offset) { i, img in
                        VStack(spacing: 2) {
                            Image(decorative: img, scale: 1).resizable().scaledToFit().frame(height: 64)
                            Text(String(format: "%.1fs", a.result.usedTimes[safe: i] ?? 0))
                                .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                        }
                    }
                }
            }
            let t = a.result.timing
            Grid(alignment: .leading, verticalSpacing: 4) {
                GridRow { Text("End to end"); Text(String(format: "%.2f s", t.total)).bold() }
                GridRow { Text("Select frames"); Text(String(format: "%.2f s", t.select)) }
                GridRow { Text("Decode frames"); Text(String(format: "%.2f s", t.decode)) }
                GridRow { Text("Encode + prefill"); Text(String(format: "%.2f s (%d tokens)", t.prefill, a.result.promptTokens)) }
                GridRow { Text("Answer"); Text(String(format: "%.2f s", t.answer)) }
                GridRow { Text("Peak GPU memory"); Text(String(format: "%.0f MB", a.result.peakMemoryMB)) }
            }
            .font(.caption.monospacedDigit())
        } header: {
            Text("\(a.selector.label) · \(a.result.usedSlots.count) frames")
        }
    }
}

/// The clip's duration as a bar: the motion curve (adaptive selectors) and a tick per chosen frame. With
/// `used`, the selected frames a pass didn't look at are drawn faint.
struct Timeline: View {
    let frames: SelectedFrames
    let duration: Double
    var used: [Int]? = nil

    var body: some View {
        Canvas { ctx, size in
            let total = max(Double(frames.info.frameCount), 1)
            func x(_ i: Int) -> CGFloat { CGFloat(Double(i) / total) * size.width }
            ctx.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.secondary.opacity(0.1)))
            if let m = frames.motion, let idx = frames.thumbIndex, let peak = m.max(), peak > 0 {
                var p = Path()
                p.move(to: CGPoint(x: 0, y: size.height))
                for (i, v) in zip(idx, m) { p.addLine(to: CGPoint(x: x(i), y: size.height * (1 - CGFloat(v / peak) * 0.9))) }
                p.addLine(to: CGPoint(x: size.width, y: size.height))
                ctx.fill(p, with: .color(.orange.opacity(0.35)))
            }
            for i in frames.indices {
                let on = used?.contains(i) ?? true
                ctx.fill(
                    Path(CGRect(x: x(i) - 1.5, y: 0, width: 3, height: size.height)),
                    with: .color(.accentColor.opacity(on ? 1 : 0.25)))
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }
}

extension Array {
    subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil }
}

struct AdaptiveCard: View {
    let a: AdaptiveAnswer
    let thumbs: [CGImage]

    var body: some View {
        Section {
            Text(a.answer).font(.title3.weight(.semibold))
            Text(a.route.rawValue).font(.caption).foregroundStyle(.secondary)
            if a.oneLook {
                Text("One look at all 8 frames").font(.caption).foregroundStyle(.secondary)
            } else if a.route != .freeText {
                Text(
                    a.escalated
                        ? String(format: "Unsure after look 1 (gap %.2f < %.2f): took a second look and voted", a.confidence, a.threshold)
                        : String(format: "Sure after look 1 (gap %.2f ≥ %.2f)", a.confidence, a.threshold)
                ).font(.caption).foregroundStyle(.secondary)
            }
            ForEach(Array(a.looks.enumerated()), id: \.offset) { i, look in
                Text("Look \(i + 1): \(look.forward.frames.motion != nil ? "scene-aware" : "uniform"), \(look.forward.usedSlots.count) frames")
                    .font(.caption2).foregroundStyle(.secondary)
                Timeline(frames: look.forward.frames, duration: look.forward.frames.info.duration, used: look.forward.usedIndices)
                    .frame(height: 28)
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 4) {
                    ForEach(Array(thumbs.enumerated()), id: \.offset) { i, img in
                        VStack(spacing: 2) {
                            Image(decorative: img, scale: 1).resizable().scaledToFit().frame(height: 64)
                            Text(String(format: "%.1fs", Double(a.usedIndices[safe: i] ?? 0) / a.frames.fps))
                                .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                        }
                    }
                }
            }
            let t = a.timing
            Grid(alignment: .leading, verticalSpacing: 4) {
                GridRow { Text("End to end"); Text(String(format: "%.2f s", t.total)).bold() }
                GridRow { Text("Select frames"); Text(String(format: "%.2f s", t.select)) }
                GridRow { Text("Decode frames"); Text(String(format: "%.2f s", t.decode)) }
                GridRow { Text("Encode + prefill"); Text(String(format: "%.2f s", t.prefill)) }
                GridRow { Text("Score options"); Text(String(format: "%.2f s", t.answer)) }
                GridRow { Text("Peak GPU memory"); Text(String(format: "%.0f MB", a.peakMemoryMB)) }
            }
            .font(.caption.monospacedDigit())
        } header: {
            Text("Adaptive · \(a.usedIndices.count) frames · \(a.looks.count == 1 ? "1 look" : "2 looks")")
        }
    }
}

// MARK: - Benchmark

struct BenchmarkView: View {
    let qa: VideoQA
    let bench: Benchmark
    @State private var selectors: Set<FrameSelector> = [.uniform, .segments]
    @State private var budgets: Set<Int> = [8]
    @State private var task: Task<Void, Never>?
    @State private var adaptiveSelector = FrameSelector.scenes
    @State private var benchSecond = SecondLook.single

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text("Copy the fridge clips (F01–F08 from fridge/, T01–T10 from fridge2/) into Files › On My iPhone › AnalyzeLite. Found \(bench.availableClips().count) of 18.")
                        .font(.callout)
                    ForEach(FrameSelector.allCases) { s in
                        Toggle(s.label, isOn: Binding(get: { selectors.contains(s) }, set: { on in
                            if on { selectors.insert(s) } else { selectors.remove(s) }
                        }))
                    }
                    HStack {
                        ForEach([4, 8, 16], id: \.self) { k in
                            Toggle("\(k)", isOn: Binding(get: { budgets.contains(k) }, set: { on in
                                if on { budgets.insert(k) } else { budgets.remove(k) }
                            })).toggleStyle(.button)
                        }
                    }
                    if bench.running {
                        ProgressView(value: bench.progress)
                        Button("Stop", role: .destructive) { task?.cancel() }
                    } else {
                        Button("Run benchmark") {
                            task = Task {
                                await bench.run(
                                    qa: qa, selectors: FrameSelector.allCases.filter(selectors.contains),
                                    budgets: budgets.sorted())
                            }
                        }
                        .disabled(!qa.isLoaded || selectors.isEmpty || budgets.isEmpty)
                    }
                } header: { Text("Run questions.csv on this phone") }
                Section {
                    Picker("8 frames", selection: $adaptiveSelector) {
                        ForEach([FrameSelector.uniform, .scenes]) { Text($0.label).tag($0) }
                    }
                    Picker("Second look", selection: $benchSecond) {
                        ForEach(SecondLook.allCases) { Text($0.label).tag($0) }
                    }
                    Button("Run the adaptive algorithm") {
                        task = Task {
                            await bench.runAdaptive(
                                qa: qa, first: adaptiveSelector, second: benchSecond,
                                threshold: adaptiveSelector == .uniform && benchSecond == .scenes
                                    ? VideoQA.speedThreshold : VideoQA.defaultThreshold)
                        }
                    }
                    .disabled(!qa.isLoaded || bench.running)
                } header: { Text("Adaptive algorithm") } footer: {
                    Text("Each question cold, as a first question about a clip. Writes phone-adaptive-*.csv.")
                }
                if !bench.summary.isEmpty {
                    Section("Summary") {
                        Text(bench.summary).font(.caption.monospaced())
                        if let url = bench.resultURL { ShareLink(item: url) { Label("Share results CSV", systemImage: "square.and.arrow.up") } }
                    }
                }
                Section("Log") {
                    ForEach(Array(bench.log.prefix(50).enumerated()), id: \.offset) { _, line in
                        Text(line).font(.caption2.monospaced())
                    }
                }
            }
            .navigationTitle("Benchmark")
        }
    }
}
