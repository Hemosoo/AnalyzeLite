// Frame selection on the phone. A line-for-line port of frames.py so the phone and the Python evaluation
// pick the same frames: uniform, motion, segments (kernel temporal segmentation), scenes (the stillest frame
// of each segment, frames.segments_stable) and diverse.

import AVFoundation
import Accelerate
import CoreImage

enum FrameSelector: String, CaseIterable, Identifiable, Sendable {
    case uniform, motion, segments, scenes, diverse
    var id: String { rawValue }
    var label: String {
        switch self {
        case .uniform: "Uniform"
        case .motion: "Motion"
        case .segments: "Segments"
        case .scenes: "Scenes (stillest frame)"
        case .diverse: "Diverse"
        }
    }
}

struct VideoInfo: Sendable {
    let duration: Double  // seconds
    let fps: Double
    var frameCount: Int { Int((duration * fps).rounded()) }  // what the container header would report
}

/// Grey 64x36 thumbnails of every `stride`-th frame, used by the adaptive selectors.
struct ClipScan: Sendable {
    static let width = 64, height = 36
    let index: [Int]  // frame index of each thumbnail
    let thumbs: [[Float]]  // width*height values in 0...1, row-major

    /// Mean absolute difference to the previous thumbnail, minus the clip's noise floor (20th percentile).
    var motion: [Double] {
        guard thumbs.count > 1 else { return [0] }
        var d = [Double]()
        for i in 1 ..< thumbs.count {
            var diff = [Float](repeating: 0, count: thumbs[i].count)
            vDSP.subtract(thumbs[i], thumbs[i - 1], result: &diff)
            d.append(Double(vDSP.meanMagnitude(diff)))
        }
        let floor = percentile(d, 20)
        return [0] + d.map { max($0 - floor, 0) }
    }

    /// How much each thumbnail differs from its neighbours (mean of the differences before and after, no noise
    /// floor): low = the scene is still around this frame, so it is unlikely to be motion-blurred.
    var unsteadiness: [Double] {
        guard thumbs.count > 1 else { return [0] }
        var d = [Double]()
        for i in 1 ..< thumbs.count {
            var diff = [Float](repeating: 0, count: thumbs[i].count)
            vDSP.subtract(thumbs[i], thumbs[i - 1], result: &diff)
            d.append(Double(vDSP.meanMagnitude(diff)))
        }
        let before = [d[0]] + d, after = d + [d[d.count - 1]]
        return zip(before, after).map { ($0 + $1) / 2 }
    }
}

func percentile(_ x: [Double], _ p: Double) -> Double {
    // numpy's default (linear interpolation between closest ranks)
    let s = x.sorted()
    guard !s.isEmpty else { return 0 }
    let pos = p / 100 * Double(s.count - 1)
    let lo = Int(pos.rounded(.down)), hi = min(lo + 1, s.count - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - Double(lo))
}

func videoInfo(_ url: URL) async throws -> VideoInfo {
    let asset = AVURLAsset(url: url)
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
        throw QAError.unreadableVideo
    }
    let duration = try await asset.load(.duration).seconds
    let fps = Double(try await track.load(.nominalFrameRate))
    return VideoInfo(duration: duration, fps: fps > 0 ? fps : 30)
}

/// Decode every frame with the hardware decoder and keep a 64x36 luma thumbnail of every `stride`-th one.
func scanClip(_ url: URL, stride: Int = 3) async throws -> ClipScan {
    let asset = AVURLAsset(url: url)
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
        throw QAError.unreadableVideo
    }
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(
        track: track,
        outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ])
    output.alwaysCopiesSampleData = false
    reader.add(output)
    reader.startReading()

    var index = [Int](), thumbs = [[Float]]()
    var i = 0
    while let sample = output.copyNextSampleBuffer() {
        defer { i += 1 }
        guard i % stride == 0, let pb = CMSampleBufferGetImageBuffer(sample) else { continue }
        thumbs.append(lumaThumbnail(pb))
        index.append(i)
    }
    if reader.status == .failed { throw reader.error ?? QAError.unreadableVideo }
    return ClipScan(index: index, thumbs: thumbs)
}

private func lumaThumbnail(_ pb: CVPixelBuffer) -> [Float] {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    var src = vImage_Buffer(
        data: CVPixelBufferGetBaseAddressOfPlane(pb, 0),
        height: vImagePixelCount(CVPixelBufferGetHeightOfPlane(pb, 0)),
        width: vImagePixelCount(CVPixelBufferGetWidthOfPlane(pb, 0)),
        rowBytes: CVPixelBufferGetBytesPerRowOfPlane(pb, 0))
    let w = ClipScan.width, h = ClipScan.height
    var bytes = [UInt8](repeating: 0, count: w * h)
    bytes.withUnsafeMutableBytes { ptr in
        var dst = vImage_Buffer(
            data: ptr.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w)
        vImageScale_Planar8(&src, &dst, nil, vImage_Flags(kvImageHighQualityResampling))
    }
    return bytes.map { Float($0) / 255 }
}

// MARK: - selectors (return frame indices in time order)

func selectUniform(frameCount: Int, k: Int) -> [Int] {
    (0 ..< k).map { Int((Double($0) + 0.5) * Double(frameCount) / Double(k)) }
}

private func distinct(_ idx: [Int]) -> [Int] {
    var out = [Int]()
    for i in idx.sorted() { out.append(out.last.map { max(i, $0 + 1) } ?? i) }
    return out
}

func selectMotion(_ s: ClipScan, k: Int, floor: Double = 0.25) -> [Int] {
    let m = s.motion
    let mean = m.reduce(0, +) / Double(m.count)
    let w = m.map { $0 + floor * mean + 1e-9 }
    var cdf = [Double](), acc = 0.0
    let total = w.reduce(0, +)
    for x in w {
        acc += x
        cdf.append(acc / total)
    }
    let picks = (0 ..< k).map { j -> Int in
        let target = (Double(j) + 0.5) / Double(k)
        let pos = cdf.firstIndex { $0 >= target } ?? (cdf.count - 1)
        return s.index[pos]
    }
    return distinct(picks)
}

/// Thumbnails with their own mean removed (ignores auto-exposure shifts).
private func centred(_ s: ClipScan) -> [[Double]] {
    s.thumbs.map { t in
        let m = Double(vDSP.mean(t))
        return t.map { Double($0) - m }
    }
}

/// Split the clip into k contiguous segments with minimal total within-segment variance (exact dynamic
/// programming), then take each segment's middle thumbnail.
func selectSegments(_ s: ClipScan, k kIn: Int) -> [Int] {
    let x = centred(s)
    let n = x.count, dim = x.first?.count ?? 0
    let k = min(kIn, n)
    // prefix sums of x and of |x|^2
    var c1 = [[Double]](repeating: [Double](repeating: 0, count: dim), count: n + 1)
    var c2 = [Double](repeating: 0, count: n + 1)
    for i in 0 ..< n {
        let prev = c1[i]
        var next = [Double](repeating: 0, count: dim)
        vDSP.add(prev, x[i], result: &next)
        c1[i + 1] = next
        c2[i + 1] = c2[i] + vDSP.sumOfSquares(x[i])
    }
    func cost(_ a: Int, _ b: Int) -> Double {
        var d = [Double](repeating: 0, count: dim)
        vDSP.subtract(c1[b], c1[a], result: &d)
        return c2[b] - c2[a] - vDSP.sumOfSquares(d) / Double(b - a)
    }
    var best = [[Double]](repeating: [Double](repeating: .infinity, count: n + 1), count: k + 1)
    var back = [[Int]](repeating: [Int](repeating: 0, count: n + 1), count: k + 1)
    best[0][0] = 0
    for j in 1 ... k {
        for b in j ... n {
            for a in (j - 1) ..< b where best[j - 1][a] < .infinity {
                let v = best[j - 1][a] + cost(a, b)
                if v < best[j][b] {
                    best[j][b] = v
                    back[j][b] = a
                }
            }
        }
    }
    var mids = [Int](), b = n
    for j in stride(from: k, to: 0, by: -1) {
        let a = back[j][b]
        mids.append((a + b - 1) / 2)
        b = a
    }
    return distinct(mids.reversed().map { s.index[$0] })
}

/// Segments as in `selectSegments`, but the stillest frame of each segment instead of its middle, so each visual
/// state is shown without blur. Segment bounds are recovered halfway between neighbouring midpoints.
func selectScenes(_ s: ClipScan, k: Int) -> [Int] {
    let mids = selectSegments(s, k: k)
    var pos = [Int: Int]()
    for (j, i) in s.index.enumerated() { pos[i] = j }
    let m = mids.compactMap { pos[$0] }
    let u = s.unsteadiness
    var bounds = [0]
    for (a, b) in zip(m, m.dropFirst()) { bounds.append((a + b + 1) / 2) }
    bounds.append(s.index.count)
    var picks = [Int]()
    for (a, b) in zip(bounds, bounds.dropFirst()) where b > a {
        let j = (a ..< b).min { u[$0] < u[$1] }!
        picks.append(s.index[j])
    }
    return distinct(picks)
}

/// Greedy farthest-point sampling in thumbnail space, starting from the first frame.
func selectDiverse(_ s: ClipScan, k: Int) -> [Int] {
    let x = centred(s)
    func dist(_ a: [Double], _ b: [Double]) -> Double { vDSP.distanceSquared(a, b).squareRoot() }
    var chosen = [0]
    var d = x.map { dist($0, x[0]) }
    while chosen.count < min(k, x.count) {
        let i = d.indices.max { d[$0] < d[$1] }!
        chosen.append(i)
        for j in x.indices { d[j] = min(d[j], dist(x[j], x[i])) }
    }
    return distinct(chosen.sorted().map { s.index[$0] })
}

// MARK: - decoding the chosen frames

/// Frames (display orientation) at the given frame indices, decoded at most `maxSide` px on the long side.
/// 640 is 360p for a 16:9 clip: still more than the 512x288 the model sees (Python: --scale 360 scored the
/// same as full resolution), and the decoder has a ninth of the 1080p pixels to produce.
func readFrames(_ url: URL, indices: [Int], fps: Double, maxSide: CGFloat = 640) async throws -> [CIImage] {
    let gen = AVAssetImageGenerator(asset: AVURLAsset(url: url))
    gen.appliesPreferredTrackTransform = true
    gen.requestedTimeToleranceBefore = .zero
    gen.requestedTimeToleranceAfter = .zero
    gen.maximumSize = CGSize(width: maxSide, height: maxSide)
    var out = [CIImage]()
    for i in indices {
        let t = CMTime(seconds: Double(i) / fps, preferredTimescale: 600)
        let (cg, _) = try await gen.image(at: t)
        out.append(CIImage(cgImage: cg))
    }
    return out
}

struct SelectedFrames: Sendable {
    let indices: [Int]
    let fps: Double
    let info: VideoInfo
    let scanSeconds: Double
    let motion: [Double]?  // per-thumbnail motion, for the timeline (adaptive selectors only)
    let thumbIndex: [Int]?
    var times: [Double] { indices.map { Double($0) / fps } }
}

func selectFrames(_ url: URL, selector: FrameSelector, k: Int, stride: Int = 3) async throws -> SelectedFrames {
    let t0 = Date()
    let info = try await videoInfo(url)
    if selector == .uniform {
        return SelectedFrames(
            indices: selectUniform(frameCount: info.frameCount, k: k), fps: info.fps, info: info,
            scanSeconds: Date().timeIntervalSince(t0), motion: nil, thumbIndex: nil)
    }
    let s = try await scanClip(url, stride: stride)
    let idx: [Int] =
        switch selector {
        case .motion: selectMotion(s, k: k)
        case .segments: selectSegments(s, k: k)
        case .scenes: selectScenes(s, k: k)
        case .diverse: selectDiverse(s, k: k)
        case .uniform: []
        }
    return SelectedFrames(
        indices: idx, fps: info.fps, info: info, scanSeconds: Date().timeIntervalSince(t0),
        motion: s.motion, thumbIndex: s.index)
}
