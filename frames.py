"""Frame selection: decide which k frames of a clip the model sees, and how each frame is framed.

Selectors (all return k frame indices in time order):
    uniform   the centre of each of k equal time slices (the baseline)
    motion    frames spaced evenly along cumulative motion, so they cluster where things move
    segments  split the clip into k visually homogeneous segments (kernel temporal segmentation,
              dynamic programming) and take the middle frame of each: one frame per "state"
    diverse   greedy farthest-point sampling in thumbnail space: the k most mutually different frames
    segments_stable  segments, but the stillest frame of each segment: the scene-aware selector the final
              algorithm uses
    uniform_stable   the stillest frame in each of k equal time slices
    hybrid    half uniform anchors, half at motion peaks
    name/N.p  one interleaved part of an N-frame selection (the adaptive algorithm's two looks)

Views (how a selected frame is cropped before the model resizes it to 512x512):
    squash    the full frame, squashed to a square by the processor (the baseline)
    pad       the full frame letterboxed to a square, so shapes aren't distorted
    roi       a square crop around the region that moves during the clip, so small objects get more pixels
    contrast  squash, after local contrast equalisation of brightness (CLAHE on the L channel): lifts dim
              indoor footage and flat lighting without shifting colours
    sharpen   squash, after an unsharp mask (radius ~1.5 px at 360p): restores edges softened by motion blur
              and by the downscale to 512 px
    spotlight squash, with the parts of the picture that never move during the clip dimmed to half brightness,
              so the moving hands and objects stand out but nothing is cropped away (unlike roi)
    number    squash, with the frame's position in the prompt (1, 2, ...) drawn large in the top-left
              corner, so the order is visible in the pixels and not only in the timestamps

Adaptive selectors need a cheap first pass over the clip (`scan`): every `stride`-th frame decoded to a
64x36 grey thumbnail. Its cost is part of end-to-end latency.
"""
from dataclasses import dataclass

import cv2
import numpy as np

THUMB = (64, 36)  # width, height of the grey thumbnails used for motion and appearance


@dataclass
class Scan:
    total: int  # frames in the clip according to the container header (what uniform sampling uses)
    fps: float
    index: np.ndarray  # frame index of each thumbnail
    thumbs: np.ndarray  # (n, 36, 64) float32 grey thumbnails in [0, 1]

    @property
    def unsteadiness(self):
        """How much each thumbnail differs from its neighbours (mean of the differences before and after):
        low = the scene is still around this frame, so the frame is unlikely to be motion-blurred."""
        d = self.diffs.mean(axis=(1, 2))
        before = np.concatenate([[d[0]], d])
        after = np.concatenate([d, [d[-1]]])
        return (before + after) / 2

    @property
    def diffs(self):
        """(n-1, 36, 64) absolute differences between consecutive thumbnails."""
        return np.abs(np.diff(self.thumbs, axis=0))

    @property
    def motion(self):
        """Per-thumbnail motion: mean absolute difference to the previous thumbnail, minus the clip's noise
        floor (its 20th percentile), so sensor noise and compression flicker count as no motion."""
        d = self.diffs.mean(axis=(1, 2))
        d = np.maximum(d - np.percentile(d, 20), 0)
        return np.concatenate([[0.0], d])


def probe(path):
    cap = cv2.VideoCapture(path)
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if total <= 0 or fps <= 0:
        raise SystemExit(f"Can't read video: {path}")
    return total, fps


_SCANS = {}


def scan(path, stride=3):
    """Decode every frame, keep a grey thumbnail of every `stride`-th one.
    Cached per process, so trying several selectors on one clip scans it once."""
    if (path, stride) in _SCANS:
        return _SCANS[(path, stride)]
    total, fps = probe(path)
    cap = cv2.VideoCapture(path)
    index, thumbs, i = [], [], 0
    while cap.grab():
        if i % stride == 0:
            frame = cap.retrieve()[1]
            small = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
            thumbs.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
            index.append(i)
        i += 1
    cap.release()
    s = Scan(total=total, fps=fps, index=np.array(index), thumbs=np.stack(thumbs))
    _SCANS[(path, stride)] = s
    return s


def read_frames(path, indices):
    """Decode the given frame indices (sorted) as RGB arrays. Stops early if the header overcounted."""
    want = set(int(i) for i in indices)
    cap = cv2.VideoCapture(path)
    frames, got = [], []
    for i in range(max(want) + 1):
        if not cap.grab():
            break
        if i in want:
            frames.append(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB))
            got.append(i)
    cap.release()
    return np.stack(frames), got


def read_frames_seek(path, indices):
    """Like read_frames, but jumps to each frame instead of decoding everything before it: much faster for long
    videos when only a few frames are needed."""
    cap = cv2.VideoCapture(path)
    frames, got = [], []
    for i in sorted(int(x) for x in indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        got.append(i)
    cap.release()
    return np.stack(frames), got


# ---------------------------------------------------------------- selectors


def uniform(total, k):
    return ((np.arange(k) + 0.5) * total / k).astype(int).tolist()


def _distinct(idx):
    """Make sorted indices strictly increasing by nudging collisions forward."""
    out = []
    for i in sorted(int(x) for x in idx):
        out.append(max(i, out[-1] + 1) if out else i)
    return out


def motion(s: Scan, k, floor=0.25):
    """Frames at equal quantiles of cumulative motion. `floor` (times the mean motion) is added to every
    step so a long static stretch still gets an occasional frame and a single jolt can't take them all."""
    m = s.motion
    w = m + floor * m.mean() + 1e-9
    cdf = np.cumsum(w) / w.sum()
    targets = (np.arange(k) + 0.5) / k
    pos = np.searchsorted(cdf, targets).clip(0, len(s.index) - 1)
    return _distinct(s.index[pos])


def _features(s: Scan):
    x = s.thumbs.reshape(len(s.thumbs), -1)
    return x - x.mean(axis=1, keepdims=True)  # ignore global brightness shifts (auto-exposure)


def segments(s: Scan, k):
    """Kernel temporal segmentation: split the thumbnail sequence into k contiguous segments that minimise
    total within-segment variance (exact, by dynamic programming), then take each segment's middle frame."""
    x = _features(s).astype(np.float64)
    n = len(x)
    k = min(k, n)
    c1 = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    c2 = np.concatenate([[0.0], np.cumsum((x**2).sum(axis=1))])

    def cost(a, b):  # within-segment sum of squares of x[a:b], vectorised over a
        m = b - a
        return c2[b] - c2[a] - ((c1[b] - c1[a]) ** 2).sum(axis=-1) / m

    inf = np.inf
    best = np.full((k + 1, n + 1), inf)
    back = np.zeros((k + 1, n + 1), dtype=int)
    best[0, 0] = 0
    for j in range(1, k + 1):
        for b in range(j, n + 1):
            a = np.arange(j - 1, b)
            v = best[j - 1, a] + cost(a, b)
            t = int(np.argmin(v))
            best[j, b], back[j, b] = v[t], a[t]
    bounds, b = [], n
    for j in range(k, 0, -1):
        a = back[j, b]
        bounds.append((a, b))
        b = a
    mids = [(a + b - 1) // 2 for a, b in reversed(bounds)]
    return _distinct(s.index[mids])


def diverse(s: Scan, k):
    """Greedy farthest-point sampling in thumbnail space, starting from the first frame."""
    x = _features(s)
    chosen = [0]
    d = np.linalg.norm(x - x[0], axis=1)
    while len(chosen) < min(k, len(x)):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(x - x[i], axis=1))
    return _distinct(s.index[sorted(chosen)])




def _slices(s: Scan, k):
    """Thumbnail positions split into k equal time slices."""
    edges = np.linspace(0, len(s.index), k + 1).round().astype(int)
    return [np.arange(edges[j], max(edges[j + 1], edges[j] + 1)).clip(0, len(s.index) - 1) for j in range(k)]


def uniform_stable(s: Scan, k):
    """In each of k equal time slices, the frame where the scene is stillest (least motion blur). Only the
    central half of each slice is searched, so neighbouring picks can't bunch up at a slice boundary."""
    u = s.unsteadiness
    mids = [sl[len(sl) // 4 : max(len(sl) - len(sl) // 4, len(sl) // 4 + 1)] for sl in _slices(s, k)]
    return _distinct(s.index[[sl[np.argmin(u[sl])] for sl in mids]])




def segments_stable(s: Scan, k):
    """Kernel temporal segmentation as in `segments`, but the stillest frame of each segment instead of its
    middle, so each visual state is shown without blur."""
    mids = segments(s, k)
    pos = {int(i): j for j, i in enumerate(s.index)}
    u = s.unsteadiness
    # recover the segment bounds from the midpoints: halfway between neighbouring midpoints
    m = [pos[i] for i in mids]
    bounds = [0] + [(a + b + 1) // 2 for a, b in zip(m, m[1:])] + [len(s.index)]
    return _distinct(s.index[[a + int(np.argmin(u[a:b])) for a, b in zip(bounds, bounds[1:]) if b > a]])


def stabilized(s: Scan, crop=0.12, max_step=4.0):
    """The scan with the camera's own movement taken out, for handheld clips. Each thumbnail is shifted back
    by the camera's cumulative translation since the first one (sub-pixel phase correlation between
    neighbours), then the borders are cropped so shifted-in edges don't count as change. Without this, shake
    raises every frame's motion score and a slow pan can look like a new scene. A step larger than
    `max_step` pixels (a hand sweeping through, not the camera) or a weak correlation counts as no movement."""
    t = s.thumbs.astype(np.float32)
    h, w = t.shape[1:]
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    total, shifts = np.zeros(2), [np.zeros(2)]
    for a, b in zip(t, t[1:]):
        (dx, dy), response = cv2.phaseCorrelate(a.copy(), b.copy(), win)  # it windows its inputs in place
        if response > 0.05 and np.hypot(dx, dy) <= max_step:
            total = total + (dx, dy)
        shifts.append(total.copy())
    cy, cx = int(round(h * crop)), int(round(w * crop))
    out = [cv2.warpAffine(img, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)[cy:h - cy, cx:w - cx]
           for img, (dx, dy) in zip(t, shifts)]
    return Scan(total=s.total, fps=s.fps, index=s.index, thumbs=np.stack(out))


def segments_stable_mc(s: Scan, k):
    """`segments_stable` on the stabilized scan: scenes and stillness measured with camera shake removed."""
    return segments_stable(stabilized(s), k)


def hybrid(s: Scan, k):
    """Half the budget as uniform anchors (so no stretch of the clip is skipped), the other half at motion
    quantiles (so busy moments get extra frames). A motion pick that lands in the same uniform slice as
    an anchor and within a quarter-slice of it moves to the highest-motion thumbnail of that slice that
    is farther away, so the two halves don't duplicate each other."""
    a = uniform(s.total, k // 2)
    picks = motion(s, k - k // 2)
    slice_len = s.total / max(k // 2, 1)
    m = s.motion
    out = list(a)
    for p in picks:
        if min(abs(p - x) for x in out) >= slice_len / 4:
            out.append(p)
            continue
        far = [j for j, i in enumerate(s.index) if min(abs(i - x) for x in out) >= slice_len / 4
               and abs(i - p) <= slice_len / 2]
        out.append(int(s.index[max(far, key=lambda j: m[j])]) if far else p)
    return _distinct(out)


SELECTORS = {"uniform", "uniform_stable", "motion", "segments",
             "segments_stable", "segments_stable_mc", "diverse", "hybrid"}


def valid_selector(name):
    base = name.split("/")[0]
    if base not in SELECTORS:
        raise ValueError(name)
    return name
HEADER_ONLY = {"uniform"}


def select(path, method, k, stride=3):
    """Return (frame indices, Scan or None). Uniform selectors need only the header, so they skip the scan.

    "name/N.p" is one interleaved part of a larger selection: pick N frames with `name`, then keep every
    (N/k)-th starting at position p. "segments_stable/8.0" and "/8.1" are the two 4-frame halves of the
    8 scene-aware frames, so two 4-frame looks together see exactly the 8-frame selection."""
    if "/" in method:
        base, spec = method.split("/")
        n, part = (int(x) for x in spec.split("."))
        idx, s = select(path, base, n, stride)
        return idx[part :: max(n // k, 1)][:k], s
    if method == "uniform":
        return uniform(probe(path)[0], k), None
    s = scan(path, stride)
    fn = {"motion": motion, "segments": segments, "diverse": diverse, "uniform_stable": uniform_stable,
          "segments_stable": segments_stable, "segments_stable_mc": segments_stable_mc, "hybrid": hybrid}[method]
    return fn(s, k), s


def downscale(frames, short_side):
    """Simulate a lower-resolution video: shrink frames so the short side is `short_side` px (0 = as is)."""
    if not short_side or min(frames.shape[1:3]) <= short_side:
        return frames
    h, w = frames.shape[1:3]
    f = short_side / min(h, w)
    size = (int(round(w * f)), int(round(h * f)))
    return np.stack([cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in frames])


# ---------------------------------------------------------------- views


def roi_box(s: Scan, width, height, frac=0.92, margin=0.2, min_side=0.5):
    """Square box (x0, y0, side) in pixels of a width x height decoded frame, around where the clip moves.

    A pixel's activity is its mean absolute frame-to-frame change. Active pixels are those above both the
    `frac` quantile and three times the median activity (the noise level). The box spans the 5th-95th
    percentile of their coordinates, grows by `margin` on each side, is made square, is at least `min_side`
    of the frame's short side, and is clamped inside the frame. With no clear motion it is the centre square."""
    act = s.diffs.mean(axis=0)
    ys, xs = np.nonzero((act >= np.quantile(act, frac)) & (act > 3 * np.median(act)))
    th, tw = act.shape
    if len(xs) < 4:
        xs, ys = np.array([0, tw - 1]), np.array([0, th - 1])
    sx, sy = width / tw, height / th
    x0, x1 = np.percentile(xs, [5, 95]) * sx
    y0, y1 = np.percentile(ys, [5, 95]) * sy
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    side = int(min(max(side, min_side * min(width, height)), min(width, height)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx = int(np.clip(cx - side / 2, 0, width - side))
    by = int(np.clip(cy - side / 2, 0, height - side))
    return bx, by, side


def _clahe(x):
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _sharpen(x, sigma=1.5, amount=1.0):
    blur = cv2.GaussianBlur(x, (0, 0), sigma)
    return cv2.addWeighted(x, 1 + amount, blur, -amount, 0)


def _number(x, n):
    """Draw n in a white box with a black digit, about a sixth of the short side tall (at least ~50 px once the
    processor squashes the frame to 512x512)."""
    x = x.copy()
    h, w = x.shape[:2]
    size = max(h, w) / 6  # the long side shrinks most when squashed, so size by it
    scale = size / 30
    text = str(n)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(int(scale * 2), 2))
    pad = int(size * 0.2)
    cv2.rectangle(x, (0, 0), (tw + 2 * pad, th + 2 * pad), (255, 255, 255), -1)
    cv2.putText(x, text, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(int(scale * 2), 2), cv2.LINE_AA)
    return x


def spotlight_mask(s: Scan, width, height, floor=0.5):
    """Per-pixel brightness factor in [floor, 1]: 1 where the clip moves, `floor` where it is still. From the
    same thumbnail differences as roi_box, normalised to the 95th percentile and smoothed."""
    act = s.diffs.mean(axis=0)
    act = np.clip((act - np.median(act)) / (np.percentile(act, 95) - np.median(act) + 1e-6), 0, 1)
    act = cv2.GaussianBlur(act.astype(np.float32), (0, 0), 2)
    act = act / (act.max() + 1e-6)
    m = cv2.resize(act, (width, height), interpolation=cv2.INTER_LINEAR)
    return floor + (1 - floor) * m


def apply_view(frames, view, box=None):
    """frames: (k, H, W, 3) uint8. Returns frames the processor can resize to 512x512 without distortion
    (pad, roi), processed (contrast, sharpen, number) or unchanged (squash)."""
    if view == "squash":
        return frames
    if view == "contrast":
        return np.stack([_clahe(x) for x in frames])
    if view == "sharpen":
        return np.stack([_sharpen(x) for x in frames])
    if view == "number":
        return np.stack([_number(x, j + 1) for j, x in enumerate(frames)])
    if view == "spotlight":
        return (frames.astype(np.float32) * box[..., None]).round().clip(0, 255).astype(np.uint8)
    if view == "pad":
        k, h, w, _ = frames.shape
        side = max(h, w)
        out = np.full((k, side, side, 3), 0, np.uint8)
        y, x = (side - h) // 2, (side - w) // 2
        out[:, y : y + h, x : x + w] = frames
        return out
    if view == "roi":
        x, y, side = box
        return np.ascontiguousarray(frames[:, y : y + side, x : x + side])
    raise ValueError(view)


VIEWS = {"squash", "pad", "roi", "contrast", "sharpen", "number", "spotlight"}
