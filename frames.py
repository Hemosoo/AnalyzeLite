"""Frame selection: decide which k frames of a clip the model sees, and how each frame is framed.

Selectors (all return k frame indices in time order):
    uniform   the centre of each of k equal time slices (the baseline)
    motion    frames spaced evenly along cumulative motion, so they cluster where things move
    segments  split the clip into k visually homogeneous segments (kernel temporal segmentation,
              dynamic programming) and take the middle frame of each: one frame per "state"
    diverse   greedy farthest-point sampling in thumbnail space: the k most mutually different frames

Views (how a selected frame is cropped before the model resizes it to 512x512):
    squash    the full frame, squashed to a square by the processor (the baseline)
    pad       the full frame letterboxed to a square, so shapes aren't distorted
    roi       a square crop around the region that moves during the clip, so small objects get more pixels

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


def scan(path, stride=3):
    """Decode every frame, keep a grey thumbnail of every `stride`-th one."""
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
    return Scan(total=total, fps=fps, index=np.array(index), thumbs=np.stack(thumbs))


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


SELECTORS = {"uniform", "motion", "segments", "diverse"}


def select(path, method, k, stride=3):
    """Return (frame indices, Scan or None). Uniform needs only the header, so it skips the scan."""
    if method == "uniform":
        return uniform(probe(path)[0], k), None
    s = scan(path, stride)
    return {"motion": motion, "segments": segments, "diverse": diverse}[method](s, k), s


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


def apply_view(frames, view, box=None):
    """frames: (k, H, W, 3) uint8. Returns frames the processor can resize to 512x512 without distortion
    (pad, roi) or unchanged (squash)."""
    if view == "squash":
        return frames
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


VIEWS = {"squash", "pad", "roi"}
