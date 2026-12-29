"""CPU baselines for a normal-sampled CT slab (row, column, depth).

Offsets are in sampled depth voxels. Depth is odd, with zero at its center.
Defaults assume ~2.5 CT voxels per row and column and unit depth sampling.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def _signal(ct):
    volume = np.asarray(ct, dtype=np.float32)
    if (
        volume.ndim != 3
        or min(volume.shape) < 1
        or volume.shape[-1] < 3
        or volume.shape[-1] % 2 != 1
        or not np.isfinite(volume).all()
    ):
        raise ValueError("Expected a finite 3D slab with an odd depth >= 3")
    smooth = gaussian_filter(volume, (0.6, 0.9, 1.4), mode="nearest")
    a, b = np.percentile(smooth, (5, 99))
    return ((smooth - a) / max(b - a, 1e-6)).astype(np.float32)


def nearest(ct):
    """Nearest bright depth maximum per ray. No peak means no adjustment.

    Returns (rows, columns) signed offsets. For an anchored comparison,
    copy for each direction and zero the corresponding first or last row.
    """
    s = _signal(ct)
    mid = s.shape[-1] // 2
    z = np.arange(1, s.shape[-1] - 1) - mid
    center = s[..., 1:-1]
    peaks = (
        (center >= 0.45)
        & (center >= s[..., :-2])
        & (center >= s[..., 2:])
        & ((center > s[..., :-2]) | (center > s[..., 2:]))
    )
    # Resolve ties in distance with the brighter peak.
    score = np.where(peaks, np.abs(z) - 0.25 * np.clip(center, 0, 1), np.inf)
    return np.where(peaks.any(-1), z[score.argmin(-1)], 0).astype(np.float32)


def _walk(s):
    h, w, d = s.shape
    z = np.arange(d, dtype=np.float32) - d // 2
    depth = np.zeros((h, w), np.float32)
    speed = np.zeros(w, np.float32)
    for i in range(1, h):
        prev = depth[i - 1]
        predicted = prev + 0.75 * speed
        # One greedy decision per column. No backtracking or target end.
        score = s[i] - 0.015 * (z - predicted[:, None]) ** 2
        score[np.abs(z - prev[:, None]) > 5] = -np.inf
        peak = z[score.argmax(axis=1)]
        # Lateral smoothing shares motion among adjacent rays.
        motion = gaussian_filter1d(peak, 0.9, mode="nearest") - prev
        depth[i] = prev + motion.clip(-5, 5)
        speed = 0.4 * speed + 0.6 * (depth[i] - prev)
    return depth


def trace(ct):
    """Two independent greedy walks from depth zero at opposite rows.

    Returns (2, rows, columns) signed offsets, first anchored at row 0,
    second at row -1. Both are indexed in the original row order.
    """
    s = _signal(ct)
    return np.stack((_walk(s), _walk(s[::-1])[::-1]))


def independent(row):
    """Heun integration along each column, retaining CT tensor pooling."""
    height, width, depth = row.shape
    mid = depth // 2
    z = np.full((height, width), mid, dtype=np.float32)
    col = np.arange(width)

    def read(i, at):
        k = np.floor(at).astype(int).clip(0, depth - 2)
        t = at - k
        return (1 - t) * row[i, col, k] + t * row[i, col, k + 1]

    for i in range(1, height):
        base = z[i - 1]
        dy = read(i - 1, base)
        nxt = (base + dy).clip(0, depth - 1)
        z[i] = (base + 0.5 * (dy + read(i, nxt))).clip(1, depth - 2)
    return z - mid
