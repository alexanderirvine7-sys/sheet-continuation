"""Two edge-seeded continuations with a conservative patch export policy."""

import numpy as np
from .flow import trace
from .validate import check, between


def solve(xyz, n, ct, pitch=2.5, *, adaptive=False):
    """Return raw depths, candidate vertices and reasons to withhold export.

    Depth sign is arbitrary. Consistent ordering along all sampled normals
    matters. Sheet number and orientation are not provided by this method.
    """
    if (
        xyz.ndim != 3
        or xyz.shape[0] != 113
        or xyz.shape[1] < 65
        or (xyz.shape[1] - 1) % 8
        or xyz.shape[-1] != 3
        or n.shape != xyz.shape
        or ct.shape != (*xyz.shape[:2], 157)
    ):
        raise ValueError("Expected a 113 x (8k+1) chart, k >= 8, with 157 CT samples per normal")
    if not np.isfinite(xyz).all() or not np.allclose(np.linalg.norm(n, axis=2), 1, atol=1e-5):
        raise ValueError("Expected finite coordinates and unit normals")
    if not 0 <= ct.min() <= ct.max() <= 255:
        raise ValueError("Expected CT values in [0,255]")
    info = {}
    if adaptive:
        from .adaptive import trace as adaptive_trace

        depths, info = adaptive_trace(ct, pitch)
    else:
        depths = trace(ct, pitch=pitch)
    # Check geometry at the precision we will actually write.
    points = (xyz[::4, ::4] + depths[:, ::4, ::4, None] * n[::4, ::4]).astype("f4")
    gap = depths[1] - depths[0]
    median = float(np.median(gap))
    least = float(np.min(gap * (1 if median >= 0 else -1)))
    peak = float(np.max(np.abs(depths)))
    reasons = []
    if abs(median) < 10:
        reasons.append("Insufficient separation")
    if adaptive and info["shared_gap"] * np.sign(median) < 10:
        reasons.append("Insufficient support from pooled CT motion")
    if least < 1:
        reasons.append("Overlapping or touching paths")
    if peak >= 75:
        reasons.append("Search limit reached")
    geometry = [check(p) for p in points]
    if not all(g["ok"] for g in geometry):
        reasons.append("Fold or self-contact")
    contacts = between(*points)
    if contacts:
        reasons.append("Contact between meshes")
    return (
        depths,
        points,
        dict(
            export=not reasons,
            reasons=reasons,
            median_gap=median,
            minimum_gap=least,
            peak_shift=peak,
            geometry=geometry,
            contacts=contacts,
            pitch=pitch,
            **info,
        ),
    )
