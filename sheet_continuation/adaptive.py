"""Blend two independent transports with a common displacement estimate.

This experimental estimator is for 113 x 65 local patches. The two surfaces
can share a local warp where independent propagation poorly fits the measured
slopes. No reference turn information or model weights are used.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import dctn, idctn
from .flow import _flows, _follow


def project(dy, dx):
    """Least squares fit to gradients on edges with row zero fixed at zero.

    The other three sides are free. Reflecting the divergence oddly about
    the fixed row gives a rectangular Neumann problem. Its DCT solution
    restricted to the positive half has the required zero boundary.
    """
    height, width = dy.shape[0] + 1, dy.shape[1]
    b = np.zeros((height, width), np.float64)
    b[1:] += dy
    b[:-1] -= dy
    b[:, 1:] += dx
    b[:, :-1] -= dx
    b[0] = 0
    ext = np.concatenate((-b[:0:-1], b))

    def eigen(n):
        return 2 - 2 * np.cos(np.pi * np.arange(n) / n)

    denom = eigen(len(ext))[:, None] + eigen(width)[None, :]
    denom[0, 0] = 1
    result = idctn(dctn(ext) / denom)[height - 1 :]
    result[0] = 0
    return result


def integrate(r, c):
    return project((r[:-1] + r[1:]) * 0.5, (c[:, :-1] + c[:, 1:]) * 0.5)


def pooled(ct, pitch):
    """Estimate a single motion layer by integrating pooled structure tensors."""
    s = 2.0 / pitch
    dy, dx, dz = np.gradient(gaussian_filter(ct, (s, s, 2.0)))
    depths = np.arange(ct.shape[-1]) - ct.shape[-1] // 2
    w = np.exp(-0.5 * (depths / 16.0) ** 2)

    def average(q):
        return gaussian_filter(q @ w, 5.0 / pitch)

    e = average(dz * dz)

    def slope(u):
        a = average(u * u) / pitch**2
        b = average(u * dz) / pitch
        delta = e - a
        return np.clip(
            -2 * b * pitch / (delta + np.hypot(delta, 2 * b) + 1e-8), -1.4 * pitch, 1.4 * pitch
        )

    z = integrate(slope(dy), slope(dx))

    # Estimate each edge's level robustly on its outer quarter.
    # Fade the correction at the anchor so endpoints are exactly retained.
    def anchor(a):
        t = np.clip((np.arange(len(a)) - 12) / 20.0, 0, 1)
        return (a - np.median(a[:28], axis=0)) * (t * t * (3 - 2 * t))[:, None]

    return np.stack([anchor(z), anchor(z[::-1])[::-1]])


def at(field, z):
    y, x = np.ogrid[: z.shape[0], : z.shape[1]]
    depth = field.shape[-1]
    d = np.clip(z + depth // 2, 0, depth - 1)
    k = np.minimum(d.astype(np.int32), depth - 2)
    return field[y, x, k] * (1.0 - (d - k)) + field[y, x, k + 1] * (d - k)


def trace(ct, pitch=2.5):
    ct = np.asarray(ct, np.float32)
    if (
        ct.shape != (113, 65, 157)
        or not np.isfinite(ct).all()
        or not 0 <= ct.min() <= ct.max() <= 255
    ):
        raise ValueError("Expected a finite 113 x 65 x 157 slab in uint8 intensity units")
    if not np.isfinite(pitch) or not 1.5 <= pitch <= 3.5:
        raise ValueError("Expected a pitch in the range 1.5 to 3.5")
    row, col = _flows(ct, pitch)
    independent = []
    errors = []
    for sign in [1, -1]:
        r, c = sign * row[::sign], col[::sign]
        z = _follow(r, c, 40.0 / pitch)
        sy, sx = at(r, z), at(c, z)
        errors.extend(
            (
                np.mean(np.abs(np.gradient(z, axis=0) - sy)),
                np.mean(np.abs(np.gradient(z, axis=1) - sx)),
            )
        )
        independent.append(((z + integrate(sy, sx)) * 0.5)[::sign])
    residual = float(np.mean(errors))
    weight = float(np.clip((residual - 0.135) / 0.025, 0, 1))
    common = pooled(ct, pitch)
    gap = float(np.median(common[1] - common[0]))
    result = (1.0 - weight) * np.stack(independent) + weight * common
    return result, dict(slope_residual=residual, shared_weight=weight, shared_gap=gap)
