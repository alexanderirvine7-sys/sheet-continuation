"""Continue a local papyrus sheet along the two axes of a rectified CT slab.

Assumes the depth direction is approximately normal to the sheets and the
stated pitch (default 2.5) gives the distance between rows and columns, in
units of a depth sample. Estimated depths are not winding labels.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def _flows(ct, pitch):
    """Find the depth slopes from two projected CT gradient tensors."""
    image = gaussian_filter(ct, (2.0 / pitch, 2.0 / pitch, 2.0))
    dy, dx, dz = np.gradient(image)
    sigma = (5.0 / pitch, 5.0 / pitch, 5.0)
    e = gaussian_filter(dz * dz, sigma)

    def slope(u):
        # Structure tensor [[a, b], [b, e]] in scan-distance units.
        # The major eigenvector is the putative sheet normal. Its
        # negative component ratio is the tangent slope.
        a = gaussian_filter(u * u, sigma) / pitch**2
        b = gaussian_filter(u * dz, sigma) / pitch
        delta = e - a
        gap = np.hypot(delta, 2.0 * b)
        # Suppress unreliable estimates in dark and near-vertical areas.
        den = np.maximum(0.08 * (a + e), delta + gap + 1.0)
        return np.clip(-2.0 * b * pitch / den, -1.4 * pitch, 1.4 * pitch)

    return slope(dy), slope(dx)


def _follow(row, col, width):
    """Transport the sheet from the supplied first row by Heun integration."""
    h, w, depth = row.shape
    j = np.arange(w)
    center = depth // 2
    offset = np.full((h, w), center, dtype=np.float32)

    def interp(field, i, z):
        k = z.astype(np.int32).clip(0, depth - 2)
        t = z - k
        return field[i, j, k] * (1 - t) + field[i, j, k + 1] * t

    for i in range(1, h):
        old = offset[i - 1]
        f = interp(row, i - 1, old)
        guess = (old + f).clip(0, depth - 1)
        now = (old + 0.5 * (f + interp(row, i, guess))).clip(1, depth - 2)

        # Integrate the estimated transverse slope to form a shape prior.
        # Smooth the residual to spread depth evidence across columns
        # while allowing the surface to bend.
        dx = interp(col, i, now)
        shape = np.r_[0, np.cumsum(0.5 * (dx[1:] + dx[:-1]))]
        now = shape + gaussian_filter1d(now - shape, width)
        offset[i] = (0.98 * now + 0.02 * gaussian_filter1d(now, width)).clip(1, depth - 2)
    return offset - center


def trace(ct, pitch=2.5):
    """Return signed depth offsets [2,H,W] relative to the central sample.

    Input is a finite H x W x D slab in 8-bit CT intensity units. The
    first sheet starts at zero on row 0, the second on the final row.
    The two traces are independent and may follow a common sheet.
    """
    ct = np.asarray(ct, dtype=np.float32)
    if ct.ndim != 3 or min(ct.shape) < 3 or ct.shape[-1] % 2 != 1:
        raise ValueError("Expected H,W,D all >=3 with an odd depth")
    if not np.isfinite(ct).all() or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Expected finite CT and a positive finite pitch")
    row, col = _flows(ct, pitch)
    width = 40.0 / pitch
    return np.stack([_follow(row, col, width), _follow(-row[::-1], col[::-1], width)[::-1]])
