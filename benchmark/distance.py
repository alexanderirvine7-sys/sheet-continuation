"""Measure Cartesian distances to complete bilinear cells of a VOLUTA TIFXYZ.

All coordinates and distances use level-zero voxels. A trusted result means
all four corners of every tied closest cell have mark 1. It is a property of
the reference, not of the match quality. Test distance separately.
"""

from pathlib import Path
import numpy as np
import tifffile
from scipy.spatial import cKDTree


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _index(grid, marks, valid):
    # Every patch is in its corners' convex hull. Bin by enclosing radius
    # so large outliers don't inflate all the query balls.
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    ids = np.flatnonzero(ok.ravel()).astype(np.int32)
    if not len(ids):
        raise ValueError("No complete reference cells")
    stride = grid.shape[1]
    ids += ids // (stride - 1)
    shifts = (0, 1, stride, stride + 1)
    flat = grid.reshape(-1, 3)
    center = sum(flat[ids + j].astype(float) for j in shifts) / 4
    radius = np.zeros(len(ids))
    for j in shifts:
        d = flat[ids + j] - center
        radius = np.maximum(radius, _dot(d, d))
    bins = np.ceil(np.log2(np.maximum(np.sqrt(radius), 1)))
    groups = []
    for b in np.unique(bins):
        keep = bins == b
        tree = cKDTree(center[keep], balanced_tree=False, compact_nodes=False)
        groups.append((tree, ids[keep], float(np.sqrt(radius[keep].max()))))
    return flat, np.ravel(marks) == 1, np.array(shifts), groups


def load(path):
    """Read once per reference turn. Missing marks count as untrusted."""
    folder = Path(path)
    grid = np.stack([tifffile.imread(folder / f"{k}.tif") for k in "xyz"], -1)
    if grid.ndim != 3:
        raise ValueError("Expected one 2D plane per axis")
    valid = np.all(np.isfinite(grid) & (grid > 0), -1)
    if (folder / "mask.tif").exists():
        mask = tifffile.imread(folder / "mask.tif")
        if mask.shape != valid.shape:
            raise ValueError("Mask shape mismatch")
        valid &= mask == 255
    marks = (
        tifffile.imread(folder / "mark.tif")
        if (folder / "mark.tif").exists()
        else np.zeros_like(valid)
    )
    if marks.shape != valid.shape:
        raise ValueError("Mark shape mismatch")
    return _index(grid, marks, valid)


def _segment(a, b):
    # Squared distance from origin to a + t b, including both endpoints.
    t = np.clip(-_dot(a, b) / np.maximum(_dot(b, b), 1e-30), 0, 1)
    r = a + t[:, None] * b
    return _dot(r, r)


def _roots(a, b, c, d):
    # At an interior minimum r=a+c*v, t=b+d*v and u=-(r.t)/(t.t).
    # Substitute in (r+u*t).(c+u*d)=0 and multiply by (t.t)^2.
    # Evaluate all real roots on [0,1]. Collapsed rulings touch the edges.
    rc = np.column_stack((_dot(a, c), _dot(c, c)))
    tt = np.column_stack((_dot(b, b), 2 * _dot(b, d), _dot(d, d)))
    rt = np.column_stack((_dot(a, b), _dot(a, d) + _dot(c, b), _dot(c, d)))

    def mul(x, y):
        out = np.zeros((len(x), x.shape[1] + y.shape[1] - 1))
        for k in range(x.shape[1]):
            out[:, k : k + y.shape[1]] += x[:, k, None] * y
        return out

    coef = (
        mul(rc, mul(tt, tt))
        - mul(rt[:, 1:] * [1, 2], mul(rt, tt))
        + mul(tt[:, 1:] * [0.5, 1], mul(rt, rt))
    )
    deg = np.max(
        np.where(abs(coef) > 1e-14 * abs(coef).max(1, keepdims=True), np.arange(6), 0), axis=1
    )
    out = np.full(len(a), np.inf)
    for n in range(1, 6):
        ix = np.flatnonzero(deg == n)
        if not ix.size:
            continue
        comp = np.zeros((len(ix), n, n))
        comp[:, 1:, :-1] = np.eye(n - 1)
        comp[:, 0, :] = -coef[ix, :n][:, ::-1] / coef[ix, n, None]
        v = np.linalg.eigvals(comp).real
        # Extra real parts of complex roots are feasible samples as well.
        i, j = np.where((v >= 0) & (v <= 1))
        f, z = ix[i], v[i, j, None]
        sq = _segment(a[f] + c[f] * z, b[f] + d[f] * z)
        np.minimum.at(out, f, sq)
    return out


def _sq(q):
    """Distance squared to each query-relative quad in order 00,01,10,11."""
    a, p, t, e = q.transpose(1, 0, 2)
    b, c, d = p - a, t - a, e - p - t + a
    b1, c1 = e - t, e - p
    best = np.minimum.reduce([_segment(a, b), _segment(a, c), _segment(t, b1), _segment(p, c1)])
    # The diagonal Hessian terms have exact lower bounds over the square.
    # The mixed term is bilinear, hence its maximum magnitude is at a corner.
    mix = _dot(b, c) + _dot(a, d)
    h, k, l = 2 * _dot(b, d), 2 * _dot(c, d), 2 * _dot(d, d)
    m = np.maximum.reduce([abs(mix), abs(mix + h), abs(mix + k), abs(mix + h + k + l)])
    convex = _segment(b, d) * _segment(c, d) > m * m + 1e-10
    u = v = np.full(len(a), 0.5)
    for _ in range(6):
        x, y = b + v[:, None] * d, c + u[:, None] * d
        r = a + u[:, None] * x + v[:, None] * c
        f, g = _dot(x, r), _dot(y, r)
        uu, vv, uv = _dot(x, x), _dot(y, y), _dot(x, y) + _dot(d, r)
        det = np.maximum(uu * vv - uv**2, 1e-20)
        u = (u - (vv * f - uv * g) / det).clip(0, 1)
        v = (v - (uu * g - uv * f) / det).clip(0, 1)
    x, y = b + v[:, None] * d, c + u[:, None] * d
    r = a + u[:, None] * x + v[:, None] * c
    best = np.minimum(best, _dot(r, r))
    # Strict convexity and a converged interior solution, or an edge with
    # the correct derivative sign, suffice. Otherwise solve the polynomial.
    f, g = _dot(x, r), _dot(y, r)

    def opt(z, grad):
        return (abs(grad) < 1e-8) | ((z == 0) & (grad >= 0)) | ((z == 1) & (grad <= 0))

    redo = ~(convex & opt(u, f) & opt(v, g))
    if redo.any():
        sq = _roots(a[redo], b[redo], c[redo], d[redo])
        best[redo] = np.minimum(best[redo], sq)
    return best


def _batch(x, surface):
    grid, good, shifts, groups = surface
    # Every center lies on the patch, so distance to nearest center bounds
    # the answer from above. Include every cell that could improve that bound.
    hi = np.minimum.reduce([tree.query(x)[0] for tree, _, _ in groups])
    best = np.full(len(x), np.inf)
    bad = best.copy()
    for tree, ids, radius in groups:
        rows = tree.query_ball_point(x, np.minimum(hi, np.sqrt(best)) + radius + 1e-7)
        count = np.fromiter(map(len, rows), dtype=int, count=len(x))
        if count.sum() == 0:
            continue
        i = np.repeat(np.arange(len(x)), count)
        h = np.concatenate(rows).astype(np.intp)
        for start in range(0, len(i), 16384):
            idx = slice(start, start + 16384)
            ii = i[idx]
            nodes = ids[h[idx], None] + shifts
            q = grid[nodes] - x[ii, None, :]
            a = np.maximum(np.maximum(q.min(1), -q.max(1)), 0.0)
            keep = _dot(a, a) <= np.minimum(hi[ii] ** 2, best[ii]) + 1e-7
            if not keep.any():
                continue
            ii = ii[keep]
            sq = _sq(q[keep])
            np.minimum.at(best, ii, sq)
            unsafe = ~good[nodes[keep]].all(-1)
            np.minimum.at(bad, ii[unsafe], sq[unsafe])
    dist = np.sqrt(best)
    return dist, np.sqrt(bad) > dist + 1e-7


def distances(xyz, surface):
    """Return (distance, trusted) for arbitrary XYZ [...,3] voxel coordinates.

    Nonfinite queries and the TIFXYZ sentinel (-1,-1,-1) get inf, False.
    Only complete quads are considered. Compare turns independently.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim < 1 or xyz.shape[-1] != 3:
        raise ValueError("Expected XYZ vectors")
    x = xyz.reshape(-1, 3)
    d, trusted = np.full(len(x), np.inf), np.zeros(len(x), bool)
    valid = np.flatnonzero(np.isfinite(x).all(1) & ~(x == -1).all(1))
    for j in range(0, len(valid), 1024):
        ids = valid[j : j + 1024]
        d[ids], trusted[ids] = _batch(x[ids], surface)
    return d.reshape(xyz.shape[:-1]), trusted.reshape(xyz.shape[:-1])
