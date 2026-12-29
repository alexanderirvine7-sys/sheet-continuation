"""Local geometry checks for ordered (row, column, XYZ) TIFXYZ patches.

Count every contact between non-incident triangles, including coplanar overlap.
Each complete quad uses its NW to SE diagonal. A reversal is a turn of >=90
degrees between oriented triangle normals across a shared edge. Check the
other diagonal within each quad too. A sharp real crease can trigger a warning.
These are numerical checks on one patch, not proof of sheet identity, global
orientation, or injectivity of an interpolating spline between samples.
"""

import numpy as np
from scipy.spatial import cKDTree


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _contacts(a, b, eps):
    """Vectorized separating-axis test for pairs of nondegenerate triangles."""
    ea = np.roll(a, -1, axis=1) - a
    eb = np.roll(b, -1, axis=1) - b
    na = np.cross(ea[:, 0], ea[:, 1])[:, None]
    nb = np.cross(eb[:, 0], eb[:, 1])[:, None]
    cross = np.cross(ea[:, :, None], eb[:, None, :]).reshape(len(a), 9, 3)
    # In-plane edge normals handle coplanar pairs, including disjoint pairs
    # with overlapping axis-aligned boxes. A zero axis cannot separate.
    axes = np.concatenate((na, nb, cross, np.cross(na, ea), np.cross(nb, eb)), axis=1)
    origin = a[:, :1]
    pa = (a - origin) @ axes.swapaxes(1, 2)
    pb = (b - origin) @ axes.swapaxes(1, 2)
    gap = np.maximum(pa.min(1) - pb.max(1), pb.min(1) - pa.max(1))
    return np.all(gap <= eps * np.linalg.norm(axes, axis=2), axis=1)


def _intersections(t, ids, eps, split=None):
    if len(t) < 2:
        return 0
    lo, hi = t.min(axis=1), t.max(axis=1)
    center = (lo + hi) * 0.5
    radius = np.linalg.norm(hi - lo, axis=1).max() + np.sqrt(3) * eps
    pairs = cKDTree(center).query_pairs(radius, output_type="ndarray")
    n = 0
    for start in range(0, len(pairs), 8192):
        i, j = pairs[start : start + 8192].T
        mask = np.all((lo[i] <= hi[j] + eps) & (lo[j] <= hi[i] + eps), 1)
        if split is None:
            mask &= ~(ids[i, :, None] == ids[j, None, :]).any(axis=(1, 2))
        else:
            mask &= (i < split) != (j < split)
        if mask.any():
            n += int(_contacts(t[i[mask]], t[j[mask]], eps).sum())
    return n


def between(xyz_a, xyz_b):
    """Count touching triangle pairs between two complete patches.

    Run only after both individual checks pass. Touching in the scan may be
    real and does not by itself imply an error in the two surfaces.
    """
    triangles = []
    for xyz in (xyz_a, xyz_b):
        p = np.asarray(xyz, dtype=np.float64)
        if p.ndim != 3 or p.shape[2] != 3 or min(p.shape[:2]) < 2:
            raise ValueError("expected an H x W x 3 array with H,W >= 2")
        if not np.isfinite(p).all() or np.any(np.all(p == -1, axis=-1)):
            raise ValueError("expected two complete patches")
        corners = np.stack((p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]), axis=2)
        triangles.append(corners[:, :, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3, 3))
    t = np.concatenate(triangles)
    size = np.linalg.norm(np.roll(t, 1, axis=1) - t, axis=2).max()
    return _intersections(t, None, max(size, 1e-12) * 1e-9, len(triangles[0]))


def check(xyz):
    """Report triangle-pair counts and local orientation warnings as JSON data.

    For complete local patches. Non-finite or (-1,-1,-1) vertices cause an
    abstention. Other cells are still checked. No vertex is modified.
    """
    p = np.asarray(xyz, dtype=np.float64)
    if p.ndim != 3 or p.shape[2] != 3 or min(p.shape[:2]) < 2:
        raise ValueError("expected an H x W x 3 array with H,W >= 2")
    h, w = p.shape[:2]
    p = p.reshape(-1, 3)
    ok = np.isfinite(p).all(1) & ~np.all(p == -1, axis=1)
    nw = np.arange(h * w).reshape(h, w)[:-1, :-1].ravel()
    cells = nw[:, None] + np.array([0, 1, w + 1, w])
    cells = cells[ok[cells].all(1)]
    ids = cells[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3)
    t = p[ids]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    # Use relative tolerances, with scale set by the longest retained edge.
    size = np.linalg.norm(np.roll(t, 1, axis=1) - t, axis=2).max(initial=0)
    eps = max(size, 1e-12) * 1e-9
    area = np.linalg.norm(normal, axis=1)
    valid = area > eps * size
    contacts = _intersections(t[valid], ids[valid], eps)

    edges = np.sort(np.stack((ids, np.roll(ids, -1, axis=1)), axis=2), axis=2)
    edges = edges.reshape(-1, 2)
    keys = edges[:, 0] * np.int64(h * w) + edges[:, 1]
    order = np.argsort(keys)
    shared = np.flatnonzero(np.diff(keys[order]) == 0)
    i, j = order[shared] // 3, order[shared + 1] // 3
    flipped = (_dot(normal[i], normal[j]) <= 0) & valid[i] & valid[j]
    # On the alternate diagonal, compare normals of triangles 123 and 301.
    a, b, c, d = p[cells].transpose(1, 0, 2)
    n1, n2 = np.cross(c - b, d - b), np.cross(a - d, b - d)
    alt = (_dot(n1, n2) <= 0) | (np.linalg.norm(n1, axis=1) <= eps * size)
    alt |= np.linalg.norm(n2, axis=1) <= eps * size
    warnings = dict(
        invalid_vertices=int((~ok).sum()),
        degenerate_triangles=int((~valid).sum()),
        reversed_edges=int(flipped.sum()),
        alternate_diagonal_warnings=int(alt.sum()),
        intersections=contacts,
    )
    return dict(ok=bool(len(t)) and not any(warnings.values()), triangles=len(t), **warnings)
