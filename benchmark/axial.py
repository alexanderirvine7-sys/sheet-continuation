"""Matched raw XY sections and plane intersections of the scored candidate meshes.

CT values are the original level-0 samples, without interpolation, windowing or
rotation. The first pixel's centre is (x0,y0,z). One image pixel spans one
voxel. Draw the returned relative XY segments at +0.5 pixel in edge coordinates.
"""

from pathlib import Path
import numpy as np
from sheet_continuation import core, volume
from benchmark import greedy
from benchmark.cases import alternative, catalog


def intersect(grid, z):
    """Intersect a NW-SE triangulation with z=constant. Return N x 2 x XY.

    Skip point contacts, missing triangles, and whole coplanar faces (no
    unique curve). Retain a plane-aligned edge of a noncoplanar face once.
    """
    p = np.asarray(grid, dtype=float)
    if p.ndim != 3 or p.shape[-1] != 3 or not np.isfinite(z):
        raise ValueError("Expected an XYZ grid and finite plane height")
    cells = np.stack((p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]), axis=2)
    f = cells.reshape(-1, 4, 3)[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3, 3)
    f = f[np.all(np.isfinite(f) & (f >= 0), axis=(1, 2))]
    # The longest z-span edge always intersects if the plane cuts a face.
    # The second edge is determined by the middle vertex.
    f = np.take_along_axis(f, np.argsort(f[:, :, 2], axis=1)[..., None], axis=1)
    a, b, c = f.transpose(1, 0, 2)
    use = (a[:, 2] <= z) & (c[:, 2] >= z) & (a[:, 2] != c[:, 2])
    a, b, c = a[use], b[use], c[use]

    def xy(left, right):
        t = (z - left[:, 2:]) / (right[:, 2:] - left[:, 2:])
        return left[:, :2] + t * (right[:, :2] - left[:, :2])

    start = xy(a, c)
    end = b[:, :2].copy()
    above = b[:, 2] > z
    below = b[:, 2] < z
    end[above] = xy(a[above], b[above])
    end[below] = xy(b[below], c[below])
    seg = np.stack((start, end), axis=1)
    seg = seg[np.linalg.norm(start - end, axis=1) > 1e-8]
    rev = (seg[:, 0, 0] > seg[:, 1, 0]) | (
        (seg[:, 0, 0] == seg[:, 1, 0]) & (seg[:, 0, 1] > seg[:, 1, 1])
    )
    seg[rev] = seg[rev, ::-1]
    return seg[np.unique(seg.round(8), axis=0, return_index=True)[1]]


def _read(site, root, raw, lo, hi):
    if raw is None:
        return volume._remote(site.volume, root / "chunks", lo, hi, 192 * 2**20)[0]
    raw = Path(raw)
    # A flat underscore-separated chunk cache may also contain .zarray.
    # Opening it as Zarr would silently return fill values for slash keys.
    flat = next(raw.glob("[0-9]*_[0-9]*_[0-9]*"), None)
    if flat is None and ((raw / ".zarray").exists() or (raw / "zarr.json").exists()):
        import zarr

        arr = zarr.open_array(str(raw), mode="r")
        if arr.dtype != np.uint8 or arr.ndim != 3 or (hi > arr.shape).any():
            raise ValueError("Expected matching uint8 ZYX level")
        return arr[tuple(map(slice, lo, hi))][0]
    # Optional raw local chunk cache: uncompressed 128 cubed uint8 files.
    z, y0, x0 = lo
    _, y1, x1 = hi
    out = np.empty((y1 - y0, x1 - x0), "u1")
    for i in range(y0 // 128, (y1 - 1) // 128 + 1):
        for j in range(x0 // 128, (x1 - 1) // 128 + 1):
            key = raw / f"{z // 128}_{i}_{j}"
            if key.stat().st_size != 128**3:
                raise ValueError(f"Invalid raw chunk {key}")
            chunk = np.memmap(key, dtype="u1", mode="r", shape=(128, 128, 128))
            r, c = i * 128, j * 128
            a, b = max(r, y0), max(c, x0)
            u, v = min(r + 128, y1), min(c + 128, x1)
            out[a - y0 : u - y0, b - x0 : v - x0] = chunk[z % 128, a - r : u - r, b - c : v - c]
    return out


def meshes(site, root):
    """Match benchmark.run exactly, including raw hypotheses before withholding."""
    with np.load(Path(root) / "cases" / f"{site.id}.npz") as data:
        x, n, ct = data["xyz"], data["n"], data["ct"]
    _, points, report = core.solve(x, n, ct, site.pitch)
    g = x[::4, ::4]
    walked = g + n[::4, ::4] * greedy.trace(ct)[:, ::4, ::4, None]
    grids = dict(guide=g[None].astype("f4"), greedy=walked.astype("f4"), continuation=points)
    other = alternative(site, root)
    if other is not None:
        grids["retrace"] = other.astype("f4")
    # All points used by the sampler are inside this common box.
    ends = np.stack([x - 78 * n, x + 78 * n]).reshape(-1, 3)
    low = np.floor(ends.min(0)).astype(int)
    high = np.ceil(ends.max(0)).astype(int) + 1
    return grids, report, low, high


def section(site, root, *, raw=None, z=None):
    """Return uint8[H,W], (x0,y0,z), method -> list of relative XY segment arrays.

    Pass a site ID or catalog entry. root is the benchmark cache directory.
    Use raw to override CT reads with a local Zarr level or raw chunk folder.
    Curves follow first and last anchor order. The guide has one curve.
    Rejected continuations are shown as diagnostics. Check sites.json before use.
    """
    root = Path(root)
    if isinstance(site, (int, np.integer)):
        site = catalog()[site]
    grids, _, low, high = meshes(site, root)
    if z is None:
        z = int(np.rint(grids["guide"][0, 14, 8, 2]))
    if not low[2] <= z < high[2] or int(z) != z:
        raise ValueError("Use an integer level-0 slice within the sampled region")
    z = int(z)
    traces = {key: [intersect(q, z) for q in group] for key, group in grids.items()}
    edges = np.concatenate([v for group in traces.values() for v in group])
    if not len(edges):
        raise ValueError("No intersections at requested plane")
    xy = edges.reshape(-1, 2)
    start, end = xy.min(0), xy.max(0)
    span = int(max(128, np.ceil(max(end - start)) + 33))
    # A matched square crop with 16 voxels of context if available. Keep
    # everything inside the original cached CT chunks, even near a boundary.
    lower = low[:2] // 128 * 128
    upper = ((high[:2] - 1) // 128 + 1) * 128
    corner = np.floor((start + end - span + 1) / 2).astype(int)
    corner = np.clip(corner, lower, np.maximum(lower, upper - span))
    far = np.minimum(corner + span, upper)
    if (start < corner).any() or (end >= far).any():
        raise ValueError("Section falls outside original CT cache")
    x0, y0 = map(int, corner)
    x1, y1 = map(int, far)
    img = _read(site, root, raw, np.array([z, y0, x0]), np.array([z + 1, y1, x1]))
    return img, (x0, y0, z), {k: [s - corner for s in group] for k, group in traces.items()}
