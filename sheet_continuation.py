"""Sheet Continuation. Trace two competing surfaces in local papyrus CT.

Run python sheet_continuation.py --demo --out trial to try PHerc. 139.
The demo downloads public Vesuvius Challenge data. See README.md for
data terms, sources, performance limits and custom input instructions.

Copyright (c) 2026 Sheet Continuation contributors. MIT license.
Developed and tested with OpenAI Codex and 50 AI subagents.
"""

import argparse
import hashlib
import json
import math
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import requests
import tifffile
from scipy.fft import dctn, idctn
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

# Local path transport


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


# Locate an XYZ report on the guide grid


def locate(grid, xyz, max_distance=24.0):
    """Find the nearest valid guide vertex in scan XYZ voxels, before axis swaps.

    Pass the grid returned by read() to respect mask.tif. Distances refer to
    vertices, not an interpolated surface. Ties need an explicit row and column.
    If the input was rounded to whole voxels, either distance can change by
    sqrt(3)/2. A margin <= sqrt(3) leaves the winner potentially uncertain.
    This warning says nothing about which sheet is correct. field() must still
    verify the selected patch and its halo.
    """
    g = np.asarray(grid)
    q = np.asarray(xyz, dtype=float)
    cap = float(max_distance)
    bound = np.iinfo(np.int32).max
    if g.ndim != 3 or g.shape[2] != 3 or not g.size or g.dtype.kind not in "fiu":
        raise ValueError("Expected a nonempty numeric H x W x 3 guide")
    if q.shape != (3,) or not np.all((q >= 0) & (q <= bound)):
        raise ValueError("Expected three finite nonnegative XYZ voxel coordinates in int32 range")
    if not 0 <= cap <= bound:
        raise ValueError("Expected a finite nonnegative distance limit in int32 range")

    # Keep two candidates per block. No spatial index or full-grid copy needed.
    best = []
    step = max(1, 262144 // g.shape[1])
    for start in range(0, len(g), step):
        block = g[start : start + step]
        valid = np.all((block >= 0) & (block <= bound), axis=-1)
        rows, cols = np.nonzero(valid)
        if not rows.size:
            continue
        delta = block[rows, cols].astype(float) - q
        d2 = np.einsum("ij,ij->i", delta, delta)
        for _ in range(min(2, len(d2))):
            i = d2.argmin()
            best.append((math.sqrt(d2[i]), start + int(rows[i]), int(cols[i])))
            d2[i] = np.inf
        best = sorted(best)[:2]
    if not best:
        raise ValueError("Guide has no valid vertices")
    distance, row, column = best[0]
    if distance > cap:
        raise ValueError(f"Nearest guide vertex is {distance:.6g} voxels away, limit {cap:g}")
    second = best[1][0] if len(best) == 2 else None
    if second is not None and math.isclose(second, distance, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError(f"Tied vertices {best[0][1:]} and {best[1][1:]}. Specify row and column.")
    return dict(
        row=row,
        column=column,
        xyz=q.tolist(),
        vertex_xyz=g[row, column].astype(float).tolist(),
        distance=distance,
        runner_up=list(best[1][1:]) if second is not None else None,
        runner_up_distance=second,
        uncertain=second is not None and second - distance <= math.sqrt(3),
    )


# Shared motion between sheets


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


def adaptive_trace(ct, pitch=2.5):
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


# Mesh checks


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


# Export decision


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


# Bounded CT sampling

_B = 128


def _fetch(url, limit):
    import time

    for attempt in range(4):
        try:
            return _read_once(url, limit)
        except requests.RequestException as error:
            if attempt == 3 or (
                error.response is not None
                and error.response.status_code not in (408, 429, 500, 502, 503, 504)
            ):
                raise
            time.sleep(0.5 * 2**attempt)


def _read_once(url, limit):
    # Keep a corrupt response or an HTML error page out of the CT cache.
    with requests.get(url, stream=True, timeout=(10, 45)) as response:
        response.raise_for_status()
        data = bytearray()
        for piece in response.iter_content(65536):
            if len(data) + len(piece) > limit:
                raise OSError(f"Oversize object at {url}")
            data.extend(piece)
        return bytes(data)


def _cached(url, folder, key, size=None):
    file = folder / key.replace("/", "_")
    limit = size or 65536
    if file.is_file():
        with file.open("rb") as stream:
            checksum, data = stream.read(32), stream.read(limit + 1)
        if len(data) > limit or hashlib.sha256(data).digest() != checksum:
            raise OSError(f"Cache integrity check failed. Remove {file} to retry.")
    else:
        data = _fetch(url + "/" + key, limit)
        if size is None:
            json.loads(data)
        if size is not None and len(data) != size:
            raise OSError(f"Expected {size} bytes for chunk {key}, got {len(data)}")
        # Publish checksum and contents together, including under parallel reads.
        with NamedTemporaryFile(dir=folder, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(hashlib.sha256(data).digest())
            stream.write(data)
        try:
            tmp.replace(file)
        finally:
            tmp.unlink(missing_ok=True)
    if size is not None and len(data) != size:
        raise OSError(f"Unexpected cached chunk size at {file}")
    return data


def _tiles(xyz, n, d):
    """Bound short pieces of nearby rays, including interpolation neighbors."""
    for i in range(0, len(xyz), 28):
        for j in range(0, xyz.shape[1], 32):
            x = xyz[i : i + 28, j : j + 32]
            v = n[i : i + 28, j : j + 32]
            for off in range(0, len(d), 52):
                ds = d[off : off + 52]
                # Each coordinate is affine along a ray. Its extrema over
                # the sampled interval occur at one of these two endpoints.
                p = np.stack([x + ds.min() * v, x + ds.max() * v]).reshape(-1, 3)[:, ::-1]
                lo = np.floor(p.min(0)).astype(np.int64) // _B
                hi = np.ceil(p.max(0)).astype(np.int64) // _B + 1
                yield from product(*map(range, lo, hi))


def _remote(url, cache, lo, hi, cap, rays=None):
    url = url.rstrip("/")
    parts = urlsplit(url)
    if not parts.netloc or parts.query or parts.fragment:
        raise ValueError("Use a public array URL without query or fragment")
    if parts.scheme == "s3":
        url = f"https://{parts.netloc}.s3.amazonaws.com{parts.path}"
    start, end = lo // _B, (hi - 1) // _B + 1
    if math.prod(map(int, end - start)) * _B**3 > max(64 * cap, 256 * 2**20):
        raise ValueError("Remote bounding box is too large")
    keys = (
        sorted(set(_tiles(*rays))) if rays is not None else list(product(*map(range, start, end)))
    )
    size = len(keys) * _B**3
    if size > cap:
        raise ValueError(f"CT box needs {size // 2**20} MiB of chunks. Reduce the crop.")
    folder = Path(cache) / hashlib.sha256(url.encode()).hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    meta = json.loads(_cached(url, folder, ".zarray"))
    expected = dict(
        zarr_format=2,
        chunks=[_B] * 3,
        order="C",
        dtype="|u1",
        dimension_separator="/",
        compressor=None,
    )
    if any(k not in meta or meta[k] != v for k, v in expected.items()) or meta.get(
        "filters"
    ) not in ([], None):
        raise ValueError("Expected remote raw uint8 Zarr v2 with 128³ slash-separated chunks")
    if len(meta["shape"]) != 3 or (hi > meta["shape"]).any():
        raise ValueError("CT box outside remote array")
    # Empty corners outside every ray tile are never sampled. Any failure
    # to read a requested chunk propagates before interpolation.
    out = np.zeros(hi - lo, np.uint8)

    def copy(key):
        data = _cached(url, folder, "/".join(map(str, key)), _B**3)
        block = np.frombuffer(data, np.uint8).reshape((_B,) * 3)
        origin = np.array(key) * _B
        a, b = np.maximum(lo, origin), np.minimum(hi, origin + _B)
        out[tuple(map(slice, a - lo, b - lo))] = block[tuple(map(slice, a - origin, b - origin))]

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(copy, keys))
    return out


def sample(volume, xyz, n, d, cache, max_mib=192):
    """Sample xyz + d*n on a grid, returning float32 [rows,cols,depth].

    volume is the path to a local Zarr v2/v3 level array (e.g. scan.zarr/0),
    or a public HTTPS or s3:// level URL. Supply [rows,cols,3] XYZ positions
    and directions and a 1D vector of depths in voxels. max_mib limits the
    crop, output and total remote uncompressed chunk bytes separately. Local
    arrays honor Zarr fill values. Missing remote chunks raise. Cache records
    assume immutable remote arrays, and include a SHA256 for local corruption.
    """
    xyz, n, d = (np.asarray(a, dtype=float) for a in (xyz, n, d))
    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or n.shape != xyz.shape
        or d.ndim != 1
        or not xyz.size
        or not d.size
        or not all(np.isfinite(a).all() for a in (xyz, n, d))
    ):
        raise ValueError("Expected finite, nonempty XYZ positions, normals and depths")
    if not np.isfinite(max_mib) or max_mib <= 0:
        raise ValueError("max_mib must be positive and finite")
    cap = int(max_mib * 2**20)
    shape = (*xyz.shape[:2], len(d))
    if math.prod(shape) * 4 > cap:
        raise ValueError("Sample output exceeds max_mib")
    ends = np.stack((xyz + n * d.min(), xyz + n * d.max())).reshape(-1, 3)[:, ::-1]
    if ends.min() < 0 or ends.max() > 2**52:
        raise ValueError("CT box outside valid coordinate range")
    lo = np.floor(ends.min(0)).astype(np.int64)
    hi = np.ceil(ends.max(0)).astype(np.int64) + 1
    if math.prod(map(int, hi - lo)) > cap:
        raise ValueError("CT box exceeds max_mib")
    volume = str(volume)
    if volume.startswith(("https://", "s3://")):
        roi = _remote(volume, cache, lo, hi, cap, (xyz, n, d))
    else:
        import zarr

        arr = zarr.open_array(str(Path(volume)), mode="r")
        if arr.ndim != 3 or arr.dtype != np.uint8 or (hi > arr.shape).any():
            raise ValueError("Expected a uint8 ZYX array containing the whole CT box")
        roi = arr[tuple(map(slice, lo, hi))]
    out = np.empty(shape, np.float32)
    for i in range(0, len(d), 16):
        sl = slice(i, i + 16)
        points = xyz[:, :, None, :] + n[:, :, None, :] * d[sl, None]
        coords = np.moveaxis(points[..., ::-1] - lo, -1, 0)
        out[..., sl] = map_coordinates(roi, coords, order=1, output=np.float32)
    return out


# Guide I/O


def _scale(meta):
    if not isinstance(meta, dict) or meta.get("format", "tifxyz") != "tifxyz":
        raise ValueError("Expected TIFXYZ metadata")
    scale = np.asarray(meta.get("scale"), dtype=float)
    if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Expected positive finite scale [sx, sy]")
    return scale


def read(folder):
    """Read grid and metadata. Use -1 for missing or masked XYZ triples.

    For compatibility with strict readers, accept only 255 in mask.tif.
    Z must be strictly positive for compatibility with Volume Cartographer.
    """
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    _scale(meta)
    planes = [tifffile.imread(folder / f"{key}.tif") for key in "xyz"]
    if any(p.ndim != 2 or p.shape != planes[0].shape for p in planes):
        raise ValueError("Expected three equally sized 2D coordinate planes")
    grid = np.stack(planes, axis=-1).astype(float)
    valid = np.all(np.isfinite(grid) & (grid >= 0), axis=-1) & (grid[..., 2] > 0)
    if (folder / "mask.tif").exists():
        mask = tifffile.imread(folder / "mask.tif")
        if mask.shape != valid.shape or mask.dtype != np.uint8:
            raise ValueError("Expected matching uint8 mask")
        valid &= mask == 255
    grid[~valid] = -1
    return grid, meta


def field(grid, r, c, axis):
    """Sample a 15-by-9 node window at eight intervals per original edge.

    Four complete additional nodes on each side support smoothing and cubic
    interpolation. Returns XYZ and unit normals [113,65,3], depths [-78,78].
    """
    grid = np.asarray(grid)
    if grid.ndim != 3 or grid.shape[2] != 3 or axis not in ("x", "y"):
        raise ValueError("Expected an H x W x 3 grid and axis x or y")
    r, c = index(r), index(c)
    if axis == "x":
        grid, r, c = grid.swapaxes(0, 1), c, r
    if not (11 <= r < grid.shape[0] - 11 and 8 <= c < grid.shape[1] - 8):
        raise ValueError("Guide does not cover the required patch and halo")
    patch = grid[r - 11 : r + 12, c - 8 : c + 9].astype(float)
    if not np.all(np.isfinite(patch) & (patch >= 0)):
        raise ValueError("Missing guide vertices in patch or halo")
    rc = np.mgrid[:113, :65] / 8 + 4

    def sample(g):
        return np.stack([map_coordinates(a, rc, order=3) for a in g.transpose(2, 0, 1)], axis=-1)

    xyz = sample(patch)
    smooth = sample(gaussian_filter(patch, (1.45, 1.45, 0)))
    dr, dc = np.gradient(smooth, axis=(0, 1))
    normal = np.cross(dc, dr)
    if axis == "x":
        normal = -normal
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 1e-8)):
        raise ValueError("Degenerate guide normal")
    return xyz, normal / length, np.arange(-78, 79)


def write(folder, xyz, meta, axis, provenance):
    """Write a new patch from tracking-order XYZ [29,W,3] at 2x density.

    Provide a JSON-compatible provenance dictionary with the source, center
    indices and anchor side. Absolute scan coordinates are never rescaled.
    """
    folder = Path(folder)
    xyz = np.asarray(xyz, dtype=np.float32)
    if (
        xyz.ndim != 3
        or xyz.shape[0] != 29
        or xyz.shape[-1] != 3
        or xyz.shape[1] < 17
        or xyz.shape[1] % 2 != 1
        or axis not in ("x", "y")
    ):
        raise ValueError("Expected tracking-order XYZ [29,W,3] with odd W >= 17 and axis x or y")
    if axis == "x":
        xyz = xyz.swapaxes(0, 1)
    valid = np.all(np.isfinite(xyz) & (xyz >= 0), axis=-1) & (xyz[..., 2] > 0)
    if not valid.any() or not np.all(valid | np.all(xyz == -1, axis=-1)):
        raise ValueError("Expected valid coordinates or explicit (-1,-1,-1) gaps")
    points = xyz[valid]
    out = dict(
        format="tifxyz",
        type="seg",
        uuid=str(uuid4()),
        scale=(2 * _scale(meta)).tolist(),
        bbox=[points.min(0).tolist(), points.max(0).tolist()],
    )
    info = dict(provenance, axis=axis, source_uuid=meta.get("uuid"), subdivision=2)
    info_json = json.dumps(info, indent=2, allow_nan=False)
    meta_json = json.dumps(out, indent=2, allow_nan=False)
    folder.mkdir(parents=True, exist_ok=False)
    for key, plane in zip("xyz", xyz.transpose(2, 0, 1)):
        tifffile.imwrite(folder / f"{key}.tif", plane, metadata=None)
    tifffile.imwrite(folder / "mask.tif", valid.astype(np.uint8) * 255, metadata=None)
    (folder / "provenance.json").write_text(info_json + "\n", encoding="utf-8")
    (folder / "meta.json").write_text(meta_json + "\n", encoding="utf-8")
    return folder


# Review data


def pack(a):
    """Store CT on its original byte scale for offline canvas display."""
    v = np.rint(a).clip(0, 255).astype("u1")
    return [v.shape[1], v.shape[0], b64encode(v.tobytes()).decode("ascii")]


def entry(ct, shifts, report):
    data = dict(report=report, sections=[])
    for j in range(0, ct.shape[1], 8):
        data["sections"].append(
            dict(image=pack(ct[:, j].T), lines=np.round(shifts[:, :, j].astype(float), 2).tolist())
        )
    return data


def save(items, path, summary=None):
    data = json.dumps(dict(items=items, summary=summary), separators=(",", ":"), allow_nan=False)
    data = data.replace("<", r"\u003c")
    src = VIEWER
    Path(path).write_text(src.replace("/*DATA*/null", data), encoding="utf-8")


# Curved strip


def strip_field(grid, knots, axis="y", margin=4):
    """Construct one continuous chart, including a small endpoint extension."""
    grid = np.asarray(grid)
    k = np.asarray(knots, dtype=float)
    if grid.ndim != 3 or grid.shape[-1] != 3 or axis not in ("x", "y"):
        raise ValueError("Expected XYZ grid and axis x or y")
    if k.ndim != 2 or k.shape[1] != 2 or len(k) < 2 or not np.isfinite(k).all():
        raise ValueError("Supply two or more finite row,column pairs")
    if axis == "x":
        grid = grid.swapaxes(0, 1)
        k = k[:, ::-1]
    if not np.all(np.diff(k[:, 1]) > 0) or np.any(k[:, 1] % 1):
        raise ValueError("Cross-strip indices must be increasing integers")
    if margin not in range(5):
        raise ValueError("Margin must be between 0 and 4")
    first, last = int(k[0, 1]) - margin, int(k[-1, 1]) + margin
    if not 8 <= last - first <= 160:
        raise ValueError("Provide a span of 8 to 160 original grid intervals")
    yy, xx = np.mgrid[-56:57, first * 8 : last * 8 + 1] / 8.0
    center = PchipInterpolator(k[:, 1], k[:, 0])(xx)
    if not np.isfinite(center).all() or np.abs(np.diff(center, axis=1)).max() > 0.125:
        raise ValueError("Steep center curve. Change axis or trace a shorter strip")
    rr = center + yy
    rc = np.stack([rr, xx])
    i, j = int(np.floor(rr.min())) - 7, first - 8
    u, v = int(np.ceil(rr.max())) + 7, last + 9
    if i < 0 or j < 0 or u > len(grid) or v > grid.shape[1]:
        raise ValueError("Insufficient guide padding for strip")
    patch = grid[i:u, j:v].astype(float)
    if not np.all(np.isfinite(patch) & (patch >= 0)):
        raise ValueError("Missing guide vertices around strip")

    def sample(a):
        coords = rc - np.array([i, j])[:, None, None]
        return np.stack([map_coordinates(b, coords, order=3) for b in a.transpose(2, 0, 1)], -1)

    x = sample(patch)
    dy, dx = np.gradient(sample(gaussian_filter(patch, (2.6, 2.6, 0))), axis=(0, 1))
    n = np.cross(dx, dy)
    if axis == "x":
        n = -n
    length = np.linalg.norm(n, axis=2, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 1e-8)):
        raise ValueError("Degenerate strip normal")
    return x, n / length, rc if axis == "y" else rc[::-1]


def strip_solve(grid, scan, knots, cache, axis="y", margin=4, pitch=2.5):
    if not 1.5 <= pitch <= 3.5:
        raise ValueError("Expected pitch from 1.5 to 3.5")
    x, n, rc = strip_field(grid, knots, axis, margin)
    d = np.arange(-78, 79)
    # Only CT access is tiled. The tracker runs once across the whole width.
    ct = np.empty((*x.shape[:2], len(d)), dtype="f4")
    for i in range(0, ct.shape[1], 96):
        cut = slice(i, i + 96)
        ct[:, cut] = sample(scan, x[:, cut], n[:, cut], d, cache)
    z, p, report = solve(x, n, ct, pitch)
    if report["export"]:
        alt = [check(g[:, ::-1]) for g in p]
        contact = between(*(g[:, ::-1] for g in p))
        report.update(alternate_geometry=alt, alternate_contacts=contact)
        if contact or not all(a["ok"] for a in alt):
            report["reasons"].append("Contact or fold on alternate diagonal")
            report["export"] = False
    report.update(
        ct_sha256=hashlib.sha256(ct.astype("<f4").tobytes()).hexdigest(),
        shape=list(p.shape[1:3]),
        margin=margin,
        knots=np.asarray(knots).tolist(),
        axis=axis,
    )
    return x, n, rc, ct, z, p, report


def strip_run(guide, scan, knots, out, cache, axis="y", margin=4, pitch=2.5):
    guide, out = Path(guide), Path(out)
    if out.exists():
        raise FileExistsError("Provide a new output directory")
    grid, meta = read(guide)
    solved = strip_solve(grid, scan, knots, cache, axis, margin, pitch)
    x, n, rc, ct, z, p, report = solved
    out.mkdir(parents=True, exist_ok=False)
    report.update(volume=str(scan), guide=guide.name)
    site = dict(
        id=0,
        cohort="custom",
        mesh=guide.name,
        group="custom",
        axis=axis,
        row=round(float(rc[0, 56, rc.shape[2] // 2]), 2),
        col=round(float(rc[1, 56, rc.shape[2] // 2]), 2),
    )
    item = entry(ct, z, dict(report, site=site))
    item["centers"] = rc[:, 56, ::8].T.round(2).tolist()
    save([item], out / "review.html")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["export"]:
        for anchor, g in zip(("first", "last"), p):
            info = dict(
                volume=str(scan),
                guide=guide.name,
                knots=report["knots"],
                margin=margin,
                anchor=anchor,
                ct_sha256=report["ct_sha256"],
                status="Experimental strip. Verify in CT before use.",
            )
            write(out / (anchor + ".tifxyz"), g, meta, axis, info)
    return solved


# Local patch


def gap_guard(report, pitch):
    """Require five tracking steps of median separation for adaptive exports."""
    report["guard_min_gap"] = 5.0 * pitch
    if report["export"] and abs(report["median_gap"]) < report["guard_min_gap"]:
        report["export"] = False
        report["reasons"].append("Median separation below five tracking steps")
    return report


def run(
    guide,
    scan,
    row,
    column,
    axis,
    out,
    cache,
    pitch=2.5,
    max_mib=192,
    adaptive=False,
    guard=False,
    xyz=None,
):
    guide, out = Path(guide), Path(out)
    if out.exists():
        raise FileExistsError("Provide a new output directory")
    if not 1.5 <= pitch <= 3.5:
        raise ValueError("This version expects 1.5 to 3.5 voxels per tracking step")
    grid, meta = read(guide)
    if guard and not adaptive:
        raise ValueError("--guard requires --adaptive")
    location = None
    if xyz is not None:
        if row is not None or column is not None:
            raise ValueError("Use --xyz or --row and --column separately")
        location = locate(grid, xyz)
        row, column = location["row"], location["column"]
        print(
            f"Nearest vertex at row {row}, column {column}, {location['distance']:.3f} voxels away."
        )
        if location["uncertain"]:
            print(f"Rounding may change this choice. Also check {location['runner_up']}.")
    elif row is None or column is None:
        raise ValueError("Supply --xyz X Y Z or both --row and --column")
    xyz, n, d = field(grid, row, column, axis)
    ct = sample(scan, xyz, n, d, cache, max_mib)
    shifts, points, report = solve(xyz, n, ct, pitch, adaptive=adaptive)
    if guard:
        gap_guard(report, pitch)
    if location is not None:
        report["location"] = location
    report["site"] = dict(
        id=0, cohort="custom", mesh=guide.name, row=row, col=column, axis=axis, group="custom"
    )
    info = dict(
        volume=str(scan),
        guide=guide.name,
        method="adaptive" if adaptive else "independent",
        center=[row, column],
        status="Experimental candidate. Verify in CT before use.",
        ct_sha256=hashlib.sha256(ct.astype("<f4").tobytes()).hexdigest(),
    )
    if guard:
        info["guard_min_gap"] = report["guard_min_gap"]
    if location is not None:
        info["location"] = location
    out.mkdir(parents=True, exist_ok=False)
    if report["export"]:
        for side, p in zip(("first", "last"), points):
            write(out / (side + ".tifxyz"), p, meta, axis, dict(info, anchor=side))
    save([entry(ct, shifts, report)], out / "review.html")
    (out / "report.json").write_text(json.dumps(dict(report, **info), indent=2), encoding="utf-8")
    return report


# Demonstration and command line
DEMO_GUIDE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20260206000001-w047_2026020613/mesh/20260206000001-on-20250728140407-9.362um-t2.tifxyz/"
DEMO_FILES = {
    "x.tif": (466032, "f1440121c43cc4d134f7f1828dba9bec4d3a7724c432da7660d543f2d21858b7"),
    "y.tif": (466032, "36179f873268ad0fe60b3baa4cbec280a253a051b680a439ada36474167f1ef3"),
    "z.tif": (466032, "aaee32e37cd1626000fbee8c32dbbd1736b5a9ed4394931a45b8c3c9f35b064c"),
    "meta.json": (318, "0b8303cc21f733df8e58cd60be29a13e0ca71647013a7a8c25ec9d4b40e0fc92"),
}
DEMO_CT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/"


def example(cache):
    """Fetch the four w047 files and validate each before use."""
    folder = cache / "w047"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (size, expected) in DEMO_FILES.items():
        path = folder / name
        existing = path.exists()
        if existing and path.stat().st_size != size:
            raise OSError(f"Unexpected file size for {path}")
        data = path.read_bytes() if existing else _fetch(DEMO_GUIDE + name, size)
        if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
            raise OSError(f"Guide checksum mismatch for {name}")
        if not existing:
            with path.open("xb") as f:
                f.write(data)
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("guide", nargs="?", type=Path, help="TIFXYZ guide folder")
    p.add_argument("scan", nargs="?", help="ZYX Zarr level path or public HTTPS level URL")
    p.add_argument("--demo", action="store_true", help="Download a public PHerc. 139 example")
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--axis", choices=("x", "y"), default="y")
    p.add_argument("--pitch", type=float, default=2.5)
    p.add_argument(
        "--xyz",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Nearest guide vertex within 24 native scan voxels",
    )
    p.add_argument(
        "--guard",
        action="store_true",
        help="Require five tracking steps of median separation in adaptive mode",
    )
    p.add_argument(
        "--margin", type=int, choices=range(5), help="Guide intervals beyond the outer strip knots"
    )
    p.add_argument("--row", type=int)
    p.add_argument("--column", type=int)
    p.add_argument("--adaptive", action="store_true", help="Share motion in patch mode")
    p.add_argument(
        "--knots",
        nargs="+",
        type=lambda s: tuple(map(float, s.split(","))),
        help="Strip mode. Provide switch centers as row,column pairs",
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new output folder.")
    if a.cache.resolve().is_relative_to(a.out.resolve()):
        p.error("The cache must live outside the new output folder.")
    if a.guard and not a.adaptive:
        p.error("--guard requires --adaptive")
    if a.knots and (a.adaptive or a.row is not None or a.column is not None or a.xyz is not None):
        p.error("Use --knots separately from patch options.")
    if a.xyz is not None and (a.row is not None or a.column is not None):
        p.error("Supply --xyz or a row and column.")
    if a.margin is not None and not a.knots:
        p.error("--margin requires --knots")
    if a.demo:
        if (
            any(v is not None for v in (a.guide, a.scan, a.row, a.column))
            or a.axis != "y"
            or a.pitch != 2.5
        ):
            p.error("--demo selects its own scan, guide, pitch, axis and patch center.")
        a.guide, a.scan = example(a.cache), DEMO_CT
        if not a.knots and a.xyz is None:
            a.row, a.column = 51, 100
    if not (a.guide and a.scan):
        p.error("Supply a guide and scan, or use --demo.")
    common = dict(out=a.out, cache=a.cache / "chunks", axis=a.axis, pitch=a.pitch)
    if a.knots:
        if a.adaptive or a.row is not None or a.column is not None:
            p.error("Use --knots alone for strips. Adaptive tracing is for patches.")
        *_, report = strip_run(
            a.guide, a.scan, a.knots, margin=4 if a.margin is None else a.margin, **common
        )
    else:
        if a.xyz is None and (a.row is None or a.column is None):
            p.error("Provide both --row and --column for a patch, or --knots for a strip.")
        report = run(
            a.guide,
            a.scan,
            a.row,
            a.column,
            adaptive=a.adaptive,
            guard=a.guard,
            xyz=a.xyz,
            **common,
        )
    print(
        "Two candidates for review"
        if report["export"]
        else "Withheld. " + ", ".join(report["reasons"])
    )
    print(a.out / "review.html")


# Offline review template
VIEWER = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sheet Continuation · CT review</title>
<style>
:root{--ink:#1a2929;--muted:#586461;--teal:#086956;--light:#dcded6;--paper:#f6f5f0}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 'Segoe UI',sans-serif}
main{max-width:1240px;margin:0 auto;padding:32px 4vw 60px}header,.row,.legend,.range,nav{display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap}
header{border-bottom:1px solid var(--ink);padding-bottom:15px}
.tag,small,.k{font-family:Consolas,monospace;font-size:12px;letter-spacing:.055em;text-transform:uppercase} .tag{color:var(--teal);font-weight:bold}
h1,h2,h3,p{margin:0}h1,h2{font-family:Georgia,serif;font-weight:400;line-height:1.12;letter-spacing:-.032em}
h1{font-size:clamp(34px,4vw,56px);margin-top:12px}h2{font-size:31px}h3{font-weight:600;font-size:16px}
p{font-size:15px;color:var(--muted);max-width:84ch;margin-top:8px}
button,select{font:inherit;font-size:15px;color:var(--ink);background:white;border:1px solid #bac2bb;cursor:pointer;padding:8px 13px;border-radius:5px;max-width:100%}
button:hover,select:hover,button.selected{border-color:var(--teal);background:#dfede5}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #c76e29}
nav{justify-content:flex-start;gap:8px;margin:22px 0}nav select{font-weight:600}
nav .counter{margin-left:auto;font-size:13px;color:var(--muted)}
#switch{display:flex;gap:6px;flex-wrap:wrap}#switch button{font-size:13px}
.work{display:grid;grid-template-columns:minmax(0,1fr) 295px;gap:28px;align-items:start}
.panel{border-radius:7px;overflow:hidden;background:#102123;color:white}
.legend,.range{padding:12px 17px;justify-content:flex-start;font-size:14px}.legend label{cursor:pointer}.range{background:#203234}
input{accent-color:var(--teal);vertical-align:middle}input[type=range]{flex:1;min-width:54px;accent-color:#91e1d5}
label{white-space:nowrap}.canvas{position:relative;background:#000}canvas{width:100%;display:block}
.legend button{margin-left:auto;color:#eee;background:transparent;font-size:13px;padding:4px 10px;border-color:#859796}
.legend button:hover{background:#305550}.a{color:#72f9e5}.b{color:#ffbd60}.g{color:#fbfbfc}
.note{font-size:13px;color:var(--muted);margin-top:8px}
.side{min-width:0}.verdict{color:#00634d;background:#e0eee6;padding:15px 17px;border-radius:5px;border-left:4px solid #148167}
.verdict.no{color:#894723;background:#f3e6d9;border-color:#ac5926}.verdict b{font-size:18px}.verdict p{font-size:14px;line-height:1.42;color:inherit}
.side h3{margin-top:18px}.barrow{display:grid;grid-template-columns:94px 1fr 49px;gap:7px;align-items:center;font-size:13px;margin-top:6px}
.barrow :last-child{text-align:right;font-variant-numeric:tabular-nums}.bar{height:8px;background:#e0e4dc}.bar div{height:100%;background:#8d9995}.accent{font-weight:bold;color:#126552}.accent .bar div{background:#087560}
section{margin-top:36px;border-top:1px solid #b8c1ba;padding-top:24px}
#comp{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:14px;margin-top:16px}
#comp h3{margin-bottom:8px}#comp canvas{margin-bottom:5px;background:#111}
table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--light);padding:9px 10px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500}
.wrap{overflow:auto;margin-top:13px}footer{margin-top:36px;border-top:1px solid #b8c1ba;padding-top:18px;font-size:13px;color:#52615c}
a{color:var(--teal)}[hidden]{display:none!important}.space{margin-top:18px}
@media(max-width:840px){.work{grid-template-columns:1fr}.side{max-width:640px}#comp{grid-template-columns:repeat(2,minmax(0,1fr))}main{padding-top:16px}nav select{width:100%}header{gap:6px}}
@media(max-width:440px){.legend{gap:5px;font-size:12px;padding:7px}.legend button{margin:0}.range{font-size:13px}.counter{display:none}#comp{gap:8px}#comp h3{font-size:14px}}
</style></head>
<body><main>
<header><span class="tag">Vesuvius Challenge &nbsp; / &nbsp; Surface repair study</span><small>CT review &nbsp; · &nbsp; v1.0</small></header>
<h1>Following two papyrus sheets</h1>
<p>A surface trace can cross a gap and continue on the next sheet. Start at each edge of the patch and follow the CT texture inward. Where the two paths separate, inspect both before accepting either.</p>
<nav id="nav"><button id="prev" aria-label="Previous site">←</button><select id="pick" aria-label="Test site"></select><button id="next" aria-label="Next site">→</button><span class="counter" id="count"></span></nav>
<div class="row" style="margin:18px 0 13px"><h2 id="headline"></h2><span class="k" id="coords"></span></div>
<div class="work"><div>
<div class="panel">
<div class="legend"><label class="g"><input type="checkbox" id="guide" checked> Guide</label>
<label class="a"><input type="checkbox" id="first" checked> From left</label>
<label class="b"><input type="checkbox" id="last" checked> From right</label>
<button id="hide">Hide paths</button></div>
<div class="canvas"><canvas id="view" width="1130" height="628" aria-label="CT sampled along surface normals with two paths"></canvas></div>
<div class="range"><label for="slice">Cross-section</label><input type="range" min="0" max="8" value="4" id="slice"><span id="num"></span></div>
</div>
<p class="note">The guide lies at zero depth in this curved section. Downward is positive depth along the guide normal. The full height spans 156 voxels. Each section starts one original grid interval farther across the patch.</p>
</div>
<div class="side">
<div class="verdict" id="verdict"><b id="status"></b><p id="reason"></p></div>
<h3 id="pairtitle">Paired agreement</h3><div id="bars"></div>
<p class="note" id="explain"></p>
<h3>Geometry checks</h3>
<table><tbody id="numbers"></tbody></table>
</div></div>
<section id="compare">
<div class="row"><h2>Same location, different traces</h2><div id="switch"><button id="fl1" class="selected">Left anchor</button><button id="fl2">Right anchor</button></div></div>
<p>Top row shows the flat CT texture of the selected surface. Below, the lines show where each mesh intersects the same axial CT slice. The white dashed line above represents the original guide.</p>
<div id="comp"></div><p id="xyinfo" class="note"></p>
</section>
<section id="overall"><h2>How often do both paths agree?</h2>
<p>Each site has 493 paired positions. Both paths must land within five voxels of their respective reference surfaces. The raw rate counts proposed paths before any geometry checks. The last column counts every withheld position as a miss.</p>
<div class="wrap"><table><thead><tr><th>Evaluation</th><th>Sites</th><th>Greedy</th><th>Single columns</th><th>Raw pairs</th><th>Exported sites</th><th>After checks</th></tr></thead><tbody id="summary"></tbody></table></div>
<p id="comparison"></p><p>PHerc. 139 uses VOLUTA as a comparison surface. Sites 0 and 1 informed development. The PHerc. 1447 tests inject a switch between two actual meshes. None of the comparison surfaces are confirmed ground truth. A high score does not establish that ink is readable.</p>
<p id="caution"></p></section>
<footer id="credits">CT and source meshes adapted from Giorgio Angelotti et al., <a href="https://scrollprize.org/data#how-to-cite">Vesuvius Challenge – CT Scans of Herculaneum Papyri</a>. Reference data from <a href="https://github.com/AndreasHad04/pherc139-unrolled">VOLUTA</a> and <a href="https://github.com/iamwangxi/tifxyz-retrace">TIFXYZ Retrace</a>. Cropped, resampled and annotated for review under <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>. Independent project with AI assistance.</footer>
</main>
<script>
"use strict";
const data=/*DATA*/null;
const $=id=>document.getElementById(id), el=tag=>document.createElement(tag);
const labels={reported:"Reported switch",injected:"Injected switch",replication:"New injected switch",uncertain:"Disputed location",control:"Control",audit:"VOLUTA jump",custom:"Custom patch"};
const names={guide:"Guide",greedy:"Greedy",nearest:"Nearest peak",columns:"Single columns",continuation:"Continuation",retrace:"Retrace"};
const colors=["#66ffe9","#ffb954"];
const pct=x=>(100*x).toFixed(1)+"%";
let chosen=0,anchor=0,hide=false;
function raster(canvas,img,scale=1){
 const [w,h,s]=img,bytes=atob(s),tmp=el("canvas");tmp.width=w;tmp.height=h;
 let g=tmp.getContext("2d"),pixels=g.createImageData(w,h);
 for(let j=0;j<bytes.length;j++){
 const v=(bytes.charCodeAt(j)-24)*255/144;
 pixels.data.set([v,v,v,255],4*j);
 }
 g.putImageData(pixels,0,0);
 if(scale){canvas.width=w*scale;canvas.height=h*scale}
 const c=canvas.getContext("2d");c.imageSmoothingEnabled=true;c.imageSmoothingQuality="high";
 c.drawImage(tmp,0,0,canvas.width,canvas.height);return c;
}
function line(c,color,width,dashed=false){
 c.lineJoin=c.lineCap="round";c.setLineDash(dashed?[11,9]:[]);
 c.lineWidth=width+2;c.strokeStyle="rgba(6,18,19,.62)";c.stroke();
 c.strokeStyle=color;c.lineWidth=width;c.stroke();c.setLineDash([]);
}
function draw(){
 const item=data.items[chosen], k=+$("slice").value, s=item.sections[k],can=$("view");
 const c=raster(can,s.image,0);
 $("num").textContent=(k+1)+" / "+item.sections.length;
 if(item.centers){
   const [row,col]=item.centers[k];
   $("coords").textContent="Row "+row+"  /  Column "+col+"  /  "+item.report.site.axis+" direction";
 }
 if(item.counts){
   const points=item.counts[k];
   $("pairtitle").textContent="Whole strip agreement";
   $("explain").textContent="At this column, both paths match VOLUTA within five voxels at "+points.continuation+" of 29 positions. Greedy matches at "+points.greedy+" and Retrace at "+points.retrace+".";
   $("reason").textContent=points.continuation<15?"Low agreement in this section. Inspect both paths in CT.":"Check both paths in CT. Even a high score can conceal a sheet switch.";
 }
 if(hide)return;
 if($("guide").checked){c.beginPath();c.moveTo(0,314);c.lineTo(1130,314);line(c,"white",2,true)}
 s.lines.forEach((z,j)=>{
 if(!$(j?"last":"first").checked)return;
 c.beginPath();z.forEach((v,i)=>c.lineTo(5+10*i,314+4*v));line(c,colors[j],3.4);
 c.beginPath();c.arc(j?1124:6,314,6,0,2*Math.PI);c.fillStyle=colors[j];c.fill()
 });
}
function comparison(item){
 const b=item.detail;$("compare").hidden=!b;if(!b)return;
 $("comp").replaceChildren();
 for(const [key,surfaces] of Object.entries(b.flat)){
 let box=el("div"),name=el("h3");name.textContent=names[key];
 const flat=el("canvas"),xy=el("canvas");box.append(name,flat,xy);$("comp").append(box);
 raster(flat,surfaces[key==="guide"?0:anchor],2);
 const ctx=raster(xy,b.image,3);
 if(!hide)b.traces[key].forEach((segs,k)=>{
 if(key==="guide"?!$("guide").checked:!$(k?"last":"first").checked)return;
 ctx.beginPath();for(let [a,q] of segs){ctx.moveTo(3*(a[0]+.5),3*(a[1]+.5));ctx.lineTo(3*(q[0]+.5),3*(q[1]+.5))}
 line(ctx,key==="guide"?"white":colors[k],key==="guide"||anchor===k?3:1.6);
 });
 }
 $("xyinfo").textContent="Axial origin (x, y, z) = ("+b.origin.join(", ")+"). CT window 24–168. Flat textures average three depth samples. Guide is shared. Retrace uses m7 predictions and appears only where the published output overlaps.";
}
function nameOf(s){return (s.group==="custom"?"":"PHerc. "+(s.group==="1447"?"1447":"139")+"   ·   ")+s.mesh.replace("PHerc0139_","")}
function addRow(target,vals){
 const tr=el("tr");vals.forEach(v=>{let cell=el("td");cell.textContent=String(v);tr.append(cell)});$(target).append(tr)
}
function select(i){
 chosen=(i+data.items.length)%data.items.length;
 const item=data.items[chosen], r=item.report, s=r.site;
 $("pick").value=chosen;$("count").textContent=(chosen+1)+" of "+data.items.length+" sites";
 $("headline").textContent=nameOf(s);
 $("coords").textContent="Row "+s.row+"  /  Column "+s.col+"  /  "+s.axis+" direction";
 $("verdict").classList.toggle("no",!r.export);
 $("status").textContent=r.export?"Two review candidates":"Export withheld";
 const scores=item.scores||{},poor=scores.continuation!==undefined&&scores.continuation<.5;
 $("reason").textContent=r.export?(poor?"Low reference agreement. Geometry checks passed, but the sheet assignments are unreliable.":"Both patches passed local geometry checks. Verify their identity in the scan."):(r.reasons.join(". ")+". Paths shown for diagnosis only.");
 $("numbers").replaceChildren();addRow("numbers",["Median gap",Math.abs(r.median_gap).toFixed(1)+" vox"]);addRow("numbers",["Maximum shift",r.peak_shift.toFixed(1)+" vox"]);
 addRow("numbers",["Mesh contacts",r.contacts]);addRow("numbers",["Self-contacts",r.geometry.reduce((a,g)=>a+g.intersections,0)]);
 $("bars").replaceChildren();$("pairtitle").hidden=!item.scores;
 for(const key of ["guide","nearest","greedy","columns","continuation","retrace"]){
 if(scores[key]===undefined)continue;
 let row=el("div"),name=el("span"),bar=el("div"),fill=el("div"),val=el("span");
 row.className="barrow"+(key==="continuation"?" accent":"");name.textContent=names[key];bar.className="bar";bar.append(fill);
 fill.style.width=pct(scores[key]);val.textContent=pct(scores[key]);row.append(name,bar,val);$("bars").append(row)
 }
 $("explain").textContent=item.scores?"Both paths within five voxels at the same grid position, before filtering. Reference surfaces from "+(s.group==="139"?"VOLUTA.":"the two original meshes."):(s.cohort==="control"?"Control with no injected switch.":s.cohort==="audit"?"The published audit marks a jump but provides no target paths.":"No paired reference for this site.");
 $("slice").max=item.sections.length-1;
 if(item.sections.length>9)$("slice").value=Math.floor(item.sections.length/2);
 draw();comparison(item);
}
$("prev").onclick=()=>select(chosen-1);$("next").onclick=()=>select(chosen+1);
$("pick").onchange=e=>select(+e.target.value);
$("slice").oninput=draw;
$("hide").onclick=()=>{hide=!hide;$("hide").textContent=hide?"Show paths":"Hide paths";draw();comparison(data.items[chosen])};
for(const id of ["guide","first","last"])$(id).onchange=()=>{draw();comparison(data.items[chosen])};
["fl1","fl2"].forEach((id,i)=>$(id).onclick=()=>{anchor=i;$("fl1").classList.toggle("selected",!i);$("fl2").classList.toggle("selected",!!i);comparison(data.items[chosen])});
data.items.forEach((it,i)=>{const s=it.report.site;$("pick").add(new Option(String(s.id).padStart(2,"0")+"   /   "+labels[s.cohort]+"   /   "+nameOf(s),i))});
$("nav").hidden=data.items.length===1;$("overall").hidden=!data.summary;$("credits").hidden=!data.summary&&!data.items[0].counts;
if(data.summary){for(const row of data.summary.rows)addRow("summary",row);$("comparison").textContent=data.summary.comparison;$("caution").textContent=data.summary.caution}
select(0);
</script></body></html>
"""


if __name__ == "__main__":
    main()
