"""Bounded trilinear reads of uint8 CT in Z,Y,X order."""

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import numpy as np
import requests
from scipy.ndimage import map_coordinates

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
