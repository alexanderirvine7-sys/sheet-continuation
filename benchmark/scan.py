"""Independent PHerc0139 validation in 20260319133554, level 2.

Use the released r1 affine without local re-registration. Inputs to the
tracking code come only from 20250728140407. Use a distinct cache.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
import hashlib, itertools, json
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from scipy.ndimage import map_coordinates

ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/"
SCAN = ROOT + "volumes/20260319133554-2.403um-0.2m-77keV-masked.zarr/"
AFFINE = ROOT + "transforms/20260319133554-to-20250728140407-r1/fit/transform.json"
META = {
    "transform.json": AFFINE,
    "metadata.json": SCAN + "2/.zarray",
    "attrs.json": SCAN + ".zattrs",
}
B = 128
_threads = local()


def read(url, dest, size=None):
    if not dest.is_file():
        if not hasattr(_threads, "s"):
            _threads.s = requests.Session()
            _threads.s.mount(
                "https://",
                HTTPAdapter(
                    max_retries=Retry(
                        total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504)
                    )
                ),
            )
        r = _threads.s.get(url, timeout=(10, 40))
        r.raise_for_status()
        if size is not None and len(r.content) != size:
            raise ValueError(f"Bad size {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
    raw = dest.read_bytes()
    if size is not None and len(raw) != size:
        raise ValueError(f"Bad cache size {dest}")
    return hashlib.sha256(raw).hexdigest()


def register(root):
    entries = {k: read(url, root / k) for k, url in META.items()}
    m = json.loads((root / "metadata.json").read_bytes())
    expected = dict(
        shape=[4842, 6527, 6527],
        chunks=[128] * 3,
        dtype="|u1",
        order="C",
        filters=None,
        compressor=None,
        dimension_separator="/",
        zarr_format=2,
    )
    if not all(m[k] == v for k, v in expected.items()):
        raise ValueError("Unexpected layout for validation scan")
    t = json.loads((root / "transform.json").read_bytes())
    if not t["fixed_volume"].startswith("20250728140407-") or t["schema_version"] != "1.0.0":
        raise ValueError("Wrong affine")
    return np.array(t["transformation_matrix"]), entries


def moving(xyz, affine, offset=1.5):
    # Level 2 is downsampled by 4. A 4-sample bin has its centre at 1.5.
    v = (xyz - affine[:, 3]) @ np.linalg.inv(affine[:, :3]).T
    return (v - offset) / 4


def keys(xyz, n, affine):
    ends = xyz[:, :, None, :] + n[:, :, None, :] * np.array([-78, 78])[None, None, :, None]
    y = moving(ends, affine).reshape(-1, 3)[:, ::-1]
    lo, hi = np.floor(y.min(0) - 1).astype(int), np.ceil(y.max(0) + 1).astype(int)
    if (lo < 0).any() or (hi >= [4842, 6527, 6527]).any():
        raise ValueError("Outside validation scan")
    return list(itertools.product(*(range(a // B, b // B + 1) for a, b in zip(lo, hi))))


def chunkpath(root, k):
    return root / "chunks" / "_".join(map(str, k))


def fetch(cases, root):
    affine, meta = register(root)
    pinned = json.loads(Path(__file__).with_name("validation_inputs.json").read_text())
    if meta != pinned["metadata_sha256"]:
        raise ValueError("Unexpected validation metadata")
    inventory = []
    for i in range(9):
        with np.load(cases / f"{i}.npz") as p:
            inventory.append(keys(p["xyz"], p["n"], affine))
    all_keys = sorted(set.union(*map(set, inventory)))
    if set("/".join(map(str, k)) for k in all_keys) != set(pinned["chunk_sha256"]):
        raise ValueError("Unexpected set of validation chunks")
    if len(all_keys) * B**3 > 790_000_000:
        raise ValueError("Safety limit exceeded")
    print(len(all_keys), "validation chunks required", flush=True)

    def get(k):
        key = "/".join(map(str, k))
        return key, read(SCAN + "2/" + key, chunkpath(root, k), B**3)

    with ThreadPoolExecutor(4) as pool:
        sha = dict(pool.map(get, all_keys))
    if sha != pinned["chunk_sha256"]:
        raise ValueError("Validation checksum mismatch")
    record = dict(
        metadata=META,
        metadata_sha256=meta,
        url=SCAN + "2/",
        cases=inventory,
        chunk_sha256=sha,
        bytes=len(sha) * B**3,
    )
    (root / "hashes.json").write_text(json.dumps(record, indent=2) + "\n")
    return affine, inventory


def block(root, chunks):
    lo = np.min(chunks, axis=0) * B
    v = np.empty((np.max(chunks, axis=0) + 1) * B - lo, dtype=np.uint8)
    for k in chunks:
        start = np.array(k) * B - lo
        v[tuple(slice(j, j + B) for j in start)] = np.fromfile(chunkpath(root, k), "u1").reshape(
            B, B, B
        )
    return v, lo


def intensity(xyz, affine, volume, offset=1.5):
    v, lo = volume
    q = moving(xyz, affine, offset)[..., ::-1] - lo
    if (q < 0).any() or (q > np.array(v.shape) - 1).any():
        raise ValueError("Point outside loaded region")
    return map_coordinates(v, np.moveaxis(q, -1, 0), order=1, output=np.float32)
