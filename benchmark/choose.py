"""Select new PHerc. 1447 windows using only the three published TIFXYZ grids.

Run python choose.py PATH_TO_FOLDER_CONTAINING_w058_w060_w062
"""

import argparse
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

INITIAL = [
    ("w058", "w060", 108, 183),
    ("w058", "w060", 145, 79),
    ("w060", "w062", 67, 185),
    ("w058", "w060", 66, 151),
    ("w060", "w062", 190, 258),
    ("w058", "w060", 101, 232),
]
PAIRS = [("w058", "w060"), ("w060", "w062")]
SEED = 1492


def dot(x, y):
    return np.sum(x * y, axis=-1)


def correspondence(g, t):
    dr, dc = np.gradient(g, axis=(0, 1))
    normal = np.cross(dc, dr)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-10)
    ij = np.stack(np.unravel_index(cKDTree(t.reshape(-1, 3)).query(g)[1], t.shape[:2]), -1).astype(
        float
    )
    ok = (g > 0).all(-1)
    for step in range(7):
        y, x = (
            np.minimum(np.maximum(np.floor(ij), 0), np.array(t.shape[:2]) - 2)
            .astype(int)
            .transpose(2, 0, 1)
        )
        a, b = (ij - np.stack((y, x), -1)).transpose(2, 0, 1)[..., None]
        t0 = t[y, x]
        dy = t[y + 1, x] - t0
        dx = t[y, x + 1] - t0
        m = t[y + 1, x + 1] - t0 - dy - dx
        q = t0 + dy * a + dx * b + m * a * b
        v, u = dy + b * m, dx + a * m
        det = dot(v, np.cross(u, normal))
        ok &= np.abs(det) >= 1e-5
        delta = np.stack((dot(g - q, np.cross(u, normal)), dot(g - q, np.cross(normal, v))), -1)
        ij += np.clip(delta / np.where(ok, det, 1)[..., None], -2, 2)
    d = dot(q - g, normal)
    ok &= (np.linalg.norm(q - g - d[..., None] * normal, axis=-1) <= 0.01) & (d > 5) & (d < 55)
    ok &= (a[..., 0] >= 0) & (a[..., 0] <= 1) & (b[..., 0] >= 0) & (b[..., 0] <= 1)
    ok &= (
        (t[y, x] > 0).all(-1)
        & (t[y + 1, x] > 0).all(-1)
        & (t[y, x + 1] > 0).all(-1)
        & (t[y + 1, x + 1] > 0).all(-1)
    )
    halo = minimum_filter(ok, (23, 17), mode="constant", cval=0)
    halo &= minimum_filter((g > 0).all(-1), (25, 19), mode="constant", cval=0)
    core = minimum_filter((d >= 16) & (d <= 40), (15, 9), mode="constant", cval=0)
    return np.argwhere(halo & core), np.stack([y, x], -1), d


def select(root, *, seed=SEED, excluded=INITIAL, rounds=3):
    rng = np.random.default_rng(seed)
    grids = {
        w: np.stack([tifffile.imread(root / w / (axis + ".tif")) for axis in "xyz"], -1).astype(
            float
        )
        for w in ("w058", "w060", "w062")
    }
    allowed = {}
    maps = {}
    gaps = {}
    for key in PAIRS:
        ix, maps[key], gaps[key] = correspondence(*(grids[w] for w in key))
        allowed[key] = iter(rng.permutation(ix))

    def footprint(k, j, r, c):
        # Include the ring used for centered differences and every donor-cell corner.
        ij = maps[k, j][r - 11 : r + 12, c - 8 : c + 9].reshape(-1, 2)
        limits = {
            k: (np.array([r - 12, c - 9]), np.array([r + 12, c + 9])),
            j: (ij.min(0), ij.max(0) + 1),
        }
        box = []
        for w, ((y, x), (z, t)) in limits.items():
            p = grids[w][y : z + 1, x : t + 1].reshape(-1, 3)
            box.extend(p[(p > 0).all(1)])
        # Conservative physical exclusion spanning both rectangular halos and 78-voxel rays.
        limits["xyz"] = np.min(box, 0) - 78, np.max(box, 0) + 78
        return limits

    def overlaps(a, b):
        return any(
            np.all(a[k][1] >= b[k][0]) and np.all(b[k][1] >= a[k][0]) for k in a.keys() & b.keys()
        )

    used = [footprint(*case) for case in excluded]
    result = []
    for key in PAIRS * rounds:
        for r0, c0 in allowed[key]:
            r, c = int(r0), int(c0)
            candidate = footprint(*key, r, c)
            if any(overlaps(candidate, f) for f in used):
                continue
            used.append(candidate)
            d = gaps[key][r - 7 : r + 8, c - 4 : c + 5]
            result.append((*key, r, c))
            print(result[-1], np.percentile(d, [0, 50, 100]).round(3).tolist(), flush=True)
            break
        else:
            raise RuntimeError("Insufficient geometry-only candidates")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    select(parser.parse_args().root)
