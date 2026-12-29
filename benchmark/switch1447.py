"""Create artificial PHerc1447 sheet switches on two measured TIFXYZ surfaces.

This is a geometric test with measured guide and donor surfaces, not a
ground-truth annotation of papyrus centerlines. Use the mesh directory populated by benchmark.download.
"""

from pathlib import Path
import numpy as np
import tifffile

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/"
SHAPE = (24297, 8343, 8343)
CASES = [
    ("w058", "w060", 108, 183),
    ("w058", "w060", 145, 79),
    ("w060", "w062", 67, 185),
    ("w058", "w060", 66, 151),
    ("w060", "w062", 190, 258),
    ("w058", "w060", 101, 232),
]
CASES += [
    ("w058", "w060", 73, 266),
    ("w060", "w062", 178, 364),
    ("w058", "w060", 76, 93),
    ("w060", "w062", 136, 287),
    ("w058", "w060", 25, 360),
    ("w060", "w062", 145, 153),
]


def read(root, k):
    return np.stack([tifffile.imread(root / k / (ax + ".tif")) for ax in "xyz"], -1).astype(float)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def patch(root, i=0, width=4, *, case=None):
    """Returns three [23,17,3] arrays to use with field(array,11,8,'y').

    Returned arrays contain respectively the artificial guide, original
    source sheet, and second measured sheet sampled on source normals.
    """
    from scipy.spatial import cKDTree

    k1, k2, r, c = CASES[i] if case is None else case
    g = read(root, k1)[r - 12 : r + 13, c - 9 : c + 10]
    t = read(root, k2)
    dr, dc = np.gradient(g, axis=(0, 1))
    n = np.cross(dc, dr)[1:-1, 1:-1]
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    g = g[1:-1, 1:-1]
    ij = np.stack(np.unravel_index(cKDTree(t.reshape(-1, 3)).query(g)[1], t.shape[:2]), -1).astype(
        float
    )
    for _ in range(7):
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
        det = dot(v, np.cross(u, n))
        if np.any(np.abs(det) < 1e-5):
            raise ValueError("Singular donor")
        delta = (
            np.stack((dot(g - q, np.cross(u, n)), dot(g - q, np.cross(n, v))), -1) / det[..., None]
        )
        ij += np.clip(delta, -2, 2)
    d = dot(q - g, n)
    if np.linalg.norm(q - g - d[..., None] * n, axis=-1).max() > 0.01 or not np.all(
        (d > 5) & (d < 55)
    ):
        raise ValueError("Unreliable donor")
    # A smoothstep transition over width original grid intervals.
    weight = np.clip(np.arange(-11, 12) / width + 0.5, 0, 1)[:, None, None]
    blend = weight**2 * (3 - 2 * weight)
    return g + (q - g) * blend, g, q


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", type=Path, help="Path to the 1447 mesh group, e.g. cache/1447")
    args = parser.parse_args()
    for index, case in enumerate(CASES):
        guide, source, donor = patch(args.meshes, index)
        gaps = np.linalg.norm(source - donor, axis=-1)[4:-4, 4:-4]
        print(case, "gap voxels", np.percentile(gaps, [0, 50, 100]).round(2))
