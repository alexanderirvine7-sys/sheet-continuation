"""Render the measured CT texture of a patch at nominal level-zero UV pitch.

For the PHerc0139 guide, each original mesh interval spans about 20.5
nominal scan voxels. These meshes are subdivided 2x. Linear interpolation
of each XYZ cell, followed by trilinear CT samples one voxel to either
side of the surface and on it, gives the three-sample mean. No filtering,
contrast enhancement, normalization or sharpening is applied here.

Pixels are in tracking order (first anchor on top). The nominal UV pitch
is not a correction for local physical stretch. Through-plane averaging
can mix material when sheets touch. This view does not predict ink.
"""

from pathlib import Path
import argparse

import numpy as np
from scipy.ndimage import map_coordinates

from sheet_continuation import core, tifxyz, volume
from benchmark import greedy
from benchmark.cases import catalog, alternative


def flat(xyz, sampler, pitch=10.25):
    """Return mean CT, float32 [rows,columns]. sampler(x,n,d) -> CT [H,W,D]."""
    xyz = np.asarray(xyz, dtype=float)
    if (
        xyz.shape != (29, 17, 3)
        or not np.isfinite(xyz).all()
        or xyz.min() < 0
        or not np.isfinite(pitch)
        or not 1 <= pitch <= 30
    ):
        raise ValueError("Need complete 29x17 tracking-order geometry and nominal pitch")
    # Endpoint inclusive. Use nearest integer (half up) for each span.
    dims = tuple(int(np.floor(span * pitch + 0.5)) + 1 for span in (28, 16))
    rc = np.meshgrid(np.linspace(0, 28, dims[0]), np.linspace(0, 16, dims[1]), indexing="ij")
    points = np.stack(
        [map_coordinates(q, rc, order=1, mode="nearest") for q in xyz.transpose(2, 0, 1)], -1
    )
    dr, dc = np.gradient(points, axis=(0, 1))
    normal = np.cross(dc, dr)
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.min(length) < 1e-9:
        raise ValueError("Degenerate cell in render")
    intensity = sampler(points, normal / length, np.array([-1.0, 0.0, 1.0]))
    if intensity.shape != dims + (3,) or not np.isfinite(intensity).all():
        raise ValueError("Invalid samples in render")
    return intensity.mean(-1, dtype=np.float32)


def grids(site, root, results=None):
    """Return matched half-grid XYZ and export status, including withheld fits."""
    root = Path(root)
    with np.load(root / "cases" / f"{site.id}.npz") as a:
        x, n, ct = a["xyz"], a["n"], a["ct"]
    _, pair, report = core.solve(x, n, ct, site.pitch)
    if results is not None and report["export"]:
        restored = []
        for anchor in ("first", "last"):
            path = Path(results) / "patches" / f"{site.id:02d}-{anchor}.tifxyz"
            stored, _ = tifxyz.read(path)
            restored.append(stored.swapaxes(0, 1) if site.axis == "x" else stored)
        if not np.array_equal(pair, np.stack(restored)):
            raise ValueError("Stored and recomputed meshes differ")
        pair = np.stack(restored)
    g = x[::4, ::4]
    baseline = g + n[::4, ::4] * greedy.trace(ct)[:, ::4, ::4, None]
    methods = dict(
        guide=np.stack([g] * 2).astype("f4"), greedy=baseline.astype("f4"), continuation=pair
    )
    retrace = alternative(site, root)
    if retrace is not None:
        methods["retrace"] = retrace.astype("f4")
    return methods, report["export"]


def render_site(site, root, results=None, sampler=None):
    """Return (method -> [2,H,W] CT mean, geometry gate).

    First and last rows in each view correspond to the two edge anchors.
    The guide is shared by both. Pass a custom sampler for fully local CT.
    """
    methods, flag = grids(site, root, results)
    if sampler is None:

        def sampler(x, n, d):
            return volume.sample(site.volume, x, n, d, Path(root) / "chunks")

    _, meta = tifxyz.read(Path(root) / site.group / site.mesh)
    pitch = 1.0 / (2 * np.mean(meta["scale"]))
    # Normalize roundoff in published nominal scales (e.g. 10.249999).
    pitch = round(pitch, 3)
    result = {}
    for method, pair in methods.items():
        head = flat(pair[0], sampler, pitch)
        tail = head if method == "guide" else flat(pair[1], sampler, pitch)
        result[method] = np.stack([head, tail])
    return result, flag


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    for site in catalog()[:9]:
        views, ok = render_site(site, args.cache, args.results)
        np.savez(args.out / f"{site.id}.npz", **views)
        print(site.id, "exported" if ok else "withheld", list(views), flush=True)
