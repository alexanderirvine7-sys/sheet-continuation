"""Reproduce the long strip, measurements and matched CT comparison."""

from pathlib import Path
from argparse import ArgumentParser
import json, csv
import numpy as np
from scipy.ndimage import map_coordinates
import tifffile
from sheet_continuation import strip, volume, review
from .cases import CT139
from .download import download
from . import greedy, axial, distance

KNOTS = [(45, 52), (50, 80), (51, 100), (53, 148)]


def material_area(p):
    """Area on NW-SE triangles, in square millimeters at nominal voxel scale."""
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]
    total = sum(np.linalg.norm(np.cross(q - a, c - a), axis=-1).sum() for q in (b, d))
    return float(0.5 * total * (9.362e-3) ** 2)


def retrace(root, rc):
    base = root / "retrace/w047/tifxyz-w047-split/w047"
    coords = 2 * (rc[:, ::4, ::4] - np.array([32, 28])[:, None, None])
    out = []
    for side in "AB":
        folder = base / f"w047-split_{side}.tifxyz"
        grid = np.stack([tifffile.imread(folder / f"{k}.tif") for k in "xyz"])
        if np.any(coords < 0) or np.any(coords.max((1, 2)) > np.array(grid.shape[1:]) - 1):
            raise ValueError("Retrace does not cover chart")
        ok = map_coordinates((grid >= 0).all(0).astype(float), coords, order=1)
        if ok.min() < 1 - 1e-8:
            raise ValueError("Missing Retrace data")
        out.append(np.stack([map_coordinates(q, coords, order=1) for q in grid], -1))
    return np.stack(out)


def flat(p, root):
    # 20.5 nominal voxels per guide interval, three samples through the thickness.
    coords = np.meshgrid(np.linspace(0, 28, 288), np.linspace(0, 208, 2133), indexing="ij")
    xyz = np.stack(
        [map_coordinates(plane.astype(float), coords, order=1) for plane in p.transpose(2, 0, 1)],
        -1,
    )
    dy, dx = np.gradient(xyz, axis=(0, 1))
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)

    def sample(j):
        cut = slice(j, j + 192)
        return volume.sample(CT139, xyz[:, cut], n[:, cut], [-1, 0, 1], root / "chunks").mean(-1)

    return np.concatenate([sample(j) for j in range(0, xyz.shape[1], 192)], axis=1)


def run(root, out):
    download(root, ["139", "retrace", "voluta"])
    x, n, rc, ct, z, p, report = strip.run(root / "139/w047", CT139, KNOTS, out, root / "chunks")
    if not report["export"]:
        raise ValueError("Strip failed export checks")
    print("CT", report["ct_sha256"], flush=True)
    guide = x[::4, ::4].astype("f4")
    g = (guide + n[::4, ::4] * greedy.trace(ct)[:, ::4, ::4, None]).astype("f4")
    methods = dict(
        guide=np.stack([guide, guide]), greedy=g, continuation=p, retrace=retrace(root, rc)
    )
    points = np.stack(list(methods.values()))
    d = np.stack(
        [
            distance.distances(
                points[:, i], distance.load(root / "voluta" / f"PHerc0139_t{46 + i:03}")
            )[0]
            for i in range(2)
        ],
        1,
    )
    hits = (d <= 5).all(1)
    site = dict(
        id=0,
        cohort="reported",
        group="139",
        axis="y",
        row=51,
        col=100,
        mesh="w047 · Continuous strip",
    )
    item = review.entry(ct, z, dict(report, site=site))
    item["centers"] = rc[:, 56, ::8].T.round(2).tolist()
    item["scores"] = {key: float(h.mean()) for key, h in zip(methods, hits)}
    item["counts"] = [
        {key: int(h[:, j].sum()) for key, h in zip(methods, hits)}
        for j in range(0, hits.shape[2], 2)
    ]
    review.save([item], out / "review.html")
    results = {}
    for name, qs, e, h in zip(methods, points, d, hits):
        results[name] = dict(
            positions=h.size,
            paired=int(h.sum()),
            first=int((e[0] <= 5).sum()),
            last=int((e[1] <= 5).sum()),
            area_mm2=[material_area(q.astype(float)) for q in qs],
            center_length_mm=[
                float(np.linalg.norm(np.diff(q[14], axis=0), axis=-1).sum() * 9.362e-3) for q in qs
            ],
        )
    print(results, flush=True)
    (out / "comparison.json").write_text(json.dumps(results, indent=2))
    with (out / "by_column.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["guide_column", "positions", *methods])
        for i, counts in enumerate(hits.sum(1).T):
            w.writerow([48 + i / 2, hits.shape[1], *counts])
    from .stripfigure import figure

    maps = {
        k: [flat(q, root) for q in (v[:1] if k == "guide" else v)]
        for k, v in methods.items()
        if k != "greedy"
    }
    sections = []
    for col in (80, 107):
        center = np.rint(guide[14, 2 * (col - 48)]).astype(int)
        x0, y0, z0 = map(int, center - [160, 120, 0])
        img = volume._remote(
            CT139,
            root / "chunks",
            np.array([z0, y0, x0]),
            np.array([z0 + 1, y0 + 240, x0 + 320]),
            192 * 2**20,
        )[0]
        lines = {
            k: [axial.intersect(q, z0) - [x0, y0] for q in (v[:1] if k == "guide" else v)]
            for k, v in methods.items()
        }
        sections.append((col, z0, img, lines))
    figure(hits, maps, sections, out / "Strip.png")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.out)
