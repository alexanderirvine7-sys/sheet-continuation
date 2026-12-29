"""Trace a long switch from a polyline of approximate (row, column) centers."""

from pathlib import Path
from argparse import ArgumentParser
import hashlib, json
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import PchipInterpolator
from . import core, volume, tifxyz, validate, review


def field(grid, knots, axis="y", margin=4):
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


def solve(grid, scan, knots, cache, axis="y", margin=4, pitch=2.5):
    if not 1.5 <= pitch <= 3.5:
        raise ValueError("Expected pitch from 1.5 to 3.5")
    x, n, rc = field(grid, knots, axis, margin)
    d = np.arange(-78, 79)
    # Only CT access is tiled. The tracker runs once across the whole width.
    ct = np.empty((*x.shape[:2], len(d)), dtype="f4")
    for i in range(0, ct.shape[1], 96):
        cut = slice(i, i + 96)
        ct[:, cut] = volume.sample(scan, x[:, cut], n[:, cut], d, cache)
    z, p, report = core.solve(x, n, ct, pitch)
    if report["export"]:
        alt = [validate.check(g[:, ::-1]) for g in p]
        contact = validate.between(*(g[:, ::-1] for g in p))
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


def run(guide, scan, knots, out, cache, axis="y", margin=4, pitch=2.5):
    guide, out = Path(guide), Path(out)
    if out.exists():
        raise FileExistsError("Provide a new output directory")
    grid, meta = tifxyz.read(guide)
    solved = solve(grid, scan, knots, cache, axis, margin, pitch)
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
    item = review.entry(ct, z, dict(report, site=site))
    item["centers"] = rc[:, 56, ::8].T.round(2).tolist()
    review.save([item], out / "review.html")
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
            tifxyz.write(out / (anchor + ".tifxyz"), g, meta, axis, info)
    return solved


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("guide", type=Path)
    parser.add_argument("scan")
    parser.add_argument(
        "--knots",
        nargs="+",
        type=lambda p: tuple(map(float, p.split(","))),
        required=True,
        help="Approximate switch centers as row,column pairs",
    )
    parser.add_argument("--axis", choices=("x", "y"), default="y")
    parser.add_argument("--margin", type=int, default=4)
    parser.add_argument("--pitch", type=float, default=2.5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache/chunks"))
    *_, report = run(**vars(parser.parse_args()))
    print(
        "Two strip candidates for review"
        if report["export"]
        else "Withheld. " + ", ".join(report["reasons"])
    )
