"""Trace a suspected jump and save a separate review package."""

import argparse
import hashlib
import json
from pathlib import Path

from . import core, review, tifxyz, volume
from .locate import locate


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
    grid, meta = tifxyz.read(guide)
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
    xyz, n, d = tifxyz.field(grid, row, column, axis)
    ct = volume.sample(scan, xyz, n, d, cache, max_mib)
    shifts, points, report = core.solve(xyz, n, ct, pitch, adaptive=adaptive)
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
            tifxyz.write(out / (side + ".tifxyz"), p, meta, axis, dict(info, anchor=side))
    review.save([review.entry(ct, shifts, report)], out / "review.html")
    (out / "report.json").write_text(json.dumps(dict(report, **info), indent=2), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("guide", type=Path, help="Input TIFXYZ directory")
    p.add_argument("scan", help="Local Zarr array or public HTTPS level URL in ZYX order")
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
    p.add_argument("--row", type=int, help="Zero-based center row")
    p.add_argument("--column", type=int, help="Zero-based center column")
    p.add_argument(
        "--axis", required=True, choices=("x", "y"), help="x follows columns, y follows rows"
    )
    p.add_argument(
        "--pitch",
        type=float,
        default=2.5,
        help="Approximate guide spacing in voxels divided by eight",
    )
    p.add_argument("--out", type=Path, required=True, help="New directory")
    p.add_argument("--cache", type=Path, default=Path("cache/chunks"))
    p.add_argument("--max-mib", type=int, default=192)
    p.add_argument(
        "--adaptive",
        action="store_true",
        help="Experimentally share motion when measured slopes disagree with the two traces",
    )
    report = run(**vars(p.parse_args()))
    print(
        "Two candidates for review"
        if report["export"]
        else "No export. " + ", ".join(report["reasons"])
    )


if __name__ == "__main__":
    main()
