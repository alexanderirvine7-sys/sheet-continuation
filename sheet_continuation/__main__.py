"""Trace a suspected jump and save a separate review package."""

from pathlib import Path
import argparse, json, hashlib
from . import tifxyz, volume, core, review


def run(guide, scan, row, column, axis, out, cache, pitch=2.5, max_mib=192, adaptive=False):
    guide, out = Path(guide), Path(out)
    if out.exists():
        raise FileExistsError("Provide a new output directory")
    if not 1.5 <= pitch <= 3.5:
        raise ValueError("This version expects 1.5 to 3.5 voxels per tracking step")
    grid, meta = tifxyz.read(guide)
    xyz, n, d = tifxyz.field(grid, row, column, axis)
    ct = volume.sample(scan, xyz, n, d, cache, max_mib)
    shifts, points, report = core.solve(xyz, n, ct, pitch, adaptive=adaptive)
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
    p.add_argument("--row", required=True, type=int, help="Zero-based center row")
    p.add_argument("--column", required=True, type=int, help="Zero-based center column")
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
