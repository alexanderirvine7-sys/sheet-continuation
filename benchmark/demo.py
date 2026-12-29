"""Run the bundled CT slab without network access or model weights."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from sheet_continuation import core, review, tifxyz
from .cases import catalog
from .run import digest


def demo(out, *, adaptive=False):
    case = catalog()[1]
    sample = Path(__file__).with_name("example.npz")
    with np.load(sample) as a:
        x, n, ct = a["xyz"], a["n"], a["ct"]
        meta = json.loads(str(a["meta"]))
    expected = json.loads(sample.with_name("ct_sha256.json").read_text())["1"]
    if digest(ct) != expected:
        raise ValueError("The bundled CT sample differs from the benchmark")
    z, p, report = core.solve(x, n, ct, adaptive=adaptive)
    report["method"] = "adaptive" if adaptive else "independent"
    report["site"] = dict(
        id=1,
        cohort="reported",
        mesh=case.mesh,
        group="139",
        row=case.row,
        col=case.col,
        axis=case.axis,
    )
    out.mkdir(parents=True, exist_ok=False)
    review.save([review.entry(ct, z, report)], out / "review.html")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["export"]:
        raise RuntimeError("Example failed its geometry checks. See report.json")
    for anchor, g in zip(("first", "last"), p):
        info = dict(
            volume=case.volume,
            center=[case.row, case.col],
            guide=case.mesh,
            anchor=anchor,
            method=report["method"],
            license="CC BY-NC 4.0. See DATA.md",
            status="Experimental candidate. Verify in CT before use.",
        )
        tifxyz.write(out / (anchor + ".tifxyz"), g, meta, case.axis, info)
    print(f"Two 29 x 17 TIFXYZ candidates. Median separation {report['median_gap']:.2f} voxels.")
    print(out / "review.html")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--adaptive", action="store_true")
    demo(**vars(parser.parse_args()))
