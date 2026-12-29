"""Compare every new controlled switch using the same central CT section."""

from pathlib import Path
from argparse import ArgumentParser
import csv, json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .tilted import guides
from .run import digest, reference
from .distance import distances
from sheet_continuation import core, tifxyz


def plot(root, results, out, dpi=140):
    cases = json.loads((results / "cases.json").read_text())
    with (results / "scores.csv").open() as f:
        table = list(csv.DictReader(f))
    rows = {(int(t["index"]), t["kind"], t["method"]): t for t in table}
    assert len(cases) == 24 and len(rows) == 72
    dark = "#163635"
    ink = "#166553"
    dim = "#506966"
    warm = "#a44327"
    w, h = 1580, 2030
    fig = plt.figure(figsize=(w / 100, h / 100), facecolor="#f9f8f3")

    def text(x, y, s, size=12, color=dark, bold=False, **kwargs):
        fig.text(
            x / w,
            1 - y / h,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            **kwargs,
        )

    def panel(x, y, width, height):
        ax = fig.add_axes([x / w, 1 - (y + height) / h, width / w, height / h])
        ax.set_axis_off()
        return ax

    text(
        45,
        47,
        "PHERC. 1447     /     VOLUME 20250521151220     /     12 NEW LOCATIONS",
        12,
        ink,
        True,
    )
    text(45, 99, "Following both paths through a tilted switch", 28, dark, True)
    text(
        45,
        139,
        "Each pair shows the same CT section. The switch was introduced between two published surfaces. Cyan and amber trace from opposite edges.",
        13,
    )
    text(
        45,
        166,
        "Percentages use all 493 positions per patch, including withheld pairs. Dark green below each image marks a match to both targets within five voxels.",
        12.5,
    )
    for j, (key, title) in enumerate(
        (("greedy", "Greedy"), ("independent", "Standard"), ("adaptive", "Adaptive"))
    ):
        total = sum(int(rows[i, "tilted", key]["paired"]) for i in range(12))
        text(
            45 + 508 * j,
            222,
            f"{title}     {total / 5916:.1%}    ·    {total:,} / 5,916",
            15,
            ink if j == 2 else dark,
            True,
        )
    for case in cases:
        if case["kind"] != "tilted":
            continue
        i = case["index"]
        source, donor, row, col = case["case"]
        xx = 45 + 508 * (i % 3)
        yy = 279 + 415 * (i // 3)
        guide, _, design = guides(root, case["case"], i)
        x, n, _ = tifxyz.field(guide, 11, 8, "y")
        ct = np.load(root / "tilted" / f"{i:02d}-tilted.npy")
        if digest(ct) != case["ct_sha256"]:
            raise ValueError("Changed CT samples")
        targets = [root / "1447" / a for a in [source, donor]]
        if design["reverse"]:
            targets.reverse()
        text(xx, yy, f"{i + 1:02}    /    {source}    /    Row {row}, column {col}", 13, dark, True)
        raw = []
        for j, key in enumerate(("independent", "adaptive")):
            xx0 = xx + 239 * j
            r = rows[i, "tilted", key]
            count = int(r["paired"])
            name = "Adaptive" if j else "Standard"
            held = r["export"] == "False"
            text(
                xx0,
                yy + 31,
                f"{name}    {count / 493:.1%}" + ("   *" if held else ""),
                12,
                ink if j else dim,
                True,
            )
            z, p, report = core.solve(x, n, ct, adaptive=bool(j))
            test = np.stack([distances(p[k], reference(a))[0] for k, a in enumerate(targets)])
            hits = (test <= 5).all(0)
            assert count == hits.sum() and report["export"] == (not held)
            a = panel(xx0, yy + 43, 227, 194)
            a.imshow(
                ct[:, 32, :].T,
                extent=(-0.5, 112.5, 78.5, -78.5),
                cmap="gray",
                vmin=24,
                vmax=168,
                interpolation="bilinear",
                aspect="auto",
            )
            a.axhline(0, color="#ffffff", lw=0.8, ls="--", alpha=0.8)
            for b, color in enumerate(("#4efddd", "#ffc552")):
                a.plot(z[b, :, 32], color=dark, lw=2.7)
                a.plot(z[b, :, 32], color=color, lw=1.45)
            a.set_xlim(-0.5, 112.5)
            a.set_ylim(55, -55)
            a = panel(xx0, yy + 243, 227, 75)
            rgb = np.where(hits.T[:, :, None], [25, 113, 91], [219, 220, 210]).astype(np.uint8)
            a.imshow(rgb, aspect="auto", interpolation="nearest")
            a.axhline(8, color="white", lw=0.65)
            ctrl = rows[i, "control", key]["export"] == "True"
            text(
                xx0,
                yy + 344,
                "Control split" if ctrl else "Control withheld",
                11.8,
                warm if ctrl else dim,
                ctrl,
            )
            raw.append(count)
        delta = (raw[1] - raw[0]) / 493 * 100
        text(
            xx,
            yy + 374,
            f"Change   {delta:+.1f} percentage points",
            12,
            ink if delta >= 0 else warm,
            True,
        )
    text(
        45,
        1959,
        "* Geometry or separation checks withheld these pairs. White dashes show the guide. The white line on the match map marks the displayed section.",
        11.8,
        dim,
    )
    text(
        45,
        1988,
        "CT and meshes adapted from Angelotti et al., Vesuvius Challenge. CC BY-NC 4.0. All twelve control guides are unmodified. No ink or letter recognition is measured.",
        11.8,
        dim,
    )
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plot(args.cache, args.results, args.out)
