"""Plot the numerical data carried by the offline review. Requires Matplotlib."""

from pathlib import Path
import json, base64, argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def array(img):
    w, h, s = img
    return np.frombuffer(base64.b64decode(s), dtype=np.uint8).reshape(h, w)


def plate(item, path):
    ref = item["detail"]
    r = item["report"]
    case = r["site"]
    k = case["id"]
    colors = ["#4dfbd9", "#ffb54b"]
    dark = "#152d2e"
    ink = "#174743"
    methods = {
        "guide": "Original guide",
        "greedy": "Greedy tracker",
        "continuation": "Continuation",
        "retrace": "TIFXYZ Retrace",
    }
    methods = {key: v for key, v in methods.items() if key in ref["flat"]}
    w = len(methods)
    width = 3.28 * w + 1.24
    f = plt.figure(figsize=(width, 10.2), facecolor="#f7f6f2")

    def text(x, y, txt, size=10, color=dark, bold=False, **kw):
        f.text(x, y, txt, size=size, color=color, weight="bold" if bold else "normal", **kw)

    text(0.027, 0.956, f"PHerc. 139    /    {case['mesh']}    /    Site {k:02d}", 20, bold=True)
    text(
        0.973,
        0.958,
        "Review candidates" if r["export"] else "Withheld from export",
        12,
        "#177562" if r["export"] else "#ae471a",
        True,
        ha="right",
    )
    text(
        0.027,
        0.920,
        f"Row {case['row']}, column {case['col']}    ·    9.362 µm voxels    ·    The two colors follow paths from opposite edges of the patch.",
        10.8,
    )
    start = 0.715 / width
    stride = (0.982 - start) / w
    cell = stride - 0.013
    imgspec = [(0.664, 1.70), (0.480, 1.70), (0.149, 3.18)]
    for j, (y, height) in enumerate(imgspec):
        text(
            0.029,
            y + height / 20.4,
            ["From left", "From right", "XY section"][j],
            10,
            ink,
            True,
            rotation=90,
            ha="center",
            va="center",
        )
    for i, (key, title) in enumerate(methods.items()):
        left = start + i * stride
        text(left, 0.867, title, 12, ink if key == "continuation" else dark, True)
        for j, (y, height) in enumerate(imgspec):
            ax = f.add_axes([left, y, cell, height / 10.2], facecolor=dark)
            z = (
                array(ref["flat"][key][0 if key == "guide" else j])
                if j < 2
                else array(ref["image"])
            )
            ax.imshow(z, vmin=24, vmax=168, cmap="gray", interpolation="bilinear", aspect="equal")
            ax.set_axis_off()
            if j == 2:
                for ix, t in enumerate(ref["traces"][key]):
                    color = "white" if key == "guide" else colors[ix]
                    for lw, c in [(2.4, "#183033"), (1.45, color)]:
                        ax.add_collection(
                            LineCollection(t, linewidths=lw, colors=c, capstyle="round")
                        )
                scale = 500 / 9.362
                a, b = z.shape
                ax.plot([6, 6 + scale], [a - 8, a - 8], lw=2, color="white")
            else:
                ax.plot(
                    [0, 1],
                    [1, 1],
                    lw=3,
                    color=colors[j] if key != "guide" else "#65716d",
                    transform=ax.transAxes,
                    clip_on=False,
                )
        val = item["scores"][key]
        text(left, 0.118, f"{val:.1%}  paired agreement", 10.5, ink, True)
    x, y, z = ref["origin"]
    text(
        0.027,
        0.078,
        f"XY slice z = {z}   ·   Origin ({x}, {y})   ·   White bar 0.5 mm   ·   Both paths must fall within 5 voxels of their VOLUTA targets.",
        9.3,
    )
    text(
        0.027,
        0.054,
        "Flat views show mean CT at offsets −1, 0 and +1 voxel. The original guide is repeated. All panels use a 24–168 intensity window.",
        9,
    )
    text(
        0.027,
        0.026,
        "Vesuvius Challenge CT scans  /  VOLUTA  /  TIFXYZ Retrace     •     Adapted under CC BY-NC 4.0. See DATA.md.",
        8.7,
        "#556664",
    )
    f.savefig(path, dpi=135)
    plt.close(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    html = a.review.read_text(encoding="utf-8")
    data = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])[0]
    a.out.mkdir(parents=True, exist_ok=False)
    for item in data["items"]:
        if "detail" in item:
            plate(item, a.out / ("site-%02d.png" % item["report"]["site"]["id"]))
