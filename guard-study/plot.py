"""Draw the fixed PHerc. 1447 gap-guard trial from its unmodified result files.

From the trial directory, run python plot.py --results results --out results/Guard.png
Requires matplotlib. The optional SVG output uses the same layout.
"""

from argparse import ArgumentParser
import csv
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def load(folder):
    with (folder / "scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {(int(r["index"]), r["kind"]): r for r in rows}
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    keys = [(i, kind) for i in range(12) for kind in ("control", "injected")]
    if len(rows) != len(keys) or set(data) != set(keys):
        raise ValueError("Expected the complete twelve paired sites.")
    for index, kind in keys:
        r = data[index, kind]
        for k in ("B", "G"):
            r[k] = {"True": True, "False": False}[r[k]]
        if r["G"] != (r["B"] and abs(float(r["median_gap"])) >= 12.5):
            raise ValueError("The guard decision differs from the specified threshold.")
        if kind == "injected":
            for field in ("source", "donor", "row", "column"):
                if r[field] != data[index, "control"][field]:
                    raise ValueError("Mismatched site coordinates.")
            r["raw_paired"] = int(r["raw_paired"])
            if not (r["B"] and r["G"] and 0 <= r["raw_paired"] <= 493):
                raise ValueError("The shared bar design requires both rules to export each switch.")
    ctr = [data[i, "control"] for i in range(12)]
    hits = [data[i, "injected"]["raw_paired"] for i in range(12)]
    alarms = {k: sum(c[k] for c in ctr) for k in ("B", "G")}
    changed = [i for i, r in enumerate(ctr) if r["B"] and not r["G"]]
    if not (
        alarms == summary["control_exports"] == {"B": 1, "G": 0}
        and summary["injected_exports"] == {"B": 12, "G": 12}
        and summary["paired_hits"] == {"B": sum(hits), "G": sum(hits)}
        and summary["total_positions"] == 12 * 493
        and changed == summary["prevented_controls"] == [hits.index(min(hits))]
    ):
        raise ValueError("The figure is specific to the frozen twelve-site trial.")
    return ctr, hits, alarms, changed[0]


def draw(folder, out):
    controls, hits, alarms, changed = load(folder)
    size = 640, 835
    bg, dark, muted = "#faf9f4", "#162e30", "#4c6466"
    teal, amber, pale = "#116555", "#974211", "#ffeed6"
    rail, rule = "#e1e8e4", "#b7c7c1"
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "PHerc1447"})
    fig = Figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, size[0]), ylim=(size[1], 0))
    ax.axis("off")

    def text(x, y, label, px=18, color=dark, bold=False, align="left"):
        ax.text(x, y, label, ha=align, va="center", fontsize=px * .72, color=color,
                fontweight="bold" if bold else "normal")

    def rect(x, y, width, height, color):
        ax.add_patch(Rectangle((x, y), width, height, lw=0, facecolor=color))

    text(23, 26, "PHERC. 1447    /    12 PAIRED SITES    /    FROZEN BASELINE + GAP GUARD", 14, teal, True)
    text(22, 65, "The guard blocked one control export", 27, dark, True)
    text(23, 103, "Both rules exported all 12 simulated switches.", 20)
    text(23, 130, "Paired hits stayed at " + f"{sum(hits):,} / {len(hits)*493:,} ({sum(hits)/(len(hits)*493):.1%}).", 20)
    rect(23, 155, 594, 1, rule)
    text(174, 182, "Control export", 19, dark, True, "center")
    text(460, 182, "Simulated switch", 19, dark, True, "center")
    text(23, 210, "Site", 17, muted, True)
    for x, label in [(125,"Baseline"),(224,"Guard")]:
        text(x, 210, label, 17, muted, True, "center")
    text(303, 210, "Paired hits out of 493", 17, muted, True)
    rect(23, 228, 594, 1, rule)
    for i, (c, count) in enumerate(zip(controls,hits)):
        y = 247 + 31*i
        hot = i == changed
        if hot:
            rect(15, y-15, 610, 30, pale)
            rect(15, y-15, 4, 30, amber)
        text(24, y, f"{i:02d}", 18, amber if hot else dark, hot)
        for x, k in [(125,"B"),(224,"G")]:
            color = amber if c[k] else teal if hot else muted
            text(x, y, "Yes" if c[k] else "No", 18, color, hot, "center")
        rect(303, y-7, 255, 14, rail)
        rect(303, y-7, 255*count/493, 14, amber if hot else teal)
        text(615, y, str(count), 18, amber if hot else dark, True, "right")
    rect(23, 607, 594, 1, rule)
    text(23, 629, "Total", 17, dark, True)
    for x, k in [(125,"B"),(224,"G")]:
        text(x, 629, f"{alarms[k]} / 12", 18, dark, True, "center")
    text(303, 629, "Same hits under both rules", 17, dark, True)
    rect(23, 652, 594, 1, rule)

    gap = abs(float(controls[changed]["median_gap"]))
    text(23, 676, f"Site {changed:02d}   /   Only {hits[changed]} of 493 positions matched", 20, amber, True)
    text(23, 704, f"Median control gap of {gap:.1f} voxels fell below the 12.5 cutoff.", 18)
    text(23, 729, "Its simulated switch passed despite poor agreement.", 18)
    text(23, 766, "A hit requires both surfaces within 5 voxels of their targets.", 16, muted)
    text(23, 788, "An export on an unmodified guide is a possible false alarm.", 16, muted)
    text(23, 815, "Vesuvius Challenge   ·   Angelotti et al.   ·   CC BY-NC 4.0", 14, muted)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".svg":
        fig.savefig(out, metadata={"Date": None})
    else:
        fig.savefig(out, dpi=250)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/Guard.png"))
    args=p.parse_args()
    draw(args.results,args.out)

