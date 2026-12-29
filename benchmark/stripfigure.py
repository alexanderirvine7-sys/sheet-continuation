"""Matched CT views and a paired-agreement profile for the long strip."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def figure(hits, maps, sections, dest):
    w, h = 1500, 2190
    bg = "#faf9f4"
    dark = "#162e30"
    ink = "#166553"
    gray = "#536a6c"
    colors = ["#4ffbdd", "#ffb75d"]
    f = plt.figure(figsize=(w / 100, h / 100), facecolor=bg)

    def label(x, y, s, size=12, color=dark, bold=False, **kw):
        f.text(
            x / w,
            1 - y / h,
            s,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            **kw,
        )

    def panel(x, y, width, height):
        return f.add_axes([x / w, 1 - (y + height) / h, width / w, height / h])

    def photo(ax, img):
        ax.imshow(img, cmap="gray", vmin=24, vmax=168, interpolation="bilinear", aspect="auto")
        ax.set_axis_off()

    label(55, 48, "PHERC. 139     /     W047     /     VOLUME 20250728140407", 12, ink, True)
    label(55, 101, "Two paths along a 20 mm sheet switch", 28, dark, True)
    label(
        55,
        139,
        "The CT tracker starts at opposite edges of a single guide. At each position, both paths must be within five voxels of their respective VOLUTA turns.",
        12.3,
    )
    ax = panel(70, 223, 1360, 153)
    ax.set_facecolor(bg)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(48, 152)
    ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.set_xticks([48, 60, 70, 80, 90, 100, 107, 120, 130, 140, 152])
    ax.tick_params(labelsize=10, length=0, pad=6, colors=gray)
    ax.grid(axis="y", color="#d7e1de")
    linecolors = ["#6a8083", "#ae6223", ink, "#7366a6"]
    x = np.linspace(48, 152, hits.shape[2])
    for i in [1, 3, 2]:
        label(
            [0, 535, 55, 980][i],
            192,
            ["", "Greedy peak tracking", "Sheet Continuation", "TIFXYZ Retrace"][i]
            + f"     {hits[i].mean():.1%}",
            14,
            linecolors[i],
            True,
        )
        ax.plot(x, hits[i].mean(0), color=linecolors[i], lw=2.1 if i == 2 else 1.35)
    for col, *_ in sections:
        ax.axvline(col, lw=1, ls="--", color=dark)
    label(
        55,
        434,
        "Original mesh column    ·    29 paired samples per column    ·    Dashed lines mark the two XY examples below.",
        11,
        gray,
    )
    for i, (m, j, txt) in enumerate(
        [
            ("guide", 0, "Original guide"),
            ("continuation", 0, "Sheet Continuation   /   first edge"),
            ("continuation", 1, "Sheet Continuation   /   last edge"),
            ("retrace", 0, "TIFXYZ Retrace   /   first edge"),
            ("retrace", 1, "TIFXYZ Retrace   /   last edge"),
        ]
    ):
        y = 485 + 228 * i
        label(55, y, txt, 13.3, ink if m == "continuation" else dark, True)
        if i == 0:
            label(
                1445,
                y,
                "Flattened CT     ·     Three-sample mean     ·     Shared grayscale range",
                11,
                gray,
                ha="right",
            )
        a = panel(55, y + 10, 1390, 188)
        photo(a, maps[m][j])
    label(55, 1640, "Matched axial sections", 17, dark, True)
    label(
        1445,
        1640,
        "White guide    /    Cyan first edge    /    Amber last edge    /    White bar 0.5 mm",
        11,
        gray,
        ha="right",
    )
    for ix, (method, title) in enumerate(
        zip(
            ("guide", "greedy", "continuation", "retrace"),
            ("Original guide", "Greedy tracker", "Sheet Continuation", "TIFXYZ Retrace"),
        )
    ):
        x0 = 228 + 306 * ix
        label(x0, 1680, title, 12, ink if ix == 2 else dark, True)
        for j, (col, z, img, lines) in enumerate(sections):
            y = 1691 + 221 * j
            if not ix:
                label(55, y + 65, f"Column {col}", 13, dark, True)
                label(55, y + 92, f"z = {z}", 12, gray)
                label(55, y + 120, f"{hits[2, :, (col - 48) * 2].sum()} / 29 paired", 12, ink, True)
                label(55, y + 143, "CT tracker", 11, gray)
            ax = panel(x0, y, 282, 211.5)
            photo(ax, img)
            ax.set_xlim(-0.5, 319.5)
            ax.set_ylim(239.5, -0.5)
            for b, edges in enumerate(lines[method]):
                for width, color in [(2.5, dark), (1.45, "white" if ix == 0 else colors[b])]:
                    ax.add_collection(
                        LineCollection(edges, lw=width, color=color, capstyle="round")
                    )
            ax.plot([9, 9 + 500 / 9.362], [228, 228], lw=2.5, color="white", solid_capstyle="butt")
    label(
        55,
        2154,
        "CT and meshes adapted from Angelotti et al. and the Vesuvius Challenge, VOLUTA and TIFXYZ Retrace. CC BY-NC 4.0. Reference agreement measures geometry only.",
        10.4,
        gray,
    )
    f.savefig(dest, dpi=160)
    plt.close(f)
