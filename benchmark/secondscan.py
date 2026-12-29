"""Check frozen continuations on a different PHerc0139 acquisition.

The evaluation acquisition never enters solve(). Coordinates in its published
affine map are XYZ. Use the inverse map, then the four-voxel bin centre for
level 2. The offset=0 rerun checks sensitivity to the index convention.
"""

from pathlib import Path
import argparse, csv
import numpy as np
from scipy.ndimage import map_coordinates
from sheet_continuation.core import solve
from benchmark import greedy
from . import scan


def otsu(samples):
    """Split the whole sampled validation slab, independently of any paths."""
    bins = np.bincount(np.floor(samples).astype("i").ravel(), minlength=256)
    n = bins.cumsum()
    s = (bins * np.arange(len(bins))).cumsum()
    valid = (n > 0) & (n < n[-1])
    variance = np.zeros(len(n))
    p = n[valid] / n[-1]
    variance[valid] = (s[valid] - p * s[-1]) ** 2 / (p * (1 - p))
    if not valid.any():
        raise ValueError("No contrast in the validation slab")
    return int(variance.argmax()) + 1


def dense(patch):
    """Bilinear interpolation from saved 29x17 geometry to 113x65."""
    rc = np.mgrid[:113, :65] / 4
    return np.stack(
        [map_coordinates(q, rc, order=1, output=float) for q in patch.transpose(2, 0, 1)], -1
    )


def metrics(samples, threshold, points):
    dark = samples < threshold
    # A sustained gap spans at least nine samples or eight row intervals.
    sustained = np.lib.stride_tricks.sliding_window_view(dark, 9, axis=1)
    runs = sustained.all(axis=-1).any(axis=1)
    # Post-hoc companion to intensity alone. Brightness doesn't penalize
    # two predictions that collapse to the same bright surface.
    spread = np.linalg.norm(points[0] - points[1], axis=-1)
    paired = (~dark.any(axis=0)) & (spread >= 10)
    return dict(
        positions=int(paired.size),
        paired=int(paired.sum()),
        paired_fraction=float(paired.mean()),
        points=int(dark.size),
        dark_points=int(dark.sum()),
        dark_fraction=float(dark.mean()),
        p10=float(np.percentile(samples, 10)),
        paths=int(runs.size),
        sustained_paths=int(runs.sum()),
        sustained_fraction=float(runs.mean()),
    )


def prepare(xyz, n, ct):
    """Create all methods using primary CT only. Keep rejected results in scores."""
    _, points, report = solve(xyz, n, ct)

    def apply(depth):
        p = (xyz[::4, ::4] + depth[:, ::4, ::4, None] * n[::4, ::4]).astype("f4")
        return np.stack([dense(t) for t in p])

    z = np.zeros((2, 113, 65))
    nearest = np.stack([greedy.nearest(ct)] * 2)
    nearest[0, 0] = nearest[1, -1] = 0
    return report["export"], dict(
        original=apply(z),
        nearest=apply(nearest),
        greedy=apply(greedy.trace(ct)),
        flow=np.stack([dense(t) for t in points]),
    )


def evaluate(case, xyz, n, ct, volume, affine):
    export, candidates = prepare(xyz, n, ct)
    d = np.arange(-78, 79, 2)
    slab = xyz[::2, ::2, None] + n[::2, ::2, None] * d[:, None]
    for offset in (1.5, 0.0):
        held = scan.intensity(slab, affine, volume, offset)
        if np.count_nonzero(held == 0) > 0.01 * held.size:
            raise ValueError("Check masking of the validation slab")
        threshold = otsu(held)
        corr = np.corrcoef(held.ravel(), ct[::2, ::2, ::2].ravel())[0, 1]
        for method, points in candidates.items():
            vals = scan.intensity(points, affine, volume, offset)
            yield dict(
                case=case,
                export=export,
                offset=offset,
                threshold=threshold,
                slab_corr=float(corr),
                method=method,
                **metrics(vals, threshold, points),
            )


def summarize(rows):
    for offset in (1.5, 0.0):
        for cohort in ("all", "exported", "rejected"):
            for method in ("original", "nearest", "greedy", "flow"):
                take = [
                    r
                    for r in rows
                    if r["offset"] == offset
                    and r["method"] == method
                    and (cohort == "all" or (cohort == "exported") == r["export"])
                ]
                if not take:
                    continue

                def total(key):
                    return sum(r[key] for r in take)

                yield dict(
                    offset=offset,
                    cohort=cohort,
                    method=method,
                    cases=len(take),
                    positions=total("positions"),
                    paired=total("paired"),
                    paired_fraction=total("paired") / total("positions"),
                    dark_points=total("dark_points"),
                    points=total("points"),
                    dark_fraction=total("dark_points") / total("points"),
                    mean_site_p10=float(np.mean([r["p10"] for r in take])),
                    sustained_paths=total("sustained_paths"),
                    paths=total("paths"),
                    sustained_fraction=total("sustained_paths") / total("paths"),
                )


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(cases, cache, results):
    affine, inventory = scan.fetch(cases, cache)
    rows = []
    for i, keys in enumerate(inventory):
        volume = scan.block(cache, keys)
        with np.load(cases / f"{i}.npz") as data:
            rows.extend(evaluate(i, data["xyz"], data["n"], data["ct"], volume, affine))
        print(
            i,
            [
                (r["method"], round(r["dark_fraction"], 3))
                for r in rows
                if r["case"] == i and r["offset"] == 1.5
            ],
            flush=True,
        )
    results.mkdir(parents=True, exist_ok=True)
    write(results / "validation_by_site.csv", rows)
    write(results / "validation_summary.csv", list(summarize(rows)))
    (results / "validation_hashes.json").write_bytes((cache / "hashes.json").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    run(args.cases, args.cache, args.results)
