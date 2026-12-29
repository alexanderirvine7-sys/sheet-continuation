"""Reconstruct and score raw candidates. The geometry gate only affects export."""

from pathlib import Path
from dataclasses import asdict
from functools import lru_cache
import argparse, csv, json, hashlib, time
import numpy as np
from sheet_continuation import core, flow, volume, tifxyz
from . import distance, greedy
from .cases import catalog, alternative
from .download import download


@lru_cache(maxsize=4)
def reference(folder):
    return distance.load(folder)


def scores(site, root, xyz, n, ct, points):
    """No reference coordinates are used by solve(). Both sheets must match."""

    def rays(shifts):
        return xyz[::4, ::4] + shifts[:, ::4, ::4, None] * n[::4, ::4]

    near = np.stack([greedy.nearest(ct)] * 2)
    near[0, 0] = near[1, -1] = 0
    row, _ = flow._flows(ct, site.pitch)
    ablated = np.stack([greedy.independent(row), greedy.independent(-row[::-1])[::-1]])
    tests = dict(
        guide=rays(np.zeros_like(near)),
        nearest=rays(near),
        greedy=rays(greedy.trace(ct)),
        columns=rays(ablated),
        continuation=points,
    )
    published = alternative(site, root)
    if published is not None:
        tests["retrace"] = published
    methods = np.stack(list(tests.values())).astype("f4")
    dist, flags = [], []
    for j, target in enumerate(site.targets):
        d, trusted = distance.distances(methods[:, j], reference(root / target))
        dist.append(d)
        flags.append(trusted)
    for label, d, t in zip(tests, np.stack(dist, 1), np.stack(flags, 1)):
        # Count every position, including those on marked regions.
        hits = d <= 5
        paired = hits.all(0)
        safe = t.all(0)
        yield dict(
            site=site.id,
            cohort=site.cohort,
            method=label,
            positions=paired.size,
            paired=int(paired.sum()),
            pairs_3=int((d <= 3).all(0).sum()),
            pairs_8=int((d <= 8).all(0).sum()),
            first=int(hits[0].sum()),
            last=int(hits[1].sum()),
            trusted_positions=int(safe.sum()),
            trusted_hits=int((paired & safe).sum()),
            median=float(np.median(d)),
            p90=float(np.percentile(d, 90)),
        )


def digest(ct):
    return hashlib.sha256(np.asarray(ct, dtype="<f4").tobytes()).hexdigest()


def run_case(site, root, case_dir, out, use_saved=False, expected=None):
    meta, (x, n, d) = site.inputs(root)
    name = case_dir / f"{site.id}.npz"
    if use_saved:
        with np.load(name) as data:
            if not (
                np.allclose(x, data["xyz"], atol=1e-6, rtol=0)
                and np.allclose(n, data["n"], atol=1e-6, rtol=0)
                and np.array_equal(d, data["d"])
            ):
                raise ValueError(f"Different guide at {site.id}")
            ct = data["ct"]
    else:
        ct = volume.sample(site.volume, x, n, d, root / "chunks")
        np.savez(name, ct=ct, xyz=x, n=n, d=d)
    sha = digest(ct)
    if expected is not None and sha != expected[str(site.id)]:
        raise ValueError(
            f"Sampled float32 CT differs at {site.id}. Check inputs and library versions."
        )
    start = time.perf_counter()
    shifts, points, report = core.solve(x, n, ct, site.pitch)
    elapsed = time.perf_counter() - start
    report.update(site=asdict(site), ct_sha256=sha, seconds=elapsed)
    if report["export"]:
        for anchor, p in zip(("first", "last"), points):
            info = dict(
                center=[site.row, site.col],
                guide=site.mesh,
                volume=site.volume,
                cohort=site.cohort,
                anchor=anchor,
                site=site.id,
                status="Experimental candidate. Verify in CT before use.",
                license="CC BY-NC 4.0. See DATA.md",
            )
            tifxyz.write(
                out / "patches" / f"{site.id:02d}-{anchor}.tifxyz", p, meta, site.axis, info
            )
    if site.targets:
        rows = list(scores(site, root, x, n, ct, points))
    else:
        rows = []
    print(
        site.id,
        site.mesh,
        "export" if report["export"] else report["reasons"],
        {r["method"]: r["paired"] for r in rows},
        flush=True,
    )
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--saved", action="store_true", help="Use cached cases/ID.npz and verify all guides offline"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Require exact sampled CT digests (same environment)"
    )
    parser.add_argument("--sites", type=int, nargs="+", choices=range(43), default=list(range(43)))
    args = parser.parse_args()
    sites = [catalog()[i] for i in dict.fromkeys(args.sites)]
    groups = {s.group for s in sites}
    if any(s.cohort == "reported" for s in sites):
        groups.update(["retrace", "voluta"])
    if args.out.exists():
        raise FileExistsError("Use a new output directory")
    root = download(args.cache, sorted(groups), offline=args.saved)
    cases = root / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=False)
    hashes = (
        json.loads(Path(__file__).with_name("ct_sha256.json").read_text()) if args.strict else None
    )
    reports, rows = [], []
    for site in sites:
        report, row = run_case(site, root, cases, args.out, args.saved, hashes)
        reports.append(report)
        rows.extend(row)
    (args.out / "sites.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    if rows:
        with (args.out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
