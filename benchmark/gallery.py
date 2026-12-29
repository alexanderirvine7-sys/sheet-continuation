"""Create a standalone interactive evidence viewer from the full run."""

from pathlib import Path
from argparse import ArgumentParser
import csv, json
import numpy as np
from sheet_continuation import core, review
from . import axial, fibers
from .cases import catalog
from .run import digest


def summary(items):
    def rate(rows, key, miss=False):
        values = [i["scores"][key] if i["report"]["export"] or not miss else 0 for i in rows]
        return f"{np.mean(values):.1%}"

    table = []
    for name, label in [
        ("reported", "139 · Reported"),
        ("injected", "1447 · Injected"),
        ("replication", "1447 · New injections"),
    ]:
        cohort = [i for i in items if i["report"]["site"]["cohort"] == name]
        table.append(
            [
                label,
                len(cohort),
                rate(cohort, "greedy"),
                rate(cohort, "columns"),
                rate(cohort, "continuation"),
                sum(r["report"]["export"] for r in cohort),
                rate(cohort, "continuation", True),
            ]
        )
    paired = [i for i in items if "retrace" in i.get("scores", {})]
    comparison = (
        f"On {len(paired)} shared sites, TIFXYZ Retrace achieved "
        f"{rate(paired, 'retrace')} paired agreement and this CT-only approach reached "
        f"{rate(paired, 'continuation')}. Retrace uses m7. The continuation solver needs "
        "only a guide patch and the original scan."
    )
    controls = [i for i in items if i["report"]["site"]["cohort"] == "control"]
    flags = [i["report"]["site"]["id"] for i in controls if i["report"]["export"]]
    caution = (
        f"The method proposed a split at {len(flags)} of {len(controls)} control sites "
        f"({', '.join(map(str, flags))}). No switch was injected in the controls. "
        "At site 31 only 5 of 493 positions matched both target surfaces despite passing geometry checks."
    )
    return dict(rows=table, comparison=comparison, caution=caution)


def make(cache, results, out, raw=None, precomputed=None):
    reports = json.loads((results / "sites.json").read_text(encoding="utf-8"))
    with (results / "scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(reports) != len(catalog()):
        raise ValueError("Run the full benchmark first")
    items = []
    for site, r in zip(catalog(), reports):
        k = site.id
        if k != r["site"]["id"]:
            raise ValueError("Expected sites in catalog order")
        with np.load(cache / "cases" / f"{k}.npz") as a:
            x, n, ct = a["xyz"], a["n"], a["ct"]
        if digest(ct) != r["ct_sha256"]:
            raise ValueError("Review CT differs from measurement")
        shifts, _, fresh = core.solve(x, n, ct, site.pitch)
        if fresh["export"] != r["export"]:
            raise ValueError("Review and measured decisions differ")
        item = review.entry(ct, shifts, r)
        if site.targets:
            item["scores"] = {
                t["method"]: int(t["paired"]) / int(t["positions"])
                for t in rows
                if int(t["site"]) == k
            }
        if k < 9:
            img, origin, traces = axial.section(site, cache, raw=raw)
            if precomputed:
                with np.load(precomputed / f"{k}.npz") as sf:
                    maps = dict(sf)
            else:
                maps, _ = fibers.render_site(site, cache, results)
            item["detail"] = dict(
                image=review.pack(img),
                origin=origin,
                traces={key: [q.round(3).tolist() for q in lines] for key, lines in traces.items()},
                flat={
                    key: [review.pack(plane.T) for plane in (v[:1] if key == "guide" else v)]
                    for key, v in maps.items()
                },
            )
        items.append(item)
    review.save(items, out, summary(items))
    print(summary(items))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--raw", type=Path, help="Optional PHerc0139 level-0 local Zarr or raw chunk directory"
    )
    p.add_argument("--precomputed", type=Path, help="Optional flat arrays from benchmark.fibers")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    make(**vars(args))
