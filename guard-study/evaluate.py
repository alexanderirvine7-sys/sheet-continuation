"""Reproduce the fixed PHerc. 1447 gap-guard trial without fitting or threshold search."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import threading

import numpy as np

HERE = Path(__file__).resolve().parent

from benchmark import tilted, distance
from benchmark.run import digest, reference
from benchmark.download import download
from sheet_continuation import core, volume, tifxyz
from benchmark import selector, verify_boxes, switch1447


def check_inputs(cache):
    for manifest in [HERE / "frozen-sha256.txt", HERE / "benchmark/trial-sha256.txt"]:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            path = HERE / name.replace(chr(92), "/")
            if sha256(path.read_bytes()).hexdigest() != expected.lower():
                raise ValueError(f"Frozen input changed: {name}")
    download(cache, "1447", offline=True)
    root = cache / "1447"
    sites = json.loads((HERE / "sites.json").read_text(encoding="utf-8"))
    if selector.select(root) != list(map(tuple, sites)):
        raise ValueError("Geometry selector differs from the recorded sites")
    prior = tilted.choose.select(root, seed=21707, excluded=switch1447.CASES, rounds=6)
    audit = verify_boxes.audit(root, sites, prior)
    if audit["overlap"] or audit["pairs"] != 354 or audit["closest"]["distance"] != 18:
        raise ValueError("The independent voxel-support check failed")
    print("Verified all 354 voxel-support comparisons.")
    keys = set()
    for i, case in enumerate(sites):
        guide, source, _ = tilted.guides(cache, case, i)
        for g in [guide, source]:
            keys.update(volume._tiles(*tifxyz.field(g, 11, 8, "y")))
    estimate = len(keys) * 128**3
    print("Estimated CT payload, bytes", estimate, flush=True)
    if estimate > 1_300_000_000:
        raise ValueError("Transfer cap exceeded")
    return sites


def cap_downloads(cache, offline):
    # Reserve each request's maximum payload before reading, including retries.
    ledger = cache / "bytes-reserved.txt"
    lock = threading.Lock()
    original = volume._read_once

    def read_once(url, limit):
        if offline:
            raise FileNotFoundError("Missing CT chunk in offline mode")
        with lock:
            before = int(ledger.read_text(encoding="utf-8")) if ledger.exists() else 0
            if before + limit > 1_300_000_000:
                raise RuntimeError("Cumulative CT payload limit reached")
            ledger.write_text(str(before + limit))
        return original(url, limit)

    volume._read_once = read_once


def evaluate(cache, sites):
    rows = []
    for i, case in enumerate(sites):
        guide, source, design = tilted.guides(cache, case, i)
        for kind, array in (("injected", guide), ("control", source)):
            key = f"{i:02d}-{kind}"
            x, n, d = tifxyz.field(array, 11, 8, "y")
            ct = volume.sample(tilted.CT1447, x, n, d, cache / "chunks")
            depths, points, report = core.solve(x, n, ct, pitch=2.5, adaptive=True)
            gap = float(np.median(depths[1] - depths[0]))
            if gap != report["median_gap"]:
                raise ValueError("Dense median mismatch")
            baseline = bool(report["export"])
            guard = baseline and abs(gap) >= 5 * report["pitch"]
            targets, hits = [], None
            if kind == "injected":
                targets = case[1::-1] if design["reverse"] else case[:2]
                distances = np.stack([
                    distance.distances(points[j], reference(cache / "1447" / t))[0]
                    for j, t in enumerate(targets)
                ])
                if distances.shape != (2, 29, 17):
                    raise ValueError("Unexpected proposal dimensions")
                hits = int((distances <= 5).all(0).sum())
            row = dict(index=i, kind=kind, source=case[0], donor=case[1],
                       row=case[2], column=case[3], ct_sha256=digest(ct),
                       median_gap=gap, reasons=report["reasons"],
                       B=baseline, G=guard, raw_paired=hits)
            data = dict(row=row, targets=targets, design=design, report=report)
            rows.append(data)
            print(key, "B", baseline, "G", guard, "raw", hits, flush=True)
    return rows


def summarize(rows, out):
    flat = [d["row"] for d in rows]
    if len(flat) != 24 or len({(x["index"], x["kind"]) for x in flat}) != 24:
        raise ValueError("Incomplete study")
    if any(x["G"] and not x["B"] for x in flat):
        raise ValueError("Guard exported a new pair")
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        for r in flat:
            w.writerow(dict(r, reasons=" | ".join(r["reasons"])))
    (out / "cases.json").write_text(json.dumps(rows, indent=2) + "\n")
    controls = [x for x in flat if x["kind"] == "control"]
    injections = [x for x in flat if x["kind"] == "injected"]
    prevented = [x["index"] for x in controls if x["B"] and not x["G"]]
    losses = {x["index"]:x["raw_paired"] for x in injections if x["B"] and not x["G"]}
    lost = sum(losses.values())
    summary = dict(control_exports={k:sum(x[k] for x in controls) for k in ("B","G")},
                   prevented_controls=prevented, reduction=len(prevented)/12,
                   injected_exports={k:sum(x[k] for x in injections) for k in ("B","G")},
                   paired_hits={k:sum(x["raw_paired"] for x in injections if x[k]) for k in ("B","G")},
                   total_positions=5916, lost_exports=losses, lost_hits=lost, lost_yield=lost/5916,
                   worst_site_loss=max(losses.values(), default=0),
                   raw_hits=sum(x["raw_paired"] for x in injections))
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("replay"))
    p.add_argument("--offline", action="store_true", help="Read an existing CT cache without network access")
    a = p.parse_args()
    sites = check_inputs(a.cache)
    cap_downloads(a.cache, a.offline)
    if a.out.exists():
        raise FileExistsError("Choose a new output directory")
    rows = evaluate(a.cache, sites)
    a.out.mkdir(parents=True, exist_ok=False)
    summarize(rows, a.out)


if __name__ == "__main__":
    main()

