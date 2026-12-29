"""Check bundled digests, CT fingerprints and all 24 decisions with the standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_files():
    for name in ("SHA256SUMS", "frozen-sha256.txt", "benchmark/trial-sha256.txt"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            expected, relative = line.split("  ", 1)
            path = (ROOT / relative.replace(chr(92), "/")).resolve()
            require(path.is_relative_to(ROOT), "Manifest path outside package")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            require(actual == expected.lower(), f"Digest mismatch for {relative}")


def check(out):
    verify_files()
    sites = read(ROOT / "sites.json")
    require(len(sites) == 12, "Expected 12 sites")
    fixed = read(ROOT / "results/cases.json")
    details = read(out / "cases.json")
    with (out / "scores.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(details) == len(fixed) == 24, "Expected 24 inputs")
    controls, switches = [], []
    for j, (record, data, original) in enumerate(zip(rows, details, fixed)):
        i = j // 2
        control = j % 2 == 1
        kind = "control" if control else "injected"
        a, b, r, c = sites[i]
        row = data["row"]
        label = f"Site {i} {kind}"
        require([row[k] for k in ("index", "kind", "source", "donor", "row", "column")]
                == [i, kind, a, b, r, c], f"{label} location")
        require(data["design"] == original["design"], f"{label} transition")
        targets = [] if control else ([b, a] if data["design"]["reverse"] else [a, b])
        require(data["targets"] == targets, f"{label} target order")
        report = data["report"]
        gap = report["median_gap"]
        require(math.isfinite(gap) and row["median_gap"] == gap, f"{label} median")
        require(report["pitch"] == 2.5, f"{label} pitch")
        reasons = report["reasons"]
        baseline = not reasons
        guard = baseline and abs(gap) >= 12.5
        require(row["reasons"] == reasons, f"{label} reasons")
        require(row["B"] is baseline and report["export"] is baseline, f"{label} baseline")
        require(row["G"] is guard, f"{label} guard")
        raw = row["raw_paired"]
        require((raw is None) if control else (type(raw) is int and 0 <= raw <= 493),
                f"{label} paired count")
        for key, value in row.items():
            expected = " | ".join(value) if key == "reasons" else "" if value is None else str(value)
            require(record[key] == expected, f"{label} CSV mismatch in {key}")
            if key == "median_gap":
                require(abs(value - original["row"][key]) < 1e-6, f"{label} median changed")
            else:
                require(value == original["row"][key], f"{label} changed {key}")
        (controls if control else switches).append(row)

    def exports(items):
        return {k: sum(row[k] for row in items) for k in ("B", "G")}

    prevented = [x["index"] for x in controls if x["B"] and not x["G"]]
    lost = {str(x["index"]): x["raw_paired"] for x in switches if x["B"] and not x["G"]}
    hits = {k: sum(x["raw_paired"] for x in switches if x[k]) for k in ("B", "G")}
    summary = dict(control_exports=exports(controls), prevented_controls=prevented,
                   reduction=len(prevented) / 12, injected_exports=exports(switches),
                   paired_hits=hits, total_positions=5916, lost_exports=lost,
                   lost_hits=sum(lost.values()), lost_yield=sum(lost.values()) / 5916,
                   worst_site_loss=max(lost.values(), default=0),
                   raw_hits=sum(x["raw_paired"] for x in switches))
    require(summary == read(out / "summary.json"), "Summary mismatch")
    print("Verified digests and 24 decisions. CT fingerprints and paired counts agree with the release.")
    print(f"Controls {exports(controls)}, injections {exports(switches)}, paired hits {hits}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="?", type=Path, default=ROOT / "results")
    check(p.parse_args().results)
