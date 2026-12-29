"""Compare optional adaptive mode with the original local method on the 43 sites."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from .cases import catalog
from .download import download
from .run import reference, digest
from .distance import distances
from sheet_continuation import core


def run(root, out):
    download(root, ["1447", "voluta", "139", "holdout"], offline=True)
    table = []
    details = []
    hashes = json.loads(Path(__file__).with_name("ct_sha256.json").read_text())
    for s in catalog():
        with np.load(root / "cases" / f"{s.id}.npz") as a:
            xyz, n, ct = a["xyz"], a["n"], a["ct"]
        if digest(ct) != hashes[str(s.id)]:
            raise ValueError("Changed sampled CT")
        _, p, r = core.solve(xyz, n, ct, s.pitch, adaptive=True)
        paired = None
        if s.targets:
            d = np.stack([distances(p[j], reference(root / t))[0] for j, t in enumerate(s.targets)])
            paired = int((d <= 5).all(0).sum())
        table.append(
            dict(
                site=s.id,
                cohort=s.cohort,
                paired=paired,
                positions=493 if s.targets else None,
                export=r["export"],
                shared_weight=r["shared_weight"],
                shared_gap=r["shared_gap"],
            )
        )
        details.append(dict(site=s.id, **r))
        print(s.id, s.cohort, paired, r["export"], r["reasons"], flush=True)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (out / "reports.json").write_text(json.dumps(details, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.cache, a.out)
