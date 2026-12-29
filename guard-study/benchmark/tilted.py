"""A held-out comparison on PHerc. 1447 with new, tilted changes of sheet."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from . import choose, switch1447, distance, greedy
from .cases import CT1447
from .run import reference, digest
from .download import download
from sheet_continuation import core, volume, tifxyz


def guides(root, case, i):
    """Cosine-ramp transitions at noncentral offsets and alternating tilt."""
    _, g, q = switch1447.patch(root / "1447", case=case)
    r, c = np.mgrid[-11:12, -8:9]
    width = [3.0, 4.5, 6.0][i % 3]
    center = (1 if i % 2 == 0 else -1) * 1.25
    tilt = (1 if (i // 2) % 2 == 0 else -1) * 0.30
    w = (1 - np.cos(np.pi * np.clip(0.5 + (r - center - tilt * c) / width, 0, 1))) * 0.5
    # Opposite anchors on half the cases. Never expose the ordering to the solver.
    reverse = i % 4 in (1, 2)
    a, b = (q, g) if reverse else (g, q)
    guide = a + (b - a) * w[..., None]
    return guide, g, dict(width=width, center=center, tilt=tilt, reverse=reverse)


def score(x, n, ct, refs):
    z = greedy.trace(ct)
    proposals = {"greedy": (x[::4, ::4] + n[::4, ::4] * z[:, ::4, ::4, None]).astype("f4")}
    flags = {"greedy": None}
    reports = {}
    for method in ("independent", "adaptive"):
        _, p, r = core.solve(x, n, ct, adaptive=method == "adaptive")
        proposals[method] = p
        flags[method] = r["export"]
        reports[method] = r
    if refs:
        pts = np.stack(list(proposals.values()))
        d = np.stack(
            [distance.distances(pts[:, j], reference(target))[0] for j, target in enumerate(refs)],
            1,
        )
        scores = (d <= 5).all(1).sum((1, 2))
    else:
        scores = [None] * 3
    for (method, p), hits in zip(proposals.items(), scores):
        yield (
            dict(
                method=method,
                positions=493 if refs else None,
                paired=int(hits) if refs else None,
                export=flags[method],
            ),
            reports.get(method, {}),
        )


def run(root, out, saved=False):
    download(root, "1447", offline=saved)
    tests = choose.select(root / "1447", seed=21707, excluded=switch1447.CASES, rounds=6)
    folder = root / "tilted"
    folder.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    table = []
    manifest = []
    for i, case in enumerate(tests):
        guide, source, design = guides(root, case, i)
        print("Test", i, case, design, flush=True)
        for key, array in (("tilted", guide), ("control", source)):
            x, n, d = tifxyz.field(array, 11, 8, "y")
            path = folder / f"{i:02d}-{key}.npy"
            if saved:
                ct = np.load(path)
            else:
                ct = volume.sample(CT1447, x, n, d, root / "chunks")
                np.save(path, ct)
            targets = [root / "1447" / m for m in case[:2]] if key == "tilted" else []
            if design["reverse"]:
                targets.reverse()
            item = dict(index=i, case=case, design=design, kind=key, ct_sha256=digest(ct))
            for rec, report in score(x, n, ct, targets):
                item[rec["method"]] = report
                table.append(dict(index=i, kind=key, **rec))
                print(key, rec["method"], rec["paired"], rec["export"], flush=True)
            manifest.append(item)
        (out / "cases.json").write_text(json.dumps(manifest, indent=2))
        with (out / "scores.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--saved", action="store_true")
    a = p.parse_args()
    run(a.cache, a.out, a.saved)
