"""Offline cross-check of stored decisions, paired scores and patch geometry."""

from pathlib import Path
import csv, json
import numpy as np
from sheet_continuation import tifxyz, validate
from .cases import catalog


def verify_adaptive(root):
    with (root / "adaptive" / "scores.csv").open() as f:
        dev = list(csv.DictReader(f))
    assert len(dev) == 43
    d = json.loads((root / "adaptive" / "reports.json").read_text())
    assert len(d) == 43
    for s, r, m in zip(catalog(), dev, d):
        assert int(r["site"]) == m["site"] == s.id and r["cohort"] == s.cohort
        assert str(m["export"]) == r["export"] and m["export"] == (not m["reasons"])
    for groups, hits, kept in [
        (("reported",), 3474, 7),
        (("injected", "replication"), 4361, 12),
        (("control",), 0, 0),
        (("audit",), 0, 0),
    ]:
        selected = [r for r in dev if r["cohort"] in groups]
        assert sum(int(r["paired"] or 0) for r in selected) == hits
        assert sum(r["export"] == "True" for r in selected) == kept
    trial = root / "tilted"
    cases = json.loads((trial / "cases.json").read_text())
    with (trial / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    indexed = {(int(r["index"]), r["kind"], r["method"]): r for r in rows}
    assert len(indexed) == len(rows) == 72 and len(cases) == 24
    assert len({tuple(c["case"]) for c in cases}) == 12
    assert len({c["ct_sha256"] for c in cases}) == 24
    assert [(c["index"], c["kind"]) for c in cases] == [
        (i, k) for i in range(12) for k in ("tilted", "control")
    ]
    for c in cases:
        for key in ("greedy", "independent", "adaptive"):
            r = indexed[c["index"], c["kind"], key]
            if key != "greedy":
                assert str(c[key]["export"]) == r["export"]
                assert c[key]["export"] == (not c[key]["reasons"])
            if c["kind"] == "tilted":
                assert 0 <= int(r["paired"]) <= int(r["positions"]) == 493
            else:
                assert not r["paired"] and not r["positions"]
    for key, n in (("greedy", 1091), ("independent", 2621), ("adaptive", 3462)):
        assert sum(int(indexed[i, "tilted", key]["paired"]) for i in range(12)) == n
        if key != "greedy":
            assert [i for i in range(12) if indexed[i, "control", key]["export"] == "True"] == [0]
    assert (
        sum(
            int(indexed[i, "tilted", "adaptive"]["paired"])
            > int(indexed[i, "tilted", "independent"]["paired"])
            for i in range(12)
        )
        == 10
    )
    print("Verified adaptive records for the original 43 sites and 12 new paired trials.")


def verify(root):
    records = json.loads((root / "sites.json").read_text(encoding="utf-8"))
    checks = json.loads(Path(__file__).with_name("ct_sha256.json").read_text())
    with (root / "scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(records) == len(catalog()) == 43
    patches = set()
    for site, r in zip(catalog(), records):
        i = site.id
        assert i == r["site"]["id"] and checks[str(i)] == r["ct_sha256"]
        assert r["export"] == (len(r["reasons"]) == 0)
        if not r["export"]:
            continue
        pair = []
        for side in ("first", "last"):
            path = root / "patches" / f"{i:02d}-{side}.tifxyz"
            patches.add(path.name)
            p, m = tifxyz.read(path)
            if site.axis == "x":
                p = p.swapaxes(0, 1)
            assert p.shape == (29, 17, 3)
            assert np.allclose(m["bbox"], [p.min((0, 1)), p.max((0, 1))])
            assert validate.check(p)["ok"] and validate.check(p[:, ::-1])["ok"], i
            pair.append(p)
        assert validate.between(*pair) == 0
        assert validate.between(*(p[:, ::-1] for p in pair)) == 0
    assert patches == {p.name for p in (root / "patches").glob("*.tifxyz")}
    assert len(patches) == 40
    for name, total, counts in [
        ("reported", 4437, [16, 34, 1928, 2464, 3429]),
        ("injected", 2958, [0, 0, 673, 1270, 1524]),
        ("replication", 2958, [0, 0, 549, 1270, 1600]),
    ]:
        for method, n in zip(("guide", "nearest", "greedy", "columns", "continuation"), counts):
            group = [r for r in rows if r["method"] == method and r["cohort"] == name]
            assert sum(int(r["positions"]) for r in group) == total
            assert sum(int(r["paired"]) for r in group) == n
    print("Verified all 43 site records, 40 patch grids and pooled raw score counts.")
    folder = root / "strip"
    report = json.loads((folder / "report.json").read_text())
    assert report["ct_sha256"] == "69b0e68b3aa768ce7a4cbcdd126f67d8af4aad4369490e9edc8353365d093ea0"
    assert report["export"] and report["peak_shift"] < 75 and report["minimum_gap"] >= 1
    strip = [tifxyz.read(folder / (s + ".tifxyz"))[0] for s in ("first", "last")]
    for direction in [1, -1]:
        pair = [q[:, ::direction] for q in strip]
        assert all(p.shape == (29, 209, 3) and validate.check(p)["ok"] for p in pair)
        assert validate.between(*pair) == 0
    with (folder / "by_column.csv").open() as f:
        columns = list(csv.DictReader(f))
    table = json.loads((folder / "comparison.json").read_text())
    assert len(columns) == 209 and sum(int(c["positions"]) for c in columns) == 6061
    for method, n in zip(("guide", "greedy", "continuation", "retrace"), (41, 1925, 4538, 5717)):
        assert table[method]["paired"] == sum(int(c[method]) for c in columns) == n
    print("Verified the additional 29 x 209 strip pair and score profile.")
    verify_adaptive(root)


if __name__ == "__main__":
    verify(Path("results"))
