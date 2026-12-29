import csv
from pathlib import Path

import numpy as np
import pytest
import tifffile

from sheet_continuation.__main__ import gap_guard
from sheet_continuation import tifxyz


def test_follow_up_export_decisions():
    path = Path(__file__).resolve().parents[1] / "guard-study" / "results" / "scores.csv"
    with path.open(encoding="utf8") as stream:
        checks = list(csv.DictReader(stream))
    assert len(checks) == 24
    for row in checks:
        r = dict(export=row["B"] == "True", median_gap=float(row["median_gap"]), reasons=[])
        assert gap_guard(r, 2.5)["export"] == (row["G"] == "True")


@pytest.mark.parametrize("gap,ok", [(-12.5, True), (12.5, True), (-12.49, False), (12.49, False)])
def test_gap_boundary(gap, ok):
    before = dict(export=True, median_gap=gap, reasons=[])
    r = gap_guard(before, 2.5)
    assert r["export"] is ok
    assert bool(r["reasons"]) != ok
    r = gap_guard(dict(export=False, median_gap=gap, reasons=["Fold"]), 2.5)
    assert not r["export"] and r["reasons"] == ["Fold"]


def test_zero_z_invalid(tmp_path):
    grid = np.ones((29, 17, 3), dtype=np.float32)
    path = tifxyz.write(tmp_path / "t", grid, {"scale": [1, 1]}, "y", {})
    grid[2, 3, 2] = 0
    tifffile.imwrite(path / "z.tif", grid[..., 2])
    assert np.all(tifxyz.read(path)[0][2, 3] == -1)
    with pytest.raises(ValueError):
        tifxyz.write(tmp_path / "bad", grid, {"scale": [1, 1]}, "y", {})
