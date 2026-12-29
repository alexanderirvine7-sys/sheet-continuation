"""Check the held-out design's anchors, offsets and orientation."""

from pathlib import Path
import json
import numpy as np
import pytest
from benchmark import tilted, demo


@pytest.mark.parametrize("index", range(12))
def test_design(monkeypatch, index):
    i, j = np.mgrid[-11:12, -8:9]
    g = np.stack([100 + j * 5, 110 + i * 5, np.full_like(i, 200)], axis=-1)
    q = g.copy()
    q[..., 2] += 24
    monkeypatch.setattr(tilted.switch1447, "patch", lambda root, case: (None, g, q))
    a, ctrl, params = tilted.guides(Path("."), None, index)
    assert np.array_equal(g, ctrl)
    assert np.array_equal(a[4, 4:-4], (q if params["reverse"] else g)[4, 4:-4])
    assert np.array_equal(a[-5, 4:-4], (g if params["reverse"] else q)[-5, 4:-4])
    assert params["width"] in [3, 4.5, 6]
    assert abs(params["tilt"]) > 0.25 and abs(params["center"]) > 1
    z = a[..., 2]
    if params["reverse"]:
        z = 424 - z
    ix = np.nanargmin(abs(z - 212), axis=0)
    assert np.sign(ix[12] - ix[4]) == np.sign(params["tilt"])
    assert np.sign(ix[8] - 11) == np.sign(params["center"])


def test_offline_adaptive(tmp_path):
    path = tmp_path / "demo"
    demo.demo(path, adaptive=True)
    r = json.loads((path / "report.json").read_text())
    assert r["export"] and r["method"] == "adaptive"
    assert r["slope_residual"] > 0 and r["shared_gap"] >= 10
    for side in ("first", "last"):
        info = json.loads((path / (side + ".tifxyz") / "provenance.json").read_text())
        assert info["method"] == "adaptive" and info["anchor"] == side
