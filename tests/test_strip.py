"""Strip chart coordinate mapping, signal transport, and output orientation."""

import json
import numpy as np
import pytest
from sheet_continuation import strip, tifxyz, volume, core


def plane():
    r, c = np.mgrid[:80, :90]
    return np.stack((500 + 20 * c, 100 + 20 * r, r * 0 + 400), axis=-1)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_strip_positions(axis):
    knots = [(35, 20), (38, 30), (39, 40)]
    if axis == "x":
        knots = [(c, r) for r, c in knots]
    x, n, rc = strip.field(plane(), knots, axis)
    assert x.shape == (113, 225, 3)
    np.testing.assert_allclose(n[..., 2], 1)
    np.testing.assert_allclose(n[..., :2], 0, atol=1e-10)
    for j, (r, c) in enumerate(knots):
        i = 32 + 80 * j
        np.testing.assert_allclose(rc[:, 56, i], [r, c])
        np.testing.assert_allclose(x[56, i], plane()[r, c])
    np.testing.assert_allclose(x[..., 0], 500 + 20 * rc[1], atol=0.002)
    np.testing.assert_allclose(x[..., 1], 100 + 20 * rc[0], atol=0.002)


def test_strip_refuses_bad_guide():
    for k in (
        [(18, 20)],
        [(18, 20), (19, 20)],
        [(18, 20), (19, 8)],
        [(5, 20), (7, 32)],
        [(18, 20), (50, 30)],
        [(18, 20), (20, 301)],
    ):
        with pytest.raises(ValueError):
            strip.field(plane(), k)
    bad = plane()
    bad[35, 26] = -1
    with pytest.raises(ValueError, match="Missing"):
        strip.field(bad, [(35, 20), (35, 32)])


def test_whole_width_integration(tmp_path, monkeypatch):
    grid = plane().astype(float)
    rr = np.arange(80)
    grid[..., 2] += 12 * (1 - np.cos(np.clip((rr - 28) / 14, 0, 1) * np.pi))[:, None]
    chunks = []

    def sample(scan, xyz, n, d, cache):
        chunks.append(xyz.shape[1])
        z = xyz[..., 2, None] + n[..., 2, None] * d
        return 20 + 160 * sum(np.exp(-((z - k) ** 2) / 18) for k in (400, 424))

    monkeypatch.setattr(volume, "sample", sample)
    monkeypatch.setattr(tifxyz, "read", lambda guide: (grid, dict(scale=[0.05, 0.05])))
    out = tmp_path / "test"
    _, _, _, _, _, p, rep = strip.run(
        "guide", "scan", [(35, 20), (35, 32)], out, tmp_path / "cache"
    )
    assert chunks == [96, 65]
    assert rep["export"] and p.shape == (2, 29, 41, 3)
    assert np.max(np.abs(p[..., 2] - np.array([400, 424])[:, None, None])) < 2
    assert json.loads((out / "report.json").read_text())["shape"] == [29, 41]
    assert (out / "review.html").is_file()
    assert (out / "last.tifxyz/z.tif").is_file()
    with pytest.raises(FileExistsError):
        strip.run("guide", "scan", [(35, 20), (35, 32)], out, tmp_path / "cache")


def test_core_rejects_partial_cell():
    x = np.zeros((113, 66, 3))
    with pytest.raises(ValueError, match="chart"):
        core.solve(x, x, np.zeros((113, 66, 157)))
