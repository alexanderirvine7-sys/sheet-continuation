"""Regression tests for distances to complete bilinear cells."""

import numpy as np
import pytest
import tifffile
from scipy.optimize import minimize_scalar
from benchmark import distance


def _save(folder, grid, mark=None):
    for k, plane in zip("xyz", np.moveaxis(grid, -1, 0)):
        tifffile.imwrite(folder / f"{k}.tif", plane.astype("f4"))
    if mark is not None:
        tifffile.imwrite(folder / "mark.tif", np.asarray(mark, "u1"))
    return distance.load(folder)


def test_plane_clamping_trust_and_ties(tmp_path):
    y, x = np.mgrid[1:3, 1:4]
    g = np.stack([x, y, np.full_like(x, 5)], -1)
    s = _save(tmp_path, g, [[1, 1, 1], [1, 1, 4]])
    xyz = np.array(
        [[[1.5, 1.5, 8], [3, 2, 5], [2, 1, 5]], [[1.25, 2.5, 5], [4, 3, 6], [2, 1.5, 7]]]
    )
    d, t = distance.distances(xyz, s)
    np.testing.assert_allclose(d, [[3, 0, 0], [0.5, np.sqrt(3), 2]])
    np.testing.assert_equal(t, [[1, 0, 0], [1, 0, 0]])
    assert d.shape == t.shape == (2, 3)
    d, t = distance.distances([1.5, 1.5, 5], s)
    assert d.shape == t.shape == () and d == 0 and t


def test_holes_missing_marks_and_sentinels(tmp_path):
    y, x = np.mgrid[1:3, 1:4]
    g = np.stack([x, y, np.full_like(x, 5)], -1)
    g[1, 2] = -1
    s = _save(tmp_path, g)
    d, t = distance.distances([[3, 1.5, 5], [-1, -1, -1], [np.nan, 5, 2]], s)
    np.testing.assert_equal(d, [1, np.inf, np.inf])
    assert not t.any()
    d, t = distance.distances(np.zeros((0, 3)), s)
    assert d.shape == t.shape == (0,)
    with pytest.raises(ValueError):
        distance.distances([1, 2], s)
    tifffile.imwrite(tmp_path / "mask.tif", np.zeros((2, 3), "u1"))
    with pytest.raises(ValueError, match="complete"):
        distance.load(tmp_path)


def test_long_cell_not_nearest_center(tmp_path):
    # The nearest center belongs to the wrong cell. No fixed neighbor cap.
    y, x = np.mgrid[1:3, 1:80]
    x[:, -1] = 1024
    s = _save(tmp_path, np.stack([x, y, y * 0 + 4], -1), np.ones(x.shape))
    d, t = distance.distances([[81, 1.4, 4], [1025, 1.5, 5]], s)
    np.testing.assert_allclose(d, [0, np.sqrt(2)], atol=1e-10)
    assert t.all()


def test_curved_known_and_folded(tmp_path):
    g = np.array([[[10, 10, 10], [20, 10, 10]], [[10, 20, 10], [20, 20, 12]]])
    s = _save(tmp_path, g, np.ones((2, 2)))
    q = [13, 14, 10 + 0.3 * 0.4 * 2]
    n = np.array([-0.08, -0.06, 1.0])
    n /= np.linalg.norm(n)
    d, t = distance.distances(q + n * np.arange(-3, 4)[:, None], s)
    np.testing.assert_allclose(d, abs(np.arange(-3, 4)), atol=2e-12)
    # z = 4xy over x,y in [-1,1]. For query (0,0,1), closest
    # x=y= +/- sqrt(3)/4, not the stationary point x=y=0.
    y, x = np.mgrid[-1:2:2, -1:2:2]
    s = _save(tmp_path, np.stack([x, y, 4 * x * y], -1) + 10, np.ones(x.shape))
    d, t = distance.distances([10, 10, 11], s)
    np.testing.assert_allclose(d, np.sqrt(7) / 4, atol=1e-10)


def _independent_minimum(q):
    # Minimize over the cross-sections of the patch. Use a dense grid
    # followed by independent scalar refinement around all local minima.
    def profile(v):
        v = np.asarray(v)[..., None]
        a = (1 - v) * q[0] + v * q[2]
        b = (1 - v) * q[1] + v * q[3] - a
        t = np.clip(-np.sum(a * b, axis=-1) / np.maximum(np.sum(b * b, axis=-1), 1e-30), 0, 1)
        return np.sum((a + t[..., None] * b) ** 2, axis=-1)

    v = np.linspace(0, 1, 1001)
    y = profile(v)
    choices = [y[0], y[-1]]
    for i in np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:])) + 1:
        choices.append(
            minimize_scalar(
                profile, bounds=(v[i - 1], v[i + 1]), method="bounded", options={"xatol": 1e-13}
            ).fun
        )
    return min(choices)


def test_random_warped():
    q = np.random.default_rng(924).normal(size=(350, 4, 3)) * 20
    q[0] = 2
    q[1, :2] = 5
    q[2, :, 2] = 1
    q[3, :, 1:] = 7
    y = distance._sq(q)
    expected = [_independent_minimum(a) for a in q]
    np.testing.assert_allclose(y, expected, atol=1e-8, rtol=1e-10)
