"""Check the adaptive transport equations independently of scan benchmarks."""

import numpy as np
import pytest
from sheet_continuation import adaptive, core


@pytest.mark.parametrize("shape", [(3, 3), (4, 7), (11, 14)])
def test_project_against_dense_least_squares(shape):
    # Build the reduced incidence matrix with every top-row node fixed at zero.
    h, w = shape
    eye = np.eye(h * w).reshape(h, w, -1)
    rng = np.random.default_rng(77)
    dy = rng.normal(size=(h - 1, w))
    dx = rng.normal(size=(h, w - 1))
    A = np.concatenate([np.diff(eye, axis=a).reshape(-1, h * w) for a in [0, 1]])[:, w:]
    expected = np.linalg.lstsq(A, np.r_[dy.ravel(), dx.ravel()], rcond=None)[0]
    projected = adaptive.project(dy, dx)
    np.testing.assert_allclose(projected[1:].ravel(), expected, rtol=0, atol=1e-11)
    assert not projected[0].any()


def test_recover_integrable_warp():
    y, x = np.mgrid[:113, :65]
    s = np.sin(y / 7) * np.cos(x / 9)
    actual = adaptive.project(np.diff(s, axis=0), np.diff(s, axis=1))
    np.testing.assert_allclose(actual, s, rtol=0, atol=1.0e-11)


def test_interpolation():
    y, x, d = np.mgrid[:8, :9, -5:6]
    field = x + 10 * y + d * 0.75
    z = np.linspace(-5, 5, 72).reshape(8, 9)
    np.testing.assert_allclose(adaptive.at(field, z), x[:, :, 0] + 10 * y[:, :, 0] + 0.75 * z)


def sheets(gap):
    y, x = np.mgrid[:113, :65]
    shift = gap * (1 - np.cos(np.pi * np.clip((y - 40) / 32, 0, 1))) / 2
    xyz = np.stack([x * 2.5 + 150, y * 2.5 + 200, shift + 300], axis=-1)
    n = np.zeros_like(xyz)
    n[..., 2] = 1
    z = shift[:, :, None] + np.arange(-78, 79)
    ct = 22 + 140 * sum(np.exp(-(((z - k) / 4) ** 2)) for k in (0, 24))
    return xyz, n, ct


def test_anchor_order_and_scan_reversal():
    x, n, ct = sheets(24)
    z, p, r = core.solve(x, n, ct, adaptive=True)
    assert r["export"] and r["shared_gap"] > 10
    assert not z[0, 0].any() and not z[1, -1].any()
    assert np.max(np.abs(p[..., 2] - np.array([300, 324])[:, None, None])) < 3
    np.testing.assert_allclose(z, adaptive.trace(ct[::-1])[0][::-1, ::-1], atol=0.01)
    np.testing.assert_allclose(z, -adaptive.trace(ct[:, :, ::-1])[0], atol=0.01)


def test_control_is_withheld():
    x, n, ct = sheets(0)
    _, _, r = core.solve(x, n, ct, adaptive=True)
    assert not r["export"] and "Insufficient support from pooled CT motion" in r["reasons"]


def test_bad_input():
    _, _, ct = sheets(24)
    with pytest.raises(ValueError):
        adaptive.trace(ct[:, 1:])
    with pytest.raises(ValueError):
        adaptive.trace(ct, pitch=0)
    ct[25, 32, 9] = np.nan
    with pytest.raises(ValueError):
        adaptive.trace(ct)
