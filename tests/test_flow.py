"""Tests of the transport, safety gate, and complete local workflow."""

import numpy as np
import pytest
from sheet_continuation.core import solve
from sheet_continuation.flow import trace
from sheet_continuation import tifxyz
from sheet_continuation.__main__ import run


def synthetic():
    y, x = np.mgrid[:113, :65] * 2.5
    z = 12 * (1 - np.cos(y / 280 * np.pi))
    xyz = np.stack([x + 200, y + 100, 150 + z], -1)
    n = np.zeros_like(xyz)
    n[..., 2] = 1
    depth = np.arange(-78, 79) + z[..., None]
    ct = 20 + 160 * sum(np.exp(-((depth - k) ** 2) / 18) for k in (0, 24))
    return xyz, n, ct


def test_two_parallel_sheets():
    x, n, ct = synthetic()
    d, p, r = solve(x, n, ct)
    assert r["export"]
    assert np.max(np.abs(p[..., 2] - np.array([150, 174])[:, None, None])) < 2
    assert np.all(d[0, 0] == 0) and np.all(d[1, -1] == 0)


def test_reverse_edges():
    x, n, ct = synthetic()
    assert np.allclose(trace(ct), trace(ct[::-1])[::-1, ::-1], atol=1e-4)
    assert np.allclose(trace(ct), -trace(ct[:, :, ::-1]), atol=2e-4)


def test_blank_and_broken():
    xyz, n, ct = synthetic()
    d, _, r = solve(xyz, n, np.zeros_like(ct))
    assert not r["export"] and not d.any()
    ct[1, 1, 1] = np.nan
    with pytest.raises(ValueError):
        solve(xyz, n, ct)
    with pytest.raises(ValueError):
        trace(ct[:, :, :-1])


def test_cli_reads_real_local_zarr(tmp_path):
    import zarr
    import tifffile, json

    mesh = tmp_path / "guide"
    mesh.mkdir()
    yy, xx = np.mgrid[:23, :17]
    grid = np.stack([100 + 20 * xx, 100 + 20 * yy, 120 + 0 * xx], -1).astype("f4")
    for k, plane in zip("xyz", grid.transpose(2, 0, 1)):
        tifffile.imwrite(mesh / (k + ".tif"), plane)
    (mesh / "meta.json").write_text(json.dumps(dict(scale=[0.05, 0.05])))
    scan = tmp_path / "ct"
    arr = zarr.open_array(
        str(scan), mode="w", shape=(220, 580, 460), dtype="u1", chunks=(64, 64, 64)
    )
    arr[118:123] = 160
    args = mesh, scan, 11, 8, "y", tmp_path / "out", tmp_path / "cache"
    r = run(*args)
    assert not r["export"]
    assert (tmp_path / "out" / "review.html").stat().st_size > 100000
    assert not list((tmp_path / "out").glob("*.tifxyz"))
    with pytest.raises(FileExistsError):
        run(*args)
