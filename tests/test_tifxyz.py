import json

import numpy as np
import pytest
import tifffile

from sheet_continuation.tifxyz import field, read, write


def plane():
    row, col = np.mgrid[:31, :35]
    return np.stack([200 + col * 10, 500 + row * 20, row * 0 + 900], axis=-1)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_orientation_and_scale(tmp_path, axis):
    grid = plane()
    xyz, n, d = field(grid, 12, 16, axis)
    np.testing.assert_array_equal(d, np.arange(-78, 79))
    np.testing.assert_allclose(n[:, :, 2], 1, atol=1e-10)
    np.testing.assert_allclose(n[:, :, :2], 0, atol=1e-10)
    if axis == "x":
        expected = grid[8:17, 9:24]
    else:
        expected = grid[5:20, 12:21]
    meta = {"uuid": "old", "scale": [0.1, 0.05], "area_cm2": 5}
    dest = tmp_path / "candidate.tifxyz"
    write(dest, xyz[::4, ::4], meta, axis, {"anchor": "first", "center": [12, 16]})
    saved, header = read(dest)
    assert saved.shape == ((17, 29, 3) if axis == "x" else (29, 17, 3))
    np.testing.assert_array_equal(saved[::2, ::2], expected)
    assert header["scale"] == [0.2, 0.1] and header["uuid"] != "old"
    assert header["bbox"] == [saved.min((0, 1)).tolist(), saved.max((0, 1)).tolist()]
    assert "area_cm2" not in header
    assert tifffile.imread(dest / "x.tif").dtype == np.float32
    provenance = json.loads((dest / "provenance.json").read_text())
    assert provenance["axis"] == axis and provenance["anchor"] == "first"
    with pytest.raises(FileExistsError):
        write(dest, xyz[::4, ::4], meta, axis, {})


def test_mask_and_sentinel(tmp_path):
    xyz = plane()[:29, :17].copy()
    xyz[0, 0] = -1
    dest = write(tmp_path / "patch", xyz, {"scale": [0.1, 0.05]}, "y", {})
    mask = tifffile.imread(dest / "mask.tif")
    assert mask.dtype == np.uint8 and np.unique(mask).tolist() == [0, 255]
    mask[0, 1] = 254
    tifffile.imwrite(dest / "mask.tif", mask)
    saved, meta = read(dest)
    assert np.all(saved[0, :2] == -1)
    assert np.min(meta["bbox"]) > 0


def test_incomplete_halo_and_degeneracy():
    grid = plane()
    with pytest.raises(ValueError, match="halo"):
        field(grid, 10, 16, "y")
    grid[1, 8] = -1
    with pytest.raises(ValueError, match="Missing"):
        field(grid, 12, 16, "y")
    with pytest.raises(ValueError, match="Degenerate"):
        field(np.ones_like(grid), 12, 16, "x")


def test_invalid_input_cannot_create_output(tmp_path):
    xyz = plane()[:29, :17].copy()
    dest = tmp_path / "bad"
    with pytest.raises(ValueError, match="scale"):
        write(dest, xyz, {"scale": [0.1, 0]}, "x", {})
    xyz[0, 0, 2] = -1
    with pytest.raises(ValueError, match="coordinates"):
        write(dest, xyz, {"scale": [0.1, 0.05]}, "x", {})
    assert not dest.exists()
