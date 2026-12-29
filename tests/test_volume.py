"""All tests use temporary local arrays or static responses."""

import json

import numpy as np
import pytest

from sheet_continuation import volume


@pytest.mark.parametrize("version", [2, 3])
def test_local(tmp_path, version):
    zarr = pytest.importorskip("zarr")
    dest = tmp_path / "scan.zarr" / "0"
    z, y, x = np.indices((18, 12, 11))
    a = zarr.open_array(
        str(dest), mode="w", zarr_format=version, shape=z.shape, chunks=(5, 6, 7), dtype="u1"
    )
    a[:] = (x + 4 * y + 8 * z).astype("u1")
    xyz = np.array([[[1.25, 4, 8.5], [10, 8.75, 8.5]]])
    n = np.broadcast_to([0.0, 0.0, 1.0], xyz.shape)
    d = np.linspace(-8.5, 8.5, 40)[::-1]
    ct = volume.sample(dest, xyz, n, d, tmp_path)
    expected = (xyz[..., 0] + 4 * xyz[..., 1] + 8 * xyz[..., 2])[..., None] + 8 * d
    assert ct.shape == (1, 2, 40) and ct.dtype == np.float32
    np.testing.assert_allclose(ct, expected, atol=1e-5)
    with pytest.raises(ValueError):
        volume.sample(dest, xyz, n, [9], tmp_path)


def test_remote(tmp_path, monkeypatch):
    meta = dict(
        zarr_format=2,
        shape=[150] * 3,
        chunks=[128] * 3,
        order="C",
        dtype="|u1",
        dimension_separator="/",
        compressor=None,
        filters=None,
    )
    calls = []

    def fetch(url, limit):
        calls.append(url)
        if url.endswith(".zarray"):
            return json.dumps(meta).encode()
        z, y, x = map(int, url.split("/")[-3:])
        return bytes([z * 80 + y * 20 + x * 4 + int("second" in url)]) * 128**3

    monkeypatch.setattr(volume, "_fetch", fetch)
    xyz, n, d = [[[127.5, 127.5, 127.5]]], [[[0, 0, 1]]], [-0.5, 0, 0.5]

    def read(name="first", cap=16):
        return volume.sample(f"https://example.com/{name}/0/", xyz, n, d, tmp_path, cap)

    with pytest.raises(ValueError):
        read(cap=15)
    assert calls == []
    np.testing.assert_array_equal(read(), [[[12, 52, 92]]])
    np.testing.assert_array_equal(read(), [[[12, 52, 92]]])
    assert len(calls) == 9
    cached = next(tmp_path.glob("*/0_0_0"))
    with cached.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    with pytest.raises(OSError):
        read()
    np.testing.assert_array_equal(read("second"), [[[13, 53, 93]]])
    meta["compressor"] = {"id": "blosc"}
    with pytest.raises(ValueError):
        read("compressed")


def test_short_or_missing_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(volume, "_fetch", lambda *args: b"short")
    with pytest.raises(OSError):
        volume._cached("https://example.com", tmp_path, "0/0/1", 128**3)
    assert not list(tmp_path.iterdir())


def test_validation(tmp_path):
    for xyz, n, d in [
        ([[1, 2, 3]], [[1, 0, 0]], [1]),
        ([[[0, 2, 3]]], [[[1, 0, 0]]], [-1]),
        ([[[0, 0, 0]]], [[[1, 0, 0]]], [np.nan]),
    ]:
        with pytest.raises(ValueError):
            volume.sample("missing", xyz, n, d, tmp_path)
