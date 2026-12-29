"""A missing unused corner chunk must neither break nor corrupt a valid trace."""

import json
import numpy as np
from sheet_continuation import volume


def test_oblique_ray(monkeypatch, tmp_path):
    # Depth tiles along a diagonal avoid opposite corners of the bounding box.
    def read(url, limit):
        if url.endswith(".zarray"):
            return json.dumps(
                dict(
                    shape=[400] * 3,
                    chunks=[128] * 3,
                    dtype="|u1",
                    dimension_separator="/",
                    order="C",
                    compressor=None,
                    zarr_format=2,
                )
            ).encode()
        z, y, x = map(int, url.split("/")[-3:])
        assert abs(y - x) < 2
        return bytes([x + 10 * y]) * 128**3

    monkeypatch.setattr(volume, "_fetch", read)
    xyz = np.array([[[180, 180, 100]]])
    rays = np.array([[[1.0, 1.0, 0.0]]])
    z = np.arange(-150, 151)
    ct = volume.sample("https://example.com/0", xyz, rays, z, tmp_path)
    assert np.array_equal(ct.ravel(), 11 * ((180 + z) // 128))
