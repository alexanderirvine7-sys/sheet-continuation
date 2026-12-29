import numpy as np
from benchmark.fibers import flat


def test_flat_plane():
    r, c = np.mgrid[:29, :17]
    g = np.stack([30 + c * 10.25, 20 + r * 10.25, np.full_like(r, 100)], axis=-1)

    def sampler(x, n, d):
        samples = x[:, :, None, :] + n[:, :, None, :] * d[:, None]
        assert np.array_equal(d, [-1, 0, 1])
        assert np.allclose(n, [0, 0, 1])
        return samples[..., 0] * 0.25 + samples[..., 1] * 0.125 + samples[..., 2]

    texture = flat(g, sampler)
    yy, xx = np.mgrid[:288, :165]
    assert texture.shape == (288, 165)
    assert np.allclose(texture, 0.25 * (30 + xx) + 0.125 * (20 + yy) + 100)


def test_bilinear_saddle():
    r, c = np.mgrid[:29, :17]
    g = np.stack([30 + c * 10.25, 20 + r * 10.25, 20 + r * c * 0.12], axis=-1)

    def sampler(x, n, d):
        return x[..., 2, None] + n[..., 2, None] * d

    yy, xx = np.mgrid[:288, :165]
    assert np.allclose(flat(g, sampler), 20 + 0.12 * xx * yy / 10.25**2)
