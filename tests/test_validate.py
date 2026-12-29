import numpy as np
from sheet_continuation.validate import check, _contacts, between


def strip(xs, zs):
    y = np.arange(4)[:, None]
    return np.stack(np.broadcast_arrays(xs, y, zs), axis=-1).astype(float)


def test_plane():
    p = strip([0, 1, 2, 3], [0, 0, 0, 0])
    assert check(p)["ok"]
    assert check(p[::-1])["ok"]
    assert check(p + 1e5)["ok"]


def test_hole():
    p = strip([0, 1, 2, 3], [0, 0, 0, 0])
    p[1, 1] = -1
    assert not check(p)["ok"]
    assert check(p)["triangles"] == 10
    p[:] = np.nan
    assert check(p)["invalid_vertices"] == 16
    assert not check(p)["ok"]


def test_collapse_and_fold():
    p = strip([0, 1, 1, 3], [0, 0, 0, 0])
    assert check(p)["degenerate_triangles"] == 6
    assert not check(p)["ok"]
    q = strip([0, 1, 0.3], [0, 0, 0.1])
    assert check(q)["reversed_edges"] == 3
    assert check(q)["intersections"] == 0


def test_contact():
    a = np.array([[0.0, 0.0, 0.0], [2, 0, 0], [0, 2, 0]])
    b = np.array(
        [
            a + [1.1, 1.1, 0],
            a + [1, 1, 0],
            a + [0.9, 0.9, 0],
            a + [0, 0, 0.00001],
            a,
            [[0.5, 0.5, 1], [0.5, 0.5, -1], [1, 0.5, -1]],
        ]
    )
    ans = np.array([False, True, True, False, True, True])
    for _ in range(5):
        m = np.linalg.qr(np.random.default_rng(_).normal(size=(3, 3)))[0]
        ap = np.broadcast_to(a @ m, b.shape)
        bp = b @ m
        assert np.array_equal(_contacts(ap, bp, 1e-8), ans)
        assert np.array_equal(_contacts(bp, ap, 1e-8), ans)


def test_intersection():
    p = strip([0, 2, 0, 2], [0, 2, 2, 0])
    assert check(p)["intersections"] > 0
    q = strip([0, 2, 1, 0.5], [0, 0, 0, 0])
    assert check(q)["intersections"] > 0
    # An interpenetration below the grid spacing with little local bending.
    t = np.linspace(0, 2.4 * np.pi, 49)
    ring = strip(np.sin(t), np.cos(t))
    assert check(ring)["intersections"] > 0
    assert check(ring)["reversed_edges"] == 0
    assert check(ring[:, :39])["ok"]


def test_between():
    p = strip([0, 1, 2, 3], [0, 0, 0, 0])
    q = strip([0, 1, 2, 3], [-1, -0.5, 0.5, 1])
    assert between(p, q) > 0
    assert between(p, q) == between(q, p)
    assert between(p, q + [0, 0, 2]) == 0
