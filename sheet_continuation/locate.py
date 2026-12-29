import math

import numpy as np


def locate(grid, xyz, max_distance=24.0):
    """Find the nearest valid guide vertex in scan XYZ voxels, before axis swaps.

    Pass the grid returned by read() to respect mask.tif. Distances refer to
    vertices, not an interpolated surface. Ties need an explicit row and column.
    If the input was rounded to whole voxels, either distance can change by
    sqrt(3)/2. A margin <= sqrt(3) leaves the winner potentially uncertain.
    This warning says nothing about which sheet is correct. field() must still
    verify the selected patch and its halo.
    """
    g = np.asarray(grid)
    q = np.asarray(xyz, dtype=float)
    cap = float(max_distance)
    bound = np.iinfo(np.int32).max
    if g.ndim != 3 or g.shape[2] != 3 or not g.size or g.dtype.kind not in "fiu":
        raise ValueError("Expected a nonempty numeric H x W x 3 guide")
    if q.shape != (3,) or not np.all((q >= 0) & (q <= bound)):
        raise ValueError("Expected three finite nonnegative XYZ voxel coordinates in int32 range")
    if not 0 <= cap <= bound:
        raise ValueError("Expected a finite nonnegative distance limit in int32 range")

    # Keep two candidates per block. No spatial index or full-grid copy needed.
    best = []
    step = max(1, 262144 // g.shape[1])
    for start in range(0, len(g), step):
        block = g[start : start + step]
        valid = np.all((block >= 0) & (block <= bound), axis=-1)
        rows, cols = np.nonzero(valid)
        if not rows.size:
            continue
        delta = block[rows, cols].astype(float) - q
        d2 = np.einsum("ij,ij->i", delta, delta)
        for _ in range(min(2, len(d2))):
            i = d2.argmin()
            best.append((math.sqrt(d2[i]), start + int(rows[i]), int(cols[i])))
            d2[i] = np.inf
        best = sorted(best)[:2]
    if not best:
        raise ValueError("Guide has no valid vertices")
    distance, row, column = best[0]
    if distance > cap:
        raise ValueError(f"Nearest guide vertex is {distance:.6g} voxels away, limit {cap:g}")
    second = best[1][0] if len(best) == 2 else None
    if second is not None and math.isclose(second, distance, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError(f"Tied vertices {best[0][1:]} and {best[1][1:]}. Specify row and column.")
    return dict(
        row=row,
        column=column,
        xyz=q.tolist(),
        vertex_xyz=g[row, column].astype(float).tolist(),
        distance=distance,
        runner_up=list(best[1][1:]) if second is not None else None,
        runner_up_distance=second,
        uncertain=second is not None and second - distance <= math.sqrt(3),
    )
