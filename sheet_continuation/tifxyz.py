"""Read a TIFXYZ guide, form CT rays and export a separate 2x patch.

Mesh indices are zero-based (row, column). Values are level-zero XYZ voxels.
The tracking array's first dimension follows increasing guide rows for
axis='y', increasing guide columns for axis='x'. Stored grids always use
the source row and column order.
"""

import json
from operator import index
from pathlib import Path
from uuid import uuid4

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates


def _scale(meta):
    if not isinstance(meta, dict) or meta.get("format", "tifxyz") != "tifxyz":
        raise ValueError("Expected TIFXYZ metadata")
    scale = np.asarray(meta.get("scale"), dtype=float)
    if scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Expected positive finite scale [sx, sy]")
    return scale


def read(folder):
    """Read grid and metadata. Use -1 for missing or masked XYZ triples.

    For compatibility with strict readers, accept only 255 in mask.tif.
    Z must be strictly positive for compatibility with Volume Cartographer.
    """
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    _scale(meta)
    planes = [tifffile.imread(folder / f"{key}.tif") for key in "xyz"]
    if any(p.ndim != 2 or p.shape != planes[0].shape for p in planes):
        raise ValueError("Expected three equally sized 2D coordinate planes")
    grid = np.stack(planes, axis=-1).astype(float)
    valid = np.all(np.isfinite(grid) & (grid >= 0), axis=-1) & (grid[..., 2] > 0)
    if (folder / "mask.tif").exists():
        mask = tifffile.imread(folder / "mask.tif")
        if mask.shape != valid.shape or mask.dtype != np.uint8:
            raise ValueError("Expected matching uint8 mask")
        valid &= mask == 255
    grid[~valid] = -1
    return grid, meta


def field(grid, r, c, axis):
    """Sample a 15-by-9 node window at eight intervals per original edge.

    Four complete additional nodes on each side support smoothing and cubic
    interpolation. Returns XYZ and unit normals [113,65,3], depths [-78,78].
    """
    grid = np.asarray(grid)
    if grid.ndim != 3 or grid.shape[2] != 3 or axis not in ("x", "y"):
        raise ValueError("Expected an H x W x 3 grid and axis x or y")
    r, c = index(r), index(c)
    if axis == "x":
        grid, r, c = grid.swapaxes(0, 1), c, r
    if not (11 <= r < grid.shape[0] - 11 and 8 <= c < grid.shape[1] - 8):
        raise ValueError("Guide does not cover the required patch and halo")
    patch = grid[r - 11 : r + 12, c - 8 : c + 9].astype(float)
    if not np.all(np.isfinite(patch) & (patch >= 0)):
        raise ValueError("Missing guide vertices in patch or halo")
    rc = np.mgrid[:113, :65] / 8 + 4

    def sample(g):
        return np.stack([map_coordinates(a, rc, order=3) for a in g.transpose(2, 0, 1)], axis=-1)

    xyz = sample(patch)
    smooth = sample(gaussian_filter(patch, (1.45, 1.45, 0)))
    dr, dc = np.gradient(smooth, axis=(0, 1))
    normal = np.cross(dc, dr)
    if axis == "x":
        normal = -normal
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 1e-8)):
        raise ValueError("Degenerate guide normal")
    return xyz, normal / length, np.arange(-78, 79)


def write(folder, xyz, meta, axis, provenance):
    """Write a new patch from tracking-order XYZ [29,W,3] at 2x density.

    Provide a JSON-compatible provenance dictionary with the source, center
    indices and anchor side. Absolute scan coordinates are never rescaled.
    """
    folder = Path(folder)
    xyz = np.asarray(xyz, dtype=np.float32)
    if (
        xyz.ndim != 3
        or xyz.shape[0] != 29
        or xyz.shape[-1] != 3
        or xyz.shape[1] < 17
        or xyz.shape[1] % 2 != 1
        or axis not in ("x", "y")
    ):
        raise ValueError("Expected tracking-order XYZ [29,W,3] with odd W >= 17 and axis x or y")
    if axis == "x":
        xyz = xyz.swapaxes(0, 1)
    valid = np.all(np.isfinite(xyz) & (xyz >= 0), axis=-1) & (xyz[..., 2] > 0)
    if not valid.any() or not np.all(valid | np.all(xyz == -1, axis=-1)):
        raise ValueError("Expected valid coordinates or explicit (-1,-1,-1) gaps")
    points = xyz[valid]
    out = dict(
        format="tifxyz",
        type="seg",
        uuid=str(uuid4()),
        scale=(2 * _scale(meta)).tolist(),
        bbox=[points.min(0).tolist(), points.max(0).tolist()],
    )
    info = dict(provenance, axis=axis, source_uuid=meta.get("uuid"), subdivision=2)
    info_json = json.dumps(info, indent=2, allow_nan=False)
    meta_json = json.dumps(out, indent=2, allow_nan=False)
    folder.mkdir(parents=True, exist_ok=False)
    for key, plane in zip("xyz", xyz.transpose(2, 0, 1)):
        tifffile.imwrite(folder / f"{key}.tif", plane, metadata=None)
    tifffile.imwrite(folder / "mask.tif", valid.astype(np.uint8) * 255, metadata=None)
    (folder / "provenance.json").write_text(info_json + "\n", encoding="utf-8")
    (folder / "meta.json").write_text(meta_json + "\n", encoding="utf-8")
    return folder
