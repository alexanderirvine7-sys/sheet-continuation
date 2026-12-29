"""Fixed sites, target assignments and sampling frames. Evaluation use only."""

from pathlib import Path
from dataclasses import dataclass
import numpy as np
from sheet_continuation import tifxyz
from . import switch1447

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CT139 = S3 + "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/"
CT1447 = switch1447.BASE

# The first two were used in method development. Locations derived from
# the public #3076 discussion. The uncertain w045 site is a separate probe.
REPORTED = [
    ("w047", 53, 148, "y"),
    ("w047", 51, 100, "y"),
    ("w047", 50, 80, "y"),
    ("w047", 45, 52, "y"),
    ("w047", 38, 360, "y"),
    ("w046", 253, 64, "x"),
    ("w046", 74, 68, "x"),
    ("w046", 71, 75, "y"),
    ("w046", 55, 142, "y"),
    ("w045", 25, 322, "x"),
    ("w047", 62, 350, "y"),
    ("w047", 27, 90, "y"),
    ("w046", 87, 137, "y"),
    ("w046", 229, 69, "y"),
]
TARGETS = [(46, 47)] * 4 + [(47, 46)] + [(44, 45)] * 4
# Every retained by_lot.csv jump with a complete 17 x 23 guide halo about
# the closest node. The annotated locations do not specify the right path.
JUMPS = [
    (109, 743, 603),
    (101, 1005, 222),
    (90, 451, 828),
    (80, 1029, 203),
    (71, 167, 492),
    (91, 464, 815),
    (88, 1000, 549),
]


@dataclass(frozen=True)
class Case:
    id: int
    cohort: str
    group: str
    mesh: str
    row: int
    col: int
    axis: str
    targets: tuple = ()

    @property
    def volume(self):
        return CT1447 if self.group == "1447" else CT139

    @property
    def pitch(self):
        return 2.0 if self.group == "holdout" else 2.5

    def inputs(self, root):
        folder = Path(root) / self.group / self.mesh
        grid, meta = tifxyz.read(folder)
        if self.cohort in ("injected", "replication"):
            g, _, _ = switch1447.patch(
                folder.parent, self.id - 14 if self.id < 31 else self.id - 25
            )
            return meta, tifxyz.field(g, 11, 8, "y")
        return meta, tifxyz.field(grid, self.row, self.col, self.axis)


def catalog():
    sites = []
    for i, (w, r, c, a) in enumerate(REPORTED):
        group = "reported" if i < 9 else "uncertain" if i == 9 else "control"
        refs = tuple(f"voluta/PHerc0139_t{t:03}" for t in TARGETS[i]) if i < 9 else ()
        sites.append(Case(i, group, "139", w, r, c, a, refs))
    for i, (w, v, r, c) in enumerate(switch1447.CASES[:6]):
        sites.append(Case(14 + i, "injected", "1447", w, r, c, "y", ("1447/" + w, "1447/" + v)))
    for i, (w, _, r, c) in enumerate(switch1447.CASES[:4]):
        sites.append(Case(20 + i, "control", "1447", w, r, c, "y"))
    for i, (t, r, c) in enumerate(JUMPS):
        sites.append(Case(24 + i, "audit", "holdout", f"PHerc0139_t{t:03}", r, c, "x"))
    for i, (w, v, r, c) in enumerate(switch1447.CASES[6:]):
        sites.append(Case(31 + i, "replication", "1447", w, r, c, "y", ("1447/" + w, "1447/" + v)))
    for i, (w, _, r, c) in enumerate(switch1447.CASES[6:]):
        sites.append(Case(37 + i, "control", "1447", w, r, c, "y"))
    return sites


def alternative(site, root):
    """Released TIFXYZ Retrace samples at corresponding half-grid sites."""
    import tifffile

    if site.id not in (0, 1, 2, 3, 5, 6, 7, 8):
        return None
    w = site.mesh
    folder = Path(root) / "retrace" / w / f"tifxyz-{w}-split" / w
    i, j = np.mgrid[-14:15, -8:9]
    if site.axis == "x":
        i, j = j, i
    i = i + 2 * (site.row - 32)
    j = j + 2 * (site.col - 28)
    result = []
    for side in "AB":
        xyz = np.stack(
            [tifffile.imread(folder / f"{w}-split_{side}.tifxyz" / (k + ".tif")) for k in "xyz"], -1
        )
        if i.min() < 0 or j.min() < 0 or i.max() >= len(xyz) or j.max() >= xyz.shape[1]:
            raise ValueError("Retrace crop outside public release")
        result.append(xyz[i, j])
    return np.stack(result)
