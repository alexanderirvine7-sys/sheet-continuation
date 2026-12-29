"""Write a self-contained CT section viewer. No remote assets or telemetry."""

from pathlib import Path
import json
from base64 import b64encode
import numpy as np


def pack(a):
    """Store CT on its original byte scale for offline canvas display."""
    v = np.rint(a).clip(0, 255).astype("u1")
    return [v.shape[1], v.shape[0], b64encode(v.tobytes()).decode("ascii")]


def entry(ct, shifts, report):
    data = dict(report=report, sections=[])
    for j in range(0, ct.shape[1], 8):
        data["sections"].append(
            dict(image=pack(ct[:, j].T), lines=np.round(shifts[:, :, j].astype(float), 2).tolist())
        )
    return data


def save(items, path, summary=None):
    data = json.dumps(dict(items=items, summary=summary), separators=(",", ":"), allow_nan=False)
    data = data.replace("<", r"\u003c")
    src = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    Path(path).write_text(src.replace("/*DATA*/null", data), encoding="utf-8")
