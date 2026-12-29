"""Fetch only SHA-256 pinned mesh inputs, never CT or model weights.

Run python benchmark/download.py CACHE --groups 139 voluta
Use --offline to verify selected files without any network requests.
Data terms are CC BY-NC 4.0, https://scrollprize.org/data
Sources include the Vesuvius Challenge, VOLUTA and TIFXYZ Retrace.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


INPUTS = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))


def _check(data, spec, label):
    if len(data) != spec["bytes"] or sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {label}. Check source and cache.")


def _fetch(spec):
    # Published versions are pinned by digest, including the entire Retrace zip.
    url = spec["url"]
    retry = Retry(total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    data = bytearray()
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        with session.get(url, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=65536):
                data.extend(chunk)
                if len(data) > spec["bytes"]:
                    raise ValueError(f"Oversized response at {url}")
    _check(data, spec, url)
    return data


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _ensure(root, entry, offline):
    base = root / entry["path"]
    members = entry.get("members", {"": entry})
    missing = {}
    for name, spec in members.items():
        path = base / name
        if path.exists():
            _check(path.read_bytes(), spec, path)
        elif offline:
            raise FileNotFoundError(f"Missing offline input {path}")
        else:
            missing[name] = spec
    if not missing:
        return
    raw = _fetch(entry)
    if "members" not in entry:
        _save(base, raw)
        return
    # Read only listed files. Never extract arbitrary archive paths.
    with ZipFile(BytesIO(raw)) as archive:
        for name, spec in missing.items():
            if archive.getinfo(name).file_size != spec["bytes"]:
                raise ValueError(f"Unexpected size in archive for {name}")
            data = archive.read(name)
            _check(data, spec, name)
            _save(base / name, data)


def download(root, groups, *, offline=False):
    """Populate or verify root/<group> and return the supplied root as a Path.

    Groups are 139 and 1447 (published grids), voluta (comparison turns),
    holdout (reported jumps), and retrace (published alternative). Files with
    a wrong digest are left untouched and raise an exception.
    """
    root = Path(root)
    if isinstance(groups, str):
        groups = [groups]
    groups = list(dict.fromkeys(groups))
    if not groups or not set(groups).issubset(INPUTS):
        raise ValueError(f"Select one or more groups from {list(INPUTS)}")
    cache = root.resolve()
    tasks = [(cache / group, entry) for group in groups for entry in INPUTS[group]]
    # Validate before worker threads create previously missing directories.
    # Windows resolves partially existing paths inconsistently under that race.
    for folder, entry in tasks:
        for name in entry.get("members", [""]):
            path = folder / entry["path"] / name
            if not path.resolve().is_relative_to(folder):
                raise ValueError(f"Unexpected cache path {path}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda args: _ensure(*args, offline), tasks))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--groups", nargs="+", choices=list(INPUTS), default=list(INPUTS))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    result = download(args.root, args.groups, offline=args.offline)
    print(f"Verified {', '.join(args.groups)} under {result}")
