#!/usr/bin/env python3
"""The data behind the stratosphere page's one-member view (assets/member_view.js): any member of an ensemble on a large
10 hPa map, with its own zonal wind and heat flux.

write() puts, beside a run's member sheets (member_sheets.py), files named after the run so that none is ever read with
another run's:
  <ver>_members.json   the members' names (the mean first), each member's vortex shape by lead, the leads' valid times,
                       the grid, where each stamp sits on the sheet (a click on a stamp opens its member), the coastline
  <ver>_<k>.bin        member k's 10 hPa height, gzipped int16 (lead, lat, lon): PACK m a unit from BASE, each row as its
                       first value and the steps from one longitude to the next
  <ver>_normal.bin     the normal of each lead, the same way
The wind and the heat flux come from files other steps write: series() is their common form, the members by name.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

BASE, PACK = 30000.0, 5.0  # m
THIN = 2  # every second row and column of the 1.5 degree cells: 3 degrees holds a field this smooth


def names_of(ids) -> list[str]:
    """The members' names on the page from a run file's ids: gec00 the control, gep07 and m007 by number."""
    return ["Control" if str(m) == "gec00" else str(int(str(m).lstrip("gepm"))) for m in ids]


def series(init, valid, names: list[str], key: str, values: np.ndarray, digits: int = 1) -> dict:
    """{"init", "valid", "names", key: [member][lead]} with null for a gap; values (member, lead)."""
    v = np.round(np.asarray(values, float), digits)
    if v.shape != (len(names), len(valid)):
        raise ValueError(f"{key}: {v.shape} values for {len(names)} members and {len(valid)} times")
    return {
        "init": f"{init:%Y-%m-%dT%H:%M}",
        "valid": [f"{t:%Y-%m-%dT%H:%M}" for t in valid],
        "names": list(names),
        key: [[float(x) if np.isfinite(x) else None for x in row] for row in v],
    }


def _pack(z: np.ndarray, path: Path) -> None:
    q = np.round((z - BASE) / PACK).astype("<i2")
    q[..., 1:] = np.diff(q, axis=-1)  # steps along a row: half the size once packed
    path.write_bytes(gzip.compress(q.tobytes(), 6, mtime=0))


def write(d: Path, ver: str, valid, names, shapes, z, normal, lat, lon, cells: dict, shore) -> None:
    """The run's files into d. z (member, lead, lat, lon) and normal (lead, lat, lon) in m, lat rising to the pole;
    names and shapes (a list by lead, None where there is none) of the members, without the mean."""
    rows, cols = slice(1, None, THIN), slice(None, None, THIN)  # rows from the pole's down: the last row is the pole
    if not np.isclose(lat[rows][-1], 90.0):
        raise ValueError("the thinned rows miss the pole")
    _pack(normal[:, rows, cols], d / f"{ver}_normal.bin")
    _pack(z[:, :, rows, cols].mean(0), d / f"{ver}_0.bin")
    for k in range(len(z)):
        _pack(z[k][:, rows, cols], d / f"{ver}_{k + 1}.bin")
    doc = {
        "names": ["Mean", *names],
        "shapes": [None, *shapes],
        "valid": [f"{t:%Y-%m-%dT%H:%M}" for t in valid],
        "lat": [float(lat[rows][0]), float(lat[rows][-1]), len(lat[rows])],
        "lon": len(lon[cols]),
        "base": BASE,
        "pack": PACK,
        "cells": cells,
        "coast": [np.round(s, 3).tolist() for s in shore],
    }
    (d / f"{ver}_members.json").write_text(json.dumps(doc, separators=(",", ":")))
