#!/usr/bin/env python3
"""The data behind the stratosphere page's one-member view (assets/member_view.js): any member of an ensemble on large
10 and 100 hPa maps, with its own zonal wind, heat flux and Arctic Oscillation.

write() puts, beside a run's member sheets (member_sheets.py), files named after the run so that none is ever read with
another run's:
  <ver>_view.json            the members' names (the mean first), each member's vortex shape by lead, the leads' valid
                             times, each level's grid and how it is drawn, where each stamp sits on the sheet (a click on
                             a stamp opens its member), the coastline, and the AO by member where the caller has it
  <ver>_<level>_<k>.bin      member k's height at the level, gzipped int16 (lead, lat, lon): the level's unit from its
                             base, each row as its first value and the steps from one longitude to the next
  <ver>_<level>_normal.bin   the normal of each lead, the same way
The wind, the heat flux and the extended runs' AO come from files other steps write: series() is their common form, the
members by name.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

# how each level is packed and drawn, m: base and unit of the int16; the shading's step and the black lines'; demean, the
# anomaly less its own mean over the map (at 10 hPa the whole surface moves with the QBO, the trend and a model's drift)
LEVEL = {
    10: {"base": 30000.0, "pack": 5.0, "shade": 100, "step": 480, "demean": True},
    100: {"base": 16000.0, "pack": 4.0, "shade": 40, "step": 160, "demean": False},
}
THIN_BELOW = 2.0  # degrees: a grid finer than this keeps every second row and column, enough for fields this smooth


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


def _pack(z: np.ndarray, how: dict, path: Path) -> None:
    q = np.round((z - how["base"]) / how["pack"]).astype("<i2")
    q[..., 1:] = np.diff(q, axis=-1)  # steps along a row: half the size once packed
    path.write_bytes(gzip.compress(q.tobytes(), 6, mtime=0))


def write(d: Path, ver: str, valid, names, shapes, fields: dict, cells: dict, shore, ao=None) -> None:
    """The run's files into d. fields {level: (z (member, lead, lat, lon), normal (lead, lat, lon), lat, lon)} in m, lat
    rising to the pole; names, shapes (a list by lead, None where there is none) and ao (member, lead) of the members,
    without the mean."""
    grids = {}
    for lev, (z, normal, lat, lon) in fields.items():
        thin = 2 if lat[1] - lat[0] < THIN_BELOW else 1
        rows, cols = slice((len(lat) - 1) % thin, None, thin), slice(None, None, thin)  # the last row is the pole
        if not np.isclose(lat[-1], 90.0):
            raise ValueError(f"the {lev} hPa rows miss the pole")
        how = LEVEL[lev]
        _pack(normal[:, rows, cols], how, d / f"{ver}_{lev}_normal.bin")
        _pack(z[:, :, rows, cols].mean(0), how, d / f"{ver}_{lev}_0.bin")
        for k in range(len(z)):
            _pack(z[k][:, rows, cols], how, d / f"{ver}_{lev}_{k + 1}.bin")
        grids[str(lev)] = how | {"lat": [float(lat[rows][0]), 90.0, len(lat[rows])], "lon": len(lon[cols])}
    doc = {
        "names": ["Mean", *names],
        "shapes": [None, *shapes],
        "valid": [f"{t:%Y-%m-%dT%H:%M}" for t in valid],
        "levels": grids,
        "cells": cells,
        "south": south_of(fields),
        "coast": [np.round(s, 3).tolist() for s in shore],
    }
    if ao is not None:
        doc["ao"] = [[round(float(x), 2) if np.isfinite(x) else None for x in row] for row in ao]
    (d / f"{ver}_view.json").write_text(json.dumps(doc, separators=(",", ":")))


def south_of(fields: dict) -> float:
    """The latitude of the maps' rim: the first every level reaches, whole degrees."""
    return float(np.ceil(max(f[2][0] for f in fields.values()) + 1.0))
