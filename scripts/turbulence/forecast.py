#!/usr/bin/env python3
"""Clear-air turbulence for one forecast hour from the blend of the indices, on the scale of two winters of reports.

The blend is fitted to moderate airliner EDR (score.py) on the rows cases.py read, and turned into a rank among ordinary
flights. Out of days it was not fitted on come, for every rank, the EDR that one reading in ONE_IN exceeds and how many
times more often than on average a large jet reports severe turbulence. An index's rank on the forecast's own grid is
taken from `--ranks`, random places read on that grid.

    python scripts/turbulence/forecast.py --cases cases-ifs --ranks cases-ifs-0p1 --model ifs-0p1 --valid 2026121500
"""

from __future__ import annotations

import argparse
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import cases as C
import indices as X
import numpy as np
import score as S
from edr_events import SAMPLE
from gdps_turb import logistic
from scipy.ndimage import maximum_filter

ONE_IN = 100
KNOTS = (0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.9992, 1.0)
WEST, EAST = 180.0, 360.0


def rarity(p):
    return -np.log10(1.0005 - p)


def fit(folder):
    """The blend, and against its rarity among ordinary flights the EDR one reading in ONE_IN exceeds and the frequency
    of severe reports next to the average."""
    d, index, x = S.load(folder)
    _, fair = S.clear(d)
    kind, value, w = d["kind"], d["value"], d["weight"]
    rough, flights, severe = ((kind == k) & fair for k in (2, 3, 0))
    b = S.blended(x, rough, flights, w, d["time"] // 86400, np.random.default_rng(0))
    o = np.flatnonzero(flights)
    o = o[np.argsort(b[o])]
    p = np.interp(b, b[o], np.cumsum(w[o]) / w[o].sum())
    every = rough | (flights & (value < 0.22 - 1e-4))  # all the strong readings, a sample of the rest
    many = np.where(kind == 3, w / SAMPLE, w)
    at, edr, times = [], [], []
    for lo, hi in pairwise(KNOTS):
        m = np.flatnonzero(every & (p >= lo) & ((p < hi) | (hi == 1)))
        m = m[np.argsort(value[m])]
        c = np.cumsum(many[m]) / many[m].sum()
        at.append(rarity((lo + hi) / 2))
        edr.append(value[m][np.searchsorted(c, 1 - 1 / ONE_IN)])
        times.append((severe & (p >= lo) & ((p < hi) | (hi == 1))).sum() / severe.sum() / (hi - lo))
        print(f"  rank {lo:.4f}-{hi:.4f}: EDR {edr[-1]:.3f}, severe x{times[-1]:.1f}")
    n = np.random.default_rng(1).choice(o, 20 * rough.sum(), p=w[o] / w[o].sum())
    q = np.concatenate([np.flatnonzero(rough), n])
    chance = logistic(x[q], np.repeat([1.0, 0.0], [rough.sum(), n.size]))[0]
    c = chance(x[o])
    order = np.argsort(c)
    scale = c[order], np.cumsum(w[o][order]) / w[o].sum()
    return index, chance, scale, np.array(at), np.maximum.accumulate(edr), np.maximum.accumulate(times)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--ranks", type=Path, required=True)
    ap.add_argument("--model", choices=tuple(C.LEVELS), default="ifs-0p1")
    ap.add_argument("--valid", nargs="+", required=True, metavar="YYYYMMDDHH")
    ap.add_argument("--out", type=Path, default=Path("forecast"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index, chance, scale, at, edr, times = fit(a.cases)
    points = np.concatenate([np.load(f)["points"] for f in sorted(a.ranks.glob("**/part*.npz"))], axis=-1)
    points.sort(axis=-1)
    p = 100.0 * np.array(C.LEVELS[a.model])
    for name in a.valid:
        valid = int(dt.datetime.strptime(name, "%Y%m%d%H").replace(tzinfo=dt.UTC).timestamp())
        with ThreadPoolExecutor(12) as pool:
            f, lat, lon, lead = C.fields(a.model, valid, pool)
        got = X.indices(f, p, lat, lon, dict(u=f["u0"], v=f["v0"]))
        here = (lon >= WEST) & (lon <= EAST)
        near = 2 * round(0.27 / (lat[1] - lat[0])) + 1
        shape = (len(p) - 1 - C.FIRST, lat.size, int(here.sum()))
        strong, often = np.empty(shape, np.float32), np.empty(shape, np.float32)
        for k in range(shape[0]):
            cols = []
            for i, n in enumerate(index):
                v = maximum_filter(got[n][C.FIRST + k], near, mode=("nearest", "wrap"))[:, here]
                cols.append(rarity(np.searchsorted(points[i, k], v.ravel()) / points.shape[-1]))
            y = rarity(np.interp(chance(np.column_stack(cols)), *scale))
            strong[k] = np.interp(y, at, edr).reshape(shape[1:])
            often[k] = np.exp(np.interp(y, at, np.log(np.maximum(times, 0.05)))).reshape(shape[1:])
        top = {f"z{q}": f["z"][C.LEVELS[a.model].index(q)][:, here] for q in (300, 250)}
        wind = {f"speed{q}": np.hypot(f["u"], f["v"])[C.LEVELS[a.model].index(q)][:, here] for q in (300, 250)}
        np.savez_compressed(
            a.out / f"{name}.npz",
            edr=np.round(strong * 1000).astype(np.uint16),
            severe=np.round(often * 10).astype(np.uint16),
            lat=lat,
            lon=lon[here],
            levels=np.array(C.LEVELS[a.model][C.FIRST :]),
            lead=lead,
            **{n: v.astype(np.float32) for n, v in (top | wind).items()},
        )
        print(f"{name}, {lead} h ahead: EDR to {strong.max():.2f}, severe to x{often.max():.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
