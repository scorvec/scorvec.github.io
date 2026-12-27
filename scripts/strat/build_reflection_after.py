#!/usr/bin/env python3
"""Reference for reflection_past.py: 500 hPa height, sea-level pressure and 2 m temperature around the regional reflection events of
reference/reflection_index.json, over the North Pacific and North America (SECTOR).

    python build_reflection_after.py      # -> reference/reflection_after.nc (inputs: ERA5_STORE, committed refs)

ERA5's daily 1.5 deg fields, November to April, as anomalies from the 1991-2020 day-of-year mean (366 slots, +/-15 days)
less each cell's linear trend. Each window after the onsets (build_reflection_index.WINDOWS) is averaged over the events
and compared with random onsets, one for one in the same calendar months: `mean` is the difference, `p` two-sided from the
spread of N_NULL such draws, and `sig` marks what passes the false-discovery rate at 10 % over the field's four maps.
"""

from __future__ import annotations

import json

import build_reflection_index as BR
import numpy as np
import pandas as pd
import xarray as xr
from localdirs import env_dir
from quantmet.degdays import doy366
from quantmet.stats import benjamini_hochberg
from scipy.stats import norm

OUT = BR.HERE / "reference" / "reflection_after.nc"
SECTOR = (20.0, 80.0, 150.0, 310.0)  # south, north, west, east
MONTHS = (11, 12, 1, 2, 3, 4)
N_NULL = 1000


def daily(var: str) -> xr.DataArray:
    parts = []
    for f in sorted(env_dir("ERA5_STORE", "wb2_1p5_daily", var).glob(f"{var}_*.nc")):
        with xr.open_dataset(f) as d:
            x = d[var].transpose("time", "latitude", "longitude")
            # some years spell the same grid as 29.999...
            x = x.assign_coords(latitude=x.latitude.round(2), longitude=x.longitude.round(2))
            x = x[x.time.dt.month.isin(MONTHS).values]
            parts.append(
                x.sortby("latitude")
                .sel(latitude=slice(*SECTOR[:2]), longitude=slice(*SECTOR[2:]))
                .astype("float32")
                .load()
            )
    return xr.concat(parts, "time")


def anomalies(x: xr.DataArray) -> tuple[pd.DatetimeIndex, np.ndarray]:
    t = pd.DatetimeIndex(x.time.values).normalize()
    v, slot = x.values, np.asarray(doy366(t))
    base = (t.year >= BR.BASE[0]) & (t.year <= BR.BASE[1])
    total, count = np.zeros((366, *v.shape[1:])), np.zeros(366)
    for d in np.unique(slot):
        at = base & (slot == d)
        total[d], count[d] = v[at].sum(0), at.sum()
    near = [np.arange(d - 15, d + 16) % 366 for d in range(366)]
    clim = np.stack([total[n].sum(0) / max(count[n].sum(), 1) for n in near])
    v = v - clim[slot].astype("float32")
    k = ((t - t[0]).days.to_numpy() / 3652.5).astype("float32")
    k -= k.mean()
    slope = np.tensordot(k, v, (0, 0)) / (k**2).sum()
    v -= v.mean(0) + k[:, None, None] * slope
    return t, v


def composites(var: str, onsets: list[pd.Timestamp]) -> xr.Dataset:
    x = daily(var)
    t, v = anomalies(x)
    full = pd.date_range(t[0], t[-1])
    day = np.full(len(full), -1)
    day[full.get_indexer(t)] = np.arange(len(t))
    total = np.concatenate([np.zeros((1, *v.shape[1:]), "float64"), np.cumsum(v, 0, dtype="float64")])

    def window(at: np.ndarray, a0: int, a1: int) -> np.ndarray:
        i, j = day[at + a0], day[at + a1]
        ok = (i >= 0) & (j - i == a1 - a0)
        return ((total[j[ok] + 1] - total[i[ok]]) / (a1 - a0 + 1)).mean(0)

    ons = full.get_indexer(pd.DatetimeIndex([d for d in onsets if d <= full[-1] - pd.Timedelta(days=30)]))
    inner = (np.arange(len(full)) >= 10) & (np.arange(len(full)) < len(full) - 30)
    pool = {m: np.flatnonzero(inner & (full.month == m)) for m in {full[i].month for i in ons}}
    rng = np.random.default_rng(2022)
    draws = np.array([[rng.choice(pool[full[i].month]) for i in ons] for _ in range(N_NULL)])
    mean, p = [], []
    for a0, a1 in BR.WINDOWS:
        null = np.stack([window(d, a0, a1) for d in draws])
        diff = window(ons, a0, a1) - null.mean(0)
        mean.append(diff)
        p.append(2 * norm.sf(np.abs(diff) / null.std(0, ddof=1)))
    p = np.stack(p)
    sig = benjamini_hochberg(p.ravel(), 0.10).reshape(p.shape)
    print(f"{var}: {len(ons)} events, {[round(float(s.mean()), 2) for s in sig]} of the cells significant", flush=True)
    dims = ("window", "latitude", "longitude")
    return xr.Dataset(
        {f"{var}_mean": (dims, np.stack(mean).astype("float32")), f"{var}_sig": (dims, sig.astype("int8"))},
        {"latitude": x.latitude.values, "longitude": x.longitude.values, "window": [a for a, _ in BR.WINDOWS]},
    ).assign_attrs(
        windows=json.dumps(BR.WINDOWS), events=len(ons), first=f"{min(onsets):%Y}", last=f"{full[ons[-1]]:%Y}"
    )


def main() -> int:
    ref = json.loads(BR.OUT.read_text())
    onsets = [pd.Timestamp(e["onset"]) for e in ref["events"]]
    d = xr.merge([composites(v, onsets) for v in ("z500", "slp", "t2m")], combine_attrs="override")
    d.to_netcdf(OUT, encoding={k: {"zlib": True, "complevel": 9} for k in d.data_vars})
    print(f"wrote {OUT.name}, {OUT.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
