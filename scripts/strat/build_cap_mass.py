#!/usr/bin/env python3
"""Where the extra air over the pole sits after a sudden warming, stratosphere or troposphere, for cap_response.py.

    python build_cap_mass.py      # -> reference/cap_mass.json (inputs: ERA5_STORE, reference/cap_response.json)

ERA5, daily, averaged over 65-90N. The pressure at the surface THETA is the weight of the air above it, and air crosses such a
surface only as it is heated or cooled, over weeks: its quick changes are air moving into or out of the cap in the stratosphere.
Sea-level pressure less that is the same for the air below. The potential temperature is that of the layers between the store's
levels (from their thickness, cap_response.at_theta), interpolated in the logarithm of pressure at every grid point before the average.

The 500 hPa height is split as well: the 1000 hPa height, the air's mass, and the thickness of the layer between, its temperature.

surface_from: hPa of sea-level pressure per metre of the cap's 925 and 850 hPa heights, fitted on the same days, for a forecast
that has the heights alone.

Anomalies, warmings and resampling as in build_cap_response.py. Each series: the mean over the warmings by day from the onset
(centred 7-day means) with its 95 % range, and the same for the means over WINDOWS and the change from the first of them.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
from build_cap_response import DRAWS, anomaly, summary
from build_cap_response import OUT as RESPONSE
from cap_response import at_theta
from localdirs import env_dir

OUT = HERE / "reference" / "cap_mass.json"
THETA = 380.0  # K, near 130 hPa over the pole in winter
OTHERS = (350.0, 410.0, 440.0)  # K, to see whether the choice matters
LEVELS = (300, 250, 200, 150, 100, 50)
LAGS = np.arange(-28, 57)
WINDOWS = {"before": (-15, -1), "d0_7": (0, 7), "d8_14": (8, 14), "d15_28": (15, 28), "d29_42": (29, 42)}
NEAR = (925, 850)  # hPa, the heights that stand in for the surface pressure in a forecast without it


def cap(x: xr.DataArray) -> np.ndarray:
    return x.weighted(np.cos(np.deg2rad(x.latitude))).mean(("latitude", "longitude")).to_numpy()


def polar(z: xr.DataArray) -> xr.DataArray:
    return z.isel(latitude=np.flatnonzero(z.latitude.values >= 64.9)).load()


def cap_at_theta(z: xr.DataArray, theta: float) -> np.ndarray:
    x = z.sel(level=list(LEVELS)).transpose("time", "latitude", "longitude", "level")
    return cap(x.isel(level=0, drop=True).copy(data=at_theta(x.values.astype(float), LEVELS, theta)))


def one(path: Path) -> pd.DataFrame:
    with xr.open_dataset(path) as d:
        z = polar(d.zplev.sel(level=[*LEVELS, 500, *NEAR, 1000]))
    out = pd.DataFrame(index=pd.DatetimeIndex(z.time.values).normalize())
    for t in (THETA, *OTHERS):
        out[f"p{t:.0f}"] = cap_at_theta(z, t)
    for lev in (500, *NEAR, 1000):
        out[f"z{lev}"] = cap(z.sel(level=lev))
    with xr.open_dataset(env_dir("ERA5_STORE", "wb2_1p5_daily", "slp") / path.name.replace("zplev", "slp")) as d:
        slp = polar(d[next(iter(d.data_vars))])
    return out.join(pd.Series(cap(slp), pd.DatetimeIndex(slp.time.values).normalize(), name="surface"))


def main() -> int:
    files = sorted(env_dir("ERA5_STORE", "wb2_1p5_daily", "zplev").glob("zplev_*.nc"))
    with ProcessPoolExecutor(8) as pool:
        a = anomaly(pd.concat(pool.map(one, files)).sort_index().dropna())
    a = a.rename(columns={f"p{THETA:.0f}": "stratosphere"})
    near = a[[f"z{lev}" for lev in NEAR]].to_numpy()
    weight = np.linalg.lstsq(near, a.surface, rcond=None)[0]
    print("surface pressure from the heights: r", round(float(np.corrcoef(near @ weight, a.surface)[0, 1]), 4))
    a = a.drop(columns=[f"z{lev}" for lev in NEAR])
    a["troposphere"], a["thickness"] = a.surface - a.stratosphere, a.z500 - a.z1000
    on = [pd.Timestamp(d) for d in json.loads(RESPONSE.read_text())["onsets"]]
    pick = np.random.default_rng(0).integers(0, len(on), (DRAWS, len(on)))
    week = a.rolling(7, center=True).mean()
    doc = {"theta": THETA, "warmings": len(on), "years": [on[0].year, on[-1].year], "lags": LAGS.tolist(), "series": {}}
    doc["surface_from"] = {str(lev): round(float(w), 5) for lev, w in zip(NEAR, weight)}
    for k in a:
        v = {
            w: np.array([a[k][d + pd.Timedelta(days=p) : d + pd.Timedelta(days=q)].mean() for d in on])
            for w, (p, q) in WINDOWS.items()
        }
        curve = np.array([week[k].reindex(d + pd.to_timedelta(LAGS, "D")) for d in on])
        entry = {"windows": {w: summary(x, pick) for w, x in v.items()}}
        entry["change"] = summary(v["d15_28"] - v["before"], pick)
        print(k, {w: list(s.values()) for w, s in entry["windows"].items()}, "change", list(entry["change"].values()))
        if not k.startswith("p"):
            doc["series"][k] = {"curve": summary(curve, pick), **entry}
    OUT.write_text(json.dumps(doc) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
