#!/usr/bin/env python3
"""What the troposphere over the pole did after the sudden warmings on record, for cap_response.py.

    python build_cap_response.py        # -> reference/cap_response.json (inputs: ERA5_STORE, committed references)

ERA5 polar-cap (65-90N) height at 100, 500 and 1000 hPa, daily since 1959, less a seasonal cycle (three harmonics) and a
linear trend that varies with the season (one harmonic): without it the warming Arctic makes recent events look stronger
than old ones. The warmings are the major ones whose wind at 60N and 10 hPa turned easterly in November-March (Charlton
and Polvani 2007): from ERA5's 12 UTC wind to 1979, then the site's MERRA-2 list without its marginal cases.

  curve    the mean over the warmings by day from the onset, as centred 7-day means, with its 95 % range from resampling
           the warmings
  windows  the same for the mean of WINDOWS, with the share of warmings above normal
  events   each warming's own mean over the days of EVENT_DAYS, for the member-by-member figure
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
from build_strat_history import cp07
from localdirs import env_dir

OUT = HERE / "reference" / "cap_response.json"
LEVELS = (100, 500, 1000)
LAGS = np.arange(-15, 61)
WINDOWS = {"before": (-15, -1), "d8_14": (8, 14), "d15_28": (15, 28), "d29_42": (29, 42)}
EVENT_DAYS = {100: (0, 14), 500: (15, 28), 1000: (15, 28)}
DRAWS = 5000


def cap(path: Path) -> pd.DataFrame:
    with xr.open_dataset(path) as d:
        z = d.zplev.sel(latitude=slice(65, 90), level=list(LEVELS))
        return z.weighted(np.cos(np.deg2rad(z.latitude))).mean(("latitude", "longitude")).to_pandas()


def anomaly(z: pd.DataFrame) -> pd.DataFrame:
    x = 2 * np.pi * (z.index.dayofyear - 1) / 365.25
    year = (z.index - pd.Timestamp("1990-01-01")).days / 365.25
    cycle = np.column_stack([np.ones(len(x)), *(f(k * x) for k in (1, 2, 3) for f in (np.cos, np.sin))])
    X = np.column_stack([cycle, cycle[:, :3] * np.asarray(year)[:, None]])
    return z - X @ np.linalg.lstsq(X, z.to_numpy(), rcond=None)[0]


def warmings(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    """The onsets whose LAGS lie in the record."""
    late = json.loads((HERE / "reference" / "strat_history_events.json").read_text())
    start = pd.Timestamp(late["period"].split("..")[0])
    with xr.open_dataset(HERE / "reference" / "u60_era5_early.nc") as d:
        early = cp07(d.u60.sel(lev=10.0).to_series()[: start - pd.Timedelta(days=1)])
    days = [*map(pd.Timestamp, early), *(pd.Timestamp(e["date"]) for e in late["ssw"] if not e["marginal"])]
    reach = [pd.Timedelta(days=int(k)) for k in (LAGS[0] - 3, LAGS[-1] + 3)]
    return [d for d in days if d + reach[0] >= first and d + reach[1] <= last]


def summary(v: np.ndarray, pick: np.ndarray) -> dict:
    """The mean over the warmings (first axis) and its 95 % range."""
    low, high = np.percentile(v[pick].mean(1), (2.5, 97.5), axis=0)
    return {k: np.round(x, 1).tolist() for k, x in (("mean", v.mean(0)), ("low", low), ("high", high))}


def main() -> int:
    files = sorted(env_dir("ERA5_STORE", "wb2_1p5_daily", "zplev").glob("zplev_*.nc"))
    with ProcessPoolExecutor(8) as pool:
        a = anomaly(pd.concat(pool.map(cap, files)).sort_index())
    on = warmings(a.index[0], a.index[-1])
    pick = np.random.default_rng(0).integers(0, len(on), (DRAWS, len(on)))
    week = a.rolling(7, center=True).mean()
    out = {
        "source": f"ERA5 {a.index[0]:%Y-%m-%d}..{a.index[-1]:%Y-%m-%d}, WeatherBench 2 1.5 deg daily",
        "onsets": [f"{d:%Y-%m-%d}" for d in on],
        "lags": LAGS.tolist(),
        "levels": {},
        "events": {},
    }

    def means(lev: int, first: int, last: int) -> np.ndarray:
        return np.array([a[lev][d + pd.Timedelta(days=first) : d + pd.Timedelta(days=last)].mean() for d in on])

    for lev in LEVELS:
        curve = np.array([week[lev].reindex(d + pd.to_timedelta(LAGS, "D")) for d in on])
        entry = {"curve": summary(curve, pick), "windows": {}}
        for k, (p, q) in WINDOWS.items():
            v = means(lev, p, q)
            entry["windows"][k] = {"days": [p, q], **summary(v, pick), "above": round(float((v > 0).mean()), 2)}
            print(lev, k, entry["windows"][k])
        out["levels"][str(lev)] = entry
        days = EVENT_DAYS[lev]
        out["events"][str(lev)] = {"days": list(days), "mean": np.round(means(lev, *days), 1).tolist()}
    OUT.write_text(json.dumps(out) + "\n")
    print(f"{len(on)} warmings -> {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
