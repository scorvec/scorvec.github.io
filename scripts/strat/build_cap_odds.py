#!/usr/bin/env python3
"""How often the Arctic's surface pressure ran high after a sudden warming, by how strongly the warming showed at 100 hPa: the
odds that cap_response.py draws and applies to the forecast's members.

    python build_cap_odds.py      # -> reference/cap_odds.json (inputs: ERA5_STORE, DATA_ARCHIVE, committed references)

The odds come from CMIP6, not from observations: its historical runs, 1950-2014, already reduced to daily series (one file a run
for the heights and winds, one for the sea-level pressure). A warming is Charlton and Polvani's (2007): the 10 hPa wind at 60N turns easterly in November-March
after 20 westerly days and is westerly again for ten days before May. Anomalies are each run's own, less three harmonics and a
linear trend. For each warming: the mean height of the polar cap (65-90N) at 100 and at 500 hPa over days FIRST, and the mean
sea-level pressure over the cap over days THEN.

  odds       the share of warmings with the pressure above normal, in bins of the 100 hPa height, with its 95 % range from
             resampling models and then their runs; the same where the 500 hPa height was in its highest and its lowest third,
             which holds the troposphere's own state roughly fixed
  none       the share on the same calendar days of winters without a warming near
  era5       the observed warmings of build_cap_response.py in thirds by their 100 hPa height, the 1000 hPa height for the pressure
  isolation  ERA5, every day of November-March: the correlation of the 100 hPa height over days FIRST with the 1000 hPa height over
             days THEN, as it is, and with what the troposphere explains taken out by regression: the poleward heat flux across
             65N between 850 and 300 hPa (geostrophic, from the heights; days 0-14 and the 30 before), and the cap's 500 hPa height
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
from build_cap_response import OUT as RESPONSE
from build_cap_response import anomaly
from localdirs import env_dir

OUT = HERE / "reference" / "cap_odds.json"
FIRST, THEN = (0, 14), (15, 44)
EDGES = np.array([-np.inf, 0, 50, 100, 150, 200, 250, 300, np.inf])
WINTER = (11, 12, 1, 2, 3)
CLEAR = 60  # days between a comparison day and the nearest warming
FEWEST = 100  # warmings in a bin before it is drawn
DRAWS = 1000
COLUMN = (850, 700, 600, 500, 400, 300)
G, R_DRY, OMEGA, RADIUS = 9.80665, 287.05, 7.292e-5, 6.371e6


# ------------------------------------------------------------------------------------------------------------- CMIP6 ---
def less_cycle(x: np.ndarray, year: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """Three harmonics of the calendar slot (any calendar) and a linear trend taken off."""
    p = 2 * np.pi * slot / 372
    X = np.column_stack([np.ones(len(p)), *(f(k * p) for k in (1, 2, 3) for f in (np.cos, np.sin)), year + slot / 372])
    X[:, -1] -= X[:, -1].mean()
    k = np.isfinite(x)
    return x - X @ np.linalg.lstsq(X[k], x[k], rcond=None)[0]


def onsets(u: np.ndarray, month: np.ndarray) -> list[int]:
    out: list[int] = []
    for i in np.flatnonzero((u[1:] < 0) & (u[:-1] >= 0) & np.isin(month[1:], WINTER)) + 1:
        if i >= len(u) - 120 or (out and (u[out[-1] : i] >= 0).sum() < 20):
            continue
        spring = i + np.argmax(month[i : i + 220] == 5)
        west = np.convolve(u[i + 1 : spring + 9] > 0, np.ones(10), "valid")
        if (west == 10).any():
            out.append(int(i))
    return out


def one_run(path: Path) -> pd.DataFrame:
    z, p = np.load(path), np.load(path.with_name(path.name.replace("_zg", "_psl")))
    dates = z["dates"]
    year, month, day = np.array([d.split("-") for d in dates], int).T
    slot = 31 * (month - 1) + day - 1
    pressure = pd.Series(p["slp_pcap"].astype(float), p["dates"]).reindex(dates).to_numpy()
    s = {"z100": z["pch100"].astype(float), "z500": z["pch500"].astype(float), "slp": pressure}
    a = pd.DataFrame({k: less_cycle(v, year, slot) for k, v in s.items()})
    first, then = (a.rolling(q - p + 1, min_periods=int(0.8 * (q - p + 1))).mean().shift(-q) for p, q in (FIRST, THEN))
    t = pd.DataFrame({"z100": first.z100, "z500": first.z500, "slp": then.slp})
    on = onsets(z["u10_60n"].astype(float), month)
    t["warming"] = np.isin(np.arange(len(t)), on)
    away = np.ones(len(t), bool)
    for i in on:
        away[max(i - CLEAR, 0) : i + CLEAR + 1] = False
    # days without a warming near, weighted later by how often warmings began in their month
    t["quiet"] = away & np.isin(month, WINTER)
    t["month"], t["run"], t["model"] = month, path.stem, path.stem.split("_")[0]
    return t[t.warming | t.quiet].dropna()


def share(high: np.ndarray, code: np.ndarray, n: int) -> np.ndarray:
    count = np.bincount(code, minlength=n)
    return np.where(count >= FEWEST, 100 * np.bincount(code, high, n) / np.maximum(count, 1), np.nan)


def odds(t: pd.DataFrame) -> dict:
    w = t[t.warming].reset_index(drop=True)
    n = len(EDGES) - 1
    code, high = np.digitize(w.z100, EDGES[1:-1]), (w.slp > 0).to_numpy(float)
    rows = {m: [r.index.to_numpy() for _, r in g.groupby("run")] for m, g in w.groupby("model")}
    names, rng = list(rows), np.random.default_rng(0)
    draws = []
    for _ in range(DRAWS):
        runs = (rows[m] for m in rng.choice(names, len(names)))
        i = np.concatenate([r[k] for r in runs for k in rng.integers(0, len(r), len(r))])
        draws.append(share(high[i], code[i], n))
    low, top = np.nanpercentile(draws, (2.5, 97.5), axis=0)
    third = w.groupby("model").z500.rank(pct=True).to_numpy()
    quiet = t[t.quiet]
    by_month = (quiet.slp > 0).groupby(quiet.month).mean()
    few = lambda v: [None if np.isnan(x) else round(float(x), 1) for x in v]  # noqa: E731
    held = {k: few(share(high[m], code[m], n)) for k, m in (("high500", third > 2 / 3), ("low500", third < 1 / 3))}
    return {
        "warmings": len(w),
        "runs": int(w.run.nunique()),
        "models": int(w.model.nunique()),
        "height": np.round(w.z100.groupby(code).mean()).tolist(),
        "count": np.bincount(code, minlength=n).tolist(),
        "share": few(share(high, code, n)),
        "low": few(low),
        "high": few(top),
        **held,
        "all": round(100 * high.mean(), 1),
        "none": round(100 * float(by_month.reindex(w.month).mean()), 1),
    }


# -------------------------------------------------------------------------------------------------------------- ERA5 ---
def polar(path: Path) -> pd.DataFrame:
    """Daily cap height at 100, 500 and 1000 hPa (m) and the heat flux [v*T*] across 65N over COLUMN (K m/s)."""
    with xr.open_dataset(path) as d:
        z = d.zplev.isel(latitude=np.flatnonzero(d.latitude.values >= 62.9)).load()
    z = z.transpose("time", "level", "latitude", "longitude")
    ring = z.isel(latitude=np.flatnonzero(z.latitude.values <= 67.1)).sel(level=list(COLUMN))
    lat = np.deg2rad(ring.latitude.values.astype(float))[:, None]
    x = ring.values.astype(float)
    wave = np.fft.rfft(x)
    v = np.fft.irfft(1j * np.arange(wave.shape[-1]) * wave, x.shape[-1])
    v *= G / (2 * OMEGA * np.sin(lat) * RADIUS * np.cos(lat))
    p = np.array(COLUMN, float)
    t = np.diff(x, axis=1) * G / (R_DRY * np.log(p[:-1] / p[1:]))[None, :, None, None]
    flux = ((t - t.mean(-1, keepdims=True)) * (v[:, 1:] + v[:, :-1]) / 2).mean((2, 3))
    cap = z.where(z.latitude >= 64.9, drop=True).sel(level=[100, 500, 1000])
    cap = cap.weighted(np.cos(np.deg2rad(cap.latitude))).mean(("latitude", "longitude"))
    out = pd.DataFrame(cap.values, pd.DatetimeIndex(z.time.values).normalize(), ["z100", "z500", "z1000"])
    return out.assign(flux=flux @ (p[:-1] - p[1:]) / (p[0] - p[-1]))


def isolation(a: pd.DataFrame) -> dict:
    mean = lambda k, p, q: a[k].rolling(q - p + 1).mean().shift(-q)  # noqa: E731
    f = pd.DataFrame({"x": mean("z100", *FIRST), "y": mean("z1000", *THEN), "z500": mean("z500", *FIRST)})
    fluxes = {"during": FIRST, "before": (-10, -1), "earlier": (-30, -11)}
    f = f.assign(**{k: mean("flux", *w) for k, w in fluxes.items()})
    f = f[f.index.month.isin(WINTER)].dropna()
    winter = f.index.year + (f.index.month > 6)
    days = [np.flatnonzero(winter == w) for w in np.unique(winter)]
    rng = np.random.default_rng(0)
    pick = [np.concatenate([days[k] for k in rng.integers(0, len(days), len(days))]) for _ in range(DRAWS)]
    out, y = {}, f.y.to_numpy()
    for name, cols in (("as_is", []), ("less_flux", list(fluxes)), ("less_z500", ["z500"])):
        X = np.column_stack([f[cols], np.ones(len(f))])
        x = (f.x - X @ np.linalg.lstsq(X, f.x, rcond=None)[0]).to_numpy()
        r = [np.corrcoef(x[i], y[i])[0, 1] for i in pick]
        out[name] = {
            "r": round(float(np.corrcoef(x, y)[0, 1]), 2),
            "range": np.round(np.percentile(r, (2.5, 97.5)), 2).tolist(),
            "variance_left": round(float(x.var() / f.x.var()), 2),
        }
    return out


def observed(a: pd.DataFrame, on: list[pd.Timestamp]) -> dict:
    mean = lambda k, w: np.array([a[k][d + pd.Timedelta(days=w[0]) : d + pd.Timedelta(days=w[1])].mean() for d in on])  # noqa: E731
    x, y = mean("z100", FIRST), mean("z1000", THEN)
    thirds = np.array_split(np.argsort(x), 3)
    return {
        "warmings": len(on),
        "years": [on[0].year, on[-1].year],
        "thirds": [{"height": round(float(x[i].mean())), "high": int((y[i] > 0).sum()), "of": len(i)} for i in thirds],
    }


def main() -> int:
    runs = sorted(env_dir("DATA_ARCHIVE", "coldspell", "cmip6", "raw").glob("*_zg.npz"))
    files = sorted(env_dir("ERA5_STORE", "wb2_1p5_daily", "zplev").glob("zplev_*.nc"))
    with ProcessPoolExecutor(8) as pool:
        t = pd.concat(pool.map(one_run, runs), ignore_index=True)
        a = anomaly(pd.concat(pool.map(polar, files)).sort_index())
    on = [pd.Timestamp(d) for d in json.loads(RESPONSE.read_text())["onsets"]]
    doc = {"first": FIRST, "then": THEN, "cmip6": odds(t), "era5": observed(a, on), "isolation": isolation(a)}
    OUT.write_text(json.dumps(doc) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
