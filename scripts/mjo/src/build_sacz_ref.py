#!/usr/bin/env python3
"""The reference of the SACZ outlook (scripts/lib/sacz.py): the ingredients' normals and weights, and how well they do.

ERA5's 00 UTC wind at 850 and 200 hPa from WeatherBench2 (1.5 deg) and NOAA's daily OLR record (1 deg, NOAA S3), both
1991-2020, November to March:
  events    spells of SACZ days in the OLR (sacz.py's definition)
  weights   a logistic regression of the SACZ days on the four ingredients, all seasons
  skill     the same with each season scored by a fit that has not seen it: AUC, Brier skill against the season's mean
            rate, and the forecast and observed shares by fifth of the forecasts
  mjo       SACZ days 0-25 days after each phase of an MJO of amplitude 1 or more, relative to all days, with 95 %
            intervals from resampled seasons

    python src/build_sacz_ref.py --work DIR -> data/reference/sacz_ref.json (sacz-ref.yml)
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lib"))
import sacz

WB2 = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
OLR = "https://noaa-cdr-outgoing-longwave-radiation-daily-pds.s3.amazonaws.com"
YEARS = range(1991, 2021)
CLOUD, SHARE, SPELL = 220.0, 0.55, 4  # W/m2, of the band, days
LAGS, DRAWS = (0, 5, 10, 15, 20, 25), 2000


def era5() -> tuple[pd.DatetimeIndex, np.ndarray]:
    """(times, ingredients) of every 00 UTC state."""
    ds = xr.open_zarr(WB2, storage_options={"token": "anon"})
    ds = ds.isel(time=np.flatnonzero(ds.time.dt.hour.values == 0)).sortby("latitude", ascending=False)

    def field(name, level, year):
        d = ds[name].sel(level=level, time=str(year)).transpose("time", "latitude", "longitude")
        return d.compute()

    wanted = (("u_component_of_wind", 850), ("v_component_of_wind", 850), ("u_component_of_wind", 200))
    times, out = [], []
    for y in YEARS:
        with ThreadPoolExecutor(3) as ex:
            u8, v8, u2 = (f.result() for f in [ex.submit(field, *w, y) for w in wanted])
        if not np.allclose(u8.latitude, sacz.LAT) or not np.allclose(u8.longitude, sacz.LON):
            raise SystemExit("WeatherBench2's grid is not sacz.LAT x LON")
        out.append(sacz.ingredients(u8.values, v8.values, u2.values))
        times.append(u8.time.values)
        print(f"  ERA5 {y}: {len(times[-1])} days", flush=True)
    return pd.DatetimeIndex(np.concatenate(times)), np.concatenate(out)


def cloud(work: Path) -> pd.Series:
    """The share of the band under deep cloud, by day."""
    listing = urllib.request.urlopen(f"{OLR}/?list-type=2&prefix=data/", timeout=60).read().decode()
    parts = []
    for y in YEARS:
        key = next(k.split("</Key>")[0] for k in listing.split("<Key>")[1:] if f"_s{y}0101_" in k)
        p = work / Path(key).name
        if not p.exists():
            urllib.request.urlretrieve(f"{OLR}/{key}", p)
        with xr.open_dataset(p) as d:
            o = d["olr"].load()
        where = sacz.band(o.lat.values, o.lon.values)
        w = np.cos(np.deg2rad(o.lat.values))[:, None] * where
        parts.append(
            pd.Series(((o.values <= CLOUD) * w).sum((1, 2)) / w.sum(), pd.DatetimeIndex(o.time.values).floor("D"))
        )
    return pd.concat(parts)


def sacz_days(share: pd.Series, season: np.ndarray) -> np.ndarray:
    flag = ((share >= SHARE) & season).to_numpy()
    edge = np.diff(np.r_[0, flag.astype(int), 0])
    out = np.zeros(len(flag), bool)
    for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
        if b - a >= SPELL:
            out[a:b] = True
    return out


def fit(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logistic weights (constant first) by Newton's method, a unit ridge on the ingredients."""
    X, b = np.c_[np.ones(len(z)), z], np.zeros(z.shape[1] + 1)
    ridge = np.diag([0.0] + [1.0] * z.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + ridge, X.T @ (y - p) - ridge @ b)
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def auc(p: np.ndarray, y: np.ndarray) -> float:
    r, n = pd.Series(p).rank().to_numpy(), int(y.sum())
    return float((r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def mjo(days: pd.Series, year: np.ndarray, season: np.ndarray) -> dict:
    with xr.open_dataset(sacz.REF.parent / "rmm_era5.nc") as d:
        r = d[["rmm1", "rmm2"]].to_dataframe().reindex(days.index)
    angle = np.degrees(np.arctan2(r.rmm2, r.rmm1)).to_numpy()
    phase = np.where(np.isfinite(angle), np.floor((np.nan_to_num(angle) + 180) / 45) % 8 + 1, 0)
    phase[~(np.hypot(r.rmm1, r.rmm2) >= 1).to_numpy()] = 0
    rng, seasons = np.random.default_rng(1), np.unique(year[season])
    rows = {s: np.flatnonzero((year == s) & season) for s in seasons}
    draws = [np.concatenate([rows[s] for s in rng.choice(seasons, len(seasons))]) for _ in range(DRAWS)]
    out = {}
    for lag in LAGS:
        y = days.shift(-lag).to_numpy(float)
        for ph in range(1, 9):
            hit = phase == ph
            boot = [np.nanmean(y[i][hit[i]]) / np.nanmean(y[i]) for i in draws]
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            v = np.nanmean(y[hit & season]) / np.nanmean(y[season])
            out[f"{lag}|{ph}"] = [round(float(v), 2), round(float(lo), 2), round(float(hi), 2)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    times, x = era5()
    share = cloud(a.work).reindex(times)
    season = times.month.isin(sacz.MONTHS)
    year = np.where(times.month >= 7, times.year, times.year - 1)
    normal = np.linalg.lstsq(sacz.harmonics(times), x, rcond=None)[0].T
    gone = x - sacz.harmonics(times) @ normal.T
    sd = gone[season].std(0)
    z = sacz.three_day(gone / sd)
    y = sacz_days(share, season)
    held = np.full(len(times), np.nan)
    for s in np.unique(year[season]):
        te = season & (year == s)
        held[te] = sacz.chance(z[te], fit(z[season & ~te], y[season & ~te].astype(float)))
    p, o = held[season], y[season]
    edges = np.quantile(p, np.linspace(0, 1, 6))
    group = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 4)
    doy = pd.Series(y.astype(float), times).groupby(times.dayofyear).mean().reindex(range(1, 367)).to_numpy()
    wide = pd.Series(np.tile(doy, 3)).rolling(31, center=True).mean().to_numpy()[366:732]
    runs = int((np.diff(np.r_[0, y.astype(int)]) == 1).sum())
    ref = {
        "names": sacz.NAMES,
        "years": [YEARS[0], YEARS[-1]],
        "normal": normal.tolist(),
        "sd": sd.tolist(),
        "weights": fit(z[season], o.astype(float)).tolist(),
        "climate": np.round(wide, 4).tolist(),
        "events": runs,
        "rate": round(float(o.mean()), 4),
        "auc": round(auc(p, o), 3),
        "auc_each": {n: round(auc(z[season][:, i], o), 3) for i, n in enumerate(sacz.NAMES)},
        "brier_skill": round(float(1 - ((p - o) ** 2).mean() / ((o.mean() - o) ** 2).mean()), 3),
        "reliability": [
            [round(float(p[group == k].mean()), 3), round(float(o[group == k].mean()), 3)] for k in range(5)
        ],
        "mjo": mjo(pd.Series(y.astype(float), times), year, season),
    }
    sacz.REF.write_text(json.dumps(ref, separators=(",", ":")))
    print(json.dumps({k: v for k, v in ref.items() if k not in ("normal", "climate")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
