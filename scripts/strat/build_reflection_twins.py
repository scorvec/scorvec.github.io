#!/usr/bin/env python3
"""Reference for reflection_past.py: what AIFS-SUBS makes of the reflection events, with the stratosphere's waves and with
them absorbed (the runs of wave_twins_aifs.py).

    python build_reflection_twins.py --runs DIR --pairs pairs.json
        # -> reference/reflection_twins.json, reflection_twins.nc (inputs: ERA5_STORE, the runs)

The pairs whose event is one of reflection_index.json's are used. Each event is paired with a day of another winter that had the same 500 hPa height over Alaska in the week before, within
15 days of the season, and no event near. Days 7-13, two members a date averaged. The runs carry no sea-level pressure:
it is estimated at each point from 500 and 100 hPa height and 2 m temperature by a regression on ERA5's daily anomalies,
fitted on the even winters and checked on the odd ones (`slp_check`). Ranges are 95 %, winters resampled.
The .nc holds the same differences as maps (`observed`, `model`, `absorbed`: the run without the waves above 30 hPa,
`waves`: `model` less `absorbed`, and its two halves, what the waves do after the events and on the matched dates) and what passes the false-discovery rate at 10 % over each map, by a t-test with the
winters as its samples.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import build_reflection_after as BA
import numpy as np
import pandas as pd
import xarray as xr
from localdirs import env_dir
from quantmet.stats import benjamini_hochberg
from scipy.stats import t as student

OUT = BA.BR.HERE / "reference" / "reflection_twins.json"
DAYS = (7, 13)
NEAR = 3  # days between a run's event date and the onset of the event it stands for
LAT, LON = np.arange(21.0, 79.6, 1.5), np.arange(150.0, 309.1, 1.5)
BOXES = {  # name -> field, south, north, west, east
    "alaska": ("z500", 55, 70, 190, 220),
    "hudson": ("z500", 52, 66, 265, 285),
    "west": ("slp", 45, 65, 225, 250),
}
MAPS = ("observed", "model", "absorbed", "waves", "waves_events", "waves_matched")
RNG = np.random.default_rng(11)


def winter(t: pd.Timestamp) -> int:
    return t.year + (t.month > 6)


def inside(v: np.ndarray, a: float, b: float) -> np.ndarray:
    return (v >= a) & (v <= b)


def box(x: np.ndarray, b: tuple) -> np.ndarray:
    s, q = inside(LAT, b[1], b[2]), inside(LON, b[3], b[4])
    return np.average(x[..., s, :][..., q].mean(-1), axis=-1, weights=np.cos(np.deg2rad(LAT[s])))


def ranged(x: np.ndarray, w: np.ndarray) -> list[float]:
    """The mean and its 95 % range, winters resampled."""
    _, i = np.unique(w, return_inverse=True)
    total, count = np.bincount(i, x), np.bincount(i)
    k = RNG.integers(0, len(total), (6000, len(total)))
    lo, hi = np.percentile(total[k].sum(1) / count[k].sum(1), [2.5, 97.5])
    return [round(float(v), 2) for v in (x.mean(), lo, hi)]


def tested(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean of the pairs' maps and its two-sided p; the pairs of one winter count as one sample."""
    groups = np.unique(w)
    m = x.mean(0)
    off = np.stack([(x[w == g] - m).sum(0) for g in groups])
    n = len(groups)
    return m, 2 * student.sf(np.abs(m) / np.sqrt((off**2).sum(0) * n / (n - 1)) * len(x), n - 1)


def maps(diff: dict) -> xr.Dataset:
    """{field: [pairs' maps, one array for each of MAPS]} -> the means and what passes."""
    out = {}
    for k, (parts, ws) in diff.items():
        m, p = (np.stack(v) for v in zip(*(tested(x, w) for x, w in zip(parts, ws, strict=True)), strict=True))
        sig = np.stack([benjamini_hochberg(q.ravel(), 0.10).reshape(q.shape) for q in p])
        print(k, {n: round(float(s.mean()), 3) for n, s in zip(MAPS, sig, strict=True)}, "of the cells significant")
        dims = ("map", "latitude", "longitude")
        out[f"{k}_mean"], out[f"{k}_sig"] = (dims, m.astype("float32")), (dims, sig.astype("int8"))
    return xr.Dataset(out, {"map": list(MAPS), "latitude": LAT, "longitude": LON})


def height100() -> xr.DataArray:
    parts = []
    for f in sorted(env_dir("ERA5_STORE", "wb2_1p5_daily", "zplev").glob("zplev_*.nc")):
        with xr.open_dataset(f) as d:
            x = d[next(iter(d.data_vars))].sel(level=100).transpose("time", "latitude", "longitude")
            x = x.assign_coords(latitude=x.latitude.round(2), longitude=x.longitude.round(2)).sortby("latitude")
            x = x[x.time.dt.month.isin(BA.MONTHS).values].sel(latitude=LAT, longitude=LON)
            parts.append(x.astype("float32").load())
    return xr.concat(parts, "time")


def pressure_from(e: dict, t: pd.DatetimeIndex) -> tuple[np.ndarray, float]:
    """The regression's coefficients (point, predictor), and its correlation with the truth over the west box."""
    use = np.isin(t.month, (12, 1, 2, 3))
    x = np.stack([e[k][use].reshape(use.sum(), -1) for k in ("z500", "z100", "t2m")], -1).astype("float64")
    y = e["slp"][use].reshape(use.sum(), -1).astype("float64")
    even = np.array([winter(d) % 2 == 0 for d in t[use]])
    coef = np.stack([np.linalg.lstsq(x[even][:, i], y[even][:, i], rcond=None)[0] for i in range(y.shape[1])])
    shape = (-1, len(LAT), len(LON))
    made = np.einsum("tij,ij->ti", x[~even], coef).reshape(shape)
    b = BOXES["west"]
    return coef, float(np.corrcoef(box(made, b), box(y[~even].reshape(shape), b))[0, 1])


def member_mean(runs: Path, date: str) -> dict:
    q = [np.load(runs / f"{date}_m{m}.npz") for m in (0, 1)]
    i = np.array([int(np.argmin(np.abs(q[0]["lat"] - v))) for v in LAT])
    j = np.array([int(np.argmin(np.abs(q[0]["lon"] - v))) for v in LON])
    a, b = DAYS
    return {
        k: np.mean([x[k][a : b + 1].astype("float64").mean(0)[i][:, j] for x in q], 0)
        for k in q[0].files
        if k.endswith(("z500", "z100", "t2m"))
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    a = ap.parse_args()
    onsets = [pd.Timestamp(e["onset"]) for e in json.loads(BA.BR.OUT.read_text())["events"]]
    pairs = [
        (p["event"], p["match"])
        for p in json.loads(a.pairs.read_text())
        if min(abs(pd.Timestamp(p["event"]) - d) for d in onsets) <= pd.Timedelta(days=NEAR)
    ]
    w, w_matched = (np.array([winter(pd.Timestamp(p[n])) for p in pairs]) for n in (0, 1))

    era5, t = {}, None
    for k in ("z500", "slp", "t2m", "z100"):
        t, era5[k] = BA.anomalies(height100() if k == "z100" else BA.daily(k))
    coef, r = pressure_from(era5, t)
    at = {d: i for i, d in enumerate(t)}

    def seen(k: str, date: str) -> np.ndarray:
        i = at[pd.Timestamp(date)]
        return era5[k][i + DAYS[0] : i + DAYS[1] + 1].mean(0)

    def fields(date: str) -> dict:
        x = member_mean(a.runs, date)
        for p in ("free_", "a30_"):
            x[p + "slp"] = np.einsum("ijk,ijk->ij", np.stack([x[p + k] for k in ("z500", "z100", "t2m")], -1), coef.reshape(len(LAT), len(LON), 3))  # fmt: skip
        return x

    with ThreadPoolExecutor(4) as pool:  # (reading the runs is nearly all of the time)
        ev, ma = (list(pool.map(fields, [p[n] for p in pairs])) for n in (0, 1))
    rows = {}
    for name, b in BOXES.items():
        k = b[0]
        obs = np.array([box(seen(k, e) - seen(k, m), b) for e, m in pairs])
        free = np.array([box(x["free_" + k] - y["free_" + k], b) for x, y in zip(ev, ma, strict=True)])
        we, wm = (np.array([box(x["a30_" + k], b) for x in s]) for s in (ev, ma))
        rows[name] = {
            "field": k,
            "observed": ranged(obs, w),
            "model": ranged(free, w),
            "absorbed": ranged(free - (we - wm), w),
            "waves_events": ranged(we, w),
            "waves_matched": ranged(wm, w),
            "waves_more": ranged(we - wm, w),
        }
        print(name, rows[name])
    diff = {}
    for k in ("z500", "slp", "t2m"):
        obs = np.stack([seen(k, e) - seen(k, m) for e, m in pairs])
        free, waves = (np.stack([x[q + k] - y[q + k] for x, y in zip(ev, ma, strict=True)]) for q in ("free_", "a30_"))
        halves = [np.stack([x["a30_" + k] for x in s]) for s in (ev, ma)]
        diff[k] = ([obs, free, free - waves, waves, *halves], [w] * 5 + [w_matched])
    maps(diff).to_netcdf(OUT.with_suffix(".nc"), encoding={f"{k}_{v}": {"zlib": True, "complevel": 9} for k in diff for v in ("mean", "sig")})  # fmt: skip
    doc = {"pairs": len(pairs), "winters": len(set(w)), "days": DAYS, "slp_check": round(r, 2), "boxes": rows}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT.name}: r {r:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
