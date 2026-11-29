#!/usr/bin/env python3
"""What winter temperatures do around a strong mountain-torque day: the reference behind the Mountain torques view's
note (aam_page.py passes it to the page as `surge`).

Offline, from data already held: ERA5's daily mountain torque per range (torque_daily_era5.csv.gz, the 5-degree-box
series the page draws) and ERA5 daily 2 m temperature (the local store's 1.5-degree Northern Hemisphere files).
Nothing is downloaded.

An event is a December-February day whose torque anomaly (from the 1991-2020 seasonal cycle) is beyond 2 standard
deviations of a single day (torque_range_sd.nc, the page's own yardstick), strongest first and at least 10 days apart.
For each range, sign and lag 0-6 days: the mean temperature anomaly of a box downwind of the range (from the mean of
the same calendar day in the 21 years around it, so the warming trend is out), with a two-sided p from 2000 draws of as
many random December-February days, and Benjamini-Hochberg q over every range, sign and lag together.
Output: data/reference/mtn_cold_surge.json.

    python build_mtn_cold_surge.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "lib")]
from aam_page import HIST, REF, harm_eval, harm_fit, in_years
from localdirs import env_dir

OUT = REF / "mtn_cold_surge.json"
BOXES = {  # range -> (name of the box, south, north, west, east in degrees east)
    "ROC": ("the central United States", 30, 45, 255, 275),
    "HIM": ("eastern China", 25, 40, 105, 122),
}
SD_NAMES = {"ROC": "Rockies/W. N.America", "HIM": "Himalaya/Tibet"}
LAGS = tuple(range(7))
WINTER = (12, 1, 2)
APART = 10  # days between events
DRAWS = 2000
RNG = np.random.default_rng(1959)


def box_series(box) -> pd.Series:
    """Daily box-mean 2 m temperature (area weighted), every year the store holds."""
    _, south, north, west, east = box
    parts = []
    for f in sorted(env_dir("ERA5_STORE", "wb2_1p5_daily", "t2m").glob("t2m_????.nc")):
        with xr.open_dataset(f) as ds:
            t = (
                ds["t2m"].sel(latitude=slice(south, north))
                if ds.latitude[0] < ds.latitude[-1]
                else ds["t2m"].sel(latitude=slice(north, south))
            )
            t = t.sel(longitude=slice(west, east)).transpose("time", "latitude", "longitude")
            parts.append(t.weighted(np.cos(np.deg2rad(t.latitude))).mean(["latitude", "longitude"]).to_series())
    s = pd.concat(parts)
    s.index = pd.to_datetime(s.index).normalize()
    return s[~s.index.duplicated()].sort_index()


def local_anomaly(s: pd.Series) -> pd.Series:
    """From the mean of the same calendar day (29 February with 28) in the 21 years centred on each year."""
    key = np.where((s.index.month == 2) & (s.index.day == 29), 228, s.index.month * 100 + s.index.day)
    tab = pd.Series(s.to_numpy(), index=[s.index.year, key]).groupby(level=[0, 1]).mean().unstack()  # [year, day]
    clim = tab.rolling(21, center=True, min_periods=11).mean()
    return pd.Series(
        s.to_numpy() - clim.to_numpy()[tab.index.get_indexer(s.index.year), tab.columns.get_indexer(key)], index=s.index
    )


def events(z: pd.Series, sign: int) -> list:
    out: list = []
    for d in (sign * z[sign * z > 2]).sort_values(ascending=False).index:
        if all(abs((d - x).days) >= APART for x in out):
            out.append(d)
    return sorted(out)


def main() -> int:
    tq = pd.read_csv(HIST, usecols=["date", *[f"mtn5_{c}" for c in BOXES]], parse_dates=["date"]).set_index("date")
    with xr.open_dataset(REF / "torque_range_sd.nc") as ds:
        sd = {c: float(ds["sd"].sel(range=SD_NAMES[c])) for c in BOXES}
    rows, doc = (
        [],
        {"winter": "December-February", "threshold_sd": 2, "apart_days": APART, "lags": list(LAGS), "ranges": {}},
    )
    for c, box in BOXES.items():
        q = tq[f"mtn5_{c}"]
        z = (
            q
            - harm_eval(harm_fit(q.index[in_years(q.index, (1991, 2020))], q[in_years(q.index, (1991, 2020))]), q.index)
        ) / sd[c]
        t = local_anomaly(box_series(box)).dropna()
        z = z[z.index.month.isin(WINTER) & z.index.isin(t.index)]
        pool = t.index[t.index.month.isin(WINTER) & (t.index <= z.index[-1])]
        doc["ranges"][c] = {
            "box": box[0],
            "sd": round(sd[c], 2),
            "years": [int(z.index[0].year), int(z.index[-1].year)],
        }
        for sign, name in ((1, "pos"), (-1, "neg")):
            ev = events(z, sign)
            draws = RNG.choice(pool, size=(DRAWS, len(ev)))
            res = {"n": len(ev), "mean": [], "p": []}
            for lag in LAGS:
                step = pd.Timedelta(days=lag)
                obs = float(t.reindex(pd.DatetimeIndex(ev) + step).mean())
                null = t.reindex(pd.DatetimeIndex(draws.ravel()) + step).to_numpy().reshape(draws.shape)
                null = np.nanmean(null, axis=1)
                p = float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean())
                res["mean"].append(round(obs, 2))
                res["p"].append(max(p, 1 / DRAWS))
                rows.append((c, name, lag))
            doc["ranges"][c][name] = res
    ps = np.array([doc["ranges"][c][s]["p"][lag] for c, s, lag in rows])
    order = np.argsort(ps)
    qv = np.minimum.accumulate((ps[order] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1]
    qs = np.empty_like(ps)
    qs[order] = np.minimum(qv, 1)
    for (c, s, _), qq in zip(rows, qs):
        doc["ranges"][c][s].setdefault("q", []).append(round(float(qq), 4))
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    for c, r in doc["ranges"].items():
        for s in ("pos", "neg"):
            print(
                c,
                s,
                r[s]["n"],
                "events:",
                " ".join(f"{m:+.1f}{'*' if qq < 0.05 else ''}" for m, qq in zip(r[s]["mean"], r[s]["q"])),
            )
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
