#!/usr/bin/env python3
"""CPC's daily mean temperature from the 00 UTC temperature AIFS-SUBS gives: the fit behind its degree-day forecast.

    python degdays_fit.py --work DIR --out aifssubs_degdays_fit.npz

CPC's degree days are computed per climate division from the mean of the day's maximum and minimum (base 65 F), weighted
to states by the 2010 Census population of the divisions, and from states to the nation by population (PWCDD) or by the
homes that heat with utility gas (GWHDD, 2010 American Community Survey). `national` does the same and returns CPC's
published national values to the rounding. A division's daily mean comes back from its two degree days: 65 - HDD + CDD.

The model gives one state a day, at 00 UTC, which is evening in the East and afternoon in the West. So for every
division the CPC mean of day D is regressed on the 00 UTC 2 m temperature that opens D and the one that closes it (the
following 00 UTC, inside D's local afternoon or evening), with the season as a first harmonic of each term. The
temperature is ERA5's on the model fields' 1.5 deg grid, put there as reduce.py puts the model's, at the grid cell that
follows the division's temperature best. Fitted over FIRST-LAST, the days the winter hindcast reaches; scored on winters
left out of the fit.
"""

from __future__ import annotations

import argparse
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
CPC = "https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data"
WINTERS = range(1991, 2026)  # the winter of December of the year
FIRST, LAST = "12-15", "04-20"


def cpc(path, skip=3):
    from run import get

    return pd.read_csv(io.BytesIO(get(f"{CPC}/{path}")), sep="|", skiprows=skip, index_col=0)


def weights():
    """National weights of the 344 divisions: {gwhdd, pwcdd} (each sums to one), indexed by division number."""
    people = cpc("populations/Census/2010/Populations.txt", 0).iloc[:, 0]
    regions = cpc("regions/ClimateDivisions.txt", 4).reset_index().set_index("Region ID")
    state = regions["ST"].loc[people.index]
    share = people / people.groupby(state).transform("sum")
    out = {}
    for name, table in (("gwhdd", "UtilityGas"), ("pwcdd", "Population")):
        w = cpc(f"populations/ACS/2010/{table}.txt", 0).iloc[:, 0]
        out[name] = share * w.loc[state.to_numpy()].to_numpy() / w.sum()
    return pd.DataFrame(out)


def national(t, w, sd=None):
    """CPC's national GWHDD and PWCDD from division temperatures (..., division), F. With sd, the fit's residual spread
    per division, the expected degree days: a mean near 65 F still holds days on either side of it, which the degree
    day of the mean would leave out."""
    below = 65.0 - t
    if sd is None:
        heat, cool = np.maximum(below, 0), np.maximum(-below, 0)
    else:
        z = below / sd
        density = sd * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
        heat = below * ndtr(z) + density
        cool = heat - below
    return heat @ np.asarray(w["gwhdd"]), cool @ np.asarray(w["pwcdd"])


def divisions(years, index):
    """Daily mean temperature of every division, F: (day, division)."""
    out = []
    for y in years:
        h, c = (cpc(f"{y}/ClimateDivisions.{k}.txt").loc[index] for k in ("Heating", "Cooling"))
        t = (65.0 - h + c).where((h >= 0) & (c >= 0)).T
        t.index = pd.to_datetime(t.index)
        out.append(t)
    return pd.concat(out).sort_index()


def era5_00z(days, path):
    """ERA5 2 m temperature at 00 UTC on US_BOX of the 1.5 deg grid, F: (day, lat, lon)."""
    if path.exists():
        return np.load(path)["t"]
    import gefs_daily as GD
    from reduce import US_BOX
    from run import ERA5_SFC, era5_chunk

    def one(day):
        hour = int((day - pd.Timestamp("1900-01-01")) / pd.Timedelta(hours=1))
        x = era5_chunk(f"{ERA5_SFC['2t']}/{hour}.0.0", "<f4").reshape(721, 1440)
        return GD.box(GD.to_half(x).astype("float64"), 3)[US_BOX]

    with ThreadPoolExecutor(12) as pool:
        t = np.stack(list(pool.map(one, days)))
    t = ((t - 273.15) * 1.8 + 32.0).astype("float32")
    np.savez(path, t=t)
    return t


def design(t0, t1, days):
    """The regression's terms for a division: a season-dependent constant and slopes on the opening and closing 00 UTC."""
    a = 2 * np.pi * np.asarray(pd.DatetimeIndex(days).dayofyear, float) / 365.25
    season = np.stack([np.ones_like(a), np.cos(a), np.sin(a)], -1)
    shape = t0.shape[: t0.ndim - 1] + season.shape
    s = np.broadcast_to(season, shape)
    return np.concatenate([s, s * t0[..., None], s * t1[..., None]], -1)


def solve(x0, x1, y, days):
    """Coefficients of every division: (division, term)."""
    return np.stack(
        [np.linalg.lstsq(design(x0[:, j], x1[:, j], days), y[:, j], rcond=None)[0] for j in range(y.shape[1])]
    )


def apply(coef, x0, x1, days):
    """Division daily means, F, from the 00 UTC temperatures opening and closing each day: (..., day, division)."""
    return np.stack([design(x0[..., j], x1[..., j], days) @ coef[j] for j in range(len(coef))], -1)


def main(a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    w = weights()
    spans = [pd.date_range(f"{y}-{FIRST}", f"{y + 1}-{LAST}") for y in WINTERS]
    days = pd.DatetimeIndex(np.concatenate(spans))
    winter = np.repeat(list(WINTERS), [len(s) for s in spans])
    every = days.union(days + pd.Timedelta(days=1))
    grid = era5_00z(every, work / "era5_00z.npz").reshape(len(every), -1)
    t = divisions(range(WINTERS[0], WINTERS[-1] + 2), w.index).reindex(days)
    ok = t.notna().all(axis=1).to_numpy()
    print(f"{ok.sum()} of {len(days)} days, {len(set(winter[ok]))} winters")
    days, winter, y = days[ok], winter[ok], t.to_numpy()[ok]
    x0, x1 = grid[every.get_indexer(days)], grid[every.get_indexer(days + pd.Timedelta(days=1))]
    z = lambda v: (v - v.mean(0)) / v.std(0)  # noqa: E731
    r = z(y).T @ z((x0 + x1) / 2) / len(y)
    cell = r.argmax(1)
    print(f"correlation at the chosen cells: median {np.median(r.max(1)):.3f}, lowest {r.max(1).min():.3f}")
    x0, x1 = x0[:, cell], x1[:, cell]
    left_out, sd = np.empty_like(y), np.empty_like(y)
    for one in sorted(set(winter)):
        m = winter == one
        c = solve(x0[~m], x1[~m], y[~m], days[~m])
        left_out[m] = apply(c, x0[m], x1[m], days[m])
        sd[m] = (y[~m] - apply(c, x0[~m], x1[~m], days[~m])).std(0)
    truth, plain, mean, fitted = (
        national(y, w),
        national((x0 + x1) / 2, w),
        national(left_out, w),
        national(left_out, w, sd),
    )
    for k, name in enumerate(("GWHDD", "PWCDD")):
        for label, v in (
            ("00 UTC as it is", plain),
            ("fitted mean, left out", mean),
            ("with its spread, left out", fitted),
        ):
            e = v[k] - truth[k]
            rows = [
                f"{mon}: {e[days.month == m].mean():+.2f}/{np.abs(e[days.month == m]).mean():.2f}"
                for m, mon in ((12, "Dec"), (1, "Jan"), (2, "Feb"), (3, "Mar"), (4, "Apr"))
            ]
            weekly = pd.Series(e).groupby([winter, np.arange(len(e)) // 7]).mean()
            print(
                f"{name} {label:24s} mean error {e.mean():+.2f}, MAE {np.abs(e).mean():.2f}, weekly MAE {weekly.abs().mean():.2f} (mean {truth[k].mean():.1f})  "
                + "  ".join(rows)
            )
    coef = solve(x0, x1, y, days)
    np.savez_compressed(
        a.out,
        coef=coef,
        sd=(y - apply(coef, x0, x1, days)).std(0),
        cell=cell,
        division=w.index.to_numpy(),
        gwhdd=w["gwhdd"],
        pwcdd=w["pwcdd"],
        winters=np.array(sorted(set(winter))),
        days=days.strftime("%Y%m%d").to_numpy().astype("U8"),
        national=np.stack(truth, 1),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True, help="where the ERA5 temperatures are kept")
    p.add_argument("--out", required=True)
    main(p.parse_args())
