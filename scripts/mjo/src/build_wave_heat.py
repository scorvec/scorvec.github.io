#!/usr/bin/env python3
"""The wave train that follows tropical heating: the reference of waf.py's "what the tropics drive" view.

Where tropical rain heats the column, air spreads out aloft: the source is the anomaly of the 200 hPa divergence within
waf.HEAT_LAT of the equator, from the velocity potential's degrees <= 42 as walker_chi.py keeps it. Its mean over the DAYS days before
a five-day window is regressed, through its NPC leading patterns with a ridge, on the window's 250 hPa wave pattern:
the streamfunction anomaly less its mean around each latitude. ERA5 1991-2020, windows from November to March, the
seasonal cycle and the linear trend removed from both. The source ends before the window begins, so waves of the window
cannot have made it.

Kept: the regression from source to pattern; per point the two-sided p that the prediction and the pattern go together
in winters left out of the fit (a t-test of the winters' mean products); and the held-out pattern correlation over
waf.SECTOR, by month and by the strength of the predicted wave, with its largest value for another winter's source.

    ERA5_STORE=... python src/build_wave_heat.py        # offline; writes data/reference/wave_heat.nc
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
sys.path.insert(0, str(Path(__file__).parent))
import walker_chi as wc
from localdirs import env_dir
from waf import HEAT, SECTOR, heat_source, streamfunction_psi, waves

YEARS = range(1991, 2021)
WINDOW, DAYS = 5, 10
START, WINDOWS = 304, 30  # the first window begins on 1 November; 30 of five days end on 30 March
NPC, RIDGE = 60, 0.18  # the ridge at which the held-out predictions have the right size (slope 1)
FOLD = 5  # winters left out at a time
STEP = 3  # every third point of waf.LMAX's DH2 grid: 4.2 degrees
TERCILES = (1 / 3, 2 / 3)


def daily(folder: str, name: str, year: int) -> xr.DataArray:
    ds = xr.open_dataset(env_dir("ERA5_STORE") / folder / name / f"{name}_{year}.nc")
    da = ds[next(iter(ds))].transpose("time", "latitude", "longitude").sortby("latitude")
    return da.sel(time=~((da.time.dt.month == 2) & (da.time.dt.day == 29)))


def mirrored(da: xr.DataArray, sign: int) -> xr.DataArray:
    """The northern half with its mirror image south of the equator: the inversion needs a whole sphere, and north of
    20 N it returns the pattern of the full one (r = 0.99 at 200 hPa, where the store has the globe)."""
    south = da.isel(latitude=slice(None, 0, -1)) * sign
    return xr.concat([south.assign_coords(latitude=-south.latitude.values), da], "latitude")


def one_year(year: int):
    """(source, pattern) of every common-year day."""
    u2, v2 = (daily("wb2_1p5_daily_global", v, year) for v in ("u200", "v200"))
    u, v = (
        mirrored(daily("wb2_1p5_daily", n, year).sel(latitude=slice(0, 90)), s) for n, s in (("u250", 1), ("v250", -1))
    )
    src, psi = [], []
    for d in range(365):
        chi, clat, clon = wc.chi_strip(u2[d], v2[d])
        src.append(heat_source(chi, clat, clon)[0])
        f, lat, lon = streamfunction_psi(u[d], v[d])
        n = lat >= 20
        psi.append((waves(f)[n][::STEP, :-1][:, ::STEP] / 1e6).astype("float32"))
    _, slat, slon = heat_source(chi, clat, clon)
    return np.array(src, "float32"), np.array(psi), (slat, slon, lat[n][::STEP], lon[:-1][::STEP])


def anomalies(x: np.ndarray):
    """x (year, day, ...) less its trend and three annual harmonics; the harmonics' coefficients about 1991-2020."""
    ny, nd = x.shape[:2]
    w = 2 * np.pi * (np.arange(nd) + 0.5) / nd
    basis = np.stack([np.ones(nd)] + [f(k * w) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)
    flat = x.reshape(ny, nd, -1).astype("float64")
    coef = np.linalg.lstsq(basis, flat.mean(0), rcond=None)[0]
    a = flat - basis @ coef
    t = np.arange(ny) - (ny - 1) / 2
    a -= t[:, None, None] * np.tensordot(t, a.mean(1), (0, 0)) / (t @ t)
    return a.reshape(x.shape), coef.reshape(-1, *x.shape[2:])


def fit(x: np.ndarray, y: np.ndarray):
    """(axes (p, mode), pattern (mode, q)): the prediction from a source x is x @ axes @ pattern."""
    e, v = np.linalg.eigh(x @ x.T)
    e, v = e[::-1][:NPC], v[:, ::-1][:, :NPC]
    axes = (x.T @ v) / np.sqrt(e)
    pc = x @ axes
    return axes, np.linalg.solve(pc.T @ pc + RIDGE * e[0] * np.eye(NPC), pc.T @ y)


def main() -> int:
    with ProcessPoolExecutor(9) as ex:
        got = list(ex.map(one_year, YEARS))
    slat, slon, lat, lon = got[0][2]
    src, clim = anomalies(np.stack([g[0] for g in got]))
    psi, _ = anomalies(np.stack([g[1] for g in got]))
    weight = np.sqrt(np.cos(np.deg2rad(slat)))[:, None]
    s, y = (a.reshape(-1, *a.shape[2:]) for a in (src * weight, psi))
    first = np.array([[k * 365 + START + WINDOW * j for j in range(WINDOWS)] for k in range(len(YEARS) - 1)])
    mean = lambda a, begin, n: np.stack([a[begin + i] for i in range(n)]).mean(0)  # noqa: E731
    x, y = mean(s, first - DAYS, DAYS), mean(y, first, WINDOW)
    nw = len(first)
    x = x.reshape(nw, WINDOWS, -1)
    flat = y.reshape(nw, WINDOWS, -1)
    out = np.zeros_like(flat)
    for a in range(0, nw, FOLD):
        test = np.arange(a, min(a + FOLD, nw))
        train = np.setdiff1d(np.arange(nw), test)
        axes, pattern = fit(x[train].reshape(-1, x.shape[-1]), flat[train].reshape(-1, flat.shape[-1]))
        out[test] = x[test] @ axes @ pattern
    held = out.reshape(y.shape)

    i, j = (lat >= SECTOR[0]) & (lat <= SECTOR[1]), (lon >= SECTOR[2]) & (lon <= SECTOR[3])
    c = np.cos(np.deg2rad(lat[i]))[:, None] * np.ones(j.sum())
    cut = lambda f: f[..., i, :][..., j]  # noqa: E731
    obs, prd = cut(y), cut(held)
    less = lambda f: f - (f * c).sum((-2, -1), keepdims=True) / c.sum()  # noqa: E731

    def match(a, b):
        a, b = less(a), less(b)
        return (a * b * c).sum((-2, -1)) / np.sqrt((a * a * c).sum((-2, -1)) * (b * b * c).sum((-2, -1)))

    r = match(obs, prd)
    size = np.sqrt((less(prd) ** 2 * c).sum((-2, -1)) / c.sum())
    chance = max(match(obs, np.roll(prd, k, 0)).mean() for k in range(1, nw))
    slope = (obs * prd * c).sum() / (prd * prd * c).sum()
    explained = 1 - ((obs - prd) ** 2 * c).sum() / (obs**2 * c).sum()
    edges = np.quantile(size, TERCILES)
    third = [float(r[(size >= a) & (size < b)].mean()) for a, b in zip((0, *edges), (*edges, np.inf), strict=True)]
    middle = pd.Timestamp("2001-11-01") + pd.to_timedelta(WINDOW * np.arange(WINDOWS) + WINDOW // 2, unit="D")
    months = {int(m): float(r[:, middle.month == m].mean()) for m in (11, 12, 1, 2, 3)}
    by_month = {m: stats.ttest_1samp(r[:, middle.month == m].mean(1), 0).statistic for m in months}
    prod = (y * held).mean(1)
    p = stats.ttest_1samp(prod, 0, axis=0)
    p = np.where(p.statistic > 0, p.pvalue, 1.0)
    print(
        f"held-out r {r.mean():.3f}, {(r.mean(1) > 0).sum()} of {nw} winters above 0; another winter's source at most {chance:.3f}"
    )
    print(
        f"slope {slope:.2f}, explained {explained:.3f}; by strength {np.round(third, 3)} (edges {np.round(edges, 2)})"
    )
    print("by month", {m: (round(v, 3), round(by_month[m], 1)) for m, v in months.items()})

    axes, pattern = fit(x.reshape(-1, x.shape[-1]), flat.reshape(-1, flat.shape[-1]))
    axes = axes.T.reshape(NPC, slat.size, slon.size) * weight
    ds = xr.Dataset(
        {
            "axes": (("mode", "slat", "slon"), axes.astype("float32")),
            "pattern": (("mode", "lat", "lon"), pattern.reshape(NPC, lat.size, lon.size).astype("float32")),
            "normal": (("term", "slat", "slon"), clim.astype("float32")),
            "sd": (("slat", "slon"), x.reshape(-1, slat.size, slon.size).std(0).astype("float32") / weight.astype("float32")),
            "p": (("lat", "lon"), p.astype("float32")),
        },
        coords={"slat": slat, "slon": slon, "lat": lat, "lon": lon},
        attrs={
            "r": float(r.mean()), "r_thirds": third, "size_edges": edges.tolist(), "chance": float(chance),
            "explained": float(explained), "months": list(months), "r_month": list(months.values()), "days": DAYS,
        },
    )  # fmt: skip
    enc = {v: {"zlib": True, "complevel": 9} for v in ds.data_vars}
    ds.to_netcdf(HEAT, encoding=enc)
    print(f"wrote {HEAT.name}, {HEAT.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
