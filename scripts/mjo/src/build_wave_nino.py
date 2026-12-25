#!/usr/bin/env python3
"""The 250 hPa wave pattern El Niño brings, by calendar month: the reference of waf.py's "how much is El Niño" views.

For each calendar month, the ERA5 monthly-mean streamfunction anomaly north of 20 N, less its mean around each latitude
(the waves alone), is regressed on the same month's Niño-3.4 anomaly and the year together, 1970 on, so the warming
trend is not credited to El Niño. The streamfunction is the geostrophic one, g z / f. Kept per month: the pattern per
degree of Niño-3.4, its two-sided p at every point, and the standard deviation of the years about the fit; as
attributes, how well the pattern fitted without a year matches that year's anomaly when Niño-3.4 was at least 1 degree
from normal (the mean pattern correlation over SECTOR and its t over those years); and the same regression of each
region's mean.

    ERA5_STORE=... python src/build_wave_nino.py        # offline; writes data/reference/wave_nino.nc
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
from localdirs import env_dir

sys.path.insert(0, str(Path(__file__).parent))
from waf import NINO, PATTERN, REGIONS, SECTOR, box_mean

YEARS = np.arange(1970, 2027)
BASE = (1991, 2020)
LEVEL = 250
LATS = slice(19.5, 81.0)
STRONG = 1.0  # degrees of Niño-3.4 for a year to count in the held-out check


def months_of(path: Path) -> xr.DataArray:
    """The year's monthly-mean 250 hPa height (m), whole months only."""
    z = xr.open_dataset(path)["zplev"].sel(level=LEVEL)
    z = z.assign_coords({k: np.round(z[k].values.astype(float), 2) for k in ("latitude", "longitude")})  # years differ
    z = z.transpose("time", "latitude", "longitude").sortby("latitude").sel(latitude=LATS).load()
    whole = z.time.dt.days_in_month.groupby(z.time.dt.month).first() == z.time.groupby(z.time.dt.month).count()
    m = z.groupby("time.month").mean("time")
    return m.sel(month=whole.month[whole.values]).expand_dims(year=[int(path.stem[-4:])])


def fit(y: np.ndarray, nino: np.ndarray, year: np.ndarray):
    """Regression of y (year, ...) on Niño-3.4 and the year: slope per degree, its p, sd of the residuals."""
    x = np.c_[np.ones(len(nino)), nino, year - year.mean()]
    flat = y.reshape(len(nino), -1)
    b, *_ = np.linalg.lstsq(x, flat, rcond=None)
    dof = len(nino) - x.shape[1]
    sd = np.sqrt(((flat - x @ b) ** 2).sum(0) / dof)
    t = b[1] / (sd * np.sqrt(np.linalg.inv(x.T @ x)[1, 1]))
    return (v.reshape(y.shape[1:]) for v in (b[1], 2 * stats.t.sf(np.abs(t), dof), sd))


def pattern_r(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    a, b = a - (a * w).sum() / w.sum(), b - (b * w).sum() / w.sum()
    return float((a * b * w).sum() / np.sqrt((a * a * w).sum() * (b * b * w).sum()))


def main() -> int:
    files = [env_dir("ERA5_STORE") / "wb2_1p5_daily" / "zplev" / f"zplev_{y}.nc" for y in YEARS]
    with ProcessPoolExecutor(4) as pool:
        z = xr.concat(list(pool.map(months_of, files)), dim="year", join="outer")
    assert z.sizes["longitude"] == 240, "the years' grids do not match"
    lat, lon = z.latitude.values.astype(float), z.longitude.values.astype(float)
    psi = 9.80665 * z / (2 * 7.292e-5 * np.sin(np.deg2rad(z.latitude))) / 1e6  # 1e6 m2/s
    psi = psi - psi.sel(year=slice(*BASE)).mean("year")
    psi = psi - psi.mean("longitude")  # the waves alone, as in waf.waves
    h = json.loads(NINO.read_text())
    nino = dict(zip(h["months"], h["series"]["nino34"]["anom"], strict=True))
    s, n, w, e = SECTOR
    box = ((lat >= s) & (lat <= n))[:, None] & ((lon >= w) & (lon <= e))
    wt = np.where(box, np.cos(np.deg2rad(lat))[:, None], 0.0)
    out = {k: [] for k in ("slope", "p", "sd")}
    region = {k: [] for k in ("region_slope", "region_p")}
    held, cases = [], []
    for m in range(1, 13):
        y = psi.sel(month=m).dropna("year", how="all")
        yr = y.year.values
        x = np.array([nino[f"{v}-{m:02d}"] for v in yr])
        for k, v in zip(out, fit(y.values, x, yr), strict=True):
            out[k].append(v)
        areas = np.stack([box_mean(y.values, lat, lon, b) for b in REGIONS.values()], axis=1)
        for k, v in zip(region, fit(areas, x, yr), strict=False):
            region[k].append(v)
        r = []
        for i in np.flatnonzero(np.abs(x) >= STRONG):
            j = np.arange(len(yr)) != i
            b, *_ = fit(y.values[j], x[j], yr[j])
            r.append(pattern_r(y.values[i], b * x[i], wt))
        t = np.mean(r) / (np.std(r, ddof=1) / np.sqrt(len(r)))
        held.append((np.mean(r), t))
        cases.append(len(r))
        print(f"  {m:2d}: {len(yr)} years, held-out r {np.mean(r):.2f} (n={len(r)}, t={t:.1f})", flush=True)
    dims = ("month", "lat", "lon")
    ds = xr.Dataset(
        {k: (dims, np.stack(v).astype("float32")) for k, v in out.items()}
        | {k: (("month", "region"), np.stack(v).astype("float32")) for k, v in region.items()},
        coords={"month": np.arange(1, 13), "lat": lat, "lon": lon, "region": list(REGIONS)},
        attrs={
            "note": "250 hPa streamfunction (g z / f, 1e6 m2/s) per degree of the month's Nino-3.4 anomaly, trend out",
            "source": "ERA5 1970-2026; Nino-3.4 from ERSSTv6 (nino_history.json)",
            "heldout_r": [r for r, _ in held],
            "heldout_t": [t for _, t in held],
            "heldout_n": cases,
        },
    )
    ds.to_netcdf(PATTERN, encoding={k: {"zlib": True, "complevel": 5, "dtype": "float32"} for k in out})
    print(f"wrote {PATTERN.name}: {PATTERN.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
