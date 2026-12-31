#!/usr/bin/env python3
"""Observed impact fields for the MJO composites, on the same grids as cmip6_mjo_extract.py (offline, once). The index
is the observed RMM (rmm_era5.py, data/reference/rmm_era5.nc), read by mjo_impacts.py itself.

t2m    ERA5 2 m temperature, wb2_1p5_daily_global (1959-2026; dimension order differs by year, so
       transposed by name), 1979-2024 -> na / sa grids                                      -> obs/era5_t2m.npz
z500   ERA5 500 hPa height, wb2_1p5_daily (NH, metres), 1979-2024 -> nh grid                  -> obs/era5_z500.npz
slp    ERA5 mean sea-level pressure, wb2_1p5_daily (NH, hPa), 1979-2024 -> nh grid            -> obs/era5_slp.npz
u250   ERA5 250 hPa zonal wind, wb2_1p5_daily (NH), 1979-2023 -> nh grid                      -> obs/era5_u250.npz
u850   ERA5 850 hPa zonal wind, wb2_1p5_daily_global, 1991-2020 (what the store holds) -> band -> obs/era5_u850.npz
chi    ERA5 200 hPa velocity potential from wb2_1p5_daily_global u200/v200, 1991-2020, inverted
       as the CMIP6 250 hPa one is (cmip6_mjo_extract.chi_glq) -> trop grid, 1e6 m2 s-1          -> obs/era5_chi.npz
gpcp   GPCP 1DD v1.3 daily precipitation (NOAA NCEI CDR, 1 deg), 1997-2024 -> band / na / sa  -> obs/gpcp.npz
       (from NCEI, which serves GPCP one file per day.)

  python mjo_obs_prepare.py t2m z500 slp u250 u850 chi gpcp
"""

from __future__ import annotations

import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmip6_mjo_extract import GRIDS, _interp, chi_glq, glq_grid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
from localdirs import env_dir

OBS = env_dir("DATA_ARCHIVE", "cmip6_mjo", "obs")
STORE = env_dir("ERA5_STORE")
UA = {"User-Agent": "scorvec.com data pipeline (+https://scorvec.com)"}
Y0, Y1 = 1979, 2024


def _era5(var, sub, grids, conv=None, keep_glq=None):
    """Every year of the store's daily `var` within Y0-Y1 (some hold fewer years) on `grids`."""
    outs = {g: [] for g in grids} | ({"glq": []} if keep_glq else {})  # glq: float32 on the given (lat, lon)
    dates = []
    for y in range(Y0, Y1 + 1):
        f = STORE / sub / var / f"{var}_{y}.nc"
        if not f.exists():
            continue
        ds = xr.open_dataset(f)
        a = ds[next(iter(ds.data_vars))].transpose("time", "latitude", "longitude")
        lat = a.latitude.values.astype(float)
        lon = a.longitude.values.astype(float) % 360
        so = np.argsort(lon)
        v = a.values.astype(np.float32)[:, :, so]
        if conv:
            v = conv(v)
        for g in grids:
            glat, glon = GRIDS[g]
            outs[g].append(_interp(v, lat, lon[so], glat, glon).astype(np.float16))
        if keep_glq:
            outs["glq"].append(_interp(v, lat, lon[so], *keep_glq))
        dates += [pd.Timestamp(t).strftime("%Y-%m-%d") for t in a.time.values]
        ds.close()
    return np.array(dates), {g: np.concatenate(v) for g, v in outs.items()}


def t2m():
    d, o = _era5("t2m", "wb2_1p5_daily_global", ["na", "sa"])
    m = float(np.nanmean(o["na"][:365].astype(float)))
    assert 250 < m < 300, f"t2m units? mean {m}"
    np.savez_compressed(OBS / "era5_t2m.npz", dates=d, tas_na=o["na"], tas_sa=o["sa"])
    print(f"ERA5 t2m: {len(d)} days, NA mean {m:.1f} K")


def z500():
    d, o = _era5("z500", "wb2_1p5_daily", ["nh"])
    m = float(np.nanmean(o["nh"][:365].astype(float)))
    assert 5000 < m < 6000, f"z500 units? mean {m} (expected metres)"
    np.savez_compressed(OBS / "era5_z500.npz", dates=d, z500_nh=o["nh"])
    print(f"ERA5 z500: {len(d)} days, NH mean {m:.0f} m")


def slp():
    d, o = _era5("slp", "wb2_1p5_daily", ["nh"])
    m = float(np.nanmean(o["nh"][:365].astype(float)))
    assert 950 < m < 1050, f"slp units? mean {m} (expected hPa)"
    np.savez_compressed(OBS / "era5_slp.npz", dates=d, psl_nh=o["nh"])
    print(f"ERA5 slp: {len(d)} days, NH mean {m:.1f} hPa")


def u250():
    d, o = _era5("u250", "wb2_1p5_daily", ["nh"])
    np.savez_compressed(OBS / "era5_u250.npz", dates=d, u250_nh=o["nh"])
    print(f"ERA5 u250: {d[0]}..{d[-1]}, NH mean {np.nanmean(o['nh'][:365].astype(float)):.1f} m/s")


def u850():
    d, o = _era5("u850", "wb2_1p5_daily_global", ["band"])
    np.savez_compressed(OBS / "era5_u850.npz", dates=d, u850_band=o["band"])
    print(f"ERA5 u850: {d[0]}..{d[-1]}, tropical mean {np.nanmean(o['band'][:365].astype(float)):.1f} m/s")


def chi():
    glat, glon = glq_grid()
    tl, tn = GRIDS["trop"]
    d, u = _era5("u200", "wb2_1p5_daily_global", [], keep_glq=(glat, glon))
    d2, v = _era5("v200", "wb2_1p5_daily_global", [], keep_glq=(glat, glon))
    assert (d == d2).all(), "u200 and v200 days differ"
    c = chi_glq(u["glq"], v["glq"], glat, glon) / 1e6
    np.savez_compressed(OBS / "era5_chi.npz", dates=d, chi_trop=_interp(c, glat, glon, tl, tn).astype(np.float16))
    print(f"ERA5 chi200: {d[0]}..{d[-1]}, range {np.nanmin(c):.1f}..{np.nanmax(c):.1f} 1e6 m2/s")


def gpcp(y0=1997, y1=2024):
    base = "https://www.ncei.noaa.gov/data/global-precipitation-climatology-project-gpcp-daily/access"
    cache = OBS / "gpcp_raw"
    cache.mkdir(parents=True, exist_ok=True)
    names = []
    for y in range(y0, y1 + 1):
        idx = urllib.request.urlopen(urllib.request.Request(f"{base}/{y}/", headers=UA), timeout=120).read().decode()
        names += [(y, n) for n in sorted(set(re.findall(r"gpcp_v01r03_daily_d\d{8}_c\d{8}\.nc", idx)))]
    print(f"GPCP: {len(names)} daily files listed", flush=True)

    def one(yn):
        y, n = yn
        f = cache / n
        if f.exists() and f.stat().st_size > 100_000:
            return f
        for k in range(4):
            try:
                data = urllib.request.urlopen(urllib.request.Request(f"{base}/{y}/{n}", headers=UA), timeout=120).read()
                if data[:4] not in (b"CDF\x01", b"CDF\x02", b"\x89HDF"):
                    raise ValueError("not netCDF")
                f.write_bytes(data)
                return f
            except Exception:  # noqa: BLE001
                time.sleep(5 * (k + 1))
        return None

    with ThreadPoolExecutor(4) as ex:
        files = [f for f in ex.map(one, names) if f is not None]
    outs = {g: [] for g in ("band", "na", "sa")}
    dates = []
    for f in sorted(files):
        ds = xr.open_dataset(f)
        p = ds["precip"].isel(time=0).values.astype(np.float32)
        p = np.where((p < 0) | (p > 1000), np.nan, p)
        lat = ds.latitude.values.astype(float)
        lon = ds.longitude.values.astype(float)
        for g in outs:
            glat, glon = GRIDS[g]
            outs[g].append(_interp(p[None], lat, lon, glat, glon)[0].astype(np.float16))
        dates.append(pd.Timestamp(ds.time.values[0]).strftime("%Y-%m-%d"))
        ds.close()
    np.savez_compressed(OBS / "gpcp.npz", dates=np.array(dates), **{f"pr_{g}": np.stack(v) for g, v in outs.items()})
    print(f"GPCP: {len(dates)} days {dates[0]} .. {dates[-1]} (of {len(names)} listed)")


def main() -> int:
    OBS.mkdir(parents=True, exist_ok=True)
    for c in sys.argv[1:]:
        {"t2m": t2m, "z500": z500, "slp": slp, "u250": u250, "u850": u850, "chi": chi, "gpcp": gpcp}[c]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
