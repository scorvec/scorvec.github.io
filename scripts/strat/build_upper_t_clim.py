#!/usr/bin/env python3
"""The 5, 2 and 1 hPa temperature normal of the upper-stratosphere maps (upperstrat.py).

Monthly-mean temperature of the MERRA-2 GMI replay (MERRA-2's meteorology; NASA NCCS OPeNDAP, no login), 2005-2019,
each calendar month averaged over the years, then a smooth daily curve per grid point through those twelve means
(scripts/lib/harmonic_clim.py: the mean and NHARM annual harmonics whose month averages match them). From 2005 because
MERRA-2's temperature steps near the stratopause when it begins to assimilate Aura MLS in August 2004
(build_upperstrat_clim.py, whose zonal-mean normal comes from the same reanalysis); to 2019, the replay's last year.
-> reference/upper_t_clim.nc, the coefficients coef (level, term, latitude, longitude) in K on 1 deg, poleward of 20 deg.

    python scripts/strat/build_upper_t_clim.py      # upper-t-clim.yml; a few minutes, read one year at a time
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "lib"))
import harmonic_clim as HC

URL = "https://opendap.nccs.nasa.gov/dods/merra2_gmi/instM_3d_met_Np"
OUT = HERE / "reference" / "upper_t_clim.nc"
LEVELS = [5.0, 2.0, 1.0]
YEARS = (2005, 2019)
NHARM = 4  # as the 10 hPa normal's: the polar-night stratosphere's annual cycle is sharp
EDGE = 20.0


def year_of(d: xr.Dataset, y: int, tries: int = 5) -> np.ndarray:
    """(month, level, lat, lon) of a year's monthly means at LEVELS, on whole degrees of latitude."""
    lev = [int(np.argmin(np.abs(d.lev.values - L))) for L in LEVELS]
    if not np.allclose(d.lev.values[lev], LEVELS):
        raise SystemExit(f"levels {d.lev.values[lev]}, expected {LEVELS}")
    months = np.flatnonzero(pd.DatetimeIndex(d.time.values).year == y)
    if len(months) != 12:
        raise SystemExit(f"{y}: {len(months)} months on the server")
    lo = min(lev)
    for k in range(tries):
        try:
            t = d["t"].isel(
                time=slice(months[0], months[-1] + 1), lev=slice(lo, max(lev) + 1), lat=slice(None, None, 2)
            )
            t = t.load().values[:, [i - lo for i in lev]]
            if not (np.isfinite(t).all() and t.min() > 150 and t.max() < 340):
                raise RuntimeError(f"implausible values {np.nanmin(t):.0f}-{np.nanmax(t):.0f} K")
            return t
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  {y}: {str(e)[:90]}; retry", flush=True)
            time.sleep(20 * (k + 1))


def build(y0: int, y1: int) -> xr.Dataset:
    d = xr.open_dataset(URL, engine="netcdf4")
    total = 0.0
    for y in range(y0, y1 + 1):
        total = total + year_of(d, y).astype("float64")
        print(f"  {y}", flush=True)
    means = xr.DataArray(
        total / (y1 - y0 + 1),
        dims=("month", "level", "latitude", "longitude"),
        coords={"level": LEVELS, "latitude": d.lat.values[::2], "longitude": d.lon.values % 360},
    ).sortby("longitude")
    means = means.sel(latitude=np.abs(means.latitude) >= EDGE).pad(longitude=1, mode="wrap")
    lon = means.longitude.values.copy()
    lon[0], lon[-1] = lon[0] - 360, lon[-1] + 360
    means = means.assign_coords(longitude=lon).interp(longitude=np.arange(360.0))
    coef = HC.fit(means.values, NHARM)
    fitted = np.stack([HC.evaluate(coef, np.linspace(a, b, 200)).mean(axis=0) for a, b in zip(HC.EDGES, HC.EDGES[1:])])
    print(f"  month-mean residual of the fit: rms {np.sqrt(np.mean((fitted - means.values) ** 2)):.3f} K", flush=True)
    return xr.Dataset(
        {"coef": (("level", "term", "latitude", "longitude"), np.moveaxis(coef, 0, 1).astype("float32"))},
        coords={
            "level": LEVELS,
            "term": np.arange(coef.shape[0]),
            "latitude": means.latitude.values,
            "longitude": means.longitude.values,
        },
        attrs={
            "source": f"MERRA-2 GMI replay monthly-mean temperature, {y0}-{y1} (NASA GMAO, NCCS)",
            "years": f"{y0}-{y1}",
            "method": f"mean + {NHARM} annual harmonics fitted to the month means (scripts/lib/harmonic_clim.py)",
            "units": "K",
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=int, nargs=2, default=YEARS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    ds = build(*a.years)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(a.out, encoding={"coef": {"zlib": True, "complevel": 4}})
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
