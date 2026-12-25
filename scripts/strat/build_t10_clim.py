#!/usr/bin/env python3
"""The stratospheric temperature normals the polar temperature maps are drawn against.

ERA5 monthly-mean temperature on a global 1 deg grid (CDS reanalysis-era5-pressure-levels-monthly-means; run in
Actions by t10-clim.yml), each calendar month averaged over the years, then a smooth daily curve per grid point through
those twelve means (scripts/lib/harmonic_clim.py: the mean and NHARM annual harmonics whose month averages match them).
Written: the coefficients coef in K.

  t10    10 hPa, 1991-2020 -> reference/t10_clim.nc (term, latitude, longitude), for t10_maps.py
  upper  5, 2 and 1 hPa, 2005-2024, poleward of 20 deg -> reference/upper_t_clim.nc (level, term, latitude, longitude),
         for upperstrat.py: the years of its MERRA-2 normal, after the satellite record near the stratopause settled

    python scripts/strat/build_t10_clim.py --normal upper --work /tmp/t10      # needs a CDS key (~/.cdsapirc)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "lib"))
import harmonic_clim as HC

NORMALS = {
    "t10": dict(levels=[10], years=range(1991, 2021), out=HERE / "reference" / "t10_clim.nc", edge=0),
    "upper": dict(levels=[5, 2, 1], years=range(2005, 2025), out=HERE / "reference" / "upper_t_clim.nc", edge=20),
}
NHARM = 4  # the polar-night stratosphere's annual cycle is sharp: three harmonics left 0.55 K rms in the month means


def span(years: range) -> str:
    return f"{years[0]}-{years[-1]}"


def fetch(work: Path, normal: str) -> Path:
    import cdsapi

    n = NORMALS[normal]
    f = work / f"era5_{normal}_monthly_{span(n['years'])}.grib"
    if f.exists():
        return f
    work.mkdir(parents=True, exist_ok=True)
    print(f"requesting ERA5 monthly-mean temperature at {n['levels']} hPa, {span(n['years'])} ...", flush=True)
    cdsapi.Client(timeout=900, quiet=True, progress=False, wait_until_complete=True, retry_max=1).retrieve(
        "reanalysis-era5-pressure-levels-monthly-means",
        {
            "product_type": ["monthly_averaged_reanalysis"],
            "variable": ["temperature"],
            "pressure_level": [str(lev) for lev in n["levels"]],
            "year": [str(y) for y in n["years"]],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": ["00:00"],
            "area": [90, -180, -90, 180],
            "grid": [1.0, 1.0],
            "data_format": "grib",
        },
        str(f),
    )
    return f


def curve(t: xr.DataArray, years: range) -> np.ndarray:
    """The coefficients (term, latitude, longitude) of one level's monthly means."""
    tname = "valid_time" if "valid_time" in t.dims else "time"
    t = t.transpose(tname, "latitude", "longitude")
    month = pd.DatetimeIndex(t[tname].values).month
    if sorted(set(month)) != list(range(1, 13)) or t.sizes[tname] != 12 * len(years):
        raise SystemExit(f"expected {12 * len(years)} monthly fields, got {t.sizes[tname]}")
    means = np.stack([t.values[month == m].mean(axis=0) for m in range(1, 13)])  # (12, lat, lon)
    coef = HC.fit(means, NHARM)
    fitted = np.stack([HC.evaluate(coef, np.linspace(a, b, 200)).mean(axis=0) for a, b in zip(HC.EDGES, HC.EDGES[1:])])
    print(f"  month-mean residual of the fit: rms {np.sqrt(np.nanmean((fitted - means) ** 2)):.3f} K", flush=True)
    return coef.astype("float32")


def build(grib: Path, normal: str) -> xr.Dataset:
    n = NORMALS[normal]
    t = xr.open_dataset(grib, engine="cfgrib", backend_kwargs={"indexpath": ""})["t"]
    t = t.sel(latitude=np.abs(t.latitude) >= n["edge"])
    if len(n["levels"]) == 1:
        dims, coef = ("term", "latitude", "longitude"), curve(t, n["years"])
    else:
        dims = ("level", "term", "latitude", "longitude")
        coef = np.stack([curve(t.sel(isobaricInhPa=lev), n["years"]) for lev in n["levels"]])
    level = {"level": [float(lev) for lev in n["levels"]]} if "level" in dims else {}
    return xr.Dataset(
        {"coef": (dims, coef)},
        coords={
            **level,
            "term": np.arange(1 + 2 * NHARM),
            "latitude": t.latitude.values,
            "longitude": t.longitude.values,
        },
        attrs={
            "source": f"ERA5 monthly-mean temperature at {', '.join(map(str, n['levels']))} hPa, {span(n['years'])} "
            "(Copernicus Climate Change Service)",
            "method": f"mean + {NHARM} annual harmonics fitted to the month means (scripts/lib/harmonic_clim.py)",
            "units": "K",
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, required=True, help="download directory")
    ap.add_argument("--normal", choices=sorted(NORMALS), default="t10")
    a = ap.parse_args()
    ds = build(fetch(a.work, a.normal), a.normal)
    out = NORMALS[a.normal]["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out, encoding={"coef": {"zlib": True, "complevel": 4}})
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
