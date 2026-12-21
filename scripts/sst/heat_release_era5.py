#!/usr/bin/env python3
"""ERA5 surface heat fluxes for the El Niño heat-release view: monthly means from 1979 and the last months by day.

  monthly   ERA5 monthly means of the four mean surface fluxes on the view's grid (heat_release_data), 1979 to the
            last full month, with the land-sea mask. With the file already there only the last two years are asked
            for again: the newest month, and any month ERA5 has since made final.
  daily     the hourly mean fluxes of the last DAILY_MONTHS months, averaged by UTC day; a day is kept only with
            all 24 hours. ERA5 runs about five days behind.

Climate Data Store requests go one at a time, and each file is written as its request returns, so a request left
in the queue keeps what came before it.

    python scripts/sst/heat_release_era5.py            # needs a CDS key (~/.cdsapirc); runs in GitHub Actions
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import heat_release_data as D

MONTHLY = "reanalysis-era5-single-levels-monthly-means"
HOURLY = "reanalysis-era5-single-levels"
FIRST = 1979
RELEASE_DAY = 8  # a month's mean is out by about the 6th of the next
LAG_DAYS = 6  # the newest day asked for
DAILY_MONTHS = 4
CHUNK_YEARS = 12
VARIABLES = {
    "latent": ("mean_surface_latent_heat_flux", ("avg_slhtf", "mslhf")),
    "sensible": ("mean_surface_sensible_heat_flux", ("avg_ishf", "msshf")),
    "solar": ("mean_surface_net_short_wave_radiation_flux", ("avg_snswrf", "msnswrf")),
    "longwave": ("mean_surface_net_long_wave_radiation_flux", ("avg_snlwrf", "msnlwrf")),
}
AREA = [float(D.LAT[-1]), 0.0, float(D.LAT[0]), 359.0]  # north, west, south, east


def request(**when) -> dict:
    return {
        "variable": [v[0] for v in VARIABLES.values()],
        "area": AREA,
        "grid": [1.0, 1.0],
        "data_format": "netcdf",
        "download_format": "unarchived",
        **when,
    }


def on_grid(da: xr.DataArray) -> xr.DataArray:
    """(time, lat south to north, lon from 0°E) on the view's grid, whatever order and names the file uses."""
    time = "valid_time" if "valid_time" in da.dims else "time"
    da = da.squeeze(drop=True) if time in da.squeeze(drop=True).dims else da.squeeze(drop=True).expand_dims(time)
    da = da.assign_coords(longitude=da.longitude % 360).sortby("longitude").sortby("latitude")
    da = da.transpose(time, "latitude", "longitude").rename({time: "time"})
    if not (np.allclose(da.latitude, D.LAT) and np.allclose(da.longitude, D.LON)):
        raise RuntimeError(f"grid {da.latitude.values[[0, -1]]} x {da.longitude.values[[0, -1]]} is not the view's")
    return da


def fluxes(path: Path) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """-> (times, flux (time, part, lat, lon) in W/m², positive downward)."""
    ds = xr.open_dataset(path)
    parts = []
    for part in D.PARTS:
        name = next((n for n in VARIABLES[part][1] if n in ds), None)
        if name is None:
            raise RuntimeError(f"no {part} flux among {list(ds.data_vars)}")
        parts.append(on_grid(ds[name]))
    return pd.DatetimeIndex(parts[0].time.values), np.stack([p.values for p in parts], axis=1).astype("float32")


def land_mask(client, tmp: Path) -> np.ndarray:
    dest = tmp / "mask.nc"
    ask = request(product_type=["monthly_averaged_reanalysis"], year=["2020"], month=["01"], time=["00:00"])
    client.retrieve(MONTHLY, {**ask, "variable": ["land_sea_mask"]}, str(dest))
    return on_grid(xr.open_dataset(dest)["lsm"]).values[0].astype("float32")


def monthly(client, tmp: Path, now: pd.Timestamp) -> None:
    last = (now - pd.Timedelta(days=RELEASE_DAY)).to_period("M") - 1
    days, _, rest = D.read("era5_monthly")
    if "land" not in rest:
        rest["land"] = land_mask(client, tmp)
    have = days.size >= 12 * (last.year - 1 - FIRST)
    years = list(range(last.year - 1 if have else FIRST, last.year))
    asks = [(years[i : i + CHUNK_YEARS], list(range(1, 13))) for i in range(0, len(years), CHUNK_YEARS)]
    asks.append(([last.year], list(range(1, last.month + 1))))
    for k, (yy, mm) in enumerate(asks):
        dest = tmp / f"monthly_{k}.nc"
        when = dict(year=[str(y) for y in yy], month=[f"{m:02d}" for m in mm], time=["00:00"])
        client.retrieve(MONTHLY, request(product_type=["monthly_averaged_reanalysis"], **when), str(dest))
        t, f = fluxes(dest)
        ok = np.isfinite(f).all((1, 2, 3))
        D.merged("era5_monthly", t[ok].to_period("M").to_timestamp().values, f[ok], **rest)
        print(f"monthly: {yy[0]}-{yy[-1]}, {int(ok.sum())} months", flush=True)


def daily(client, tmp: Path, now: pd.Timestamp) -> None:
    end = (now - pd.Timedelta(days=LAG_DAYS)).normalize()
    have, _, _ = D.read("era5_daily")
    months = pd.period_range(end.to_period("M") - (DAILY_MONTHS - 1), end.to_period("M"), freq="M")
    for month in months:
        days = pd.date_range(month.start_time, min(month.end_time.normalize(), end), freq="D")
        if month < months[-2] and np.isin(days.values.astype("datetime64[D]"), have).all():
            continue  # held in full and old enough to be final
        dest = tmp / f"hourly_{month}.nc"
        when = dict(
            year=[str(month.year)],
            month=[f"{month.month:02d}"],
            day=[f"{d.day:02d}" for d in days],
            time=[f"{h:02d}:00" for h in range(24)],
        )
        client.retrieve(HOURLY, request(product_type=["reanalysis"], **when), str(dest))
        t, f = fluxes(dest)
        day = t.normalize()
        full = [d for d in day.unique() if (day == d).sum() == 24 and np.isfinite(f[day == d]).all()]
        if full:
            D.merged(
                "era5_daily",
                np.array(full, "datetime64[D]"),
                np.stack([f[day == d].mean(0) for d in full]),
                keep_days=31 * (DAILY_MONTHS + 1),
            )
        print(
            f"daily: {month}, {len(full)} days to {max(full):%Y-%m-%d}" if full else f"daily: {month}, none", flush=True
        )


def main() -> int:
    import cdsapi

    now = pd.Timestamp.now("UTC").tz_localize(None)
    client = cdsapi.Client(progress=False)  # not quiet: the log shows the request's queue state
    with tempfile.TemporaryDirectory() as tmp:
        monthly(client, Path(tmp), now)
        daily(client, Path(tmp), now)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
