#!/usr/bin/env python3
"""Fourteen-day NeuralGCM runs (2.8 degrees, deterministic, v1) from ERA5 states: does a model with one layer above 31 hPa make the pattern?

    python wave_twins_ai.py --dates 1979-01-05,1985-01-20 --out out/        one file a start date

Sea surface temperature and sea ice stay as they are at the start. Kept: daily 500 and 100 hPa heights (m) and 850 hPa
temperature (K) of the Northern Hemisphere, day 0 (what the model reads in and gives back) to day 14.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import gcsfs
import jax
import neuralgcm
import numpy as np
import xarray as xr
from dinosaur import horizontal_interpolation, spherical_harmonic, xarray_utils

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
MODEL = "gs://neuralgcm/models/v1/deterministic_2_8_deg.pkl"
DAYS, G = 14, 9.80665
KEEP = {"z500": ("geopotential", 500, G), "z100": ("geopotential", 100, G), "t850": ("temperature", 850, 1.0)}


def load():
    with gcsfs.GCSFileSystem(token="anon").open(MODEL, "rb") as f:
        return neuralgcm.PressureLevelModel.from_checkpoint(pickle.load(f))


def era5(model, date: str) -> xr.Dataset:
    """00Z of the date on the model's grid, with the forcing fields it asks for."""
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"}, consolidated=True)
    ds = ds[model.input_variables + model.forcing_variables].sel(time=[f"{date}T00"])
    for attempt in range(4):
        try:
            ds = ds.compute()
            break
        except Exception:  # noqa: BLE001  (a storage hiccup)
            time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit(f"{date}: ERA5 could not be read")
    grid = spherical_harmonic.Grid(
        latitude_nodes=ds.sizes["latitude"],
        longitude_nodes=ds.sizes["longitude"],
        latitude_spacing=xarray_utils.infer_latitude_spacing(ds.latitude),
        longitude_offset=xarray_utils.infer_longitude_offset(ds.longitude),
    )
    regrid = horizontal_interpolation.ConservativeRegridder(grid, model.data_coords.horizontal, skipna=True)
    return xarray_utils.fill_nan_with_nearest(xarray_utils.regrid(ds, regrid))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dates", required=True)
    ap.add_argument("--out", type=Path, default=Path("out"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    model = load()

    @jax.jit
    def go(inputs, now, forcings):
        state = model.encode(inputs, now, jax.random.key(0))
        return model.unroll(state, forcings, steps=DAYS + 1, timedelta=np.timedelta64(1, "D"), start_with_input=True)[1]

    for date in a.dates.split(","):
        t0 = time.time()
        ds = era5(model, date)
        now = ds.isel(time=0)
        r = go(model.inputs_from_xarray(now), model.forcings_from_xarray(now), model.forcings_from_xarray(ds))
        r = model.data_to_xarray(r, times=np.arange(DAYS + 1))
        north = r.sel(latitude=r.latitude > 0).sortby("latitude")
        out = {
            f"free_{k}": (north[v].sel(level=p) / unit)
            .transpose("time", "latitude", "longitude")
            .values.astype("float32")
            for k, (v, p, unit) in KEEP.items()
        }
        if not all(np.isfinite(x).all() for x in out.values()):
            raise SystemExit(f"{date}: the run blew up")
        np.savez_compressed(a.out / f"{date}.npz", lat=north.latitude.values, lon=north.longitude.values, **out)
        z = out["free_z500"]
        print(f"{date}: {time.time() - t0:.0f} s, z500 {z.min():.0f} to {z.max():.0f} m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
