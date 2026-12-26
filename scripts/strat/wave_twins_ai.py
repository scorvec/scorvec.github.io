#!/usr/bin/env python3
"""Which NeuralGCM releases resolve the stratosphere? Their layers, time step, inputs and speed.

python wave_twins_ai.py probe --model v1/deterministic_2_8_deg.pkl
"""

from __future__ import annotations

import argparse
import pickle
import time

import gcsfs
import jax
import neuralgcm
import numpy as np
import xarray as xr
from dinosaur import horizontal_interpolation, spherical_harmonic, xarray_utils

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


def load(name: str):
    with gcsfs.GCSFileSystem(token="anon").open(f"gs://neuralgcm/models/{name}", "rb") as f:
        return neuralgcm.PressureLevelModel.from_checkpoint(pickle.load(f))


def era5(model, date: str) -> xr.Dataset:
    """00Z of the date on the model's grid, with the forcing fields it asks for."""
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"}, consolidated=True)
    ds = ds[model.input_variables + model.forcing_variables].sel(time=[f"{date}T00"]).compute()
    grid = spherical_harmonic.Grid(
        latitude_nodes=ds.sizes["latitude"],
        longitude_nodes=ds.sizes["longitude"],
        latitude_spacing=xarray_utils.infer_latitude_spacing(ds.latitude),
        longitude_offset=xarray_utils.infer_longitude_offset(ds.longitude),
    )
    regrid = horizontal_interpolation.ConservativeRegridder(grid, model.data_coords.horizontal, skipna=True)
    return xarray_utils.fill_nan_with_nearest(xarray_utils.regrid(ds, regrid))


def probe(name: str) -> None:
    model = load(name)
    vertical = model.model_coords.vertical
    print(f"{name}: {type(vertical).__name__}, {model.model_coords.horizontal.nodal_shape}, step {model.timestep}")
    print("layer edges, hPa at 1000 hPa surface:", (np.asarray(vertical.boundaries) * 1000).round(2).tolist())
    print("inputs", model.input_variables, "forcings", model.forcing_variables)
    ds = era5(model, "2014-01-01")
    inputs = model.inputs_from_xarray(ds.isel(time=0))
    forcings = model.forcings_from_xarray(ds.isel(time=0))
    state = model.encode(inputs, forcings, jax.random.key(0))
    print("state", jax.tree.map(lambda x: getattr(x, "shape", x), state.state))
    advance = jax.jit(model.advance)
    state = jax.block_until_ready(advance(state, forcings))
    t0 = time.time()
    for _ in range(4):
        state = advance(state, forcings)
    jax.block_until_ready(state)
    print(
        f"{(time.time() - t0) / 4:.2f} s a step, {(time.time() - t0) / 4 * (np.timedelta64(1, 'D') / model.timestep):.0f} s a day"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("probe",))
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    probe(a.model)
