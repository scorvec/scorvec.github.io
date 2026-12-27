"""A month of Isca's daily output reduced to the angular-momentum budget's daily series (enso_orography.py).

Definitions are the site's (scripts/mjo/src/torque_history_era5.py), torques ON the atmosphere, eastward positive:
    wind term   M   = a^3/g  sum cos^2(phi) [sum_k u dp] dlam dphi
    mass term   M_m = Omega a^4/g  sum p_s cos^3(phi) dlam dphi
    mountain    T_m = a^2  sum h dp_s/dlam cos(phi) dlam dphi      (centred differences round the latitude circle)
    friction    T_f = a^3  sum tau cos^2(phi) dlam dphi            (tau: the surface stress on the air)
on the model's Gaussian grid, cos(phi) dphi being each row's band of sin(phi). The Hadley cells' strength is the
extreme of the mass streamfunction of the zonal-mean meridional wind within TROPICS.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

A, G, OMEGA = 6.371e6, 9.80665, 7.292115e-5
BANDS = {"glob": (-90, 90), "nh": (0, 90), "sh": (-90, 0), "trop": (-30, 30), "north": (30, 90), "south": (-90, -30)}
TROPICS = 35.0  # degrees either side of the equator searched for the cells
UPPER = 200.0  # hPa, the level of the zonal-mean wind kept
AAM_UNIT, HADLEY, PSI_UNIT = 1e25, 1e18, 1e10


def month(path: Path, box: tuple) -> dict:
    """One file of daily means -> the month's series and its mean surface pressure and stress maps."""
    ds = xr.open_dataset(path, decode_times=False).load()
    lat, lon = ds.lat.values, ds.lon.values
    rows = np.abs(np.diff(np.sin(np.deg2rad(ds.latb.values))))  # cos(phi) dphi of each row
    dlam = 2 * np.pi / lon.size
    cos = np.cos(np.deg2rad(lat))
    order = np.argsort(ds.pfull.values)  # top first
    ps = ds.ps.values  # day, lat, lon
    u, v = (ds[n].values[:, order] for n in ("ucomp", "vcomp"))
    halves = np.argsort(ds.phalf.values)
    pk, bk = (ds[n].values.ravel()[halves] for n in ("pk", "bk"))
    dp = np.diff(pk)[None, :, None, None] + np.diff(bk)[None, :, None, None] * ps[:, None]  # day, level, lat, lon
    h = ds.zsurf.values.reshape(lat.size, lon.size)
    low = u[:, -1]
    stress = ds.flux_u.values
    # the stress on the air opposes the lowest level's wind; the model's field may be the stress on the surface
    sign = -1.0 if np.corrcoef(stress.ravel(), low.ravel())[0, 1] > 0 else 1.0
    stress = sign * stress
    column = (u * dp).sum(1)
    slope = 0.5 * (np.roll(ps, -1, -1) - np.roll(ps, 1, -1))  # dp_s/dlam dlam
    west, east, south, north = box
    in_box = ((lon >= west) & (lon <= east))[None, :] & ((lat >= south) & (lat <= north))[:, None]
    out = {"lat": lat, "stress_sign": np.array(sign)}
    for name, (lo, hi) in BANDS.items():
        w = np.where((lat >= lo) & (lat < hi), rows, 0.0)[None, :, None]
        out[f"aam_{name}"] = A**3 / G * dlam * (column * cos[None, :, None] * w).sum((1, 2)) / AAM_UNIT
        out[f"aamm_{name}"] = OMEGA * A**4 / G * dlam * (ps * cos[None, :, None] ** 2 * w).sum((1, 2)) / AAM_UNIT
        out[f"mtn_{name}"] = A**2 * (h[None] * slope * w).sum((1, 2)) / HADLEY
        out[f"fric_{name}"] = A**3 * dlam * (stress * cos[None, :, None] * w).sum((1, 2)) / HADLEY
    out["mtn_andes"] = A**2 * (np.where(in_box, h, 0.0)[None] * slope * rows[None, :, None]).sum((1, 2)) / HADLEY
    psi = 2 * np.pi * A * cos[None, None, :] / G * np.cumsum((v * dp).mean(-1), axis=1) / PSI_UNIT  # day, level, lat
    near = np.abs(lat) <= TROPICS
    out["psi_north"] = psi[:, :, near].max((1, 2))
    out["psi_south"] = -psi[:, :, near].min((1, 2))
    out["u_upper"] = u[:, np.argmin(np.abs(np.sort(ds.pfull.values) - UPPER))].mean(-1)
    out["u_low"] = low.mean(-1)
    out["ps_map"], out["stress_map"], out["h"] = ps.mean(0), stress.mean(0), h
    out["lon"] = lon
    return out


def join(months: list) -> dict:
    """The months of a year: daily series end to end, the monthly maps stacked, the grids once."""
    once = ("lat", "lon", "h", "stress_sign")
    maps = ("ps_map", "stress_map")
    out = {k: months[0][k] for k in once}
    for k in months[0]:
        if k in maps:
            out[k] = np.stack([m[k] for m in months]).astype(np.float32)
        elif k not in once:
            out[k] = np.concatenate([m[k] for m in months]).astype(np.float32)
    return out
