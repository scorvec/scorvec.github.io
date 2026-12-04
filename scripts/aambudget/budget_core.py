"""Angular-momentum budget arithmetic shared by the forecasts and ERA5 (one code path for every source), for the
study of whether ECMWF's data-driven models conserve angular momentum (aifs-aam-budget.html).

Torque ON the atmosphere, positive = adds westerly angular momentum; 1 Hadley = 1e18 N m.
  relative AAM   M_r = (a^3/g) sum u cos^2(phi) dlam dphi dp     (13 pressure levels, layers clipped at p_s)
  mass AAM       M_O = (Omega a^4/g) sum p_s cos^3(phi) dlam dphi
  mountain       T_m = a^2 sum h dp_s/dlam cos(phi) dlam dphi     (== -sum p_s dh/dlam dA, periodic in lambda)
  friction       T_f = -a^3 sum tau_east cos^2(phi) dlam dphi     (tau = surface stress, same sign as the wind)
  bulk friction  tau = C_d rho |V10| u10, rho = p_s/(R 288 K), C_d(month, 5-degree cell) from
                 reference/drag_cd_field.nc (fitted per cell against ERA5's turbulent stress, 1991-2020)
Hemispheres split the phi = 0 row half and half, so NH + SH = global exactly. The vertical sum runs from 0 hPa (the
top layer is extended) to the surface (the bottom edge is 1100 hPa, clipped at p_s), so 13 levels span the column
the torques act on.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import xarray as xr

A = 6.371e6
G = 9.80665
OMEGA = 7.292115e-5
RD = 287.05
TREF = 288.0
HU = 1e18
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
OROG = HERE.parent / "mjo" / "data" / "reference" / "era5_orography.nc"


def vert_weights(p_pa: np.ndarray, sp: np.ndarray, top0: bool = True) -> np.ndarray:
    """Layer thickness (Pa) per level, p ascending, clipped to p_s: (lev, lat, lon)."""
    edges = np.empty(len(p_pa) + 1)
    edges[1:-1] = 0.5 * (p_pa[1:] + p_pa[:-1])
    edges[0] = 0.0 if top0 else max(p_pa[0] - 0.5 * (p_pa[1] - p_pa[0]), 0.0)
    edges[-1] = 110000.0
    lo = np.minimum(edges[:-1][:, None, None], sp[None])
    hi = np.minimum(edges[1:][:, None, None], sp[None])
    return np.clip(hi - lo, 0.0, None)


class Grid:
    """Integration weights for a regular global latitude-longitude grid (any orientation)."""

    def __init__(self, lat: np.ndarray, lon: np.ndarray):
        self.lat = np.asarray(lat, float)
        self.lon = np.asarray(lon, float)
        self.dlam = np.deg2rad(abs(self.lon[1] - self.lon[0]))
        self.dphi = np.deg2rad(abs(self.lat[1] - self.lat[0]))
        self.cos = np.cos(np.deg2rad(self.lat))
        eq = np.isclose(self.lat, 0.0)
        self.wN = (self.lat > 0).astype(float) + 0.5 * eq  # row weights per hemisphere
        self.wS = (self.lat < 0).astype(float) + 0.5 * eq
        self.ieq = int(np.argmin(np.abs(self.lat)))
        assert abs(self.lat[self.ieq]) < 1e-6, "grid has no equator row"

    def hemi(self, rowsum: np.ndarray) -> tuple[float, float, float]:
        """rowsum (lat,), all weights included -> (global, NH, SH)."""
        return float(rowsum.sum()), float((rowsum * self.wN).sum()), float((rowsum * self.wS).sum())

    def rel_aam(self, u: np.ndarray, p_pa: np.ndarray, sp: np.ndarray):
        col = np.einsum("klj,klj->lj", u, vert_weights(p_pa, sp))
        return self.hemi((A**3 / G) * col.sum(1) * self.cos**2 * self.dlam * self.dphi)

    def mass_aam(self, sp: np.ndarray):
        return self.hemi((OMEGA * A**4 / G) * sp.sum(1) * self.cos**3 * self.dlam * self.dphi)

    def mass(self, sp: np.ndarray):
        return self.hemi((A**2 / G) * sp.sum(1) * self.cos * self.dlam * self.dphi)

    def mountain(self, sp: np.ndarray, h: np.ndarray):
        """Centred, periodic difference along longitude, signed by the direction the array's longitudes run."""
        dpd = (np.roll(sp, -1, axis=1) - np.roll(sp, 1, axis=1)) / (2 * self.dlam)
        dpd *= np.sign(self.lon[1] - self.lon[0])
        return self.hemi((A**2) * (h * dpd).sum(1) * self.cos * self.dlam * self.dphi)

    def friction_from_stress(self, tau: np.ndarray):
        return self.hemi(-(A**3) * tau.sum(1) * self.cos**2 * self.dlam * self.dphi)

    def bulk_stress(self, u10: np.ndarray, v10: np.ndarray, sp: np.ndarray, cd: np.ndarray) -> np.ndarray:
        return cd * (sp / (RD * TREF)) * np.hypot(u10, v10) * u10

    def friction_parts(self, tau: np.ndarray, lsm: np.ndarray):
        """Friction torque over land, then over sea: (G, NH, SH, G, NH, SH)."""
        return self.friction_from_stress(tau * lsm) + self.friction_from_stress(tau * (1.0 - lsm))

    def eq_uv_flux(self, u: np.ndarray, v: np.ndarray, p_pa: np.ndarray, sp: np.ndarray) -> float:
        """Relative angular momentum carried into the NH across the equator: (a^2/g) sum int u v dp dlam (N m)."""
        i = self.ieq
        w = vert_weights(p_pa, sp[i : i + 1, :])[:, 0, :]  # (lev, lon)
        return float((A**2 / G) * (u[:, i, :] * v[:, i, :] * w).sum() * self.dlam)

    def coarse15(self, f: np.ndarray) -> np.ndarray:
        """A 0.25-degree field sampled on the 1.5-degree grid (every 6th point), latitude ascending, 0..358.5 E."""
        f = f[np.argsort(self.lat)]
        return f[:, np.argsort(self.lon % 360)][::6, ::6]


@cache
def _cd() -> xr.DataArray:
    return xr.open_dataset(REF / "drag_cd_field.nc")["cd"].load()


def cd_field(lat: np.ndarray, lon: np.ndarray, month: int) -> np.ndarray:
    """The block-constant C_d (5-degree cells) of one calendar month on any latitude-longitude grid."""
    c = _cd().sel(month=month).values  # (36, 72): latitude ascending from -87.6, longitude from 2.4
    iy = np.clip(np.floor((np.asarray(lat) + 90.0) / 5.0).astype(int), 0, 35)
    ix = np.floor((np.asarray(lon) % 360) / 5.0).astype(int) % 72
    out = c[iy][:, ix]
    return np.where(np.isfinite(out), out, np.nanmedian(c))


@cache
def _lsm() -> np.ndarray:
    return np.load(REF / "era5_lsm.npz")["lsm"].astype(np.float32)  # latitude 90..-90, longitude 0..359.75


def lsm_for(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """ERA5's land-sea mask (one mask for every model) on any 0.25-degree grid."""
    iy = np.rint((90.0 - np.asarray(lat)) / 0.25).astype(int)
    ix = np.rint((np.asarray(lon) % 360) / 0.25).astype(int) % 1440
    return _lsm()[iy][:, ix]


def era5_orography(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    o = xr.open_dataarray(OROG)
    return o.sel(
        latitude=xr.DataArray(lat, dims="y"), longitude=xr.DataArray(np.asarray(lon) % 360, dims="x"), method="nearest"
    ).values.astype(float)
