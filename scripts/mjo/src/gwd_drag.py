#!/usr/bin/env python3
"""Gravity-wave and blocked-flow torque from the low-level wind and the subgrid terrain, beside ERA5's own.

A reduced Lott and Miller (1997) scheme, the one behind ERA5's gravity-wave stress. At each land point the terrain the
grid cannot see is an ellipse of height sd mu, slope s, angle and anisotropy; the wind U and the stability N are taken
at mountain height. The air below z_b = 3 mu - H_C U / N goes round the hills and drags on them; the rest goes over:

  blocked   Cd max(2 - 1/r, 0) (B cos2 + C sin2) rho s U|U| / (4 mu) times the integral of sqrt((z_b - z)/(z + mu))
  waves     rho N U (s / mu) h_eff^2 / 9 times (B cos2 + C sin2) along the wind and (B - C) sin cos across it

Both are left without a strength: that is one number each per range, to be fitted against ERA5. Only pressure levels
that the IFS ensemble publishes are read. Torques are on the atmosphere, eastward positive, in Hadley (1e18 N m).

    python src/gwd_drag.py --start 2001-01-01 --end 2002-12-31 --step 7 --out part.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from torque_history_era5 import BANDS, G0, HU, Grid, _open

LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300)
RD, KAPPA = 287.05, 0.2857
H_C = 0.5  # the non-dimensional height above which air is blocked
LAND_SD = 10.0  # metres of subgrid height sd below which the scheme does nothing
STATIC = {
    "mu": "standard_deviation_of_orography",
    "slope": "slope_of_sub_gridscale_orography",
    "angle": "angle_of_sub_gridscale_orography",
    "gamma": "anisotropy_of_sub_gridscale_orography",
}
Q = np.linspace(0, 3, 61)  # blocked depth over mu


def _integral(q: float) -> float:
    x = q * (1 - (1 - (np.arange(400) + 0.5) / 400) ** 2)  # denser near the top of the blocked air
    dx = q * 2 * (1 - (np.arange(400) + 0.5) / 400) / 400
    return float((np.sqrt((q - x) / (x + 1)) * dx).sum())


BLOCK = np.array([_integral(q) for q in Q])


def at(field: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(level, point) values at pressures p (hPa) of the points, linear in ln p, held beyond the end levels."""
    x = np.log(np.array(LEVELS, float))
    v = np.clip(np.log(p), x[-1], x[0])
    k = np.clip(np.searchsorted(-x, -v, side="right") - 1, 0, len(x) - 2)
    w = (x[k] - v) / (x[k] - x[k + 1])
    i = np.arange(field.shape[1])
    return (1 - w) * field[k, i] + w * field[k + 1, i]


def stress(u, v, t, sp, mu, slope, angle, gamma):
    """Eastward (blocked, wave) stress on the ground, N/m2, without a strength; fields (level, point), sp in Pa."""
    ps = sp / 100.0
    scale = RD * at(t, ps) / G0
    p_of = lambda z: ps * np.exp(-z / scale)  # noqa: E731
    theta = lambda z: at(t, p_of(z)) * (1000.0 / p_of(z)) ** KAPPA  # noqa: E731
    top = 2 * mu + 500.0
    lo, hi = theta(0 * mu), theta(top)
    n = np.sqrt(np.clip(G0 / (0.5 * (lo + hi)) * (hi - lo) / top, 1e-5, None))
    rho = sp / (RD * at(t, ps))
    b, c = 1 - 0.18 * gamma - 0.04 * gamma**2, 0.48 * gamma + 0.3 * gamma**2

    def turned(z):
        x, y = at(u, p_of(z)), at(v, p_of(z))
        psi = angle - np.arctan2(y, x)
        return x, y, np.hypot(x, y), np.cos(psi), np.sin(psi)

    x, y, speed, cos, sin = turned(1.5 * mu)
    h_eff = np.minimum(3 * mu, H_C * speed / n)
    size = rho * n * slope / mu * h_eff**2 / 9
    along, across = b * cos**2 + c * sin**2, (b - c) * sin * cos
    wave = size * (x * along - y * across)

    z_b = 3 * mu - h_eff
    x, _, speed, cos, sin = turned(0.5 * z_b)
    r = np.sqrt((cos**2 + gamma**2 * sin**2) / np.clip(gamma**2 * cos**2 + sin**2, 1e-6, None))
    shape = np.clip(2 - 1 / np.clip(r, 1e-3, None), 0, None) * (b * cos**2 + c * sin**2)
    blocked = shape * rho * slope / 4 * x * speed * np.interp(z_b / mu, Q, BLOCK)
    return blocked, wave


class Terrain:
    """The subgrid terrain of the land points, and the weights that sum a stress over each range and band."""

    def __init__(self, ds, g: Grid):
        f = {k: np.asarray(ds[v].isel(time=1_000_000).values, float)[::-1] for k, v in STATIC.items()}
        self.land = np.nan_to_num(f["mu"]) > LAND_SD
        self.args = [f[k][self.land] for k in STATIC]
        self.area = g.cos2A3 / HU
        self.sums = lambda z: np.r_[
            [z[np.ix_(*g.box[r])].sum() for r in g.box],
            g.W @ z.sum(1),
        ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--step", type=int, default=7, help="days between samples; the hour moves on by six each time")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds, g = _open(), Grid()
    land = Terrain(ds, g)
    t0 = pd.Timestamp(ds.time.values[0])
    lev = [int(np.where(ds.level.values == p)[0][0]) for p in LEVELS]
    days = pd.date_range(a.start, a.end, freq=f"{a.step}D")
    times = [d + pd.Timedelta(hours=6 * ((d - pd.Timestamp("1990-01-01")).days // a.step % 4)) for d in days]
    names = [f"{k}_{r}" for k in ("era5", "blocked", "wave", "mtn") for r in (*g.box, *BANDS)]

    def one(t):
        i = int((t - t0) / pd.Timedelta(hours=1))
        flat = lambda k: np.asarray(ds[k].isel(time=i).values, float)[::-1]  # noqa: E731
        cube = lambda k: np.asarray(ds[k].isel(time=i).values)[lev][:, ::-1][:, land.land].astype(float)  # noqa: E731
        sp = flat("surface_pressure")
        blocked, wave = stress(
            *(cube(k) for k in ("u_component_of_wind", "v_component_of_wind", "temperature")), sp[land.land], *land.args
        )
        row = [land.sums(-flat("mean_eastward_gravity_wave_surface_stress") * land.area)]
        for tau in (blocked, wave):
            z = np.zeros(g.h.shape)
            z[land.land] = tau
            row.append(land.sums(-z * land.area))
        slope = (np.roll(sp, -1, 1) - np.roll(sp, 1, 1)) / (2 * g.dl)
        row.append(land.sums(g.h * slope * g.cellA / HU))
        return np.concatenate(row)

    with ThreadPoolExecutor(a.workers) as ex:
        rows = np.array(list(ex.map(one, times)))
    out = pd.DataFrame(rows, index=pd.DatetimeIndex(times, name="time"), columns=names)
    out.round(4).to_csv(a.out)
    print(out[[c for c in names if "glob" in c]].describe().round(2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
