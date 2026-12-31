"""ERA5's drag taken apart by the size of the hill and by what the air does there, each part a torque by latitude.

  roughness  the turbulent stress less the form drag below
  form drag  turbulent orographic form drag, hills under 5 km. ERA5 adds it to its turbulent stress and does not archive
             it, so it is worked out again from the scheme (IFS documentation Cy41r2, part IV, eq. 3.59)
  blocking   } ERA5's sub-grid orography stress, hills from 5 km to the grid: archived as one number, split here in the
  waves      } proportion a reduced Lott and Miller scheme gives (gwd_drag.py)
  resolved   the momentum carried up by the waves the grid resolves, -[u'w']/g on pressure levels, w the pressure velocity.
  waves      Around a circle of latitude only equal wavelengths of u and w add to the mean, so the flux splits exactly by
             east-west wavelength, into the same bands as the mountain torque at the ground (resolved_drag.py)

Fronts and rain carry momentum in the same wavelengths as mountain waves. Three things tell them apart: whether the flux
is near mountains, whether it is still there in the mean of the day's four hours, and whether the energy it carries up is
the wind times the momentum, as for waves that stand still over the ground (Eliassen and Palm).

A torque is on the air, in Hadley (1e18 N m); a flux through a level is the torque on the air above it. Reads ARCO-ERA5
(anonymous), ~0.5 GB for each time, 00/06/12/18 UTC.

    python drag_parts.py run --start 2024-12-01 --end 2024-12-07 --out part.npz
    python drag_parts.py combine --parts parts --out drag_parts.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from resolved_drag import COS, EDGES, STEP, A, H, band, parts
from scipy import fft
from scipy.ndimage import maximum_filter, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mjo" / "src"))
import gwd_drag

STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
G0, RD, KARMAN = 9.80665, 287.05, 0.4
LEVELS = (10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 400, 500, 600, 700)  # hPa
CUTS = (500, 1000, 2000)  # km: the longest wave counted, for the products taken point by point
WAVES = CUTS.index(1000)
MAPPED = (100, 300, 500)  # hPa
HOURS = (0, 6, 12, 18)
CUBES = {
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "w": "vertical_velocity",
    "phi": "geopotential",
    "t": "temperature",
}
SURFACE = {
    "sp": "surface_pressure",
    "tx": "mean_eastward_turbulent_surface_stress",
    "ty": "mean_northward_turbulent_surface_stress",
    "gx": "mean_eastward_gravity_wave_surface_stress",
    "gy": "mean_northward_gravity_wave_surface_stress",
    "u100": "100m_u_component_of_wind",
    "v100": "100m_v_component_of_wind",
    "z0": "forecast_surface_roughness",
}
FILTERED = "standard_deviation_of_filtered_subgrid_orography"
# the turbulent orographic form drag of IFS Cy41r2 (3.58, 3.59): alpha beta Cmd Ccorr, and a2 for a unit variance
TOFD = 35 * 1 * 0.005 * 0.6 * 2.109 * (0.003**0.9) / (0.00102 * 0.00035**-1.9)
LAYERS = np.r_[0.0, np.geomspace(20, 5000, 30)]  # m above the ground: the lowest is the model's, its wind at 10 m
SIZES = (1, 5, 10, 20, 30, 45, 60, 80, 1e4)  # m, bins of the filtered terrain's sd: a check on the form drag

WEIGHT = (A**3) * (COS**2) * STEP**2 / 1e18  # by latitude: a stress summed over longitude, as a torque
AREA = (A**2) * COS * STEP**2 / 1e12  # a flux of energy summed over longitude, in terawatts
wavelength = 2 * np.pi * A / 1e3 * COS[:, None] / np.maximum(np.arange(H.shape[1] // 2 + 1), 1e-3)


def spectrum(x: np.ndarray) -> np.ndarray:
    return fft.rfft(x.astype(np.float32), axis=-1)


def by_wavelength(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The zonal mean of x y without the zonal means' product, by band of wavelength: (band, level, latitude)."""
    n = H.shape[1]
    twice = np.full(n // 2 + 1, 2.0)
    twice[[0, -1]] = 0, 1
    c = (x * y.conj()).real * twice / n**2
    return np.stack([np.where(band == b, c, 0).sum(-1) for b in range(len(EDGES) - 1)])


def shorter(x: np.ndarray, km: float) -> np.ndarray:
    """The part of a field, given by its spectrum, with east-west wavelengths under km."""
    return fft.irfft(np.where(wavelength < km, x, 0), n=H.shape[1], axis=-1)


def near_mountains() -> np.ndarray:
    """Within a degree of terrain whose hills under 500 km stand more than 150 m (rms) about the mean."""
    rough = uniform_filter(shorter(spectrum(H), 500) ** 2, 9, mode=("nearest", "wrap")) > 150.0**2
    return maximum_filter(rough, 9, mode=("nearest", "wrap"))


def blocks(x: np.ndarray) -> np.ndarray:
    """One-degree means, the south pole's row left out."""
    return x[..., :720, :].reshape(*x.shape[:-2], 180, 4, 360, 4).mean((-3, -1))


def wind_at(z: float, high: np.ndarray, wind: tuple, at100: tuple, z0: np.ndarray, scale=np.log) -> list:
    """The wind z metres above the ground: a neutral profile below 100 m, linear in scale(z) between the levels above."""
    if z <= 100:
        fall = np.clip(np.log(z / z0) / np.log(100 / z0), 0, 1)
        return [x * fall for x in at100]
    k = (high <= z).sum(0)  # levels run up from the ground: the first above z
    i = np.arange(high.shape[1])
    under = np.maximum(high[k - 1, i], 100.0)
    direct = (k > 0) & (high[k - 1, i] > 100)
    k = np.minimum(k, len(high) - 1)
    upper = np.maximum(high[k, i], under * 1.001)
    s = np.clip((scale(z) - scale(under)) / (scale(upper) - scale(under)), 0, 1)
    return [np.where(direct, x[k - 1, i], x100) * (1 - s) + x[k, i] * s for x, x100 in zip(wind, at100, strict=True)]


def form_drag(sd: np.ndarray, high: np.ndarray, wind: tuple, at100: tuple, z0: np.ndarray, sp, t, scale=np.log) -> list:
    """The turbulent orographic form drag's stress on the ground, east and north, N/m2, at points."""
    total = [np.zeros(len(sd)), np.zeros(len(sd))]
    for low, top in pairwise(LAYERS):
        z = 0.5 * (low + top)
        x = wind_at(z, high, wind, at100, z0, scale)
        rho = sp / (RD * t) * np.exp(-z * G0 / (RD * t))
        size = rho * TOFD * sd**2 * np.exp(-((z / 1500) ** 1.5)) * z**-1.2 * np.hypot(*x) * (top - low)
        total = [s + size * c for s, c in zip(total, x, strict=True)]
    return total


class Ground:
    """The fields that do not change: the sub-grid terrain, and where the mountains are."""

    def __init__(self, ds: xr.Dataset):
        fixed = {k: np.nan_to_num(ds[v].isel(time=1_000_000).values.astype(float)) for k, v in gwd_drag.STATIC.items()}
        self.hills = fixed["mu"] > gwd_drag.LAND_SD
        self.shape = [fixed[k][self.hills] for k in gwd_drag.STATIC]
        sd = np.nan_to_num(ds[FILTERED].isel(time=1_000_000).values.astype(float))
        self.small = sd > SIZES[0]
        self.sd = sd[self.small]
        self.bins = np.digitize(self.sd, SIZES[1:-1])
        self.area = np.broadcast_to(COS[:, None], H.shape)[self.small]
        self.near = near_mountains()
        self.land = ds["land_sea_mask"].isel(time=1_000_000).values > 0.5

    @staticmethod
    def spread(x: np.ndarray, where: np.ndarray) -> np.ndarray:
        full = np.zeros(H.shape)
        full[where] = x
        return full


def stresses(cube: dict, flat: dict, levels: np.ndarray, g: Ground) -> tuple[dict, np.ndarray, np.ndarray]:
    """Eastward stresses on the ground (N/m2), the vectors of roughness, form drag and scheme, and what the check on the
    form drag needs."""
    at = [int(np.where(levels == p)[0][0]) for p in gwd_drag.LEVELS]
    column = [cube[k][at][:, g.hills].astype(float) for k in ("u", "v", "t")]
    blocked, wave = gwd_drag.stress(*column, flat["sp"][g.hills], *g.shape)

    s = g.small
    up = np.argsort(-levels)
    up = up[levels[up] >= 300]
    high = cube["phi"][up][:, s] / G0 - H[s]
    wind = tuple(cube[k][up][:, s].astype(float) for k in "uv")
    at100 = tuple(flat[k][s] for k in ("u100", "v100"))
    z0 = np.clip(flat["z0"][s], 1e-4, 5.0)
    first = (high <= 100).sum(0).clip(0, len(up) - 1)
    t = cube["t"][up][:, s][first, np.arange(s.sum())].astype(float)
    form = form_drag(g.sd, high, wind, at100, z0, flat["sp"][s], t)

    # along the wind at 100 m: ERA5's turbulent stress, the form drag and a neutral stress on the roughness
    speed = np.hypot(*at100) + 1e-6
    along = [(x * at100[0] + y * at100[1]) / speed for x, y in ((flat["tx"][s], flat["ty"][s]), form)]
    neutral = flat["sp"][s] / (RD * t) * (KARMAN / np.log(100 / z0)) ** 2 * speed**2
    X = np.stack([*along, neutral, np.ones_like(neutral)])
    check = np.zeros((len(SIZES) - 1, 4, 4))
    for i in range(4):
        for j in range(4):
            check[:, i, j] = np.bincount(g.bins, X[i] * X[j] * g.area, len(SIZES) - 1)
    form = [g.spread(x, s) for x in form]
    vectors = np.stack([[flat["tx"] - form[0], flat["ty"] - form[1]], form, [flat["gx"], flat["gy"]]])
    maps = {
        "turbulent": flat["tx"],
        "form": form[0],
        "scheme": flat["gx"],
        "blocked": g.spread(blocked, g.hills),
        "wave": g.spread(wave, g.hills),
    }
    return maps, vectors, check


def fluxes(cube: dict, sp: np.ndarray, near: np.ndarray) -> dict:
    """The resolved waves' fluxes on LEVELS; cube holds those levels only. Under the ground nothing moves."""
    air = np.array(LEVELS)[:, None, None] * 100.0 < sp
    f = {k: spectrum(np.where(air, cube[k], 0) if k == "w" else cube[k]) for k in cube}
    out = {"bands": -by_wavelength(f["u"], f["w"]) / G0 * WEIGHT * H.shape[1]}
    point = []
    for km in CUTS:
        u, w = (np.where(air, shorter(f[k], km), 0) for k in "uw")
        m = -u * w / G0
        point.append((m * near).sum(-1))
        if km == CUTS[WAVES] and "phi" in f:
            v, phi = (np.where(air, shorter(f[k], km), 0) for k in ("v", "phi"))
            work = -((cube["u"] - u) * m - (cube["v"] - v) * v * w / G0)
            energy = -phi * w / G0
            out["energy"] = np.stack([(x * where).sum(-1) * AREA for where in (near, ~near) for x in (energy, work)])
        if km == CUTS[WAVES]:
            out["map"] = blocks(m[[LEVELS.index(p) for p in MAPPED]])
    out["near"] = np.stack(point) * WEIGHT
    return out


def day(ds: xr.Dataset, levels: np.ndarray, start: int, g: Ground) -> dict:
    """The four times of a day, and the fluxes of the day's mean fields."""
    keep = [int(np.where(levels == p)[0][0]) for p in LEVELS]
    rows, mean = [], {}
    for hour in HOURS:

        def read(name, i=start + hour):
            return np.asarray(ds[name].isel(time=i).values, np.float32)

        with ThreadPoolExecutor(6) as pool:
            got = dict(zip([*CUBES, *SURFACE], pool.map(read, [*CUBES.values(), *SURFACE.values()]), strict=True))
        flat = {k: np.nan_to_num(got[k].astype(float)) for k in SURFACE}
        maps, vectors, check = stresses({k: got[k] for k in CUBES}, flat, levels, g)
        cube = {k: got[k][keep] for k in ("u", "v", "w", "phi")}
        assert all(np.isfinite(x).all() for x in cube.values()), f"missing values at hour {hour}"
        row = fluxes(cube, flat["sp"], g.near)
        row["mountain"] = parts(flat["sp"])
        row["stress"] = np.stack([-m.sum(1) * WEIGHT for m in maps.values()])
        row["stress_map"] = np.stack([blocks(m) for m in maps.values()])
        row["check"] = check
        rows.append(row)
        for k, x in (("u", cube["u"]), ("w", cube["w"]), ("sp", flat["sp"]), ("vectors", vectors)):
            mean[k] = mean.get(k, 0) + x / len(HOURS)
    still = fluxes({k: mean[k] for k in "uw"}, mean["sp"], g.near)
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    # how strong each stress is over land, whatever its direction, as Sandu et al. (2016) show it
    out["size"] = ((np.hypot(*np.moveaxis(mean["vectors"], 1, 0)) * g.land).sum(-1) * COS)[None]
    return out | {f"still_{k}": v[None] for k, v in still.items()}


SUMMED = ("map", "still_map", "stress_map", "check")  # kept as means over the span, not time by time


def run(a: argparse.Namespace) -> None:
    ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})
    levels = ds.level.values.astype(int)
    hours = ds.indexes["time"]
    g = Ground(ds)
    done, total, t0 = [], {}, time.time()
    days = pd.date_range(a.start, a.end, freq=f"{a.step}D")
    for d in days:
        r = day(ds, levels, hours.get_loc(d), g)
        for k in SUMMED:
            total[k] = total.get(k, 0) + r.pop(k).mean(0) / len(days)
        done.append(r)
        print(f"{d:%Y-%m-%d}, {time.time() - t0:.0f} s", flush=True)
    out = {k: np.concatenate([r[k] for r in done]).astype(np.float32) for k in done[0]}
    np.savez_compressed(
        a.out, days=days.to_numpy("datetime64[D]"), share=g.near.mean(1), land=g.land.sum(1) * COS, **out, **total
    )


def combine(a: argparse.Namespace) -> None:
    """The spans one after another, and the latitudes added up into two-degree belts."""
    files = [np.load(f) for f in sorted(Path(a.parts).rglob("*.npz"), key=lambda f: np.load(f)["days"][0])]
    n = [len(f["days"]) for f in files]
    out = {"days": np.concatenate([f["days"] for f in files]), "share": files[0]["share"], "land": files[0]["land"]}
    for k in files[0].files:
        if k in SUMMED:
            out[k] = np.average([f[k] for f in files], axis=0, weights=n).astype(np.float32)
        elif k not in out:
            x = np.concatenate([f[k] for f in files])
            if k == "mountain":
                x = np.moveaxis(x, 1, -1)
            # a row on the edge of two belts goes half to each; the poles weigh nothing
            belts = [x[..., i + 1 : i + 8].sum(-1) + 0.5 * (x[..., i] + x[..., i + 8]) for i in range(0, 720, 8)]
            out[k] = np.stack(belts, -1).astype(np.float32)
    np.savez_compressed(a.out, levels=LEVELS, edges=EDGES, cuts=CUTS, sizes=SIZES, **out)
    print(f"{len(out['days'])} days, {Path(a.out).stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--step", type=int, default=1, help="days between the days taken")
    p.add_argument("--out", required=True)
    p.set_defaults(do=run)
    p = sub.add_parser("combine")
    p.add_argument("--parts", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(do=combine)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
