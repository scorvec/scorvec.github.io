"""The torque that horizontal diffusion puts on the atmosphere directly, from ERA5's winds: the diffusion the IFS
documentation gives for a linear grid (Cy50r1, part III, eqs. 2.58-2.60; ERA5's grid is one) applied to them on
terrain-following levels, and its angular momentum added up. Beside it, plain del-2 diffusion as strong at the smallest
wave.

'vorticity': on vorticity and divergence, as the IFS does it. 'component': on the zonal wind as if it were a scalar.
'flat': the same with every column of equal mass. Needs ducc0 and the local ERA5 store (0.25 degree winds, 12 UTC: both
components in July 2026, the zonal one in 2020).

    python scripts/aambudget/diffusion_torque.py          # -> studies/momentum-budget/diffusion.json
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ducc0
import numpy as np
import xarray as xr
from momentum_terms import OUT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from localdirs import env_dir

EARTH, G, P0 = 6.371e6, 9.80665, 1e5
TRUNCATION, STEP = 639, 720.0  # ERA5's spectral truncation and time step, s
LAT = np.linspace(90, -90, 721)
LEVELS = (np.arange(20) + 0.5) / 20  # eta = p / P0 over flat ground
ABOVE = np.clip((LEVELS - 0.07) / 0.93, 1e-9, None)  # the levels follow the ground at the bottom, pressure above 70 hPa
FOLLOW, SPREAD = ABOVE**1.4, 1.4 * ABOVE**0.4 / 0.93 * (LEVELS > 0.07)  # B(eta) and dB / d(eta)
GRID = dict(geometry="CC", ntheta=721, nphi=1440)


def tendency_factors() -> dict:
    """The rate of change each diffusion gives a spherical harmonic, by degree: the smallest wave decays in six steps."""
    n = np.arange(TRUNCATION + 1)
    x = n * (n + 1) / (TRUNCATION * (TRUNCATION + 1))
    rates = {"del4": x**2 / (6 * STEP), "del2": x / (6 * STEP)}
    degree = np.concatenate([n[m:] for m in n])  # in the transforms' order
    return {k: (-r / (1 + STEP * r))[degree] for k, r in rates.items()}


def cell_areas() -> np.ndarray:
    edge = np.sin(np.deg2rad(np.r_[90, LAT[:-1] - 0.125, -90]))
    return (edge[:-1] - edge[1:]) * 2 * np.pi / 1440 * EARTH**2


def field(var: str, time: str) -> xr.DataArray:
    path = env_dir("ERA5_STORE") / "arco_0p25" / var / time[:4] / f"{var}_{time}.nc"
    with xr.open_dataset(path) as d:
        a = d[next(iter(d.data_vars))].squeeze(drop=True).load()
    lat = next(c for c in a.dims if "lat" in c)
    a = a.sortby(lat, ascending=False)
    return a.sel(level=[p for p in np.sort(a.level) if p >= 50]) if "level" in a.dims else a


def one(job: tuple) -> dict:
    """The global torque in Hadley of each diffusion at one time."""
    time, both = job
    ps = field("sp", time).values.astype(float)
    wind = [field(c, time) for c in ("u", "v")[: 1 + both]]
    logp = np.log(wind[0].level.values * 100.0)
    wind = [w.values.astype(float) for w in wind]
    lever = EARTH * np.clip(np.cos(np.deg2rad(LAT)), 0, None)[:, None] * cell_areas()[:, None]
    shape = dict(lmax=TRUNCATION, mmax=TRUNCATION, nthreads=1)
    sht, factors, out = ducc0.sht.experimental, tendency_factors(), {}
    for eta, b, db in zip(LEVELS, FOLLOW, SPREAD):
        logs = np.log(P0 * eta + b * (ps - P0))
        j = np.clip(np.searchsorted(logp, logs) - 1, 0, len(logp) - 2)
        r = np.clip((logs - logp[j]) / (logp[j + 1] - logp[j]), 0, 1)
        on_level = [
            np.take_along_axis(w, j[None], 0)[0] * (1 - r) + np.take_along_axis(w, j[None] + 1, 0)[0] * r for w in wind
        ]
        mass = {"terrain": (P0 + db * (ps - P0)) / G / len(LEVELS), "flat": P0 / G / len(LEVELS)}
        forms = {"component": (0, on_level[0][None])}
        if both:
            forms["vorticity"] = (1, np.stack([-on_level[1], on_level[0]]))  # (southward, eastward)
        for form, (spin, a) in forms.items():
            waves = sht.analysis_2d(map=a, spin=spin, geometry="CC", **shape)
            for name, factor in factors.items():
                force = sht.synthesis_2d(alm=waves * factor, spin=spin, **GRID, **shape)[-1]
                for ground, m in mass.items():
                    key = f"{name} {form} {ground}"
                    out[key] = out.get(key, 0) + float((lever * force * m).sum() / 1e18)
    return out


def main() -> None:
    store, out = env_dir("ERA5_STORE") / "arco_0p25", {}
    for year, both, every in (("2026", True, 1), ("2020", False, 2)):
        files = sorted((store / ("v" if both else "u") / year).glob("*.nc"))[::every]
        times = [f.stem[2:] for f in files if (store / "sp" / year / f"sp_{f.stem[2:]}.nc").exists()]
        with ProcessPoolExecutor(9) as pool:
            rows = list(pool.map(one, [(t, both) for t in times]))
        out[year] = {"dates": [times[0], times[-1], len(times)]}
        for k in rows[0]:
            each = np.array([r[k] for r in rows])
            out[year][k] = [float(f"{v:.3g}") for v in (each.mean(), each.min(), each.max())]
    (OUT / "diffusion.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
