#!/usr/bin/env python3
"""Does the stratosphere send waves back that change the weather below? Twin runs of a dry dynamical core from real states.

    python wave_twins.py run --dates 1979-01-05,1985-01-20 --out out/        one file a start date
    python wave_twins.py test                                               a balanced jet, for speed and stability

The core is dinosaur's primitive equations (T42, 40 sigma layers to 0.3 hPa), started from ERA5 (public ARCO store, 37 levels
to 1 hPa). Every run has surface friction, a slow return to its starting temperature and a layer above 1 hPa that absorbs
waves, so that the lid sends nothing back. The twins differ in one thing only, where else waves are absorbed:
        free    nowhere
        a10     above about 10 hPa
        a30     above about 30 hPa
Absorbing relaxes what departs from the zonal mean to nothing in half a day; the zonal mean stays free. "free" minus "a30" is
then what the waves that would have come back from above 30 hPa do.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import coordinate_systems, held_suarez, scales, sigma_coordinates, spherical_harmonic, time_integration
from dinosaur import primitive_equations as pe

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
DAYS, STEP_MIN = 14, 10
TWINS = {"free": None, "a10": 10.0, "a30": 30.0}
KEEP = {"z500": 500.0, "z100": 100.0, "z10": 10.0}
U = scales.units
SPECS = pe.PrimitiveEquationsSpecs.from_si()
EDGES = np.r_[0, np.geomspace(5e-4, 0.1, 19), np.linspace(0.1, 1, 22)[1:]]
COORDS = coordinate_systems.CoordinateSystem(
    horizontal=spherical_harmonic.Grid.T42(), vertical=sigma_coordinates.SigmaCoordinates(EDGES)
)
GRID, SIGMA = COORDS.horizontal, COORDS.vertical.centers
T_REF = np.full(len(SIGMA), 250.0)
G, R = 9.80665, 287.05


def nd(x, unit: str):
    return np.asarray(SPECS.nondimensionalize(x * U(unit)), "float32")


# --------------------------------------------------------------------------------------------------------- start ---
def smooth(x: np.ndarray) -> np.ndarray:
    """0.25-degree fields (..., lat, lon) averaged over 11 by 11 points, about a T42 box."""
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(uniform_filter1d(x, 11, axis=-1, mode="wrap"), 11, axis=-2, mode="nearest")


def era5(date: str) -> dict:
    """The state of 00Z on the core's grid: u, v, t on pressure levels, surface pressure and height."""
    import xarray as xr
    from scipy.interpolate import RegularGridInterpolator

    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"}, consolidated=True).sel(time=f"{date}T00")
    lat = np.rad2deg(np.arcsin(GRID.nodal_axes[1]))
    lon = np.rad2deg(GRID.nodal_axes[0]) % 360
    points = np.stack(np.meshgrid(lon, lat, indexing="ij"), -1)
    out = {"p": ds.level.values.astype(float)}
    names = {"u": "u_component_of_wind", "v": "v_component_of_wind", "t": "temperature", "ps": "surface_pressure",
             "phis": "geopotential_at_surface"}  # fmt: skip
    for k, name in names.items():
        for attempt in range(4):
            try:
                x = ds[name].values.astype("float64")
                break
            except Exception:  # noqa: BLE001  (a storage hiccup)
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit(f"{date}: {name} could not be read")
        x = smooth(x)[..., ::-1, :]
        x = np.concatenate([x, x[..., :1]], -1)
        axes = (np.linspace(-90, 90, x.shape[-2]), np.linspace(0, 360, x.shape[-1]))
        flat = np.moveaxis(x.reshape(-1, *x.shape[-2:]), 0, -1)
        y = np.moveaxis(RegularGridInterpolator(axes, flat)(points[..., ::-1]), -1, 0)
        out[k] = y if x.ndim == 3 else y[0]
        if not np.isfinite(out[k]).all():
            raise SystemExit(f"{date}: {k} has missing values")
    return out


def state(f: dict) -> tuple[pe.State, np.ndarray]:
    """ERA5 on pressure levels -> the core's spectral state and its orography."""
    p = SIGMA[:, None, None] * f["ps"][None] / 100
    lp, x = np.log(f["p"]), np.log(p)
    k = np.clip(np.searchsorted(lp, x) - 1, 0, len(lp) - 2)
    w = np.clip((x - lp[k]) / (lp[k + 1] - lp[k]), 0, 1)

    def on_sigma(a):
        return np.take_along_axis(a, k, 0) * (1 - w) + np.take_along_axis(a, k + 1, 0) * w

    u, v, t = (on_sigma(f[q]) for q in "uvt")
    vor, div = spherical_harmonic.uv_nodal_to_vor_div_modal(GRID, nd(u, "m/s"), nd(v, "m/s"))
    s = pe.State(
        vorticity=vor,
        divergence=div,
        temperature_variation=GRID.to_modal(nd(t - T_REF[:, None, None], "K")),
        log_surface_pressure=GRID.to_modal(np.log(nd(f["ps"], "Pa"))[None]),
    )
    return s, np.asarray(pe.truncated_modal_orography(nd(f["phis"] / G, "m"), COORDS))


# ----------------------------------------------------------------------------------------------------------- run ---
class Forcing(held_suarez.HeldSuarezForcing):
    """Held and Suarez's surface friction; temperature returns to that of the start in 20 days."""

    def __init__(self, start: pe.State):
        super().__init__(COORDS, SPECS, nd(T_REF, "K"))
        self.start, self.rate = start.temperature_variation, float(SPECS.nondimensionalize(1 / (20 * U.day)))

    def explicit_terms(self, state: pe.State) -> pe.State:
        aux = pe.compute_diagnostic_state(state=state, coords=COORDS)
        drag = jax.tree.map(lambda x: GRID.to_modal(-self.kv() * x / GRID.cos_lat**2), aux.cos_lat_u)
        return pe.State(
            vorticity=GRID.curl_cos_lat(drag),
            divergence=GRID.div_cos_lat(drag),
            temperature_variation=-self.rate * (state.temperature_variation - self.start),
            log_surface_pressure=jnp.zeros_like(state.log_surface_pressure),
        )


def absorber(top: float | None, dt_days: float):
    """The factor a step leaves of each spectral coefficient, (layer, order, degree); 1 for the zonal mean."""
    hpa = SIGMA * 1000
    rate = 2.0 * np.clip(np.log(2 / hpa) / np.log(4), 0, 1)  # per day: from 2 hPa, full at 0.5
    if top is not None:
        rate = np.maximum(
            rate, 2.0 * np.clip(np.log(2 * top / hpa) / np.log(4), 0, 1)
        )  # half at `top`, full at half of it
    waves = (np.asarray(GRID.modal_axes[0]) != 0)[None, :, None]
    return jnp.asarray(np.where(waves, np.exp(-rate * dt_days)[:, None, None], 1.0), "float32")


def heights(s: pe.State, orography) -> dict:
    """Heights (m) and 850 hPa temperature (K), hydrostatic from the layers' temperatures."""
    t = T_REF[:, None, None] + GRID.to_nodal(s.temperature_variation) * SPECS.dimensionalize(1.0, U("K")).m
    below = np.r_[np.log(EDGES[2:] / EDGES[1:-1]), 0.0][:, None, None]  # of the layer beneath, from its top to its base
    half = np.log(EDGES[1:] / SIGMA)[:, None, None]  # from a layer's middle to its base
    lower = jnp.concatenate([t[1:], t[-1:]]) * below
    z = GRID.to_nodal(orography) * SPECS.dimensionalize(1.0, U("m")).m
    z = z + R / G * (jnp.cumsum(lower[::-1], 0)[::-1] + t * half)
    logp = jnp.log(SIGMA)[:, None, None] + GRID.to_nodal(s.log_surface_pressure)
    at = jax.vmap(jax.vmap(jnp.interp, (None, 1, 1)), (None, 1, 1))

    def level(a, hpa):
        return at(jnp.log(jnp.asarray(nd(hpa * 100, "Pa"))), logp.transpose(0, 2, 1), a.transpose(0, 2, 1)).T

    return {k: level(z, h) for k, h in KEEP.items()} | {"t850": level(t, 850.0)}


def twins(s0: pe.State, orography, days: int = DAYS) -> dict:
    dt = float(SPECS.nondimensionalize(STEP_MIN * U.minute))
    core = pe.PrimitiveEquations(nd(T_REF, "K"), orography, COORDS, SPECS)
    ode = time_integration.compose_equations([core, Forcing(s0)])
    step = time_integration.imex_rk_sil3(ode, dt)
    diffusion = time_integration.horizontal_diffusion_step_filter(
        GRID, dt, float(SPECS.nondimensionalize(0.1 * U.day)), order=4
    )

    def absorb(factor):
        def f(_, s):
            return s.replace(
                vorticity=s.vorticity * factor,
                divergence=s.divergence * factor,
                temperature_variation=s.temperature_variation * factor,
            )

        return f

    @jax.jit
    def go(s, factor):
        one = time_integration.step_with_filters(step, [diffusion, absorb(factor)])
        run = time_integration.trajectory_from_step(
            one, days, 24 * 60 // STEP_MIN, post_process_fn=lambda x: heights(x, orography)
        )
        return run(s)[1]

    first = {k: np.asarray(v)[None] for k, v in heights(s0, orography).items()}
    out = {}
    for name, top in TWINS.items():
        r = go(s0, absorber(top, STEP_MIN / 1440))
        out[name] = {k: np.concatenate([first[k], np.asarray(v)]).transpose(0, 2, 1) for k, v in r.items()}
        if not np.isfinite(out[name]["z500"]).all():
            raise SystemExit(f"{name}: the run blew up")
    return out


def save(path: Path, runs: dict) -> None:
    """Northern Hemisphere only: "free" whole, the others as what "free" has more, which loses nothing in half precision."""
    lat = np.rad2deg(np.arcsin(GRID.nodal_axes[1]))
    north = lat > 0
    out = {f"free_{k}": v[:, north].astype("float32") for k, v in runs["free"].items()}
    for name in ("a10", "a30"):
        out |= {f"{name}_{k}": (runs["free"][k] - v)[:, north].astype("float16") for k, v in runs[name].items()}
    np.savez_compressed(path, lat=lat[north], lon=np.rad2deg(GRID.nodal_axes[0]), **out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "test"))
    ap.add_argument("--dates", default="")
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--out", type=Path, default=Path("out"))
    a = ap.parse_args()
    if a.cmd == "test":
        lon, sinlat = np.meshgrid(*GRID.nodal_axes, indexing="ij")
        p = np.array([1, 3, 10, 30, 100, 200, 300, 500, 700, 850, 1000.0])
        jet = np.array([50, 45, 40, 30, 20, 30, 28, 18, 10, 6, 3.0])[:, None, None]
        u = jet * np.sin(2 * np.arcsin(sinlat)) ** 2 * (1 + 0.2 * np.cos(2 * lon))
        t = np.array([260, 245, 228, 220, 212, 218, 230, 255, 275, 283, 290.0])[:, None, None] - 0 * u
        f = {"p": p, "u": u, "v": 0 * u, "t": t, "ps": np.full(lon.shape, 1e5), "phis": 0 * lon}
        t0 = time.time()
        r = twins(*state(f), days=a.days)
        print({k: (float(v["z500"][-1].min().round()), float(v["z500"][-1].max().round())) for k, v in r.items()})
        print(
            "start z500",
            r["free"]["z500"][0].mean().round(1),
            "a30 effect",
            np.abs(r["free"]["z500"] - r["a30"]["z500"]).max((1, 2)).round(2),
        )
        print(f"{time.time() - t0:.0f} s for {a.days} days, three runs")
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    for date in a.dates.split(","):
        t0 = time.time()
        save(a.out / f"{date}.npz", twins(*state(era5(date)), days=a.days))
        print(f"{date}: {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
