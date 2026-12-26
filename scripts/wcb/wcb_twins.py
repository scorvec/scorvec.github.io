#!/usr/bin/env python3
"""What the warm conveyor belts' diabatic heating does to the 500 hPa heights: twin runs of a dry dynamical core.

The core is dinosaur's primitive equations (T85, LAYERS sigma layers) with surface friction, started from the IFS
control's own state every EVERY_H hours (wcb_flow.starts). Each start is run twice for WINDOW_H hours and one step of
the maps more: with the diabatic heating worked out from the IFS control's own ascent and humidity (wcb_flow.heating),
and with the heating inside the belts taken out. The first less the second, WINDOW_H hours on, is what the belts'
heating of the two days before has done to the flow, the changes of the flow and of the ascent that follow from it
included. The test of it is the IFS itself: the run with the heating has to end nearer to it than the run without.

    python wcb_twins.py run --states wcb_states.npz --out wcb_change.npz
    python wcb_twins.py test                                             a balanced jet, for speed and stability
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from dinosaur import coordinate_systems, held_suarez, scales, sigma_coordinates, spherical_harmonic, time_integration
from dinosaur import primitive_equations as pe

WINDOW_H, EVERY_H, HEAT_H = 48, 6, 3
STEP_MIN = 10
U = scales.units
SPECS = pe.PrimitiveEquationsSpecs.from_si()
EDGES = np.r_[0, 0.03, 0.06, np.linspace(0.1, 1, 19)]
COORDS = coordinate_systems.CoordinateSystem(
    horizontal=spherical_harmonic.Grid.T85(), vertical=sigma_coordinates.SigmaCoordinates(EDGES)
)
GRID, SIGMA = COORDS.horizontal, COORDS.vertical.centers
T_REF = np.full(len(SIGMA), 250.0)
G, R, KAPPA = 9.80665, 287.05, 2.0 / 7.0
LON, LAT = np.rad2deg(GRID.nodal_axes[0]), np.rad2deg(np.arcsin(GRID.nodal_axes[1]))


def nd(x, unit: str):
    return np.asarray(SPECS.nondimensionalize(x * U(unit)), "float32")


def on_sigma(a, p, ps):
    """A field (level, lon, lat) on the pressures p (hPa, rising) -> the core's layers, linear in ln p."""
    lp, x = np.log(p), np.log(SIGMA[:, None, None] * ps[None] / 100.0)
    k = np.clip(np.searchsorted(lp, x) - 1, 0, len(lp) - 2)
    w = np.clip((x - lp[k]) / (lp[k + 1] - lp[k]), 0, 1)
    return np.take_along_axis(a, k, 0) * (1 - w) + np.take_along_axis(a, k + 1, 0) * w


def state(f, p, oro):
    """u, v, t (level, lon, lat), surface pressure (Pa) and surface height (m) -> the core's spectral state."""
    u, v, t = (on_sigma(f[q].astype(float), p, f["ps"]) for q in "uvt")
    vor, div = spherical_harmonic.uv_nodal_to_vor_div_modal(GRID, nd(u, "m/s"), nd(v, "m/s"))
    s = pe.State(
        vorticity=vor,
        divergence=div,
        temperature_variation=GRID.to_modal(nd(t - T_REF[:, None, None], "K")),
        log_surface_pressure=GRID.to_modal(np.log(nd(f["ps"], "Pa"))[None]),
    )
    return s, np.asarray(pe.truncated_modal_orography(nd(oro, "m"), COORDS))


class Forcing(held_suarez.HeldSuarezForcing):
    """Held and Suarez's surface friction, and a given diabatic heating (spectral, of the temperature)."""

    def __init__(self, heat):
        super().__init__(COORDS, SPECS, nd(T_REF, "K"))
        self.heat = heat

    def explicit_terms(self, state):
        aux = pe.compute_diagnostic_state(state=state, coords=COORDS)
        drag = jax.tree.map(lambda x: GRID.to_modal(-self.kv() * x / GRID.cos_lat**2), aux.cos_lat_u)
        return pe.State(
            vorticity=GRID.curl_cos_lat(drag),
            divergence=GRID.div_cos_lat(drag),
            temperature_variation=self.heat,
            log_surface_pressure=jnp.zeros_like(state.log_surface_pressure),
        )


def absorbed(dt_days):
    """What a step leaves of each layer's waves: those that reach the top two layers go in half a day."""
    waves = (np.asarray(GRID.modal_axes[0]) != 0)[None, :, None]
    rate = np.where(SIGMA < 0.06, 2.0, 0.0)[:, None, None]
    return jnp.asarray(np.where(waves, np.exp(-rate * dt_days), 1.0), "float32")


def z500(s, oro):
    """The 500 hPa height (m; lon, lat), hydrostatic from the layers' temperatures."""
    t = T_REF[:, None, None] + GRID.to_nodal(s.temperature_variation) * SPECS.dimensionalize(1.0, U("K")).m
    below = np.r_[np.log(EDGES[2:] / EDGES[1:-1]), 0.0][:, None, None]  # of the layer beneath, from its top to its base
    half = np.log(EDGES[1:] / SIGMA)[:, None, None]  # from a layer's middle to its base
    lower = jnp.concatenate([t[1:], t[-1:]]) * below
    z = GRID.to_nodal(oro) * SPECS.dimensionalize(1.0, U("m")).m
    z = z + R / G * (jnp.cumsum(lower[::-1], 0)[::-1] + t * half)
    logp = jnp.log(SIGMA)[:, None, None] + GRID.to_nodal(s.log_surface_pressure)
    at = jax.vmap(jax.vmap(jnp.interp, (None, 1, 1)), (None, 1, 1))
    return at(jnp.log(jnp.asarray(nd(5e4, "Pa"))), logp.transpose(0, 2, 1), z.transpose(0, 2, 1)).T


@jax.jit
def go(s, oro, heat):
    """The state s run through every HEAT_H hours' heating (interval, layer, spectral) -> its 500 hPa height at the
    start and after each interval."""
    dt = float(SPECS.nondimensionalize(STEP_MIN * U.minute))
    core = pe.PrimitiveEquations(nd(T_REF, "K"), oro, COORDS, SPECS)
    diffusion = time_integration.horizontal_diffusion_step_filter(
        GRID, dt, float(SPECS.nondimensionalize(0.05 * U.day)), order=4
    )
    keep = absorbed(STEP_MIN / 1440)

    def absorb(_, x):
        return x.replace(
            vorticity=x.vorticity * keep,
            divergence=x.divergence * keep,
            temperature_variation=x.temperature_variation * keep,
        )

    def interval(x, h):
        ode = time_integration.compose_equations([core, Forcing(h)])
        one = time_integration.step_with_filters(time_integration.imex_rk_sil3(ode, dt), [diffusion, absorb])
        x = jax.lax.scan(lambda y, _: (one(y), None), x, None, length=60 * HEAT_H // STEP_MIN)[0]
        return x, z500(x, oro)

    return jnp.concatenate([z500(s, oro)[None], jax.lax.scan(interval, s, heat)[1]])


def heat_of(theta_dot, p, lat, lon, ps):
    """d(theta)/dt (K/s; time, level, lat, lon) on the pressures p (hPa, rising) -> each interval's spectral heating
    of the temperature, the mean of its two ends."""
    from scipy.ndimage import map_coordinates

    wrap = np.concatenate([theta_dot, theta_dot[..., :1]], -1) * ((p / 1000.0) ** KAPPA)[None, :, None, None]
    y, x = np.meshgrid(LAT, LON)
    at = [(y - lat[0]) / (lat[1] - lat[0]), ((x - lon[0]) % 360.0) / (lon[1] - lon[0])]
    inside = (y >= lat[0]) & (y <= lat[-1] + 1.0)
    out = []
    for f in wrap:
        g = np.stack([map_coordinates(a, at, order=1, mode="nearest") * inside for a in f])
        out.append(np.asarray(GRID.to_modal(nd(on_sigma(g, p, ps), "K/s"))))
    return np.stack([0.5 * (a + b) for a, b in pairwise(out)])


def to_degrees(z, lat, lon):
    """A field of the core (lon, lat) on the maps' 1 degree grid."""
    from scipy.interpolate import RectBivariateSpline

    f = np.concatenate([z[-3:], z, z[:3]])
    x = np.concatenate([LON[-3:] - 360, LON, LON[:3] + 360])
    return RectBivariateSpline(x, LAT, f, kx=3, ky=3)(np.sort(lon % 360.0), lat)[np.argsort(np.argsort(lon % 360.0))].T


def run(states, out, part=(1, 1)):
    with np.load(states) as z:
        d = {k: z[k] for k in z.files}
    lat, lon, p, ph = d["lat"], d["lon"], d["p"], d["ph"]
    region = (lat >= 25) & (lat <= 70)
    w = np.cos(np.deg2rad(lat[region]))[:, None] * np.ones(lon.size)
    west = np.broadcast_to((lon >= -170) & (lon <= -40), w.shape)
    n = WINDOW_H // HEAT_H + 1
    change, table = {}, []
    for i, h in list(enumerate(d["start"].tolist()))[part[0] - 1 :: part[1]]:
        t0 = time.time()
        f = {k: d[k][i] for k in ("u", "v", "t", "ps")}
        s, oro = state(f, p, d["oro"])
        k = int(np.flatnonzero(d["hour"] == h)[0])
        both = [heat_of(d[x][k : k + n + 1], ph, lat, lon, f["ps"]) for x in ("heat", "rest")]
        a, b = (np.asarray(go(s, oro, x)) for x in both)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise SystemExit(f"start {h} h: the run blew up")
        for m in (n - 1, n):
            at = h + HEAT_H * m
            if at in d["map_hour"]:
                one, two, true = (
                    to_degrees(a[m], lat, lon),
                    to_degrees(b[m], lat, lon),
                    d["z500"][d["map_hour"] == at][0],
                )
                change[at] = one - two
                off = [x[region] - true[region] for x in (one, two)]
                far = np.abs(change[at][region]) >= 20
                err = [
                    float(np.sqrt(np.average(x[c] ** 2, weights=w[c]))) if c.any() else np.nan
                    for c in (west, far)
                    for x in off
                ]
                table.append([at, *(round(x, 1) for x in err)])
                print(f"  hour {at:3d}: 500 hPa error with and without the belts' heating {err[0]:.0f}, {err[1]:.0f} m over North "
                      f"America, {err[2]:.0f}, {err[3]:.0f} m where it changes 20 m or more; change {change[at].min():+.0f} to "
                      f"{change[at].max():+.0f} m; {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    hrs = sorted(change)
    np.savez_compressed(
        out,
        hours=np.array(hrs),
        change=np.stack([change[h] for h in hrs]).astype("float32"),
        check=json.dumps(sorted(table)),
    )


def test():
    lon, lat = np.meshgrid(LON, LAT, indexing="ij")
    p = np.array([10, 50, 100, 200, 300, 500, 700, 850, 1000.0])
    jet = np.array([10, 15, 20, 30, 28, 18, 10, 6, 3.0])[:, None, None]
    u = jet * np.sin(2 * np.deg2rad(lat)) ** 2
    t = np.array([228, 220, 212, 218, 230, 255, 275, 283, 290.0])[:, None, None] - 0 * u
    f = {"u": u, "v": 0 * u, "t": t, "ps": np.full(lon.shape, 1e5)}
    s, oro = state(f, p, 0 * lon)
    la, lo = np.arange(-7.0, 91.0), np.arange(-180.0, 180.0)
    far = np.hypot(la[:, None] - 45, (lo - 0) * np.cos(np.pi / 4))
    lev = np.exp(-(((p - 500) / 200) ** 2))
    q = 15 / 86400 * lev[None, :, None, None] * np.exp(-((far / 5) ** 2)) * np.ones((18, 1, 1, 1))
    t0 = time.time()
    a, b = (np.asarray(go(s, oro, heat_of(x, p, la, lo, f["ps"]))) for x in (q, 0 * q))
    print(f"{time.time() - t0:.0f} s for a pair of {HEAT_H * 17} h")
    z = to_degrees(a[-1] - b[-1], la, lo)
    j, i = np.unravel_index(z.argmax(), z.shape)
    print("15 K a day at 45N 0E: highest", z.max().round(1), "m at", la[j], lo[i], "lowest", z.min().round(1))
    area = np.broadcast_to(np.cos(np.deg2rad(LAT)), b[0].shape)
    drift = [np.average(x - b[0], weights=area).round(1) for x in b[[1, 8, -1]]]
    print("the mean height's drift after 3, 24 and 51 h without heating:", drift, "m")
    assert np.isfinite(a).all() and abs(drift[-1]) < 15 and z.max() > 5


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test")
    s = sub.add_parser("run")
    s.add_argument("--states", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--part", default="1/1", help="k/n: every n-th start from the k-th")
    a = ap.parse_args()
    if a.cmd == "test":
        test()
    else:
        run(a.states, a.out, tuple(int(x) for x in a.part.split("/")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
