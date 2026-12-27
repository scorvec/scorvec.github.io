#!/usr/bin/env python3
"""Does potential vorticity that fades along the flow, with no heating to explain it, mark turbulence?

Air keeps its potential vorticity (PV) unless it is heated or mixed. A thin streamer of it that thins out within hours in
dry air has been mixed away. From three hours of a GFS forecast, 3 h apart, each parcel is followed back along its surface
of potential temperature and its PV then is set against its PV now, for the cases of cases.py. All in PV units:

    pvloss3, pvloss6   the PV lost over 3 and 6 h
    pvfil              how far the PV stood out from its surroundings (SPREAD) 6 h ago: a streamer or a narrow gap
    pvfade3, pvfade6   how much less it stands out now
    pvdry6             pvfade6 in air whose humidity stayed below DRY at each hour, else 0
    pvgrad             the PV's gradient along the surface, per 100 km

    python scripts/turbulence/filaments.py --part 0 8 --severe severe --edr edr/events.npz --out cases
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cases as C
import indices as X
import numpy as np
from gdps_turb import decode, pressure
from scipy.ndimage import map_coordinates, maximum_filter, uniform_filter

HOURS = 3.0  # between the forecasts read
THETA = np.arange(284.0, 444.0, 4.0, dtype=np.float32)
SPREAD = 300.0  # km: the box round a place that is its surroundings
DRY = 70.0  # %
NAMES = ("pvloss3", "pvloss6", "pvfil", "pvfade3", "pvfade6", "pvdry6", "pvgrad")
COLUMNS = (*C.REPORT, *(f"i_{n}" for n in NAMES))


def read(run, lead, pool):
    """One forecast hour -> {u, v, t, r: (level, lat, lon)}, lat, lon."""
    level = {}
    parts = [p for p in C.gfs(run, lead, humid=True) if p[0][0] in "uvtr"]
    for (k, q), body in pool.map(lambda x: (x[0], C.get(x[1], x[2:])), parts):
        a, lat, lon = decode(body)
        j = (lat >= C.SOUTH - 1e-6) & (lat <= C.NORTH + 1e-6)
        level[k, q] = a[j]
    out = {k: np.stack([level.pop((k, q)) for q in C.LEVELS["gfs"]]) for k in "uvtr"}
    assert all(np.isfinite(a).all() for a in out.values()), "gaps in a field"
    return out, lat[j], lon


def layers(f, p, s):
    """{th, pv, u, v, r} of the layers between the levels p (Pa, falling); PV in PV units."""
    u, v = f["u"], f["v"]
    theta = f["t"] * (1e5 / p[:, None, None]).astype(np.float32) ** X.KAPPA

    def mid(a):
        return 0.5 * (a[1:] + a[:-1])

    dp = np.diff(p)[:, None, None].astype(np.float32)
    th = np.sqrt(theta[1:] * theta[:-1])
    pm = np.sqrt(p[1:] * p[:-1])[:, None, None].astype(np.float32)
    fall = th * np.diff(np.log(theta), axis=0) / (np.diff(np.log(p))[:, None, None].astype(np.float32) * pm)
    turn = mid(s.x(v) - s.y(u) + u * s.tan / X.A) + s.f
    pv = -X.G * (turn * fall - np.diff(v, axis=0) / dp * s.x(th) + np.diff(u, axis=0) / dp * s.y(th))
    return dict(th=th, pv=1e6 * pv, u=mid(u), v=mid(v), r=mid(f["r"]))


def on_theta(a, names):
    """Fields of the layers brought to the surfaces THETA, the end layers' values beyond them."""
    th = np.maximum.accumulate(a["th"] + 1e-3 * np.arange(len(a["th"]))[:, None, None], axis=0)
    out = {n: np.empty((THETA.size, *th.shape[1:]), np.float32) for n in names}
    for i, level in enumerate(THETA):
        k = np.clip((th < level).sum(0) - 1, 0, len(th) - 2)[None]
        lo, hi = np.take_along_axis(th, k, 0)[0], np.take_along_axis(th, k + 1, 0)[0]
        w = np.clip((level - lo) / (hi - lo), 0, 1)
        for n in names:
            out[n][i] = (1 - w) * np.take_along_axis(a[n], k, 0)[0] + w * np.take_along_axis(a[n], k + 1, 0)[0]
    return out


def apart(pv, s):
    """PV less its mean over the surroundings, along each surface."""
    size = [2 * round(500 * SPREAD / d) + 1 for d in (s.dy, 0.77 * s.dl)]  # rows, columns at 40 N
    return pv - uniform_filter(pv, (0, *size), mode=("nearest", "nearest", "wrap"))


def back(place, wind, before, s, seconds):
    """Where the parcels at `place` (surface, row, column) with `wind` (u, v) were: (place, their wind there)."""
    level, y, x = place
    cos = np.interp(y, np.arange(s.cos.size), s.cos[:, 0]).astype(np.float32)
    was = wind
    for _ in range(3):
        v = 0.5 * (wind[1] + was[1])
        u = 0.5 * (wind[0] + was[0])
        at = level, y - v * seconds / s.dy, x - u * seconds / (s.dl * cos)
        was = [sample(before[n], at) for n in "uv"]
    return at, was


def sample(a, at):
    level, y, x = at
    wide = np.concatenate([a, a[..., :1]], axis=-1)  # round the date line
    return map_coordinates(wide, (level, np.clip(y, 0, a.shape[1] - 1), x % a.shape[2]), order=1, mode="nearest")


def faded(now, before, s, first):
    """The indices on the layers from `first` up, from the layers now and 3 and 6 h ago."""
    a = {n: v[first:] for n, v in now.items()}
    y, x = np.meshgrid(*(np.arange(n, dtype=np.float32) for n in a["th"].shape[1:]), indexing="ij")
    level = (a["th"] - THETA[0]) / (THETA[1] - THETA[0])
    at = level, np.broadcast_to(y, level.shape), np.broadcast_to(x, level.shape)
    here = on_theta(now, ("pv",))["pv"]
    out_now = np.abs(sample(apart(here, s), at))
    grad = np.hypot(s.x(here), s.y(here))
    out = dict(pvgrad=1e5 * sample(grad, at))
    wind, wet = [a["u"], a["v"]], a["r"]
    for i, was in enumerate(before, 1):
        g = on_theta(was, ("pv", "u", "v", "r"))
        at, wind = back(at, wind, g, s, 3600 * HOURS)
        out[f"pvloss{3 * i}"] = np.maximum(sample(g["pv"], at) - a["pv"], 0)
        stood = np.abs(sample(apart(g["pv"], s), at))
        out[f"pvfade{3 * i}"] = np.maximum(stood - out_now, 0)
        wet = np.maximum(wet, sample(g["r"], at))
    return out | dict(pvfil=stood, pvdry6=np.where(wet < DRY, out["pvfade6"], 0))


def one(ahead, job):
    """An hour's rows with the indices at each -> (table, points for the ranks), as in cases.py."""
    valid, weight, rows = job
    p = 100.0 * np.array(C.LEVELS["gfs"])
    run, lead = C.forecast(valid, ahead)
    try:
        with ThreadPoolExecutor(8) as pool:
            got = [read(run, lead - h, pool) for h in (0, 3, 6)]
    except (RuntimeError, AssertionError, OSError) as err:
        print(f"  {valid}: {err}", flush=True)
        return None
    lat, lon = got[0][1:]
    s = X.Sphere(lat, lon)
    now, *before = (layers(f, p, s) for f, *_ in got)
    index = faded(now, before, s, C.FIRST)
    v = np.stack([index[n] for n in NAMES]).astype(np.float32)
    rng = np.random.default_rng(valid)
    n = round(C.POINTS * weight)
    wide = np.flatnonzero((lat >= 20) & (lat <= 62))
    chance = np.cos(np.deg2rad(lat[wide]))
    points = v[:, :, rng.choice(wide, n, p=chance / chance.sum()), rng.integers(0, lon.size, n)]
    cell = lat[1] - lat[0]
    top = maximum_filter(v, (1, 1, 3, 3), mode=("nearest", "nearest", "nearest", "wrap"))
    out = []
    for r in rows:
        k = int(np.clip(np.searchsorted(-p[C.FIRST :], -float(pressure(r["alt"]))) - 1, 0, v.shape[1] - 1))
        y, x = round((r["lat"] - lat[0]) / cell), round(r["lon"] % 360 / cell) % lon.size
        out.append((r["kind"], r["time"], r["lat"], r["lon"], r["alt"], r["value"], r["wave"], r["storm"], valid, lead, weight, k, np.nan, *top[:, k, y, x]))  # fmt: skip
    return np.array(out, np.float64).reshape(len(out), -1), points


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ahead", type=int, default=C.AHEAD, help="h: the shortest lead")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--most", type=int, help="stop after so many hours (a trial)")
    ap.add_argument("--others", type=int, default=C.OTHERS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--severe", type=Path, default=Path("severe"))
    ap.add_argument("--edr", type=Path, nargs="+", default=[Path("edr/events.npz")])
    ap.add_argument("--out", type=Path, default=Path("cases"))
    a = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        return C.gather(*C.load(a.severe, a.edr), a, lambda jobs: ex.map(partial(one, a.ahead), jobs), COLUMNS, t0)


if __name__ == "__main__":
    raise SystemExit(main())
