#!/usr/bin/env python3
"""What the warm conveyor belts do to the 500 hPa flow, over North America every STEP_H hours to day 6 (IFS control).

DATA. The 00 UTC run of the IFS control (ECMWF open data, stream oper, Google Cloud mirror only) on LEV: wind,
vertical velocity, temperature and humidity, with sea-level pressure, surface pressure and precipitation, 3-hourly to
144 h and 6-hourly to END_H, each 0.25 degree field averaged to 1 degree (wcb_fc.box_mean). The BACK_H hours before the
run are the 3 and 6 h forecasts of the runs before it, so the first map already holds two days of history.

BELTS. Air parcels start every START_H hours below 800 hPa over every 1 degree column of START_LAT and are carried 48 h
through the forecast winds, vertical motion included (`carry`). A parcel that rises RISE within the 48 h is in a warm
conveyor belt, the definition of the trajectory climatologies (Madonna et al. 2014).

HEATING. Where air near saturation rises, its vapour condenses at the rate the moist adiabat gives; that heating
(`heating`) is kept within MASK_CELLS of a belt's rising parcels, and is compared with the run's own precipitation
there (the log's first check).

EFFECT ON THE HEIGHTS. wcb_twins.py runs a dry dynamical core from the IFS control's own states (`starts`) with that
heating and without the belts' share of it; the maps shade the difference 48 h on.

    python wcb_flow.py run --date 20261226 --out wcb_belts.npz --states wcb_states.npz
    python wcb_flow.py render --belts wcb_belts.npz --change part1.npz part2.npz --out-dir out
"""

from __future__ import annotations

import pyproj  # noqa: F401  before eccodes: eckit's bundled libproj otherwise clashes (double free at exit)

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, map_coordinates

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "lib", HERE.parent / "ecmwf", HERE.parent / "ar"):
    sys.path.insert(0, str(folder))
import elias as E
import wcb_fc as W

LEV = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100])  # hPa
P = 100.0 * LEV
VARS = ("u", "v", "w", "t", "q")
STEP_H, LAST_H, END_H = 3, 144, 192  # the maps' spacing and last lead; the belts of the last map need 48 h more
BACK_H, WINDOW_H, START_H = 72, 48, 6
START_LAT, START_P = (20.0, 60.0), 100.0 * np.arange(1000, 799, -50)
RISE = 600.0e2
MASK_CELLS = 2
RH_LOW, RH_FULL = 0.75, 0.95  # of a 1 degree mean: no condensation below the first, all of it above the second
LV = 2.5e6
CORE_LEV = (10, 50, *LEV[::-1].tolist())  # hPa, the levels of the core's start
STARTS = range(-WINDOW_H, LAST_H - WINDOW_H + 1, 6)  # hours: wcb_twins.EVERY_H
SUB = 3  # sub-steps of a parcel's 3 hours
LAT, LON = E.ROWS, E.LON


# ── fetch ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def hours():
    """The hours from the run's start, STEP_H apart, that everything is worked out on."""
    return np.arange(-BACK_H, END_H + 1, STEP_H)


def source(h):
    """The run (hours from this one's start) and its step that give the hour h: this run from its start on, before it
    the 3 or 6 h forecast of an earlier one."""
    if h >= 0:
        return 0, h
    run = 6 * int(np.ceil(h / 6)) - 6
    return run, h - run


def fetched():
    return [int(h) for h in hours() if h <= 144 or h % 6 == 0]


def fetch(job):
    """One hour's fields on LAT x LON: VARS (level, ...), z500 (m), msl (hPa), sp (Pa), tp (m since the run began)."""
    import rangefetch as rf

    init, h = job
    run, step = source(h)
    at = pd.Timestamp(init) + pd.Timedelta(hours=run)
    want = [(k, int(p)) for k in VARS for p in LEV] + [("gh", 500), ("msl", 0), ("sp", 0), ("tp", 0)]
    for attempt in range(1, W.STEP_TRIES + 1):
        try:
            ((rel, idx),) = rf.oper_files(f"{at:%Y%m%d}", f"{at:%H}", "ifs", step, sources=W.SOURCES)
            have = {(e["param"], int(e["levelist"]) if e["levtype"] == "pl" else 0): e for e in idx}
            rows = rf.fetch_rows(
                rel, [have[k] for k in want], tuple(range(W.NORTH)), sources=W.SOURCES, each=W.box_mean
            )
            stack = np.stack(rows)
            n = len(LEV)
            out = {k: stack[i * n : (i + 1) * n] for i, k in enumerate(VARS)}
            z500, msl, sp, tp = stack[len(VARS) * n :]
            return h, dict(out, z500=z500, msl=msl / 100.0, sp=sp, tp=tp)
        except Exception as e:  # noqa: BLE001  a transport failure: tried again, then the run ends
            print(f"  hour {h}: attempt {attempt} failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            time.sleep(15 * attempt)
    raise SystemExit(f"hour {h} of the IFS control could not be fetched")


def core_grid(values, lat, lon):
    """A whole 0.25 degree field (rows from 90N) -> the core's T85 Gaussian grid (lon, lat from the south): the mean
    of 5 by 5 points, then linear between them."""
    from scipy.ndimage import uniform_filter1d

    f = uniform_filter1d(uniform_filter1d(np.asarray(values, float), 5, axis=1, mode="wrap"), 5, axis=0, mode="nearest")
    f = np.concatenate([f, f[:, :1]], axis=1)
    y = 4 * (90.0 - np.rad2deg(np.arcsin(np.polynomial.legendre.leggauss(128)[0])))
    x = 4 * ((np.arange(256) * 360 / 256 - lon[0]) % 360.0)
    return map_coordinates(f, np.meshgrid(y, x), order=1).astype(np.float32)


def start(job):
    """The IFS control's state at the hour h for wcb_twins: u, v, t, z (level, lon, lat) on CORE_LEV, ps (Pa)."""
    import rangefetch as rf

    init, h = job
    run, step = source(h)
    at = pd.Timestamp(init) + pd.Timedelta(hours=run)
    want = [(k, p) for k in ("u", "v", "t", "gh") for p in CORE_LEV] + [("sp", 0)]
    for attempt in range(1, W.STEP_TRIES + 1):
        try:
            ((rel, idx),) = rf.oper_files(f"{at:%Y%m%d}", f"{at:%H}", "ifs", step, sources=W.SOURCES)
            have = {(e["param"], int(e["levelist"]) if e["levtype"] == "pl" else 0): e for e in idx}
            f = np.stack(
                rf.fetch_rows(rel, [have[k] for k in want], tuple(range(W.NJ)), sources=W.SOURCES, each=core_grid)
            )
            n = len(CORE_LEV)
            return h, dict(u=f[:n], v=f[n : 2 * n], t=f[2 * n : 3 * n], z=f[3 * n : 4 * n], ps=f[-1])
        except Exception as e:  # noqa: BLE001  a transport failure: tried again, then the run ends
            print(f"  start {h}: attempt {attempt} failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            time.sleep(15 * attempt)
    raise SystemExit(f"the state at hour {h} of the IFS control could not be fetched")


def ground(z, ps):
    """The surface height (m): the height at the surface pressure, linear in ln p between the levels (below the lowest,
    by its last slope)."""
    lp, x = np.log(np.array(CORE_LEV, float)), np.log(ps / 100.0)
    k = np.clip(np.searchsorted(lp, x) - 1, 0, len(lp) - 2)
    low, high = (np.take_along_axis(z, i[None], 0)[0] for i in (k, k + 1))
    return low + (high - low) * (x - lp[k]) / (lp[k + 1] - lp[k])


def fill(got):
    """The hours fetched -> every hour of `hours`, (time, ...) by name; the 6-hourly end interpolated in time."""
    hrs, out = hours(), {}
    for k in got[0]:
        out[k] = np.stack(
            [got[h][k] if h in got else 0.5 * (got[h - STEP_H][k] + got[h + STEP_H][k]) for h in hrs.tolist()]
        )
    return out


# ── along the wind ──────────────────────────────────────────────────────────────────────────────────────────────────
def sample(field, lev, lat, lon):
    """A field (level, LAT, LON) at fractional level indices, latitudes and longitudes, linearly."""
    f = np.concatenate([field, field[..., :1]], axis=-1)
    at = np.stack([lev, np.clip(lat - LAT[0], 0, LAT.size - 1), (lon - LON[0]) % 360.0])
    return map_coordinates(f, at, order=1, mode="nearest")


def move(lat, lon, u, v, dt):
    """A position after dt seconds of the wind (u, v), over the pole if it gets there."""
    lat2 = lat + v * dt / W.METRE
    lon2 = lon + u * dt / (W.METRE * np.maximum(np.cos(np.deg2rad(lat)), 0.05))
    over = lat2 > 90.0
    return np.where(over, 180.0 - lat2, lat2), np.where(over, lon2 + 180.0, lon2)


def level_index(p):
    return np.interp(-np.log(p), -np.log(P), np.arange(P.size))


def carry(wind, k, lat, lon, p, steps):
    """Parcels from the time index k through `steps` steps of the wind {u, v, w} (time, level, LAT, LON), by the
    midpoint rule in SUB sub-steps -> lat, lon, p (steps + 1, parcel). p stays within LEV."""
    path = [(lat, lon, p)]
    dt = 3600.0 * STEP_H / SUB

    def step(n, g, there, seconds):
        """The place `seconds` on from (lat, lon, p) with the wind found `there`, g of the way from hour n to n + 1."""
        i = level_index(there[2])
        u, v, w = (sample((1 - g) * wind[x][n] + g * wind[x][n + 1], i, *there[:2]) for x in "uvw")
        return *move(lat, lon, u, v, seconds), np.clip(p + w * seconds, P[-1], P[0])

    for n in range(k, k + steps):
        for s in range(SUB):
            mid = step(n, s / SUB, (lat, lon, p), dt / 2)
            lat, lon, p = step(n, (s + 0.5) / SUB, mid, dt)
        path.append((lat, lon, p))
    return tuple(np.stack(x) for x in zip(*path))


def belts(d):
    """Every parcel in a warm conveyor belt: start (time index), lat, lon, p (parcel, 17)."""
    n = WINDOW_H // STEP_H
    row = np.flatnonzero((START_LAT[0] <= LAT) & (START_LAT[1] >= LAT))
    p0, j, i = (x.ravel() for x in np.meshgrid(START_P, row, np.arange(LON.size), indexing="ij"))
    out = []
    for k in range(0, len(hours()) - n, START_H // STEP_H):
        ok = p0 < d["sp"][k][j, i]  # above the ground
        lat, lon, p = carry(d, k, LAT[j[ok]], LON[i[ok]], p0[ok], n)
        up = p[0] - p.min(axis=0) >= RISE
        out.append((np.full(up.sum(), k), lat[:, up].T, lon[:, up].T, p[:, up].T))
    start, lat, lon, p = (np.concatenate(x) for x in zip(*out))
    return dict(start=start, lat=lat, lon=(lon + 180.0) % 360.0 - 180.0, p=p)


def rising(b):
    """(time, LAT, LON): within MASK_CELLS of a belt's parcels between 900 and 300 hPa."""
    on = np.zeros((len(hours()), LAT.size, LON.size), bool)
    t = b["start"][:, None] + np.arange(b["p"].shape[1])
    in_ = (b["p"] <= 900e2) & (b["p"] >= 300e2)
    j = np.clip(np.rint(b["lat"][in_] - LAT[0]).astype(int), 0, LAT.size - 1)
    on[t[in_], j, np.rint(b["lon"][in_] - LON[0]).astype(int) % LON.size] = True
    wide = np.concatenate([on[..., -9:], on, on[..., :9]], axis=-1)
    return binary_dilation(wide, np.ones((1, 3, 3), bool), iterations=MASK_CELLS)[..., 9:-9]


# ── heating and potential vorticity ─────────────────────────────────────────────────────────────────────────────────
def saturation(t, p):
    """Saturation specific humidity: over water above 0 C, over ice below -23 C, between them by the square of the
    way (the IFS's own mixture)."""
    water = 611.21 * np.exp(17.502 * (t - 273.16) / (t - 32.19))
    ice = 611.21 * np.exp(22.587 * (t - 273.16) / (t + 0.7))
    a = np.clip((t - 250.16) / 23.0, 0.0, 1.0) ** 2
    e = np.minimum(a * water + (1 - a) * ice, 0.5 * p)
    return 0.622 * e / (p - 0.378 * e)


def heating(t, q, w):
    """d(theta)/dt (K/s) on (level, ...): rising air near saturation condenses vapour as the moist adiabat has it."""
    p = P.reshape(-1, *[1] * (t.ndim - 1))
    qs = saturation(t, p)
    x = LV * qs / (E.RD * t)
    dtdp = E.KAPPA * t / p * (1 + x) / (1 + 0.622 * LV * x / (E.CP * t))
    dqdp = qs * (0.622 * LV / (E.RD * t**2) * dtdp - 1 / p)  # along the moist adiabat
    near = np.clip((q / qs - RH_LOW) / (RH_FULL - RH_LOW), 0.0, 1.0)
    return LV / E.CP * np.maximum(dqdp, 0.0) * np.maximum(-w, 0.0) * near * (1e5 / p) ** E.KAPPA


def thickness():
    """Each level's share of the column (Pa), the half levels midway between levels."""
    half = np.concatenate([[P[0]], 0.5 * (P[1:] + P[:-1]), [P[-1]]])
    return half[:-1] - half[1:]


# ── the run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def fit(x, y, where):
    """Correlation of two maps over `where`, weighted by area, and the slope of y on x."""
    w = np.broadcast_to(np.cos(np.deg2rad(LAT))[:, None], where.shape)[where]
    a, b = x[where], y[where]
    a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
    ab, aa, bb = (np.sum(w * m) for m in (a * b, a * a, b * b))
    return float(ab / np.sqrt(aa * bb)), float(ab / aa)


def work_out(d):
    """The fields of `fill` -> what the maps draw of the belts, and the heating for wcb_twins (the whole, and the rest
    without the belts')."""
    t0 = time.time()
    hrs = hours()
    b = belts(d)
    on = rising(b)
    print(f"  {b['start'].size:,} belt parcels, {time.time() - t0:.0f} s", flush=True)
    heat = np.stack([heating(d["t"][k], d["q"][k], d["w"][k]) for k in range(len(hrs))])
    exner = ((P / 1e5) ** E.KAPPA)[None, :, None, None]
    rain = (heat * exner * thickness()[None, :, None, None]).sum(axis=1) * E.CP / (LV * E.G) * 3600.0  # mm/h
    own = np.flatnonzero((hrs >= 0) & (hrs < LAST_H))
    model = 1000.0 * (d["tp"][own + 1] - d["tp"][own]) / STEP_H
    ours, where = 0.5 * (rain[own] + rain[own + 1]), on[own] & on[own + 1]
    r, slope = fit(ours, model, where)
    check = dict(
        rain_mm_h=[round(float(x[where].mean()), 3) for x in (ours, model)],
        rain_r=round(r, 3),
        rain_slope=round(slope, 3),
    )
    print(f"  condensation in the belts against the run's precipitation: {check}", flush=True)
    maps, used = (hrs >= 0) & (hrs <= LAST_H), (hrs >= STARTS[0]) & (hrs <= LAST_H + STEP_H)
    seen = dict(hours=hrs[maps], z500=d["z500"][maps].astype(np.float32), msl=d["msl"][maps].astype(np.float32))
    paths = dict(start=hrs[b["start"]].astype(np.int16), **{k: b[k].astype(np.float32) for k in ("lat", "lon", "p")})
    heat = heat[used][:, ::-1].astype(np.float32)
    forcing = dict(hour=hrs[used], ph=LEV[::-1].astype(float), heat=heat, rest=heat * ~on[used][:, None])
    forcing |= dict(lat=LAT, lon=LON, map_hour=hrs[maps], z500=seen["z500"])
    return dict(**seen, **paths, check=json.dumps(check)), forcing


def run(date, out, states, workers=3):
    init = pd.Timestamp(f"{date} 00:00")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        got = dict(ex.map(fetch, [(str(init), h) for h in fetched()]))
        print(f"IFS control {date} 00Z: {len(got)} hours fetched in {time.time() - t0:.0f} s", flush=True)
        begin = dict(ex.map(start, [(str(init), h) for h in STARTS]))
    print(f"  {len(begin)} starts, {time.time() - t0:.0f} s", flush=True)
    belt, forcing = work_out(fill(got))
    np.savez_compressed(out, init=np.datetime64(init, "s"), **belt)
    first = {k: np.stack([begin[h][k] for h in STARTS]) for k in ("u", "v", "t", "ps")}
    oro = np.mean([ground(begin[h]["z"], begin[h]["ps"]) for h in STARTS], axis=0)
    np.savez(states, start=np.array(STARTS), p=np.array(CORE_LEV, float), oro=oro, **first, **forcing)


# ── the maps ────────────────────────────────────────────────────────────────────────────────────────────────────────
DOMAIN = dict(at=(-97, 45), box=(-4.7, 4.7, -2.75, 2.95), towns=())
CHANGE_LEV = np.array([-120, -90, -60, -40, -20, -10, 10, 20, 40, 60, 90, 120])  # m
CLIMB = ["#0b6e4f", "#4f9d3a", "#c9b52f", "#f0932b", "#8e44ad", "#4a1d7a"]  # a parcel's colour from the surface up
CLIMB_P = (950e2, 250e2)
TAIL = 8  # steps of a parcel's way drawn behind it
APART = 320.0  # km between the ribbons that set out together
FINE = 4  # contours drawn from the 1 degree fields refined this many times


def ribbons(f):
    """The parcels drawn, of all those in belts: starts 12 h apart, APART from one another when they are half way."""
    rng = np.random.default_rng(0)
    keep = []
    half = f["lat"].shape[1] // 2
    x = np.deg2rad(np.stack([f["lat"][:, half], f["lon"][:, half]]))
    xyz = np.stack([np.cos(x[0]) * np.cos(x[1]), np.cos(x[0]) * np.sin(x[1]), np.sin(x[0])], axis=-1)
    for s in np.unique(f["start"][f["start"] % 12 == 0]):
        mine = []
        for i in rng.permutation(np.flatnonzero(f["start"] == s)):
            if not mine or (xyz[mine] @ xyz[i]).max() < np.cos(APART / 6371.0):
                mine.append(i)
        keep += mine
    return np.array(keep, int)


def finer(a):
    """A LAT x LON field over the maps' part of the world on a FINE times finer grid -> lat, lon, field."""
    j = np.arange(np.flatnonzero(LAT == 5.0)[0], LAT.size - 1 + 1e-9, 1.0 / FINE)
    i = np.arange(0.0, 200.0 + 1e-9, 1.0 / FINE)  # 180W to 20E
    at = np.meshgrid(j, i, indexing="ij")
    return LAT[0] + j, LON[0] + i, map_coordinates(a, at, order=3, mode="nearest")


def lows(msl):
    """The storms: sea-level pressure minima below 1004 hPa, deepest of the 7 degrees around -> [(lat, lon, hPa)]."""
    from scipy.ndimage import gaussian_filter, minimum_filter

    a = gaussian_filter(msl, 1.0, mode=("nearest", "wrap"))
    j, i = np.nonzero((a == minimum_filter(a, 15, mode=("nearest", "wrap"))) & (a < 1004.0))
    return [(LAT[y], LON[x], msl[y, x]) for y, x in zip(j, i) if 22 <= LAT[y] <= 75]


def frame(f, i, shown, init, out):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize, from_levels_and_colors
    from scipy.interpolate import make_interp_spline

    import arlib as A
    import house

    fig, ax = A.map_axes(DOMAIN)
    h = int(f["hours"][i])
    v = init + pd.Timedelta(hours=h)
    shades = plt.get_cmap("RdBu_r")(np.linspace(0.08, 0.92, CHANGE_LEV.size + 1))
    shades[CHANGE_LEV.size // 2, 3] = 0.0
    cmap, norm = from_levels_and_colors(CHANGE_LEV, shades, extend="both")
    lat, lon, z = finer(f["z500"][i] / 10.0)
    _, _, dz = finer(f["change"][i])
    house.land(ax, colour=house.LAND_PLAIN, sea=house.PAPER)
    pm = A.shade(ax, lon, lat, dz, CHANGE_LEV, cmap, norm, extend="both")
    cs = A.lines(ax, lon, lat, z, np.arange(480, 601, 6), colors=house.INK, linewidths=1.3, zorder=5)
    house.halo(*ax.clabel(cs, cs.levels[::2], fmt="%d", fontsize=8.5, inline=True), width=1.8)
    A.lines(ax, lon, lat, z - dz / 10.0, [528, 552, 570], colors="#b3261e", linewidths=1.5, linestyles=[(0, (5, 3))], zorder=6)  # fmt: skip
    # the belts: each parcel's last TAIL steps, coloured by its height, wider towards its present place
    climb = LinearSegmentedColormap.from_list("climb", CLIMB)
    high = Normalize(0, 1)
    pc = ccrs.PlateCarree()
    segs, col, wid, heads = [], [], [], []
    for k in shown:
        n = (h - int(f["start"][k])) // STEP_H
        if not 1 <= n < f["p"].shape[1]:
            continue
        a = max(0, n - TAIL)
        xy = ax.projection.transform_points(
            pc, f["lon"][k, a : n + 1].astype(float), f["lat"][k, a : n + 1].astype(float)
        )[:, :2]
        s = np.arange(n + 1 - a)
        fine = np.linspace(0, s[-1], 5 * s[-1] + 1)
        deg = min(3, s[-1])
        xy = make_interp_spline(s, xy, k=deg)(fine)
        up = (CLIMB_P[0] - np.interp(fine, s, f["p"][k, a : n + 1])) / (CLIMB_P[0] - CLIMB_P[1])
        segs += list(np.stack([xy[:-1], xy[1:]], axis=1))
        col += list(climb(np.clip(up[1:], 0, 1)))
        wid += list(0.5 + 2.3 * (fine[1:] + TAIL - s[-1]) / TAIL)
        heads.append((*xy[-1], *climb(np.clip(up[-1], 0, 1))))
    wid = np.array(wid)
    ax.add_collection(LineCollection(segs, colors="white", linewidths=wid + 1.3, zorder=7, capstyle="round", alpha=0.7))
    ax.add_collection(LineCollection(segs, colors=col, linewidths=wid, zorder=7.1, capstyle="round"))
    if heads:
        e = np.array(heads)
        ax.scatter(e[:, 0], e[:, 1], s=17, c=e[:, 2:], edgecolors="white", linewidths=0.7, zorder=7.2)
    house.outlines(ax)
    x0, x1, y0, y1 = (1e6 * b for b in DOMAIN["box"])
    for la, lo, hpa in lows(f["msl"][i]):
        x, y = ax.projection.transform_point(lo, la, pc)
        if x0 + 2e5 < x < x1 - 2e5 and y0 + 2e5 < y < y1 - 2e5:
            house.halo(ax.text(x, y, "L", fontsize=17, fontweight="bold", color="#b3261e", ha="center", va="center", zorder=9),
                       ax.text(x, y - 1.9e5, f"{hpa:.0f}", fontsize=9, color="#b3261e", ha="center", va="center", zorder=9))  # fmt: skip
    A.heading(
        fig,
        f"IFS control · {init:%-d %b %Y %HZ} run · hour {h}",
        f"Warm conveyor belts and the 500 hPa flow, {v:%a %-d %b %HZ}",
        "Black: 500 hPa height (dam). Shading: its change from the belts’ diabatic heating of the past two days. "
        "Dashed red: three of the lines without that heating.",
    )
    A.colour_bar(fig, pm, CHANGE_LEV, "", extend="both")
    H = fig.get_figheight()
    cax = fig.add_axes([0.62, 0.46 / H, 0.35, 0.17 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(high, climb), cax=cax, orientation="horizontal")
    at = np.array([900, 700, 500, 300])
    cb.set_ticks((CLIMB_P[0] / 100 - at) / (CLIMB_P[0] - CLIMB_P[1]) * 100, labels=[f"{x}" for x in at])
    cax.tick_params(length=0, labelsize=9.6)
    fig.text(
        0.03,
        0.78 / H,
        "500 hPa height change from diabatic heating, m",
        fontsize=10.5,
        fontweight="semibold",
        va="center",
    )
    fig.text(
        0.62,
        0.78 / H,
        "Air in the belts: pressure, hPa (rising to the right)",
        fontsize=10.5,
        fontweight="semibold",
        va="center",
    )
    fig.savefig(out, dpi=A.MAP_DPI, pil_kwargs={"quality": 78, "method": 6})
    plt.close(fig)


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def render(belt_path, change_paths, out_dir):
    f = load(belt_path)
    got = {int(h): c for p in change_paths for part in [load(p)] for h, c in zip(part["hours"], part["change"])}
    f["change"] = np.stack([got[int(h)] for h in f["hours"]])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shown = ribbons(f)
    for i in range(len(f["hours"])):
        frame(f, i, shown, pd.Timestamp(f["init"][()]), out_dir / f"F{i:02d}.webp")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--date", required=True, help="YYYYMMDD of the 00 UTC run")
    s.add_argument("--out", default="wcb_belts.npz")
    s.add_argument("--states", default="wcb_states.npz")
    s.add_argument("--workers", type=int, default=3)
    s = sub.add_parser("render")
    s.add_argument("--belts", required=True)
    s.add_argument("--change", required=True, nargs="+", help="wcb_twins.py's parts")
    s.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.cmd == "render":
        render(a.belts, a.change, a.out_dir)
    else:
        run(a.date, a.out, a.states, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
