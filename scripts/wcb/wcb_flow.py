#!/usr/bin/env python3
"""How fast the heating in warm conveyor belts makes and destroys potential vorticity (PV), where it happens: North
America, every STEP_H hours to day 6 (IFS control); and the way the belts' air takes.

DATA. The 00 UTC run of the IFS control (ECMWF open data, stream oper, Google Cloud mirror only) on LEV: wind,
vertical velocity, temperature and humidity, with sea-level pressure, surface pressure and precipitation, 3-hourly to
144 h and 6-hourly to END_H, each 0.25 degree field averaged to 1 degree (wcb_fc.box_mean). The BACK_H hours before the
run are the 3 and 6 h forecasts of the runs before it, so the first map already has the belts that set out two days earlier.

BELTS. Air parcels start every START_H hours below 800 hPa over every 1 degree column of START_LAT and are carried 48 h
through the forecast winds, vertical motion included (`carry`). A parcel that rises RISE within the 48 h is in a warm
conveyor belt, the definition of the trajectory climatologies (Madonna et al. 2014).

HEATING. Where air near saturation rises, its vapour condenses at the rate the moist adiabat gives (`heating`); it is
compared with the run's own precipitation near the belts (the log's first check).

HEIGHTS. The heating also forces a height change, up above it and down below it (`Response`, the quasi-geostrophic
height-tendency equation with the heating as its only source); drawn with the run's own 12 h change.

PV. Heating changes the PV of the air it warms at the rate (`pv_rate`, PVU a day)
    DPV/Dt = -g [ (zeta + f) dQ/dp - dv/dp dQ/dx + du/dp dQ/dy ],   Q = d(theta)/dt,
the PV itself being the same expression with theta for Q. Most heating is in the middle troposphere, so PV is made
below it and destroyed above it. The rate is worked out from all condensation and shown within MASK_CELLS of a belt's
rising parcels. The log's second check adds it up along each parcel's way and compares that with the change of the
IFS's own PV there; friction, radiation, melting and evaporation are left out of the sum.

    python wcb_flow.py run --date 20261226 --out wcb_belts.npz
    python wcb_flow.py render --belts wcb_belts.npz --out-dir assets/sst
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
BACK_H, WINDOW_H, START_H = 48, 48, 6
START_LAT, START_P = (20.0, 60.0), 100.0 * np.arange(1000, 799, -50)
RISE = 600.0e2
MASK_CELLS = 2
RH_LOW, RH_FULL = 0.75, 0.95  # of a 1 degree mean: no condensation below the first, all of it above the second
LV = 2.5e6
UPPER, LOWER = (500, 400, 300), (925, 850, 700)  # hPa, the layers mapped: above and below the strongest heating
TEND = [int(np.flatnonzero(x == LEV)[0]) for x in (500, 300)]  # the levels of the height changes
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
    """One hour's fields on LAT x LON: VARS (level, ...), z500 and z300 (m), msl (hPa), sp (Pa), tp (m since the run began)."""
    import rangefetch as rf

    init, h = job
    run, step = source(h)
    at = pd.Timestamp(init) + pd.Timedelta(hours=run)
    want = [(k, int(p)) for k in VARS for p in LEV] + [("gh", 500), ("gh", 300), ("msl", 0), ("sp", 0), ("tp", 0)]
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
            z500, z300, msl, sp, tp = stack[len(VARS) * n :]
            return h, dict(out, z500=z500, z300=z300, msl=msl / 100.0, sp=sp, tp=tp)
        except Exception as e:  # noqa: BLE001  a transport failure: tried again, then the run ends
            print(f"  hour {h}: attempt {attempt} failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            time.sleep(15 * attempt)
    raise SystemExit(f"hour {h} of the IFS control could not be fetched")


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


def pv_rate(q, u, v):
    """-g [ (zeta + f) dq/dp - dv/dp dq/dx + du/dp dq/dy ] on (level, LAT, LON): Ertel PV (PVU) for q = theta, and
    for the heating d(theta)/dt (K/s) its PV rate (PVU/s). The pole's row is left empty."""
    lat = np.deg2rad(LAT)[:, None]
    cos = np.where(LAT[:, None] < 90.0, np.cos(lat), np.nan)

    def east(f):
        return (np.roll(f, -1, axis=-1) - np.roll(f, 1, axis=-1)) / (2 * W.METRE * cos)

    def north(f):
        return np.gradient(f, W.METRE, axis=-2)

    def down(f):
        return np.gradient(f, P, axis=0)

    zeta = east(v) - north(u * cos) / cos + 2 * 7.2921e-5 * np.sin(lat)
    return -1e6 * E.G * (zeta * down(q) - down(v) * east(q) + down(u) * north(q))


def layer(f, levels):
    """The mean of (level, ...) over some of LEV, by their share of the column."""
    k = [int(np.flatnonzero(x == LEV)[0]) for x in levels]
    return np.average(f[k], axis=0, weights=thickness()[k])


def stability(t):
    """The mean static stability -(R T / p theta) d(theta)/dp (m2 s-2 Pa-2) between levels, 30-65N, of (time, level, ...)."""
    j = (LAT >= 30) & (LAT <= 65)
    w = np.cos(np.deg2rad(LAT[j]))
    mean = np.average(t[:, :, j].mean(axis=(0, 3)), axis=1, weights=w)
    theta = mean * (1e5 / P) ** E.KAPPA
    pm, tm = 0.5 * (P[1:] + P[:-1]), 0.5 * (mean[1:] + mean[:-1])
    return -E.RD * tm / (pm * 0.5 * (theta[1:] + theta[:-1])) * np.diff(theta) / np.diff(P)


class Response:
    """The height tendency that heating alone forces in quasi-geostrophic balance, its own up- and downdraught included.

    With the rotational wind's tendency psi_t = g z_t / f, the vorticity and thermodynamic equations without
    advection give  del2(psi_t) + dG/dp = 0,  G = (f / s) (f d(psi_t)/dp + R T' / p),  T' the heating (K/s), s the
    stability, and G (f times the vertical motion) zero at the bottom and top. Solved for each zonal wavenumber north
    of the grid's first latitude, where it is zero."""

    def __init__(self, s):
        from scipy.sparse import csc_matrix, diags, identity, kron
        from scipy.sparse.linalg import splu

        lat = LAT[:-1].astype(float)  # the pole's row apart
        self.n, self.k = lat.size, P.size
        f = 2 * 7.2921e-5 * np.sin(np.deg2rad(lat))
        cos, edge = np.cos(np.deg2rad(lat)), np.cos(np.deg2rad(np.append(lat - 0.5, lat[-1] + 0.5)))
        d = W.METRE
        north = (
            diags(
                [edge[1:-1] / cos[1:], -(edge[:-1] + edge[1:]) / cos, edge[1:-1] / cos[:-1]], [-1, 0, 1], format="lil"
            )
            / d**2
        )
        dp = np.diff(P)
        down = np.zeros((self.k - 1, self.k))  # d/dp between levels
        down[np.arange(self.k - 1), np.arange(self.k - 1)] = -1 / dp
        down[np.arange(self.k - 1), np.arange(1, self.k)] = 1 / dp
        out = np.zeros((self.k, self.k - 1))  # dG/dp on levels, G zero at both ends
        out[np.arange(self.k - 1), np.arange(self.k - 1)] = 1
        out[np.arange(1, self.k), np.arange(self.k - 1)] = -1
        out /= -thickness()[:, None]
        self.f, self.out, self.s = f, out, s
        stretch = kron(diags(f**2), csc_matrix(out @ np.diag(1 / s) @ down))
        east = LON.size * np.fft.rfftfreq(LON.size)
        self.lu = []
        for m in east:
            a = north.copy()
            if m == 0:
                a[-1, -1] += edge[-1] / cos[-1] / d**2  # no flux over the pole
            a = a - diags((m / (d * np.rad2deg(1) * cos)) ** 2)
            self.lu.append(splu(csc_matrix(kron(a, identity(self.k)) + stretch)))

    def __call__(self, warm):
        """T' (level, LAT, LON) in K/s -> z_t (level, LAT, LON) in m/s."""
        pm = 0.5 * (P[1:] + P[:-1])
        g = E.RD * 0.5 * (warm[1:] + warm[:-1]) / (pm * self.s)[:, None, None]
        rhs = -np.einsum("ab,bji->aji", self.out, g)[:, :-1] * self.f[None, :, None]
        spec = np.fft.rfft(rhs, axis=-1).transpose(1, 0, 2).reshape(self.n * self.k, -1)
        got = np.stack(
            [lu.solve(x.real.copy()) + 1j * lu.solve(x.imag.copy()) for lu, x in zip(self.lu, spec.T)], axis=-1
        )
        psi = np.fft.irfft(got.reshape(self.n, self.k, -1), LON.size, axis=-1).transpose(1, 0, 2)
        z = psi * self.f[None, :, None] / E.G
        return np.concatenate([z, np.repeat(z[:, -1:].mean(axis=-1, keepdims=True), LON.size, axis=-1)], axis=1)


# ── the run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def fit(x, y, where):
    """Correlation of two maps over `where`, weighted by area, and the slope of y on x."""
    w = np.broadcast_to(np.cos(np.deg2rad(LAT))[:, None], where.shape)[where]
    a, b = x[where], y[where]
    a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
    ab, aa, bb = (np.sum(w * m) for m in (a * b, a * a, b * b))
    return float(ab / np.sqrt(aa * bb)), float(ab / aa)


def follow(b, pv, rate):
    """Along the belts' parcels: the PV they gain in the IFS's fields and the gain that `rate` (PVU/s) adds up to, by
    the hours since they set out -> {hour: (parcels, mean gain, mean sum, correlation)}."""
    n = b["p"].shape[1]
    have, adds = (np.empty(b["p"].shape) for _ in range(2))
    for i in range(n):
        at = b["start"] + i
        lev = level_index(b["p"][:, i])
        for k in np.unique(at):
            m = at == k
            where = lev[m], b["lat"][m, i], b["lon"][m, i]
            have[m, i], adds[m, i] = sample(pv[k], *where), sample(rate[k], *where)
    gain = have - have[:, :1]
    total = np.zeros_like(gain)
    total[:, 1:] = np.cumsum(0.5 * (adds[:, 1:] + adds[:, :-1]), axis=1) * 3600.0 * STEP_H
    ok = (b["lat"] > START_LAT[0]).all(axis=1) & (b["lat"] < 80.0).all(axis=1) & np.isfinite(gain + total).all(axis=1)
    out = {}
    for h in (12, 24, 36, 48):
        x, y = total[ok, h // STEP_H], gain[ok, h // STEP_H]
        out[h] = (int(ok.sum()), *(round(float(z), 2) for z in (y.mean(), x.mean(), np.corrcoef(x, y)[0, 1])))
    return out


def work_out(d):
    """The fields of `fill` -> what the maps draw, and the two checks in the log."""
    t0 = time.time()
    hrs = hours()
    b = belts(d)
    on = rising(b)
    print(f"  {b['start'].size:,} belt parcels, {time.time() - t0:.0f} s", flush=True)
    exner = ((P / 1e5) ** E.KAPPA)[:, None, None]
    heat, rate, pv = [], [], []
    for k in range(len(hrs)):
        t, u, v = (d[x][k].astype(float) for x in "tuv")
        heat.append(heating(t, d["q"][k], d["w"][k]))
        rate.append(pv_rate(heat[-1], u, v).astype(np.float32))
        pv.append(pv_rate(t / exner, u, v).astype(np.float32))
    heat, rate, pv = (np.stack(x) for x in (heat, rate, pv))
    print(f"  heating and PV, {time.time() - t0:.0f} s", flush=True)
    rain = (heat * exner[None] * thickness()[None, :, None, None]).sum(axis=1) * E.CP / (LV * E.G) * 3600.0  # mm/h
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
    check["pv"] = follow(b, pv, rate)
    for h, (n, gain, total, c) in check["pv"].items():
        print(f"  {h} h along {n:,} parcels: PV gained {gain:+.2f} PVU, from heating {total:+.2f}, r {c}", flush=True)
    j = (PROFILE[0][0] <= LAT) & (PROFILE[0][1] >= LAT)
    i = (PROFILE[1][0] <= LON) & (PROFILE[1][1] >= LON)
    part = np.ix_(j, i)
    area = np.cos(np.deg2rad(LAT[j]))[:, None]
    out = {k: [] for k in ("upper", "lower", "heat", "rate")}
    maps = np.flatnonzero((hrs >= 0) & (hrs <= LAST_H))
    for k in maps:
        near = np.where(on[k], 86400.0, np.nan)
        out["upper"].append(layer(rate[k], UPPER) * near)
        out["lower"].append(layer(rate[k], LOWER) * near)
        w = area * on[k][part]
        for name, f in (("heat", heat[k]), ("rate", rate[k])):
            out[name].append([86400.0 * np.sum(w * lev[part]) / max(w.sum(), 1e-9) for lev in f])
    out |= dict(pv300=pv[maps, int(np.flatnonzero(LEV == 300)[0])], z500=d["z500"][maps], msl=d["msl"][maps])
    # the 12 h height change centred on each hour: the model's own, and what the belts' heating alone forces
    respond = Response(stability(d["t"]))
    forced = np.stack([respond(heat[k] * on[k] * exner)[TEND] for k in range(maps[0] - 2, maps[-1] + 3)])
    w = np.array([0.5, 1, 1, 1, 0.5]) * 3600.0 * STEP_H
    for n, name in enumerate(("500", "300")):
        out["forced" + name] = np.stack([np.tensordot(w, forced[i : i + 5, n], 1) for i in range(maps.size)])
        out["change" + name] = d["z" + name][maps + 2] - d["z" + name][maps - 2]
        a, c = out["forced" + name], out["change" + name]
        for sign in (1, -1):
            m = (sign * a >= 10.0) & (LAT[:, None] >= 20)
            if m.any():
                print(f"  {name} hPa where heating forces {sign * 10:+d} m or more in 12 h: {a[m].mean():+.0f} m, the "
                      f"model's height changes {c[m].mean():+.0f} m, same sign in {100 * (sign * c[m] > 0).mean():.0f} %", flush=True)  # fmt: skip
    out |= dict(z300=d["z300"][maps])
    out |= dict(start=hrs[b["start"]], lat=b["lat"], lon=b["lon"], p=b["p"])
    return dict(hours=hrs[maps], check=json.dumps(check), **{k: np.asarray(x, np.float32) for k, x in out.items()})


def run(date, out, workers=3):
    init = pd.Timestamp(f"{date} 00:00")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        got = dict(ex.map(fetch, [(str(init), h) for h in fetched()]))
    print(f"IFS control {date} 00Z: {len(got)} hours fetched in {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out, init=np.datetime64(init, "s"), **work_out(fill(got)))


# ── the maps ────────────────────────────────────────────────────────────────────────────────────────────────────────
NAME, PATHS, RISE_NAME = "wcb_flow", "wcb_paths", "wcb_heights"
DOMAIN = dict(at=(-97, 45), box=(-4.0, 4.0, -2.75, 2.95), towns=())
PROFILE = ((22, 72), (-150, -45))  # latitudes, longitudes: where the profiles beside the map are the belts' mean
RATE_LEV = np.array([-4, -3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4])  # PVU a day
MADE_LEV = [1, 2, 4]
MADE, HEAT = "#b3261e", "#c77700"
PATHS_DOMAIN = dict(at=(-97, 45), box=(-4.7, 4.7, -2.75, 2.95), towns=())
CLIMB = ["#0b6e4f", "#4f9d3a", "#c9b52f", "#f0932b", "#8e44ad", "#4a1d7a"]  # a parcel's colour from the surface up
CLIMB_P = (950e2, 250e2)
TAIL = 8  # steps of a parcel's way drawn behind it
APART = 320.0  # km between the parcels drawn that set out together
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


def finer(a, order=3):
    """A LAT x LON field over the maps' part of the world on a FINE times finer grid -> lat, lon, field."""
    j = np.arange(np.flatnonzero(LAT == 5.0)[0], LAT.size - 1 + 1e-9, 1.0 / FINE)
    i = np.arange(0.0, 200.0 + 1e-9, 1.0 / FINE)  # 180W to 20E
    at = np.meshgrid(j, i, indexing="ij")
    return LAT[0] + j, LON[0] + i, map_coordinates(np.nan_to_num(a), at, order=order, mode="nearest")


def lows(msl):
    """The storms: sea-level pressure minima below 1004 hPa, deepest of the 7 degrees around -> [(lat, lon, hPa)]."""
    from scipy.ndimage import gaussian_filter, minimum_filter

    a = gaussian_filter(msl, 1.0, mode=("nearest", "wrap"))
    j, i = np.nonzero((a == minimum_filter(a, 15, mode=("nearest", "wrap"))) & (a < 1004.0))
    return [(LAT[y], LON[x], msl[y, x]) for y, x in zip(j, i) if 22 <= LAT[y] <= 75]


def profile(fig, box, f, i):
    """Beside the map: the belts' mean heating and PV rate over North America, against pressure."""
    import house

    ax = fig.add_axes(box)
    ax.set_facecolor("none")
    top = ax.twiny()
    ax.axvline(0, color=house.RULE, lw=1.2)
    y = LEV
    rate = f["rate"][i]
    ax.fill_betweenx(y, 0, np.minimum(rate, 0), color="#2f6fb0", alpha=0.75, lw=0)
    ax.fill_betweenx(y, 0, np.maximum(rate, 0), color=MADE, alpha=0.65, lw=0)
    top.plot(f["heat"][i], y, color=HEAT, lw=2.4)
    x = max(1.0, 1.1 * float(np.nanmax(np.abs(f["rate"]))))
    q = max(5.0, 1.1 * float(np.nanmax(f["heat"])))
    ax.set(xlim=(-x, x), ylim=(1000, 150), yticks=[1000, 850, 700, 500, 300, 200])
    top.set_xlim(-q, q)
    top.set_xticks([0, 5 * max(1, round(q / 10))])
    ax.set_ylabel("hPa", labelpad=1)
    ax.set_xlabel("PV change, PVU a day")
    top.set_xlabel("heating, K a day", color=HEAT)
    for a in (ax, top):
        a.tick_params(length=0)
        a.spines[:].set_visible(False)
    ax.grid(axis="y", color=house.RULE, lw=0.8)
    ax.set_axisbelow(True)


def label(ax, cs):
    """Every other height line's value. matplotlib fails on a line that shrinks to a point; the map then goes without the
    labels still to come."""
    import house

    try:
        ax.clabel(cs, cs.levels[::2], fmt="%d", fontsize=8.5, inline=True)
    except ValueError as e:
        print(f"  height labels cut short: {e}", flush=True)
    house.halo(*cs.labelTexts, width=1.8)


def heights(ax, lon, lat, z):
    """The 500 hPa height lines (dam)."""
    import arlib as A
    import house

    cs = A.lines(ax, lon, lat, z, np.arange(480, 601, 6), colors=house.INK2, linewidths=1.25, zorder=5)
    label(ax, cs)


def storms(ax, msl, domain):
    """An L and its pressure at every storm well inside the map."""
    import cartopy.crs as ccrs

    import house

    x0, x1, y0, y1 = (1e6 * b for b in domain["box"])
    for la, lo, hpa in lows(msl):
        x, y = ax.projection.transform_point(lo, la, ccrs.PlateCarree())
        if x0 + 2e5 < x < x1 - 2e5 and y0 + 2e5 < y < y1 - 2e5:
            house.halo(ax.text(x, y, "L", fontsize=17, fontweight="bold", color=house.INK, ha="center", va="center", zorder=9),
                       ax.text(x, y - 1.9e5, f"{hpa:.0f}", fontsize=9, color=house.INK, ha="center", va="center", zorder=9))  # fmt: skip


def frame(f, i, init, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import from_levels_and_colors

    import arlib as A
    import house

    fig, ax = A.map_axes(DOMAIN)
    # the profile takes the map's right-hand side, and the figure the height the smaller map leaves
    wide, tall = fig.get_size_inches()
    b = ax.get_position()
    below, over, high = b.y0 * tall, (1 - b.y1) * tall, 0.79 * b.height * tall
    tall = below + high + over
    fig.set_size_inches(wide, tall)
    ax.set_position([b.x0, below / tall, 0.79 * b.width, high / tall])
    side = [0.855, (below + 0.1 * high) / tall, 0.135, 0.76 * high / tall]
    h = int(f["hours"][i])
    v = init + pd.Timedelta(hours=h)
    shades = plt.get_cmap("RdBu_r")(np.linspace(0.06, 0.94, RATE_LEV.size + 1))
    shades[RATE_LEV.size // 2, 3] = 0.0
    cmap, norm = from_levels_and_colors(RATE_LEV, shades, extend="both")
    lat, lon, z = finer(f["z500"][i] / 10.0)
    up, low = (finer(f[k][i], order=1)[2] for k in ("upper", "lower"))
    house.land(ax, colour=house.LAND_PLAIN, sea=house.PAPER)
    pm = A.shade(ax, lon, lat, up, RATE_LEV, cmap, norm, extend="both")
    heights(ax, lon, lat, z)
    A.lines(ax, lon, lat, finer(f["pv300"][i])[2], [2], colors=house.INK, linewidths=2.2, zorder=6)
    A.lines(ax, lon, lat, low, MADE_LEV, colors=MADE, linewidths=[1.1, 1.7, 2.4], zorder=6.5)
    house.outlines(ax)
    storms(ax, f["msl"][i], DOMAIN)
    A.heading(
        fig,
        f"IFS control · {init:%-d %b %Y %HZ} run · hour {h}",
        f"PV made and destroyed by diabatic heating in warm conveyor belts, {v:%a %-d %b %HZ}",
        "Shading: PV change at 300–500 hPa. Red lines: PV made at 700–925 hPa (1, 2, 4 PVU a day). "
        "Black: 2 PVU at 300 hPa. Grey: 500 hPa height.",
    )
    A.colour_bar(fig, pm, RATE_LEV, "PV change by heating at 300–500 hPa,\nPVU a day (blue: destroyed)", extend="both")
    profile(fig, side, f, i)
    fig.savefig(out, dpi=A.MAP_DPI, pil_kwargs={"quality": 78, "method": 6})
    plt.close(fig)


def frame_paths(f, i, shown, init, out):
    """The way of the belts' air: each parcel's last day, coloured by its pressure."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from scipy.interpolate import make_interp_spline

    import arlib as A
    import house

    fig, ax = A.map_axes(PATHS_DOMAIN)
    h = int(f["hours"][i])
    v = init + pd.Timedelta(hours=h)
    house.land(ax, colour=house.LAND_PLAIN, sea=house.PAPER)
    lat, lon, z = finer(f["z500"][i] / 10.0)
    heights(ax, lon, lat, z)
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
    storms(ax, f["msl"][i], PATHS_DOMAIN)
    A.heading(
        fig,
        f"IFS control · {init:%-d %b %Y %HZ} run · hour {h}",
        f"Air rising in warm conveyor belts, {v:%a %-d %b %HZ}",
        f"Each ribbon: one air parcel’s last {TAIL * STEP_H} hours, the dot where it is now. Grey: 500 hPa height (dam).",
    )
    H = fig.get_figheight()
    cax = fig.add_axes([0.03, 0.46 / H, 0.42, 0.17 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(high, climb), cax=cax, orientation="horizontal")
    at = np.array([900, 700, 500, 300])
    cb.set_ticks((CLIMB_P[0] / 100 - at) / (CLIMB_P[0] - CLIMB_P[1]) * 100, labels=[f"{x}" for x in at])
    cax.tick_params(length=0, labelsize=9.6)
    fig.text(
        0.47,
        0.54 / H,
        "pressure of the air, hPa (rising to the right)",
        fontsize=10.5,
        fontweight="semibold",
        va="center",
    )
    fig.savefig(out, dpi=A.MAP_DPI, pil_kwargs={"quality": 78, "method": 6})
    plt.close(fig)


RISE_LEV = np.array([-80, -60, -40, -30, -20, -10, 10, 20, 30, 40, 60, 80])  # m in 12 h
CHANGE_LEV = np.arange(60, 601, 60)


def frame_heights(f, i, init, out, level="300"):
    """The height change the belts' heating forces, and the model's own."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import from_levels_and_colors

    import arlib as A
    import house

    fig, ax = A.map_axes(PATHS_DOMAIN)
    h = int(f["hours"][i])
    v = init + pd.Timedelta(hours=h)
    shades = plt.get_cmap("RdBu_r")(np.linspace(0.06, 0.94, RISE_LEV.size + 1))
    shades[RISE_LEV.size // 2, 3] = 0.0
    cmap, norm = from_levels_and_colors(RISE_LEV, shades, extend="both")
    house.land(ax, colour=house.LAND_PLAIN, sea=house.PAPER)
    lat, lon, z = finer(f["z" + level][i] / 10.0)
    pm = A.shade(ax, lon, lat, finer(f["forced" + level][i])[2], RISE_LEV, cmap, norm, extend="both")
    step = 12 if level == "300" else 6
    cs = A.lines(ax, lon, lat, z, np.arange(480, 1000, step), colors=house.MUTED, linewidths=0.9, zorder=5)
    label(ax, cs)
    own = finer(f["change" + level][i])[2]
    A.lines(ax, lon, lat, own, CHANGE_LEV, colors=MADE, linewidths=1.5, zorder=6)
    A.lines(ax, lon, lat, own, -CHANGE_LEV[::-1], colors="#1f4e8c", linewidths=1.5, linestyles="--", zorder=6)
    house.outlines(ax)
    storms(ax, f["msl"][i], PATHS_DOMAIN)
    A.heading(
        fig,
        f"IFS control · {init:%-d %b %Y %HZ} run · hour {h}",
        f"{level} hPa height change forced by diabatic heating in the belts, {v:%a %-d %b %HZ}",
        "Shading: forced by the heating alone. Lines: the IFS’s total change, every 60 m (red up, dashed blue down). "
        "Grey: height (dam).",
    )
    A.colour_bar(fig, pm, RISE_LEV, "height change forced by heating,\nm in 12 hours", extend="both")
    fig.savefig(out, dpi=A.MAP_DPI, pil_kwargs={"quality": 78, "method": 6})
    plt.close(fig)


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def render(path, out_dir):
    """Both loops' frames and their manifest under out_dir (assets/sst)."""
    f = load(path)
    init = pd.Timestamp(f["init"][()])
    anim = Path(out_dir) / "anim"
    shown = ribbons(f)
    loops = {
        NAME: ("Diabatic heating and PV (IFS control)", lambda i, out: frame(f, i, init, out)),
        PATHS: ("Air paths in warm conveyor belts (IFS control)", lambda i, out: frame_paths(f, i, shown, init, out)),
        RISE_NAME: (
            "Height change forced by diabatic heating (IFS control)",
            lambda i, out: frame_heights(f, i, init, out),
        ),
    }
    regions = {}
    for name, (label, draw) in loops.items():
        (anim / name).mkdir(parents=True, exist_ok=True)
        frames = []
        for i, h in enumerate(f["hours"].tolist()):
            v = init + pd.Timedelta(hours=h)
            fn = f"F{i:02d}.webp"
            draw(i, anim / name / fn)
            frames.append(dict(idx=i, file=fn, date=f"{v:%Y-%m-%d}", label=f"hour {h} · valid {v:%a %b %d %HZ}"))
        regions[name] = dict(label=label, n_frames=len(frames), frames=frames)
        print(f"  {len(frames)} map frames -> {anim / name}", flush=True)
    (anim / f"{NAME}_manifest.json").write_text(json.dumps(dict(ver=int(time.time()), regions=regions)))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--date", required=True, help="YYYYMMDD of the 00 UTC run")
    s.add_argument("--out", default="wcb_belts.npz")
    s.add_argument("--workers", type=int, default=3)
    s = sub.add_parser("render")
    s.add_argument("--belts", required=True)
    s.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.cmd == "render":
        render(a.belts, a.out_dir)
    else:
        run(a.date, a.out, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
