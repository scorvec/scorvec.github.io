#!/usr/bin/env python3
"""Do mountain waves break in the non-linear slice where large jets report severe turbulence, and not where they do not?

From the cases of hrrr_cases.py: the severe reports over the mountains of the West from FL200, clear of storms, where the
wind over rough ground is among the strongest fifth of ordinary flights, and beside them as windy moderate waves, smooth
waves and ordinary flights. Each gets a slice (breaking_wave.py) through the aircraft along the wind over the ridges, with
the HRRR's terrain and the HRRR's air upwind as forecast 12-21 h ahead. Kept: the slice's turbulence and Richardson
number near the aircraft and in the column, its strongest wind at the ground, and the last fields to look at.

With --sondes the incoming air is that of the radiosonde upwind (sondes.py) and not the HRRR's, for the cases that have
one: whether the forecast or the slice is at fault when a severe report is missed.

Where a wave breaks turns on small differences in the air that comes in. With --members N each case is run N times, the
first as it is and the others with the air, the direction and the place of the slice changed by about the error of a
forecast of half a day (SPREAD): how often the waves break is then a chance and not a yes or no.

    python scripts/turbulence/slices.py --cases cases --part 0 8 --members 20 --out slices
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import breaking_wave as B
import cases as C
import fast_wave as W
import hrrr_cases as H
import numpy as np
import score as S
import sondes as O
from scipy.ndimage import gaussian_filter1d, map_coordinates

WEST = (31, 50, -125, -103)
WINDY = 0.8  # quantile of ordinary flights
DRAWN = {"moderate wave": 120, "smooth wave": 120, "flight": 160}
UP, DOWN, SIDE = 160, 100, 50  # km upwind and downwind of the aircraft, and of level ground at each end
INFLOW = (60, 140)  # km upwind, where the incoming air is taken
STEP, HOURS = 1000.0, 3.0
NEAR, THICK = 30, 600.0  # km along and m up or down from the aircraft
REACH = 56  # cells round the aircraft that are read
KEEP = ("u", "v", "t", "z")
FROM = ("up", "aside", "hours", "top")  # the radiosonde: km upwind and aside, hours off, its highest temperature (m)
# one standard deviation of a member's change: m/s, K, the depth (m) over which those two hold together, degrees, km
SPREAD = dict(wind=2.5, warm=0.8, deep=1500.0, turn=8.0, aside=8.0)
BREAKS, HEIGHTS = 0.15, np.arange(1000.0, 15001.0, 250.0)  # EDR; m above the sea, of the chances kept
RESULT = ("edr_near", "edr_column", "ri_near", "wind", "w_near", "flow", "across", "broke", "height")


def chosen(folder):
    """The rows run: (group, valid, lat, lon, alt, kind, value), the same at every call."""
    d, index, x = S.load(folder, (200, 600))
    _, fair = S.clear(d)
    here = fair & (d["lat"] > WEST[0]) & (d["lat"] < WEST[1]) & (d["lon"] > WEST[2]) & (d["lon"] < WEST[3])
    windy = x[:, index.index("orog")]
    flight, wave = d["kind"] == 3, (d["kind"] == 1) & (d["wave"] == 1)
    here &= windy >= np.quantile(windy[here & flight], WINDY)
    groups = {
        "severe": d["kind"] == 0,
        "moderate wave": wave & (d["value"] >= 3),
        "smooth wave": wave & (d["value"] <= 1),
        "flight": flight,
    }
    rng = np.random.default_rng(0)
    rows = []
    for name, m in groups.items():
        q = np.flatnonzero(m & here)
        if name in DRAWN and q.size > DRAWN[name]:
            p = d["weight"][q] if name == "flight" else np.ones(q.size)
            q = np.sort(rng.choice(q, DRAWN[name], replace=False, p=p / p.sum()))
        rows += [(name, int(d["valid"][r]), *(float(d[k][r]) for k in ("lat", "lon", "alt", "kind", "value"))) for r in q]  # fmt: skip
    return rows


def patches(valid, places, pool):
    """{field: (level, place, y, x)} and the ground's height and pressure round each place (rows, columns), to the
    grid's edge."""
    url, _, parts = H.listed(valid)
    parts = [p for p in parts if p[0][0] in (*KEEP, "zs", "ps")]
    span = np.arange(-REACH, REACH + 1)
    j = np.clip(places[:, 0, None, None] + span[None, :, None], 0, H.NY - 1)
    i = np.clip(places[:, 1, None, None] + span[None, None, :], 0, H.NX - 1)
    shape = (len(places), span.size, span.size)
    out = {k: np.empty((H.LEVELS, *shape), np.float32) for k in KEEP}
    for (k, q), body in pool.map(lambda p: (p[0], C.get(url, p[1])), parts):
        a = H.decode(body)[j, i]
        if q is None:
            out[k] = a
        else:
            out[k][q] = a
    return out


def cut(f, turn=0.0, aside=0.0):
    """The slice through a patch along the wind over its ridges, through the middle or `aside` km to its left, and turned
    by `turn` degrees: distances (km, 0 at the aircraft), and
    each field along it, the wind turned to (along, across); its speed, and its direction (east, north)."""
    mid = slice(REACH - 15, REACH + 16)
    high = np.percentile(f["zs"][mid, mid], 95)
    over = (f["z"][:, mid, mid] > high) & (f["z"][:, mid, mid] < high + 2500)
    u, v = (float(f[k][:, mid, mid][over].mean()) for k in "uv")
    flow, by = np.hypot(u, v), np.radians(turn)
    u, v = u * np.cos(by) - v * np.sin(by), v * np.cos(by) + u * np.sin(by)
    x = np.arange(-UP, DOWN + 1.0)
    along, off = x * STEP / H.DX, aside * 1e3 / H.DX
    cells = REACH + (along * v + off * u) / flow, REACH + (along * u - off * v) / flow

    def read(a):
        return map_coordinates(a, cells, order=1, mode="nearest")

    got = {k: np.stack([read(a) for a in f[k]]) for k in KEEP} | {k: read(f[k]) for k in ("zs", "ps")}
    got["u"], got["v"] = (got["u"] * u + got["v"] * v) / flow, (got["v"] * u - got["u"] * v) / flow
    return x, got, flow, (u / flow, v / flow)


def incoming(x, f, base, top):
    """The HRRR's air upwind, as `profile` gives it."""
    m = (x >= -INFLOW[1]) & (x <= -INFLOW[0])
    z, t, u, v = (f[k][:, m].astype(float).mean(axis=1) for k in ("z", "t", "u", "v"))
    steps = np.diff(np.concatenate([[float(f["zs"][m].mean())], z]))
    tm = np.concatenate([t[:1], 0.5 * (t[1:] + t[:-1])])
    p = float(f["ps"][m].mean()) * np.exp(-np.cumsum(B.G * steps / (B.RD * tm)))
    return profile((z, p, t), (z, u, v), base, top)


def observed(a, way, base, top):
    """A radiosonde's air, its wind turned to (along, across) `way`, as `profile` gives it."""
    z, p, t, u, v = a[:, :5].T
    warm, blown = np.isfinite(p + t), np.isfinite(u + v)
    along, across = u * way[0] + v * way[1], v * way[0] - u * way[1]
    return profile((z[warm], p[warm], t[warm]), (z[blown], along[blown], across[blown]), base, top)


def profile(air, winds, base, top):
    """Heights from `base`, potential temperature and the two winds, and the pressure at `base`, from (height, pressure,
    temperature) and (height, along, across)."""
    z, p, t = air
    th = t * (1e5 / p) ** B.KAPPA
    heights = np.arange(base, top + 1000, 100.0)
    warm = np.interp(heights, z, th)
    warm = np.where(heights > z[-1], th[-1] * np.exp((heights - z[-1]) * 0.021**2 / B.G), warm)
    warm = np.where(heights < z[0], th[0] - (z[0] - heights) * 0.003, warm)
    warm = np.maximum.accumulate(gaussian_filter1d(warm, 2) + 1e-4 * np.arange(heights.size))
    blown = [gaussian_filter1d(np.interp(heights, winds[0], a), 3) for a in winds[1:]]
    return (heights, warm, *blown), p[0] * np.exp((z[0] - base) * B.G / (B.RD * t[0]))


def changed(enter, rng):
    """`enter` with smooth random changes to its potential temperature and both winds."""

    def air(x, f, base, top):
        (z, th, *winds), p = enter(x, f, base, top)

        def smooth(size):
            a = gaussian_filter1d(rng.standard_normal(z.size + 200), SPREAD["deep"] / 100)[100:-100]
            return size * a * np.sqrt(2 * np.sqrt(np.pi) * SPREAD["deep"] / 100)

        th = np.maximum.accumulate(th + smooth(SPREAD["warm"]) + 1e-4 * np.arange(z.size))
        return (z, th, *(w + smooth(SPREAD["wind"]) for w in winds)), p

    return air


def chances(x, members):
    """How often each place (HEIGHTS, x) of the slices breaks."""
    out = np.zeros((HEIGHTS.size, x.size))
    for f in members:
        z, e = f["z"][:, SIDE:-SIDE], f["edr"][:, SIDE:-SIDE].astype(float)
        out += np.stack([np.interp(HEIGHTS, z[:, i], e[:, i], left=0) for i in range(x.size)], axis=1) >= BREAKS
    return out / len(members)


def run(x, f, height, enter=incoming):
    """The slice run with the air `enter` gives -> its results (RESULT, without the wind's) and fields to look at."""
    base = float(np.percentile(f["zs"], 5))
    side = np.arange(1, SIDE + 1.0)
    where = np.concatenate([x[0] - side[::-1], x, x[-1] + side])
    ends = np.clip(np.minimum(where - where[0], where[-1] - where) / SIDE, 0, 1)
    ground = gaussian_filter1d(np.interp(where, x, np.maximum(f["zs"] - base, 0)), 2) * np.sin(0.5 * np.pi * ends) ** 2
    ground[[0, -1]] = 0
    for dt in (4.0, 2.0):
        setup = B.Setup(dt=dt, edge=SIDE * STEP * 0.8)
        got = W.Slice(STEP, base + ground, *enter(x, f, base, setup.top), setup)
        most, wind, first = np.zeros_like(got.zc), [0.0], [np.nan]
        near = (np.abs(got.zc - height) < THICK) & (np.abs(where) <= NEAR)
        aloft = (got.zc > base + ground + 1500) & (got.zc < 14500) & (np.abs(where) <= NEAR)
        low = [np.inf, 0.0]

        def look(s, most=most, wind=wind, first=first, near=near, aloft=aloft, low=low):
            np.maximum(most, s.edr, out=most)
            wind[0] = max(wind[0], float(s.u[0, SIDE:-SIDE].max()))
            low[0] = min(low[0], float(s.richardson()[near].min()))
            low[1] = max(low[1], float(np.abs(0.5 * (s.w[1:] + s.w[:-1]))[near].max()))
            if np.isnan(first[0]) and s.edr[aloft].max() > 0.15:
                first[0] = s.time / 3600

        try:
            with np.errstate(all="ignore"):
                got.run(HOURS * 3600, each=300, look=look)
            break
        except FloatingPointError:
            continue
    else:
        return None
    result = (most[near].max(), most[aloft].max(), low[0], wind[0], low[1])
    fields = dict(edr=most, u=got.u, th=got.th, z=got.zc, ground=base + ground)
    return result, first[0], {k: a.astype(np.float16 if k != "z" else np.float32) for k, a in fields.items()}


def sonde(a, way, _x, _f, base, top):
    return observed(a, way, base, top)


def one(upwind, members, job):
    """An hour's slices -> [(row's number, results of each member, fields, the radiosonde's FROM and station)]."""
    valid, rows = job
    at = [H.cell(r[2], r[3]) for _, r in rows]
    places = np.round(np.array(at, float)).astype(int)
    try:
        with ThreadPoolExecutor(8) as pool:
            f = patches(valid, places, pool)
    except (RuntimeError, AssertionError, OSError) as err:
        print(f"  {valid}: {err}", flush=True)
        return []
    out = []
    for q, (number, r) in enumerate(rows):
        a = {k: v[:, q] if v.ndim == 4 else v[q] for k, v in f.items()}
        # what a jet reads is the height of a pressure: near enough the model's, by the thickness of its own column
        height = float(H.above_sea(centre(a), dict(kind=r[5], alt=r[4])))
        x, along, flow, way = cut(a)
        enter, source = incoming, None
        if upwind:
            launch = upwind.nearest(valid, r[2], r[3], way)
            if launch is None:
                continue
            enter = partial(sonde, launch[0], way)
            source = (
                (*launch[2:], np.nanmax(np.where(np.isfinite(launch[0][:, 2]), launch[0][:, 0], np.nan))),
                launch[1],
            )
        rng, results, fields = np.random.default_rng(number), [], []
        for m in range(members):
            if m:
                x, along, flow, _ = cut(a, *(rng.normal(0, SPREAD[k]) for k in ("turn", "aside")))
            got = run(x, along, height, changed(enter, rng) if m else enter)
            if got is None:
                continue
            across = float(np.abs(along["v"][:, np.abs(x) < 50]).mean())
            results.append((*got[0], flow, across, got[1], height))
            fields.append(got[2])
        if len(results) < 0.7 * members:
            print(f"  {number} {r[0]}: {members - len(results)} of {members} blew up", flush=True)
            continue
        results = np.array(results + [(np.nan,) * len(RESULT)] * (members - len(results)))
        kept = (
            fields[0]
            if members == 1
            else dict(chance=chances(x, fields).astype(np.float16), ground=fields[0]["ground"])
        )
        out.append((number, results, kept, source))
        print(f"  {number} {r[0]}: breaks near in {np.nanmean(results[:, 0] >= BREAKS):.0%}, in the column in {np.nanmean(results[:, 1] >= BREAKS):.0%}", flush=True)  # fmt: skip
    return out


def centre(a):
    """The heights and pressures over the aircraft, in the shape above_sea reads."""
    c = (REACH, REACH)
    z, t = a["z"][:, *c].astype(float), a["t"][:, *c].astype(float)
    tm = np.concatenate([t[:1], 0.5 * (t[1:] + t[:-1])])
    p = a["ps"][c] * np.exp(-np.cumsum(B.G * np.diff(np.concatenate([[a["zs"][c]], z])) / (B.RD * tm)))
    full = (H.LEVELS, 2 * H.HALF + 1, 2 * H.HALF + 1)
    return {k: np.broadcast_to(v[:, None, None], full) for k, v in (("z", z), ("p", p))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--members", type=int, default=1)
    ap.add_argument("--sondes", type=Path, help="the file of sondes.py")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--most", type=int, help="stop after so many hours (a trial)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("slices"))
    a = ap.parse_args()
    rows = chosen(a.cases)
    hours = {}
    for n, r in enumerate(rows):
        hours.setdefault(r[1], []).append((n, r))
    jobs = sorted(hours.items())[a.part[0] :: a.part[1]][: a.most]
    print(f"{len(rows)} slices in {len(hours)} hours; here {sum(len(r) for _, r in jobs)}", flush=True)
    upwind = O.Upwind(a.sondes) if a.sondes else None
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        got = [g for some in ex.map(partial(one, upwind, a.members), jobs) for g in some]
    for n, _, fields, _ in got:
        np.savez_compressed(a.out / f"slice{n:03d}.npz", **fields)
    done = [n for n, *_ in got]
    np.savez(
        a.out / f"results{a.part[0]:02d}.npz",
        columns=np.array(RESULT),
        number=done,
        group=np.array([rows[n][0] for n in done], dtype="U16"),
        row=np.array([rows[n][1:] for n in done], float).reshape(-1, 6),
        result=np.array([r for _, r, *_ in got], float).reshape(-1, a.members, len(RESULT)),
        **({"launch": np.array([g[3][0] for g in got]), "station": np.array([g[3][1] for g in got])} if upwind else {}),
        launch_columns=np.array(FROM),
    )
    print(f"{len(got)} slices, {time.time() - t0:.0f} s", flush=True)
    return 0 if got else 1


if __name__ == "__main__":
    raise SystemExit(main())
