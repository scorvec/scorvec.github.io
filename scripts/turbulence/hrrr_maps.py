#!/usr/bin/env python3
"""The turbulence and mountain-wave fields of one HRRR forecast hour over its whole grid, from the model's own levels.

Every index of hrrr_cases.py, by the same formulas, at every THIN-th cell and at the flight levels FLS: the height itself
below FL180, where altimeters are set to the pressure at the sea, and the height of the pressure above it. Besides
these, on all the 3 km cells: vertical motion at the flight levels WAVES, the largest turbulent energy in each of the
LAYERS and within ROTOR m of the ground; the air every 1,000 ft (STACK) on every other cell, to cut sections from; and
the air on all the levels along the `--line`s.

    python scripts/turbulence/hrrr_maps.py --valid 2026120915 --line 39.8,-109,39.8,-102 --out forecast
"""

from __future__ import annotations

import argparse
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cases as C
import hrrr_cases as H
import numpy as np
from gdps_turb import pressure
from indices import KAPPA, RD, G
from scipy.ndimage import maximum_filter, uniform_filter

THIN = 3
FLS = np.arange(20, 451, 20)
SEA = 180  # FL below which a flight level is read as a height
STACK = np.arange(10, 451, 10)
WAVES = (120, 180, 240, 300, 340, 390)
LAYERS = ((240, 300), (300, 340), (340, 390), (390, 450))
ROTOR = 1500.0
BOX, NEAR = 2 * H.HALF + 1, 2 * H.NEAR + 1


def read(valid, pool):
    """The hour's fields with pressure, potential temperature and vertical motion (m/s), and the lead."""
    url, lead, parts = H.listed(valid)
    f = {k: np.empty((H.LEVELS, H.NY, H.NX), np.float32) for k in H.VARS.values()}
    for (k, q), body in pool.map(lambda p: (p[0], C.get(url, p[1])), parts):
        if q is None:
            f[k] = H.decode(body)
        else:
            f[k][q] = H.decode(body)
    lp, below, tb = np.log(f["ps"]), f["zs"], f["t"][0]
    f["p"] = np.empty_like(f["z"])
    for k in range(H.LEVELS):
        lp = lp - G * (f["z"][k] - below) / (RD * 0.5 * (f["t"][k] + tb))
        below, tb = f["z"][k], f["t"][k]
        f["p"][k] = np.exp(lp)
    f["theta"] = f["t"] * (1e5 / f["p"]) ** KAPPA
    f["w"] = -f.pop("o") * RD * f["t"] / (f["p"] * G)
    return f, lead


def thin(a):
    return a[..., ::THIN, ::THIN]


def around(a):
    return uniform_filter(a, BOX, mode="nearest")


def mean(a):
    return thin(around(a))


def heights(f):
    """The height (m) of every flight level at the thinned cells; none under LOWEST above the ground."""
    z, lp = thin(f["z"]), -np.log(thin(f["p"]))
    out = np.empty((FLS.size, *z.shape[1:]), np.float32)
    for q, fl in enumerate(FLS):
        out[q] = fl * 30.48 if fl < SEA else across(z, lp, -np.log(pressure(fl * 30.48)))
    out[out < thin(f["zs"]) + H.LOWEST] = np.nan
    return out


def across(a, x, at):
    """a where x, growing with the level, reaches `at`."""
    k = np.clip((x < at).sum(axis=0), 1, len(x) - 1)[None]
    (x0, x1), (a0, a1) = ((np.take_along_axis(v, k - 1, 0)[0], np.take_along_axis(v, k, 0)[0]) for v in (x, a))
    return a0 + (a1 - a0) * np.clip((at - x0) / (x1 - x0), 0, 1)


def everywhere(f, pool):
    """Every index of hrrr_cases at the flight levels -> (name, flight level, y, x)."""
    z, zs = thin(f["z"]), f["zs"]
    h = heights(f)
    nearest = np.stack([np.clip(np.abs(z - np.nan_to_num(q)).argmin(axis=0), 1, H.LEVELS - 2) for q in h])
    out = np.full((len(H.NAMES), *h.shape), np.nan, np.float32)
    at = {n: i for i, n in enumerate(H.NAMES)}
    total, count = np.zeros((len(H.FIELDS), *h.shape), np.float32), np.zeros(h.shape, np.float32)
    wcol = np.zeros(z.shape[1:], np.float32)

    column = np.zeros((7, *z.shape), np.float32)  # z, density, u, v, u'w', v'w', theta

    def level(k):
        s = slice(k - 1, k + 2)
        got = H.local(*(f[n][s] for n in ("u", "v", "w", "z", "theta", "tke")))
        top = [thin(maximum_filter(got[n][0], NEAR, mode="nearest")) for n in H.FIELDS]
        box = [mean(got[n][0]) for n in H.FIELDS]
        u, v, w = (f[n][k] for n in "uvw")
        um, vm, wm = mean(u), mean(v), mean(w)
        fx, fy = mean(u * w) - um * wm, mean(v * w) - vm * wm
        column[:, k] = mean(f["z"][k]), mean(f["p"][k] / (RD * f["t"][k])), um, vm, fx, fy, mean(f["theta"][k])
        whole = dict(
            wsd=np.sqrt(np.maximum(mean(w * w) - wm**2, 0)),
            flux=np.hypot(fx, fy),
        )
        n2 = got["n2"][0]
        whole["steep"] = whole["wsd"] * np.sqrt(np.maximum(mean(n2), 1e-6)) / np.maximum(np.hypot(um, vm), 3.0) ** 2
        for n, a in zip(("over", "wri"), H.waves(n2, got["uz"][0], got["vz"][0], around)):
            whole[n] = thin(maximum_filter(a, NEAR, mode="nearest"))
        apart = 0
        for a in (u, v):
            for q in (0, 1):
                d = np.zeros_like(a)
                cut = np.moveaxis(d, q, 0)
                b = np.moveaxis(a, q, 0)
                cut[H.LAG // 2 : -H.LAG // 2] = (b[H.LAG :] - b[: -H.LAG]) ** 2
                apart = apart + mean(d)
        whole["sf"] = np.sqrt(apart / 4) / (H.LAG * H.DX) ** (1 / 3)
        return k, top, box, whole

    for k, top, box, whole in pool.map(level, range(1, H.LEVELS - 1)):
        wcol = np.where(z[k] <= 12000.0, np.maximum(wcol, whole["wsd"]), wcol)
        for q in range(FLS.size):
            on = (np.abs(z[k] - h[q]) <= H.REACH) | (nearest[q] == k)
            on &= np.isfinite(h[q])
            count[q][on] += 1
            for i, n in enumerate(H.FIELDS):
                out[at[f"{n}_max"], q][on] = np.fmax(out[at[f"{n}_max"], q][on], top[i][on])
                total[i, q][on] += box[i][on]
            one = nearest[q] == k
            for n, a in whole.items():
                out[at[n], q][one] = a[one]
    for k in range(1, H.LEVELS - 1):
        lost = H.given_up(*column[:6, max(k - H.SPAN, 1) : min(k + H.SPAN, H.LEVELS - 2) + 1])
        for q in range(FLS.size):
            out[at["edrw"], q][nearest[q] == k] = lost[nearest[q] == k]
    rough = np.sqrt(np.maximum(mean(zs * zs.astype(np.float64)) - mean(zs.astype(np.float64)) ** 2, 0))
    above = H.profile(*column[[0, 1, 2, 3, 6, 4, 5], 1:-1], mean(zs), rough)
    for n, a in above.items():
        out[at[n]] = np.take_along_axis(a, nearest - 1, 0)
    for i, n in enumerate(H.FIELDS):
        out[at[f"{n}_box"]] = total[i] / np.maximum(count, 1)
    agl = h - thin(zs)
    ridge = np.abs(f["z"] - zs - 1500.0).argmin(axis=0)[None]
    wind = np.hypot(*(np.take_along_axis(f[n], ridge, 0)[0] for n in "uv"))
    for n, a in dict(
        wcol=wcol,
        orog=rough * mean(wind),
        gust=thin(maximum_filter(f["gust"], NEAR, mode="nearest")),
        shallow=-agl,
        mixed=mean(f["hpbl"]) - agl,
    ).items():
        out[at[n]] = a
    out[:, ~np.isfinite(h)] = np.nan
    return out


def fine(f):
    """Vertical motion at WAVES, and the largest turbulent energy in LAYERS and near the ground, on every cell."""
    lp = -np.log(f["p"])
    w = np.stack([across(f["w"], lp, -np.log(pressure(fl * 30.48))) for fl in WAVES])
    tke = [
        np.where((lp >= -np.log(pressure(a * 30.48))) & (lp < -np.log(pressure(b * 30.48))), f["tke"], 0).max(axis=0)
        for a, b in LAYERS
    ]
    low = np.where(f["z"] - f["zs"] <= ROTOR, f["tke"], 0).max(axis=0)
    return dict(w=w, tke=np.stack(tke), rotor=low)


def stack(f):
    """Vertical motion, potential temperature, wind and turbulent energy at the flight levels STACK, and the terrain, on
    every other cell; none below the ground."""
    g = {k: f[k][..., ::2, ::2] for k in ("w", "theta", "u", "v", "tke", "z", "p", "zs")}
    g["speed"] = np.hypot(g.pop("u"), g.pop("v"))
    lp = -np.log(g["p"])
    out = {k: np.empty((STACK.size, *g["zs"].shape), np.float32) for k in ("w", "theta", "speed", "tke")}
    for q, fl in enumerate(STACK):
        x, at = (g["z"], fl * 30.48) if fl < SEA else (lp, -np.log(pressure(fl * 30.48)))
        for k, a in out.items():
            a[q] = np.where(x[0] > at, np.nan, across(g[k], x, at)) if fl < SEA else across(g[k], x, at)
    return out | dict(zs=g["zs"], fls=STACK)


def section(f, line):
    """The air on every level along a line lat,lon,lat,lon, a cell apart."""
    a, b, c, d = line
    (j0, i0), (j1, i1) = H.cell(a, b), H.cell(c, d)
    n = int(np.hypot(j1 - j0, i1 - i0)) + 1
    j, i = np.round(np.linspace(j0, j1, n)).astype(int), np.round(np.linspace(i0, i1, n)).astype(int)
    return {k: v[..., j, i] for k, v in f.items() if k in ("u", "v", "w", "z", "theta", "tke", "p", "zs")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valid", nargs="+", required=True, metavar="YYYYMMDDHH")
    ap.add_argument("--line", nargs="*", default=[], metavar="LAT,LON,LAT,LON")
    ap.add_argument("--out", type=Path, default=Path("forecast"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lines = [tuple(float(x) for x in t.split(",")) for t in a.line]
    for name in a.valid:
        valid = int(dt.datetime.strptime(name, "%Y%m%d%H").replace(tzinfo=dt.UTC).timestamp())
        with ThreadPoolExecutor(12) as pool:
            f, lead = read(valid, pool)
        with ThreadPoolExecutor(2) as pool:
            got = everywhere(f, pool)
        np.savez_compressed(a.out / f"{name}_index.npz", names=np.array(H.NAMES), fls=FLS, lead=lead, index=got)
        np.savez_compressed(a.out / f"{name}_fine.npz", lead=lead, zs=f["zs"], waves=WAVES, **fine(f))
        np.savez_compressed(
            a.out / f"{name}_stack.npz", lead=lead, **{k: v.astype(np.float16) for k, v in stack(f).items()}
        )
        for q, line in enumerate(lines):
            np.savez_compressed(a.out / f"{name}_line{q}.npz", line=line, lead=lead, **section(f, line))
        print(f"{name}, {lead} h ahead: |w| to {np.nanmax(got[H.NAMES.index('w_max')]):.1f} m/s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
