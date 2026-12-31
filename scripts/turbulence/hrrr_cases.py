#!/usr/bin/env python3
"""The air of past HRRR forecasts, on the model's own levels, at the severe reports of large jets and at ordinary flights.

DATA. HRRR forecasts `ahead` to `ahead` + 9 hours ahead from the native-level files in NOAA's archive on AWS: wind, temperature,
height, vertical motion and turbulent energy on the first LEVELS hybrid levels, which follow the ground, and a few
fields at the surface. The reports, the hours drawn and the lightning are as in cases.py, at every height.

INDICES. Round each report a box of 2 x HALF + 1 cells of 3 km is cut out. Slopes along a level are corrected for the
level's own slope. Each index is taken on the levels within REACH m of the aircraft, as its largest value within 15 km
(`_max`) and its mean over the box (`_box`); those of the box as a whole have one value:

  tke     the model's own turbulent energy            w       |vertical motion|
  wgrad   |horizontal gradient of vertical motion|     hvort   |horizontal vorticity|, vertical motion included
  vws     vertical wind shear                          ri      -Richardson number
  def     deformation                                  ti1     vws x def
  wsd     standard deviation of the vertical motion    flux    |mean of u'w' and v'w'|, the waves' momentum flux
  wcol    the largest wsd of the column up to 12 km    sf      EDR from the wind's differences over LAG cells
  orog    terrain roughness x the wind 1,500 m up      gust    surface gust        shallow  -height above ground
  mixed   boundary layer top less the height above ground                          speed    wind speed
  steep   wsd x N / U^2, the wave's steepness           over    1 - N^2 / its box mean, 1 where the wave overturns
  wri     -Richardson number were the departures from the box mean BOOST times as large, as a finer model's would be
  From the box's mean wind and stability alone, for the waves its terrain launches and the grid does not hold:
  sat     N a / U of that wave carried up with its momentum flux, 1 where it breaks (indices.steepness)
  satri   -Richardson number with that wave in it       satedr  cube root of the energy it gives up on the way, to scale
  crit    N / U along the low wind, large under a level where that wind turns or dies and waves must break
  scorer  Scorer parameter N^2 / U^2 - U_zz / U, 1/km^2; trap = its fall from the lowest 3 km above ground to the next 5,
          which traps waves below and makes rotors
  through the least upward flux of momentum the model's own waves carry (against the low wind) on the way from 1,500 m
          above the ground to here: more than nought only where they rise unbroken; resat = their steepness here from it
  clear   the least Scorer parameter on that way, small where waves are turned back
  edrw    EDR of the energy the waves give up where their momentum flux changes with height, (U . dF/dz / rho)^(1/3)

ISENTROPES. The waves are also read off the surfaces of constant potential temperature themselves: the one through the
aircraft and those APART m under and over it in the box's mean, each less the plane that fits it best (ISEN):

  isen        standard deviation of the middle surface's height, m     isenmax  its largest departure within 15 km, m
  isenfr      isenmax x N / U, about 1 where a wave of that height overturns
  isenslope   the middle surface's steepest slope within 15 km
  isendeep    the height the lower and upper surfaces depart by together, m: nought for ripples that do not reach
              through the 2 x APART m between them
  isenspread  the most the upper surface rises off the lower one within 15 km, as a share of their mean distance:
              1 where the air between is half as stable as the box's

STORMS. The fields STORM of the model's thunderstorms are kept beside the indices, as the largest value within 15 km
(`_max`) and in the box (`_box`): reflectivity, the strongest updraft and downdraft of the hour, echo top, the column's
water and lightning.

GRIDS. `us` is the HRRR of the 48 States; `alaska` its sister over Alaska, the Yukon and northwestern British Columbia, with the
same levels and fields, every third hour.

    python scripts/turbulence/hrrr_cases.py --part 0 8 --severe severe --edr edr/events.npz low/events.npz --out cases
"""

from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import cases as C
import numpy as np
from gdps_turb import pressure
from indices import KAPPA, RD, G, steepness

HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
LEVELS = 45
VARS = dict(UGRD="u", VGRD="v", TMP="t", HGT="z", VVEL="o", TKE="tke")
SURFACE = {
    ("PRES", "surface"): "ps",
    ("HGT", "surface"): "zs",
    ("GUST", "surface"): "gust",
    ("HPBL", "surface"): "hpbl",
    ("REFC", "entire atmosphere"): "refc",
    ("MAXUVV", "100-1000 mb above ground"): "updraft",
    ("MAXDVV", "100-1000 mb above ground"): "downdraft",
    ("RETOP", "cloud top"): "etop",
    ("VIL", "entire atmosphere"): "vil",
    ("LTNG", "entire atmosphere"): "ltng",
}
DX, R = 3000.0, 6371229.0
HALF, NEAR, LAG = 15, 5, 4  # cells
REACH = 300.0  # m
BANDS, BAND = 9, 1524.0  # 5,000 ft bands, from the sea
COLUMNS_DRAWN = 30  # random places an hour stands for in the ranks, times its weight
BOOST = 2.0
RISE, WAVENUMBER = 1500.0, 2 * np.pi / 20e3  # m above ground where waves are clear of it; 1/m
SPAN = 2  # levels up and down between which the waves' loss is taken
LOWEST = 100.0  # m above ground
OTHERS = 200
FIELDS = ("tke", "w", "wgrad", "hvort", "vws", "ri", "def", "ti1", "speed")
PROFILE = ("sat", "satri", "satedr", "crit", "scorer", "trap", "through", "clear", "resat")
WHOLE = ("wsd", "flux", "wcol", "sf", "orog", "gust", "shallow", "mixed", "steep", "over", "wri", "edrw", *PROFILE)
NAMES = (*(f"{n}_{k}" for n in FIELDS for k in ("max", "box")), *WHOLE)
ISEN = ("isen", "isenmax", "isenfr", "isenslope", "isendeep", "isenspread")
APART = 1000.0  # m
STORM = ("refc", "updraft", "downdraft", "etop", "vil", "ltng")
EXTRA = ("agl", "rough", *(f"{n}_{k}" for n in STORM for k in ("max", "box")))


@dataclass(frozen=True)
class Grid:
    """A conformal grid of cells of dx from its first place: Lambert's, true at `true` (N) with `up` (E) upright; the polar
    stereographic is the one true at 90 N, its cells dx at `at`."""

    nx: int
    ny: int
    lat: float
    lon: float
    true: float
    up: float
    at: float
    file: str = ""
    dx: float = DX

    def xy(self, lat, lon):
        n, half = np.sin(np.deg2rad(self.true)), np.pi / 4 - np.deg2rad(lat) / 2
        if self.true == 90:
            rho = R * (1 + np.sin(np.deg2rad(self.at))) * np.tan(half)
        else:
            rho = (
                R
                * np.cos(np.deg2rad(self.true))
                / n
                * (np.tan(half) / np.tan(np.pi / 4 - np.deg2rad(self.true) / 2)) ** n
            )
        a = n * np.deg2rad((lon - self.up + 180) % 360 - 180)
        return rho * np.sin(a), -rho * np.cos(a)


US = Grid(1799, 1059, 21.138123, -122.719528, 38.5, -97.5, 38.5, "conus/hrrr.t{run:%H}z.wrfnatf{lead:02d}.grib2")
ALASKA = Grid(1299, 919, 41.612949, -174.882874, 90, -135.0, 60.0, "alaska/hrrr.t{run:%H}z.wrfnatf{lead:02d}.ak.grib2")
GRIDS = dict(us=US, alaska=ALASKA)
NX, NY = US.nx, US.ny


def cell(lat, lon, grid=US):
    """The row and column (fractions) of a place on the grid."""
    (x, y), (x0, y0) = grid.xy(np.asarray(lat, float), np.asarray(lon, float)), grid.xy(grid.lat, grid.lon)
    return (y - y0) / grid.dx, (x - x0) / grid.dx


def inside(lat, lon, grid=US, edge=HALF):
    """Whether a place is more than `edge` cells inside the grid."""
    j, i = cell(lat, lon, grid)
    return (j > edge) & (j < grid.ny - 1 - edge) & (i > edge) & (i < grid.nx - 1 - edge)


def decode(body, grid=US):
    import eccodes

    g = eccodes.codes_new_from_message(body)
    try:
        assert eccodes.codes_get(g, "Ni") == grid.nx and eccodes.codes_get(g, "jScansPositively") == 1
        return eccodes.codes_get_values(g).reshape(grid.ny, grid.nx).astype(np.float32)
    finally:
        eccodes.codes_release(g)


def listed(valid, ahead=C.AHEAD, grid=US):
    """The file valid then, its lead (h) and [((field, level or None), bytes)] of what is read from it."""
    run, lead = C.forecast(valid, ahead)
    url = f"{HRRR}/hrrr.{run:%Y%m%d}/{grid.file.format(run=run, lead=lead)}"
    text = C.get(url + ".idx")
    if text is None:
        raise RuntimeError(f"no {url}")
    lines = [x.split(":") for x in text.decode().splitlines()]
    ends = [int(x[1]) - 1 for x in lines[1:]] + [""]
    parts = []
    for x, end in zip(lines, ends):
        m = re.fullmatch(r"(\d+) hybrid level", x[4])
        if m and x[3] in VARS and int(m[1]) <= LEVELS:
            parts.append(((VARS[x[3]], int(m[1]) - 1), (int(x[1]), end)))
        elif (x[3], x[4]) in SURFACE:
            parts.append(((SURFACE[x[3], x[4]], None), (int(x[1]), end)))
    if len(parts) != LEVELS * len(VARS) + len(SURFACE):
        raise RuntimeError(f"{len(parts)} fields in {url}")
    return url, lead, parts


def boxes(valid, rows, cols, pool, ahead=C.AHEAD, grid=US):
    """{field: (level, place, y, x)} and {surface field: (place, y, x)} round each place, and the lead (h)."""
    url, lead, parts = listed(valid, ahead, grid)
    span = np.arange(-HALF, HALF + 1)
    j, i = rows[:, None, None] + span[None, :, None], cols[:, None, None] + span[None, None, :]
    out = {k: np.empty((LEVELS, *np.broadcast_shapes(j.shape, i.shape)), np.float32) for k in VARS.values()}
    for (k, q), body in pool.map(lambda p: (p[0], C.get(url, p[1])), parts):
        a = decode(body, grid)[j, i]
        if q is None:
            out[k] = a
        else:
            out[k][q] = a
    return out, lead


def air(b, p):
    """The column round place p with its pressure (Pa), potential temperature and vertical motion (m/s)."""
    f = {k: v[:, p] if v.ndim == 4 else v[p] for k, v in b.items()}
    z = np.concatenate([f["zs"][None], f["z"]])
    tm = np.concatenate([f["t"][:1], 0.5 * (f["t"][1:] + f["t"][:-1])])
    f["p"] = f["ps"] * np.exp(-np.cumsum(G * np.diff(z, axis=0) / (RD * tm), axis=0))
    f["theta"] = f["t"] * (1e5 / f["p"]) ** KAPPA
    f["w"] = -f["o"] * RD * f["t"] / (f["p"] * G)
    f["wsd"] = f["w"].std(axis=(1, 2))
    s = slice(1, -1)
    mean = [a[s].mean(axis=(1, 2)) for a in (f["z"], f["p"] / (RD * f["t"]), f["u"], f["v"], f["theta"])]
    flux = [(f[n][s] * f["w"][s]).mean(axis=(1, 2)) - m * f["w"][s].mean(axis=(1, 2)) for n, m in zip("uv", mean[2:4])]
    f["profile"] = profile(*mean, *flux, f["zs"].mean(), f["zs"].std())
    return f


def local(u, v, w, z, th, tke):
    """{name: values} of FIELDS on every level but the first and last of those given."""
    mid = slice(1, -1)
    dz = np.maximum(z[2:] - z[:-2], 10.0)

    def up(a):
        return (a[2:] - a[:-2]) / dz

    zx, zy = np.gradient(z[mid], DX, axis=2), np.gradient(z[mid], DX, axis=1)

    def flat(a):
        """The slopes of a at a constant height."""
        g = up(a)
        return np.gradient(a[mid], DX, axis=2) - zx * g, np.gradient(a[mid], DX, axis=1) - zy * g

    (ux, uy), (vx, vy), (wx, wy) = flat(u), flat(v), flat(w)
    uz, vz = up(u), up(v)
    s2 = uz**2 + vz**2
    n2 = G * up(np.log(th))
    vws, de = np.sqrt(s2), np.hypot(ux - vy, vx + uy)
    fields = dict(
        tke=tke[mid],
        w=np.abs(w[mid]),
        wgrad=np.hypot(wx, wy),
        hvort=np.hypot(wy - vz, uz - wx),
        vws=vws,
        ri=-np.clip(n2 / np.maximum(s2, 1e-7), -5, 100),
        ti1=vws * de,
        speed=np.hypot(u[mid], v[mid]),
    )
    return fields | {"def": de, "n2": n2, "uz": uz, "vz": vz}


def waves(n2, uz, vz, box):
    """`over` and `wri` at every cell of a level, `box` giving the mean round it."""
    calm = np.maximum(box(n2), 1e-6)
    sheared = sum((m + BOOST * (a - m)) ** 2 for a, m in ((uz, box(uz)), (vz, box(vz))))
    stable = calm + BOOST * (n2 - calm)
    return 1 - n2 / calm, -np.clip(stable / np.maximum(sheared, 1e-7), -5, 100)


def given_up(z, rho, u, v, fx, fy):
    """EDR of the wave energy lost between the first and last of the levels given (box means; fx, fy: u'w' and v'w')."""
    dz = np.maximum(z[-1] - z[0], 10.0)
    c = len(z) // 2
    lost = u[c] * (rho[-1] * fx[-1] - rho[0] * fx[0]) + v[c] * (rho[-1] * fy[-1] - rho[0] * fy[0])
    return np.cbrt(np.maximum(lost / (rho[c] * dz), 0))


def profile(z, rho, u, v, theta, fx, fy, ground, rough):
    """{name of PROFILE: (level, ...)} from box means (level, ...; fx, fy: u'w' and v'w'), the mean height of the ground
    and its roughness."""
    dz = np.maximum(np.gradient(z, axis=0), 5.0)

    def up(a):
        return np.gradient(a, axis=0) / dz

    n2 = np.maximum(G * up(np.log(theta)), 1e-6)
    launch = np.argmax(z > ground + 500.0, axis=0)
    u0, v0 = (np.take_along_axis(a, launch[None], 0) for a in (u, v))
    along = (u * u0 + v * v0) / np.maximum(np.hypot(u0, v0), 0.1)
    blow = np.maximum(along, 2.0)
    sat = steepness(u, v, n2, rho, z, rough, launch)
    ri = n2 / np.maximum(up(u) ** 2 + up(v) ** 2, 1e-7)
    carried = np.where(sat > 0, rho * np.maximum(along, 0.0) ** 3 * sat**2 / np.sqrt(n2), 0.0)
    lost = np.maximum(-up(carried), 0.0) * (z > ground + 1000.0)
    scorer = 1e6 * (n2 / blow**2 - up(up(along)) / blow)
    high = z - ground
    low, above = ((high > a) & (high <= b) for a, b in ((300.0, 3000.0), (3000.0, 8000.0)))
    trap = [(scorer * dz * m).sum(axis=0) / np.maximum((dz * m).sum(axis=0), 1.0) for m in (low, above)]
    way = high > RISE

    def least(a):
        return np.where(way, np.minimum.accumulate(np.where(way, a, np.inf), axis=0), 0.0)

    through = np.maximum(least(-rho * (fx * u0 + fy * v0) / np.maximum(np.hypot(u0, v0), 0.1)), 0.0)
    return dict(
        through=through,
        clear=least(scorer),
        resat=np.sqrt(2 * through * np.sqrt(n2) / (rho * WAVENUMBER * blow**3)),
        sat=sat,
        satri=-np.clip(ri * (1 - sat) / (1 + np.sqrt(ri) * sat) ** 2, 0, 100),
        satedr=np.cbrt(blow * lost / rho),
        crit=np.sqrt(n2) / blow,
        scorer=scorer,
        trap=np.broadcast_to(trap[0] - trap[1], z.shape),
    )


def measures(f, height):
    """Every index at a height (m above the sea) over the middle of the box -> values in the order of NAMES, EXTRA."""
    c = HALF
    zc = f["z"][:, c, c]
    k = int(np.clip(np.argmin(np.abs(zc - height)), 1, LEVELS - 2))
    on = np.flatnonzero(np.abs(zc - height) <= REACH)
    lo, hi = max(min(k, *on), 1) if on.size else k, min(max(k, *on), LEVELS - 2) if on.size else k
    s = slice(lo - 1, hi + 2)
    fields = local(*(f[n][s] for n in ("u", "v", "w", "z", "theta", "tke")))
    near = np.s_[:, c - NEAR : c + NEAR + 1, c - NEAR : c + NEAR + 1]
    out = [q for n in FIELDS for q in (fields[n][near].max(), fields[n].mean())]
    uk, vk, wk = (f[n][k] for n in "uvw")
    drop = wk - wk.mean()
    apart = [np.mean((a[LAG:] - a[:-LAG]) ** 2) + np.mean((a[:, LAG:] - a[:, :-LAG]) ** 2) for a in (uk, vk)]
    ground = f["zs"][c, c]
    ridge = int(np.argmin(np.abs(zc - ground - 1500.0)))
    rough, agl = f["zs"].std(), height - ground
    over, wri = waves(*(fields[n][k - lo] for n in ("n2", "uz", "vz")), np.mean)
    j = slice(max(k - SPAN, 0), min(k + SPAN, LEVELS - 1) + 1)
    um, vm, wm = (f[n][j].mean(axis=(1, 2)) for n in "uvw")
    fx, fy = ((f[n][j] * f["w"][j]).mean(axis=(1, 2)) - m * wm for n, m in (("u", um), ("v", vm)))
    rho = (f["p"][j] / (RD * f["t"][j])).mean(axis=(1, 2))
    blow = max(np.hypot(uk.mean(), vk.mean()), 3.0)
    whole = dict(
        wsd=f["wsd"][k],
        flux=np.hypot((uk * drop).mean(), (vk * drop).mean()),
        wcol=f["wsd"][zc <= 12000.0].max(),
        sf=np.sqrt(sum(apart) / 4) / (LAG * DX) ** (1 / 3),
        orog=rough * np.hypot(f["u"][ridge], f["v"][ridge]).mean(),
        gust=f["gust"][c - NEAR : c + NEAR + 1, c - NEAR : c + NEAR + 1].max(),
        shallow=-agl,
        mixed=f["hpbl"].mean() - agl,
        steep=f["wsd"][k] * np.sqrt(max(fields["n2"][k - lo].mean(), 1e-6)) / blow**2,
        over=over[near[1:]].max(),
        wri=wri[near[1:]].max(),
        edrw=given_up(f["z"][j].mean(axis=(1, 2)), rho, um, vm, fx, fy),
        **{n: a[k - 1] for n, a in f["profile"].items()},
    )
    storm = []
    for n in STORM:
        a = np.maximum(-f[n] if n == "downdraft" else f[n], 0)  # no echo is below nought
        storm += [a[near[1:]].max(), a.max()]
    return [*out, *(whole[n] for n in WHOLE), agl, rough, *storm]


def surface(theta, z, value):
    """The height (y, x) at which the potential temperature of each column (level, y, x) passes a value."""
    th = np.maximum.accumulate(theta, axis=0)
    k = np.clip((th < value).sum(axis=0), 1, len(th) - 1)[None]
    (t0, z0), (t1, z1) = (tuple(np.take_along_axis(a, q, 0)[0] for a in (th, z)) for q in (k - 1, k))
    return z0 + np.clip((value - t0) / np.maximum(t1 - t0, 1e-6), 0, 1) * (z1 - z0)


def ripple(h):
    """Heights (y, x) less the plane that fits them best."""
    y, x = np.indices(h.shape)
    a = np.column_stack([np.ones(h.size), y.ravel(), x.ravel()])
    return h - (a @ np.linalg.lstsq(a, h.ravel(), rcond=None)[0]).reshape(h.shape)


def isentropes(f, height):
    """ISEN at a height (m above the sea) over the middle of the box."""
    c = HALF
    near = np.s_[c - NEAR : c + NEAR + 1, c - NEAR : c + NEAR + 1]
    zm, tm = (f[n].mean(axis=(1, 2)) for n in ("z", "theta"))
    values = np.interp(height + APART * np.arange(-1, 2), zm, np.maximum.accumulate(tm))
    low, mid, high = (ripple(surface(f["theta"], f["z"], v)) for v in values)
    k = int(np.clip(np.argmin(np.abs(zm - height)), 1, LEVELS - 2))
    n = np.sqrt(max(G * np.log(values[2] / values[0]) / (2 * APART), 1e-6))
    blow = max(np.hypot(f["u"][k].mean(), f["v"][k].mean()), 3.0)
    tall = np.abs(mid[near]).max()
    return [
        mid.std(),
        tall,
        tall * n / blow,
        np.hypot(*np.gradient(mid, DX))[near].max(),
        np.sqrt(max((low * high).mean(), 0)),
        (high - low)[near].max() / (2 * APART),
    ]


def above_sea(f, r):
    """An aircraft's height (m): what it reads below 18,000 ft, where altimeters are set to the pressure at the sea, if a
    pilot gives it; else the model's height of its pressure altitude."""
    if r["kind"] < 2 and r["alt"] < 5486:
        return r["alt"]
    lp = np.log(f["p"][:, HALF, HALF])
    return float(np.interp(-np.log(pressure(r["alt"])), -lp, f["z"][:, HALF, HALF]))


def one(ahead, grid, job):
    """An hour's rows with the air at each -> (table, points for the ranks)."""
    valid, weight, rows = job
    rng = np.random.default_rng(valid)
    n = round(COLUMNS_DRAWN * weight)
    j, i = (np.round(x).astype(int) for x in cell([r["lat"] for r in rows], [r["lon"] for r in rows], grid))
    j = np.concatenate([j, rng.integers(HALF, grid.ny - HALF, n)])
    i = np.concatenate([i, rng.integers(HALF, grid.nx - HALF, n)])
    try:
        with ThreadPoolExecutor(12) as pool:
            b, lead = boxes(valid, j, i, pool, ahead, grid)
            far = C.lightning(rows, *C.flashes(valid, pool))
    except (RuntimeError, AssertionError, OSError) as err:
        print(f"  {valid}: {err}", flush=True)
        return None
    out = []
    for q, (r, d) in enumerate(zip(rows, far)):
        f = air(b, q)
        h = above_sea(f, r)
        h = max(h, float(f["zs"][HALF, HALF]) + 10.0)
        got = [*measures(f, h), *isentropes(f, h)]
        band = min(int(max(h, 0) // BAND), BANDS - 1)
        out.append((r["kind"], r["time"], r["lat"], r["lon"], r["alt"], r["value"], r["wave"], r["storm"], valid, lead, weight, band, d, *got[len(NAMES):-len(ISEN)], *got[:len(NAMES)], *got[-len(ISEN):]))  # fmt: skip
    points = np.full((len(NAMES), BANDS, n), np.nan, np.float32)
    for q in range(n):
        f = air(b, len(rows) + q)
        for k, h in enumerate((np.arange(BANDS) + rng.random(BANDS)) * BAND):
            if h > f["zs"][HALF, HALF] + LOWEST:
                points[:, k, q] = measures(f, h)[: len(NAMES)]
    return np.array(out, np.float64), points


COLUMNS = (*C.REPORT, *EXTRA, *(f"i_{n}" for n in (*NAMES, *ISEN)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ahead", type=int, default=C.AHEAD, help="h: the shortest lead")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--most", type=int, help="stop after so many hours (a trial)")
    ap.add_argument("--others", type=int, default=OTHERS)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--severe", type=Path, default=Path("severe"))
    ap.add_argument("--edr", type=Path, nargs="+", default=[Path("edr/events.npz")])
    ap.add_argument("--out", type=Path, default=Path("cases"))
    ap.add_argument("--grid", choices=tuple(GRIDS), default="us")
    a = ap.parse_args()
    rows, sampled = C.load(a.severe, a.edr, lowest=0)
    ok = inside(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]), GRIDS[a.grid])
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        return C.gather(
            [r for r, k in zip(rows, ok) if k],
            sampled,
            a,
            lambda jobs: ex.map(partial(one, a.ahead, GRIDS[a.grid]), jobs),
            COLUMNS,
            t0,
        )


if __name__ == "__main__":
    raise SystemExit(main())
