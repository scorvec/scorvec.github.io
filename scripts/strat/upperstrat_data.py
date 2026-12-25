#!/usr/bin/env python3
"""Upper stratosphere, 100 -> 1 hPa, from the models that carry it (GDPS, GEFS, GFS and GEOS FP): data side.

Every model is reduced to the SAME diagnostics on its own levels, so the renderer (upperstrat.py) compares like with
like:
  u60   zonal-mean zonal wind at exactly 60 deg (the sudden-warming criterion latitude), per hemisphere
  capT  polar-cap temperature: the cos-weighted mean over 60-90 deg of the zonal-mean temperature
  maps  geopotential height and temperature at 5 and 1 hPa, 20-90 deg, on a 1 x 1 deg grid (GEFS and GFS)
GEFS and GFS also keep, for the sinking maps and the isentropic sections (column()), the 1 hPa pressure velocity (Pa/s,
positive down), the ageostrophic wind at 10 hPa (ageostrophic()), and at every level the temperature along the 90E-90W meridian across the pole and in the zonal mean, and
the residual (transformed Eulerian mean) circulation.
One instant per day: the init hour's field at every 24-hour step (migrating tides cancel in a zonal mean). The GEOS FP
analysis tail also keeps dT, the cos-weighted 85-90 deg mean of the zonal-mean temperature minus its value at 60 deg
(the polar vortex figure's gradient, nh_vortex.py).

Cycles: 00Z for every model; 12Z for GEFS, GFS and GDPS. GEOS FP is always read from its 00Z forecast (a 12Z update
reuses the day's 00Z read; see upperstrat.yml).

  gefs  NOAA GEFS, gec00 + gep01-30, 0.5 deg, days 0-35 from the 00Z run, 0-16 from 12Z (only the 00Z cycle runs to
        day 35). 1-7 and 20/30/70 hPa are in the pgrb2b files, 10/50/100 in pgrb2a. Byte-ranged from NOAA's S3 bucket
        through the .idx files (the site rule for NOAA data: S3, never NOMADS). Maps: the members' mean.
  gfs   NOAA GFS, pgrb2.0p25 (~22 MB of messages a step), days 0-16.
  gdps  ECCC GDPS, 15 km lat-lon GRIB2 from the dated MSC Datamart tree (hpfx.collab.science.gc.ca/YYYYMMDD/WXO-DD/...),
        days 0-10. Pressure levels 1, 5, 10, 20, 30, 50, 100 hPa only (no 2, 3, 7 or 70).
  aifssubs  AIFS-SUBS, 101 members, days 1-46 from 00Z, to 2 hPa: not fetched here but written in this form with the
        run itself (scripts/aifssubs/reduce.py, aifssubs_upper_<date>.npz on release aifs-subs-run).
  geos  NASA GMAO GEOS FP 00Z forecast (NCCS OPeNDAP fcast/inst3_3d_asm_Np), days 0-10, read SEQUENTIALLY and
        subset (only the rows and levels used): parallel OPeNDAP reads have silently returned corrupt data here before.

    python upperstrat_data.py fetch --model gfs --date 20260927 --hour 12 --out scripts/strat/data/upperstrat
    python upperstrat_data.py tail --days 4 --out assets/sst/data/upperstrat_tail.json     # GEOS FP analyses
    python upperstrat_data.py latest                    # newest cycle with GFS f384 on S3, as "YYYYMMDD HH"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*Ambiguous reference date.*")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts" / "lib"))
from webget import DEFAULT_UA

LEV_ALL = [100.0, 70.0, 50.0, 40.0, 30.0, 20.0, 10.0, 7.0, 5.0, 4.0, 3.0, 2.0, 1.0]
MAP_LEVELS = [5.0, 1.0]
LAT_N = np.arange(20.0, 90.0 + 1e-6, 1.0)  # map grid, ascending; SH uses -LAT_N
LON_1 = np.arange(0.0, 360.0 - 1e-6, 1.0)
HEMIS = ("nh", "sh")
KAPPA, A_EARTH = 0.2857, 6.371e6

MODELS = {  # days: the 00Z run's length (n_days gives 12Z's)
    "gefs": dict(name="GEFS", levels=[100.0, 70.0, 50.0, 30.0, 20.0, 10.0, 7.0, 5.0, 3.0, 2.0, 1.0], days=35),
    "gfs": dict(name="GFS", levels=[100.0, 70.0, 50.0, 40.0, 30.0, 20.0, 10.0, 7.0, 5.0, 3.0, 2.0, 1.0], days=16),
    "gdps": dict(name="GDPS", levels=[100.0, 50.0, 30.0, 20.0, 10.0, 5.0, 1.0], days=10),
    "geos": dict(name="GEOS FP", levels=list(LEV_ALL), days=10),
}
S3_GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
S3_GEFS = "https://noaa-gefs-pds.s3.amazonaws.com"
DATAMART = "https://hpfx.collab.science.gc.ca"
GEOS_FC = "https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/fcast/inst3_3d_asm_Np"
GEOS_AS = "https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/assim/inst3_3d_asm_Np"
UA = {"User-Agent": DEFAULT_UA}  # the site's honest one, for S3, the Datamart and NCCS alike


def log(*a):
    print(*a, flush=True)


def n_days(model: str, hour: str) -> int:
    """Forecast length in days of a model's run from `hour` (00 or 12): GEFS reaches day 35 only from 00Z."""
    return 16 if (model == "gefs" and hour == "12") else MODELS[model]["days"]


# ------------------------------------------------------------------------------------------------ reductions ---
def reduce_zonal(field: np.ndarray, lat: np.ndarray):
    """(nlat, nlon) global field -> {nh, sh: (value at 60 deg, cap 60-90 mean)} of its zonal mean."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zm = np.nanmean(field, axis=1)
    out = {}
    for h, s in (("nh", 1.0), ("sh", -1.0)):
        j60 = int(np.argmin(np.abs(lat - 60.0 * s)))
        m = (lat * s) >= 60.0 - 1e-6
        w = np.cos(np.deg2rad(lat[m]))
        out[h] = (float(zm[j60]), float((zm[m] * w).sum() / w.sum()))
    return out


def to_maps(field: np.ndarray, lat: np.ndarray, lon: np.ndarray):
    """(nlat, nlon) -> {nh: (71, 360), sh: (71, 360)} on LAT_N (SH: -LAT_N, ordered 20 -> 90 S) x LON_1, bilinear."""
    from scipy.interpolate import RegularGridInterpolator

    o = np.argsort(lat)
    la = lat[o]
    lo = np.mod(lon, 360.0)
    ol = np.argsort(lo)
    lo = lo[ol]
    g = field[o][:, ol]
    g = np.concatenate([g, g[:, :1]], axis=1)  # periodic in longitude
    lo = np.append(lo, lo[0] + 360.0)
    f = RegularGridInterpolator((la, lo), g, bounds_error=False, fill_value=np.nan)
    out = {}
    for h, s in (("nh", 1.0), ("sh", -1.0)):
        L, M = np.meshgrid(LAT_N * s, LON_1, indexing="ij")
        out[h] = f(np.column_stack([L.ravel(), M.ravel()])).reshape(L.shape).astype("float32")
    return out


def residual(t, v, om, levels, lat):
    """The transformed Eulerian mean (v* poleward, m/s; omega*, Pa/s) of (level, lat, lon) fields, v poleward and lat the
    distance from the equator in degrees. With X = [v'theta'] / d[theta]/dp, v* = [v] - dX/dp and omega* = [omega] +
    d(cos X)/(a cos dlat): the zonal means alone nearly cancel against the waves' heat transport. d[theta]/dp goes
    through ln theta in ln p (polar_descent.residual_shift says why)."""
    p = np.asarray(levels, float)[:, None] * 100.0
    fac = (1e5 / p) ** KAPPA  # theta / T
    lnp = np.log(p[:, 0])
    tbar, vbar = t.mean(-1), v.mean(-1)
    th = tbar * fac
    flux = ((v - vbar[..., None]) * (t - tbar[..., None])).mean(-1) * fac
    x = flux / (th / p * np.gradient(np.log(th), lnp, axis=0))
    phi = np.deg2rad(lat)
    cos = np.maximum(np.cos(phi), 1e-9)
    vs = vbar - np.gradient(x, lnp, axis=0) / p
    os = om.mean(-1) + np.gradient(cos * x, phi, axis=1) / (A_EARTH * cos)
    os[:, lat > 89.5] = np.nan
    return vs, os


def potential(div: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """The potential (level, lat, wavenumber) whose Laplacian on the unit sphere is div, zonal Fourier coefficients on
    the rings between the poles of a whole-degree grid, south pole first."""
    from scipy.linalg import solve_banded

    n, d = len(lat), np.deg2rad(lat[1] - lat[0])
    phi = np.deg2rad(lat)
    c, face = np.cos(phi[1:-1]), np.cos((phi[1:] + phi[:-1]) / 2)
    lo, up = face[:-1] / (c * d**2), face[1:] / (c * d**2)
    chi = np.zeros((len(div), n, div.shape[2]), complex)
    for m in range(div.shape[2]):
        ab = np.zeros((3, n - 2))
        ab[0, 1:], ab[2, :-1] = up[:-1], lo[1:]
        ab[1] = -(lo + up) - (np.sin(m * d) / d / c) ** 2 - 1e-9
        if m == 0:  # no gradient across the poles
            ab[1, 0] += lo[0]
            ab[1, -1] += up[-1]
        chi[:, 1:-1, m] = solve_banded((1, 1), ab, div[..., m].T).T
    chi[:, 0, 0], chi[:, -1, 0] = chi[:, 1, 0], chi[:, -2, 0]
    return chi


def eastward(q: np.ndarray) -> np.ndarray:
    """d/dlon of (..., lon) on a grid that goes round the globe."""
    return (np.roll(q, -1, -1) - np.roll(q, 1, -1)) / (4 * np.pi / q.shape[-1])


def converging(u: np.ndarray, v: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The irrotational part (m/s) of a global wind on a whole-degree grid, south pole first: the gradient of the
    potential whose Laplacian is the wind's divergence."""
    phi = np.deg2rad(lat)
    cos, face = np.maximum(np.cos(phi), 1e-9), np.cos((phi[1:] + phi[:-1]) / 2)
    flux = (v[1:] + v[:-1]) / 2 * face[:, None]
    div = (eastward(u)[1:-1] + np.diff(flux, axis=0) / (phi[1] - phi[0])) / cos[1:-1, None] * A_EARTH
    chi = np.fft.irfft(potential(np.fft.rfft(div, axis=1)[None], lat)[0], n=u.shape[1], axis=1)
    return eastward(chi) / (A_EARTH * cos[:, None]), np.gradient(chi, phi, axis=0) / A_EARTH


def whole_degrees(lat, lon):
    """Where a NOAA grid holds the whole degrees, 90S to 90N and 0 to 359E."""
    at = ((lat, np.arange(-90, 91)), (lon % 360, LON_1))
    return np.ix_(*(np.array([int(np.argmin(np.abs(ax - x))) for x in want]) for ax, want in at))


def smoothed(q: np.ndarray) -> np.ndarray:
    """Zonal Fourier coefficients of (level, lat, lon), waves 0 to POLE_WAVES, smoothed over POLE_SMOOTH deg of
    latitude and across the poles, where a ring goes on as the one opposite."""
    from scipy.ndimage import gaussian_filter1d

    c = np.fft.rfft(q, axis=-1)[..., : POLE_WAVES + 1]
    far = c * (-1.0) ** np.arange(POLE_WAVES + 1)
    n = int(4 * POLE_SMOOTH)
    c = np.concatenate([far[:, n:0:-1], c, far[:, -2 : -n - 2 : -1]], axis=1)
    return gaussian_filter1d(c, POLE_SMOOTH, axis=1)[:, n:-n]


def layered(c: np.ndarray, lnp: np.ndarray) -> np.ndarray:
    """(level, ...) smoothed over POLE_DEEP scale heights, each level weighed by the depth it stands for."""
    k = np.exp(-0.5 * ((lnp[:, None] - lnp) / POLE_DEEP) ** 2) * np.abs(np.gradient(lnp))
    return np.tensordot(k / k.sum(1, keepdims=True), c, 1)


def three_days(x: np.ndarray) -> np.ndarray:
    """(member or hemisphere, day, ...) as means of three days weighed 1-2-1, of two at either end."""
    out = 2 * x
    out[:, 1:] += x[:, :-1]
    out[:, :-1] += x[:, 1:]
    w = np.full(x.shape[1], 4.0, "float32")
    w[[0, -1]] = 3.0 if len(w) > 1 else 2.0
    return out / w.reshape(-1, *[1] * (x.ndim - 2))


def over_pole(msg: dict) -> dict:
    """The residual circulation on slices across the pole, {"pole": {hemi: (POLE_LON, POLE, POLE_LEVELS, place)}, "pole_ps":
    surface pressure, hPa}; places run from 40 deg on the slice's longitude over the pole to 40 deg on the opposite one.

    The zonal mean takes out what air gains and loses again as it follows the waves. At one place the same is done with
    the slope of the isentropes: omega* = omega + V . grad(theta) / (dtheta/dp), the vertical motion less the gliding
    along surfaces of constant theta; its zonal mean is the residual one of `residual` (to the terms that drops). What is
    left warms or cools the place, by -omega* (dtheta/dp) T/theta. The horizontal part is the irrotational wind that
    omega* needs for continuity. Smoothed around the globe, in latitude and in height (`smoothed`, `layered`); the days
    are averaged when every step is in (`three_days`)."""
    lat, lon = msg[("TMP", mb(POLE_LEVELS[0]))][1:]
    at = whole_degrees(lat, lon)
    t, u, v, om = (
        np.stack([msg[(k, mb(L))][0][at] for L in POLE_LEVELS]).astype("float64")
        for k in ("TMP", "UGRD", "VGRD", "VVEL")
    )
    la = np.arange(-90.0, 91.0)
    phi, p = np.deg2rad(la), np.array(POLE_LEVELS)[:, None, None] * 100.0
    lnp = np.log(p[:, 0, 0])
    n = len(LON_1)
    cos = np.maximum(np.cos(phi), 1e-9)[:, None]
    th = np.log(t * (1e5 / p) ** KAPPA)
    slope = np.fft.irfft(smoothed(np.gradient(th, lnp, axis=0)), n=n)
    slope = np.minimum(slope, -0.05) / p  # d ln(theta)/dp; a mixed layer has next to none
    along = (u * eastward(th) / cos + v * np.gradient(th, phi, axis=1)) / A_EARTH
    along[:, [0, -1]] = along[:, [1, -2]].mean(-1, keepdims=True)
    c = layered(smoothed(om + along / slope), lnp)
    w = np.fft.irfft(c, n=n)
    chi = potential(-(np.gradient(c, lnp, axis=0) / p)[:, 1:-1] * A_EARTH**2, la)
    north = np.fft.irfft(np.gradient(chi, phi, axis=1) / A_EARTH, n=n)
    warming = -w * slope * t * 86400.0
    ps = msg[("PRES", "surface")][0][at][None] / 100.0
    out = {"pole": {}, "pole_ps": {}}
    for h, s in (("nh", 1), ("sh", -1)):
        rows = [int(90 + s * x) for x in range(90 - POLE_REACH, 91)]

        def cut(f, a, turn=1.0, rows=rows):
            q = np.concatenate([f[:, rows, a], turn * f[:, rows[-2::-1], a + 180]], axis=1)
            if turn < 0:  # poleward on one side, away from the pole on the other
                q[:, POLE_REACH] = (q[:, POLE_REACH - 1] + q[:, POLE_REACH + 1]) / 2
            return q

        out["pole"][h] = np.array([[cut(w, a), cut(s * north, a, -1.0), cut(warming, a)] for a in POLE_LON])
        out["pole_ps"][h] = np.array([cut(ps, a)[0] for a in POLE_LON])
    return out


def ageostrophic(msg: dict) -> dict:
    """{hemi: (AGEO, LAT_N, LON_1)} at AGEO_LEVEL: the wind less the geostrophic wind of the height field (east, north),
    the wind's converging part (east, north), the height and omega. The NOAA grids hold every whole degree."""
    lat, lon = msg[("HGT", mb(AGEO_LEVEL))][1:]
    at = whole_degrees(lat, lon)
    u, v, z, w = (msg[(k, mb(AGEO_LEVEL))][0][at] for k in ("UGRD", "VGRD", "HGT", "VVEL"))
    la = np.arange(-90.0, 91.0)
    phi, d = np.deg2rad(la), np.deg2rad(1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_f = 9.80665 / (2 * 7.292e-5 * np.sin(phi) * A_EARTH)[:, None]
        ua = u + g_f * np.gradient(z, phi, axis=0)
        va = v - g_f * (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * d) / np.maximum(np.cos(phi), 1e-9)[:, None]
    ua[[0, -1]] = va[[0, -1]] = np.nan  # east and north mean nothing at the pole itself
    full = np.stack([ua, va, *converging(u, v, la), z, w]).astype("float32")
    return {"nh": full[:, 110:], "sh": full[:, 70::-1]}


def column(msg: dict, levels) -> dict:
    """What the maps and sections need beyond z and t, each {hemi: array}: "w", omega at 1 hPa; "cut", T from 20 deg on
    90E over the pole to 20 deg on 90W (level, place); in the zonal mean "zonal", T, and "vres" and "ores", the residual
    circulation (level, LAT_N). Pressure velocities in Pa/s, positive down. The NOAA grids hold every whole degree, so
    nothing is interpolated."""
    lat, lon = msg[("TMP", mb(levels[0]))][1:]
    t, v, om = (np.stack([msg[(var, mb(L))][0] for L in levels]) for var in ("TMP", "VGRD", "VVEL"))
    east, west = (int(np.argmin(np.abs(lon % 360 - x))) for x in (90.0, 270.0))
    out = {k: {} for k in COLUMN} | {"w": to_maps(*msg[("VVEL", "1 mb")]), "ageo": ageostrophic(msg)} | over_pole(msg)
    for h, s in (("nh", 1.0), ("sh", -1.0)):
        rows = [int(np.argmin(np.abs(lat - s * x))) for x in LAT_N]
        out["cut"][h] = np.concatenate([t[:, rows, east], t[:, rows[-2::-1], west]], axis=1)
        out["zonal"][h] = t[:, rows].mean(-1)
        out["vres"][h], out["ores"][h] = residual(t[:, rows], s * v[:, rows], om[:, rows], levels, LAT_N)
    return out


AGEO_LEVEL = 10.0  # hPa
AGEO = ("ua", "va", "uc", "vc", "z", "w")
COLUMN = ("w", "ageo", "cut", "zonal", "vres", "ores", "pole", "pole_ps")
POLE_LEVELS = [
    1000.0,
    850.0,
    700.0,
    500.0,
    300.0,
    200.0,
    150.0,
    100.0,
    70.0,
    50.0,
    30.0,
    20.0,
    10.0,
    7.0,
    5.0,
    3.0,
    2.0,
    1.0,
]
LOW = [L for L in POLE_LEVELS if L > 100.0]  # read for the slices across the pole alone
POLE_LON = (0, 45, 90, 135)  # deg E, each with the longitude opposite
POLE_REACH = 50  # deg of latitude on either side
POLE_WAVES = 5
POLE_SMOOTH = 5.0  # deg of latitude, a Gaussian's width
POLE_DEEP = 0.4  # scale heights
POLE = ("w", "v", "q")  # omega*, Pa/s; the wind along the slice, m/s; the warming omega* gives, K a day


# ------------------------------------------------------------------------------------------------ GRIB access ---
def http_get(url: str, rng: tuple[int, int] | None = None, tries: int = 5, timeout: int = 120) -> bytes:
    """GET with retries; a 404 is final at once (a file not uploaded yet must not cost 20 s of backoff)."""
    import urllib.error

    for k in range(tries):
        try:
            h = dict(UA)
            if rng:
                h["Range"] = f"bytes={rng[0]}-{rng[1] if rng[1] >= 0 else ''}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404) or k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def idx_of(url: str):
    """[(start, end, var, level)] from a NOAA .idx (end = -1 for the last message)."""
    lines = [l.split(":") for l in http_get(url + ".idx").decode().splitlines() if l.strip()]
    out = []
    for i, p in enumerate(lines):
        end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else -1
        out.append((int(p[1]), end, p[3], p[4]))
    return out


def decode(buf: bytes):
    """One GRIB2 message -> (values (nlat, nlon), lat (nlat,), lon (nlon,)) for a regular lat-lon grid."""
    import eccodes

    if buf[:4] != b"GRIB":
        raise ValueError("not a GRIB message")
    g = eccodes.codes_new_from_message(buf)
    try:
        nj, ni = eccodes.codes_get(g, "Nj"), eccodes.codes_get(g, "Ni")
        la0, la1 = (
            eccodes.codes_get(g, "latitudeOfFirstGridPointInDegrees"),
            eccodes.codes_get(g, "latitudeOfLastGridPointInDegrees"),
        )
        lo0, dlo = (
            eccodes.codes_get(g, "longitudeOfFirstGridPointInDegrees"),
            eccodes.codes_get(g, "iDirectionIncrementInDegrees"),
        )
        v = eccodes.codes_get_values(g).reshape(nj, ni).astype("float64")
        miss = eccodes.codes_get(g, "missingValue")
    finally:
        eccodes.codes_release(g)
    v[v == miss] = np.nan
    lat = np.linspace(la0, la1, nj)
    lon = lo0 + dlo * np.arange(ni)
    return v, lat, lon


def grib_messages(url: str, want: list[tuple[str, str]], gap: int = 150_000):
    """{(var, level): (values, lat, lon)} for the wanted (VAR, 'N mb') messages of one file, byte-ranged; messages
    closer than `gap` bytes share one request. Raises KeyError when the file lacks one."""
    idx = idx_of(url)
    pos = {}
    for k, (s, e, var, lev) in enumerate(idx):
        if (var, lev) in want and (var, lev) not in pos:
            pos[(var, lev)] = (s, e, k)
    miss = [w for w in want if w not in pos]
    if miss:
        raise KeyError(f"{url.rsplit('/', 1)[-1]} lacks {miss}")
    items = sorted(pos.items(), key=lambda kv: kv[1][0])
    groups, cur = [], [items[0]]
    for it in items[1:]:
        if it[1][0] - cur[-1][1][1] <= gap and cur[-1][1][1] >= 0:
            cur.append(it)
        else:
            groups.append(cur)
            cur = [it]
    groups.append(cur)
    out = {}
    for grp in groups:
        s0, e1 = grp[0][1][0], grp[-1][1][1]
        buf = http_get(url, (s0, e1))
        for key, (s, e, _) in grp:
            out[key] = decode(buf[s - s0 : (e - s0 + 1) if e >= 0 else None])
    return out


def mb(L: float) -> str:
    return f"{L:g} mb"


# ---------------------------------------------------------------------------------------------------- models ---
def _pack(zon: dict, levels, maps: dict | None):
    """zonal {level: {'u': reduce_zonal, 't': reduce_zonal}} -> u60/capT arrays (hemi, level)."""
    u = np.full((2, len(levels)), np.nan)
    t = u.copy()
    for j, L in enumerate(levels):
        for i, h in enumerate(HEMIS):
            u[i, j] = zon[L]["u"][h][0]
            t[i, j] = zon[L]["t"][h][1]
    return u, t, maps


def gfs_step(date: str, hour: str, fh: int):
    levels = MODELS["gfs"]["levels"]
    url = f"{S3_GFS}/gfs.{date}/{hour}/atmos/gfs.t{hour}z.pgrb2.0p25.f{fh:03d}"
    want = [(v, mb(L)) for L in (*LOW, *levels) for v in ("TMP", "UGRD", "VGRD", "VVEL")] + [("PRES", "surface")]
    want += [("HGT", mb(L)) for L in (*MAP_LEVELS, AGEO_LEVEL)]
    msg = grib_messages(url, want)
    zon = {
        L: {
            "u": reduce_zonal(msg[("UGRD", mb(L))][0], msg[("UGRD", mb(L))][1]),
            "t": reduce_zonal(msg[("TMP", mb(L))][0], msg[("TMP", mb(L))][1]),
        }
        for L in levels
    }
    maps = {(var, L): to_maps(*msg[(gv, mb(L))]) for L in MAP_LEVELS for var, gv in (("z", "HGT"), ("t", "TMP"))}
    maps |= column(msg, levels)
    return _pack(zon, levels, maps)


GEFS_A = {  # the levels in the pgrb2a files; the rest are in pgrb2b
    "TMP": {10.0, 50.0, 100.0, 200.0, 500.0, 700.0, 850.0, 1000.0},
    "UGRD": {10.0, 50.0, 100.0, 200.0, 300.0, 500.0, 700.0, 850.0, 1000.0},
    "VVEL": {850.0},
}
GEFS_A["VGRD"] = GEFS_A["UGRD"]


def gefs_step(args):
    date, hour, mem, fh = args
    levels = MODELS["gefs"]["levels"]
    base = f"{S3_GEFS}/gefs.{date}/{hour}/atmos"
    ua = f"{base}/pgrb2ap5/{mem}.t{hour}z.pgrb2a.0p50.f{fh:03d}"
    ub = f"{base}/pgrb2bp5/{mem}.t{hour}z.pgrb2b.0p50.f{fh:03d}"
    wa, wb = [("HGT", mb(AGEO_LEVEL)), ("PRES", "surface")], [("HGT", mb(L)) for L in MAP_LEVELS]
    for v, first in GEFS_A.items():
        for L in (*LOW, *levels):
            (wa if L in first else wb).append((v, mb(L)))
    try:
        with ThreadPoolExecutor(2) as ex:
            fa, fb = ex.submit(grib_messages, ua, wa), ex.submit(grib_messages, ub, wb)
            msg = {**fa.result(), **fb.result()}
    except Exception as e:  # noqa: BLE001
        return mem, fh, None, f"{type(e).__name__}: {str(e)[:120]}"
    zon = {
        L: {
            "u": reduce_zonal(msg[("UGRD", mb(L))][0], msg[("UGRD", mb(L))][1]),
            "t": reduce_zonal(msg[("TMP", mb(L))][0], msg[("TMP", mb(L))][1]),
        }
        for L in levels
    }
    maps = {(var, L): to_maps(*msg[(gv, mb(L))]) for L in MAP_LEVELS for var, gv in (("z", "HGT"), ("t", "TMP"))}
    maps |= column(msg, levels)
    return mem, fh, _pack(zon, levels, maps), None


GDPS_VAR = {"t": "AirTemp", "u": "WindU", "z": "GeopotentialHeight"}


def gdps_file(date: str, hour: str, fh: int, var: str, L: float):
    url = (
        f"{DATAMART}/{date}/WXO-DD/model_gdps/15km/{hour}/{fh:03d}/"
        f"{date}T{hour}Z_MSC_GDPS_{GDPS_VAR[var]}_IsbL-{int(L):04d}_LatLon0.15_PT{fh:03d}H.grib2"
    )
    return decode(http_get(url))


def gdps_step(date: str, hour: str, fh: int):
    levels = MODELS["gdps"]["levels"]
    jobs = [(v, L) for L in levels for v in ("t", "u")] + [("z", L) for L in MAP_LEVELS]
    with ThreadPoolExecutor(6) as ex:
        res = dict(zip(jobs, ex.map(lambda j: gdps_file(date, hour, fh, *j), jobs)))
    zon = {
        L: {
            "u": reduce_zonal(res[("u", L)][0], res[("u", L)][1]),
            "t": reduce_zonal(res[("t", L)][0], res[("t", L)][1]),
        }
        for L in levels
    }
    return _pack(zon, levels, {(v, L): to_maps(*res[(v, L)]) for L in MAP_LEVELS for v in ("z", "t")})


class Geos:
    """GEOS FP on NCCS OPeNDAP: one handle, sequential subset reads with retries (504s under load)."""

    def __init__(self, url):
        import xarray as xr

        self.d = None
        for k in range(5):
            try:
                d = xr.open_dataset(url, engine="netcdf4")
                if not np.issubdtype(d.time.dtype, np.datetime64):
                    raise RuntimeError("time axis not decoded")
                self.d = d
                break
            except Exception as e:  # noqa: BLE001
                log(f"  open {url.rsplit('/', 1)[-1]}: {str(e)[:90]}; retry")
                time.sleep(20 * (k + 1))
        if self.d is None:
            raise RuntimeError(f"GEOS FP unreachable: {url}")
        self.lev = self.d.lev.values
        self.lat = self.d.lat.values
        self.times = pd.DatetimeIndex(self.d.time.values)
        self.li = [int(np.argmin(np.abs(self.lev - L))) for L in LEV_ALL]
        assert np.allclose(self.lev[self.li], LEV_ALL), self.lev[self.li]
        self.l0, self.l1 = min(self.li), max(self.li)
        j60n, j60s = int(np.argmin(np.abs(self.lat - 60))), int(np.argmin(np.abs(self.lat + 60)))
        self.cap = {"nh": slice(j60n, len(self.lat), 2), "sh": slice(0, j60s + 1, 2)}

    def read(self, vars_, it, lev: slice, lat: slice, lon: slice, tries: int = 7):
        """Server errors (504s under load) are retried up to `tries` times; a slab that comes back mostly fill values
        (a step not posted yet) is retried only twice, so an unposted cycle fails in a minute, not ten."""
        empty = 0
        for k in range(tries):
            try:
                sub = self.d[list(vars_)].isel(time=it, lev=lev, lat=lat, lon=lon).load()
                out = {
                    v: np.where(np.abs(sub[v].values) < 1e10, sub[v].values, np.nan).astype("float64") for v in vars_
                }
                if not all(np.isfinite(out[v]).mean() > 0.99 for v in vars_):
                    empty += 1
                    raise RuntimeError("incomplete slab (not posted yet, or a partial read)")
                return out, sub.lat.values, sub.lon.values, sub.lev.values
            except Exception as e:  # noqa: BLE001
                if k == tries - 1 or empty >= 2:
                    raise
                log(f"    read t={it}: {str(e)[:90]}; retry")
                time.sleep(15 * (k + 1))

    def zonal(self, it):
        """{hemi: (u60, capT, dT)} at time index it, each (13,) in LEV_ALL order: dT is the cos-weighted 85-90 deg mean
        of the zonal-mean T minus its value at 60 deg (nh_vortex.polar_t's gradient)."""
        res = {}
        for h in HEMIS:
            f, lat, _, lev = self.read(("u", "t"), it, slice(self.l0, self.l1 + 1), self.cap[h], slice(None, None, 4))
            li = [int(np.argmin(np.abs(lev - L))) for L in LEV_ALL]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                zu, zt = np.nanmean(f["u"], -1)[li], np.nanmean(f["t"], -1)[li]  # (level, lat)
            s = 1.0 if h == "nh" else -1.0
            j60 = int(np.argmin(np.abs(lat - 60.0 * s)))
            w = np.cos(np.deg2rad(lat))
            cap, pole = (np.flatnonzero((lat * s) >= lo - 1e-6) for lo in (60.0, 85.0))
            cap_t, pole_t = ((zt[:, m] * w[m]).sum(-1) / w[m].sum() for m in (cap, pole))
            res[h] = (zu[:, j60], cap_t, pole_t - zt[:, j60])
        return res


def geos_forecast(date: str):
    g = Geos(f"{GEOS_FC}/inst3_3d_asm_Np.{date}_00")
    init = pd.Timestamp(f"{date[:4]}-{date[4:6]}-{date[6:8]}")
    steps = [int(np.argmin(np.abs(g.times - (init + pd.Timedelta(days=d))))) for d in range(MODELS["geos"]["days"] + 1)]
    if g.times[steps[0]] != init or len(set(steps)) != len(steps):
        raise RuntimeError(f"GEOS FP {date}: time axis {g.times[0]} .. {g.times[-1]}")
    # the last step first: NCCS lists a cycle before it has filled it, and a half-posted run must fail fast
    g.read(("t",), steps[-1], slice(g.l1, g.l1 + 1), g.cap["nh"], slice(None, None, 8))
    U = np.full((2, 1, len(steps), len(LEV_ALL)), np.nan)
    T = U.copy()
    for k, it in enumerate(steps):
        t0 = time.time()
        z = g.zonal(it)
        for i, h in enumerate(HEMIS):
            U[i, 0, k], T[i, 0, k] = z[h][:2]  # u60 and capT; dT is the analysis tail's alone
        log(f"  geos day {k}: NH u60 1 hPa {U[0, 0, k, -1]:+.1f}  SH {U[1, 0, k, -1]:+.1f}  ({time.time() - t0:.0f}s)")
    return U, T


# ----------------------------------------------------------------------------------------------------- fetch ---
def map_array(mp: dict) -> np.ndarray:
    """One step's {(var, L): {hemi: arr}} as (hemi, var z/t, level, lat, lon)."""
    return np.array([[[mp[(var, L)][h] for L in MAP_LEVELS] for var in ("z", "t")] for h in HEMIS], "float32")


def step_fields(mp: dict) -> dict:
    """One step's maps and, where the model has them, its column() fields, each (hemi, ...)."""
    return {"maps": map_array(mp), **{k: np.array([mp[k][h] for h in HEMIS], "float32") for k in COLUMN if k in mp}}


def save(out_dir: Path, model: str, date: str, hour: str, U, T, members: list[str], leads_h, note="", fields=None):
    """U/T (hemi, member, lead, level); fields: {name: (hemi, day, ...)}, the maps of GEFS, GFS and GDPS and the sections of the first two (an
    ensemble's are its members' mean; sd_t, sd_w, sd_w10, sd_ores and sd_pole the members' standard deviation of the temperature
    maps and of those fields)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{model}.npz"
    np.savez_compressed(
        p,
        init=f"{date[:4]}-{date[4:6]}-{date[6:8]}T{hour}:00",
        model=model,
        name=MODELS[model]["name"],
        levels=np.array(MODELS[model]["levels"]),
        leads_h=np.array(leads_h),
        members=np.array(members),
        u60=U.astype("float32"),
        capT=T.astype("float32"),
        note=note,
        **(fields | {"map_levels": np.array(MAP_LEVELS)} if fields else {}),
    )
    log(
        f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB): {U.shape[1]} member(s) x {U.shape[2]} days x {U.shape[3]} levels"
    )


def fetch(a) -> int:
    model, date, hour = a.model, a.date, a.hour
    if model == "geos" and hour != "00":
        raise SystemExit("GEOS FP is read from its 00Z forecast only")
    out = Path(a.out)
    out = out if out.is_absolute() else REPO / out
    cfg = MODELS[model]
    leads = [24 * d for d in range(n_days(model, hour) + 1)]
    t0 = time.time()
    if model == "geos":
        U, T = geos_forecast(date)
        save(out, model, date, hour, U, T, ["det"], leads)
    elif model in ("gfs", "gdps"):
        step = gfs_step if model == "gfs" else gdps_step
        U = np.full((2, 1, len(leads), len(cfg["levels"])), np.nan)
        T = U.copy()
        fields = []
        with ThreadPoolExecutor(4 if model == "gfs" else 2) as ex:
            for k, (u, t, mp) in enumerate(ex.map(lambda fh: step(date, hour, fh), leads)):
                U[:, 0, k], T[:, 0, k] = u, t
                if mp:
                    fields.append(step_fields(mp))
                log(f"  {model} day {k}: NH u60 1 hPa {u[0, -1]:+.1f}  SH {u[1, -1]:+.1f}")
        fields = {k: np.stack([f[k] for f in fields], axis=1) for k in fields[0]} if fields else None
        if fields and "pole" in fields:
            fields["pole"] = three_days(fields["pole"])
        save(out, model, date, hour, U, T, ["det"], leads, fields=fields)
    else:
        if a.require_full:
            last = f"{S3_GEFS}/gefs.{date}/{hour}/atmos/pgrb2bp5/gec00.t{hour}z.pgrb2b.0p50.f{leads[-1]:03d}.idx"
            try:
                http_get(last, tries=2)
            except Exception:  # noqa: BLE001
                raise SystemExit(
                    f"GEFS {date} {hour}Z: the control's day-{n_days(model, hour)} file is not on S3 (--require-full)"
                ) from None
        mems = (["gec00"] + [f"gep{i:02d}" for i in range(1, 31)])[: a.max_members]
        leads = leads[: a.max_days + 1]
        jobs = [(date, hour, m, fh) for m in mems for fh in leads]
        U = np.full((2, len(mems), len(leads), len(cfg["levels"])), np.nan)
        T = U.copy()
        size = (len(mems), len(leads), 2)
        cols = {
            "maps": np.full((*size, 2, len(MAP_LEVELS), len(LAT_N), len(LON_1)), np.nan, "float32"),
            "w": np.full((*size, len(LAT_N), len(LON_1)), np.nan, "float32"),
            "ageo": np.full((*size, len(AGEO), len(LAT_N), len(LON_1)), np.nan, "float32"),
            "cut": np.full((*size, len(cfg["levels"]), 2 * len(LAT_N) - 1), np.nan, "float32"),
            **{
                k: np.full((*size, len(cfg["levels"]), len(LAT_N)), np.nan, "float32")
                for k in ("zonal", "vres", "ores")
            },
            "pole": np.full((*size, len(POLE_LON), len(POLE), len(POLE_LEVELS), 2 * POLE_REACH + 1), np.nan, "float32"),
            "pole_ps": np.full((*size, len(POLE_LON), 2 * POLE_REACH + 1), np.nan, "float32"),
        }
        errs = []
        with ProcessPoolExecutor(a.procs) as ex:
            for n, (mem, fh, res, err) in enumerate(ex.map(gefs_step, jobs, chunksize=2)):
                mi, li = mems.index(mem), leads.index(fh)
                if res is None:
                    errs.append(f"{mem} f{fh:03d} {err}")
                    continue
                U[:, mi, li], T[:, mi, li], mp = res
                for k, v in step_fields(mp).items():
                    cols[k][mi, li] = v
                if n % 100 == 0:
                    log(f"  gefs {n + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
        for e in errs[:8]:
            log("  missing:", e)
        # the longest run of leads over which the control and at least 16 members are complete (a cycle whose
        # extended range is only partly uploaded is cut there, not dropped); members complete through it are kept
        step_ok = np.isfinite(U).all(axis=(0, 3)) & np.isfinite(T).all(axis=(0, 3))  # (member, lead)
        thru = np.cumprod(step_ok, axis=1).astype(bool)
        need = min(16, len(mems))
        good = thru[0] & (thru.sum(0) >= need)
        nl = int(np.argmin(good)) if not good.all() else len(leads)
        log(
            f"  gefs: {len(errs)} member-steps failed; complete to day {nl - 1} with {int(thru[:, max(nl - 1, 0)].sum())} members"
        )
        if nl < min(11, len(leads)):
            raise SystemExit(f"GEFS {date} {hour}Z: control + {need} members complete only to day {nl - 1}")
        keep = np.flatnonzero(thru[:, nl - 1])
        cols["pole"] = three_days(cols["pole"][:, :nl])
        notes = []
        if len(keep) < len(mems):
            notes.append(f"{len(mems) - len(keep)} incomplete member(s) dropped")
        if nl < len(leads):
            notes.append(f"cut at day {nl - 1}: the rest of the cycle was not on S3")
        fields = {k: np.stack([v[keep, li].mean(0) for li in range(nl)], axis=1) for k, v in cols.items()}
        fields["sd_t"] = np.stack([cols["maps"][keep, li][:, :, 1].std(0, ddof=1) for li in range(nl)], axis=1)
        for k in ("w", "ores"):
            fields[f"sd_{k}"] = np.stack([cols[k][keep, li].std(0, ddof=1) for li in range(nl)], axis=1)
        fields["sd_w10"] = np.stack([cols["ageo"][keep, li][:, :, -1].std(0, ddof=1) for li in range(nl)], axis=1)
        fields["sd_pole"] = np.stack([cols["pole"][keep, li][:, :, :, -1].std(0, ddof=1) for li in range(nl)], axis=1)
        kept = [mems[i] for i in keep]
        u, t = U[:, keep][:, :, :nl], T[:, keep][:, :, :nl]
        save(out, model, date, hour, u, t, kept, leads[:nl], note="; ".join(notes), fields=fields)
    log(f"{model} {date} {hour}Z: {time.time() - t0:.0f}s")
    return 0


# ------------------------------------------------------------------------------------------------------ tail ---
TAIL_SEED = HERE / "reference" / "upperstrat_tail_seed.json"


def load_tail(extra: Path | None = None) -> dict:
    h = {}
    for p in (TAIL_SEED, extra):
        if p is not None and Path(p).exists():
            h.update(json.loads(Path(p).read_text()).get("days", {}))
    return dict(sorted(h.items()))


TAIL_VARS = ("u60", "capT", "dT")  # Geos.zonal's, in its order


def tail(a) -> int:
    """GEOS FP analyses: the daily mean of the 00/06/12/18Z states of u60, capT and dT (both hemispheres, LEV_ALL). A
    day held without one of them (analysed before the tail carried dT) is analysed again."""
    out = Path(a.out)
    out = out if out.is_absolute() else REPO / out
    have = json.loads(out.read_text()).get("days", {}) if out.exists() else {}
    seed = load_tail(None) if a.seed_too else {}
    g = Geos(GEOS_AS)
    tn = g.times[-1]
    end = tn.normalize() if tn.hour >= 18 else tn.normalize() - pd.Timedelta(days=1)

    def held(k: str) -> bool:
        return all(v in have[k]["nh"] for v in TAIL_VARS) if k in have else k in seed

    window = pd.date_range(end - pd.Timedelta(days=a.days - 1), end, freq="D")
    days = [d for d in window if a.force or not held(f"{d:%Y-%m-%d}")]
    n = 0
    for d in days:
        t0 = time.time()
        acc = {h: [] for h in HEMIS}
        try:
            for hh in (0, 6, 12, 18):
                it = int(np.argmin(np.abs(g.times - (d + pd.Timedelta(hours=hh)))))
                if g.times[it] != d + pd.Timedelta(hours=hh):
                    raise RuntimeError(f"{d:%Y-%m-%d} {hh:02d}Z not in the archive")
                z = g.zonal(it)
                for h in HEMIS:
                    acc[h].append(z[h])
        except Exception as e:  # noqa: BLE001
            log(f"  {d:%Y-%m-%d}: {str(e)[:100]}")
            continue
        mean = {h: np.round(np.mean(acc[h], 0), 2) for h in HEMIS}  # (variable, level)
        have[f"{d:%Y-%m-%d}"] = {h: dict(zip(TAIL_VARS, mean[h].tolist())) for h in HEMIS}
        n += 1
        v = have[f"{d:%Y-%m-%d}"]
        log(
            f"  {d:%Y-%m-%d}: NH u60 10/5/1 hPa {v['nh']['u60'][6]:+.1f} {v['nh']['u60'][8]:+.1f} {v['nh']['u60'][12]:+.1f}  "
            f"SH {v['sh']['u60'][6]:+.1f} {v['sh']['u60'][8]:+.1f} {v['sh']['u60'][12]:+.1f}  ({time.time() - t0:.0f}s)"
        )
        if n % 5 == 0:
            _write_tail(out, have, a.keep)
    _write_tail(out, have, a.keep)
    log(f"GEOS FP tail: {n} new day(s), {min(len(have), a.keep)} kept -> {out}")
    return 0


def _write_tail(out: Path, have: dict, keep: int):
    ks = sorted(have)[-keep:]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "source": "GEOS FP inst3_3d_asm_Np analyses (NASA GMAO, NCCS OPeNDAP): daily mean of the "
                "00/06/12/18Z states; u60 = zonal-mean u at 60 deg (m/s), capT = cos-weighted "
                "60-90 deg mean of the zonal-mean T (K), dT = its cos-weighted 85-90 deg mean minus 60 deg (K)",
                "levels": LEV_ALL,
                "days": {k: have[k] for k in ks},
            },
            separators=(",", ":"),
        )
    )


def latest(a) -> int:
    """Newest 00Z or 12Z cycle, back up to three days, whose GFS f384 is on S3 - printed as "YYYYMMDD HH"."""
    now = pd.Timestamp.utcnow().tz_localize(None).normalize()
    for back in range(3):
        d = now - pd.Timedelta(days=back)
        for hour in ("12", "00"):
            url = f"{S3_GFS}/gfs.{d:%Y%m%d}/{hour}/atmos/gfs.t{hour}z.pgrb2.0p25.f384.idx"
            try:
                urllib.request.urlopen(urllib.request.Request(url, headers=UA, method="HEAD"), timeout=30)
                print(f"{d:%Y%m%d} {hour}")
                return 0
            except Exception:  # noqa: BLE001
                continue
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("--model", required=True, choices=list(MODELS))
    f.add_argument("--date", required=True)
    f.add_argument("--hour", choices=("00", "12"), default="00", help="cycle; GEOS FP is 00Z only")
    f.add_argument("--out", default=str(HERE / "data" / "upperstrat"))
    f.add_argument("--procs", type=int, default=6)
    f.add_argument("--max-members", type=int, default=31, help="GEFS test subset")
    f.add_argument("--max-days", type=int, default=35)
    f.add_argument(
        "--require-full", action="store_true", help="GEFS: fail at once unless the control's last step is on S3"
    )
    t = sp.add_parser("tail")
    t.add_argument("--days", type=int, default=4)
    t.add_argument("--keep", type=int, default=120)
    t.add_argument("--out", default=str(REPO / "assets" / "sst" / "data" / "upperstrat_tail.json"))
    t.add_argument("--force", action="store_true")
    t.add_argument("--seed-too", action="store_true", help="skip days already in the committed seed")
    sp.add_parser("latest")
    a = ap.parse_args()
    return {"fetch": fetch, "tail": tail, "latest": latest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
