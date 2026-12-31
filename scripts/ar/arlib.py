#!/usr/bin/env python3
"""Shared pieces of the atmospheric-river products (ar_det.py, ar_ens.py, ar_ext.py).

IVT, the AR variable (Ralph et al. 2004; Rutz et al. 2014; the AR scale of Ralph et al. 2019):

    IVT = (1/g) | ∫ q V dp |,   1000 hPa → 300 hPa, trapezoidal in p over the levels each model publishes

Surface masking (`integrate`): a layer between two levels counts only above the ground. A level below the surface
(p > surface pressure) is dropped; the layer that straddles the ground is integrated from the surface pressure to the
level above it, using that upper level's q·V (the below-ground value in the GRIB is an extrapolation, not air). Over
the ocean this changes nothing (ps ≥ 1000 hPa there, and the integral is capped at 1000 hPa for every model so that
the vertical range is identical); over the Sierra Nevada, Cascades and Rockies it removes the fictitious below-ground
transport that otherwise inflates IVT by 20-60 %.

Sources (hard rules): ECMWF open data from the Google Cloud mirror ONLY (scripts/ecmwf/rangefetch.py refuses any other
host); NOAA from the AWS S3 open-data buckets, byte-ranged through each file's .idx; ECCC from the MSC Datamart.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS / "ecmwf"))
sys.path.insert(0, str(SCRIPTS / "lib"))

G0 = 9.80665
UA = "scorvec.com data pipeline (+https://scorvec.com)"
THR = (250, 500, 750, 1000, 1250)  # Ralph et al. (2019) intensity steps, kg m-1 s-1
# the analysis box every model is cropped to: the North Pacific, North America, the Gulf and the western Atlantic
CROP = dict(lat=(5.0, 72.0), lon=(120.0, 335.0))
# map regions. at, box: a Lambert conformal map centred there, its left, right, lower and upper edges in 1000 km; extent:
# the longitudes and latitudes it reaches; sk: the IVT arrows' spacing in km. The ensemble maps use the first two
DOMAINS = {
    "pac": dict(label="North Pacific and the West Coast", at=(-165, 40), box=(-4.3, 4.35, -2.2, 2.68), extent=(129.0, 267.0, 8.0, 65.0),
                sk=230, towns=("Tokyo", "Honolulu", "San Francisco", "Seattle", "Anchorage")),
    "na": dict(label="North America and the Gulf", at=(-97, 39), box=(-3.4, 2.55, -1.95, 1.8), extent=(214.0, 301.0, 15.0, 56.0),
               sk=155, towns=("San Francisco", "Seattle", "Denver", "Houston", "Chicago", "Miami", "New York")),
    "wc": dict(label="West Coast close-up", at=(-131, 43), box=(-2.2, 1.7, -1.55, 1.6), extent=(194.0, 257.0, 25.0, 58.0),
               sk=100, towns=("San Diego", "San Francisco", "Portland", "Seattle", "Prince Rupert")),
}  # fmt: skip
TOWNS = {
    "Tokyo": (139.7, 35.7), "Honolulu": (-157.9, 21.3), "San Francisco": (-122.4, 37.8), "Seattle": (-122.3, 47.6),
    "Anchorage": (-149.9, 61.2), "Denver": (-105.0, 39.7), "Houston": (-95.4, 29.8), "Chicago": (-87.6, 41.9),
    "Miami": (-80.2, 25.8), "New York": (-74.0, 40.7), "San Diego": (-117.2, 32.7), "Portland": (-122.7, 45.5),
    "Prince Rupert": (-130.3, 54.3),
}  # fmt: skip
ENS_REGIONS = ("pac", "na")
COAST = json.loads((HERE / "data" / "coast_transect.json").read_text())
# the AR-scale points: every 2.5 deg of latitude from 30 to 55 N on the coastal transect, labelled with the nearest place
POINT_NAMES = {
    30.0: "Baja California (El Rosario)",
    32.5: "San Diego",
    35.0: "Point Conception / San Luis Obispo",
    37.5: "San Francisco Bay / Half Moon Bay",
    40.0: "Cape Mendocino",
    42.5: "Oregon south coast (Port Orford)",
    45.0: "Oregon central coast (Lincoln City)",
    47.5: "Olympic Peninsula",
    50.0: "Vancouver Island (north)",
    52.5: "Haida Gwaii / central BC coast",
    55.0: "Southeast Alaska (Ketchikan)",
}


def coast_points():
    """[(lat, point_lon_east, name)] for the 2.5-deg AR-scale points, read off the transect (first ocean point west of
    the coast on each 0.25-deg latitude)."""
    tr = {round(r["lat"], 2): r for r in COAST["transect"]}
    out = []
    for la, nm in POINT_NAMES.items():
        r = tr[round(la, 2)]
        out.append((la, r["point_lon"] % 360.0, nm))
    return out


def transect():
    """(lat array, point_lon east array) of the whole 0.25-deg coastal transect (24-58 N)."""
    tr = COAST["transect"]
    return np.array([r["lat"] for r in tr]), np.array([r["point_lon"] % 360.0 for r in tr])


# ── GRIB decoding ─────────────────────────────────────────────────────────────────────────────────────────────────
def split_grib(blob: bytes) -> list[bytes]:
    """Concatenated GRIB2 (or GRIB1) messages -> list of single messages."""
    out, o, n = [], 0, len(blob)
    while o < n:
        k = blob.find(b"GRIB", o)
        if k < 0:
            break
        ed = blob[k + 7]
        ln = int.from_bytes(blob[k + 8 : k + 16], "big") if ed == 2 else int.from_bytes(blob[k + 4 : k + 7], "big")
        out.append(blob[k : k + ln])
        o = k + ln
    return out


_GRID_CACHE: dict = {}
_GRID_LOCK = threading.Lock()


def _grid(ni, nj, la0, la1, lo0, di, crop):
    key = (ni, nj, round(la0, 4), round(la1, 4), round(lo0, 4), round(di, 5), tuple(crop["lat"]), tuple(crop["lon"]))
    with _GRID_LOCK:
        if key in _GRID_CACHE:
            return _GRID_CACHE[key]
    lat = np.linspace(la0, la1, nj)
    lon = (lo0 + di * np.arange(ni)) % 360.0
    jo = np.argsort(lat)
    lat_s = lat[jo]
    io = np.argsort(lon)
    lon_s = lon[io]
    jj = jo[(lat_s >= crop["lat"][0] - 1e-6) & (lat_s <= crop["lat"][1] + 1e-6)]
    ii = io[(lon_s >= crop["lon"][0] - 1e-6) & (lon_s <= crop["lon"][1] + 1e-6)]
    g = (jj, ii, lat[jj], lon[ii])
    with _GRID_LOCK:
        _GRID_CACHE[key] = g
    return g


def decode(msg: bytes, crop=CROP):
    """One GRIB message -> (meta dict, values (lat asc, lon asc 0-360) cropped, lat, lon)."""
    import eccodes as ec

    g = ec.codes_new_from_message(msg)
    try:
        meta = {k: ec.codes_get(g, k) for k in ("shortName", "typeOfLevel", "level", "Ni", "Nj")}
        for k in ("perturbationNumber", "forecastTime", "stepRange"):
            try:
                meta[k] = ec.codes_get(g, k)
            except Exception:  # noqa: BLE001
                meta[k] = None
        la0 = ec.codes_get(g, "latitudeOfFirstGridPointInDegrees")
        la1 = ec.codes_get(g, "latitudeOfLastGridPointInDegrees")
        lo0 = ec.codes_get(g, "longitudeOfFirstGridPointInDegrees")
        di = ec.codes_get(g, "iDirectionIncrementInDegrees")
        ni, nj = meta["Ni"], meta["Nj"]
        v = ec.codes_get_values(g).reshape(nj, ni)
        try:
            if ec.codes_get(g, "bitmapPresent"):
                miss = ec.codes_get(g, "missingValue")
                v = np.where(v == miss, np.nan, v)
        except Exception:  # noqa: BLE001
            pass
    finally:
        ec.codes_release(g)
    jj, ii, lat, lon = _grid(ni, nj, la0, la1, lo0, di, crop)
    return meta, v[np.ix_(jj, ii)].astype("float32"), lat, lon


# ── physics ───────────────────────────────────────────────────────────────────────────────────────────────────────
def integrate(levels_hpa, q, u, v, ps=None, top=300.0, bottom=1000.0):
    """IVT east/north components (kg m-1 s-1) from q (kg/kg), u, v (m/s) on pressure levels.

    levels_hpa: 1-D, any order; q/u/v: (lev, ...) matching it. ps: surface pressure (Pa) or None (no masking).
    Layers are trapezoids between adjacent levels within [top, bottom] hPa; see the module docstring for the
    below-ground rule."""
    lv = np.asarray(levels_hpa, float)
    o = np.argsort(-lv)
    lv = lv[o]
    keep = (lv <= bottom + 1e-6) & (lv >= top - 1e-6)
    lv = lv[keep]
    q = np.asarray(q)[o][keep]
    u = np.asarray(u)[o][keep]
    v = np.asarray(v)[o][keep]
    p = lv * 100.0
    fu = q * u
    fv = q * v
    ivte = np.zeros(q.shape[1:], "float64")
    ivtn = np.zeros(q.shape[1:], "float64")
    psb = None if ps is None else np.minimum(np.asarray(ps, float), bottom * 100.0)
    for k in range(len(p) - 1):
        pb, pt = p[k], p[k + 1]
        if psb is None:
            w = pb - pt
            ivte += 0.5 * (fu[k] + fu[k + 1]) * w
            ivtn += 0.5 * (fv[k] + fv[k + 1]) * w
            continue
        w = np.clip(np.minimum(pb, psb) - pt, 0.0, None)
        below = psb < pb  # the lower level is under the ground here
        fe = np.where(below, fu[k + 1], fu[k])
        fn = np.where(below, fv[k + 1], fv[k])
        ivte += 0.5 * (fe + fu[k + 1]) * w
        ivtn += 0.5 * (fn + fv[k + 1]) * w
    return (ivte / G0).astype("float32"), (ivtn / G0).astype("float32")


def q_from_rh(rh, t, p_hpa):
    """Specific humidity (kg/kg) from relative humidity (%), temperature (K) and pressure (hPa). Saturation vapour
    pressure over water (Bolton 1980) at every temperature: the NCEP/ECCC RH fields' convention differs below 0 C, which
    matters only in the cold upper levels that carry little vapour."""
    tc = np.asarray(t, float) - 273.15
    es = 6.112 * np.exp(17.67 * tc / (tc + 243.5))
    e = np.clip(np.asarray(rh, float), 0, 100) / 100.0 * es
    p = np.asarray(p_hpa, float)
    return (0.622 * e / np.maximum(p - 0.378 * e, 1.0)).astype("float32")


def ar_rank(series, dt_h: float = 6.0):
    """Ralph et al. (2019) AR category from an IVT time series at a point: preliminary rank from the spell's peak IVT
    (250/500/750/1000/1250 -> 1..5), one lower if the spell (IVT >= 250) lasts under 24 h, one higher if 48 h or longer,
    capped at 5. Returns (rank, peak, duration h, first index) of the strongest spell; rank 0 = no AR.
    Duration = number of 6-hourly samples at/above 250 times 6 h."""
    s = np.asarray(series, float)
    best = (0, 0.0, 0.0, None)
    i, n = 0, len(s)
    while i < n:
        if s[i] >= 250:
            j = i
            while j + 1 < n and s[j + 1] >= 250:
                j += 1
            peak = float(s[i : j + 1].max())
            dur = dt_h * (j - i + 1)
            r = int(np.searchsorted(THR, peak, side="right"))
            if dur < 24:
                r -= 1
            elif dur >= 48:
                r += 1
            r = int(np.clip(r, 0, 5))
            if (r, peak) > (best[0], best[1]):
                best = (r, peak, dur, i)
            i = j + 1
        else:
            i += 1
    return best


def daily_ranks(series, valid, dt_h=6.0):
    """Per UTC day: the Ralph rank of the strongest AR spell that is under way during that day (a spell is rated over its
    whole length within the forecast, then credited to every day it touches). Returns {YYYY-MM-DD: rank}."""
    import pandas as pd

    s = np.asarray(series, float)
    days = [pd.Timestamp(t).strftime("%Y-%m-%d") for t in valid]
    out = dict.fromkeys(days, 0)
    i, n = 0, len(s)
    while i < n:
        if s[i] >= 250:
            j = i
            while j + 1 < n and s[j + 1] >= 250:
                j += 1
            peak = float(s[i : j + 1].max())
            dur = dt_h * (j - i + 1)
            r = int(np.searchsorted(THR, peak, side="right"))
            r = int(np.clip(r - 1 if dur < 24 else (r + 1 if dur >= 48 else r), 0, 5))
            for k in range(i, j + 1):
                out[days[k]] = max(out[days[k]], r)
            i = j + 1
        else:
            i += 1
    return out


# ── HTTP ──────────────────────────────────────────────────────────────────────────────────────────────────────────
class Ledger:
    """Bytes and requests per source, for the cost report."""

    def __init__(self):
        self.b = {}
        self.n = {}
        self.lock = threading.Lock()

    def add(self, src, nbytes):
        with self.lock:
            self.b[src] = self.b.get(src, 0) + nbytes
            self.n[src] = self.n.get(src, 0) + 1

    def report(self):
        return {k: {"MB": round(self.b[k] / 1e6, 1), "requests": self.n[k]} for k in sorted(self.b)}


LEDGER = Ledger()


def http_get(url, rng=None, tries=4, timeout=90, src="http", backoff=3.0):
    import requests

    h = {"User-Agent": UA}
    if rng:
        h["Range"] = f"bytes={rng[0]}-{'' if rng[1] is None or rng[1] < 0 else rng[1]}"
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, headers=h, timeout=(20, timeout))
            if r.status_code in (200, 206):
                LEDGER.add(src, len(r.content))
                return r.content
            if r.status_code == 404:
                return None
            last = RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(2 + backoff * k)
    raise RuntimeError(f"{url}: {last}")


def idx_records(url):
    """NOAA .idx -> [(start, end_or_None, var, level, step text)]."""
    txt = http_get(url + ".idx", src="aws-s3")
    if txt is None:
        return None
    lines = [l.split(":") for l in txt.decode().splitlines() if l.strip()]
    out = []
    for i, p in enumerate(lines):
        end = int(lines[i + 1][1]) - 1 if i + 1 < len(lines) else None
        out.append((int(p[1]), end, p[3], p[4], p[5]))
    return out


# ── deterministic model readers: each returns, per step, {"q","u","v": (lev, lat, lon), "ps", "msl"} on its grid ──
ECMWF_LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300)
GFS_LEVELS = (1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300)
GDPS_LEVELS = (1000, 985, 970, 950, 925, 900, 875, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400, 350, 300)


def _assemble(recs, levels, qkey="q", ukey="u", vkey="v"):
    lat = lon = None
    f = {}
    for (name, lev), (vals, la, lo) in recs.items():
        f[(name, lev)] = vals
        lat, lon = la, lo
    out = {"lat": lat, "lon": lon, "levels": list(levels)}
    for key, nm in (("q", qkey), ("u", ukey), ("v", vkey)):
        out[key] = np.stack([f[(nm, L)] for L in levels])
    out["ps"] = f.get(("ps", 0))
    out["msl"] = f.get(("msl", 0))
    return out


def ecmwf_step(date, hh, model, step, levels=ECMWF_LEVELS, crop=CROP, resol="0p25"):
    """The IFS control ("ifs", stream oper; resol "0p1": its 0.1-degree run) or AIFS single ("aifs-single") from the
    Google mirror: q/u/v on `levels`, surface pressure and MSLP for one step. None if the step is not on the mirror (the
    cycle stays partial)."""
    import rangefetch as rf

    try:
        files = rf.oper_files(date, hh, model, int(step), resol)
    except rf.IndexUnavailable as e:
        if e.not_found:
            return None
        raise
    blob = b""
    for rel, idx in files:
        want = rf.select(idx, param=["q", "u", "v"], levelist=list(levels)) + rf.select(idx, param=["sp", "msl"])
        want = [
            e
            for e in want
            if (e.get("levtype") == "pl") or (e.get("param") in ("sp", "msl") and e.get("levtype") == "sfc")
        ]
        if want:
            blob += rf.fetch_ranges(rel, rf.coalesce(want, max_gap=256 * 1024))
    LEDGER.add("ecmwf-google", len(blob))
    recs = {}
    for m in split_grib(blob):
        meta, v, la, lo = decode(m, crop)
        sn = meta["shortName"]
        if meta["typeOfLevel"] == "isobaricInhPa":
            recs[(sn, int(meta["level"]))] = (v, la, lo)
        elif sn in ("sp", "msl"):
            recs[("ps" if sn == "sp" else "msl", 0)] = (v, la, lo)
    d = _assemble(recs, levels)
    d["msl"] = None if d["msl"] is None else d["msl"] / 100.0
    return d


GFS_S3 = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"


def gfs_step(date, hh, step, levels=GFS_LEVELS, crop=CROP, workers=12):
    """GFS 0.25 deg pgrb2 from AWS S3 (noaa-gfs-bdp-pds), byte-ranged per record through the .idx."""
    url = f"{GFS_S3}/gfs.{date}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{int(step):03d}"
    recs_idx = idx_records(url)
    if recs_idx is None:
        return None
    lev_txt = {f"{L} mb": L for L in levels}
    want = []
    for s, e, var, lev, _ in recs_idx:
        if var in ("SPFH", "UGRD", "VGRD") and lev in lev_txt:
            want.append((s, e, {"SPFH": "q", "UGRD": "u", "VGRD": "v"}[var], lev_txt[lev]))
        elif var == "PRES" and lev == "surface":
            want.append((s, e, "ps", 0))
        elif var == "PRMSL" and lev == "mean sea level":
            want.append((s, e, "msl", 0))
    need = 3 * len(levels) + 2
    if len(want) < need:
        raise RuntimeError(f"GFS f{step:03d}: {len(want)}/{need} records in the idx")

    def one(w):
        s, e, nm, L = w
        b = http_get(url, (s, e), src="aws-s3")
        if b is None or not b.startswith(b"GRIB"):
            raise RuntimeError(f"GFS f{step:03d} {nm}{L}: bad range")
        _meta, v, la, lo = decode(b, crop)
        return (nm, L), (v, la, lo)

    with ThreadPoolExecutor(workers) as ex:
        recs = dict(ex.map(one, want))
    d = _assemble(recs, levels)
    d["msl"] = d["msl"] / 100.0
    return d


DATAMART = "https://hpfx.collab.science.gc.ca"
GDPS_VARS = {
    "q": "SpecificHumidity_IsbL-{L:04d}",
    "u": "WindU_IsbL-{L:04d}",
    "v": "WindV_IsbL-{L:04d}",
    "ps": "Pressure_Sfc",
    "msl": "Pressure_MSL",
}


def gdps_url(date, hh, step, var):
    return (
        f"{DATAMART}/{date}/WXO-DD/model_gdps/15km/{hh}/{int(step):03d}/"
        f"{date}T{hh}Z_MSC_GDPS_{var}_LatLon0.15_PT{int(step):03d}H.grib2"
    )


def gdps_step(date, hh, step, levels=GDPS_LEVELS, crop=CROP, workers=8):
    """ECCC GDPS 15 km lat-lon from the MSC Datamart: one file per variable, level and step."""
    jobs = [(k, L, GDPS_VARS[k].format(L=L)) for k in ("q", "u", "v") for L in levels] + [
        ("ps", 0, GDPS_VARS["ps"]),
        ("msl", 0, GDPS_VARS["msl"]),
    ]

    def one(j):
        k, L, var = j
        # the Datamart drops connections under load (connect timeouts seen 2026-10-07): more and longer retries
        b = http_get(gdps_url(date, hh, step, var), src="datamart", timeout=120, tries=7, backoff=10.0)
        if b is None:
            return (k, L), None
        _meta, v, la, lo = decode(b, crop)
        return (k, L), (v, la, lo)

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, jobs))
    if any(v is None for v in res.values()):
        miss = [f"{k}{L}" for (k, L), v in res.items() if v is None]
        print(f"  GDPS {date} {hh}Z +{step}h: missing {len(miss)} files ({', '.join(miss[:6])})", flush=True)
        return None
    d = _assemble(res, levels)
    if np.nanmax(d["q"]) > 0.5:  # sanity: kg/kg (a g/kg field would read ~20)
        raise RuntimeError("GDPS specific humidity is not in kg/kg")
    # Datamart GDPS surface pressure and MSLP are in Pa? check the magnitude rather than trusting it
    if d["ps"] is not None and np.nanmedian(d["ps"]) < 2000:
        d["ps"] = d["ps"] * 100.0
    d["msl"] = d["msl"] / 100.0 if np.nanmedian(d["msl"]) > 2000 else d["msl"]
    return d


MODELS = {
    "aifs": dict(
        label="ECMWF AIFS single",
        short="AIFS",
        levels=ECMWF_LEVELS,
        res="0.25°",
        src="ECMWF open data (Google Cloud mirror), aifs-single oper",
    ),
    "ifs": dict(
        label="ECMWF IFS control",
        short="IFS",
        levels=ECMWF_LEVELS,
        res="0.25°",
        src="ECMWF open data (Google Cloud mirror), ifs oper",
    ),
    "gfs": dict(label="NCEP GFS", short="GFS", levels=GFS_LEVELS, res="0.25°", src="NOAA GFS pgrb2 0.25° (AWS S3)"),
    "gdps": dict(
        label="ECCC GDPS", short="GDPS", levels=GDPS_LEVELS, res="0.15°", src="ECCC GDPS 15 km lat-lon (MSC Datamart)"
    ),
}


def read_step(model, date, hh, step, resol="0p25"):
    """One step of a model's run (resol: the IFS control's grid, "0p25" or "0p1"; the other models have one grid)."""
    if model == "aifs":
        return ecmwf_step(date, hh, "aifs-single", step)
    if model == "ifs":
        return ecmwf_step(date, hh, "ifs", step, resol=resol)
    if model == "gfs":
        return gfs_step(date, hh, step)
    if model == "gdps":
        return gdps_step(date, hh, step)
    raise ValueError(model)


def ivt_of(d, levels=None):
    """(ivt, ivte, ivtn) from a read_step dict (optionally on a subset of its levels)."""
    lv = d["levels"]
    sel = list(range(len(lv))) if levels is None else [lv.index(L) for L in levels]
    e, n = integrate([lv[i] for i in sel], d["q"][sel], d["u"][sel], d["v"][sel], d["ps"])
    return np.hypot(e, n), e, n


def nearest_idx(axis, vals):
    axis = np.asarray(axis)
    return np.array([int(np.argmin(np.abs(axis - v))) for v in np.atleast_1d(vals)])


# ── map drawing ───────────────────────────────────────────────────────────────────────────────────────────────────
# IVT palette: two greys for sub-AR transport (100-250), then the AR range in bands that split each Ralph-scale step
# (250/500/750/1000/1250) in two, mint -> teal -> blue -> plum, darker with every band. The weeks 3-5 maps' family.
IVT_LEV = [100, 175, 250, 375, 500, 625, 750, 875, 1000, 1250, 1500]
IVT_COL = [
    "#e4e4df",
    "#cfcfc7",
    "#bde6d8",
    "#86d0c4",
    "#50b1b6",
    "#318dac",
    "#2d689f",
    "#36428a",
    "#4b2474",
    "#6a1560",
    "#2b0930",
]
OUTLINE = "#e8590c"  # the rivers' outline and the ensembles' half-of-the-members line, against the blues
MAP_DPI = 115  # with FRAME_W: 1610 pixels, the stage's width on a wide monitor
FRAME_W = 14.0
FOOT = 0.9  # inches under a map: its colour bar and what it is of
BLUE = "#246a92"  # the headings' colour


def ivt_cmap():
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cm = ListedColormap(IVT_COL[:-1])
    cm.set_over(IVT_COL[-1])
    return cm, BoundaryNorm(IVT_LEV, cm.N)


def map_projection(dom):
    import cartopy.crs as ccrs

    lon, lat = dom["at"]
    return ccrs.LambertConformal(central_longitude=lon, central_latitude=lat, standard_parallels=(25, 55))


def map_axes(dom):
    """A figure holding one map of the region under a masthead and over a colour bar (heading, colour_bar)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()
    x0, x1, y0, y1 = dom["box"]
    k = house.type_scale()  # the figure comes out smaller by it, its type at the size asked for
    fig = plt.figure(figsize=(FRAME_W, k * (house.MAST + FOOT) + FRAME_W * 0.96 * (y1 - y0) / (x1 - x0)))
    h = fig.get_figheight()
    ax = fig.add_axes([0.02, (FOOT - 0.05) / h, 0.96, 1 - (house.MAST + FOOT) / h], projection=map_projection(dom))
    ax.set_xlim(1e6 * x0, 1e6 * x1)
    ax.set_ylim(1e6 * y0, 1e6 * y1)
    return fig, ax


def map_features(ax, dom, anomaly=False):
    """Sea, land, coasts, a faint graticule and a few towns; ``anomaly``: the pale ground of a map in browns."""
    import cartopy.crs as ccrs
    import house

    house.land(ax, **({"colour": house.LAND_PLAIN, "sea": house.PAPER} if anomaly else {}))
    ax.gridlines(color=house.BORDER, lw=0.4, alpha=0.45, linestyle=(0, (1, 3)), xlocs=range(-180, 181, 20), ylocs=range(10, 71, 10), zorder=5)  # fmt: skip
    x0, x1, y0, y1 = (1e6 * v for v in dom["box"])
    for name in dom["towns"]:
        x, y = ax.projection.transform_point(*TOWNS[name], ccrs.PlateCarree())
        if x0 < x < x1 and y0 < y < y1:
            ax.plot(x, y, "o", ms=4.2, color=house.INK, mec="white", mew=0.9, zorder=8)
            house.halo(ax.annotate(name, (x, y), xytext=(6, 2), textcoords="offset points", fontsize=9.6, zorder=8))


def heading(fig, kicker, title, sub):
    """The masthead: which model and run, what and when, and how to read it (the method lives in the page's guide)."""
    import house

    house.masthead(fig, kicker.upper(), title, sub, BLUE, left=0.02 * fig.get_figwidth())


def colour_bar(fig, mappable, ticks, key, extend="neither", ticklabels=None):
    """A colour bar under the panel at the left, and what it is of (``key``, one or two lines) beside it."""
    h = fig.get_figheight()
    cax = fig.add_axes([0.03, 0.46 / h, 0.5, 0.17 / h])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend, ticks=ticks)
    if ticklabels is not None:
        cb.ax.set_xticklabels(ticklabels)
    cax.tick_params(length=0, labelsize=9.6)
    fig.text(0.555, 0.545 / h, key, fontsize=10.5, fontweight="semibold", va="center", linespacing=1.3)
    return cb


def on_map(ax, lon, lat):
    """The grid's points in the map's own coordinates. Contours are drawn there by matplotlib's Axes: GeoAxes projects
    every polygon by itself, many times slower."""
    import cartopy.crs as ccrs

    xyz = ax.projection.transform_points(ccrs.PlateCarree(), *np.meshgrid(lon, lat))
    return xyz[..., 0], xyz[..., 1]


def shade(ax, lon, lat, f, levels, cmap, norm, extend="max", zorder=2):
    from matplotlib.axes import Axes

    return Axes.contourf(ax, *on_map(ax, lon, lat), f, levels=levels, cmap=cmap, norm=norm, extend=extend, zorder=zorder)  # fmt: skip


def lines(ax, lon, lat, f, levels, zorder=4, **kw):
    from matplotlib.axes import Axes

    return Axes.contour(ax, *on_map(ax, lon, lat), f, levels=levels, zorder=zorder, **kw)


COAST_H = 8.6  # the coast charts' height in inches


def coast_axes(kicker, title, sub, days):
    """The coast chart, latitude along the coastal transect against time, with the place names on the left, the masthead
    above and the colour bar below; days: the run's length, which sets the date labels. Returns (fig, ax)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import house

    house.apply()
    fig = plt.figure(figsize=(FRAME_W, COAST_H))
    w, h = fig.get_size_inches()
    left, bottom = 2.0, FOOT + 0.55
    ax = fig.add_axes([left / w, bottom / h, 1 - (left + 0.25) / w, 1 - (house.MAST + bottom) / h])
    tl, _ = transect()
    pts = coast_points()
    ax.set_yticks([p[0] for p in pts])
    ax.set_yticklabels([f"{p[2].split(' (')[0].split(' / ')[0]}  {p[0]:g}°N" for p in pts], fontsize=9.6)
    ax.set_ylim(tl.min(), tl.max())
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1 if days <= 8 else 2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %-d\n%b"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]) if days <= 8 else mdates.DayLocator())
    ax.tick_params(axis="x", labelsize=9.6)
    ax.grid(True, axis="x", alpha=0.3)
    heading(fig, kicker, title, sub)
    return fig, ax


def block_mean(a, k):
    """Means over blocks of k cells along each axis of a 1-D or 2-D array; edge cells that do not fill a block dropped."""
    a = np.asarray(a)
    if a.ndim == 1:
        return a[: len(a) // k * k].reshape(-1, k).mean(1)
    nj, ni = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:nj, :ni].reshape(nj // k, k, ni // k, k).mean((1, 3))


def ivt_frame(out, lat, lon, ivt, ivte, ivtn, dom, head, msl=None, ar=None):
    """One IVT map: shaded magnitude, vectors where IVT >= 250, optional MSLP contours (every 4 hPa) and the outline of
    the atmospheric rivers (ar = (lat, lon, mask) on the detection grid, ardetect). head: heading()'s three texts."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from matplotlib.axes import Axes
    from scipy.ndimage import gaussian_filter, map_coordinates

    import house

    pc = ccrs.PlateCarree()
    fig, ax = map_axes(dom)
    w, e, s, n = dom["extent"]
    jj = (lat >= s - 1) & (lat <= n + 1)
    ii = (lon >= w - 1) & (lon <= e + 1)
    la, lo = lat[jj], lon[ii]
    mag, ue, un = (a[np.ix_(jj, ii)] for a in (ivt, ivte, ivtn))
    step = abs(float(lo[1] - lo[0]))
    k = max(1, int(np.rint((0.2 if e - w > 100 else 0.1) / step)))  # a finer grid shaded in blocks of about a pixel
    pm = shade(ax, block_mean(lo, k), block_mean(la, k), block_mean(mag, k), IVT_LEV, *ivt_cmap())
    if msl is not None:
        j = max(1, int(np.rint(0.5 / step)))
        cs = lines(ax, lo[::j], la[::j], msl[np.ix_(jj, ii)][::j, ::j], np.arange(940, 1061, 4), colors=house.INK2, linewidths=0.6)  # fmt: skip
        house.halo(*ax.clabel(cs, fmt="%d", fontsize=8, inline=True), colour="white", width=1.8)
    # arrows on a grid that is even on the map
    x0, x1, y0, y1 = (1e6 * v for v in dom["box"])
    gx, gy = np.meshgrid(np.arange(x0, x1, 1e3 * dom["sk"]), np.arange(y0, y1, 1e3 * dom["sk"]))
    at = pc.transform_points(ax.projection, gx, gy)
    glon, glat = at[..., 0], at[..., 1]
    rows = np.array([(glat - la[0]) / (la[1] - la[0]), (glon % 360.0 - lo[0]) / (lo[1] - lo[0])])
    au, av = (map_coordinates(a, rows, order=1, cval=0.0) for a in (ue, un))
    m = np.hypot(au, av)
    ok = m >= 250
    if ok.any():
        # length capped at 1000 (direction kept) so tropical cyclones, 2000-4000, do not cover the map
        cap = np.where(m > 1000, 1000.0 / np.maximum(m, 1e-6), 1.0)
        qx, qy = ax.projection.transform_vectors(pc, glon[ok], glat[ok], (au * cap)[ok], (av * cap)[ok])
        Axes.quiver(
            ax,
            gx[ok],
            gy[ok],
            qx,
            qy,
            scale=26000,
            width=0.0015,
            headwidth=3.8,
            color=np.where(m[ok] < 625, house.INK, "white"),
            zorder=6,
        )
    if ar is not None and ar[2].any():
        # the 0.5-deg mask smoothed a little so the outline does not follow the cell edges
        edge = lines(ax, ar[1], ar[0], gaussian_filter(ar[2].astype("float32"), 1.0), [0.5], colors=[OUTLINE], linewidths=2.4, zorder=7)  # fmt: skip
        house.halo(edge, width=4.0)
    map_features(ax, dom)
    heading(fig, *head)
    colour_bar(fig, pm, IVT_LEV, "Integrated vapour transport, kg m⁻¹ s⁻¹", extend="max")
    fig.savefig(out, dpi=MAP_DPI, pil_kwargs={"quality": 72, "method": 6})
    plt.close(fig)


PROB_LEV = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
PROB_COL = [
    "#eaf4ef",
    "#d0ebe1",
    "#abdccf",
    "#7fcac1",
    "#53afb5",
    "#348bab",
    "#2d689f",
    "#36428a",
    "#4b2474",
    "#2f0f45",
]
PROB_TICKS = ([*PROB_LEV[:-1], 1.0], ["5", "10", "20", "30", "40", "50", "60", "70", "80", "90", "100"])


def prob_frame(out, lat, lon, prob, dom, head, key, contour=None):
    """One map of a chance (0 to 1), shaded from 5 %; contour: another chance, dashed where it reaches one half."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    import house

    fig, ax = map_axes(dom)
    cm = ListedColormap(PROB_COL)
    w, e, s, n = dom["extent"]
    jj = (lat >= s - 1) & (lat <= n + 1)
    ii = (lon >= w - 1) & (lon <= e + 1)
    la, lo = lat[jj], lon[ii]
    pm = shade(ax, lo, la, prob[np.ix_(jj, ii)], PROB_LEV, cm, BoundaryNorm(PROB_LEV, cm.N), extend="neither")
    if contour is not None:
        half = lines(
            ax, lo, la, contour[np.ix_(jj, ii)], [0.5], colors=[OUTLINE], linewidths=2.0, linestyles="--", zorder=7
        )
        house.halo(half, width=3.8)
    map_features(ax, dom)
    heading(fig, *head)
    colour_bar(fig, pm, PROB_TICKS[0], key, ticklabels=PROB_TICKS[1])
    fig.savefig(out, dpi=MAP_DPI, pil_kwargs={"quality": 72, "method": 6})
    plt.close(fig)


def warm_features():
    """Draw the map features once in the parent process: forked render workers would otherwise download the Natural
    Earth shapefiles concurrently and read each other's half-written files (struct.error in shapefile.py, 2026-10-07)."""
    import io
    import matplotlib.pyplot as plt

    for dom in DOMAINS.values():
        fig, ax = map_axes(dom)
        map_features(ax, dom)
        fig.savefig(io.BytesIO(), format="png", dpi=20)
        plt.close(fig)


def dir_bytes(d: Path) -> int:
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file())
