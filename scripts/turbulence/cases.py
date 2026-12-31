#!/usr/bin/env python3
"""The air of past forecasts at every severe report from a large jet, and at ordinary flights at the same hours.

DATA. Forecasts `ahead` to `ahead` + 9 hours ahead, from the runs of 00 and 12 UTC: the GFS at 0.25 degrees (NOAA's archive on AWS), or the IFS control at 0.25 or, since
the autumn of 2026, 0.1 degrees (ECMWF open data, Google mirror), or the GDPS at 0.15 (ECCC, the last 50 days). Wind,
temperature and height on the model's LEVELS and surface pressure, and the wind three hours earlier; from the GFS also
CAPE, convective rain, the top of convective cloud and the tropopause; from the IFS at 0.25 CAPE, all rain and, for the
cloud top, where the air is as cold as the heat leaving for space says (cloud_top). Pilots' reports: severe.py. Airliners' EDR:
edr_events.py. Lightning: the GOES mappers (GLM), 20 s of every GLM_EVERY minutes.

HOURS. Every forecast hour (3-hourly) nearest to a severe event at FL200 or above, and OTHERS more drawn at random from
the rest of the months the EDR list covers, each of which stands for `weight` hours.

ROWS. At those hours, within 1.5 h: one report of each severe event, every other graded report of a large jet, every
airliner's reading of EDR 0.22 or more and the list's random sample of all readings. Each has the indices (indices.py,
the largest within about 0.3 degrees, in its own layer), CIRCUMSTANCES, and how far off the nearest lightning was within
30 min.

    python scripts/turbulence/cases.py --model gfs --part 0 8 --severe severe --edr edr/events.npz --out cases
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indices as X
from edr_events import jumpy, km
from gdps_turb import decode, pressure
from gdps_turb import fields as gdps

LEVELS = {
    "gfs": (925, 850, 700, 600, 500, 450, 400, 350, 300, 275, 250, 225, 200, 175, 150),
    "ifs": (925, 850, 700, 600, 500, 400, 300, 250, 200, 150),
}
LEVELS |= {"ifs-0p1": LEVELS["ifs"], "gdps": LEVELS["gfs"]}
FIRST = 4  # the layers kept start at 500 hPa
HALF = {275, 225, 175}  # the levels in the GFS archive's second file
AHEAD = 12  # h: the shortest of the four leads, 3 h apart, that a run of every 12 h needs
SOUTH, NORTH = 10.0, 72.0
STEP, WITHIN = 10800, 5400  # s: between forecast hours, from a report to its hour
OTHERS, SEED = 300, 7
POINTS = 40  # random places an hour stands for in the ranks, times its weight
GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
IFS = "https://storage.googleapis.com/ecmwf-open-data"
GLM_EVERY, GLM_MIN = 4, 30
NAMES = X.NAMES
CIRCUMSTANCES = ("cape", "conv_rain", "conv_top", "trop", "above_trop", "rough", "wind700", "vort", "lapse")
THREE = ("u", "v", "t", "z", "u0", "v0")
KINDS = ("severe", "pilot", "edr", "edr_sample")


def get(url, span=None, tries=5):
    head = {"User-Agent": "weather-research"} | ({"Range": f"bytes={span[0]}-{span[1]}"} if span else {})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            why = err
        except Exception as err:  # noqa: BLE001  asked again
            why = err
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{url}: {why}")


def wanted(name, level, span):
    """The key of a line of the index, or None."""
    if (
        (m := re.fullmatch(r"(\d+) mb", level))
        and int(m[1]) in LEVELS["gfs"]
        and name in ("UGRD", "VGRD", "TMP", "HGT", "RH")
    ):
        return dict(UGRD="u", VGRD="v", TMP="t", HGT="z", RH="r")[name], int(m[1])
    if name == "ACPCP" and (hours := re.match(r"(\d+)-(\d+) hour", span)):
        start, end = int(hours[1]), int(hours[2])
        return (
            ("conv_rain", end - start) if start or end <= 6 else None
        )  # past 6 h the total since the start is there too
    one = {
        ("PRES", "surface"): "ps",
        ("CAPE", "surface"): "cape",
        ("PRES", "tropopause"): "trop",
        ("PRES", "convective cloud top level"): "conv_top",
    }.get((name, level))
    return (one, 0) if one else None


def gfs(run, lead, humid=False):
    """The messages to read, with the humidity of the levels if `humid` -> [(key, address, first byte, last byte)]."""
    parts = []
    for name in ("pgrb2", "pgrb2b"):
        url = f"{GFS}/gfs.{run:%Y%m%d}/{run:%H}/atmos/gfs.t{run:%H}z.{name}.0p25.f{lead:03d}"
        text = get(url + ".idx")
        if text is None:
            raise RuntimeError(f"no {url}")
        rows = [x.split(":") for x in text.decode().splitlines()]
        ends = [int(r[1]) - 1 for r in rows[1:]] + [""]
        for r, end in zip(rows, ends):
            key = wanted(r[3], r[4], r[5])
            if key and (humid or key[0] != "r") and (key[0] not in "uvtzr" or (key[1] in HALF) == (name == "pgrb2b")):
                parts.append((key, url, int(r[1]), end))
    return parts


def ifs(run, lead, grid, storms=False):
    """The same from the IFS control, with what tells of storms if `storms`; its 0.1 degree files keep the surface apart."""
    names = dict(u="u", v="v", t="t", gh="z", sp="ps") | (dict(tp="rain", ttr="heat", mucape="cape") if storms else {})
    root = f"{IFS}/{run:%Y%m%d/%H}z/ifs/{grid}/oper/{run:%Y%m%d%H}0000-{lead}h-oper-fc"
    parts = []
    for url in (f"{root}-pl", f"{root}-sfc") if grid == "0p1" else (root,):
        text = get(url + ".index")
        if text is None:
            raise RuntimeError(f"no {url}")
        for r in map(json.loads, text.decode().splitlines()):
            level = int(r.get("levelist", 0))
            key = names.get(r["param"])
            if key in ("ps", "rain", "heat", "cape") or (key and r["levtype"] == "pl" and level in LEVELS["ifs"]):
                parts.append(((key, level), url + ".grib2", r["_offset"], r["_offset"] + r["_length"] - 1))
    return parts


def forecast(valid, ahead=AHEAD):
    """The run whose forecast for an hour (Unix time) is `ahead` to `ahead` + 9 hours old, and its lead."""
    t = dt.datetime.fromtimestamp(valid, dt.UTC)
    lead = ahead + (t.hour - ahead) % 12
    return t - dt.timedelta(hours=lead), lead


def fields(model, valid, pool, ahead=AHEAD, back=0, band=(SOUTH, NORTH), storms=False):
    """The forecast for an hour (Unix time) -> {u, v, t, z, and u0, v0 three hours before: (level, lat, lon), and the
    rest on (lat, lon)}, lat, lon, lead, between the latitudes of `band`; from the run `back` hours before the usual one; the IFS's with cape, conv_rain (mm/h) and conv_top (Pa) if `storms`."""
    run, lead = forecast(valid, ahead)
    run, lead = run - dt.timedelta(hours=back), lead + back
    if model == "gdps":
        at = dict(region=(*band, 0.0, 360.0), hour=f"{run:%H}")
        out, lat, lon = gdps(f"{run:%Y%m%d}", lead, **at)
        was = gdps(f"{run:%Y%m%d}", lead - 3, winds_only=True, **at)[0]
        return out | dict(u0=was["u"], v0=was["v"]), lat, lon, lead
    parts = []
    for past in (0, 3):
        got = (
            gfs(run, lead - past)
            if model == "gfs"
            else ifs(run, lead - past, "0p1" if model == "ifs-0p1" else "0p25", storms)
        )
        parts += [((f"{k}0", q), *at) for (k, q), *at in got if k in ("u", "v", "rain", "heat")] if past else got
    out, level = {}, {}
    for (k, q), body in pool.map(lambda x: (x[0], get(x[1], x[2:])), parts):
        a, lat, lon = decode(body)
        j = (lat >= band[0] - 1e-6) & (lat <= band[1] + 1e-6)
        if k in THREE:
            level[k, q] = a[j]
        else:
            out[k] = a[j] / q if k == "conv_rain" else a[j]
    lat = lat[j]
    for k in THREE:
        out[k] = np.stack([level.pop((k, q)) for q in LEVELS[model]])
    if model == "gfs":
        out["conv_top"] = np.where(np.isfinite(out["conv_top"]) & (out["conv_top"] > 0), out["conv_top"], 1e5)
        assert 3e3 < out["trop"].min() < out["trop"].max() < 7e4
    if storms:  # totals since the run's start, where there are none yet
        rain, heat = (out.pop(k) - out.pop(f"{k}0", 0.0) for k in ("rain", "heat"))
        out["conv_rain"] = np.maximum(1000 * rain / 3, 0)
        out["conv_top"] = cloud_top(out["t"][FIRST:], 100.0 * np.array(LEVELS[model][FIRST:]), -heat / STEP)
    assert all(np.isfinite(v).all() for v in out.values()), "gaps in a field"
    assert 4500 < np.median(out["z"][FIRST]) < 6100 and 4e4 < np.median(out["ps"]) < 1.1e5
    assert out["t"].min() > 180 and out["t"].max() < 330
    return out, lat, lon, lead


def cloud_top(t, p, heat):
    """The pressure (Pa) where the air (K on levels p, from the lowest up) is first as cold as a black body that sends out
    `heat` (W/m2): the lowest level's if it is so there, 100 hPa if nowhere."""
    cold = (np.maximum(heat, 1.0) / 5.67e-8) ** 0.25
    out = np.full(cold.shape, 1e4)
    for k in range(len(p) - 1, 0, -1):
        f = np.clip((t[k - 1] - cold) / np.maximum(t[k - 1] - t[k], 0.1), 0, 1)
        out = np.where(t[k] <= cold, np.exp((1 - f) * np.log(p[k - 1]) + f * np.log(p[k])), out)
    return np.where(t[0] <= cold, p[0], out)


def flashes(valid, pool):
    """The lightning within 2 h of an hour -> (time, lat, lon), and how full each satellite's files were."""
    from netCDF4 import Dataset

    start, end = valid - WITHIN - 60 * GLM_MIN, valid + WITHIN + 60 * GLM_MIN
    east = "noaa-goes16" if valid < dt.datetime(2025, 4, 7, 12, tzinfo=dt.UTC).timestamp() else "noaa-goes19"
    out, full = [], {}
    for name, sat in (("east", east), ("west", "noaa-goes18")):
        keys = []
        for h in range(int(start // 3600), int(end // 3600) + 1):
            at = dt.datetime.fromtimestamp(3600 * h, dt.UTC)
            text = get(f"https://{sat}.s3.amazonaws.com/?list-type=2&prefix=GLM-L2-LCFA/{at:%Y/%j/%H}/") or b""
            for key in re.findall(r"<Key>([^<]+)</Key>", text.decode()):
                m = re.search(r"_s(\d{11})(\d{2})", key)
                s = dt.datetime.strptime(m[1], "%Y%j%H%M").replace(tzinfo=dt.UTC).timestamp()
                if int(m[2]) < 20 and s // 60 % GLM_EVERY == 0 and start <= s <= end:
                    keys.append((s + int(m[2]), f"https://{sat}.s3.amazonaws.com/{key}"))
        full[name] = len(keys) / ((end - start) / (60 * GLM_EVERY))
        for s, body in zip([k[0] for k in keys], pool.map(lambda k: get(k[1]), keys)):
            if body:
                with Dataset("glm", memory=body) as d:
                    la, lo = (np.ma.filled(d[f"flash_{k}"][:].astype(float), np.nan) for k in ("lat", "lon"))
                out.append(np.column_stack([np.full(la.size, s), la, lo]))
    got = np.concatenate(out) if out else np.empty((0, 3))
    return got[np.isfinite(got).all(1)], full


def lightning(rows, got, full):
    """km from each row to the nearest flash within GLM_MIN; 9999 with none; NaN where no working mapper looks."""
    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        seen = any(full[s] > 0.8 and km(r["lat"], r["lon"], 0.0, c) < 6900 for s, c in (("east", -75.2), ("west", -137.0)))  # fmt: skip
        if seen and abs(r["lat"]) <= 53:
            m = np.abs(got[:, 0] - r["time"]) <= 60 * GLM_MIN
            d = km(r["lat"], r["lon"], got[m, 1], got[m, 2])
            out[i] = d.min() if d.size else 9999.0
    return out


def told(r, kind):
    """A pilot's report as a row."""
    numbers = {k: float(r[k]) for k in ("time", "lat", "lon", "wave", "storm")}
    return numbers | dict(kind=kind, alt=30.48 * float(r["fl"]), value=float(r["grade"]))


def load(severe, edr, lowest=200, band=(SOUTH, NORTH)):
    """Every row there is from flight level `lowest` up, by kind, and the times of the EDR lists' random samples."""
    with (severe / "events.csv").open() as h:
        reports = sorted(csv.DictReader(h), key=lambda r: int(r["grade"]))
    strongest = {r["event"]: r for r in reports if float(r["fl"]) >= lowest}  # it stands for its event
    kept = [told(r, 0) for r in strongest.values()]
    with gzip.open(severe / "reports.csv.gz", "rt", newline="") as h:
        kept += [
            told(r, 1)
            for r in csv.DictReader(h)
            if r["size"] == "large" and lowest <= float(r["fl"]) <= 450 and int(r["grade"]) < 5
        ]
    lists = [np.load(f) for f in edr]
    for z, (kind, p) in product(lists, ((2, "kept_"), (3, "some_"))):
        good = ~np.isin(z[p + "plane"], [*z["faulty"], *jumpy(z["kept_plane"], z["kept_edr"])])
        for t, la, lo, al, e in zip(*(z[p + k][good] for k in ("time", "lat", "lon", "alt", "edr"))):
            kept.append(dict(kind=kind, time=t, lat=la, lon=lo, alt=al, value=e, wave=0, storm=0))
    return [r for r in kept if band[0] + 1 <= r["lat"] <= band[1] - 1], np.concatenate([z["some_time"] for z in lists])


def hours(rows, sampled, others=OTHERS):
    """{forecast hour: how many hours it stands for}."""
    every = {STEP * round(t / STEP) for t in sampled}
    severe = {STEP * round(r["time"] / STEP) for r in rows if r["kind"] == 0} & every
    rest = np.array(sorted(every - severe))
    pick = np.random.default_rng(SEED).choice(rest, min(others, rest.size), replace=False)
    return dict.fromkeys(severe, 1.0) | {int(h): rest.size / pick.size for h in pick}


def one(model, ahead, band, job):
    """An hour's rows with the air at each -> (table, points for the ranks)."""
    valid, weight, rows = job
    lev = np.array(LEVELS[model])
    p = 100.0 * lev
    try:
        with ThreadPoolExecutor(12) as pool:
            f, lat, lon, lead = fields(model, valid, pool, ahead, band=band, storms=model == "ifs")
            got, full = flashes(valid, pool)
    except (RuntimeError, AssertionError, OSError) as err:
        print(f"  {valid}: {err}", flush=True)
        return None
    index = X.indices(f, p, lat, lon, dict(u=f["u0"], v=f["v0"]))
    v = np.stack([index[n][FIRST:] for n in NAMES]).astype(np.float32)
    rng = np.random.default_rng(valid)
    n = round(POINTS * weight)
    wide = np.flatnonzero((lat >= 20) & (lat <= 62))
    chance = np.cos(np.deg2rad(lat[wide]))
    points = v[:, :, rng.choice(wide, n, p=chance / chance.sum()), rng.integers(0, lon.size, n)]
    cell = lat[1] - lat[0]
    assert abs(lon[0]) < 1e-6 and abs(lon[1] - cell) < 1e-6
    near = 2 * round(0.27 / cell) + 1  # cells across the box round a report
    top = maximum_filter(v, (1, 1, near, near), mode=("nearest", "nearest", "nearest", "wrap"))
    s = X.Sphere(lat, lon)
    turn = s.x(f["v"]) - s.y(f["u"]) + f["u"] * s.tan / X.A
    round_ = dict(mode=("nearest", "wrap"))
    flat = dict(
        rough=maximum_filter(X.rough(X.ground(f["z"], p, f["ps"]), 2 * round(0.75 / cell) + 1), near, **round_),
        wind700=np.hypot(f["u"][lev == 700][0], f["v"][lev == 700][0]),
    )
    if "cape" in f:
        flat |= dict(
            cape=maximum_filter(f["cape"], 9, **round_),
            conv_rain=maximum_filter(f["conv_rain"], 9, **round_),
            conv_top=minimum_filter(f["conv_top"], 9, **round_),
            trop=f.get("trop", np.full_like(f["ps"], np.nan)),
        )
    far = lightning(rows, got, full)
    out = []
    for r, d in zip(rows, far):
        pa = float(pressure(r["alt"]))
        k = int(np.clip(np.searchsorted(-p[FIRST:], -pa) - 1, 0, v.shape[1] - 1))
        y, x = round((r["lat"] - lat[0]) / cell), round(r["lon"] % 360 / cell) % lon.size
        q = FIRST + k
        air = dict.fromkeys(CIRCUMSTANCES, np.nan) | {n: a[y, x] for n, a in flat.items()}
        air["above_trop"] = 7.0 * np.log(air["trop"] / pa)  # km
        air["vort"] = 0.5 * (turn[q, y, x] + turn[q + 1, y, x]) / s.f[y, 0]
        air["lapse"] = -1e3 * (f["t"][q + 1, y, x] - f["t"][q, y, x]) / (f["z"][q + 1, y, x] - f["z"][q, y, x])
        out.append((r["kind"], r["time"], r["lat"], r["lon"], r["alt"], r["value"], r["wave"], r["storm"], valid, lead, weight, k, d, *(air[n] for n in CIRCUMSTANCES), *top[:, k, y, x]))  # fmt: skip
    return np.array(out, np.float64).reshape(len(out), -1), points


REPORT = ("kind", "time", "lat", "lon", "alt", "value", "wave", "storm", "valid", "lead", "weight", "layer", "lightning_km")  # fmt: skip
COLUMNS = (*REPORT, *CIRCUMSTANCES, *(f"i_{n}" for n in NAMES))


def gather(rows, sampled, a, run, columns, t0):
    """Draw the hours, have `run` read this part's as (hour, weight, rows), and write the part's file."""
    want = hours(rows, sampled, a.others)
    by = {h: [] for h in want}
    for r in rows:
        h = STEP * round(r["time"] / STEP)
        if h in by:
            by[h].append(r)
    mine = sorted(want)[a.part[0] :: a.part[1]][: a.most]
    count = np.bincount([r["kind"] for h in want for r in by[h]], minlength=4)
    print(f"{len(want)} hours, {len(mine)} in this part; rows " + ", ".join(f"{k} {n}" for k, n in zip(KINDS, count)))
    table, points = [], []
    for i, got in enumerate(run([(int(h), want[h], by[h]) for h in mine if by[h]]), 1):
        if got:
            table.append(got[0])
            points.append(got[1])
        if i % 10 == 0:
            print(f"  {i} of {len(mine)}, {time.time() - t0:.0f} s", flush=True)
    print(f"{len(table)} of {len(mine)} hours read")
    if not table:
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out / f"part{a.part[0]:02d}.npz",
        table=np.concatenate(table),
        points=np.concatenate(points, axis=-1),
        columns=np.array(columns),
        lost=len(mine) - len(table),
    )
    return 0 if len(table) > 0.8 * len(mine) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=tuple(LEVELS), default="gfs")
    ap.add_argument("--ahead", type=int, default=AHEAD, help="h: the shortest lead")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--most", type=int, help="stop after so many hours (a trial)")
    ap.add_argument("--others", type=int, default=OTHERS)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--severe", type=Path, default=Path("severe"))
    ap.add_argument("--edr", type=Path, nargs="+", default=[Path("edr/events.npz")])
    ap.add_argument("--out", type=Path, default=Path("cases"))
    ap.add_argument("--band", type=float, nargs=2, default=(SOUTH, NORTH), metavar=("SOUTH", "NORTH"))
    ap.add_argument("--grid", help="only reports on this one of hrrr_cases.py's grids")
    a = ap.parse_args()
    rows, sampled = load(a.severe, a.edr, band=a.band)
    if a.grid:
        import hrrr_cases as H  # which takes this file in

        ok = H.inside(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]), H.GRIDS[a.grid])
        rows = [r for r, k in zip(rows, ok) if k]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        return gather(rows, sampled, a, lambda jobs: ex.map(partial(one, a.model, a.ahead, a.band), jobs), COLUMNS, t0)


if __name__ == "__main__":
    raise SystemExit(main())
