#!/usr/bin/env python3
"""Clear-air turbulence indices (indices.py) from the GDPS, scored against pilots' reports, and mapped for one forecast.

DATA. ECCC GDPS, 00 UTC runs on their 0.15 degree grid (MSC Datamart): wind, temperature and height on LEV, every 25 hPa
from 300 to 150 hPa; surface pressure and CAPE. Aircraft: the eddy dissipation rate (EDR, m2/3 s-1) that airliners
measure and send by themselves, smooth air included, from NOAA's public MADIS archive, which is two days behind. Pilots'
reports (PIREPs and AIREPs): NOAA's Aviation Weather Center.

SCORE. For each of the last days, the forecasts for STEPS hours after 00 UTC against the aircraft within an hour of them
at FL200-450, away from convection (CAPE below CAPE_MAX). A case is a largest EDR of at least EDR_LIGHT (light or worse)
or EDR_MODERATE (moderate or worse); every other reading is a null, of which a share NULL_SHARE is kept. Of the pilots'
reports a case is moderate or worse and a null one that says there was none; light ones are left out. An index is its
largest value within one cell of the report, as its rank in the same layer over the whole region and period. The score is
the area under the ROC curve: 0.5 is no skill. Days are resampled for its range. A blend of all of them is fitted to the
EDR over the United States and scored on days it was not fitted on, there and elsewhere.

    python scripts/turbulence/gdps_turb.py --days 14 --case 20261227 36 --out turb
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "geps", HERE.parent / "lib"):
    sys.path.insert(0, str(folder))
import datamart as DM
import indices as X

LEV = np.array([925, 850, 700, 600, 500, 450, 400, 350, 300, 275, 250, 225, 200, 175, 150])
P = 100.0 * LEV
FIRST = int(np.flatnonzero(LEV == 450)[0])  # the layers kept start here: 450-400 hPa and up
VARS = dict(u="WindU", v="WindV", t="AirTemp", z="GeopotentialHeight")
SURFACE = dict(ps="Pressure_Sfc", cape="CAPE_Sfc")
STEPS = (15, 18, 21, 24)
REGION = (10.0, 72.0, 0.0, 360.0)  # south, north, west, east
PLACES = dict(us=(24, 50, 234, 294), pacific=(15, 60, 150, 232))
CAPE_MAX = 50.0
EDR_LIGHT, EDR_MODERATE, NULL_SHARE = 0.15, 0.22, 0.05
MADIS = "https://madis-data.ncep.noaa.gov/madisPublic1/data/archive"
US = PLACES["us"]
TESTS = (
    "edr_light/us",
    "edr_light/elsewhere",
    "edr_moderate/us",
    "edr_moderate/elsewhere",
    "pilots/us",
    "pilots/pacific",
)
FIT = "edr_light/us"
MISSING = 1e20
SAMPLE = 4000  # points a layer and hour behind the ranks
CASES, NULLS = {"MOD", "MOD-SEV", "SEV", "SEV-EXTM", "EXTM"}, {"NEG"}


def decode(body):
    import eccodes

    g = eccodes.codes_new_from_message(body)
    try:
        ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
        eccodes.codes_set(g, "missingValue", MISSING)
        a = eccodes.codes_get_values(g)
        a = np.where(a == MISSING, np.nan, a).reshape(nj, ni).astype(np.float32)
        la0, la1 = (eccodes.codes_get(g, f"latitudeOf{e}GridPointInDegrees") for e in ("First", "Last"))
        lo0 = eccodes.codes_get(g, "longitudeOfFirstGridPointInDegrees") % 360.0
    finally:
        eccodes.codes_release(g)
    if la0 > la1:
        a = a[::-1]
    lon = (lo0 + 360.0 / ni * np.arange(ni)) % 360.0
    k = np.argsort(lon)
    return a[:, k], np.linspace(min(la0, la1), max(la0, la1), nj), lon[k]


def fields(date, step, region=None, winds_only=False, workers=3, hour="00"):
    """The GDPS fields of one hour -> {u, v, t, z: (level, lat, lon), ps, cape}, lat, lon."""
    names = {(k, i): f"{VARS[k]}_IsbL-{p:04d}" for k in ("uv" if winds_only else "uvtz") for i, p in enumerate(LEV)}
    if not winds_only:
        names |= {(k, 0): v for k, v in SURFACE.items()}
    root = f"{DM.BASE}/{date}/WXO-DD/model_gdps/15km/{hour}/{step:03d}/{date}T{hour}Z_MSC_GDPS_"

    def get(name):
        return DM.get(f"{root}{name}_LatLon0.15_PT{step:03d}H.grib2")

    first, *rest = names
    got = {first: get(names[first])}
    if got[first] is None:
        raise RuntimeError(f"{date} {hour}Z hour {step}: not there")  # one question, not one for every file
    with ThreadPoolExecutor(workers) as ex:
        got |= zip(rest, ex.map(lambda k: get(names[k]), rest))
    gone = [names[k] for k, b in got.items() if b is None]
    if gone:
        raise RuntimeError(f"{date} hour {step}: {len(gone)} files missing, first {gone[0]}")
    out = {}
    for (k, i), body in got.items():
        a, lat, lon = decode(body)
        if region:
            j = (lat >= region[0]) & (lat <= region[1])
            m = (lon >= region[2]) & (lon <= region[3])
            a, lat, lon = a[np.ix_(j, m)], lat[j], lon[m]
        out.setdefault(k, {})[i] = a
    out = {k: np.stack([v[i] for i in sorted(v)]) if len(v) > 1 else v[0] for k, v in out.items()}
    assert all(np.isfinite(out[k]).all() for k in out if k != "cape"), "gaps in a field other than CAPE"
    if not winds_only:
        out["cape"] = np.nan_to_num(out["cape"])  # the file has no value where nothing is unstable
        assert out["cape"].max() < 9000, "CAPE has a filler value in it"
        if np.median(out["t"]) < 100:
            out["t"] = out["t"] + 273.15
        ratio = float(np.median(out["z"][LEV == 500])) / 5600.0
        out["z"] = out["z"] * min((1.0, 10.0, 1 / X.G), key=lambda c: abs(c * ratio - 1))
        assert 180 < np.median(out["t"]) < 300 and 4500 < np.median(out["z"][LEV == 500]) < 6100
        assert 4e4 < np.median(out["ps"]) < 1.1e5, "surface pressure not in Pa"
    return out, lat, lon


def reports(valid):
    """The turbulence reports within 1.5 h of an hour -> [(place, lat, lon, Pa, 1 case or 0 null)]."""
    out, seen = [], set()
    for place, (s, n, *ends) in PLACES.items():
        w, e = ((x + 180) % 360 - 180 for x in ends)
        for back in (0, 1, 2):
            at = valid + dt.timedelta(hours=1.5 - back)
            url = (
                "https://aviationweather.gov/api/data/pirep?format=json&age=1"
                f"&bbox={s},{w:g},{n},{e:g}&date={at:%Y%m%d_%H%M}"
            )
            for attempt in range(4):
                try:
                    ask = urllib.request.Request(url, headers={"User-Agent": "weather-research"})
                    with urllib.request.urlopen(ask, timeout=60) as r:
                        got = json.loads(r.read() or b"[]")
                    break
                except Exception as err:  # noqa: BLE001  a busy server: asked again, then the hour goes without
                    got = []
                    print(f"  reports {at:%Y%m%d %H%M}: {type(err).__name__}", flush=True)
                    time.sleep(5 * (attempt + 1))
            for x in got:
                grade, level = (x.get("tbInt1") or "").strip(), x.get("fltLvl")
                key = x.get("rawOb")
                if key in seen or level is None or not 200 <= level <= 450 or grade not in CASES | NULLS:
                    continue
                if re.search(r"\b(CONV|CONVEC\w*|TSTM\w*|TS|CB)\b", key or ""):
                    continue
                seen.add(key)
                out.append(
                    (f"pilots/{place}", x["lat"], x["lon"] % 360.0, pressure(30.48 * level), int(grade in CASES))
                )
    return out


def pressure(m):
    """The standard atmosphere's pressure (Pa) at a pressure altitude in metres."""
    m = np.asarray(m, float)
    low = 101325 * np.maximum(1 - 2.25577e-5 * m, 0.1) ** 5.25588
    return np.where(m < 11000, low, 22632 * np.exp(-(m - 11000) / 6341.6))


def aircraft(valid, rng):
    """The EDR within an hour of `valid` -> ([(test, lat, lon, Pa, 1 case or 0 null)], {test: [cases, all]})."""
    import gzip

    from netCDF4 import Dataset

    out, count = [], {}
    for back in (1, 0):
        at = valid - dt.timedelta(hours=back)
        ask = urllib.request.Request(
            f"{MADIS}/{at:%Y/%m/%d}/point/acars/netcdf/{at:%Y%m%d_%H}00.gz", headers={"User-Agent": "weather-research"}
        )
        try:
            with urllib.request.urlopen(ask, timeout=90) as r:
                body = gzip.decompress(r.read())
        except Exception as err:  # noqa: BLE001  the hour goes without
            print(f"  aircraft {at:%Y%m%d %H}: {type(err).__name__}", flush=True)
            continue
        with Dataset("acars", memory=body) as d:
            lat, lon, alt, edr = (np.ma.filled(d[k][:].astype(float), np.nan) for k in ("latitude", "longitude", "altitude", "maxEDR"))  # fmt: skip
        ok = (edr >= 0) & (edr < 1) & (alt >= 6096) & (alt <= 13716) & (lat >= 15) & (lat <= 70)
        lat, lon, pa, edr = lat[ok], lon[ok] % 360.0, pressure(alt[ok]), edr[ok]
        us = (lat >= US[0]) & (lat <= US[1]) & (lon >= US[2]) & (lon <= US[3])
        for name, least in (("edr_light", EDR_LIGHT), ("edr_moderate", EDR_MODERATE)):
            case = edr >= least - 1e-4
            for where, m in (("us", us), ("elsewhere", ~us)):
                n = count.setdefault(f"{name}/{where}", [0, 0])
                n[0] += int((case & m).sum())
                n[1] += int(m.sum())
                kept = np.flatnonzero(m & (case | (rng.random(edr.size) < NULL_SHARE)))
                out += [(f"{name}/{where}", lat[q], lon[q], float(pa[q]), int(case[q])) for q in kept]
    return out, count


def one_day(date):
    """A day's reports with every index at each, and samples of the layers for the ranks."""
    rng = np.random.default_rng(int(date))
    rows, samples, count = [], [], {}
    asked, before = 0, None
    try:
        before = fields(date, STEPS[0] - 3, REGION, winds_only=True)[0]
        for step in STEPS:
            f, lat, lon = fields(date, step, REGION)
            got = X.indices(f, P, lat, lon, before)
            before = f
            got = np.stack([got[n][FIRST:] for n in X.NAMES])  # index, layer, lat, lon
            wide = np.flatnonzero((lat >= 20) & (lat <= 62))
            j, i = rng.choice(wide, SAMPLE), rng.integers(0, lon.size, SAMPLE)
            samples.append(got[:, :, j, i].astype(np.float32))
            top = maximum_filter(got, (1, 1, 3, 3), mode=("nearest", "nearest", "nearest", "wrap"))
            cape = maximum_filter(f["cape"], 9, mode=("nearest", "wrap"))
            valid = dt.datetime.strptime(date, "%Y%m%d") + dt.timedelta(hours=step)
            read, n = aircraft(valid, rng)
            for k, v in n.items():
                count[k] = [a + b for a, b in zip(count.get(k, (0, 0)), v)]
            read += reports(valid)
            asked += len(read)
            for place, la, lo, pa, case in read:
                k = int(np.searchsorted(-P[FIRST:], -pa)) - 1
                if not 0 <= k < got.shape[1]:
                    continue
                y, x = int(np.argmin(np.abs(lat - la))), int(np.argmin(np.abs(lon - lo)))
                if cape[y, x] < CAPE_MAX:
                    rows.append((date, place, la, lo, k, case, *top[:, k, y, x]))
    except RuntimeError as err:
        print(f"  {err}", flush=True)
    print(f"  {date}: {len(rows)} of {asked} reports are away from convection", flush=True)
    return rows, samples, count


def area(x, y):
    """The area under the ROC curve of x for the cases y (ties count half)."""
    from scipy.stats import rankdata

    a, n = y.sum(), y.size
    return (rankdata(x)[y == 1].sum() - a * (a + 1) / 2) / (a * (n - a)) if 0 < a < n else np.nan


def logistic(x, y, ridge=1.0):
    """Ridge logistic regression by Newton steps -> a function giving the chance."""
    m, s = x.mean(0), x.std(0) + 1e-9
    z = np.column_stack([np.ones(len(x)), (x - m) / s])
    b = np.zeros(z.shape[1])
    pen = ridge * np.eye(b.size)
    pen[0, 0] = 0
    for _ in range(30):
        q = 1 / (1 + np.exp(-z @ b))
        b += np.linalg.solve(z.T @ (z * (q * (1 - q))[:, None]) + pen, z.T @ (y - q) - pen @ b)
    return lambda n: 1 / (1 + np.exp(-np.column_stack([np.ones(len(n)), (n - m) / s]) @ b)), b


def score(rows, table):
    """Every index's area under the curve by place with its 90 % range over days, and the blend's."""
    day, place = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    layer, y = np.array([r[4] for r in rows]), np.array([r[5] for r in rows])
    raw = np.array([r[6:] for r in rows], float)
    n = table.shape[-1]
    rank = np.empty_like(raw)
    for i in range(raw.shape[1]):
        for k in range(table.shape[1]):
            m = layer == k
            rank[m, i] = np.searchsorted(table[i, k], raw[m, i]) / n
    x = -np.log10(1.0005 - rank)  # the high end is where turbulence is
    us = place == FIT
    blend = np.full(y.size, np.nan)
    days = np.unique(day)
    for d in days:
        fit = us & (day != d)
        blend[day == d] = logistic(x[fit], y[fit])[0](x[day == d])
    out = dict(coef=logistic(x[us], y[us])[1].tolist(), n={}, auc={})
    rng = np.random.default_rng(0)
    for where in TESTS:
        w = place == where
        out["n"][where] = [int(y[w].sum()), int((1 - y[w]).sum())]
        print(f"\n{where}: {y[w].sum()} cases, {(1 - y[w]).sum()} nulls, {np.unique(day[w]).size} days")
        for name, v in [*zip(X.NAMES, x.T), ("blend", blend)]:
            a = area(v[w], y[w])
            boot = []
            for _ in range(300):
                pick = np.concatenate([np.flatnonzero(w & (day == d)) for d in rng.choice(days, days.size)])
                boot.append(area(v[pick], y[pick]))
            lo, hi = np.nanpercentile(boot, [5, 95])
            out["auc"][f"{where}/{name}"] = [round(float(q), 3) for q in (a, lo, hi)]
            print(f"  {name:12s} {a:.3f}  [{lo:.3f}, {hi:.3f}]", flush=True)
    return out, x, blend


def case(date, step, table, out):
    """The highest rank over the layers of every index and the height it is at, for one forecast over the globe."""
    f, lat, lon = fields(date, step, workers=6)
    before = fields(date, step - 3, winds_only=True, workers=6)[0]
    got = X.indices(f, P, lat, lon, before)
    keep = dict(lat=lat.astype(np.float32), lon=lon.astype(np.float32), names=np.array(X.NAMES), date=date, step=step)
    n = table.shape[-1]
    ranks = []
    for i, name in enumerate(X.NAMES):
        v = got[name][FIRST:]
        r = np.stack([np.searchsorted(table[i, k], v[k]) / n for k in range(v.shape[0])]).astype(np.float32)
        ranks.append(np.round(-np.log10(1.0005 - r) * 70).clip(0, 255).astype(np.uint8))
    keep["ranks"] = np.stack(ranks)  # index, layer, lat, lon: 70 x -log10(1 - rank)
    for q in (250, 300):
        keep[f"z{q}"] = f["z"][q == LEV][0].astype(np.float32)
        keep[f"speed{q}"] = np.hypot(f["u"], f["v"])[q == LEV][0].astype(np.float16)
    keep["cape"], keep["ground"] = f["cape"].astype(np.float16), X.ground(f["z"], P, f["ps"]).astype(np.float32)
    np.savez_compressed(out / "case.npz", **keep)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--case", nargs=2, metavar=("DATE", "STEP"))
    ap.add_argument("--out", default="turb")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.now(dt.UTC).date()
    dates = [f"{today - dt.timedelta(days=d):%Y%m%d}" for d in range(2, a.days + 2)]
    t0 = time.time()
    with ProcessPoolExecutor(2) as ex:
        got = list(ex.map(one_day, dates))
    rows = [r for g in got for r in g[0]]
    table = np.sort(np.concatenate([s for g in got for s in g[1]], axis=-1), axis=-1)
    print(f"{len(rows)} reports from {len(dates)} days, {time.time() - t0:.0f} s", flush=True)
    res, x, blend = score(rows, table)
    count = {k: np.sum([g[2][k] for g in got if k in g[2]], axis=0).tolist() for k in TESTS if k.startswith("edr")}
    print("EDR readings (cases, all):", count)
    res |= dict(readings=count, names=X.NAMES, layers=LEV[FIRST:].tolist(), dates=dates)
    (out / "score.json").write_text(json.dumps(res))
    np.savez_compressed(out / "reports.npz", rows=np.array([[str(v) for v in r[:6]] for r in rows]), x=x, blend=blend)
    if a.case:
        case(a.case[0], int(a.case[1]), table, out)
    print(DM.report_ledger(), f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
