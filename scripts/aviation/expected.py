#!/usr/bin/env python3
"""Aircraft reports of turbulence set against the forecast: was it expected, and what is likely behind it.

THE FORECAST. The IFS control (0.25 degrees, ECMWF open data), 3 to 12 hours ahead, from the 00 and 12 UTC runs; until
such a run is out the one BACK hours before it stands in (`early`), and the hour is made again later. In it, indices of
clear-air turbulence (scripts/turbulence/indices.py) in one blend, fitted to what airliners measured in two winters. A
blend counts as the share of the sky, at that height between 20 and 62N, that looks at least as rough: 0.05 is the
roughest twentieth.
Flight level 200 and up; the blend knows nothing of thunderstorms.

STORMS. Where the IFS has at least RAIN (mm/h, the mean of three hours) and CAPE (J/kg) within some 100 km, up to OVER above
the cloud top the heat leaving for space tells of; CAPE of LARGE or more is marked apart. The world's counterpart of
hybrid.py's, whose updrafts this grid cannot have.

EXPECTED. `flagged` the roughest FLAG of the sky, `raised` the next up to RAISED, `calm` the rest. A report's place and
height are not exact and a forecast's zone can be a little off, so every report, rough or smooth, is set against the
roughest air within NEAR_KM and NEAR_FL of it.

BEHIND IT. storm: lightning within STORM_KM and half an hour (GOES mappers). said: the pilot names a mountain wave. hills:
rough ground whose wave, carried up to here, would leave little stability. shear: strong shear and deformation.

    python scripts/aviation/expected.py fit --cases DIR                 blend.json, beside this file
    python scripts/aviation/expected.py sky --many 90                   and in it, how much of the sky is as rough
    python scripts/aviation/expected.py drift --many 40                 is it still so in the last 30 days
    python scripts/aviation/expected.py hours OUT                      OUT/expected/<hour>.json and .png, where due

An hour's file: {valid, made, lead, levels: [[lowest, highest FL]], lat, lon, rows}, a row [minutes from the hour, lat, lon,
FL, layer, share, behind, kind, value, type of aircraft, share nearby] and, where the report's own hour has a
picture of north.py and it lies on that map, its share there and nearby, then the mountain waves'; kind p (a pilot's
grade 0-6) or e (EDR). `hours`: the hours that have it, from the forecast hour, and whether each is early. The picture
holds the layers' rarity, -log10(share) x STEPS, one under another, north up.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache, partial
from itertools import pairwise
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "turbulence"), str(HERE)]
import cases as C
import indices as X
import reports as R
import severe as V
from gdps_turb import logistic, pressure
from reports import KEEP_H
from scipy.ndimage import maximum_filter, minimum_filter

BLEND = HERE / "blend.json"
FLAG, RAISED = 0.05, 0.20
STORM_KM, ROUGH_M, STRONG = 60.0, 200.0, 0.90
AHEAD, BACK = 3, 6  # h
NEAR_KM, NEAR_FL = 75.0, 20  # the first counts the cell that air() already looks round
QUANTILES = 1 - 10 ** -np.linspace(0, 3.3, 100)  # close together at the rough end
STEPS = 80
LOWEST = 200
PLACES = 4000
RAIN, CAPE, LARGE, OVER = 2.0, 500.0, 1000.0, 2000.0  # mm/h, J/kg, J/kg, m
BESIDE = (-1, 0, 1)  # h: the maps of North America, made every hour, that share a forecast hour's reports
WORLD = (-90.0, 90.0)
FLOOR = 40  # a picture tells nothing apart below it, two thirds of the way to the first shade


def due(out, last):
    """The forecast hours of the last KEEP_H to work out: those not held, those with reports newer than they are
    and those whose own run has come out since."""
    for valid in range(last, last - 3600 * KEEP_H, -C.STEP):
        f = out / "expected" / f"{R.hour_of(valid)}.json"
        held = json.loads(f.read_text()) if f.exists() and f.with_suffix(".png").exists() else {}
        same = held.get("within") == [NEAR_KM, NEAR_FL] and held.get("hours") == maps(out, valid)
        same = same and not (held.get("early") and is_out(valid))
        made = held["made"] if same else ""
        news = [out / n / f"{R.hour_of(valid + 3600 * h)}.json" for h in range(-2, 2) for n in ("pilot", "edr")]
        if not made or any(json.loads(g.read_text())["made"] > made for g in news if g.exists()):
            yield valid


@cache
def is_out(valid, ahead=AHEAD):
    """Whether the IFS run an hour is due from, at least `ahead` hours before it, has come out."""
    try:
        return bool(C.ifs(*C.forecast(valid, ahead), "0p25"))
    except RuntimeError:
        return False


def rarity(rank):
    return -np.log10(1.0005 - rank)


def fit(folder):
    """The blend on every report of the two winters (out of days unseen it scored as the guide says)."""
    import score as S

    d, index, x = S.load(folder, (LOWEST, 600))
    fair = S.clear(d)[1]
    rng = np.random.default_rng(0)
    rough = np.flatnonzero((d["kind"] == 2) & fair)
    flights = np.flatnonzero((d["kind"] == 3) & fair)
    rough = rng.choice(rough, min(4000, rough.size), replace=False)
    flights = rng.choice(flights, 4 * rough.size, p=d["weight"][flights] / d["weight"][flights].sum())
    q = np.concatenate([rough, flights])
    b = logistic(x[q], np.repeat([1.0, 0.0], [rough.size, flights.size]))[1]
    points = np.concatenate([np.load(f)["points"] for f in sorted(folder.glob("**/part*.npz"))], axis=-1)
    points = np.where(np.isfinite(points), points, np.nan)
    table = np.moveaxis(np.nanquantile(points, QUANTILES, axis=-1), 0, -1)
    m, s = x[q].mean(0), x[q].std(0) + 1e-9
    written(dict(index=index, mean=m, sd=s, weights=b, table=table))


def ranks(v, table):
    """Values (..., index) of a layer -> their ranks among the winters' air."""
    return np.stack([np.interp(v[..., i], t, QUANTILES, left=0.0) for i, t in enumerate(table)], axis=-1)


def total(v, table, blend):
    m, s, b = blend
    return b[0] + ((rarity(ranks(np.nan_to_num(v, nan=-1e9), table)) - m) / s) @ b[1:]


def share_of_sky(v, k, blend):
    """The share of the layer's air that looks at least as rough as values (..., index)."""
    score = total(v, blend["table"][:, k], (blend["mean"], blend["sd"], blend["weights"]))
    return 1 - np.interp(score, blend["sky"][k], QUANTILES, left=0.0)


def behind(row, rank, rough):
    """The likely cause of a report from its lightning, the pilot's words and the air's ranks."""
    if row["far"] <= STORM_KM:
        return "storm"
    if row["wave"]:
        return "said"
    if rank["waveri"] >= STRONG and rough >= ROUGH_M:
        return "hills"
    return "shear" if rank["ti1"] >= STRONG else ""


def told(out, valid):
    """The turbulence reports within an hour and a half of a forecast hour, from the files of reports.py."""
    rows = []
    for h in range(-2, 2):
        at = valid + 3600 * h
        for layer in ("pilot", "edr"):
            f = out / layer / f"{dt.datetime.fromtimestamp(at, dt.UTC):%Y%m%d%H}.json"
            for r in json.loads(f.read_text())["rows"] if f.exists() else []:
                t = at + 60 * r[0]
                if not -C.WITHIN <= t - valid < C.WITHIN or not r[3] or r[3] < LOWEST or r[3] > 450:
                    continue
                if abs(r[1]) > 89:
                    continue
                x = dict(time=t, lat=r[1], lon=r[2], fl=r[3], kind=layer[0], wave=0, type="", value=r[4])
                if layer == "pilot":
                    grade = V.grade(r[6])
                    if grade is None:
                        continue
                    x |= dict(value=grade, wave=int(bool(r[10])) if len(r) > 10 else 0, type=r[9])
                rows.append(x)
    return rows


def air(valid, blend, ahead=AHEAD, band=(C.SOUTH, C.NORTH), storms=False):
    """The forecast for an hour, its grid, its lead and the indices (layer, lat, lon, index), each the largest of the
    cells round, as at a report."""
    p = 100.0 * np.array(C.LEVELS["ifs"])
    with ThreadPoolExecutor(12) as pool:
        f, lat, lon, lead = C.fields("ifs", valid, pool, ahead, 0 if is_out(valid, ahead) else BACK, band, storms)
    got = X.indices(f, p, lat, lon, dict(u=f["u0"], v=f["v0"]))
    v = np.stack([got[n][C.FIRST :] for n in blend["index"]], axis=-1).astype(np.float32)
    return f, lat, lon, lead, maximum_filter(v, (1, 3, 3, 1), mode=("nearest", "nearest", "wrap", "nearest"))


def stormy(f):
    """The storms' reach in fields of the whole globe -> (layer, lat, lon): 0 none, 1 in it, 2 where the CAPE is large."""
    q = np.arange(-4, 5)
    disc = np.hypot(q[:, None], q) <= 4.2

    def near(pick, a):
        return pick(np.pad(a, ((0, 0), (4, 4)), "wrap"), footprint=disc, mode="nearest")[:, 4:-4]

    rain, cape = (near(maximum_filter, f[n]) for n in ("conv_rain", "cape"))
    top = height(near(minimum_filter, f["conv_top"]))
    middle = np.array([30.48 * (a + b) / 2 for a, b in pairwise(edges())])
    return ((cape >= CAPE).astype(int) + (cape >= LARGE)) * (rain >= RAIN) * (middle[:, None, None] < top + OVER)


def scores(blend, valid):
    """The blend at random places of an hour (layer, place), 20-62N; None if the forecast is not there."""
    try:
        _, lat, lon, _, v = air(valid, blend)
    except (RuntimeError, AssertionError, OSError) as err:
        print(f"  {valid}: {err}", flush=True)
        return None
    rng = np.random.default_rng(valid)
    wide = np.flatnonzero((lat >= 20) & (lat <= 62))
    chance = np.cos(np.deg2rad(lat[wide]))
    y, x = rng.choice(wide, PLACES, p=chance / chance.sum()), rng.integers(0, lon.size, PLACES)
    kept = blend["mean"], blend["sd"], blend["weights"]
    return np.stack([total(v[k, y, x], blend["table"][:, k], kept) for k in range(len(v))])


def sky(blend, many):
    """What share of the sky is as rough as a score, from `many` hours drawn from the two winters."""
    every = [t for y in (2024, 2025) for t in range(stamp(y, 11, 15), stamp(y + 1, 4, 15), C.STEP)]
    pick = np.random.default_rng(1).choice(every, many, replace=False)
    with ProcessPoolExecutor(3) as pool:
        got = [x for x in pool.map(partial(scores, blend), [int(t) for t in pick]) if x is not None]
    print(f"{len(got)} of {many} hours read")
    if len(got) < 0.8 * many:
        raise SystemExit("too few hours")
    whole = np.concatenate(got, axis=1)
    blend["sky"] = np.quantile(whole, QUANTILES, axis=1).T
    each = [
        [float((np.interp(x[k], blend["sky"][k], QUANTILES) >= 1 - FLAG).mean()) for k in range(len(x))] for x in got
    ]
    print("share flagged by hour, 5th and 95th of 100:", np.percentile(np.mean(each, axis=1), [5, 95]).round(3))


def drift(blend, many):
    """The share flagged over the last 30 days and over the same dates of the two winters: a changed model shows here."""
    end = dt.datetime.now(dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    rng = np.random.default_rng(2)
    with ProcessPoolExecutor(3) as pool:
        for year in sorted({2024, 2025, end.year - (end.month < 7)}):
            last = int((end - dt.timedelta(days=round(365.25 * (end.year - (end.month < 7) - year)))).timestamp())
            pick = last - C.STEP * rng.choice(240, many, replace=False)
            got = [x for x in pool.map(partial(scores, blend), [int(t) for t in pick]) if x is not None]
            for share in (FLAG, RAISED):
                each = [
                    np.mean([np.interp(x[k], blend["sky"][k], QUANTILES) >= 1 - share for k in range(len(x))])
                    for x in got
                ]
                print(f"winter of {year}, {len(got)} hours: {share:.2f} of the sky is {np.mean(each):.3f}, hours {np.percentile(each, 5):.3f} to {np.percentile(each, 95):.3f}", flush=True)  # fmt: skip


def stamp(*day):
    return int(dt.datetime(*day, tzinfo=dt.UTC).timestamp())


def held():
    return {k: v if k == "index" else np.array(v) for k, v in json.loads(BLEND.read_text()).items()}


def written(blend, to=BLEND):
    """The blend's file, five figures a number."""
    short = {k: v if k == "index" else np.vectorize(lambda z: float(f"{z:.5g}"))(v).tolist() for k, v in blend.items()}
    to.write_text(json.dumps(short, separators=(",", ":")) + "\n")


def nearby(share, edges, k, y, x, fl, lat):
    """The least share of the sky, so the roughest air, within reach of a report."""
    cell = abs(lat[1] - lat[0])
    reach = NEAR_KM / 111.2 / cell - 1
    ks = [j for j in range(len(share)) if edges[j] - NEAR_FL <= fl <= edges[j + 1] + NEAR_FL or j == k]
    best = share[k, y, x]
    for dy in range(-int(reach), int(reach) + 1):
        if not 0 <= y + dy < lat.size:
            continue
        half = int(np.sqrt(reach**2 - dy**2) / np.cos(np.deg2rad(lat[y + dy])))
        there = share[np.ix_(ks, [y + dy], np.arange(x - half, x + half + 1) % share.shape[2])]
        best = min(best, there.min())
    return float(best)


def early(valid, lead, ahead=AHEAD):
    """Whether a lead (h) is that of the run standing in."""
    return lead != C.forecast(valid, ahead)[1]


def maps(out, valid):
    """[[hour of BESIDE, whether its IFS part is from the run standing in]] of the maps north.py has made."""
    import north
    from PIL import Image

    got = []
    for o in BESIDE:
        files = [out / n / f"{R.hour_of(valid + 3600 * o)}.png" for n in north.MAPS]
        if all(f.exists() for f in files):
            with Image.open(files[0]) as picture:
                got.append([o, "early" in picture.info])
    return got


def painted(share):
    """The world's picture of the shares (layer, lat from the south, lon)."""
    from PIL import Image

    rare = np.clip(-np.log10(np.maximum(share, 1e-4)) * STEPS, FLOOR, 255)
    return Image.fromarray(np.concatenate(rare[:, ::-1]).round().astype(np.uint8))


def second(out, valid):
    """{hour of BESIDE: (the shares of the sky of its maps of North America [(layer, lat, lon)], where they have
    one, and their grid)}, those of maps()."""
    import north
    from PIL import Image

    got = {}
    for o, _ in maps(out, valid):
        files = [out / n / f"{R.hour_of(valid + 3600 * o)}.png" for n in north.MAPS]
        shares, areas = zip(*(north.share(np.asarray(Image.open(f), float)) for f in files))
        got[o] = shares, areas, north.LAT, north.LON
    return got


def beside(two, tops, k, r):
    """The shares at a report and within reach of it on the maps of North America, one by one; nothing off them,
    none for the waves away from the high ranges."""
    shares, areas, lat, lon = two
    y, x = (round(float((v - a[0]) / (a[1] - a[0]))) for v, a in ((r["lat"], lat), (r["lon"], lon)))
    if not (0 <= y < lat.size and 0 <= x < lon.size and areas[0][y, x]):
        return []
    got = []
    for s, area in zip(shares, areas):
        here = (float(s[k, y, x]), nearby(s, tops, k, y, x, r["fl"], lat)) if area[y, x] else ()
        got += [round(v, 4) for v in here] or [None, None]
    return got


def hour(out, valid, blend):
    p = 100.0 * np.array(C.LEVELS["ifs"])
    rows = told(out, valid)
    f, lat, lon, lead, v = air(valid, blend, band=WORLD)
    with ThreadPoolExecutor(12) as pool:
        flashes = C.flashes(valid, pool)
    for r, d in zip(rows, C.lightning(rows, *flashes)):
        r["far"] = d if np.isfinite(d) else 9999.0
    share = np.stack([share_of_sky(v[k], k, blend) for k in range(len(v))])
    tops = edges()
    hills = maximum_filter(X.rough(X.ground(f["z"], p, f["ps"]), 7), 3, mode=("nearest", "wrap"))
    two = second(out, valid)
    cell, listed = lat[1] - lat[0], []
    for r in rows:
        k = int(np.clip(np.searchsorted(-p[C.FIRST :], -float(pressure(30.48 * r["fl"]))) - 1, 0, len(v) - 1))
        y, x = round((r["lat"] - lat[0]) / cell), round(r["lon"] % 360 / cell) % lon.size
        rank = dict(zip(blend["index"], ranks(v[k, y, x], blend["table"][:, k])))
        why = behind(r, rank, hills[y, x])
        near = nearby(share, tops, k, y, x, r["fl"], lat)
        listed.append([round((r["time"] - valid) / 60), r["lat"], r["lon"], r["fl"], k, round(float(share[k, y, x]), 4), why, r["kind"], r["value"], r["type"], round(near, 4)])  # fmt: skip
        o = (r["time"] - valid + 1800) // 3600
        if o in two:
            listed[-1] += beside(two[o], tops, k, r)
    tag = f"{dt.datetime.fromtimestamp(valid, dt.UTC):%Y%m%d%H}"
    folder = out / "expected"
    folder.mkdir(parents=True, exist_ok=True)
    painted(share).save(folder / f"{tag}.png", optimize=True)
    body = dict(
        valid=tag, made=f"{dt.datetime.now(dt.UTC):%Y-%m-%dT%H:%MZ}", lead=lead, levels=[list(q) for q in pairwise(tops)], lat=[float(lat[-1]), -float(cell)],
        lon=[float(lon[0]), float(cell)], steps=STEPS, flag=FLAG, raised=RAISED, within=[NEAR_KM, NEAR_FL], hours=maps(out, valid), early=early(valid, lead), rows=listed,
    )  # fmt: skip
    if two:
        body["area"] = {
            n: [round(float(a[0]), 4), round(float(a[1] - a[0]), 4)]
            for n, a in zip(("lat", "lon"), next(iter(two.values()))[2:])
        }
    (folder / f"{tag}.json").write_text(json.dumps(body, separators=(",", ":")))
    strong = [r for r in listed if (r[8] >= 3 if r[7] == "p" else r[8] >= 0.2)]
    print(f"{tag} ({lead} h ahead): {len(rows)} reports, {len(strong)} moderate or worse, of which flagged {sum(r[10] <= FLAG for r in strong)} ({sum(r[5] <= FLAG for r in strong)} at the very place), raised {sum(FLAG < r[10] <= RAISED for r in strong)}", flush=True)  # fmt: skip


def edges():
    """The flight levels between which the layers lie."""
    return [round(float(height(100.0 * q)) / 30.48) for q in C.LEVELS["ifs"][C.FIRST :]]


def height(pa):
    """Metres of pressure altitude of a pressure (Pa) in the standard atmosphere."""
    return np.where(pa > 22632, 44330.8 * (1 - (pa / 101325) ** 0.190263), 11000 + 6341.6 * np.log(22632 / pa))


def main() -> int:
    import north

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("fit", "sky", "drift", "hours"))
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--cases", type=Path)
    ap.add_argument("--many", type=int, default=90, help="hours of the winters the sky is taken from")
    a = ap.parse_args()
    if a.what == "fit":
        fit(a.cases)
        return 0
    blend = held()
    if a.what == "sky":
        sky(blend, a.many)
        written(blend)
        return 0
    if a.what == "drift":
        drift(blend, a.many)
        return 0
    last = int(dt.datetime.now(dt.UTC).timestamp() + C.WITHIN) // C.STEP * C.STEP
    lost, hours = 0, list(due(a.out, last))
    for valid in hours:
        try:
            hour(a.out, valid, blend)
        except (RuntimeError, AssertionError, OSError) as err:
            lost += 1
            print(f"::warning::expected turbulence, {valid}: {err}", flush=True)
    index = a.out / "hours.json"
    body = json.loads(index.read_text())
    for layer in ("expected", *north.MAPS):
        body["layers"][layer] = R.expire(a.out, layer, R.hour_of(last - 3600 * KEEP_H + 1))
    index.write_text(json.dumps(body, separators=(",", ":")))
    return int(lost > 0 and lost == len(hours))


if __name__ == "__main__":
    raise SystemExit(main())
