#!/usr/bin/env python3
"""The turbulence forecast over North America, and the world's for the next two days: hybrid.py's blend from the models that
reach each part, and beyond them the IFS alone.

THE MODELS, all of 3 km, each with the IFS: the HRRR of Alaska where it reaches (the Yukon and northwestern British
Columbia too), the one of the 48 States, and between them the RRFS, on pressure levels and without turbulent energy. They
are eased into one another over EASE km; past their edges the turbulence is carried on and fades into the IFS's own over
FADE km, and the waves are told up to FAR km from a model. An hour needs the HRRR of the 48 States; where another is not
out, the IFS stands in for it, without waves.

ONE SCALE. Every part counts as the share of the winters' air over the United States, by the weights fitted there, so
that a shade is the same roughness all over the map. The RRFS's values are ranked as the HRRR's as rare in the same air,
and its totals told as the HRRR's at the same reports (blend_rrfs.json).

HIGH RANGES. In the HRRR of Alaska and the RRFS ground counts from LOWER up, not hybrid.py's 7,000 ft: their grids smooth
the Coast Mountains of northern British Columbia to just under that.

THE LOW SKY. For the hours ahead, low.py's flight categories and wind shear under 2,000 ft, from the same three models
without the IFS, on a finer map of their own that fills the same span: the HRRR of the 48 States first, then Alaska's,
then the RRFS, and beyond all three the RRFS's grids of North America. An hour's turbulence does not wait for them, and
the page is told which hours have them.

ICING. For the same hours and on the same finer map, icing.py's supercooled liquid water, from the same models; the
page is told which hours have it.

STORMS. For the hours ahead, the HRRRs' as hybrid.py has them, with their echo tops, and, where neither reaches, the
IFS's of the world's maps at the nearest hour of those, without tops. Mountain waves reach the updraft of a storm in
Alaska, but not with its echo top.

    python scripts/aviation/north.py alike --ifs DIR --cases DIR   blend_rrfs.json, from two runs of "Turbulence cases":
                                                                   the models ifs and rrfs, at the same reports
    python scripts/aviation/north.py hours OUT                     the newest MOST of the past hours due, in OUT/north/ and
                                                                   OUT/north_wave/<hour>.png
    python scripts/aviation/north.py world OUT                     the newest run's world, OUT/ahead/<run>/world/ and
                                                                   storm_world/, and OUT/ahead.json
    python scripts/aviation/north.py owed OUT                      the other hours due and those of that run still to be
                                                                   made, as a list of shares of the work; empty if none
    python scripts/aviation/north.py make OUT --at 2026122900+12   such hours, past ones or, with a lead, a run's: in its
                                                                   north/, north_wave/, storm_north/,
                                                                   top_north/, cat_north/, llws_north/ and
                                                                   ice_north/; with +12/low or +12/ice the
                                                                   low sky's two or the icing's alone
    python scripts/aviation/north.py ready OUT < LIST              OUT/north.json, as ahead.json, once nearly all of the
                                                                   run's hours are in the list of the store's files

A picture holds the layers of expected.py one under another, north up, on the map's grid: -log10(share) x STEPS, at least
1; for the waves 0 out of the high ranges' reach, and 1 in it without waves. Its text "early" marks a map whose IFS part is
from a run standing in. The storms' echo tops are one layer, in steps of TOP; the low sky's two are low.py's, the icing's
is icing.py's.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import expected as E  # first: it puts scripts/turbulence on the path
import cases as C  # isort: skip
import hrrr_cases as H
import hybrid as Y
import icing as I
import low as L
import numpy as np
import reports as R
import rrfs_cases as Q
from indices import KAPPA
from PIL import Image, PngImagePlugin
from scipy.ndimage import distance_transform_edt, uniform_filter

SPAN = 73.0, 14.0, -180.0, -50.0
LAT, LON = Y.places(SPAN)
LOWER = 1828.8  # m (6,000 ft)
ALASKA, STATES, NORTH = Y.Area(H.ALASKA, SPAN, H.HALF, LOWER), Y.Area(H.US, SPAN), Y.Area(Q.NORTH, SPAN, 5, LOWER)
MAPS, STORMS = ("north", "north_wave"), ("storm_north", "top_north")
LOW = (
    ("HRRR", STATES, False),
    ("HRRR of Alaska", ALASKA, False),
    ("RRFS", NORTH, True),
    ("RRFS of North America", L.wide(SPAN), True),
)
THREADS = 8
TOP = 152.4  # m (500 ft)
ALIKE = E.HERE / "blend_rrfs.json"
NAMES = tuple(n for n in Y.FINE if n != "tke")
EASE, FADE, FAR = 100.0, 60.0, 120.0  # km
MIDDLES, PARTED = (
    (60.5, 37.0),
    50.0,
)  # latitudes whose degree of longitude counts for the map north and south of the last
FIRST = int(np.flatnonzero(Q.PRESSURES <= 575)[0])  # hPa, under the lowest flight level with one to spare
ALOFT = int(np.flatnonzero(Q.PRESSURES == 525)[0])  # as high as hybrid.py's wind over the mountains
LEADS = range(3, 49)  # h, of the forecast; the IFS has every third
MOST = 3  # past hours made at once
PARTS, EACH = 6, 4  # at most so many shares, of at least so many hours
ENOUGH = 0.9  # of the hours to come, for the page to go over to a run


def read(valid, pool, area, ahead=E.AHEAD):
    """The RRFS's hour as hybrid.read gives the HRRR's; its turbulent energy, which it does not give, is nought."""
    air, land = Q.files(valid, ahead, "ak")
    want = [(air, at, span) for at, span in Q.parts(air) if at[1] is not None and at[1] >= FIRST]
    want += [(land, at, span) for at, span in Q.parts(land) if at[0] == "zs"]
    if len(want) != len(Q.VARS) * (Q.PRESSURES.size - FIRST) + 1:
        raise RuntimeError(f"{len(want)} fields in {air}")
    got = dict(pool.map(lambda w: (w[1], H.decode(C.get(w[0], w[2]), area.grid)), want))
    f = {n: np.stack([got[n, k] for k in range(FIRST, Q.PRESSURES.size)]) for n in Q.VARS.values()}
    p = np.broadcast_to(100.0 * Q.PRESSURES[FIRST:, None, None], f["z"].shape).astype(np.float32)
    aloft = [uniform_filter(f[n][ALOFT - FIRST], Y.THIN) for n in "uv"]
    return f | dict(p=p, theta=f["t"] * (1e5 / p) ** KAPPA, tke=np.zeros_like(p), zs=got["zs", None], aloft=aloft)


def half(blend):
    """The HRRR's part of the blend, the turbulent energy left out."""
    mean, sd, w = Y.halves(blend)[1]
    keep = [Y.FINE.index(n) for n in NAMES]
    return mean[keep], sd[keep], np.concatenate([w[:1], w[1:][keep]])


def told(total, match):
    """The RRFS's totals as the HRRR's at the same reports, by quantile; as far beyond the last as they are."""
    ours, theirs = match
    return np.interp(total, theirs, ours) + np.maximum(total - theirs[-1], 0) + np.minimum(total - theirs[0], 0)


def alike(ifs, cases, blend):
    """The RRFS's tables: for every value of the HRRR's, the RRFS's as rare in the same columns and hours over the US;
    and the quantiles of both blends' totals at the same reports."""
    tables, rows, points, names = [], [], None, None
    for folder in (ifs, cases):
        got = [np.load(f) for f in sorted(folder.glob("**/part*.npz"))]
        names = [str(c) for c in got[0]["columns"]]
        points = np.concatenate([g["points"] for g in got], axis=-1)
        rows.append(dict(zip(names, np.concatenate([g["table"] for g in got]).T)))
        key = np.column_stack([np.round(rows[-1][n], 3) for n in ("kind", "time", "lat", "lon", "alt", "value")])
        tables.append({t: i for i, t in enumerate(map(tuple, key))})
    fields = [n[2:] for n in names if n.startswith("i_")]
    lowest = int(30.48 * Y.FLS[0] // H.BAND)

    def equal(name, table):
        one, two = (points[fields.index(f"{m}_{name}")] for m in ("hrrr", "rrfs"))
        out = []
        for a, b, t in zip(one[lowest:], two[lowest:], table[lowest:]):
            held = np.sort(a[np.isfinite(a)])
            out.append(np.quantile(b[np.isfinite(b)], np.searchsorted(held, t) / held.size))
        return np.stack([out[0]] * lowest + out)

    fine = np.stack([equal(n, blend["fine"][Y.FINE.index(n)]) for n in NAMES])
    flux = equal("flux", blend["flux"])
    a, b = np.array([(i, tables[1][t]) for t, i in tables[0].items() if t in tables[1]]).T
    a, b = (np.array(q)[rows[0]["alt"][a] >= 30.48 * E.LOWEST] for q in (a, b))
    layer, band = rows[0]["layer"][a].astype(int), np.minimum(rows[0]["alt"][a] // H.BAND, H.BANDS - 1).astype(int)

    def part(values, at, table, weights):
        out = np.empty(len(at))
        for k in np.unique(at):
            out[at == k] = E.total(values[at == k], table[:, k], weights)
        return out

    first, second = Y.halves(blend)
    ours = part(np.column_stack([rows[0][f"i_{n}"][a] for n in blend["index"]]), layer, blend["table"], first)
    totals = [
        ours + part(np.column_stack([rows[1][f"i_{m}_{n}"][b] for n in q]), band, t, w)
        for m, q, t, w in (("hrrr", Y.FINE, blend["fine"], second), ("rrfs", NAMES, fine, half(blend)))
    ]
    match = np.quantile(totals, np.concatenate([np.linspace(0.01, 0.9, 30), 1 - 10 ** -np.linspace(1.1, 2.7, 17)]), axis=1).T  # fmt: skip
    print(f"{a.size} reports; correlation of the totals {np.corrcoef(totals)[0, 1]:.3f}")
    E.written(dict(fine=fine, flux=flux, match=match), ALIKE)


def within(area):
    """How far (km) the places of the map are inside the area's model, less than nought outside."""
    j, i = H.cell(*np.meshgrid(LAT, LON, indexing="ij"), area.grid)
    cells = np.minimum.reduce([j, area.grid.ny - 1 - j, i, area.grid.nx - 1 - i]) - area.edge
    return cells * area.grid.dx / 1000


def eased(parts):
    """One map (layer, lat, lon) of several, [(map, km inside)], the first one's wherever it is EASE km inside; not a
    number where there is none."""
    total, weight, left = 0.0, 0.0, 1.0
    for a, far in parts:
        here = np.isfinite(a[0])
        w = np.where(here, left * np.clip(far / EASE, 1e-3, 1), 0)
        total, weight = total + w * np.nan_to_num(a), weight + w
        left = np.where(here, left * (1 - np.clip(far / EASE, 0, 1)), left)
    return np.where(weight > 0, total / np.maximum(weight, 1e-12), np.nan)


def parted(of):
    """What a map (..., lat, lon) comes to for either of MIDDLES, each on its side of PARTED."""
    north, south = map(of, MIDDLES)
    return np.where(LAT[:, None] > PARTED, north, south)


def carried(a):
    """A map with the nearest value where it has none, and how far (km) that is."""

    def nearest(lat):
        """how far, and the row and the column"""
        cell = 11.12, 11.12 * np.cos(np.deg2rad(lat))
        far, at = distance_transform_edt(np.isnan(a[0]), sampling=cell, return_indices=True)
        return np.stack([far, *at])

    far, j, i = parted(nearest)
    return a[:, j.astype(int), i.astype(int)], far


def painted(rare, floor=1):
    """The picture of the module's note from the -log10 of the shares; it tells nothing apart below `floor`."""
    a = np.clip(rare * E.STEPS, max(floor, 2), 255)
    return np.concatenate(np.where(np.isfinite(rare), np.where(rare > 0, a, 1), 0)).round().astype(np.uint8)


def share(picture):
    """A picture's share of the sky as rough (layer, lat, lon), 1 where it has none, and where it has one."""
    a = picture.reshape(-1, LAT.size, LON.size)
    return 10 ** (-a / E.STEPS), a[0] > 0


def hour(out, valid, blend, ahead=E.AHEAD, floor=1):
    """The two maps of an hour in OUT."""
    alike = Y.held(ALIKE)
    rrfs = dict(read=read, half=half(blend), tables=alike, names=NAMES, told=lambda a: told(a, alike["match"]))
    rough, waves, high = [], [], np.zeros((LAT.size, LON.size), bool)
    for title, area, model in (("HRRR of Alaska", ALASKA, None), ("HRRR", STATES, None), ("RRFS", NORTH, rrfs)):
        try:
            totals, there, near, _ = Y.both(valid, blend, area, ahead, model)
        except (RuntimeError, AssertionError, OSError) as err:
            if area is STATES:
                raise
            print(f"::warning::turbulence, {R.hour_of(valid)}, without the {title}: {err}", flush=True)
            continue
        far = within(area)
        one, two = (Y.rare(totals[n], blend[f"sky_{n}"]) for n in ("us", "wave"))
        rough.append((one, far))
        waves.append((np.where(there | np.isnan(two), two, 0), far))
        high |= near & (far > 0)
    _, alone, early = Y.between(valid, SPAN, ahead)
    a, far = carried(eased(rough))
    w = np.clip(1 - far / FADE, 0, 1)
    a = w * a + (1 - w) * Y.rare(alone, blend["sky_ifs"])
    b, far = carried(eased(waves))
    b = np.where(parted(lambda m: Y.joined(high, m)) & (far <= FAR), b, np.nan)
    note = PngImagePlugin.PngInfo()
    if early:
        note.add_text("early", "1")
    for n, v in zip(MAPS, (a, b)):
        f = out / n / f"{R.hour_of(valid)}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(painted(v, floor)).save(f, optimize=True, pnginfo=note)
        print(f"{f.stem} {n}: {np.mean(v[np.isfinite(v)] >= -np.log10(E.FLAG)):.3f} of the sky flagged", flush=True)


def storms(out, valid, lead):
    """The storms' reach (layer, lat, lon), of a run whose world's are in OUT, and the echo tops (lat, lon; m) of those
    the HRRRs have."""
    near = [t for t in range(valid - 7200, valid + 7201, 3600) if t % C.STEP == 0]
    near = [t for t in near if (out / "storm_world" / f"{R.hour_of(t)}.png").exists()]
    if not near:
        raise RuntimeError(f"no storms of the world near {R.hour_of(valid)}")
    f = out / "storm_world" / f"{R.hour_of(min(near, key=lambda t: abs(t - valid)))}.png"
    j, i = np.round(4 * (90 - LAT)).astype(int), np.round(4 * (LON % 360)).astype(int) % 1440
    reach = np.asarray(Image.open(f)).reshape(-1, 721, 1440)[:, j[:, None], i] > 0
    tops = np.zeros(reach.shape[1:])
    for area in (STATES, ALASKA):
        inside = within(area) > 0
        own, high = Y.storms(valid, lead, area)
        reach, tops = np.where(inside, own, reach), np.where(inside, high, tops)
    return reach, tops


def kept(run, tag, names):
    """Whether a run's hour has all the pictures named."""
    return all((run / n / f"{tag}.png").exists() for n in names)


def put(run, tag, names, pictures):
    """A run's pictures of an hour, each in its folder."""
    for n, a in zip(names, pictures):
        f = run / n / f"{tag}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(a.astype(np.uint8)).save(f, optimize=True)


def make(out, hours, blend):
    """Hours as owed() names them: a past hour, a run's with its lead, or with "/low" or "/ice" such an hour's low sky
    or icing alone."""
    for name in hours:
        at, _, part = name.partition("/")
        tag, _, lead = at.partition("+")
        valid = int(R.start(tag).timestamp())
        try:
            if not lead:
                hour(out, valid, blend)
                continue
            run = out / "ahead" / R.hour_of(valid - 3600 * int(lead))
            if not part:
                hour(run, valid, blend, int(lead), E.FLOOR)
                reach, tops = storms(run, valid, int(lead))
                put(run, tag, STORMS, (np.concatenate(255 * reach), np.minimum(np.round(tops / TOP), 255)))
        except (RuntimeError, AssertionError, OSError) as err:
            print(f"::warning::turbulence, {name}: {err}", flush=True)
            continue
        for word, of in (("low", L), ("ice", I)):
            if part in ("", word):
                try:
                    with ThreadPoolExecutor(THREADS) as pool:
                        put(run, tag, of.MAPS, of.pictures(valid, int(lead), LOW, pool))
                except (RuntimeError, AssertionError, OSError, ValueError, LookupError) as err:
                    print(f"::warning::{word}, {name}: {err!r}", flush=True)


def wanted(out, valid):
    """Whether an hour's maps are to be made: not held, or held from a run standing in for one now out."""
    files = [out / n / f"{R.hour_of(valid)}.png" for n in MAPS]
    if not all(f.exists() for f in files):
        return True
    with Image.open(files[0]) as picture:
        return "early" in picture.info and all(E.is_out(t) for t in Y.around(valid))


def due(out):
    """The past hours to make, newest first."""
    last = int(dt.datetime.now(dt.UTC).timestamp() + 1800) // 3600 * 3600
    return [R.hour_of(t) for t in range(last, last - 3600 * R.KEEP_H, -3600) if wanted(out, t)]


def to_come(run):
    """A run's hours still to come, as {hour: lead}."""
    start = int(R.start(run).timestamp())
    now = dt.datetime.now(dt.UTC).timestamp()
    return {R.hour_of(start + 3600 * h): h for h in LEADS if start + 3600 * h >= now - 1800}


def shown(out, name):
    """The run of OUT/<name>.json, or none."""
    f = out / f"{name}.json"
    return json.loads(f.read_text())["run"] if f.exists() else None


def owed(out):
    """The hours still to be made, in shares: names as of make()."""
    run = shown(out, "ahead")
    ahead = [f"{h}+{lead}" for h, lead in to_come(run).items()] if run else []
    folder = out / "ahead" / run if run else None
    left = [q for q in ahead if not kept(folder, q[:10], (*MAPS, *STORMS))]
    whole = set(left)
    for word, of in (("low", L), ("ice", I)):
        left += [f"{q}/{word}" for q in ahead if q not in whole and not kept(folder, q[:10], of.MAPS)]
    if not left and shown(out, "north") != run:
        left = ahead[-1:]  # so that ready() has its turn again
    todo = left + due(out)
    n = min(PARTS, -(-len(todo) // EACH))
    return [" ".join(todo[k::n]) for k in range(n)]


def ready(out, files):
    """OUT/north.json, for the page, if the run has nearly all its hours among the store's files; else the run before
    stays."""
    held = {tuple(f.split("/")[-3:]) for f in files}
    run = max(q[0] for q in held if len(q) == 3 and q[0].isdigit())
    ahead = to_come(run)
    made = [[h, lead] for h, lead in ahead.items() if all((run, n, f"{h}.png") in held for n in (*MAPS, *STORMS))]
    low, ice = ([h for h, _ in made if all((run, n, f"{h}.png") in held for n in of.MAPS)] for of in (L, I))
    print(f"{run}: {len(made)} of {len(ahead)} hours, {len(low)} with the low sky, {len(ice)} with icing")
    if made and len(made) >= ENOUGH * len(ahead):
        write(out, "north", run, made, lat=[SPAN[0], -0.1], lon=[SPAN[2], 0.1], low=low, ice=ice, span=SPAN)


def write(out, name, run, hours, **grid):
    body = dict(run=run, hours=hours, levels=[list(q) for q in pairwise(E.edges())], steps=E.STEPS, **grid)
    (out / f"{name}.json").write_text(json.dumps(body, separators=(",", ":")))


def newest():
    """The newest 00 or 12 UTC run whose last hour both the IFS and the HRRR have."""
    now = dt.datetime.now(dt.UTC).timestamp()
    for run in range(int(now // 43200) * 43200, int(now) - 3 * 86400, -43200):
        try:
            C.ifs(dt.datetime.fromtimestamp(run, dt.UTC), LEADS[-1], "0p25")
            H.listed(run + 3600 * LEADS[-1], LEADS[-1])
        except RuntimeError:
            continue
        return R.hour_of(run)
    raise SystemExit("no run of both models")


def world(out):
    """The IFS's own maps of the newest run and its storms' reach (128, and 255 where the CAPE is large), at its hours still
    to come. The two newest runs stay, and the one the page has for North America."""
    run, own, made = newest(), E.held(), []
    folder = out / "ahead" / run
    for tag, lead in to_come(run).items():
        if lead % (C.STEP // 3600):
            continue
        files = [folder / n / f"{tag}.png" for n in ("world", "storm_world")]
        try:
            if not all(f.exists() for f in files):
                f, _, _, _, v = E.air(int(R.start(tag).timestamp()), own, lead, E.WORLD, storms=True)
                for q in files:
                    q.parent.mkdir(parents=True, exist_ok=True)
                reach = np.array([0, 128, 255], np.uint8)[np.concatenate(E.stormy(f)[:, ::-1])]
                Image.fromarray(reach).save(files[1], optimize=True)
                E.painted(np.stack([E.share_of_sky(a, k, own) for k, a in enumerate(v)])).save(files[0], optimize=True)
        except (RuntimeError, AssertionError, OSError) as err:
            print(f"::warning::turbulence of the world {lead} h ahead: {err}", flush=True)
            continue
        made.append([tag, lead])
    if not made:
        raise SystemExit("no hour made")
    write(out, "ahead", run, made, lat=[90.0, -0.25], lon=[0.0, 0.25])
    runs = sorted((out / "ahead").iterdir())
    for old in runs[:-2]:
        if old.name != shown(out, "north"):
            shutil.rmtree(old)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("alike", "hours", "world", "owed", "make", "ready"))
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--ifs", type=Path)
    ap.add_argument("--cases", type=Path)
    ap.add_argument("--at", nargs="+", help="hours, YYYYMMDDHH, UTC, with +LEAD for a run's")
    a = ap.parse_args()
    if a.what == "alike":
        alike(a.ifs, a.cases, Y.held())
    elif a.what == "hours":
        make(a.out, due(a.out)[:MOST], Y.held())
    elif a.what == "world":
        world(a.out)
    elif a.what == "owed":
        print(json.dumps(owed(a.out)).removeprefix("[]"))
    elif a.what == "make":
        make(a.out, a.at, Y.held())
    else:
        ready(a.out, [line.split()[0] for line in sys.stdin if line.strip()])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
