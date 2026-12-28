#!/usr/bin/env python3
"""The turbulence forecast over the United States from two models: the IFS of expected.py and the HRRR on its own levels.

THE BLEND. Every index of the IFS (0.25 degrees) and FINE of the HRRR (3 km, levels that follow the ground), as ranks in
one logistic fit to what airliners measured in two winters, 3 to 12 hours ahead. The HRRR's are the largest within 15 km
and 300 m, as in scripts/turbulence/hrrr_cases.py; a layer has the roughest of the flight levels FLS in it. The blend
counts as the share of the sky over the HRRR's own area, at that height, that looks at least as rough. Its maps are made
every hour, with the IFS's part in proportion between its own hours, three apart.

MOUNTAIN WAVES. A second fit, only within REACH km downwind of ground above SUMMIT, to the moderate or worse reports whose
pilot names a mountain wave: that blend and `flux`, the momentum the HRRR's own waves carry up at that height, within 45
km. It counts as the share of the sky there. The map takes in the gaps of up to 2 x JOIN km between those parts, and
marks waves where that flux is among the sky's strongest WAVES.

STORMS. For the hours ahead, where the HRRR has an updraft of at least UPDRAFT within AROUND km in the hour, up to OVER
above its highest echo top there. A layer is in it by its middle height. Not part of the blends, which are for clear air.

AREAS. The above is `us`. `alaska` is the Alaska HRRR's, over Alaska, the Yukon and northwestern British Columbia: the same
weights, which hold up there, on ranks and shares of its own air.

    python scripts/aviation/hybrid.py fit --ifs DIR --hrrr DIR --ground FILE --winds FILE   blend_us.json, beside this
                                  file (the HRRR's terrain, m, as .npy; the winds of scripts/turbulence/winds.py)
    python scripts/aviation/hybrid.py carry --area alaska --hrrr DIR    its blend file: those weights, its cases' ranks
    python scripts/aviation/hybrid.py sample OUT --part 0 8             the blend at random places of winter hours
    python scripts/aviation/hybrid.py sky OUT                           and from those, how much of the sky is as rough
    python scripts/aviation/hybrid.py hours OUT                         OUT/us/ and OUT/wave/<hour>.png, those not there yet
    python scripts/aviation/hybrid.py hours OUT --area alaska --at 2025041405       those hours of an area
    python scripts/aviation/hybrid.py ahead OUT                         the same of the next 48 hours, in OUT/ahead/

A picture holds the layers of expected.py one under another, north up, on the grid of the area: -log10(share) x STEPS,
at least 1, and 0 outside the HRRR's area or, for the waves, out of the high ranges' reach, where 1 is air in reach
without waves. Its text "early" marks a map whose
IFS part is from a run standing in.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import expected as E  # first: it puts scripts/turbulence on the path
import cases as C  # isort: skip
import hrrr_cases as H
import hrrr_maps as M
import numpy as np
import reports as R
from gdps_turb import logistic, pressure
from indices import KAPPA, RD, G
from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates, maximum_filter, uniform_filter
from winds import LEVEL, THIN


@dataclass(frozen=True)
class Area:
    """Where the maps are: the HRRR's grid, the degrees north and east they span, 0.1 apart, and the blend's file."""

    grid: H.Grid
    north: float
    south: float
    west: float
    east: float
    file: str

    @property
    def lat(self):
        return np.linspace(self.north, self.south, round(10 * (self.north - self.south)) + 1)

    @property
    def lon(self):
        return np.linspace(self.west, self.east, round(10 * (self.east - self.west)) + 1)


US = Area(H.US, 53.5, 20.5, -136.0, -59.0, "blend_us.json")
ALASKA = Area(H.ALASKA, 73.0, 48.0, -180.0, -115.0, "blend_alaska.json")
AREAS = dict(us=US, alaska=ALASKA)
FINE = ("tke", "ri", "ti1", "vws", "def")
FLS = np.arange(190, 440, 20)
WINTERS = [t for y in (2024, 2025) for t in range(E.stamp(y, 11, 15), E.stamp(y + 1, 4, 15), C.STEP)]
SUMMIT, REACH, ASIDE = 2133.6, 400.0, 4.0  # m (7,000 ft), km, and what a km across the wind counts as
JOIN = 150.0  # km
WAVES = 0.2
MAPS = ("us", "wave")
UPDRAFT, OVER, AROUND = 4.0, 1500.0, 52.0  # m/s, m, km
LEADS = range(3, 49)  # h, of the forecast; the IFS has every third
MANY = 64  # hours of them the sky is taken from


def matched(ifs, hrrr):
    """The reports both models have, clear of storms: the IFS's rows, the names of its indices, their
    ranks with those of FINE behind, and the rank of `flux`."""
    import score as S

    one, two = (S.load(d, (E.LOWEST, 600)) for d in (ifs, hrrr))
    keys = [
        list(map(tuple, np.column_stack([np.round(d[n], 3) for n in ("kind", "time", "lat", "lon", "alt", "value")])))
        for d in (one[0], two[0])
    ]
    where = {t: i for i, t in enumerate(keys[1])}
    a, b = np.array([(i, where[t]) for i, t in enumerate(keys[0]) if t in where]).T
    fair = S.clear(one[0])[1][a] & S.clear(two[0])[1][b]
    a, b = a[fair], b[fair]
    pick = [two[1].index(f"{n}_max") for n in FINE]
    x = np.hstack([one[2][a], two[2][b][:, pick]])
    return {n: v[a] for n, v in one[0].items()}, one[1], x, two[2][b, two[1].index("flux")]


def table(folder, names):
    """The quantiles of the winters' air (index, layer, QUANTILES) for the ranks; not a number where a layer has none."""
    got = [np.load(f) for f in sorted(folder.glob("**/part*.npz"))]
    index = [str(c)[2:] for c in got[0]["columns"] if str(c).startswith("i_")]
    points = np.concatenate([g["points"] for g in got], axis=-1)[[index.index(n) for n in names]]
    return np.moveaxis(np.nanquantile(np.where(np.isfinite(points), points, np.nan), E.QUANTILES, axis=-1), 0, -1)


def reached(ground, j, i, u, v):
    """Whether cells (rows j, columns i) of the HRRR lie within REACH of terrain (m) above SUMMIT, back along the wind (m/s)
    over them: the way upwind to a point and ASIDE times that from there to the ground, at the least."""
    away = distance_transform_edt(ground < SUMMIT) * H.DX / 1000
    speed = np.maximum(np.hypot(u, v), 1.0)
    out = np.zeros(np.shape(j), bool)
    for s in np.arange(0, REACH + 1, 10.0):
        a, b = (np.round(q - s * 1000 / H.DX * w / speed).astype(int) for q, w in ((j, v), (i, u)))
        inside = (a >= 0) & (a < away.shape[0]) & (b >= 0) & (b < away.shape[1])
        out[inside] |= s + ASIDE * away[a[inside], b[inside]] <= REACH
    return out


def joined(high, area):
    """A part of the area's map with the gaps of up to 2 x JOIN km between its parts, and its holes, filled in."""
    cell = 11.12, 11.12 * np.cos(np.deg2rad((area.north + area.south) / 2))
    wide = distance_transform_edt(~high, sampling=cell) <= JOIN
    return high | binary_fill_holes(distance_transform_edt(wide, sampling=cell) > JOIN)


def fit(ifs, hrrr, ground, winds):
    d, index, x, flux = matched(ifs, hrrr)
    j, i = (np.round(a).astype(int) for a in H.cell(d["lat"], d["lon"]))
    air = np.load(winds)
    held = np.searchsorted(air["hours"], d["valid"])
    assert (air["hours"][held] == d["valid"]).all()
    y, z = ((a // THIN).clip(0, n - 1) for a, n in zip((j, i), air["u"].shape[2:]))
    high = reached(np.load(ground), j, i, *(air[n][held, 0, y, z].astype(float) for n in "uv"))
    kind, weight = d["kind"], d["weight"]
    rng = np.random.default_rng(0)
    rough, flights = np.flatnonzero(kind == 2), np.flatnonzero(kind == 3)
    rough = rng.choice(rough, min(4000, rough.size), replace=False)
    flights = rng.choice(flights, 4 * rough.size, p=weight[flights] / weight[flights].sum())
    q = np.concatenate([rough, flights])
    b = logistic(x[q], np.repeat([1.0, 0.0], [rough.size, flights.size]))[1]
    blend = dict(index=index, mean=x[q].mean(0), sd=x[q].std(0) + 1e-9, weights=b)
    fine = table(hrrr, [*(f"{n}_max" for n in FINE), "flux"])
    named = np.flatnonzero(high & (d["wave"] == 1) & (kind <= 1) & ((kind == 0) | (d["value"] >= 3)))
    flights = np.flatnonzero(high & (kind == 3))
    flights = rng.choice(flights, 6 * named.size, p=weight[flights] / weight[flights].sum())
    q = np.concatenate([named, flights])
    x = np.column_stack([b[0] + ((x[q] - blend["mean"]) / blend["sd"]) @ b[1:], flux[q]])
    w = logistic(x, np.repeat([1.0, 0.0], [named.size, flights.size]), ridge=10.0)[1]
    print(f"{rough.size} rough and {named.size} waves; the wave's weights {w.round(2)}")
    blend |= dict(wave_mean=x.mean(0), wave_sd=x.std(0) + 1e-9, wave_weights=w)
    E.written(blend | dict(table=table(ifs, index), fine=fine[:-1], flux=fine[-1]), E.HERE / US.file)


def carry(hrrr, area):
    """An area's blend file from the US one: its weights, with the ranks of the area's own air."""
    blend = {k: v for k, v in held(US).items() if not k.startswith("sky_")}
    fine = table(hrrr, [*(f"{n}_max" for n in FINE), "flux"])
    E.written(blend | dict(fine=fine[:-1], flux=fine[-1]), E.HERE / area.file)


def held(area):
    return {k: v if k == "index" else np.array(v) for k, v in json.loads((E.HERE / area.file).read_text()).items()}


def halves(blend):
    """The blend's two parts, (mean, sd, weights with the constant first), whose totals add up."""
    n = len(blend["index"])
    w = blend["weights"]
    return (
        (blend["mean"][:n], blend["sd"][:n], w[: n + 1]),
        (blend["mean"][n:], blend["sd"][n:], np.concatenate([[0.0], w[n + 1 :]])),
    )


def lowest(p):
    """The first level needed: the second of those all under the flight levels from the top; the first where a summit is
    above them."""
    return max(int((p > pressure(30.48 * FLS[0] - 2 * H.REACH)).all(axis=(1, 2)).sum()) - 2, 0)


def read(valid, pool, area, ahead=E.AHEAD):
    """The HRRR's hour, from the run at least `ahead` hours before it, on its levels round the flight levels: u, v, tke, w, z, p, theta (level, y, x); the ground, zs; and the wind over the mountains, aloft (u and v, y, x)."""
    url, _, parts = H.listed(valid, ahead, area.grid)
    spans = dict(parts)

    def field(at):
        return H.decode(C.get(url, spans[at]), area.grid)

    ps, zs = pool.map(field, [("ps", None), ("zs", None)])
    z, t = (np.stack(list(pool.map(field, [(n, k) for k in range(H.LEVELS)]))) for n in "zt")
    p, lp, below, tb = np.empty_like(z), np.log(ps), zs, t[0]
    for k in range(H.LEVELS):
        lp = lp - G * (z[k] - below) / (RD * 0.5 * (t[k] + tb))
        below, tb = z[k], t[k]
        p[k] = np.exp(lp)
    low = lowest(p)
    f = {n: np.stack(list(pool.map(field, [(n, k) for k in range(low, H.LEVELS)]))) for n in ("u", "v", "tke", "o")}
    z, t, p = z[low:], t[low:], p[low:]
    f["w"] = -f.pop("o") * RD * t / (p * G)
    aloft = [uniform_filter(field((n, LEVEL[0])), THIN) for n in "uv"]
    return f | dict(z=z, p=p, theta=t * (1e5 / p) ** KAPPA, zs=zs, aloft=aloft)


def fine_part(f, half, blend, pool):
    """The HRRR's part of the total in every layer of expected.py on the thinned grid -> (layer, y, x), and the rarity of
    the momentum its waves carry there."""
    n, near = len(f["z"]), 2 * H.NEAR + 1

    def level(k):
        s = slice(k - 1, k + 2)
        got = H.local(f["u"][s], f["v"][s], np.zeros_like(f["u"][s]), f["z"][s], f["theta"][s], f["tke"][s])
        top = np.stack([M.thin(maximum_filter(got[q][0], near, mode="nearest")) for q in FINE], axis=-1)
        w = f["w"][k]
        return top, np.hypot(*(M.mean(a * w) - M.mean(a) * M.mean(w) for a in (f["u"][k], f["v"][k])))

    top, flux = map(np.stack, zip(*pool.map(level, range(1, n - 1))))
    z, lp = M.thin(f["z"]), -np.log(M.thin(f["p"]))
    edges = E.edges()
    out, strong = (np.full((len(edges) - 1, *z.shape[1:]), -np.inf, np.float32) for _ in range(2))
    for fl in FLS:
        h = M.across(z, lp, -np.log(pressure(30.48 * fl)))
        away = np.abs(z[1:-1] - h)
        on = (away <= H.REACH) | (away == away.min(axis=0))
        v = np.where(on[..., None], top, -np.inf).max(axis=0)
        at = np.take_along_axis(flux, away.argmin(axis=0)[None], 0)[0]
        band = np.minimum(h // H.BAND, H.BANDS - 1).astype(int)
        k = int(np.searchsorted(edges, fl, side="right")) - 1
        for b in np.unique(band):
            m = band == b
            out[k][m] = np.maximum(out[k][m], E.total(v[m], blend["fine"][:, b], half))
            strong[k][m] = np.maximum(strong[k][m], E.rarity(np.interp(at[m], blend["flux"][b], E.QUANTILES, left=0.0)))
    return out, strong


def wave(us, strong, blend):
    """The total of the mountain wave fit from the blend's and the rarity of the waves' strength."""
    mean, sd, w = (blend[f"wave_{n}"] for n in ("mean", "sd", "weights"))
    return w[0] + w[1] * (us - mean[0]) / sd[0] + w[2] * (strong - mean[1]) / sd[1]


def cells(area):
    """The HRRR's thinned cell nearest each place of the map, and whether its boxes lie wholly inside."""
    lat, lon = np.meshgrid(area.lat, area.lon, indexing="ij")
    j, i = H.cell(lat, lon, area.grid)
    j, i = (np.clip(np.round(a / M.THIN).astype(int), 0, -(-n // M.THIN) - 1) for a, n in ((j, area.grid.ny), (i, area.grid.nx)))  # fmt: skip
    return j, i, H.inside(lat, lon, area.grid)


@lru_cache(maxsize=2)
def coarse(valid, area, ahead=E.AHEAD):
    """The IFS's part of the blend's total and the total of its own blend over the grid (layer, lat, lon), at one of its
    hours, and whether they are from the run standing in."""
    blend, own = held(area), E.held()
    _, lat, lon, lead, v = E.air(valid, blend, ahead, (C.SOUTH, max(C.NORTH, area.north + 2)))
    at = np.meshgrid(
        (area.lat - lat[0]) / (lat[1] - lat[0]), (area.lon - lon[0]) % 360 / (lon[1] - lon[0]), indexing="ij"
    )

    def spread(tables, part):
        return np.stack(
            [map_coordinates(E.total(a, tables[:, k], part), at, order=1, mode="grid-wrap") for k, a in enumerate(v)]
        )

    ours = spread(blend["table"], halves(blend)[0])
    return ours, spread(own["table"], (own["mean"], own["sd"], own["weights"])), E.early(valid, lead, ahead)


def around(valid):
    """The IFS's hours an hour is made from."""
    before = valid - valid % C.STEP
    return [before, before + C.STEP] if valid % C.STEP else [before]


def between(valid, area, ahead=E.AHEAD):
    """coarse() at any hour, in proportion between the IFS's hours round it: with a lead of its own, both from its run."""
    late = valid % C.STEP / C.STEP
    ends = around(valid)[0], around(valid)[-1]
    (a, b, first), (c, d, then) = (
        coarse(t, area, ahead if ahead == E.AHEAD else ahead + (t - valid) // 3600) for t in ends
    )
    return (1 - late) * a + late * c, (1 - late) * b + late * d, first or then


def both(valid, blend, area, ahead=E.AHEAD):
    """{us, wave: the blends' totals over the grid (layer, lat, lon), ifs: that of the IFS's own blend}, not a number
    outside the area, for the waves out of the high ranges' reach; where the HRRR has waves (layer, lat, lon); and whether
    the IFS's run stands in."""
    ours, ifs, early = between(valid, area, ahead)
    j, i, inside = cells(area)
    with ThreadPoolExecutor(12) as pool:
        f = read(valid, pool, area, ahead)
    with ThreadPoolExecutor(2) as pool:
        part, strong = fine_part(f, halves(blend)[1], blend, pool)
    us = ours + part[:, j, i]
    strong = strong[:, j, i]
    high = reached(f["zs"], j * M.THIN, i * M.THIN, *(M.thin(a)[j, i] for a in f["aloft"]))
    high = joined(high, area)
    got = dict(us=us, wave=wave(us, strong, blend), ifs=ifs)
    got = {n: np.where(inside & high if n == "wave" else inside, a, np.nan) for n, a in got.items()}
    return got, strong >= E.rarity(1 - WAVES), early


def sample(out, part, area):
    """The blends at random places of this part's hours -> OUT/sample<part>.npz (blend, layer, place, hour)."""
    blend = held(area)
    pick = np.random.default_rng(3).choice(WINTERS, MANY, replace=False)[part[0] :: part[1]]
    got = []
    for valid in map(int, pick):
        try:
            totals, _, _ = both(valid, blend, area)
        except (RuntimeError, AssertionError, OSError) as err:
            print(f"  {valid}: {err}", flush=True)
            continue
        chance = (cells(area)[2] * np.cos(np.deg2rad(area.lat))[:, None]).ravel()
        q = np.random.default_rng(valid).choice(chance.size, E.PLACES, p=chance / chance.sum())
        got.append(np.stack([a.reshape(len(a), -1)[:, q] for a in totals.values()]))
        print(f"{valid} read", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"sample{part[0]}.npz", got=np.stack(got, axis=-1).astype(np.float32))


def sky(out, area):
    blend = held(area)
    got = np.concatenate([np.load(f)["got"] for f in sorted(out.glob("**/sample*.npz"))], axis=-1)
    print(f"{got.shape[-1]} of {MANY} hours")
    if got.shape[-1] < 0.8 * MANY:
        raise SystemExit("too few hours")
    for n, a in zip(("sky_us", "sky_wave", "sky_ifs"), got):
        blend[n] = np.nanquantile(a.reshape(len(a), -1), E.QUANTILES, axis=1).T
    E.written(blend, E.HERE / area.file)
    for n, a in zip(MAPS, got):
        each = [np.mean([np.interp(v[:, h][np.isfinite(v[:, h])], s, E.QUANTILES) >= 1 - E.FLAG for v, s in zip(a, blend[f"sky_{n}"])]) for h in range(a.shape[-1])]  # fmt: skip
        print(f"{n}, share flagged by hour, 5th and 95th of 100:", np.percentile(each, [5, 95]).round(3))


def share(picture, area):
    """A picture's share of the sky as rough (layer, lat, lon), 1 outside the area, and the area."""
    a = picture.reshape(-1, area.lat.size, area.lon.size)
    return 10 ** (-a / E.STEPS), a[0] > 0


def hour(out, valid, blend, area, ahead=E.AHEAD):
    from PIL import Image, PngImagePlugin

    totals, waves, early = both(valid, blend, area, ahead)
    note = PngImagePlugin.PngInfo()
    if early:
        note.add_text("early", "1")
    for n in MAPS:
        inside = np.isfinite(totals[n][0])
        got = np.stack([1 - np.interp(a, s, E.QUANTILES, left=0.0) for a, s in zip(totals[n], blend[f"sky_{n}"])])
        picture = np.clip(-np.log10(np.maximum(got, 1e-4)) * E.STEPS, 1, 255)
        if n == "wave":
            picture = np.where(waves, np.maximum(picture, 2), 1)
        picture = np.where(inside, picture, 0)
        f = out / n / f"{R.hour_of(valid)}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate(picture).round().astype(np.uint8)).save(f, optimize=True, pnginfo=note)
        print(f"{f.stem} {n}: {np.mean(got[:, inside] <= E.FLAG):.3f} of the sky flagged", flush=True)


def stormy(updraft, top):
    """Whether the middle of every layer is in a storm's reach -> (layer, y, x) on the thinned grid, from the strongest
    updraft (m/s) and the echo top (m) of the HRRR's cells."""
    step = H.DX * M.THIN / 1000
    q = np.arange(-(AROUND // step), AROUND // step + 1) * step
    disc = np.hypot(q[:, None], q) <= AROUND
    up, top = (maximum_filter(M.thin(maximum_filter(a, M.THIN)), footprint=disc) for a in (updraft, top))
    middle = np.array([30.48 * (a + b) / 2 for a, b in pairwise(E.edges())])
    return (up >= UPDRAFT) & (middle[:, None, None] < top + OVER)


def storms(file, valid, lead, area):
    """The picture of the storms' reach: the layers one under another, 255 in it."""
    from PIL import Image

    url, _, parts = H.listed(valid, lead, area.grid)
    spans = dict(parts)
    got = stormy(*(H.decode(C.get(url, spans[n, None]), area.grid) for n in ("updraft", "etop")))
    j, i, inside = cells(area)
    file.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(255 * (got[:, j, i] & inside)).astype(np.uint8)).save(file, optimize=True)


def newest():
    """The time of the newest 00 or 12 UTC run whose last hour both models have."""
    now = dt.datetime.now(dt.UTC).timestamp()
    for run in range(int(now // 43200) * 43200, int(now) - 3 * 86400, -43200):
        try:
            C.ifs(dt.datetime.fromtimestamp(run, dt.UTC), LEADS[-1], "0p25")
            H.listed(run + 3600 * LEADS[-1], LEADS[-1])
        except RuntimeError:
            continue
        return run
    raise SystemExit("no run of both models")


def ahead(out, blend, own):
    """The newest run's maps of the next two days in OUT/ahead/<run>/, but for hours gone by: the two models' as hours()
    makes them and, at the IFS's own hours, its in world/; the storms' reach in storm/ and storm_world/ (128, and 255 where
    the CAPE is large), what is missing of them; and OUT/ahead.json {run, hours: [[hour, lead]], levels, steps, area of the
    first, lat and lon of the second}. The run before stays, for a page that is open."""
    from PIL import Image

    run = newest()
    tag, made = R.hour_of(run), []
    folder = out / "ahead" / tag
    for lead in LEADS:
        valid = run + 3600 * lead
        if valid < dt.datetime.now(dt.UTC).timestamp() - 1800:
            continue
        name = f"{R.hour_of(valid)}.png"
        try:
            if not all((folder / n / name).exists() for n in MAPS):
                hour(folder, valid, blend, US, lead)
            if not (folder / "storm" / name).exists():
                storms(folder / "storm" / name, valid, lead, US)
            if valid % C.STEP == 0 and not all((folder / n / name).exists() for n in ("world", "storm_world")):
                f, _, _, _, v = E.air(valid, own, lead, E.WORLD, storms=True)
                for n in ("world", "storm_world"):
                    (folder / n).mkdir(exist_ok=True)
                reach = np.array([0, 128, 255], np.uint8)[np.concatenate(E.stormy(f)[:, ::-1])]
                Image.fromarray(reach).save(folder / "storm_world" / name, optimize=True)
                E.painted(np.stack([E.share_of_sky(a, k, own) for k, a in enumerate(v)])).save(folder / "world" / name, optimize=True)  # fmt: skip
        except (RuntimeError, AssertionError, OSError) as err:
            print(f"::warning::turbulence {lead} h ahead: {err}", flush=True)
            continue
        made.append([R.hour_of(valid), lead])
    if not made:
        raise SystemExit("no hour made")
    body = dict(
        run=tag, hours=made, levels=[list(q) for q in pairwise(E.edges())], steps=E.STEPS,
        lat=[90.0, -0.25], lon=[0.0, 0.25],
        area=dict(lat=[US.north, -0.1], lon=[US.west, 0.1]),
    )  # fmt: skip
    (out / "ahead.json").write_text(json.dumps(body, separators=(",", ":")))
    for old in sorted((out / "ahead").iterdir())[:-2]:
        shutil.rmtree(old)


def wanted(out, valid):
    """Whether an hour's maps are to be made: not held, or held from a run standing in for one now out."""
    from PIL import Image

    files = [out / n / f"{R.hour_of(valid)}.png" for n in MAPS]
    if not all(f.exists() for f in files):
        return True
    with Image.open(files[0]) as picture:
        return "early" in picture.info and all(E.is_out(t) for t in around(valid))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fit", "carry", "sample", "sky", "hours", "ahead"))
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--ifs", type=Path)
    ap.add_argument("--hrrr", type=Path)
    ap.add_argument("--ground", type=Path)
    ap.add_argument("--winds", type=Path)
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--area", choices=tuple(AREAS), default="us")
    ap.add_argument("--at", nargs="+", help="hours: these (YYYYMMDDHH, UTC), whatever is there")
    a = ap.parse_args()
    area = AREAS[a.area]
    if a.what == "fit":
        fit(a.ifs, a.hrrr, a.ground, a.winds)
        return 0
    if a.what == "carry":
        carry(a.hrrr, area)
        return 0
    if a.what == "sample":
        sample(a.out, a.part, area)
        return 0
    if a.what == "sky":
        sky(a.out, area)
        return 0
    if a.what == "ahead":
        ahead(a.out, held(US), E.held())
        return 0
    if a.at:
        for t in a.at:
            hour(a.out, int(dt.datetime.strptime(t, "%Y%m%d%H").replace(tzinfo=dt.UTC).timestamp()), held(area), area)
        return 0
    last = int(dt.datetime.now(dt.UTC).timestamp() + 1800) // 3600 * 3600
    for valid in range(last, last - 3600 * R.KEEP_H, -3600):
        if wanted(a.out, valid):
            try:
                hour(a.out, valid, held(US), US)
            except (RuntimeError, AssertionError, OSError) as err:
                print(f"::warning::two-model turbulence, {valid}: {err}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
