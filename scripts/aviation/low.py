#!/usr/bin/env python3
"""Ceilings, visibility and low-level wind shear from the 3 km models, on the maps of hybrid.py.

FLIGHT CATEGORY, the FAA's, from a model's cloud ceiling above its own ground and its visibility at the ground: low IFR
under 500 ft or 1 statute mile, IFR under 1,000 ft or 3 miles, marginal VFR up to 3,000 ft or 5 miles, VFR above both.
The worse of the two counts.

WIND SHEAR: the largest vector difference between the wind 10 m above ground and the wind at any height up to TOP above
ground, the wind at TOP itself among them. The HRRRs give the heights of their own levels; the RRFS is read on pressure
levels, and those under its ground count for nothing.

THE MODELS. The 3 km ones where they reach, every cell of them, on a map STEP degrees apart. Beyond them the RRFS's
grid of North America, 13 km apart: a rotated one, whose winds are along its own axes, which the size of a difference
of winds does not mind. Of the whole of North America at 3 km the RRFS gives a few fields at the ground every third
hour (FINE): its visibility is taken there in place of the 13 km grid's; its ceiling is not, for want of its ground.

A picture of the categories holds 1 to 4, VFR to low IFR, and 0 where no model reaches; one of the shear its knots, at
least 1 where a model reaches.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import expected  # noqa: F401, first: it puts scripts/turbulence on the path
import cases as C  # isort: skip
import hrrr_cases as H
import numpy as np
import reports as R
import rrfs_cases as Q

MAPS = ("cat_north", "llws_north")
FOOT, MILE, KNOT = 0.3048, 1609.344, 0.514444  # m, m, m/s
CEILINGS = FOOT * np.array([3000.0, 1000.0, 500.0])  # marginal VFR up to the first; IFR and low IFR under the others
SIGHTS = MILE * np.array([5.0, 3.0, 1.0])
MAST, TOP = 10.0, 2000 * FOOT  # m above ground: the surface wind's height, and the layer's top
NONE = 2e4  # m: a ceiling from here up, or none above the sea, is no ceiling; the models give theirs above the sea
ABSENT = 9000.0  # m: ground this high is a cell the model's grid has but its forecast does not
LEVELS = 12  # the HRRR's own, from the ground: to well over TOP
PRESSURES = np.arange(1000, 475, -25)  # hPa, the RRFS's: to over TOP above its highest ground
SURFACE = {
    ("VIS", "surface"): "sight",
    ("HGT", "cloud ceiling"): "ceiling",
    ("HGT", "surface"): "zs",
    ("UGRD", "10 m above ground"): "u10",
    ("VGRD", "10 m above ground"): "v10",
}
WIND = dict(UGRD="u", VGRD="v", HGT="z")
STEP = 0.04  # degrees
FINE = H.Grid(4680, 2830, 6.5, -151.5, 90, -112.0, 60.0, dx=3000.0)


@dataclass(frozen=True)
class Rotated:
    """A grid of even steps of latitude and longitude about another pole: its size, its first cell and its step
    (degrees, on the turned globe), the true place of its south pole, the span of the map made from it, and how many
    cells of its edge are left out."""

    nx: int
    ny: int
    lat: float
    lon: float
    step: float
    pole: tuple
    span: tuple
    edge: int = 3

    def cell(self, lat, lon):
        """The row and column (fractions) of a place."""
        tilt, a, b = np.radians(90 + self.pole[0]), np.radians(lat), np.radians(lon - self.pole[1])
        x, y, z = np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)
        turned = np.cos(tilt) * x + np.sin(tilt) * z
        up, along = np.arcsin(np.cos(tilt) * z - np.sin(tilt) * x), np.arctan2(y, turned)
        return (np.degrees(up) - self.lat) / self.step, (np.degrees(along) - self.lon) / self.step


def wide(span):
    """The RRFS's grid of North America for a map."""
    return Rotated(1127, 683, -36.9303, -61.0, 0.1083, (-35.0, 247.0), span)


def places(span):
    """The latitudes and longitudes of the low sky's map (north, south, west, east)."""
    north, south, west, east = span
    return (
        np.linspace(north, south, round((north - south) / STEP) + 1),
        np.linspace(west, east, round((east - west) / STEP) + 1),
    )


@lru_cache(maxsize=8)
def spots(grid, span, edge):
    """The grid's cell nearest each place of the map, and whether that is more than `edge` cells inside the grid."""
    lat, lon = np.meshgrid(*places(span), indexing="ij")
    j, i = grid.cell(lat, lon) if isinstance(grid, Rotated) else H.cell(lat, lon, grid)
    inside = (j > edge) & (j < grid.ny - 1 - edge) & (i > edge) & (i < grid.nx - 1 - edge)
    return *(np.clip(np.round(a), 0, n - 1).astype(np.int32) for a, n in ((j, grid.ny), (i, grid.nx))), inside


def cells(area):
    """spots() of a model's area."""
    return spots(area if isinstance(area, Rotated) else area.grid, area.span, area.edge)


def category(ceiling, sight):
    """1 to 4, VFR to low IFR, from the ceiling above ground (m; infinite where none) and the visibility (m)."""
    by = [1 + (a <= cuts[0]) + (a < cuts[1]) + (a < cuts[2]) for a, cuts in ((ceiling, CEILINGS), (sight, SIGHTS))]
    return np.maximum(*by).astype(np.uint8)


def above(ceiling, zs):
    """A model's ceiling above its ground (m) from the one above the sea: infinite where there is none, and no number
    where the model has nothing."""
    ceiling = np.where((ceiling >= NONE) | (ceiling <= 0), np.inf, np.maximum(ceiling - zs, 0))
    return np.where(zs < ABSENT, ceiling, np.nan)


def shear(u, v, h, u10, v10):
    """The largest vector difference (m/s) between the wind MAST above ground and the wind up to TOP above it, from the
    winds of levels (level, y, x), lowest first, at the heights h above ground (m)."""
    under = h <= MAST
    u, v = (np.concatenate([b[None], np.where(under, b, a)]) for a, b in ((u, u10), (v, v10)))
    h = np.concatenate([np.full_like(h[:1], MAST), np.where(under, MAST, h)])
    over = h > TOP
    k = np.where(over.any(axis=0), over.argmax(axis=0), h.shape[0] - 1)[None]
    low = k - 1
    lift = np.take_along_axis(h, k, 0) - np.take_along_axis(h, low, 0)
    w = np.clip((TOP - np.take_along_axis(h, low, 0)) / np.maximum(lift, 1e-3), 0, 1)
    top = [
        np.take_along_axis(a, low, 0) + w * (np.take_along_axis(a, k, 0) - np.take_along_axis(a, low, 0))
        for a in (u, v)
    ]
    within = np.where(over, 0.0, np.hypot(u - u10, v - v10)).max(axis=0)
    return np.maximum(within, np.hypot(top[0][0] - u10, top[1][0] - v10))


def spans(url, levels, ground=SURFACE, aloft=WIND):
    """{(field, level or None): (file, bytes)} of what is read from a file: the fields `ground` and, on the levels
    that `levels` numbers by their text, the fields `aloft`."""
    text = C.get(url + ".idx")
    if text is None:
        raise RuntimeError(f"no {url}")
    lines = [x.split(":") for x in text.decode().splitlines()]
    out = {}
    for x, end in zip(lines, [int(x[1]) - 1 for x in lines[1:]] + [""]):
        if (x[3], x[4]) in ground:
            out.setdefault((ground[x[3], x[4]], None), (url, (int(x[1]), end)))
        elif x[3] in aloft and x[4] in levels:
            out.setdefault((aloft[x[3]], levels[x[4]]), (url, (int(x[1]), end)))
    return out


def wanted(valid, lead, area, rrfs, hybrid=LEVELS, pressures=PRESSURES, ground=SURFACE, aloft=WIND):
    """What is read of a model's hour, as spans() gives it, and how many of its levels: the fields `ground` and, on
    the HRRR's first `hybrid` levels or the RRFS's `pressures`, the fields `aloft`."""
    if rrfs:
        levels = {f"{p} mb": k for k, p in enumerate(pressures)}
        urls = Q.files(valid, lead, "na" if isinstance(area, Rotated) else "ak")
        found = {}
        for url in urls:
            found = (
                spans(url.replace(".3km.", ".13km.") if isinstance(area, Rotated) else url, levels, ground, aloft)
                | found
            )
    else:
        run, ahead = C.forecast(valid, lead)
        levels = {f"{k + 1} hybrid level": k for k in range(hybrid)}
        found = spans(f"{H.HRRR}/hrrr.{run:%Y%m%d}/{area.grid.file.format(run=run, lead=ahead)}", levels, ground, aloft)
    if len(found) != len(aloft) * len(levels) + len(ground):
        raise RuntimeError(f"{len(found)} of the fields, {R.hour_of(valid)}")
    return found, len(levels)


def read(valid, lead, area, pool, rrfs=False):
    """A model's hour on its grid: the ceiling above ground (m; infinite where none, and no number where the model has
    nothing), the visibility (m) and the shear (m/s)."""
    found, n = wanted(valid, lead, area, rrfs)
    grid = area if isinstance(area, Rotated) else area.grid
    got = dict(pool.map(lambda q: (q[0], H.decode(C.get(*q[1]), grid)), found.items()))
    zs = got["zs", None]
    u, v, z = (np.stack([got[name, k] for k in range(n)]) for name in "uvz")
    return (
        above(got["ceiling", None], zs),
        got["sight", None],
        shear(u, v, z - zs, got["u10", None], got["v10", None]),
    )


def finer(valid, lead, span):
    """The visibility (m) of the RRFS's 3 km grid of North America on the map, and where that grid reaches; none at an
    hour it does not give."""
    url = Q.files(valid, lead, "na")[1].replace(".2dfld.", ".2dfld_awipsubset.")
    try:
        sight = H.decode(C.get(*spans(url, {})["sight", None]), FINE)
    except (RuntimeError, AssertionError, OSError, KeyError):
        return None
    j, i, inside = spots(FINE, span, H.HALF)
    return sight[j, i], inside


def pictures(valid, lead, areas, pool):
    """The two pictures of an hour on the areas' map, from [(title, area, whether the RRFS)], the first of them that
    reaches a place; the hour needs the first."""
    kind, knots = None, None
    for title, area, rrfs in areas:
        j, i, inside = cells(area)
        if kind is None:
            kind, knots = np.zeros(inside.shape, np.uint8), np.zeros(inside.shape, np.uint8)
        try:
            ceiling, sight, wind = (a[j, i] for a in read(valid, lead, area, pool, rrfs))
        except (RuntimeError, AssertionError, OSError) as err:
            if area is areas[0][1]:
                raise
            print(f"::warning::low sky, {R.hour_of(valid)}, without the {title}: {err}", flush=True)
            continue
        fine = finer(valid, lead, area.span) if isinstance(area, Rotated) else None
        if fine:
            sight = np.where(fine[1], fine[0], sight)
        new = inside & (kind == 0) & ~np.isnan(ceiling)
        kind = np.where(new, category(ceiling, sight), kind)
        knots = np.where(new, np.clip(np.round(wind / KNOT), 1, 255), knots).astype(np.uint8)
        at = f"{title}{', its visibility at 3 km' if fine else ''}"
        print(
            f"low sky, {at}: {new.mean():.3f} of the map, {np.mean(kind[new] >= 3):.3f} of that IFR or lower",
            flush=True,
        )
    return kind, knots
