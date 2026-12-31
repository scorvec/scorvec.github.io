"""The drag of the newest forecasts, the IFS beside Canada's GDPS, day by day to day 10 (aam.html#drag).

  waves     the westerly momentum that motions with east-west wavelengths under 1,000 km carry up through 500 hPa,
            -u'w'/g with w the pressure velocity, resolved_models.py's: near mountains, the drag of the gravity waves a
            model resolves. Elsewhere it is the waves of storms and fronts, and
            the fronts themselves, which the figures leave out (drag_figs.py). Point by point it swings with every crest; the maps
            are drawn from Gaussian means of it (around), which keep each latitude's sum
  mountain  the mountain torque's push, the pressure gradient through the depth of the terrain (build_torque_map_clim.py's
            column_torque)
  friction  the turbulent surface stress, turbulent orographic form drag included: the IFS's own. The GDPS publishes none
  form      that form drag alone, worked out from the IFS's winds at its full strength (tofd.py)
All are the eastward force on the air, N per m2, means of a forecast day (6, 12, 18 and 24 hours into it; friction from the
accumulated stress), on half-degree cells. The drag schemes' part (gravity waves and blocked air of the hills under the
grid) is published by neither centre.

The GDPS's published terrain is not the one its surface pressure stands on: together they give a false torque of about
-17 Hadley. The height at which the forecast's own column has the published surface pressure is the terrain it stands
on (fitted), and is used in its place.

The IFS control at 0.1 degrees from the Google Cloud mirror; the GDPS at 0.15 degrees from ECCC's HPFX server.

    python drag_live.py cycle                                        # the newest run both have to day 10
    python drag_live.py build --date 20261231 --time 00 --out drag.npz
    python drag_live.py check --dates 20261220 20261228             # does one run's fitted terrain serve another?
    python drag_live.py leftover --dates 20261220 20261228 --out leftover.json   # what the global budgets leave over
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests as web
from drag_parts import G0, RD, near_mountains
from resolved_drag import A
from resolved_models import GDPS, GDPS_COLUMN, METRES, fields, rebuilt
from tofd import SOURCE, WANTED, FormDrag
from scipy import fft
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ecmwf"), str(ROOT / "mjo" / "src")]
import cycles
from aam import LEVELS, aam_of, mass_of
from build_torque_map_clim import column_torque

MODELS = {"ifs": "ifs-0p1", "gdps": "gdps"}
DAYS = range(1, 11)
PARTS = (6, 12, 18, 24)  # hours into a day
LEVEL = 500  # hPa
LONGEST = 1000.0  # km: the wavelengths counted as waves
SCALE = 187.0  # km: the maps' Gaussian, which leaves 6% of the swings of LONGEST's crests
REFERENCE = 2.0  # degrees: column_torque's Gaussian on the sea-level pressure
CELL = 0.5  # degrees
LAT = np.arange(90 - CELL / 2, -90, -CELL)
LON = np.arange(CELL / 2, 360, CELL)
COS = np.cos(np.deg2rad(LAT))
FITTED_AT = (24, 120, 216)  # hours of the forecast the GDPS's terrain is fitted at
WEIGHED_AT = (0, 24, 72, 120, 216, 240)  # hours at which the leftover weighs the angular momentum
SPANS = ((0, 24), (24, 120), (120, 240))  # hours: its maps of the mountain torque are means over these
BLOCK = 5  # cells: its maps and winds are on blocks of 2.5 degrees


def overlap(edges: np.ndarray, half: float, cells: np.ndarray, turn: float | None = None) -> np.ndarray:
    """(cell, point): the share of each cell that belongs to each point of a regular grid, a point reaching half a step
    either way. ``turn`` closes the circle."""
    out = np.zeros((len(cells), len(edges)))
    for shift in (0,) if turn is None else (-turn, 0, turn):
        low = np.maximum(cells[:, None] - CELL / 2, edges[None] + shift - half)
        high = np.minimum(cells[:, None] + CELL / 2, edges[None] + shift + half)
        out += np.clip(high - low, 0, None)
    return out / out.sum(1, keepdims=True)


class Cells:
    """A model's grid, pole to pole, and its means over the common half-degree cells."""

    def __init__(self, h: np.ndarray):
        rows, n = h.shape
        self.h, self.step = h.astype(float), np.deg2rad(360 / n)
        self.lat = np.linspace(90, -90, rows)
        self.down = overlap(self.lat, 90 / (rows - 1), LAT)
        self.across = overlap(np.arange(n) * 360 / n, 180 / n, LON, 360.0)
        around_earth = 2 * np.pi * A / 1e3 * np.clip(np.cos(np.deg2rad(self.lat)), 0, None)
        self.short = around_earth[:, None] < LONGEST * np.arange(n // 2 + 1)
        self.reference = REFERENCE / (360 / n)

    def mean(self, x: np.ndarray) -> np.ndarray:
        return self.down @ x @ self.across.T

    def mountain(self, sp: np.ndarray, msl: np.ndarray) -> np.ndarray:
        """The push of the terrain on the air, N per m2 eastward."""
        x = column_torque(self.h, sp.astype(float), msl.astype(float), self.step, self.reference)
        return self.mean(x) / (A * COS[:, None])

    def waves(self, u: np.ndarray, w: np.ndarray, sp: np.ndarray) -> np.ndarray:
        """The upward flux of westerly momentum by the short waves. Under the ground nothing moves."""
        air = sp > LEVEL * 100
        u, w = (
            fft.irfft(np.where(self.short, fft.rfft(x, axis=-1), 0), n=x.shape[1], axis=-1)
            for x in (u, np.where(air, w, 0))
        )
        return self.mean(np.where(air, -u * w, 0).astype(float)) / G0


wavenumber = np.arange(len(LON) // 2 + 1)
ALONG = np.exp(-0.5 * (wavenumber * SCALE / (A / 1e3 * COS[:, None])) ** 2)
ACROSS = SCALE / (np.pi * A / 1e3 / len(LAT))  # cells


def around(x: np.ndarray) -> np.ndarray:
    """The Gaussian mean about every cell, as wide in kilometres at every latitude."""
    along = fft.irfft(fft.rfft(x, axis=-1) * ALONG, n=len(LON), axis=-1)
    return gaussian_filter1d(along, ACROSS, axis=0, mode="nearest")


def mountains() -> np.ndarray:
    """The share of each cell that is near mountains (drag_parts.py's mask, on ERA5's grid)."""
    mask = near_mountains().astype(float)
    return Cells(np.zeros_like(mask)).mean(mask)


def torque(x: np.ndarray) -> np.ndarray:
    """A force per area on the cells as the torque of each half degree of latitude, Hadley per degree."""
    return x.sum(-1) * A**3 * COS**2 * np.deg2rad(CELL) * np.deg2rad(1) / 1e18


def fitted(sp: np.ndarray, heights: np.ndarray, warmth: np.ndarray, levels: tuple) -> np.ndarray:
    """The height at which the column of the levels (from the ground up) has the pressure sp: rebuilt's inverse."""
    p = np.array(levels) * 100.0
    above = np.minimum(np.argmax(p[:, None, None] <= sp, axis=0), len(levels) - 2)[None]
    z, up = (np.take_along_axis(heights, above + i, 0)[0] for i in (0, 1))
    t, over = (np.take_along_axis(warmth, above + i, 0)[0] for i in (0, 1))
    c = RD / G0 * np.log(sp / p[above[0]])
    return z - c * t / (1 + c * (t - over) / (z - up) / 2)


def column(date: str, hh: str, step: int, source: str, levels: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A Canadian model's surface pressure, heights and temperatures of its lowest levels at one step."""
    f = fields(date, source, step, [("sp", None), *((p, n) for p in ("gh", "t") for n in levels)], hh)
    return f["sp", None], *(np.stack([f[p, n] for n in levels]) for p in ("gh", "t"))


def under(date: str, hh: str, source: str, levels: tuple) -> np.ndarray:
    """The terrain that a Canadian model's own surface pressure stands on."""
    return np.mean([fitted(*column(date, hh, step, source, levels), levels) for step in FITTED_AT], axis=0)


def terrain(date: str, hh: str, source: str) -> np.ndarray:
    """The height of the ground under a source's surface pressure (resolved_models.py's names)."""
    if source == "gdps":
        return under(date, hh, source, GDPS_COLUMN)
    return fields(date, source, 0, [("z", None)], hh)["z", None] / (1 if source in METRES else G0)


def each(pool: ThreadPoolExecutor, date: str, hh: str, source: str, steps: list, names: list) -> Iterator[dict]:
    """The fields of the steps in turn, a few steps held at a time."""
    for i in range(0, len(steps), 6):
        yield from pool.map(lambda s: fields(date, source, s, names, hh), steps[i : i + 6])


def forecast(date: str, hh: str, model: str) -> dict:
    """{term: (day, latitude, longitude)}"""
    grid = Cells(terrain(date, hh, MODELS[model]))
    names = [("sp", None), ("msl", None), ("u", LEVEL), ("w", LEVEL)]
    steps = [24 * (d - 1) + h for d in DAYS for h in PARTS]
    out = {"waves": [], "mountain": []}
    with ThreadPoolExecutor(3) as pool:
        for f in each(pool, date, hh, MODELS[model], steps, names):  # the sums stay on this thread
            sp, msl, u, w = (f[k] for k in names)
            out["waves"].append(grid.waves(u, w, sp))
            out["mountain"].append(grid.mountain(sp, msl))
        if model == "ifs":
            scheme = FormDrag()
            coarser = Cells(scheme.where)
            out["form"] = [coarser.mean(scheme.push(f)) for f in each(pool, date, hh, SOURCE, steps, WANTED)]
        out = {k: np.reshape(v, (len(DAYS), len(PARTS), *v[0].shape)).mean(1) for k, v in out.items()}
        if model == "ifs":
            ends = [24 * d for d in DAYS]
            total = [
                f["ewss", None] for f in pool.map(lambda s: fields(date, "ifs-0p1", s, [("ewss", None)], hh), ends)
            ]
            by_day = np.diff([np.zeros_like(total[0]), *total], axis=0)
            out["friction"] = np.stack([-grid.mean(x) / 86400 for x in by_day])
    return out


def build(a: argparse.Namespace) -> None:
    t0, got = time.time(), {}
    for model in MODELS:
        for term, x in forecast(a.date, a.time, model).items():
            assert np.isfinite(x).all(), f"{model} {term}: missing values"
            got[f"{model}_{term}"] = x.astype(np.float32)
            print(f"{model} {term}: " + " ".join(f"{torque(d).sum() * CELL:+.1f}" for d in x), flush=True)
        print(f"{model}, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(a.out, init=f"{a.date}T{a.time}", lat=LAT, lon=LON, near=mountains().astype(np.float32), **got)


def cycle(a: argparse.Namespace) -> None:
    """The newest 00 or 12 UTC run that both servers have to day 10."""
    now = pd.Timestamp.now("UTC").floor("12h")
    for t in (now - pd.Timedelta(hours=12 * k) for k in range(4)):
        date, hh = f"{t:%Y%m%d}", f"{t:%H}"
        ready, why = cycles.is_ready(date, hh, cycles.IFS_CONTROL_0P1)
        last = GDPS.format(date=date, hh=hh, step=24 * DAYS[-1], name=f"WindU_IsbL-{LEVEL:04d}")
        if ready and not web.head(last, timeout=60).ok:
            ready, why = False, "the GDPS is not at day 10"
        if ready:
            print(date, hh)
            return
        print(f"{date} {hh}: {why}", file=sys.stderr)
    raise SystemExit("no run of the last two days is complete on both servers")


def check(a: argparse.Namespace) -> None:
    """The terrain fitted to each run: how much it moves from run to run, and the mountain torque it gives with the
    published pressure of another day, beside the published terrain's and that of the rebuilt pressure."""
    fits = {}
    for date in a.dates:
        sp, *levels = column(date, "00", 24, "gdps", GDPS_COLUMN)
        fits[date] = fitted(sp, *levels, GDPS_COLUMN)
    mean = np.mean(list(fits.values()), axis=0)
    h = fields(a.dates[0], "gdps", 0, [("z", None)])["z", None]
    grid, near = Cells(h), mountains() > 0.5
    own = grid.mean(mean - h)
    print(f"fitted less published terrain near mountains: {own[near].mean():+.1f} m, sd {own[near].std():.1f}")
    for date, x in fits.items():
        off = x - mean
        rough = grid.mean(off**2) ** 0.5
        print(f"  {date}: from the mean of all runs, rms {np.sqrt((rough[near] ** 2).mean()):.2f} m near mountains")
    for i, date in enumerate(a.dates):
        sp, *levels = column(date, "00", 120, "gdps", GDPS_COLUMN)
        other = fits[a.dates[i - 1]]
        ways = {
            "published terrain": (h, sp),
            "rebuilt pressure": (h, rebuilt(h, *levels, GDPS_COLUMN)),
            "fitted to this run": (fits[date], sp),
            "fitted to another": (other, sp),
            "fitted to all": (mean, sp),
        }
        for name, (ground, p) in ways.items():
            x = torque(Cells(ground).mountain(p, sp * 0 + 101325)) * CELL
            belts = [x[(high > LAT) & (low < LAT)].sum() for low, high in ((-90, 90), (30, 60), (-60, -30))]
            print(f"{date} +120 h {name:20s}" + " ".join(f"{v:+7.1f}" for v in belts), flush=True)


def leftover(a: argparse.Namespace) -> None:
    """The global budget of each model's own forecasts: its angular momentum at WEIGHED_AT and its mountain torque every
    six hours. The change less the torque is friction, the drag schemes and the numerics together; the IFS's friction is
    kept beside it, and so are where the torque acts (Hadley in each block, over SPANS) and the zonal-mean wind by level
    (from the top down) and block of latitude. "air" is the mass term of the global mean pressure alone: a model that gains or loses air gains or
    loses that much without any torque."""
    ground = {m: terrain(a.dates[0], "00", source) for m, source in MODELS.items()}
    wind = [("sp", None), *(("u", n) for n in LEVELS)]
    runs = []

    def budget(date: str, model: str) -> dict:
        grid = Cells(ground[model])
        rows, n = grid.h.shape
        lon = np.arange(n) * 360 / n
        area = np.clip(np.cos(np.deg2rad(grid.lat)), 0, None)
        out = {"date": date, "model": model, "wind": [], "mass": [], "air": [], "pressure": [], "mountain": [], "u": []}
        maps = []
        with ThreadPoolExecutor(3) as pool:
            for sp in pool.map(lambda s: fields(date, MODELS[model], s, [("sp", None)])["sp", None], range(0, 241, 6)):
                push = grid.mountain(sp, np.full_like(sp, 101325))
                out["mountain"].append(torque(push).sum() * CELL)
                each = push * A**3 * COS[:, None] ** 2 * np.deg2rad(CELL) ** 2 / 1e18
                maps.append(each.reshape(len(LAT) // BLOCK, BLOCK, len(LON) // BLOCK, BLOCK).sum((1, 3)))
        for start, end in SPANS:  # the trapezoid of the six-hourly maps
            part = np.array(maps[start // 6 : end // 6 + 1])
            out.setdefault("map", []).append(((part[1:] + part[:-1]).mean(0) / 2).round(4).tolist())
        for step in WEIGHED_AT:
            f = fields(date, MODELS[model], step, wind)
            sp = f["sp", None].astype(float)
            u = np.stack([f["u", n] for n in LEVELS])
            even = np.average(sp.mean(1), weights=area)
            out["wind"].append(aam_of(u, np.array(LEVELS) * 100.0, sp, grid.lat, grid.step, np.pi / (rows - 1))[0])
            out["mass"].append(mass_of(sp, grid.lat, lon)[0])
            out["air"].append(mass_of(np.full_like(sp, even), grid.lat, lon)[0])
            out["pressure"].append(even)
            moved = (grid.down @ np.where(sp > np.array(LEVELS)[:, None, None] * 100, u, 0).sum(-1).T).T
            air = (grid.down @ (sp > np.array(LEVELS)[:, None, None] * 100).sum(-1).T).T
            blocks = [x.reshape(len(LEVELS), -1, BLOCK).sum(-1) for x in (moved, air)]
            out["u"].append((blocks[0] / np.maximum(blocks[1], 1e-9)).round(3).tolist())
        if model == "ifs":
            total = [fields(date, "ifs-0p1", s, [("ewss", None)])["ewss", None] for s in WEIGHED_AT[1:]]
            out["friction"] = [-torque(grid.mean(x)).sum() * CELL for x in total]  # accumulated, Hadley seconds
        return out

    for date in a.dates:
        for model in MODELS:
            t0 = time.time()
            runs.append(budget(date, model))
            Path(a.out).write_text(json.dumps({"hours": WEIGHED_AT, "runs": runs}, default=float))
            print(f"{date} {model}: {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    sub.add_parser("cycle").set_defaults(do=cycle)
    b = sub.add_parser("build")
    b.add_argument("--date", required=True)
    b.add_argument("--time", default="00")
    b.add_argument("--out", required=True)
    b.set_defaults(do=build)
    c = sub.add_parser("check")
    c.add_argument("--dates", nargs="+", required=True)
    c.set_defaults(do=check)
    r = sub.add_parser("leftover")
    r.add_argument("--dates", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.set_defaults(do=leftover)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
