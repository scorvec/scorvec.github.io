#!/usr/bin/env python3
"""Pilots' reports of icing set against icing.py's potential and supercooled liquid water.

A report is set against the forecast of the 00 or 12 UTC run AHEAD to AHEAD + 11 hours before its hour, from the first
model of north.LOW that reaches it: the largest potential and the most water within REACH of it, of the levels within
DEEP of its flight level (the nearest level if none is), and the most water of the whole column. Reports of no icing
are those a pilot bothered to send, mostly from cloud, so they are not a sample of the sky.

The table is by the worst intensity a report names; AREA is the chance that a report of icing has a larger potential,
or more water, in its layer than a report of none, with the middle 95 % of resamplings of whole hours.

    python scripts/aviation/icing_check.py OUT HOURS TO    OUT/pilot/ holds the reports; TO/icing_check.json and
                                                           TO/icing_profiles.npz, what the model has over each report
                                                           on its first LEVELS levels: the water (g/m3) and the
                                                           humidity, the most within REACH, and the temperature and
                                                           the height, from which other bounds can be tried
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import icing as I
import numpy as np
import north as N
import reports as R
from scipy.ndimage import maximum_filter
from scipy.stats import rankdata

AHEAD = 6  # hours
REACH, DEEP = 12e3, 2000 * I.L.FOOT  # m: a report's place and height are only so exact
RANKS = dict(NEG=0, TRC=1, LGT=2, MOD=3, SEV=4)
NAMES = ("none", "trace", "light", "moderate", "severe")
CUTS = (0.01, 0.05, 0.1, 0.2, 0.4)  # g/m3
STEPS = (0.2, 0.4, 0.6, 0.8)  # of the potential
DRAWS = 2000


def rank(word):
    """The worst intensity a report names, as a place in NAMES; none for a word that names no intensity."""
    found = [RANKS[w] for w in word.replace("/", "-").split("-") if w in RANKS]
    return max(found) if found else None


def wanted(rows):
    """[(lat, lon, flight level, rank, type of aircraft)] of an hour's reports that name an icing intensity and a
    height."""
    return [(r[1], r[2], r[3], rank(r[7]), r[9]) for r in rows if r[7] and r[3] is not None and rank(r[7]) is not None]


def near(grid):
    """How many cells of a grid REACH is, at least one."""
    return max(1, round(REACH / (grid.dx if hasattr(grid, "dx") else 111e3 * grid.step)))


def layer(water, height, level):
    """The most water (level, report) within DEEP of each report's height, the nearest level's where none is."""
    off = np.abs(height - level)
    within = off <= DEEP
    return np.where(
        within.any(0), np.where(within, water, 0).max(0), np.take_along_axis(water, off.argmin(0)[None], 0)[0]
    )


def hour(tag, reports, pool):
    """[(rank, flight level, water of the layer, water of the column, potential of the layer, model, type of aircraft)] of an hour's
    reports, the water in g/m3, and the model's levels over each (report, level): water, temperature, height,
    humidity."""
    lat, lon, fl, kind = (np.array(a, float) for a in list(zip(*reports))[:4])
    plane = np.array([r[4] for r in reports])
    left, out, over = np.ones(lat.size, bool), [], []
    for title, area, rrfs in N.LOW:
        grid = area if isinstance(area, I.L.Rotated) else area.grid
        j, i = grid.cell(lat, lon) if isinstance(grid, I.L.Rotated) else I.H.cell(lat, lon, grid)
        here = left & (j > area.edge) & (j < grid.ny - 1 - area.edge) & (i > area.edge) & (i < grid.nx - 1 - area.edge)
        if not here.any():
            continue
        j, i = (np.round(a[here]).astype(int) for a in (j, i))
        try:
            size = 2 * near(grid) + 1
            got = [
                (
                    maximum_filter(w, size)[j, i],
                    t[j, i],
                    z[j, i],
                    maximum_filter(rh, size)[j, i],
                    maximum_filter(c, size)[j, i],
                )
                for c, w, t, rh, z in I.levels(int(R.start(tag).timestamp()), AHEAD, area, pool, rrfs, True)
            ]
        except (RuntimeError, AssertionError, OSError) as err:
            print(f"::warning::icing check, {tag}, without the {title}: {err}", flush=True)
            continue
        there = got[0][1] < I.L.ABSENT
        water, t, z, rh, chance = (np.stack(a)[:, there] for a in zip(*got))
        at = np.flatnonzero(here)[there]
        water, high = 1e3 * water, 30.48 * fl[at]
        levels = np.full((4, at.size, I.LEVELS), np.nan, np.float32)
        levels[:, :, : water.shape[0]] = np.stack([water.T, t.T, z.T, rh.T])
        over.append(levels)
        out += zip(
            kind[at].astype(int),
            fl[at],
            layer(water, z, high),
            water.max(0),
            layer(chance, z, high),
            [title] * at.size,
            plane[at],
        )
        left[at] = False
    rows = [[v.item() if hasattr(v, "item") else v for v in row] for row in out]
    return rows, np.concatenate(over, axis=1) if over else np.zeros((4, 0, I.LEVELS), np.float32)


def area(yes, no):
    """The chance that a value of `yes` is over one of `no`, ties counting half."""
    ranks = rankdata(np.concatenate([yes, no]))
    return (ranks[: yes.size].sum() - yes.size * (yes.size + 1) / 2) / (yes.size * no.size)


def table(rows):
    """The check's numbers from {hour: rows of hour()}."""
    flat = np.array([r[:5] for q in rows.values() for r in q], float).reshape(-1, 5)
    out = dict(reports=int(flat.shape[0]), hours=len(rows), cuts=CUTS, steps=STEPS, by={})
    for k, name in enumerate(NAMES):
        of = flat[flat[:, 0] == k]
        if of.size:
            out["by"][name] = dict(
                n=int(of.shape[0]),
                layer=[round(float(np.mean(of[:, 2] >= c)), 3) for c in CUTS],
                column=[round(float(np.mean(of[:, 3] >= c)), 3) for c in CUTS],
                potential=[round(float(np.mean(of[:, 4] >= c)), 3) for c in STEPS],
                median=round(float(np.median(of[:, 2])), 3),
            )
    rng, tags = np.random.default_rng(0), list(rows)
    picks = rng.integers(0, len(tags), (DRAWS, len(tags)))
    for name, col in (("area", 4), ("area_water", 2)):
        split = [
            (np.array([r[col] for r in q if r[0] >= 2]), np.array([r[col] for r in q if r[0] == 0]))
            for q in rows.values()
        ]
        yes, no = (np.concatenate([s[k] for s in split]) for k in (0, 1))
        if yes.size and no.size:
            draws = []
            for pick in picks:
                a, b = (np.concatenate([split[i][k] for i in pick]) for k in (0, 1))
                if a.size and b.size:
                    draws.append(area(a, b))
            out[name] = [round(float(v), 3) for v in (area(yes, no), *np.percentile(draws, [2.5, 97.5]))]
    return out


def main() -> int:
    out, hours, to = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    tags = sorted(f.stem for f in (out / "pilot").glob("*.json"))[-hours:]
    rows, over = {}, []
    with ThreadPoolExecutor(N.THREADS) as pool:
        for tag in tags:
            reports = wanted(json.loads((out / "pilot" / f"{tag}.json").read_text())["rows"])
            if reports:
                rows[tag], levels = hour(tag, reports, pool)
                over.append(levels)
                print(f"{tag}: {len(rows[tag])} of {len(reports)} reports", flush=True)
    got = table(rows)
    to.mkdir(parents=True, exist_ok=True)
    (to / "icing_check.json").write_text(json.dumps(dict(got, rows=rows)))
    flat = [(k, *r[:2]) for k, q in enumerate(rows.values()) for r in q]
    names = ("water", "temperature", "height", "humidity")
    np.savez_compressed(
        to / "icing_profiles.npz",
        reports=np.array(flat, float),
        planes=np.array([r[6] for q in rows.values() for r in q]),
        **dict(zip(names, np.concatenate(over, axis=1))),
    )
    print(json.dumps(got, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
