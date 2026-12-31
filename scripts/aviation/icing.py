#!/usr/bin/env python3
"""Icing from the 3 km models, on the map of low.py: a potential, and the models' supercooled liquid water.

THE POTENTIAL, 0 to 1: how cold a level is times how humid. The cold part is 0 at freezing, 1 from WARM to FULL and 0
again at COLD; the humid part is 0 at a relative humidity over liquid water of DRY and 1 at WET. The bounds are those
that best told pilots' reports of icing from their reports of none (icing_check.py), chosen on half of the hours and
kept on the other half.

THE WATER. Liquid water colder than 0 °C: a level's cloud water and rain, kg per kg of air, times the air's density
p / (R T), where the level is colder than FREEZING. The air is taken as dry, which at these temperatures is within
half of one per cent. Pilots' reports follow it less well than the potential: where they report icing the models often
have ice or no cloud.

A place has the largest of its levels, from the ground to the HRRR's level LEVELS or the RRFS's last of PRESSURES, both
near 300 hPa; the potential also of the levels in each of the bands of height above the sea that BANDS bounds.

THE WATER PATH: the water summed over those levels' heights, kg/m2. Among pilots' reports of icing, those of moderate
or worse were more common where it was large, which neither the potential nor the water near the report's own height
told.

THE MODELS, as low.py has them. The HRRRs give the pressure of their own levels; the RRFS is read on pressure levels,
and those under its ground count for nothing.

The pictures of the potential, of all levels and then of each band, hold hundredths; that of the water hundredths of a
gram per cubic metre, that of its path hundredths of a kilogram per square metre: at least 1 where a model reaches and
0 where none does.
"""

from __future__ import annotations

from itertools import pairwise

import low as L
import cases as C  # isort: skip
import hrrr_cases as H
import numpy as np
import reports as R

BANDS = L.FOOT * np.array([0.0, 5e3, 1e4, 1.8e4, 3e4])  # m above the sea
MAPS = ("icep_north", *(f"icep{k + 1}_north" for k in range(BANDS.size - 1)), "ice_north", "icex_north")
FREEZING, GAS = 273.15, 287.05  # K; J/kg/K, of dry air
WARM, FULL, COLD = -3.0, -20.0, -40.0  # °C
DRY, WET = 0.6, 1.0
UNITS = (*[0.01] * BANDS.size, 1e-5, 0.01)  # a step of each picture: of the potential, kg/m3 and kg/m2
LEVELS = 30  # the HRRR's own, from the ground
PRESSURES = np.arange(1000, 275, -25)  # hPa, the RRFS's
AIR = dict(CLMR="cloud", RWMR="rain", TMP="t", SPFH="q")
OWN = {**AIR, "PRES": "p"}  # on the HRRR's levels, with their pressure
GROUND = {("PRES", "surface"): "ps"}  # the RRFS's, for the levels under it


def content(cloud, rain, t, p):
    """Liquid water colder than freezing, kg/m3, from the mixing ratios (kg/kg), the temperature (K) and the pressure
    (Pa)."""
    return np.where(t < FREEZING, (cloud + rain) * p / (GAS * t), 0.0)


def humidity(q, t, p):
    """The relative humidity over liquid water (1 at saturation) from the specific humidity (kg/kg), the temperature
    (K) and the pressure (Pa)."""
    return q * p / (0.622 + 0.378 * q) / (611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65)))


def potential(t, humid):
    """The potential for icing, 0 to 1, from the temperature (K) and the relative humidity over liquid water."""
    c = t - FREEZING
    cold = np.clip(np.minimum(c / WARM, (c - COLD) / (FULL - COLD)), 0, 1)
    return cold * np.clip((humid - DRY) / (WET - DRY), 0, 1)


def levels(valid, lead, area, pool, rrfs=False, heights=False):
    """A model's hour level by level, from the ground up, on its grid: each level's potential, its supercooled liquid
    water content (kg/m3), its temperature (K), its relative humidity over liquid water and, if asked for, its height
    above the sea (m)."""
    aloft = (AIR if rrfs else OWN) | ({"HGT": "z"} if heights else {})
    found, n = L.wanted(valid, lead, area, rrfs, LEVELS, PRESSURES, GROUND if rrfs else {}, aloft)
    grid = area if isinstance(area, L.Rotated) else area.grid
    ps = H.decode(C.get(*found["ps", None]), grid) if rrfs else None

    def level(k):
        cloud, rain, t, q = (H.decode(C.get(*found[name, k]), grid) for name in AIR.values())
        z = H.decode(C.get(*found["z", k]), grid) if heights else None
        p = 100.0 * PRESSURES[k] if rrfs else H.decode(C.get(*found["p", k]), grid)
        humid = humidity(q, t, p)
        chance, water = potential(t, humid), content(cloud, rain, t, p)
        if rrfs:
            chance, water = np.where(p <= ps, chance, 0.0), np.where(p <= ps, water, 0.0)
        return chance, water, t, humid, z

    return pool.map(level, range(n))


def read(valid, lead, area, pool, rrfs=False):
    """A model's hour on its grid, as MAPS: the largest potential of its levels and of those in each band, their
    largest supercooled liquid water content (kg/m3) and its path (kg/m2); no number where the model has nothing."""
    most, absent, path, under = None, None, 0.0, None
    for k, (chance, water, t, _, z) in enumerate(levels(valid, lead, area, pool, rrfs, True)):
        new = [chance, *(np.where((z >= a) & (z < b), chance, 0.0) for a, b in pairwise(BANDS)), water]
        most = new if most is None else [np.maximum(a, b) for a, b in zip(most, new)]
        if k == 0:
            absent = t >= L.ABSENT  # a cell the model's grid has but its forecast does not
        else:
            path = path + 0.5 * (water + under[0]) * np.maximum(z - under[1], 0.0)
        under = water, z
    return tuple(np.where(absent, np.nan, a) for a in (*most, path))


def pictures(valid, lead, areas, pool):
    """The pictures of an hour on the areas' map, as MAPS, from [(title, area, whether the RRFS)], the first of them that
    reaches a place; the hour needs the first."""
    steps = None
    for title, area, rrfs in areas:
        j, i, inside = L.cells(area)
        if steps is None:
            steps = [np.zeros(inside.shape, np.uint8) for _ in MAPS]
        try:
            got = [a[j, i] for a in read(valid, lead, area, pool, rrfs)]
        except (RuntimeError, AssertionError, OSError) as err:
            if area is areas[0][1]:
                raise
            print(f"::warning::icing, {R.hour_of(valid)}, without the {title}: {err}", flush=True)
            continue
        new = inside & (steps[0] == 0) & ~np.isnan(got[0])
        steps = [
            np.where(new, np.clip(np.round(a / unit), 1, 255), s).astype(np.uint8)
            for a, unit, s in zip(got, UNITS, steps)
        ]
        print(
            f"icing, {title}: {new.mean():.3f} of the map, {np.mean(steps[0][new] >= 60):.3f} of that a potential of "
            f"0.6 or more, {np.mean(steps[-2][new] >= 10):.3f} water of 0.1 g/m3 or more",
            flush=True,
        )
    return tuple(steps)
