#!/usr/bin/env python3
"""The turbulence forecast from Alaska to the Canadian Rockies: the maps of hybrid.py from the models that reach there.

THE MODELS, all of 3 km, each with the IFS: the HRRR of Alaska where it reaches (the Yukon and northwestern British
Columbia too), the one of the 48 States, and between them the RRFS, on pressure levels and without turbulent energy. They
are eased into one another over EASE km; past their edges the turbulence is carried on and fades into the IFS's own over
FADE km, and the waves are told up to FAR km from a model.

ONE SCALE. Every part counts as the share of the winters' air over the United States, by the weights fitted there, so
that a shade is the same roughness on both maps and either side of a seam. The RRFS's values are ranked as the HRRR's as
rare in the same air, and its totals told as the HRRR's at the same reports (blend_rrfs.json).

    python scripts/aviation/west.py alike --ifs DIR --cases DIR    blend_rrfs.json, from two runs of "Turbulence cases":
                                                                   the models ifs and rrfs, at the same reports
    python scripts/aviation/west.py maps OUT --at 2026111013       OUT/west/ and OUT/west_wave/<hour>.png, and hybrid.py's
                                                                   two of these hours
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import expected as E  # first: it puts scripts/turbulence on the path
import cases as C  # isort: skip
import hrrr_cases as H
import hybrid as Y
import numpy as np
import reports as R
import rrfs_cases as Q
from indices import KAPPA
from scipy.ndimage import distance_transform_edt, uniform_filter

SPAN = 73.0, 48.0, -180.0, -112.0
ALASKA, NORTH = Y.Area(H.ALASKA, *SPAN, H.HALF), Y.Area(Q.NORTH, *SPAN, 5)
ALIKE = E.HERE / "blend_rrfs.json"
NAMES = tuple(n for n in Y.FINE if n != "tke")
EASE, FADE, FAR = 100.0, 60.0, 120.0  # km
FIRST = int(np.flatnonzero(Q.PRESSURES <= 575)[0])  # hPa, under the lowest flight level with one to spare
ALOFT = int(np.flatnonzero(Q.PRESSURES == 525)[0])  # as high as hybrid.py's wind over the mountains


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
    j, i = H.cell(*np.meshgrid(area.lat, area.lon, indexing="ij"), area.grid)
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


def carried(a):
    """A map with the nearest value where it has none, and how far (km) that is."""
    cell = 11.12, 11.12 * np.cos(np.deg2rad(np.mean(SPAN[:2])))
    far, at = distance_transform_edt(np.isnan(a[0]), sampling=cell, return_indices=True)
    return a[:, *at], far


def cut(picture):
    """The part of a map of the United States inside this one, as -log10 of the share (layer, lat, lon)."""
    a = picture.reshape(-1, Y.US.lat.size, Y.US.lon.size).astype(float)
    out = np.full((len(a), ALASKA.lat.size, ALASKA.lon.size), np.nan)
    j, i = round(10 * (SPAN[0] - Y.US.north)), round(10 * (Y.US.west - SPAN[2]))
    part = a[:, : ALASKA.lat.size - j, : ALASKA.lon.size - i]
    out[:, j:, i:] = np.where(part > 0, np.where(part > 1, part, 0) / E.STEPS, np.nan)
    return out


def hour(out, valid, blend, ahead=E.AHEAD):
    """The two maps of an hour whose maps of the United States are in OUT."""
    from PIL import Image, PngImagePlugin

    held = Y.held(ALIKE)
    rrfs = dict(read=read, half=half(blend), tables=held, names=NAMES, told=lambda a: told(a, held["match"]))
    name = f"{R.hour_of(valid)}.png"
    rough, waves, high = [], [], np.zeros((ALASKA.lat.size, ALASKA.lon.size), bool)
    for title, area, model in (("HRRR of Alaska", ALASKA, None), ("HRRR", Y.US, None), ("RRFS", NORTH, rrfs)):
        try:
            if area is Y.US:
                far = within(Y.Area(H.US, *SPAN, Y.US.edge))
                one, two = (cut(np.asarray(Image.open(out / n / name))) for n in Y.MAPS)
                near = np.isfinite(two[0])
            else:
                far = within(area)
                totals, there, near, _ = Y.both(valid, blend, area, ahead, model)
                one, two = (Y.rare(totals[n], blend[f"sky_{n}"]) for n in Y.MAPS)
                two = np.where(there | np.isnan(two), two, 0)
        except (RuntimeError, AssertionError, OSError) as err:
            print(f"::warning::turbulence in the west, {name[:-4]}, without the {title}: {err}", flush=True)
            continue
        rough.append((one, far))
        waves.append((two, far))
        high |= near & (far > 0)
    if not rough:
        raise RuntimeError("no model in the west")
    _, alone, early = Y.between(valid, ALASKA, ahead)
    a, far = carried(eased(rough))
    share = np.clip(1 - far / FADE, 0, 1)
    a = share * a + (1 - share) * Y.rare(alone, blend["sky_ifs"])
    b, far = carried(eased(waves))
    note = PngImagePlugin.PngInfo()
    if early:
        note.add_text("early", "1")
    maps = dict(west=a, west_wave=np.where(Y.joined(high, ALASKA) & (far <= FAR), b, np.nan))  # fmt: skip
    for n, v in maps.items():
        f = out / n / name
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(Y.painted(v)).save(f, optimize=True, pnginfo=note)
        print(f"{f.stem} {n}: {np.mean(v[np.isfinite(v)] >= -np.log10(E.FLAG)):.3f} of the sky flagged", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("alike", "maps"))
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--ifs", type=Path)
    ap.add_argument("--cases", type=Path)
    ap.add_argument("--at", nargs="+", help="hours, YYYYMMDDHH, UTC")
    a = ap.parse_args()
    blend = Y.held()
    if a.what == "alike":
        alike(a.ifs, a.cases, blend)
        return 0
    for t in a.at:
        valid = int(dt.datetime.strptime(t, "%Y%m%d%H").replace(tzinfo=dt.UTC).timestamp())
        Y.hour(a.out, valid, blend)
        hour(a.out, valid, blend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
