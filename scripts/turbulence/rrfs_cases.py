#!/usr/bin/env python3
"""The same reports in the air of three forecasts on one 3 km grid: the HRRR on its own levels, those thinned to the
pressure levels of the RRFS, and the RRFS, which NOAA gives on pressure levels alone.

The first two differ only in their levels, so they tell what those cost; the last two only in the model. (The HRRR's own
pressure-level files would not do: they are smoothed, the RRFS's are not.) Reports, hours, boxes and indices are those of
hrrr_cases.py, from FL200 up; the pressure levels (PRESSURES) are 25 hPa apart. Of its indices the largest within 15 km
(FIELDS), and of the box the spread of the vertical motion and the waves' momentum flux. The RRFS has no turbulent energy.

    python scripts/turbulence/rrfs_cases.py --part 0 8 --severe severe --edr edr/events.npz --out cases
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cases as C
import hrrr_cases as H
import numpy as np
from indices import KAPPA

RRFS = "https://noaa-rrfs-ops-pds.s3.amazonaws.com"
PRESSURES = np.arange(725, 99, -25)  # hPa
VARS = dict(UGRD="u", VGRD="v", TMP="t", HGT="z", DZDT="w")
SOURCES = ("hrrr", "thinned", "rrfs")
WHOLE = ("wsd", "flux")
NAMES = tuple(f"{s}_{n}" for s in SOURCES for n in (*H.FIELDS, *WHOLE))
NORTH = H.Grid(1649, 1105, 40.53, -178.571, 90, -150.0, 60.0, dx=2976.0)  # that of the "ak" files
LOWEST = 4  # the first of hrrr_cases.py's bands of 5,000 ft drawn for the ranks


def files(valid, ahead, where="conus"):
    """The RRFS's file on pressure levels and the one with its ground, over the 48 States or the north (`ak`)."""
    run, lead = C.forecast(valid, ahead)
    day = f"{RRFS}/rrfs.{run:%Y%m%d}/{run:%H}/rrfs.t{run:%H}z"
    return [f"{day}.{kind}.3km.f{lead:03d}.{where}.grib2" for kind in ("prslev", "2dfld")]


def parts(url):
    """[((field, level or None), bytes)] of what is read from a file on pressure levels, and the ground's height."""
    text = C.get(url + ".idx")
    if text is None:
        raise RuntimeError(f"no {url}")
    lines = [x.split(":") for x in text.decode().splitlines()]
    out = []
    for x, end in zip(lines, [int(x[1]) - 1 for x in lines[1:]] + [""]):
        at = x[4].split()
        if x[3] in VARS and at[1:] == ["mb"] and float(at[0]) in PRESSURES:
            out.append(((VARS[x[3]], int((725 - float(at[0])) // 25)), (int(x[1]), end)))
        elif (x[3], x[4]) == ("HGT", "surface"):
            out.append((("zs", None), (int(x[1]), end)))
    return out


def boxes(urls, rows, cols, pool):
    """{field: (level, place, y, x)} round each place, and zs (place, y, x)."""
    span = np.arange(-H.HALF, H.HALF + 1)
    j, i = rows[:, None, None] + span[None, :, None], cols[:, None, None] + span[None, None, :]
    want = [(url, *p) for url, ground in zip(urls, (False, True)) for p in parts(url) if (p[0][0] == "zs") == ground]
    assert len({p[1] for p in want}) == len(want) == len(VARS) * PRESSURES.size + 1, urls
    out = {k: np.empty((PRESSURES.size, *np.broadcast_shapes(j.shape, i.shape)), np.float32) for k in VARS.values()}
    for (k, q), body in pool.map(lambda p: (p[1], C.get(p[0], p[2])), want):
        a = H.decode(body)[j, i]
        if q is None:
            out[k] = a
        else:
            out[k][q] = a
    return out


def air(b, q):
    """The column round place q on pressure levels, as hrrr_cases.air gives one on the HRRR's own."""
    f = {k: v[:, q] if v.ndim == 4 else v[q] for k, v in b.items()}
    f["p"] = np.broadcast_to(100.0 * PRESSURES[:, None, None], f["t"].shape)
    f["theta"] = f["t"] * (1e5 / f["p"]) ** KAPPA
    f["tke"] = np.full_like(f["t"], np.nan)
    return f


def thinned(f):
    """A column of the HRRR's own levels at PRESSURES, straight in the logarithm of the pressure between them."""
    lp, out = -np.log(f["p"]), {}
    above = [np.clip((lp < q).sum(axis=0), 1, len(lp) - 1)[None] for q in -np.log(100.0 * PRESSURES)]
    low, high = (np.concatenate([np.take_along_axis(lp, k - s, 0) for k in above]) for s in (1, 0))
    part = (-np.log(100.0 * PRESSURES)[:, None, None] - low) / (high - low)
    for n in ("u", "v", "t", "z", "w", "tke"):
        a, b = (np.concatenate([np.take_along_axis(f[n], k - s, 0) for k in above]) for s in (1, 0))
        out[n] = a + part * (b - a)
    out["p"] = np.broadcast_to(100.0 * PRESSURES[:, None, None], out["t"].shape)
    out["theta"] = out["t"] * (1e5 / out["p"]) ** KAPPA
    return out


def measures(f, height):
    """FIELDS and WHOLE at a height (m above the sea) over the middle of the box."""
    c, n = H.HALF, len(f["z"])
    zc = f["z"][:, c, c]
    k = int(np.clip(np.argmin(np.abs(zc - height)), 1, n - 2))
    on = np.flatnonzero(np.abs(zc - height) <= H.REACH)
    lo, hi = (max(min(k, *on), 1), min(max(k, *on), n - 2)) if on.size else (k, k)
    s = slice(lo - 1, hi + 2)
    fields = H.local(*(f[x][s] for x in ("u", "v", "w", "z", "theta", "tke")))
    near = np.s_[:, c - H.NEAR : c + H.NEAR + 1, c - H.NEAR : c + H.NEAR + 1]
    w = f["w"][k] - f["w"][k].mean()
    return [*(fields[x][near].max() for x in H.FIELDS), w.std(), np.hypot(*((f[x][k] * w).mean() for x in "uv"))]


def one(ahead, job):
    """An hour's rows with the air of each forecast -> (table, points for the ranks)."""
    valid, weight, rows = job
    rng = np.random.default_rng(valid)
    n = round(H.COLUMNS_DRAWN * weight)
    j, i = (np.round(x).astype(int) for x in H.cell([r["lat"] for r in rows], [r["lon"] for r in rows]))
    j = np.concatenate([j, rng.integers(H.HALF, H.NY - H.HALF, n)])
    i = np.concatenate([i, rng.integers(H.HALF, H.NX - H.HALF, n)])
    try:
        with ThreadPoolExecutor(12) as pool:
            native, lead = H.boxes(valid, j, i, pool, ahead)
            rrfs = boxes(files(valid, ahead), j, i, pool)
            far = C.lightning(rows, *C.flashes(valid, pool))
    except (RuntimeError, AssertionError, OSError) as err:
        print(f"  {valid}: {err}", flush=True)
        return None

    def three(q):
        f = H.air(native, q)
        return [f, thinned(f), air(rrfs, q)]

    out = []
    for q, (r, d) in enumerate(zip(rows, far)):
        air_ = three(q)
        got_ = [x for f in air_ for x in measures(f, H.above_sea(f, r))]
        band = min(int(max(H.above_sea(air_[0], r), 0) // H.BAND), H.BANDS - 1)
        rough = [native["zs"][q].std(), rrfs["zs"][q].std()]
        out.append((r["kind"], r["time"], r["lat"], r["lon"], r["alt"], r["value"], r["wave"], r["storm"], valid, lead, weight, band, d, *rough, *got_))  # fmt: skip
    points = np.full((len(NAMES), H.BANDS, n), np.nan, np.float32)
    for q in range(n):
        air_ = three(len(rows) + q)
        for k, h in enumerate((np.arange(H.BANDS) + rng.random(H.BANDS)) * H.BAND):
            if k >= LOWEST - 1:
                points[:, k, q] = [x for f in air_ for x in measures(f, h)]
    return np.array(out, np.float64), points


COLUMNS = (*C.REPORT, "rough", "rough_rrfs", *(f"i_{n}" for n in NAMES))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ahead", type=int, default=3, help="h: the shortest lead")
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--most", type=int, help="stop after so many hours (a trial)")
    ap.add_argument("--others", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--severe", type=Path, default=Path("severe"))
    ap.add_argument("--edr", type=Path, nargs="+", default=[Path("edr/events.npz")])
    ap.add_argument("--out", type=Path, default=Path("cases"))
    a = ap.parse_args()
    rows, sampled = C.load(a.severe, a.edr)
    ok = H.inside(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        return C.gather(
            [r for r, k in zip(rows, ok) if k],
            sampled,
            a,
            lambda jobs: ex.map(partial(one, a.ahead), jobs),
            COLUMNS,
            t0,
        )


if __name__ == "__main__":
    raise SystemExit(main())
