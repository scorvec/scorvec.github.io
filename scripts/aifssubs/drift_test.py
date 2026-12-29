#!/usr/bin/env python3
"""Whether taking the hindcast's drift off an AIFS-SUBS forecast makes it better: tested on years left out of the drift.

    python drift_test.py GROUP --out OUT [--fit aifssubs_degdays_fit.npz] [--patterns DIR]

GROUP is one of GROUPS: a few of the hindcast's daily fields, or the numbers the site's stratosphere and teleconnection
charts are drawn from. The forecast is the two-member mean of each start of release aifs-subs-hindcast-v1 (hindcast.py),
the truth is ERA5 at 00 UTC of the same day on the same grid: Google's ARCO-ERA5 at the surface and WeatherBench 2's
copies on pressure levels (daily rain is WeatherBench 2's 24 h total).

  error   forecast less truth, by start date, year and lead day
  drift   its mean over the years, three ways: plain; line, smoothed over lead days and a straight line in the start
          date; shrunk, that with every value scaled by the share of its square that sampling does not explain
          (mjo_drift.py). shrunk is the one a chart would use
  test    every year forecast with the drift of the other nineteen: the change of the root-mean-square error of the
          weekly means, in per cent, with the 95 % range from resampling years

OUT.json holds the test and OUT.npz the shrunk drift of each field (start, lead day, ...), packed as gefs_daily packs it.
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
import mjo_drift as MD
from hindcast import STARTS, YEARS

RELEASE = "https://github.com/scorvec/scorvec.github.io/releases/download/aifs-subs-hindcast-v1/"
ARCO = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WB2 = "https://storage.googleapis.com/weatherbench2/datasets/era5"
COARSE = f"{WB2}/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"  # 13 levels, 50 hPa the highest
HIGH = f"{WB2}/1959-2023_01_10-full_37-1h-512x256_equiangular_conservative.zarr"  # 37 levels
G0 = 9.80665
SURFACE = {"t2m": "2m_temperature", "mslp": "mean_sea_level_pressure"}
UPPER = {"z": "geopotential", "t": "temperature", "u": "u_component_of_wind", "v": "v_component_of_wind"}
GROUPS = {
    "t2m": ("t2m",),
    "mslp": ("mslp",),
    "pr": ("pr",),
    "height": ("zg500", "zg100"),
    "u": ("u850", "u200"),
    "v": ("v850", "v200"),
    "strat": (),
    "telecon": ("zg500", "mslp", "zg100"),
}
WEEKS = [(1, 7), (8, 14), (15, 21), (22, 28), (29, 35), (36, 42), (43, 46)]
DAYS = 46
LAT, LON = np.arange(90, -90.01, -1.5), np.arange(0, 360, 1.5)
HALF = np.arange(90, -90.01, -0.5)
REGIONS = {  # south, north, west, east
    "globe": (-90, 90, 0, 360),
    "20-90N": (20, 90, 0, 360),
    "20S-20N": (-20, 20, 0, 360),
    "North America": (25, 70, 190, 305),
    "contiguous US": (25, 50, 235, 293),
    "Euro-Atlantic": (20, 80, 270, 390),
}
DRAWS = 2000
READERS = 12


# --------------------------------------------------------------------------------------------- the hindcast
class Remote(io.RawIOBase):
    """A file on a server that answers byte ranges, for zipfile: an array is read without its 50 MB file."""

    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=120) as r:
            self.url, self.size, self.at = r.geturl(), int(r.headers["Content-Length"]), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, b):
        import gefs_reforecast as R

        n = min(len(b), self.size - self.at)
        if n <= 0:
            return 0
        b[:n] = R.get(self.url, (self.at, self.at + n - 1))
        self.at += n
        return n


def hindcast(names, reduce):
    """{name: (start, year, ...)}: `reduce` of the arrays `names` of every hindcast file."""

    def one(job):
        md, y = job
        with zipfile.ZipFile(io.BufferedReader(Remote(f"{RELEASE}hc_{md}_{y}.npz"), 1 << 20)) as z:
            return reduce({n: np.load(io.BytesIO(z.read(f"{n}.npy"))) for n in names})

    jobs = [(md, y) for md in STARTS for y in YEARS]
    out = {}
    with ThreadPoolExecutor(READERS) as pool:
        for i, got in enumerate(pool.map(one, jobs)):
            for k, v in got.items():
                if k not in out:
                    out[k] = np.empty((len(STARTS), len(YEARS), *v.shape), "float32")
                out[k][i // len(YEARS), i % len(YEARS)] = v
    print(f"{len(jobs)} hindcasts read", flush=True)
    return out


# --------------------------------------------------------------------------------------------- ERA5
def valid():
    """(every valid day once, the position in them of each start, year and lead day)."""
    init = pd.DatetimeIndex([f"{y}-{md[:2]}-{md[2:]}" for md in STARTS for y in YEARS])
    each = init.to_numpy()[:, None] + np.arange(1, DAYS + 1) * np.timedelta64(1, "D")
    days, at = np.unique(each, return_inverse=True)
    return pd.DatetimeIndex(days), at.reshape(len(STARTS), len(YEARS), DAYS)


def chunk(path, shape, dtype="<f4"):
    import gefs_reforecast as R
    from numcodecs import Blosc

    return np.frombuffer(Blosc().decode(R.get(path)), dtype).reshape(shape)


@functools.cache
def axis(store, name):
    return chunk(f"{store}/{name}/0", -1, "<i8" if name == "level" else "<f8")


def arco(tag, days):
    """A surface field on the 1.5 deg grid, put there as reduce.py puts the model's: (day, lat, lon)."""
    import gefs_daily as GD

    def one(day):
        hour = int((day - pd.Timestamp("1900-01-01")) / pd.Timedelta(hours=1))
        x = chunk(f"{ARCO}/{SURFACE[tag]}/{hour}.0.0", (721, 1440))
        return GD.box(GD.to_half(x).astype("float64"), 3).astype("float32")

    with ThreadPoolExecutor(READERS) as pool:
        return np.stack(list(pool.map(one, days)))


def wb2(name, levels, days, reduce=lambda x: x):
    """00 UTC fields of the 1.5 deg store, north to south: (day, level, ...), or (day, ...) with levels None."""
    flip = -1 if axis(COARSE, "latitude")[0] < 0 else 1
    k = None if levels is None else [axis(COARSE, "level").tolist().index(p) for p in levels]
    step = ((days - pd.Timestamp("1959-01-01")) / pd.Timedelta(hours=6)).astype(int).to_numpy()

    def one(c):
        if k is None:
            x = chunk(f"{COARSE}/{name}/{c}.0.0", (8, 240, 121))
        else:
            x = chunk(f"{COARSE}/{name}/{c}.0.0.0", (8, 13, 240, 121))[:, k]
        return {s: reduce(np.moveaxis(x[s % 8], -1, -2)[..., ::flip, :]) for s in step[step // 8 == c]}

    with ThreadPoolExecutor(READERS) as pool:
        got = {s: v for part in pool.map(one, np.unique(step // 8)) for s, v in part.items()}
    return np.stack([got[s] for s in step]).astype("float32")


def high(name, level, days):
    """00 UTC zonal means of the 37-level store on the rows of HALF: (day, lat)."""
    lat = axis(HIGH, "latitude")
    order = np.argsort(lat)
    k = axis(HIGH, "level").tolist().index(level)
    step = ((days - pd.Timestamp("1959-01-01")) / pd.Timedelta(hours=1)).astype(int).to_numpy()

    def one(c):
        x = chunk(f"{HIGH}/{name}/{c}.{k}.0.0", (48, 512, 256))
        return {s: np.interp(HALF, lat[order], x[s % 48].mean(0)[order]) for s in step[step // 48 == c]}

    with ThreadPoolExecutor(6) as pool:
        got = {s: v for part in pool.map(one, np.unique(step // 48)) for s, v in part.items()}
    return np.stack([got[s] for s in step])


def observed(tag, days):
    """A field of gefs_daily.TABLE from ERA5: (day, lat, lon) on the 1.5 deg grid."""
    if tag in SURFACE:
        return arco(tag, days)
    if tag == "pr":
        return 1000 * wb2("total_precipitation_24hr", None, days)
    p, level = ("z", int(tag[2:])) if tag[:2] == "zg" else (tag[0], int(tag[1:]))
    return wb2(UPPER[p], [level], days)[:, 0] / (G0 if p == "z" else 1)


# --------------------------------------------------------------------------------------------- the drift
def drifts(err):
    """{way: (drift of all the years (start, lead, x), each year's from the others (start, year, lead, x))}."""
    n = err.shape[1]
    each = np.stack([MD.smooth(MD.line(err[:, y])) for y in range(n)], 1)

    def shrunk(mean, var, m):
        return mean * np.clip(1 - var / m / np.maximum(mean**2, 1e-12), 0, 1)

    def others(x):
        return (x.sum(1, keepdims=True) - x) / (n - 1)

    left = others(each)
    spread = (others(each**2) - left**2) * (n - 1) / (n - 2)
    return {
        "plain": (err.mean(1), others(err)),
        "line": (each.mean(1), left),
        "shrunk": (shrunk(each.mean(1), each.var(1, ddof=1), n), shrunk(left, spread, n - 1)),
    }


def weekly(x):
    """(start, year, lead, ...) -> (start, year, week, ...)."""
    return np.stack([x[:, :, a - 1 : b].mean(2) for a, b in WEEKS], 2)


def change(before, after):
    """[per cent change of the root-mean-square error, its 95 % range] by week, from squares by (start, year, week)."""
    b, a = np.nanmean(before, 0), np.nanmean(after, 0)
    pick = np.random.default_rng(0).integers(0, len(b), (DRAWS, len(b)))

    def pct(p, q):
        return 100 * (np.sqrt(q / p) - 1)

    lo, hi = np.percentile(pct(b[pick].mean(1), a[pick].mean(1)), [2.5, 97.5], axis=0)
    return np.round(np.stack([pct(b.mean(0), a.mean(0)), lo, hi], -1), 2).tolist()


def tell(name, rows):
    for way, weeks in rows.items():
        print(
            f"  {name:32s} {way:7s}"
            + " ".join(f"{m:+6.1f}{'*' if lo * hi > 0 else ' '}[{lo:+.1f},{hi:+.1f}]" for m, lo, hi in weeks),
            flush=True,
        )


def weights():
    """(region, grid point): the area weight of each grid point inside each of REGIONS, zero outside it."""
    w = np.broadcast_to(np.cos(np.deg2rad(LAT))[:, None], (len(LAT), len(LON))).reshape(-1)
    lat, lon = (x.reshape(-1) for x in np.meshgrid(LAT, LON, indexing="ij"))
    inside = np.array(
        [(lat >= s) & (lat <= n) & (((lon >= a) & (lon <= b)) | (lon + 360 <= b)) for s, n, a, b in REGIONS.values()]
    )
    return inside * w


def fields(tag, fc, ob, at, demean):
    """The test of one map field, by region, and its shrunk drift. demean: the map is drawn without the global mean."""
    W = weights()
    ways = ("raw", "plain", "line", "shrunk")
    one, two = (dict.fromkeys(ways, 0) for _ in range(2))  # the weighted sums of the error and of its square
    keep = []
    for c in np.array_split(np.arange(W.shape[1]), 12):
        f, o = (x.reshape(*x.shape[:-2], -1)[..., c] for x in (fc, ob))
        err = f.astype("float64") - o[at]
        got = drifts(err)
        keep.append(got["shrunk"][0].astype("float32"))
        for k in ways:
            e = weekly(err if k == "raw" else err - got[k][1])
            one[k] = one[k] + e @ W[:, c].T
            two[k] = two[k] + e**2 @ W[:, c].T
    total = W.sum(1)
    mse = {}
    for k in ways:
        g = one[k][..., :1] / total[0] if demean else 0
        mse[k] = (two[k] - 2 * g * one[k]) / total + g**2 if demean else two[k] / total
    out = {}
    for i, r in enumerate(REGIONS):
        out[r] = {k: change(mse["raw"][..., i], mse[k][..., i]) for k in ways[1:]}
        out[r]["rmse"] = np.round(np.sqrt(mse["raw"][..., i].mean((0, 1))), 3).tolist()
        tell(f"{tag} {r}", {k: out[r][k] for k in ways[1:]})
    return out, np.concatenate(keep, -1).reshape(len(STARTS), DAYS, len(LAT), len(LON))


def numbers(names, err):
    """The test of single numbers (start, year, lead, number), and their shrunk drift."""
    ok = np.isfinite(err)
    got = drifts(np.where(ok, err, 0.0))
    out = {}
    for i, name in enumerate(names):
        e = np.where(ok, err, np.nan)[..., i : i + 1]
        if not ok[..., i].any():
            continue
        with np.errstate(invalid="ignore"):
            raw = weekly(e)[..., 0] ** 2
            out[name] = {k: change(raw, weekly(e - d[1][..., i : i + 1])[..., 0] ** 2) for k, d in got.items()}
        tell(name, out[name])
        shrunk = got["shrunk"][0][..., i]
        print(
            f"  {'':32s} drift at days 10, 20, 30, 40, mean of the starts: {np.round(shrunk.mean(0)[[9, 19, 29, 39]], 2)}"
        )
        out[name]["rmse"] = np.round(np.sqrt(np.nanmean(raw, (0, 1))), 3).tolist()
    return out, got["shrunk"][0]


# --------------------------------------------------------------------------------------------- the groups
def degree_days(fc, ob, at, fit, also=None):
    """National GWHDD of the forecasts against CPC's own, with the 2 m temperature's drift taken off each way. also:
    from the cells' error (start, year, lead, cell), more to take off after the shrunk drift; each is tested against
    the shrunk drift alone."""
    import degdays_fit as F
    import reduce

    cell = fit["cell"]

    def cells(x):
        return x[..., *reduce.US_BOX].reshape(*x.shape[:-2], -1)[..., cell].astype("float64")

    f, o = cells(fc), cells(ob)
    err = f - o[at]
    got = drifts(err)
    index = pd.DatetimeIndex(pd.to_datetime(fit["days"]))
    init = [[pd.Timestamp(f"{y}-{md[:2]}-{md[2:]}") for y in YEARS] for md in STARTS]

    def gwhdd(t):
        t = (t - 273.15) * 1.8 + 32
        out = np.full((*t.shape[:2], DAYS), np.nan)
        for i, j in np.ndindex(t.shape[:2]):
            days = pd.date_range(init[i][j] + pd.Timedelta(days=1), periods=DAYS - 1)
            hdd = F.national(F.apply(fit["coef"], t[i, j, :-1], t[i, j, 1:], days), fit, fit["sd"])[0]
            truth = pd.Series(fit["national"][:, 0], index=index).reindex(days).to_numpy()
            out[i, j, : DAYS - 1] = hdd - truth
        return out[..., None]

    def squares(t):
        e = gwhdd(t)
        return np.stack([np.nanmean(e[:, :, a - 1 : b], 2) for a, b in WEEKS], 2)[..., 0]

    raw = squares(f)
    out = {k: change(raw**2, squares(f - d[1]) ** 2) for k, d in got.items()}
    tell("GWHDD against CPC", out)
    print("  GWHDD mean error by week as it is:", np.round(np.nanmean(raw, (0, 1)), 2))
    if also:
        base = f - got["shrunk"][1]
        more = {k: change(squares(base) ** 2, squares(base - x) ** 2) for k, x in also(err).items()}
        tell("GWHDD against the shrunk drift", more)
        out |= more
    return out


def cap(rows):
    """Mean over 65-90 N of (..., latitude of HALF)."""
    w = np.cos(np.deg2rad(HALF)) * (HALF >= 65)
    return rows @ w / w.sum()


def strat(days, at):
    """The vortex numbers, the polar-cap height by level and the 100 hPa eddy heat flux of 45-75 N."""
    import gefs_daily as GD

    rows = LAT[(LAT >= 45) & (LAT <= 75)]
    wf = np.cos(np.deg2rad(rows)) / np.cos(np.deg2rad(rows)).sum()
    fluxes = ("hf_tot", "hf_k1", "hf_k2")

    def reduce(z):
        flux = [z[f"s_{k}"].mean(0)[:, ::3][:, (LAT >= 45) & (LAT <= 75)] @ wf for k in fluxes]
        return {"s": z["s"].mean(0).T, "C": z["s_C"].mean(0), "hf": np.stack(flux, -1), "lev": z["lev"]}

    fc = hindcast(("s", "s_C", "lev", *(f"s_{k}" for k in fluxes)), reduce)
    names = [s[0] for s in GD.SCALARS]
    lev = [int(p) for p in fc["lev"][0, 0]]
    low = [p for p in lev if p >= 50]
    half = functools.partial(np.apply_along_axis, lambda r: np.interp(HALF[::-1], LAT[::-1], r[::-1])[::-1], -1)
    zonal = {
        ("z", p): x for p, x in zip(low, np.moveaxis(half(wb2(UPPER["z"], low, days, lambda x: x.mean(-1))), 1, 0))
    }
    zonal |= {(v, 100): half(wb2(UPPER[v], [100], days, lambda x: x.mean(-1))[:, 0]) for v in "ut"}
    zonal |= {(v, p): high(UPPER[v], p, days) for v, p in (("u", 10), ("t", 10), *(("z", p) for p in lev if p < 50))}
    print("ERA5 read", flush=True)
    err, label = [], []
    for i, (_, src, kind, hemi) in enumerate(GD.SCALARS):
        x = zonal["z" if src[:2] == "zg" else src[0], int(src.lstrip("zgtu"))]
        x = x / G0 if src[:2] == "zg" else x
        truth = np.array([GD.scalar(r[:, None], kind, hemi) for r in x])
        label.append(names[i])
        err.append(fc["s"][..., i] - truth[at])
    for i, p in enumerate(lev):
        label.append(f"cap height {p}")
        err.append(fc["C"][..., i] - (cap(zonal["z", p]) / G0)[at])

    def waves(x):
        c = np.fft.rfft(x[..., (LAT >= 45) & (LAT <= 75), :], axis=-1)[..., :73]
        return np.stack([c.real, c.imag])

    v, t = (np.moveaxis(wb2(UPPER[k], [100], days, waves)[:, :, 0].astype("float64"), 1, 0) for k in "vt")
    v, t = v[0] + 1j * v[1], t[0] + 1j * t[1]
    each = 2 * np.real(v * np.conj(t)) / len(LON) ** 2
    for i, x in enumerate((each[..., 1:].sum(-1), each[..., 1], each[..., 2])):
        label.append(f"heat flux {('total', 'wave 1', 'wave 2')[i]}")
        err.append(fc["hf"][..., i] - (x @ wf)[at])
    return numbers(label, np.stack(err, -1).astype("float64")), label


def telecon(days, at, patterns):
    """The teleconnection indices (scripts/gefs/gefs_patterns.py): the index of the error is the error of the index."""
    import gefs_daily as GD
    import gefs_patterns as GP
    from aifs_telecon import to25

    tags = GROUPS["telecon"]
    fc = hindcast(
        [f"d_{t}" for t in tags], lambda z: {t: to25(GD.unpack(t, z[f"d_{t}"])).astype("float32") for t in tags}
    )
    ob = {t: to25(observed(t, days).astype("float64")).astype("float32") for t in tags}
    ref = GP.Ref(Path(patterns) / GP.REF_NAME)
    got = {}
    for i, j in np.ndindex(at.shape[:2]):
        err = {t: ((fc[t][i, j] - ob[t][at[i, j]]) * GP.UNITS[t])[:, None] for t in tags}
        for sid, v in GP.indices_from(ref, err, [d.date() for d in days[at[i, j]]], quiet=True).items():
            got.setdefault(sid, np.full((*at.shape, 1), np.nan))[i, j] = v
    return numbers(list(got), np.concatenate(list(got.values()), -1)), list(got)


def main(a):
    import gefs_daily as GD

    days, at = valid()
    print(f"{a.group}: {at.size} forecast days, {len(days)} valid days; weeks {WEEKS}", flush=True)
    out, held = {}, {"starts": np.array(STARTS)}
    if a.group in ("strat", "telecon"):
        (out, drift), names = strat(days, at) if a.group == "strat" else telecon(days, at, a.patterns)
        held |= {"names": np.array(names), "drift": drift.astype("float32")}
    else:
        tags = GROUPS[a.group]
        fc = hindcast([f"d_{t}" for t in tags], lambda z: {t: GD.unpack(t, z[f"d_{t}"]) for t in tags})
        for t in tags:
            ob = observed(t, days)
            print(f"{t}: ERA5 read", flush=True)
            out[t], drift = fields(t, fc[t], ob, at, demean=t == "zg500")
            held[t] = drift.astype("float16")
            if t == "t2m" and a.fit:
                out["gwhdd"] = degree_days(fc[t], ob, at, np.load(a.fit))
    Path(f"{a.out}.json").write_text(json.dumps(out))
    np.savez_compressed(f"{a.out}.npz", **held)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--fit", help="t2m: the degree-day fit, to test the degree days too")
    p.add_argument("--patterns", help="telecon: the directory of the GEFS pattern reference")
    p.add_argument("--out", required=True, help="without its suffix")
    main(p.parse_args())
