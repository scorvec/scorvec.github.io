#!/usr/bin/env python3
"""The four ensembles' main uncertainty in 500 hPa height and sea-level pressure for ens-anomalies.html: the members of
the IFS-ENS, AIFS-ENS, GEFS and GEPS runs from one start (00 or 12Z) pooled on the same valid dates, the one pattern
that most of their differences follow, and how much of their spread lies between the ensembles. No download: each
ensmaps job leaves its members' 2.5-deg anomalies of a 00 or 12Z run in the Actions cache (save_fields, from ensmaps.py),
and `run` takes the runs of the start given (--cycle: the workflow passes the newest start all four hold), or each
model's newest.

  fields    each member's daily-mean 500 hPa height and sea-level pressure anomaly against the ensmaps 1991-2020 normals,
            on the 2.5-deg NCEP grid (regime_core.box25) in two blocks: 20-90N, and South America's box (15N-60S,
            100-20W); the pressure anomaly is 0 where the model's ground is above 1500 m. Over South America also its
            2 m temperature anomaly on the 0.5-deg cells (IFS-ENS: from its 0.25-deg files, then from the 0.1-deg ones
            once they land, save_t2m), which is drawn along the pattern but is no part of it. A model's lead-dependent drift is removed by the regimes' rule (regimes_ecmwf), on these
            fields: the archive of its 00Z runs' ensemble-mean anomalies (DRIFT_KEEP runs, the Actions cache), lead-L
            forecast less the day-1 forecast of the run started on its valid day, shrunk n / (n + 10), at the leads with
            >= 10 verified runs (a pair counts where both hold a value at every point: a run none of whose members
            reached every day has no mean, and adds nothing)
  periods   by VALID date from the newest run's first full day: the windows days 3-5, 6-10 and 11-15, each the mean over
            its days, cut to the days every model in it holds (a model holding fewer than 3 of them is left out of the
            window), and each day 1..DAYS_MAX, its daily mean, from the models holding it. A model holds a day that at
            least MEMBERS_MIN of its members hold with a value at every point, and is in a window with that share of
            its members complete on the window's days
  domains   regime_core's two sector boxes (Euro-Atlantic, North America and Pacific), the hemisphere 20-90N and South
            America's box
  vector    each field divided by its domain-mean climatological standard deviation for the window's length and time of
            year (SD_FILE: ERA5 1991-2020 from the store, +-15 days), weighted by sqrt(cos lat), the two concatenated
  weights   each model's members share 1/M of the weight (M models in the window), so 51 members count as much as 21
  EOFs      of each member's weighted deviation from its own ensemble's mean (the ensembles' offsets from one another
            are the models' differences, measured apart: between, below), as many as explain VAR_KEEP of that spread
  pattern   the members' main difference: their leading EOF and its share of that spread, tested against the second (a
            Monte Carlo test: N_NULL Gaussian ensembles with the members' weights and the EOFs' variances, the first two
            set equal; p, the share whose second-to-first variance ratio is at most the members' own). The p values of
            one update (every period and domain) go through Benjamini-Hochberg at P_EOF together, and only a pattern
            that passes is published: the two fields' change per standard deviation of the members along it (signed so
            the domain's mean height rises), each member's place on it (its ensemble's offset along the pattern
            included), its size (the distance between the members one within-ensemble standard deviation either side of
            the mean, RMS over the domain's two fields in climatological sd, and the
            largest height, pressure and, over South America, 2 m temperature differences inside the domain) and, in
            the regimes' sectors, the regime nearest each of those two ends (pattern correlation of the end's 500 hPa
            anomaly with regime_core's centroids of the season, "no regime" below 0.25)
  between   the share of the members' whole spread (about the four-ensemble mean, in its own EOFs holding VAR_KEEP of
            it) that lies between the ensembles' means, against the
            same share with the members dealt to the ensembles at random (N_NULL deals: its mean, and p the share of
            deals at or above the members' own); Benjamini-Hochberg at P_MODELS over the update. Where it passes, each
            ensemble's mean 500 hPa height less the four-ensemble mean, kept at the points where it differs (N_PERM
            random member sets of its size, Benjamini-Hochberg at FDR_Q over the points) and 0 elsewhere
  store     one file of 16-bit grids per period, drawn by the page: the four-ensemble mean of both fields, then what
            passed, then South America's on its own grids (the manifest lists a file's layers, "<block>/<name>" for
            those on a block of `blocks`); each update in DATA/<the newest run's cycle>/<update time>. The
            store keeps every update of the last ensmaps.RETAIN_MIN minutes and the newest older one, so a page holding
            an older manifest still finds its files

    python scripts/ensmaps/ensmaps_clusters.py sd                    # once: SD_FILE from $ERA5_STORE
    python scripts/ensmaps/ensmaps_clusters.py run --fields f/*.npz --site . --lists /tmp/lists
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "scripts" / "lib"), str(ROOT / "scripts" / "regimes")]
import ensmaps_ref as R

SD_FILE = HERE / "reference" / "ensmaps_cluster_sd.npz"
LAT = np.arange(90.0, 19.99, -2.5)  # 29 rows, 90N..20N (the NCEP grid's)
LON = np.arange(0.0, 360.0, 2.5)  # 144, from 0E (regime_core's order)
NROW = LAT.size
SA_LAT, SA_LON = (15.0, -60.0), (-100.0, -20.0)  # South America's box
LAT_S = np.arange(SA_LAT[0], SA_LAT[1] - 0.01, -2.5)  # 31 rows
LON_S = np.arange(SA_LON[0], SA_LON[1] + 0.01, 2.5)  # 33
GRIDS = {"n": (LAT, LON), "s": (LAT_S, LON_S)}  # the fields' two blocks


def sa_cut(res: float, west: float) -> tuple[slice, slice]:
    """South America's rows and columns of a global grid at `res` deg (90N first, columns from `west`)."""
    r0, c0 = round((90 - SA_LAT[0]) / res), round((SA_LON[0] - west) % 360 / res)
    return slice(r0, r0 + round((SA_LAT[0] - SA_LAT[1]) / res) + 1), slice(
        c0, c0 + round((SA_LON[1] - SA_LON[0]) / res) + 1
    )


CUT = {"n": (slice(0, NROW), slice(None)), "s": sa_cut(2.5, 0.0)}  # the blocks on the 2.5-deg grid from 0E
T_CUT = sa_cut(0.5, -180.0)  # and the temperature's, on the 0.5-deg cells from 180W
WINDOW_DAYS = (1, 3, 4, 5)  # the periods' lengths the SD table holds: a day, the windows
HALF = 15  # +- days of the time of year
WINDOWS = (("d3_5", 3, 5), ("d6_10", 6, 10), ("d11_15", 11, 15))
DAYS_MAX = 16  # the days taken one by one (GEFS and GEPS hold the 16th)
MEMBERS_MIN = 0.5  # a model is in a period with at least this share of its members complete on the period's days
VAR_KEEP = 0.80  # the EOFs kept: this share of the members' spread
P_EOF = 0.20  # the main difference's test of its leading EOF against the second, false discovery rate over an update
P_MODELS = 0.05  # the between-ensemble share of the spread against random deals of the members, the same way
N_NULL = 1000  # those two tests' Gaussian ensembles and deals: enough that a p near the cut holds from run to run
N_PERM, FDR_Q = 500, 0.10  # where an ensemble's mean differs from the four's: random member sets, FDR over points
DRIFT_MIN, DRIFT_K, DRIFT_KEEP, DRIFT_DAYS = 10, 10.0, 60, 15
MODEL_ORDER = ("ifs", "aifs", "gefs", "geps")
LABEL = {"ifs": "IFS-ENS", "aifs": "AIFS-ENS", "gefs": "GEFS", "geps": "GEPS"}
DATA = "assets/models/data/ensmaps/clusters"
SEED = 31


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def domains() -> dict:
    """{key: (label, block of GRIDS, row mask, column mask over the block)}: the regimes' sector boxes, the hemisphere
    and South America."""
    import regime_core as RC

    lat, lon180 = LAT, (LON + 180) % 360 - 180
    out = {"nh": ("Northern Hemisphere", "n", np.ones(LAT.size, bool), np.ones(LON.size, bool))}
    for sk, spec in RC.SECTORS.items():
        la = (lat <= spec["lat"][0] + 1e-6) & (lat >= spec["lat"][1] - 1e-6)
        lo = (lon180 >= spec["lon"][0] - 1e-6) & (lon180 <= spec["lon"][1] + 1e-6)
        out[sk] = (spec["label"], "n", la, lo)
    out["sa"] = ("South America", "s", np.ones(LAT_S.size, bool), np.ones(LON_S.size, bool))
    return out


def bilinear25(coef: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(k, LATU, LONU) curves on the store's 1.5-deg grid (columns from 180W) -> (k, lat, lon) on a block."""
    from scipy.ndimage import map_coordinates

    shape = (lat.size, lon.size)
    rows = np.broadcast_to(((R.LATU[0] - lat) / 1.5)[:, None], shape).ravel()
    cols = np.broadcast_to((((lon - R.LONU[0]) % 360) / 1.5)[None], shape).ravel()
    out = np.empty((coef.shape[0], *shape), np.float32)
    for k, c in enumerate(coef):
        w = np.concatenate([c, c[:, :1]], axis=1).astype(np.float64)
        out[k] = map_coordinates(w, [rows, cols], order=1, mode="nearest").reshape(shape)
    return out


def normals25(field: str, block: str) -> R.Normals:
    N = R.Normals.upper(field)
    lat, lon = GRIDS[block]
    return R.Normals(bilinear25(N.coef, lat, lon), lat, lon, N.meta)


# ── the members' fields, written by each ensmaps job ──────────────────────────────────────────────────────────────────
def update_drift(path: Path | None, first: dt.date, cycle: str, mean: np.ndarray) -> tuple[np.ndarray, list]:
    """The model's archive of 00Z ensemble-mean anomalies (days, 2, NROW, 144): this run's added when it is a 00Z run;
    -> (the drift to remove per day, the corrected days): regimes_ecmwf's rule on these fields."""
    runs: dict = {}
    if path is not None and path.exists():
        with np.load(path) as z:
            runs = {str(d): z["f"][i].astype(np.float32) for i, d in enumerate(z["dates"])}
    if cycle.endswith("00"):
        runs[f"{first:%Y%m%d}"] = mean[:DRIFT_DAYS].astype(np.float32)
        keep = sorted(runs)[-DRIFT_KEEP:]
        runs = {k: runs[k] for k in keep}
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, dates=np.array(keep), f=np.stack([runs[k] for k in keep]).astype(np.float16))
    acc = np.zeros((DRIFT_DAYS, *mean.shape[1:]))
    n = np.zeros(DRIFT_DAYS)
    for d0, f in runs.items():
        t0 = dt.datetime.strptime(d0, "%Y%m%d").date()
        for L in range(1, f.shape[0]):
            v = f"{t0 + dt.timedelta(days=L):%Y%m%d}"
            if v >= f"{first:%Y%m%d}" or v not in runs:
                continue
            d = f[L] - runs[v][0]
            if np.isfinite(d).all():  # a run without a mean (no member reached every day) adds nothing
                acc[L] += d
                n[L] += 1
    drift = np.zeros(mean.shape, np.float32)
    use = [L for L in range(min(DRIFT_DAYS, mean.shape[0])) if n[L] >= DRIFT_MIN]
    for L in use:
        drift[L] = n[L] / (n[L] + DRIFT_K) * acc[L] / n[L]
    return drift, [L + 1 for L in use]


def t_block(S: np.ndarray, N50: np.ndarray) -> np.ndarray:
    """The members' 2 m temperature anomaly over South America, (members, days, rows, columns) on the 0.5-deg cells,
    from their daily means S and the days' normals N50 (ensmaps.Field)."""
    rows, cols = T_CUT
    return S[:, :, rows, cols] - N50[None, :, rows, cols]


def save_fields(
    out: Path, mod, cycle: str, init, days: list, Z25, M25, ok, high25, drift_path: Path | None, T=None, ok_t=None
) -> None:
    """The members' 500 hPa height and sea-level pressure anomalies on the 2.5-deg grid's two blocks for the clusters,
    drift removed where the rule allows (an archive per block), and with T (t_block) their 2 m temperature anomaly
    over South America; float16."""
    dates = [d for d, _ in days]
    t = [d + pd.Timedelta(hours=12) for d in dates]
    full = ok.all(1)
    res, used = {}, {}
    for b, (rows, cols) in CUT.items():
        Nz, Nm = normals25("z500", b), normals25("msl", b)
        z = Z25[:, :, rows, cols] - np.stack([Nz.at([x])[0] for x in t])[None]
        m = M25[:, :, rows, cols] - np.stack([Nm.at([x])[0] for x in t])[None]
        m[:, :, high25[rows, cols]] = 0.0
        with np.errstate(invalid="ignore"):
            mean = np.stack([np.nanmean(z[full], 0), np.nanmean(m[full], 0)], axis=1)  # (days, 2, rows, lon)
        own = drift_path if b == "n" or drift_path is None else drift_path.with_name(f"{drift_path.stem}_{b}.npz")
        drift, used[b] = update_drift(own, dates[0].date(), cycle, mean)
        z -= drift[None, :, 0]
        m -= drift[None, :, 1]
        e = "" if b == "n" else b  # the hemisphere's keys are bare
        res |= {f"z{e}": z.astype(np.float16), f"m{e}": m.astype(np.float16), f"high{e}": high25[rows, cols]}
        res[f"drift_days{e}"] = np.array(used[b], int)
    if T is not None:
        res |= {"ts": T.astype(np.float16), "ok_t": ok_t}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        model=mod.key,
        cycle=cycle,
        init=f"{init:%Y-%m-%dT%H}:00Z",
        valid=np.array([f"{d:%Y-%m-%d}" for d in dates]),
        ok=ok,
        **res,
    )
    log(
        f"  cluster fields: {out} ({out.stat().st_size / 1e6:.1f} MB); drift removed on days {used['n'] or 'none yet'}"
        f" (South America: {used['s'] or 'none yet'})"
    )


def save_t2m(out: Path, mod, cycle: str, days: list, T, ok_t) -> None:
    """A run's finer 2 m temperature over South America (t_block), which replaces the one its fields hold (load)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        model=mod.key,
        cycle=cycle,
        valid=np.array([f"{d:%Y-%m-%d}" for d, _ in days]),
        ts=T.astype(np.float16),
        ok_t=ok_t,
    )
    log(f"  cluster 2 m temperature: {out} ({out.stat().st_size / 1e6:.1f} MB)")


# ── the main uncertainty ────────────────────────────────────────────────────────────────────────────────────────────────────────
def load(paths: list[Path], cycle: str | None = None) -> list[dict]:
    """Each model's run in the fields given: the newest, or the one from `cycle` (a file from another start is left
    out, so the runs pooled share one start). A file of a run's finer 2 m temperature (save_t2m) replaces the one its
    fields hold ("fine"). A member's day without a value at every point of both fields is not held (ok), and `held`
    lists the days that MEMBERS_MIN of the members hold."""
    runs, finer = {}, {}
    for p in paths:
        with np.load(p) as z:
            r = {k: z[k] for k in z.files}
        key = str(r["model"])
        r["key"], r["cycle"] = key, str(r["cycle"])
        r["valid"] = [str(v) for v in r["valid"]]
        if "z" not in r:
            finer[key, r["cycle"]] = r
            continue
        r["init"] = str(r["init"])
        if cycle and r["cycle"] != cycle:
            log(f"  {LABEL[key]} {r['cycle']} left out: not from the {cycle} start")
            continue
        if key in runs and r["cycle"] <= runs[key]["cycle"]:
            continue
        whole = np.all(
            [np.isfinite(r[k]).all((2, 3)) for k in ("z", "m", "zs", "ms") if k in r], axis=0
        )  # (members, days)
        if (r["ok"] & ~whole).any():
            lost = [r["valid"][k] for k in np.flatnonzero((r["ok"] & ~whole).any(0))]
            log(f"::warning::{LABEL[key]} {r['cycle']}: fields with missing values on {len(lost)} days "
                f"({lost[0]} to {lost[-1]}), left out there")  # fmt: skip
        r["ok"] = r["ok"] & whole
        r["held"] = [d for k, d in enumerate(r["valid"]) if r["ok"][:, k].mean() >= MEMBERS_MIN]
        runs[key] = r
    for key, r in runs.items():
        f = finer.get((key, r["cycle"]))
        r["fine"] = f is not None and f["valid"] == r["valid"] and f["ts"].shape[0] == r["ok"].shape[0]
        if r["fine"]:
            r["ts"], r["ok_t"] = f["ts"], f["ok_t"]
    return [runs[k] for k in MODEL_ORDER if k in runs]


def window_dates(models: list[dict], a: int, b: int) -> tuple[list[str], list[dict]]:
    """The window's dates (days a..b from the newest first day, cut to what every model in it holds) and its models."""
    first = max(r["valid"][0] for r in models)
    t0 = dt.date.fromisoformat(first)
    want = [f"{t0 + dt.timedelta(days=d - 1):%Y-%m-%d}" for d in range(a, b + 1)]
    ins = [r for r in models if sum(d in r["held"] for d in want) >= 3]
    dates = [d for d in want if all(d in r["held"] for r in ins)]
    ins = [r for r in ins if complete(r, dates).size >= MEMBERS_MIN * len(r["ok"])]
    if len(dates) < 3 or not ins:
        return [], []
    return dates, ins


def complete(r: dict, dates: list[str]) -> np.ndarray:
    """The run's members that hold every one of `dates`."""
    return np.flatnonzero(r["ok"][:, [r["valid"].index(d) for d in dates]].all(1))


def members(ins: list[dict], dates: list[str]) -> dict:
    """The members complete on every date: {mi (N,) their model's index, w their weights, z and m {block: (N, rows,
    columns)}, and where every model holds it t (N, rows, columns), South America's 2 m temperature, with tok (N,)
    the members holding it}. A block a model's fields lack is left out."""
    blocks = [b for b in GRIDS if all(f"z{'' if b == 'n' else b}" in r for r in ins)]
    temp = "s" in blocks and all("ts" in r for r in ins)
    mi, ws, toks, ts = [], [], [], []
    zs, ms = {b: [] for b in blocks}, {b: [] for b in blocks}
    for k, r in enumerate(ins):
        cols = [r["valid"].index(d) for d in dates]
        full = complete(r, dates)
        mi += [k] * full.size
        for b in blocks:
            e = "" if b == "n" else b
            zs[b].append(r[f"z{e}"][full][:, cols].astype(np.float32).mean(1))
            ms[b].append(r[f"m{e}"][full][:, cols].astype(np.float32).mean(1))
        if temp:
            toks.append(r["ok_t"][full][:, cols].all(1))
            ts.append(r["ts"][full][:, cols].astype(np.float32).mean(1))
        ws.append(np.full(full.size, 1.0 / (len(ins) * max(full.size, 1))))
    out = {"mi": np.array(mi), "w": np.concatenate(ws)}
    out |= {"z": {b: np.concatenate(v) for b, v in zs.items()}, "m": {b: np.concatenate(v) for b, v in ms.items()}}
    if temp and all(t.any() for t in toks):
        out |= {"t": np.concatenate(ts), "tok": np.concatenate(toks)}
    return out


def sd_of(field: str, n: int, dk: str, dates: list[str]) -> float:
    with np.load(SD_FILE) as z:
        s = z[f"{field}_{min(WINDOW_DAYS, key=lambda x: abs(x - n))}_{dk}"]
    doys = [
        (pd.Timestamp(d).dayofyear - (1 if pd.Timestamp(d).is_leap_year and pd.Timestamp(d).month > 2 else 0))
        for d in dates
    ]
    return float(np.mean([s[min(d, 365) - 1] for d in doys]))


def vectors(z, m, dk: str, dates: list[str]) -> np.ndarray:
    """(N, P): the domain's two fields over their climatological sd, weighted by sqrt(cos lat), concatenated."""
    _, b, la, lo = domains()[dk]
    w = np.sqrt(np.cos(np.deg2rad(GRIDS[b][0][la])))[:, None]
    n = len(dates)
    parts = [
        (f[:, la][:, :, lo] * w / sd_of(name, n, dk, dates)).reshape(f.shape[0], -1)
        for name, f in (("z500", z), ("msl", m))
    ]
    return np.concatenate(parts, axis=1).astype(np.float64)


def pca(X: np.ndarray, w: np.ndarray, keep: float = VAR_KEEP):
    """(scores (N, r), variances (r,), explained share): EOFs of the weighted deviations, `keep` of the spread."""
    W = w / w.sum()
    D = X - (W[:, None] * X).sum(0)
    A = np.sqrt(W)[:, None] * D
    if not np.isfinite(A).all():
        raise ValueError(f"{int((~np.isfinite(X)).any(1).sum())} of {X.shape[0]} members hold a missing value")
    try:
        _, S, Vt = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:  # LAPACK's divide-and-conquer driver gave up on a finite matrix: the QR one
        from scipy.linalg import svd

        log(
            f"::warning::svd: the divide-and-conquer driver did not converge on {A.shape}, |a| <= {np.abs(A).max():.3g}"
        )
        _, S, Vt = svd(A, full_matrices=False, lapack_driver="gesvd")
    var = S**2
    share = np.cumsum(var) / var.sum()
    r = int(np.searchsorted(share, keep) + 1)
    return D @ Vt[:r].T, var[:r], float(share[r - 1])


def nearest_regimes(ref, zc: np.ndarray, day: dt.date, sks: list[str]) -> dict:
    """{sector: (name, r)}: the regime_core centroid (ref, a regime_core.Ref) nearest the cluster's mean 500 hPa anomaly
    about `day`, in that day's season and without the warming; "no regime" below 0.25."""
    import regime_core as RC

    g = np.full((73, 144), np.nan)
    g[:NROW] = zc
    out = {}
    for sk in sks:
        sec, _, _ = RC.sector_cut(g, RC.SECTORS[sk])
        lab, corr = ref.classify_dated(sec[None], [day], sk)
        out[sk] = {"name": ref.name(sk, RC.season_of_date(day), int(lab[0])), "r": round(float(corr[0]), 2)}
    return out


def differs(x: np.ndarray, w: np.ndarray, sel: np.ndarray, rng) -> np.ndarray:
    """Where the weighted mean of the members `sel` differs from the grand ensemble's: N_PERM random member sets of the
    same size, two-sided, Benjamini-Hochberg at FDR_Q over the points. x (N, P)."""
    from quantmet.stats import benjamini_hochberg

    N, n = x.shape[0], int(sel.sum())
    g = (w[:, None] * x).sum(0) / w.sum()
    obs = (w[sel, None] * x[sel]).sum(0) / w[sel].sum() - g
    S = np.zeros((N_PERM, N))
    for p in range(N_PERM):
        idx = rng.choice(N, n, replace=False)
        S[p, idx] = w[idx] / w[idx].sum()
    null = S @ x - g[None]
    pv = (1 + (np.abs(null) >= np.abs(obs)[None]).sum(0)) / (1 + N_PERM)
    return benjamini_hochberg(pv, alpha=FDR_Q)


def periods(models: list[dict]) -> list[dict]:
    """The windows, then the days 1..DAYS_MAX from the newest run's first full day: {key, kind, days, dates, ins}; a
    day takes the models holding it."""
    out = []
    for wk, a, b in WINDOWS:
        dates, ins = window_dates(models, a, b)
        if dates:
            out.append({"key": wk, "kind": "window", "days": [a, b], "dates": dates, "ins": ins})
    t0 = dt.date.fromisoformat(max(r["valid"][0] for r in models))
    for n in range(1, DAYS_MAX + 1):
        d = f"{t0 + dt.timedelta(days=n - 1):%Y-%m-%d}"
        ins = [r for r in models if d in r["held"]]
        if ins:
            out.append({"key": f"day{n:02d}", "kind": "day", "days": [n, n], "dates": [d], "ins": ins})
    return out


def main_pattern(Y, w, var, share, rng) -> dict:
    """The members' main difference (see the module docstring): its share of the spread and the test's p. A leading
    EOF alone above VAR_KEEP passes."""
    W = w / w.sum()

    def ratio(Ys):
        D = Ys - (W[:, None] * Ys).sum(0)
        s = np.linalg.svd(np.sqrt(W)[:, None] * D, compute_uv=False)
        return s[1] ** 2 / s[0] ** 2

    p = 1 / (1 + N_NULL)
    if var.size > 1:
        v0 = var.copy()
        v0[:2] = var[:2].mean()
        null = np.array([ratio(rng.standard_normal(Y.shape) * np.sqrt(v0)) for _ in range(N_NULL)])
        p = (1 + (null <= var[1] / var[0]).sum()) / (1 + N_NULL)
    return {"explained": float(var[0] / var.sum() * share), "p": float(p)}


def between(Y: np.ndarray, mi: np.ndarray, nm: int, rng) -> dict | None:
    """The share of the members' spread that lies between the ensembles' means, each ensemble weighing the same, and
    the same share with the members dealt to the ensembles at random: {share, chance (the deals' mean), p}. None for
    one ensemble."""
    if nm < 2:
        return None

    def share(lab):
        A = np.stack([(lab == i) / (lab == i).sum() for i in range(nm)])  # (models, members): each model's mean
        mu = A @ Y
        g = mu.mean(0)
        total = ((A @ (Y**2)).sum(1)).mean() - (g**2).sum()
        return ((mu - g) ** 2).sum(1).mean() / total

    x0 = share(mi)
    null = np.array([share(rng.permutation(mi)) for _ in range(N_NULL)])
    return {"share": float(x0), "chance": float(null.mean()), "p": float((1 + (null >= x0).sum()) / (1 + N_NULL))}


def solve(job: dict) -> dict:
    """One period in each domain (a worker process): {domain: the EOFs kept and their share, the main pattern (its
    share, p, size, the fields' change per member standard deviation along it and each member's place on it) and
    the between-ensemble share of the spread}."""
    w, mi, dates, nm = (job[k] for k in ("w", "mi", "dates", "nm"))
    W = w / w.sum()
    out = {}
    for d, dk in enumerate(job["doms"]):
        rng = np.random.default_rng([SEED, job["seed"], d])
        _, b, la, lo = domains()[dk]
        z, m = job["z"][b], job["m"][b]
        cos = np.cos(np.deg2rad(GRIDS[b][0][la]))
        X = vectors(z, m, dk, dates)
        own = np.stack([X[mi == i].mean(0) for i in range(nm)])  # each ensemble's mean: the models' part, kept apart
        try:
            Y, var, share = pca(X - own[mi], w)
        except ValueError as e:
            raise ValueError(
                f"{dk}, {dates[0]} to {dates[-1]}, members {np.bincount(mi, minlength=nm).tolist()}: {e}"
            ) from e
        pat = main_pattern(Y, w, var, share, rng)
        pc = Y[:, 0] / np.sqrt(var[0])  # the members along the pattern, in their within-ensemble standard deviations
        rz, rm = (
            ((W * pc)[:, None, None] * (f - np.stack([f[mi == i].mean(0) for i in range(nm)])[mi])).sum(0)
            for f in (z, m)
        )
        rt = None
        if dk == "sa" and "t" in job:  # the 2 m temperature's change along the pattern, from the members holding it
            ok = job["tok"]
            t, q, wt = job["t"][ok], pc[ok], W[ok]
            for i in range(nm):
                sel = mi[ok] == i
                t[sel] -= t[sel].mean(0)
                q[sel] -= q[sel].mean()
            rt = ((wt * q)[:, None, None] * t).sum(0) / (wt * q**2).sum()
        # a member's place counts its ensemble's offset too: the ensemble's mean less the four's, along the pattern
        eof = (W * Y[:, 0]) @ (X - own[mi]) / var[0]
        pc = pc + ((own - own.mean(0)) @ eof / np.sqrt(var[0]))[mi]
        if (rz[la][:, lo] * cos[:, None]).sum() < 0:  # signed so the domain's mean height rises along it
            pc, rz, rm, rt = -pc, -rz, -rm, None if rt is None else -rt
        if rt is not None:
            pat |= {"t": float(2 * np.abs(rt).max()), "rt": rt}
        pat |= {
            "size": float(2 * np.sqrt(var[0] / (2 * cos.sum() * lo.sum()))),  # the two fields' squared weights
            "z": float(2 * np.abs(rz[la][:, lo]).max()),
            "m": float(2 * np.abs(rm[la][:, lo]).max()),
            "pc": pc,
            "rz": rz,
            "rm": rm,
        }
        out[dk] = {
            "eofs": int(Y.shape[1]),
            "share": share,
            "pattern": pat,
            "between": between(pca(X, w)[0], mi, nm, rng),
        }
    return out


def pack(*grids: np.ndarray) -> bytes:
    """16-bit little-endian grids, one after another (the page's layers)."""
    return b"".join(np.clip(np.rint(g), -32767, 32767).astype("<i2").tobytes() for g in grids)


def run(
    paths: list[Path], site: Path, lists: Path | None, manifest_in: Path | None, workers: int, cycle: str | None = None
) -> int:
    from concurrent.futures import ProcessPoolExecutor

    import regime_core as RC
    from quantmet.stats import benjamini_hochberg

    import ensmaps as E

    t_start = time.time()
    models = load(paths, cycle)
    if not models:
        log("::notice::no ensemble's fields in the cache yet: nothing to update")
        return 0
    stamp = max(r["cycle"] for r in models)
    made = dt.datetime.now(dt.UTC)
    files = f"{DATA}/{stamp}/{made:%m%d%H%M%S}"  # each update in its own directory (see the lists below)
    outdir = site / files
    outdir.mkdir(parents=True)
    log("main uncertainty of " + ", ".join(f"{LABEL[r['key']]} {r['cycle']}" for r in models))
    doms = domains()
    per = periods(models)
    jobs = []
    for pi, P in enumerate(per):
        P.update(members(P["ins"], P["dates"]))
        P["doms"] = [dk for dk, v in doms.items() if v[1] in P["z"]]
        jobs.append({"seed": pi, "nm": len(P["ins"])} | {k: P[k] for k in ("z", "m", "w", "mi", "dates", "doms")}
                    | {k: P[k] for k in ("t", "tok") if k in P})  # fmt: skip
    with ProcessPoolExecutor(max(1, min(workers, len(jobs)))) as ex:
        for P, sol in zip(per, ex.map(solve, jobs), strict=True):
            P["sol"] = sol
    # one update's tests together: the patterns', then the ensembles' shares of the spread
    cells = [P["sol"][dk] for P in per for dk in P["doms"]]
    for c, ok in zip(cells, benjamini_hochberg([c["pattern"]["p"] for c in cells], alpha=P_EOF), strict=True):
        c["pattern"]["shown"] = bool(ok)
    tested = [c["between"] for c in cells if c["between"]]
    for b, ok in zip(tested, benjamini_hochberg([b["p"] for b in tested], alpha=P_MODELS), strict=True):
        b["shown"] = bool(ok)

    ref = RC.Ref()
    result, nbytes = {}, 0
    for pi, P in enumerate(per):
        ins, dates, w, mi = P["ins"], P["dates"], P["w"], P["mi"]
        middle = dt.date.fromisoformat(dates[len(dates) // 2])
        W = w / w.sum()
        # a block's layers: the four-ensemble mean of both fields (metres, tenths of a hectopascal), then what passed;
        # the hemisphere's first and bare, South America's after them as "sa/<name>"
        mean = {b: [(W[:, None, None] * P[f][b]).sum(0) for f in ("z", "m")] for b in P["z"]}
        lay = {b: (["z", "m"], [mean[b][0], mean[b][1] * 10]) for b in P["z"]}
        temp = ([], [])  # South America's 2 m temperature, hundredths of a degree, on the 0.5-deg cells: "sat/<name>"
        if "t" in P:
            wt = W[P["tok"]] / W[P["tok"]].sum()
            temp = (["t"], [(wt[:, None, None] * P["t"][P["tok"]]).sum(0) * 100])
        result[P["key"]] = {}
        for dk in P["doms"]:
            sol, b = P["sol"][dk], doms[dk][1]
            pat, btw = sol["pattern"], sol["between"]
            res = {"members": len(w), "eofs": sol["eofs"], "explained": round(sol["share"], 3),
                   "pattern": {"explained": round(pat["explained"], 3), "p": round(pat["p"], 4), "shown": pat["shown"]}}  # fmt: skip
            if pat["shown"]:
                sks = ["ea", "na"] if dk == "nh" else [dk] if dk in RC.SECTORS else []
                res["pattern"] |= {
                    "size": round(pat["size"], 2),
                    "z": round(pat["z"]),
                    "m": round(pat["m"], 1),
                    "members": {r["key"]: np.round(pat["pc"][mi == i], 2).tolist() for i, r in enumerate(ins)},
                }
                if sks:
                    res["pattern"]["ends"] = [
                        nearest_regimes(ref, mean[b][0] + e * pat["rz"], middle, sks) for e in (-1, 1)
                    ]
                lay[b][0].extend([f"{dk}.z", f"{dk}.m"])
                lay[b][1].extend([pat["rz"], pat["rm"] * 10])
                if "rt" in pat:
                    res["pattern"]["t"] = round(pat["t"], 1)
                    temp[0].append(f"{dk}.t")
                    temp[1].append(pat["rt"] * 100)
            if btw:
                res["between"] = {"share": round(btw["share"], 3), "chance": round(btw["chance"], 3),
                                  "p": round(btw["p"], 4), "shown": btw["shown"]}  # fmt: skip
            result[P["key"]][dk] = res
            log(f"  {P['key']} {dk}: {len(w)} members, {sol['eofs']} EOFs ({sol['share']:.0%}); main difference "
                f"{pat['explained']:.0%} of the spread, p {pat['p']:.3f}{', ' + format(pat['size'], '.2f') + ' sd' if pat['shown'] else ' (not shown)'}"
                + (f"; between the ensembles {btw['share']:.0%} (chance {btw['chance']:.0%}), p {btw['p']:.3f}"
                   f"{'' if btw['shown'] else ' (not shown)'}" if btw else ""))  # fmt: skip
        for bi, b in enumerate(P["z"]):  # each ensemble's own mean height less the four's, where it differs
            if not any(
                P["sol"][dk]["between"] and P["sol"][dk]["between"]["shown"] for dk in P["doms"] if doms[dk][1] == b
            ):
                continue
            rng = np.random.default_rng([SEED, pi, len(doms) + bi])
            z = P["z"][b]
            flat = z.reshape(len(w), -1)
            for i, r in enumerate(ins):
                sel = mi == i
                dz = (w[sel, None, None] * z[sel]).sum(0) / w[sel].sum() - mean[b][0]
                lay[b][0].append(f"{r['key']}.d")
                lay[b][1].append(np.where(differs(flat, w, sel, rng).reshape(dz.shape), dz, 0.0))
        layers, grids = list(lay["n"][0]), list(lay["n"][1])
        for blk, (names, gs) in (("sa", lay.get("s", ([], []))), ("sat", temp)):
            layers += [f"{blk}/{n}" for n in names]
            grids += gs
        P["bin"], P["layers"] = f"{P['key']}.bin", layers
        data = pack(*grids)
        (outdir / P["bin"]).write_bytes(data)
        nbytes += len(data)
    t_end = time.time()
    entry = {
        "version": 2,
        "stamp": stamp,
        "made": f"{made:%Y-%m-%dT%H:%MZ}",
        "runs": {
            r["key"]: {"cycle": r["cycle"], "init": r["init"], "drift_days": [int(x) for x in r["drift_days"]]}
            | ({"fine": True} if r["fine"] else {})  # its 2 m temperature is the finer one (save_t2m)
            for r in models
        },
        "windows": [
            {
                "key": P["key"],
                "days": P["days"],
                "dates": P["dates"],
                "models": [r["key"] for r in P["ins"]],
                "bin": P["bin"],
                "layers": P["layers"],
            }
            for P in per
            if P["kind"] == "window"
        ],
        "days": [
            {
                "key": P["key"],
                "day": P["days"][0],
                "date": P["dates"][0],
                "models": [r["key"] for r in P["ins"]],
                "bin": P["bin"],
                "layers": P["layers"],
            }
            for P in per
            if P["kind"] == "day"
        ],
        "domains": {k: v[0] for k, v in doms.items()},
        "grid": [NROW, LON.size],
        "blocks": {  # the grids of the layers named "<block>/...": rows from lat[0], columns from lon[0]
            "sa": {"grid": [LAT_S.size, LON_S.size], "lat": SA_LAT, "lon": SA_LON},
            "sat": {
                "grid": [T_CUT[0].stop - T_CUT[0].start, T_CUT[1].stop - T_CUT[1].start],
                "lat": SA_LAT,
                "lon": SA_LON,
            },
        },
        "results": result,
        "files": files,
        "rules": {"var_keep": VAR_KEEP, "p_eof": P_EOF, "p_models": P_MODELS, "fdr_q": FDR_Q},
        "seconds": round(t_end - t_start),
    }
    mpath = site / "assets/models/ensmaps_clusters.json"
    try:
        old = json.loads((manifest_in or mpath).read_text())
    except Exception:  # noqa: BLE001
        old = {}
    # the store keeps every update of the last RETAIN_MIN minutes and the newest older one (ensmaps.retained), so a page
    # still holding an older manifest (the deploy and the browsers' cache lag the store by minutes, and the four models'
    # updates can land minutes apart) never names a pruned file; every run's directory older than those goes too
    was = old.get("kept") or [{"files": f, "made": old["made"]} for f in (old.get("files"), old.get("previous")) if f]
    entry["kept"] = E.retained([{"files": files, "made": entry["made"]}, *was], "made", entry["made"])
    held = {k["files"] for k in entry["kept"]}
    drop = [k["files"] for k in was if k["files"] not in held]
    floor = min(k[len(DATA) + 1 :].split("/")[0] for k in held)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(entry, separators=(",", ":")))
    if lists:
        lists.mkdir(parents=True, exist_ok=True)
        (lists / "publish.txt").write_text(f"{files}\n")
        (lists / "prune.txt").write_text("".join(f"{x}\n" for x in drop))
        (lists / "floor.txt").write_text(f"{DATA}:{floor}\n")
    shown = sum(c["pattern"]["shown"] for c in cells)
    log(f"  {shown} of {len(cells)} patterns pass, {sum(b['shown'] for b in tested)} of {len(tested)} between-ensemble "
        f"shares; {len(per)} files, {nbytes / 1e6:.1f} MB -> {outdir}; {entry['seconds']} s with {workers} workers")  # fmt: skip
    return 0


# ── the climatological spread (offline, from the ERA5 store) ─────────────────────────────────────────────────────────
def build_sd(out: Path) -> None:
    """SD_FILE: per field, window length (WINDOW_DAYS), domain and day of the common year (1..365), the domain-mean
    standard deviation of the window-mean anomaly (against the ensmaps normals' curve), ERA5 1991-2020, all years' days
    within +-HALF days, area weighted (cos lat), on the store's 1.5-deg grid."""
    from scipy.ndimage import uniform_filter1d

    lat15, lon15_0 = R.LATU, (R.LONU + 360) % 360
    dom15 = {}
    for k, (_, b, la, lo) in domains().items():  # the same boxes on the 1.5-deg grid
        lat, lon = GRIDS[b]
        rows = (lat15 <= lat[la].max() + 1e-6) & (lat15 >= lat[la].min() - 1e-6)
        cl, lsel = (lon15_0 + 180) % 360 - 180, (lon[lo] + 180) % 360 - 180
        cols = (cl >= lsel.min() - 1e-6) & (cl <= lsel.max() + 1e-6) if k != "nh" else np.ones(R.LONU.size, bool)
        dom15[k] = (rows, cols)
    res = {}
    for field, (var, _, scale) in R.UPPER.items():
        N = R.Normals.upper(field)
        parts, doys = [], []
        for a, t in R.store_years(var, scale):
            parts.append((a - N.at(t + pd.Timedelta(hours=12))).astype(np.float32))
            doys.append(np.array([d.dayofyear - (1 if d.is_leap_year and d.month > 2 else 0) for d in t]))
        an, doy = np.concatenate(parts), np.concatenate(doys)
        cw = np.cos(np.deg2rad(lat15))
        for n in WINDOW_DAYS:
            wm = uniform_filter1d(an, n, axis=0, mode="nearest")  # centred n-day means
            for dk, (rows, cols) in dom15.items():
                sub = wm[:, rows][:, :, cols]
                w = cw[rows][:, None] * np.ones(cols.sum())
                sd = np.empty(365)
                for d in range(1, 366):
                    m = np.abs((doy - d + 182) % 365 - 182) <= HALF
                    sd[d - 1] = np.sqrt((sub[m].var(0) * w).sum() / w.sum())
                res[f"{field}_{n}_{dk}"] = sd.astype(np.float32)
                log(f"  {field} {n}-day {dk}: sd {sd.min():.2f}..{sd.max():.2f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **res)
    log(f"  -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sd")
    s.add_argument("--out", type=Path, default=SD_FILE)
    r = sub.add_parser("run")
    r.add_argument("--fields", type=Path, nargs="*", default=[])
    r.add_argument("--cycle", help="the start YYYYMMDDHH whose runs are pooled (the default: each model's newest)")
    r.add_argument("--site", type=Path, default=ROOT)
    r.add_argument("--lists", type=Path)
    r.add_argument("--manifest-in", type=Path)
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for the fits and the figures")
    a = ap.parse_args()
    if a.cmd == "sd":
        build_sd(a.out)
        return 0
    return run([p for p in a.fields if p.exists()], a.site, a.lists, a.manifest_in, a.workers, a.cycle)


if __name__ == "__main__":
    raise SystemExit(main())
