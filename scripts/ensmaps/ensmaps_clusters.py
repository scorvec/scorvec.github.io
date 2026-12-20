#!/usr/bin/env python3
"""The four ensembles' main uncertainty in 500 hPa height and sea-level pressure for ens-anomalies.html: the members of
the IFS-ENS, AIFS-ENS, GEFS and GEPS runs from one start (00 or 12Z) pooled on the same valid dates, the one pattern
that most of their differences follow, and how much of their spread lies between the ensembles. No download: each
ensmaps job leaves its members' 2.5-deg anomalies of a 00 or 12Z run in the Actions cache (save_fields, from ensmaps.py),
and `run` takes the runs of the start given (--cycle: the workflow passes the newest start all four hold), or each
model's newest.

  fields    each member's daily-mean 500 hPa height and sea-level pressure anomaly against the ensmaps 1991-2020 normals,
            on the 2.5-deg NCEP grid 20-90N (regime_core.box25); the pressure anomaly is 0 where the model's ground is
            above 1500 m. A model's lead-dependent drift is removed by the regimes' rule (regimes_ecmwf), on these
            fields: the archive of its 00Z runs' ensemble-mean anomalies (DRIFT_KEEP runs, the Actions cache), lead-L
            forecast less the day-1 forecast of the run started on its valid day, shrunk n / (n + 10), at the leads with
            >= 10 verified runs
  periods   by VALID date from the newest run's first full day: the windows days 3-5, 6-10 and 11-15, each the mean over
            its days, cut to the days every model in it holds (a model holding fewer than 3 of them is left out of the
            window), and each day 1..DAYS_MAX, its daily mean, from the models holding it
  domains   regime_core's two sector boxes (Euro-Atlantic, North America and Pacific) and the hemisphere 20-90N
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
            largest height and pressure differences inside the domain) and the regime nearest each of those two ends
            (pattern correlation of the end's 500 hPa anomaly with regime_core's centroids of the season, "no regime"
            below 0.25)
  between   the share of the members' whole spread (about the four-ensemble mean, in its own EOFs holding VAR_KEEP of
            it) that lies between the ensembles' means, against the
            same share with the members dealt to the ensembles at random (N_NULL deals: its mean, and p the share of
            deals at or above the members' own); Benjamini-Hochberg at P_MODELS over the update. Where it passes, each
            ensemble's mean 500 hPa height less the four-ensemble mean, kept at the points where it differs (N_PERM
            random member sets of its size, Benjamini-Hochberg at FDR_Q over the points) and 0 elsewhere
  store     one file of 16-bit grids per period, drawn by the page: the four-ensemble mean of both fields, then what
            passed (the manifest lists a file's layers); each update in DATA/<the newest run's cycle>/<update time>. The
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
WINDOW_DAYS = (1, 3, 4, 5)  # the periods' lengths the SD table holds: a day, the windows
HALF = 15  # +- days of the time of year
WINDOWS = (("d3_5", 3, 5), ("d6_10", 6, 10), ("d11_15", 11, 15))
DAYS_MAX = 16  # the days taken one by one (GEFS and GEPS hold the 16th)
VAR_KEEP = 0.80  # the EOFs kept: this share of the members' spread
P_EOF = 0.10  # the main difference's test of its leading EOF against the second, false discovery rate over an update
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
    """{key: (label, row mask over LAT, column mask over LON)}: the regimes' sector boxes and the hemisphere."""
    import regime_core as RC

    lat, lon180 = LAT, (LON + 180) % 360 - 180
    out = {"nh": ("Northern Hemisphere", np.ones(LAT.size, bool), np.ones(LON.size, bool))}
    for sk, spec in RC.SECTORS.items():
        la = (lat <= spec["lat"][0] + 1e-6) & (lat >= spec["lat"][1] - 1e-6)
        lo = (lon180 >= spec["lon"][0] - 1e-6) & (lon180 <= spec["lon"][1] + 1e-6)
        out[sk] = (spec["label"], la, lo)
    return out


def bilinear25(coef: np.ndarray) -> np.ndarray:
    """(k, LATU, LONU) curves on the store's 1.5-deg grid (columns from 180W) -> (k, NROW, 144) on this grid."""
    from scipy.ndimage import map_coordinates

    rows = np.broadcast_to(((R.LATU[0] - LAT) / 1.5)[:, None], (NROW, LON.size)).ravel()
    cols = np.broadcast_to((((LON - R.LONU[0]) % 360) / 1.5)[None], (NROW, LON.size)).ravel()
    out = np.empty((coef.shape[0], NROW, LON.size), np.float32)
    for k, c in enumerate(coef):
        w = np.concatenate([c, c[:, :1]], axis=1).astype(np.float64)
        out[k] = map_coordinates(w, [rows, cols], order=1, mode="nearest").reshape(NROW, LON.size)
    return out


def normals25(field: str) -> R.Normals:
    N = R.Normals.upper(field)
    return R.Normals(bilinear25(N.coef), LAT, LON, N.meta)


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
            acc[L] += f[L] - runs[v][0]
            n[L] += 1
    drift = np.zeros(mean.shape, np.float32)
    use = [L for L in range(min(DRIFT_DAYS, mean.shape[0])) if n[L] >= DRIFT_MIN]
    for L in use:
        drift[L] = n[L] / (n[L] + DRIFT_K) * acc[L] / n[L]
    return drift, [L + 1 for L in use]


def save_fields(out: Path, mod, cycle: str, init, days: list, Z25, M25, ok, high25, drift_path: Path | None) -> None:
    """The members' 500 hPa height and sea-level pressure anomalies on the 2.5-deg grid 20-90N for the clusters, drift
    removed where the rule allows; float16."""
    dates = [d for d, _ in days]
    t = [d + pd.Timedelta(hours=12) for d in dates]
    Nz, Nm = normals25("z500"), normals25("msl")
    z = Z25[:, :, :NROW] - np.stack([Nz.at([x])[0] for x in t])[None]
    m = M25[:, :, :NROW] - np.stack([Nm.at([x])[0] for x in t])[None]
    m[:, :, high25[:NROW]] = 0.0
    full = ok.all(1)
    with np.errstate(invalid="ignore"):
        mean = np.stack([np.nanmean(z[full], 0), np.nanmean(m[full], 0)], axis=1)  # (days, 2, rows, lon)
    drift, used = update_drift(drift_path, dates[0].date(), cycle, mean)
    z -= drift[None, :, 0]
    m -= drift[None, :, 1]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        model=mod.key,
        cycle=cycle,
        init=f"{init:%Y-%m-%dT%H}:00Z",
        valid=np.array([f"{d:%Y-%m-%d}" for d in dates]),
        z=z.astype(np.float16),
        m=m.astype(np.float16),
        ok=ok,
        high=high25[:NROW],
        drift_days=np.array(used, int),
    )
    log(f"  cluster fields: {out} ({out.stat().st_size / 1e6:.1f} MB); drift removed on days {used or 'none yet'}")


# ── the main uncertainty ────────────────────────────────────────────────────────────────────────────────────────────────────────
def load(paths: list[Path], cycle: str | None = None) -> list[dict]:
    """Each model's run in the fields given: the newest, or the one from `cycle` (a file from another start is left
    out, so the runs pooled share one start)."""
    runs = {}
    for p in paths:
        with np.load(p) as z:
            r = {k: z[k] for k in z.files}
        key = str(r["model"])
        r["key"], r["cycle"], r["init"] = key, str(r["cycle"]), str(r["init"])
        if cycle and r["cycle"] != cycle:
            log(f"  {LABEL[key]} {r['cycle']} left out: not from the {cycle} start")
            continue
        r["valid"] = [str(v) for v in r["valid"]]
        if key not in runs or r["cycle"] > runs[key]["cycle"]:
            runs[key] = r
    return [runs[k] for k in MODEL_ORDER if k in runs]


def window_dates(models: list[dict], a: int, b: int) -> tuple[list[str], list[dict]]:
    """The window's dates (days a..b from the newest first day, cut to what every model in it holds) and its models."""
    first = max(r["valid"][0] for r in models)
    t0 = dt.date.fromisoformat(first)
    want = [f"{t0 + dt.timedelta(days=d - 1):%Y-%m-%d}" for d in range(a, b + 1)]
    ins = [r for r in models if sum(d in r["valid"] for d in want) >= 3]
    dates = [d for d in want if all(d in r["valid"] for r in ins)]
    if len(dates) < 3:
        return [], []
    return dates, ins


def members(ins: list[dict], dates: list[str]):
    """(model index, member index, z (N, NROW, 144), m, weights (N,)) of the members complete on every date."""
    mi, ii, zs, ms, ws = [], [], [], [], []
    for k, r in enumerate(ins):
        cols = [r["valid"].index(d) for d in dates]
        full = np.flatnonzero(r["ok"][:, cols].all(1))
        mi += [k] * full.size
        ii += list(full)
        zs.append(r["z"][full][:, cols].astype(np.float32).mean(1))
        ms.append(r["m"][full][:, cols].astype(np.float32).mean(1))
        ws.append(np.full(full.size, 1.0 / (len(ins) * max(full.size, 1))))
    return np.array(mi), np.array(ii), np.concatenate(zs), np.concatenate(ms), np.concatenate(ws)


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
    _, la, lo = domains()[dk]
    w = np.sqrt(np.cos(np.deg2rad(LAT[la])))[:, None]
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
    _, S, Vt = np.linalg.svd(np.sqrt(W)[:, None] * D, full_matrices=False)
    var = S**2
    share = np.cumsum(var) / var.sum()
    r = int(np.searchsorted(share, keep) + 1)
    return D @ Vt[:r].T, var[:r], float(share[r - 1])


def nearest_regimes(ref, zc: np.ndarray, season: str, sks: list[str]) -> dict:
    """{sector: (name, r)}: the regime_core centroid (ref, a regime_core.Ref) nearest the cluster's mean 500 hPa anomaly;
    "no regime" below 0.25."""
    import regime_core as RC

    g = np.full((73, 144), np.nan)
    g[:NROW] = zc
    out = {}
    for sk in sks:
        sec, _, _ = RC.sector_cut(g, RC.SECTORS[sk])
        lab, corr = ref.classify(sec[None], sk, season)
        out[sk] = {"name": ref.name(sk, season, int(lab[0])), "r": round(float(corr[0]), 2)}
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
        ins = [r for r in models if d in r["valid"]]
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
    share, p, size, the two fields' change per member standard deviation along it and each member's place on it) and
    the between-ensemble share of the spread}."""
    z, m, w, mi, dates, nm = (job[k] for k in ("z", "m", "w", "mi", "dates", "nm"))
    W = w / w.sum()
    out = {}
    for d, dk in enumerate(job["doms"]):
        rng = np.random.default_rng([SEED, job["seed"], d])
        _, la, lo = domains()[dk]
        cos = np.cos(np.deg2rad(LAT[la]))
        X = vectors(z, m, dk, dates)
        own = np.stack([X[mi == i].mean(0) for i in range(nm)])  # each ensemble's mean: the models' part, kept apart
        Y, var, share = pca(X - own[mi], w)
        pat = main_pattern(Y, w, var, share, rng)
        pc = Y[:, 0] / np.sqrt(var[0])  # the members along the pattern, in their within-ensemble standard deviations
        rz, rm = (
            ((W * pc)[:, None, None] * (f - np.stack([f[mi == i].mean(0) for i in range(nm)])[mi])).sum(0)
            for f in (z, m)
        )
        # a member's place counts its ensemble's offset too: the ensemble's mean less the four's, along the pattern
        eof = (W * Y[:, 0]) @ (X - own[mi]) / var[0]
        pc = pc + ((own - own.mean(0)) @ eof / np.sqrt(var[0]))[mi]
        if (rz[la][:, lo] * cos[:, None]).sum() < 0:  # signed so the domain's mean height rises along it
            pc, rz, rm = -pc, -rz, -rm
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
        mi, _, z, m, w = members(P["ins"], P["dates"])
        P.update(w=w, mi=mi, z=z, m=m)
        jobs.append({"seed": pi, "z": z, "m": m, "w": w, "mi": mi, "dates": P["dates"], "nm": len(P["ins"]),
                     "doms": list(doms)})  # fmt: skip
    with ProcessPoolExecutor(max(1, min(workers, len(jobs)))) as ex:
        for P, sol in zip(per, ex.map(solve, jobs), strict=True):
            P["sol"] = sol
    # one update's tests together: the patterns', then the ensembles' shares of the spread
    cells = [P["sol"][dk] for P in per for dk in doms]
    for c, ok in zip(cells, benjamini_hochberg([c["pattern"]["p"] for c in cells], alpha=P_EOF), strict=True):
        c["pattern"]["shown"] = bool(ok)
    tested = [c["between"] for c in cells if c["between"]]
    for b, ok in zip(tested, benjamini_hochberg([b["p"] for b in tested], alpha=P_MODELS), strict=True):
        b["shown"] = bool(ok)

    ref = RC.Ref()
    result, nbytes = {}, 0
    for pi, P in enumerate(per):
        ins, dates, z, w, mi = P["ins"], P["dates"], P["z"], P["w"], P["mi"]
        season = RC.season_of_date(dt.date.fromisoformat(dates[len(dates) // 2]))
        W = w / w.sum()
        gz, gm = (W[:, None, None] * z).sum(0), (W[:, None, None] * P["m"]).sum(0)
        layers, grids = ["z", "m"], [gz, gm * 10]  # metres, tenths of a hectopascal
        result[P["key"]] = {}
        for dk in doms:
            sol = P["sol"][dk]
            pat, btw = sol["pattern"], sol["between"]
            res = {"members": len(w), "eofs": sol["eofs"], "explained": round(sol["share"], 3),
                   "pattern": {"explained": round(pat["explained"], 3), "p": round(pat["p"], 4), "shown": pat["shown"]}}  # fmt: skip
            if pat["shown"]:
                sks = ["ea", "na"] if dk == "nh" else [dk]
                res["pattern"] |= {
                    "size": round(pat["size"], 2),
                    "z": round(pat["z"]),
                    "m": round(pat["m"], 1),
                    "ends": [nearest_regimes(ref, gz + s * pat["rz"], season, sks) for s in (-1, 1)],
                    "members": {r["key"]: np.round(pat["pc"][mi == i], 2).tolist() for i, r in enumerate(ins)},
                }
                layers += [f"{dk}.z", f"{dk}.m"]
                grids += [pat["rz"], pat["rm"] * 10]
            if btw:
                res["between"] = {"share": round(btw["share"], 3), "chance": round(btw["chance"], 3),
                                  "p": round(btw["p"], 4), "shown": btw["shown"]}  # fmt: skip
            result[P["key"]][dk] = res
            log(f"  {P['key']} {dk}: {len(w)} members, {sol['eofs']} EOFs ({sol['share']:.0%}); main difference "
                f"{pat['explained']:.0%} of the spread, p {pat['p']:.3f}{', ' + format(pat['size'], '.2f') + ' sd' if pat['shown'] else ' (not shown)'}"
                + (f"; between the ensembles {btw['share']:.0%} (chance {btw['chance']:.0%}), p {btw['p']:.3f}"
                   f"{'' if btw['shown'] else ' (not shown)'}" if btw else ""))  # fmt: skip
        if any(P["sol"][dk]["between"] and P["sol"][dk]["between"]["shown"] for dk in doms):
            rng = np.random.default_rng([SEED, pi, len(doms)])
            flat = z.reshape(len(w), -1)
            for i, r in enumerate(ins):  # each ensemble's own mean height less the four's, where it differs
                sel = mi == i
                dz = (w[sel, None, None] * z[sel]).sum(0) / w[sel].sum() - gz
                layers.append(f"{r['key']}.d")
                grids.append(np.where(differs(flat, w, sel, rng).reshape(dz.shape), dz, 0.0))
        P["bin"], P["layers"] = f"{P['key']}.bin", layers
        (outdir / P["bin"]).write_bytes(pack(*grids))
        nbytes += 2 * gz.size * len(grids)
    t_end = time.time()
    entry = {
        "version": 2,
        "stamp": stamp,
        "made": f"{made:%Y-%m-%dT%H:%MZ}",
        "runs": {
            r["key"]: {"cycle": r["cycle"], "init": r["init"], "drift_days": [int(x) for x in r["drift_days"]]}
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

    north = R.LATU >= 19.9
    lat15, lon15_0 = R.LATU[north], (R.LONU + 360) % 360
    dom15 = {}
    for k, (_, la, lo) in domains().items():  # the same boxes on the 1.5-deg grid
        rows = (lat15 <= LAT[la].max() + 1e-6) & (lat15 >= LAT[la].min() - 1e-6)
        cl, lsel = (lon15_0 + 180) % 360 - 180, (LON[lo] + 180) % 360 - 180
        cols = (cl >= lsel.min() - 1e-6) & (cl <= lsel.max() + 1e-6) if k != "nh" else np.ones(R.LONU.size, bool)
        dom15[k] = (rows, cols)
    res = {}
    for field, (var, _, scale) in R.UPPER.items():
        N = R.Normals.upper(field)
        parts, doys = [], []
        for a, t in R.store_years(var, scale):
            parts.append((a[:, north] - N.at(t + pd.Timedelta(hours=12))[:, north]).astype(np.float32))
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
