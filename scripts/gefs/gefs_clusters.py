#!/usr/bin/env python3
"""Ensemble scenario clustering of the GEFS members' weekly 500 hPa patterns - the GEPS page's cluster_geps.py ported to
the GEFS extended page (2026-09-26).

Not regime classification: no fixed centroids. For each sector and week the members' weekly-mean 500 hPa anomalies
(the daily 2.5 deg member fields de-drifted against the lead-matched GEFSv12 reforecast climatology and re-based to
1991-2020, gefs_patterns.member_anoms - the same field the GEPS page clusters; weekly = days 7k-6 .. 7k) are split into
k clusters by k-means (sqrt-cos-lat weighted, best of 12 restarts), each shown as its mean map with its member count.

The number of clusters is CHOSEN, not fixed (the idea of Ferranti & Corti 2011; the rotation null and decision rule are our own): for k = 2, 3, 4 the between-
cluster share of member spread is compared with a null - the members' deviations rotated in member space by random
orthogonal matrices (same spatial covariance, no grouping), re-clustered 100 times with the same restarts. Among the
k's that beat the 95th percentile of their null, the one with the largest margin is shown; if none does, the ensemble
is "one scenario with spread" and the k = 2 split is drawn faded. The 95th keeps the family-wise false-positive rate of
three tests near 14%. What the test can resolve with this ensemble's size is measured by build_gefs_patterns_hindcast.py
--cluster-power (synthetic ensembles of the GEFS member count drawn from observed weekly 500 hPa anomalies) and quoted
in the footnote from the calibration file. Each cluster mean is labelled with its nearest weather regime.

    python gefs_clusters.py --npz /tmp/gefs_work/gefs2_20260925.npz --date 20260925 --site . --cache /tmp/gefs_work
    -> assets/gefs/gefs_clusters_{ea,na}.webp, assets/gefs/data/gefs_clusters.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import warnings

import numpy as np
from scipy.cluster.vq import kmeans2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

warnings.filterwarnings("ignore", message="One of the clusters is empty")  # that restart just loses on inertia

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "regimes"))
import gefs_patterns as GP
import regime_core as RC
import scenario_sheet

KS = (2, 3, 4)
N_NULL = 100
NULL_PCT = 95
RESTARTS = 12
COLORS = ["#b4453c", "#2c5fa8", "#3f9b6a", "#c8781e"]  # regimes 1-4 (GEPS)


def _kmeans_ratio(Z, k, rng, restarts):
    best = None
    for _ in range(restarts):
        cen, lab = kmeans2(Z, k, minit="++", seed=rng.integers(1 << 30), iter=60)
        inertia = ((Z - cen[lab]) ** 2).sum()
        if best is None or inertia < best[1]:
            best = (lab, inertia)
    lab, inertia = best
    total = ((Z - Z.mean(0)) ** 2).sum()
    return lab, (1.0 - inertia / total if total > 0 else 0.0)


def cluster_week(X, w, seed=11, null=(N_NULL, NULL_PCT)):
    """X (members, lat, lon) -> (clusters shown, labels ordered by cluster size, significant,
    {k: (ratio, null pct), "shown": the k tested}). null: how many rotations, and the percentile to beat."""
    n = X.shape[0]
    D = (X * w).reshape(n, -1)
    U, sv, _vt = np.linalg.svd(D - D.mean(0), full_matrices=False)
    D = U * sv  # the members on their own axes: the same distances in far fewer numbers
    rng = np.random.default_rng(seed)
    tests, labs = {}, {}
    for k in KS:
        lab, ratio = _kmeans_ratio(D, k, rng, RESTARTS)
        ratios = []
        for _ in range(null[0]):
            Q, _r = np.linalg.qr(rng.standard_normal((n, n)))
            ratios.append(_kmeans_ratio(Q @ D, k, rng, RESTARTS)[1])
        tests[k] = (float(ratio), float(np.percentile(ratios, null[1])))
        labs[k] = lab
    sig = [k for k in KS if tests[k][0] > tests[k][1]]
    k_show, significant = (max(sig, key=lambda k: tests[k][0] - tests[k][1]), True) if sig else (KS[0], False)
    lab = labs[k_show]
    sizes = np.bincount(lab, minlength=k_show)
    order = [c for c in np.argsort(sizes)[::-1] if sizes[c] > 0]  # an empty cluster (rare) is dropped
    remap = {old: new for new, old in enumerate(order)}
    return len(order), np.array([remap[x] for x in lab]), significant, {**tests, "shown": k_show}


def scenarios(sec, lat, lon, members, weeks, regimes_on, days, tag="", null=(N_NULL, NULL_PCT)):
    """The clusters of each week. sec: a sector's daily member anomalies (days, M, lat, lon); regimes_on(w0, w1): the
    centroids and their names the week's scenarios are matched with, without the warming to `days`, each day's date
    (regime_core.Ref.circulation); the maps keep it, as anomalies against 1991-2020."""
    circulation = RC.Ref().circulation(sec, days)
    w = np.sqrt(np.cos(np.deg2rad(lat)))[:, None] * np.ones((1, lon.size))
    rows = []
    for wi, (w0, w1) in enumerate(weeks):
        cent, names = regimes_on(w0, w1)
        X = sec[w0 - 1 : w1].mean(0)  # (M, lat, lon)
        kc, lab, significant, tests = cluster_week(X, w, null=null)
        ratio, thr = tests[tests.pop("shown")]  # the tested k (kc < it only if a cluster emptied)
        clusters = []
        for c in range(kc):
            m = X[lab == c].mean(0)
            mw = (circulation[w0 - 1 : w1].mean(0)[lab == c].mean(0) * w).ravel()
            mw = mw - mw.mean()
            cors = []
            for k in range(len(cent)):
                cw = (cent[k] * w).ravel()
                cw = cw - cw.mean()
                cors.append(float(mw @ cw / (np.linalg.norm(mw) * np.linalg.norm(cw) + 1e-9)))
            kb = int(np.argmax(cors))
            clusters.append(
                dict(
                    n=int((lab == c).sum()),
                    mean=m,
                    regime=kb,
                    regime_name=names[kb],
                    r=cors[kb],
                    members=[str(x) for x in np.asarray(members)[lab == c]],
                )
            )
        rows.append(
            dict(
                week=wi + 1,
                w0=w0,
                w1=w1,
                k=kc,
                ratio=ratio,
                thr=thr,
                noise=not significant,
                tests=tests,
                ens=X.mean(0),
                clusters=clusters,
                lab=lab,
            )
        )
        print(
            f"  {tag} week {wi + 1}: k={kc} sizes "
            + "/".join(str(c["n"]) for c in clusters)
            + " · "
            + " ".join(f"k{k}:{t[0] * 100:.0f}%/{t[1] * 100:.0f}%" for k, t in tests.items())
            + ("  one scenario" if not significant else f"  {kc} SCENARIOS")
            + "  "
            + ", ".join(f"{c['regime_name']} r{c['r']:+.2f}" for c in clusters),
            flush=True,
        )
    return rows


def draw(rows, spec, lat, lon, base, out: Path, model: str, reference: str) -> None:
    GP.save_webp(scenario_sheet.draw(rows, spec, lat, lon, base, model, reference, COLORS, GP.TEST_NOTE), out)
    print(f"  {out.name}", flush=True)


def record(rows, spec) -> dict:
    """What the sheet shows, for the page's data file."""
    return {
        "label": spec["label"],
        "weeks": [
            dict(
                week=r["week"],
                w0=r["w0"],
                w1=r["w1"],
                k=r["k"],
                distinct=not r["noise"],
                tests={str(k): [round(t[0], 3), round(t[1], 3)] for k, t in r["tests"].items()},
                clusters=[
                    dict(n=c["n"], regime=c["regime_name"], r=round(c["r"], 2), members=c["members"])
                    for c in r["clusters"]
                ],
            )
            for r in rows
        ],
    }


def main() -> int:
    ap = GP.common_args(argparse.ArgumentParser())
    a = ap.parse_args()
    base, out, data, _runs, _cache, ref, clim, z = GP.setup(a)
    if clim is None:
        print("no daily reforecast climatology: clusters skipped")
        return 0
    season = GP.season_of(base.month)
    n_members = len(z["members"])
    days = GP.valid_days(base)
    z500 = GP.member_anoms(z, base, ref, {"zg500": clim["zg500"]})["zg500"]  # (35, M, 73, 144)
    js = {
        "cycle": a.date,
        "season": season,
        "k_tested": list(KS),
        "null_pct": NULL_PCT,
        "n_null": N_NULL,
        "n_members": n_members,
        "generated": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"),
        "valid_convention": "day d valid on init + (d - 1)",
        "test": bool(GP.TEST_NOTE),
        "sectors": {},
    }
    for sk, spec in GP.SECTORS.items():
        sec, lat, lon = GP.sector_cut(z500, spec)
        cent, _, _ = ref.centroids(sk, season)
        names = [ref.regime_name(sk, season, k) for k in range(GP.K)]
        rows = scenarios(sec, lat, lon, z["members"], GP.WEEKS, lambda _w0, _w1, c=cent, n=names: (c, n), days, sk)
        draw(
            rows,
            spec,
            lat,
            lon,
            base,
            out / f"gefs_clusters_{sk}.webp",
            "GEFS",
            "Anomalies against the GEFSv12 reforecast climatology at the same lead, carried to 1991–2020.",
        )
        js["sectors"][sk] = record(rows, spec)
    (data / "gefs_clusters.json").write_text(json.dumps(js))
    return 0


if __name__ == "__main__":
    sys.exit(main())
