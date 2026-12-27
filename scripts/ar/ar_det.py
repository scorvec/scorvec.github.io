#!/usr/bin/env python3
"""Deterministic IVT, days 1-7, four models: ECMWF AIFS single, the ECMWF IFS control, NCEP GFS, ECCC GDPS.

Every model's IVT is computed here from q, u and v on the pressure levels it publishes (arlib.integrate: 1000-300 hPa,
trapezoidal in p, below-ground levels dropped by surface pressure), 6-hourly from the analysis to +168 h:

    AIFS / IFS  1000 925 850 700 600 500 400 300            (the open data's levels in that range)
    GFS         1000 975 950 925 900 850 ... 350 300         (17 levels, every 25/50 hPa)
    GDPS        1000 985 970 950 925 900 875 850 ... 300     (19 levels)

The IFS control runs twice a cycle: at 0.25 deg with the others, then (--resol 0p1) on its 0.1-degree grid
(interpolated by ECMWF from the model's ~9 km octahedral grid), which reaches the mirror ~2 h later; the IVT, the maps
and the coastline series are then on that grid.

Per model (one job each in ar-det.yml):
    python ar_det.py model --model gfs --date 20261007 --time 00 --work /tmp/ard
    python ar_det.py model --model ifs --resol 0p1 --date 20261007 --time 00 --work /tmp/ard
        -> assets/ar/anim/det_<model>_{pac,na,wc}/F00..F28.webp   the IVT loops (three regions, arlib.DOMAINS)
           assets/ar/det_coast_<model>.webp                      IVT along the coast, latitude against time
           <work>/det_<model>.json                               the manifest part (frames, AR-scale ranks at the
                                                                 coastal points, levels, bytes, runtime)
           <work>/track/ar-det-<model>_<init>.npz                the coast's IVT and rivers, for the track record
                                                                 (ar_track.py; ar-det.yml files it in the database)
The atmospheric rivers (ardetect) are found on the ensembles' 0.5-degree grid, sampled from the model's own, at every
step: the maps outline them, and the AR-scale ranks at the coastal points count only the times a point is in one.
Then once:
    python ar_det.py combine --work /tmp/ard        -> assets/ar/anim/ar_det_manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ar_track as TR
import ardetect as ARD
import arlib as A

SITE = Path(os.environ.get("SST_SITE_ROOT", HERE.parents[1]))
ANIM = SITE / "assets" / "ar" / "anim"
MANIFEST = ANIM / "ar_det_manifest.json"
STEPS = tuple(range(0, 169, 6))
MAX_AGE_H = 30  # a model missing this cycle keeps its previous run on the page this long


def _frame_label(init, h):
    t = init + pd.Timedelta(hours=h)
    return ("analysis" if h == 0 else f"+{h} h") + f" · {t:%a %d %b %HZ}"


# fields shared with the forked render workers
_R: dict = {}


def _render(job):
    k, dom_key = job
    R = _R
    dom = A.DOMAINS[dom_key]
    m = A.MODELS[R["model"]]
    h = STEPS[k]
    out = R["dirs"][dom_key] / f"F{k:02d}.webp"
    t = R["init"] + pd.Timedelta(hours=h)
    head = (
        f"{m['label']} · run {R['init']:%-d %b %HZ}",
        f"Water vapour transport, {t:%a %-d %b %HZ}",
        f"{'Analysis' if h == 0 else f'+{h} h'}. Blue outline: atmospheric rivers. Arrows where transport is 250 or more. Thin lines: sea-level pressure, 4 hPa.",
    )
    A.ivt_frame(
        out,
        R["lat"],
        R["lon"],
        R["ivt"][k],
        R["ivte"][k],
        R["ivtn"][k],
        dom,
        head,
        msl=R["msl"][k],
        ar=(ARD.LAT, ARD.LON, R["ar"][k]),
    )
    return dom_key, k, out.stat().st_size


def coast_figure(out, m, init, valid, cser, tl):
    """Coastline IVT, latitude x time (the deterministic landfall chart)."""
    import matplotlib.pyplot as plt

    cm, nm = A.ivt_cmap()
    t = pd.DatetimeIndex(valid)
    fig, ax = A.coast_axes(
        f"{m['label']} · run {init:%-d %b %HZ}",
        "Water vapour transport at the West Coast, days 1–7",
        "Every 6 hours, by latitude. An atmospheric river needs 250 or more. Lines at 250, 500, 750 and 1000.",
        7,
    )
    pm = ax.pcolormesh(t, tl, np.where(cser >= A.IVT_LEV[0], cser, np.nan).T, cmap=cm, norm=nm, shading="nearest")
    cs = ax.contour(t, tl, cser.T, levels=[250, 500, 750, 1000], colors="#1f2328", linewidths=[0.8, 1.1, 1.4, 1.7])
    ax.clabel(cs, fmt="%d", fontsize=9)
    A.colour_bar(fig, pm, A.IVT_LEV, "Integrated vapour transport, kg m⁻¹ s⁻¹", "max")
    fig.savefig(out, dpi=A.MAP_DPI, pil_kwargs={"quality": 80, "method": 6})
    plt.close(fig)


def run_model(model, date, hh, work: Path, procs: int, wait_min: float, resol: str = "0p25"):
    from rangefetch import RESOL_LABEL

    t0 = time.time()
    init = pd.Timestamp(f"{date}T{hh}:00")
    m = A.MODELS[model]
    if resol != "0p25" and model != "ifs":
        raise SystemExit(f"only the IFS control has a {resol} run")
    grid = RESOL_LABEL[resol] if model == "ifs" else m["res"]
    print(f"== {m['label']} {date} {hh}Z, {grid}, {len(STEPS)} steps to +{STEPS[-1]} h", flush=True)
    ivt, ivte, ivtn, msl, lat, lon = [], [], [], [], None, None
    sub8 = []  # GFS/GDPS: IVT on the ECMWF 8-level subset, for the level-bias check
    t_end = time.time() + 60 * wait_min
    for h in STEPS:
        while True:
            d = A.read_step(model, date, hh, h, resol)
            if d is not None or time.time() > t_end:
                break
            print(f"  +{h} h not published yet; waiting", flush=True)
            time.sleep(120)
        if d is None:
            raise SystemExit(f"{model} {date} {hh}Z +{h} h is not published: cycle left partial (nothing written)")
        if d["ps"] is None:
            raise SystemExit(f"{model} +{h} h: no surface pressure")
        # screens: q in kg/kg, winds plausible, surface pressure in Pa
        qx, ux = float(np.nanmax(d["q"])), float(np.nanmax(np.abs(d["u"])))
        psm = float(np.nanmedian(d["ps"]))
        if not (0.005 < qx < 0.05) or not (5 < ux < 150) or not (50000 < psm < 105000):
            raise SystemExit(
                f"{model} +{h} h fails the range screen: max q {qx:.4f}, max |u| {ux:.0f}, median ps {psm:.0f}"
            )
        mag, e, n = A.ivt_of(d)
        if model in ("gfs", "gdps"):
            sub8.append(A.ivt_of(d, A.ECMWF_LEVELS)[0])
        ivt.append(mag)
        ivte.append(e)
        ivtn.append(n)
        msl.append(d["msl"])
        lat, lon = d["lat"], d["lon"]
        if h % 24 == 0:
            print(f"  +{h:3d} h  max IVT {np.nanmax(mag):6.0f}  ({time.time() - t0:.0f}s)", flush=True)
    levels = list(d["levels"])
    t_fetch = time.time() - t0
    ivt = np.stack(ivt)
    ivte = np.stack(ivte)
    ivtn = np.stack(ivtn)
    msl = np.stack(msl)
    valid = [init + pd.Timedelta(hours=h) for h in STEPS]

    # ── level-set bias (GFS, GDPS): full set vs the ECMWF 8 levels, over IVT >= 250 points ──
    lvl_bias = None
    if sub8:
        s8 = np.stack(sub8)
        ok = ivt >= 250
        lvl_bias = {
            "n": int(ok.sum()),
            "median_ratio_8lev_to_full": round(float(np.median(s8[ok] / ivt[ok])), 4),
            "mean_diff": round(float(np.mean(s8[ok] - ivt[ok])), 1),
            "p10_ratio": round(float(np.percentile(s8[ok] / ivt[ok], 10)), 4),
            "p90_ratio": round(float(np.percentile(s8[ok] / ivt[ok], 90)), 4),
        }
        print(f"  8-level vs {len(levels)}-level IVT where >= 250: {lvl_bias}", flush=True)

    # ── atmospheric rivers: ardetect's objects on the 0.5-deg detection grid (the ensembles' grid), every step ──
    i5 = A.nearest_idx(lat, ARD.LAT)
    j5 = A.nearest_idx(lon, ARD.LON)
    ar = np.stack(
        [
            ARD.objects(ivt[k][np.ix_(i5, j5)], ivte[k][np.ix_(i5, j5)], ivtn[k][np.ix_(i5, j5)], ARD.LAT, ARD.LON)
            for k in range(len(STEPS))
        ]
    )
    near = ARD.near(ar)  # a coastal point counts as in a river within a cell of one
    print(f"  AR objects: {ar.mean():.2%} of the detection grid", flush=True)

    # ── frames ──
    dirs = {k: ANIM / f"det_{model}_{k}" for k in A.DOMAINS}
    for dd in dirs.values():
        dd.mkdir(parents=True, exist_ok=True)
        for f in dd.glob("F*.webp"):
            f.unlink()
    _R.update(
        model=model,
        init=init,
        levels=levels,
        res=grid,
        lat=lat,
        lon=lon,
        ivt=ivt,
        ivte=ivte,
        ivtn=ivtn,
        msl=msl,
        ar=ar,
        dirs=dirs,
    )
    jobs = [(k, dk) for k in range(len(STEPS)) for dk in A.DOMAINS]
    t1 = time.time()
    import multiprocessing as mp

    A.warm_features()
    with mp.get_context("fork").Pool(procs) as pool:
        res = pool.map(_render, jobs, chunksize=2)
    t_render = time.time() - t1
    frames = {dk: [] for dk in A.DOMAINS}
    for dk, k, _ in sorted(res, key=lambda r: (r[0], r[1])):
        frames[dk].append(
            {
                "idx": k,
                "file": f"F{k:02d}.webp",
                "date": valid[k].strftime("%Y-%m-%d"),
                "label": _frame_label(init, STEPS[k]),
            }
        )

    # ── coastal transect ──
    tl, tlon = A.transect()
    ii = A.nearest_idx(lat, tl)
    jj = A.nearest_idx(lon, tlon)
    cser = ivt[:, ii, jj]  # (step, transect)
    cp = A.coast_points()
    pi, pj = A.nearest_idx(lat, [p[0] for p in cp]), A.nearest_idx(lon, [p[1] for p in cp])
    p5, t5 = ARD.cells([p[0] for p in cp], [p[1] for p in cp]), ARD.cells(tl, tlon)
    in_pts, in_tr = near[:, p5[0], p5[1]], near[:, t5[0], t5[1]]
    TR.save(
        work / "track",
        f"det-{model}",
        init,
        STEPS,
        ivt[:, pi, pj],
        in_pts,
        cser,
        in_tr,
        resol=resol,
    )
    pts = []
    for k, (la, _, nm) in enumerate(cp):
        i, j = int(pi[k]), int(pj[k])
        # the AR scale counts only the times the point is in a river
        s = np.where(in_pts[:, k], ivt[:, i, j], 0.0)
        rk, pk, du, i0 = A.ar_rank(s)
        pts.append(
            {
                "lat": la,
                "lon": round(float(lon[j]) - 360.0, 2),
                "name": nm,
                "rank": rk,
                "peak": round(pk),
                "dur_h": du,
                "onset": (None if i0 is None else valid[i0].strftime("%Y-%m-%dT%HZ")),
                "daily": A.daily_ranks(s, valid),
            }
        )
    coast_figure(SITE / "assets" / "ar" / f"det_coast_{model}.webp", m, init, valid, cser, tl)
    nbytes = {dk: A.dir_bytes(dirs[dk]) for dk in A.DOMAINS}
    part = {
        "model": model,
        "label": m["label"],
        "short": m["short"],
        "init": init.strftime("%Y-%m-%dT%HZ"),
        "levels": levels,
        "res": grid,
        "resol": resol,
        "src": m["src"] + ("" if resol == "0p25" else f" {resol}"),
        "steps": list(STEPS),
        "level_bias": lvl_bias,
        "points": pts,
        "frames": frames,
        "bytes_frames": nbytes,
        "download": A.LEDGER.report(),
        "runtime_s": {"fetch": round(t_fetch), "render": round(t_render), "total": round(time.time() - t0)},
        "max_ivt": round(float(np.nanmax(ivt))),
    }
    (work / f"det_{model}.json").write_text(json.dumps(part, indent=1))
    import resource

    part["peak_rss_MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    (work / f"det_{model}.json").write_text(json.dumps(part, indent=1))
    print(
        f"== {model}: peak RSS {part['peak_rss_MB']} MB, fetch {t_fetch:.0f}s, render {t_render:.0f}s, frames {sum(nbytes.values()) / 1e6:.1f} MB, "
        f"download {A.LEDGER.report()}",
        flush=True,
    )


def combine(work: Path):
    """Merge the per-model parts into ar_det_manifest.json. A model that did not run keeps its entry (its frames stay
    on the branch) while its run is at most MAX_AGE_H hours older than this run's newest. Every model whose run is
    older than the newest on the page is flagged stale (a GDPS run published first leaves the others flagged until
    their runs of that cycle arrive)."""
    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    parts = {p.stem.split("_", 1)[1]: json.loads(p.read_text()) for p in sorted(work.glob("det_*.json"))}
    if not parts:
        raise SystemExit("no model parts to combine")

    def init_of(e):
        return pd.Timestamp(e["init"].replace("Z", ""))

    newest = max(init_of(p) for p in parts.values())
    regions, models = {}, {}
    for model in A.MODELS:
        if model in parts:
            p = parts[model]
            models[model] = {
                k: p[k]
                for k in ("label", "short", "init", "levels", "res", "resol", "src", "level_bias", "max_ivt", "points")
            }
            for dk, fr in p["frames"].items():
                regions[f"det_{model}_{dk}"] = {"label": f"{p['short']} · {A.DOMAINS[dk]['label']}", "frames": fr}
        elif model in old.get("models", {}):
            om = old["models"][model]
            age = (newest - init_of(om)) / pd.Timedelta(hours=1)
            if age <= MAX_AGE_H:
                models[model] = dict(om)
                for dk in A.DOMAINS:
                    r = old["regions"].get(f"det_{model}_{dk}")
                    if r:
                        regions[f"det_{model}_{dk}"] = r
                print(f"  {model}: not run here; keeping its {om['init']} run", flush=True)
            else:
                print(f"  {model}: not run here and its last run is {age:.0f} h old: dropped from the page", flush=True)
    newest = max(init_of(m) for m in models.values())
    for m in models.values():
        m["stale"] = bool(init_of(m) < newest)
    doc = {
        "ver": int(time.time()),
        "default": "det_aifs_pac",
        "cycle": newest.strftime("%Y-%m-%dT%HZ"),
        "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "models": models,
        "regions": regions,
        "steps_h": list(STEPS),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {MANIFEST} ({len(regions)} loops, models {sorted(models)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("model")
    a1.add_argument("--model", required=True, choices=list(A.MODELS))
    a1.add_argument("--date", required=True)
    a1.add_argument("--time", required=True)
    a1.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "ard"))
    a1.add_argument("--procs", type=int, default=4)
    a1.add_argument("--wait-min", type=float, default=float(os.environ.get("AR_DET_WAIT_MIN", "40")))
    a1.add_argument("--resol", choices=("0p25", "0p1"), default="0p25", help="the IFS control's grid")
    a2 = sp.add_parser("combine")
    a2.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "ard"))
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    if a.cmd == "model":
        run_model(a.model, a.date, f"{int(a.time):02d}", work, a.procs, a.wait_min, a.resol)
    else:
        combine(work)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc or 0)  # cartopy 0.25 exit segfault (see ar_monitor.py)
