#!/usr/bin/env python3
"""Score every issued outlook whose target is complete in the ERA5 archive, and every Niño-3.4 forecast's months.

    python scripts/monthly/verify.py

For each assets/monthly/data/outlook_<YYYYMM>_<issue date>.npz with a complete target month (outlook_<YYYYMM>.npz before
December 2026; an update, outlook_<YYYYMM>u<DD>.npz, is a row of its own) and each season issued to December 2026,
season_<YYYYMM>_l<lead>.npz, per variable
over 20-90N (area-weighted): the anomaly correlation (uncentred) and RMSE of the outlook, the same for the trend
component alone (the no-skill-beyond-warming reference), the share of the area where the outlook had the sign right,
and the ranked probability skill score of its tercile probabilities against climatology (1/3 each). The issued
forecast's inputs are scored too where it was a blend (stat_acc; c3s_acc for the C3S multi-system mean; models_acc
for GEFS's forecast of the month's days it reaches, against the whole month).

C3S: an outlook that blended it keeps the multi-system mean it used (c3s_fc). One issued before the blend, or where
C3S did not enter, is scored against the C3S issue of the same month at lead month 2 as a yardstick: the systems'
ensemble-mean anomalies (2 m temperature and precipitation) are the `is_anom_*` tables of the `c3s-ref-v1` release,
averaged with equal weight, moved from the C3S 1993-2016 base to 1991-2020 with ERA5, regridded onto the outlook's
3° cells and cached as bench_c3s_<YYYYMM>.npz.

Niño-3.4: each enso_<YYYYMM>.json (enso_fc.py) against the observed months of assets/sst/data/nino_history.json
(ERSSTv6, 1991-2020): the error of Claude's forecast, the statistical model and the C3S mean at every lead observed.

Writes assets/monthly/data/verification.json (one row per target, newest first), verification_enso.json and
assets/monthly/verify_<file>_<var>.webp (each outlook's map beside what happened, one per variable).
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house

house.apply()
import numpy as np
from quantmet.verify import rps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mo_grid as G
import mo_method as M
import render as R

DATA = R.DATA
REPO = HERE.parents[1]
RELEASE = "https://github.com/scorvec/scorvec.github.io/releases/download/c3s-ref-v1"
C3S_FIELDS = {"t2m": "t2m", "prcp": "tp"}  # outlook variable -> C3S field key
C3S_SYSTEMS = ("ecmwf_51", "ukmo_610", "meteo_france_9", "dwd_22", "ncep_2", "eccc_4", "eccc_5")


def weights() -> np.ndarray:
    w = np.cos(np.deg2rad(G.LAT_NH))[:, None] * np.ones(len(G.LON))
    w[G.LAT_NH < 20] = 0
    return w.ravel()


def scores(f: np.ndarray, o: np.ndarray, w: np.ndarray) -> dict:
    accv = float((w * f * o).sum() / np.sqrt((w * f * f).sum() * (w * o * o).sum() + 1e-30))
    rmse = float(np.sqrt((w * (f - o) ** 2).sum() / w.sum()))
    sign = float((w * (np.sign(f) == np.sign(o))).sum() / w.sum())
    return {"acc": round(accv, 3), "rmse": round(rmse, 3), "sign": round(sign, 3)}


def rpss(pb: np.ndarray, pa: np.ndarray, o: np.ndarray, lo: np.ndarray, hi: np.ndarray, w: np.ndarray) -> float:
    cat = np.greater_equal(o, lo).astype(int) + np.greater(o, hi)  # 0 below, 1 near, 2 above normal
    p = np.stack([pb, 1 - pb - pa, pa], -1)
    return round(float(1 - (w * rps(p, cat)).sum() / (w * rps(np.full(p.shape, 1 / 3), cat)).sum()), 3)


def month_anoms(A: M.Archive, v: str, m: int) -> np.ndarray:
    years = A.years
    x = M.month_series(A.cal[v], years, m, int(years[0]))[:, M.nh_rows(v)].reshape(len(years), -1)
    return M.clim_anom(x, years)


def observed(A: M.Archive, y: int, m: int, variables, span: int = 1) -> dict | None:
    """The target's observed anomalies (the `span` months from (y, m), day-weighted), or None if incomplete."""
    wd = M.span_days(np.array([y]), m, span)[0]
    out = {}
    for v in variables:
        parts = []
        for d in range(span):
            yy, mm = y + (m + d - 1) // 12, (m + d - 1) % 12 + 1
            if not A.years[0] <= yy <= A.years[-1]:
                return None
            parts.append(month_anoms(A, v, mm)[yy - A.years[0]])
        a = sum(w * x for w, x in zip(wd / wd.sum(), parts, strict=True))
        if not np.isfinite(a).all():
            return None
        out[v] = a
    return out


def c3s_systems() -> list[str]:
    p = REPO / "assets" / "sst" / "data" / "c3s_maps.json"
    try:
        ids = [m["id"] for m in json.loads(p.read_text())["models"] if m["id"] != "mmm"]
        return ids or list(C3S_SYSTEMS)
    except Exception:  # noqa: BLE001  the registry file is optional here
        return list(C3S_SYSTEMS)


def c3s_benchmark(A: M.Archive, y: int, m: int) -> dict | None:
    """The C3S multi-system mean anomaly for target (y, m) at lead month 2, on the outlook grid and 1991-2020 base,
    cached in assets/monthly/data/bench_c3s_<YYYYMM>.npz. None while no system's table is in the release yet."""
    tag = f"{y}{m:02d}"
    cache = DATA / f"bench_c3s_{tag}.npz"
    if cache.exists():
        with np.load(cache) as f:
            return {k: f[k] for k in f.files}
    iy, im = (y, m - 1) if m > 1 else (y - 1, 12)
    issue = f"{iy}{im:02d}"
    out = {}
    for v, key in C3S_FIELDS.items():
        maps = []
        for sysid in c3s_systems():
            url = f"{RELEASE}/is_anom_{sysid}_{key}_{issue}.npz"
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    z = np.load(io.BytesIO(r.read()))
                    mean, lat, lon = z["mean"], z["lat"], z["lon"]
            except Exception:  # noqa: BLE001  a system that has not published (or been reduced) yet
                continue
            co = G.Coarsener(lat, lon)
            maps.append(co(mean[1].astype(np.float64), "nh"))  # lead month 2 = the target month
        if not maps:
            continue
        mm = np.mean(maps, 0).ravel()
        # C3S anomalies are against 1993-2016; ERA5 moves them to 1991-2020
        x = M.month_series(A.cal[v], A.years, m, int(A.years[0]))[:, M.nh_rows(v)].reshape(len(A.years), -1)
        b9316 = np.nanmean(x[(A.years >= 1993) & (A.years <= 2016)], 0)
        b9120 = np.nanmean(x[(A.years >= M.CLIM[0]) & (A.years <= M.CLIM[1])], 0)
        out[v] = (mm + b9316 - b9120).astype(np.float32)
        out[f"{v}_n"] = np.array(len(maps))
    if not out:
        return None
    if all(int(out.get(f"{v}_n", 0)) >= 4 for v in C3S_FIELDS):  # keep once most systems are in
        np.savez_compressed(cache, **out)
    return out


def figure(label: str, issued: str, o: dict, obs: dict, v: str, path: Path) -> None:
    """One variable of an outlook beside what happened: the issued anomaly, dotted where its hindcast has significant
    skill, and ERA5's, on one colour scale twice as wide as the forecast maps' (one observed month or season is far
    rougher than a forecast, and would sit in the end colours)."""
    fig = plt.figure(figsize=(8.6, 5.4))
    panels = [(f"Forecast, issued {issued}", o[f"{v}_fc"], o[f"{v}_sig"]), ("Observed (ERA5)", obs[v], None)]
    R.panel_row(fig, panels, v, levels=2 * R.LEVELS[v])
    fig.text(0.01, 0.95, f"{label} · {R.NAME[v]}: forecast and observed", fontsize=12.5, fontweight="semibold")
    R.credit(fig, 0.012)
    house.clear(fig, 100)
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 85, "method": 6})
    plt.close(fig)


def enso_rows() -> list[dict]:
    """Each Niño-3.4 issue's error at the leads observed so far (Niño-3.4, ERSSTv6 against 1991-2020)."""
    hist = json.loads((REPO / "assets" / "sst" / "data" / "nino_history.json").read_text())
    obs = dict(zip(hist["months"], hist["series"]["nino34"]["anom"], strict=True))
    out = []
    for p in sorted(DATA.glob("enso_[0-9]*.json")):
        e = json.loads(p.read_text())
        s = e["series"]["n34"]
        seen = [j for j, t in enumerate(e["targets"]) if obs.get(t) is not None]
        if not seen:
            continue
        o = np.array([obs[e["targets"][j]] for j in seen])
        row = {
            "issued": e["issued"],
            "init": e["init"],
            "months": [e["targets"][j] for j in seen],
            "obs": o.round(3).tolist(),
        }
        for key in ("claude", "stat", "c3s"):
            f = np.array([np.nan if s[key][j] is None else s[key][j] for j in seen], float)
            ok = np.isfinite(f)
            if ok.any():
                row[key] = f.round(3).tolist()
                row[f"{key}_mae"] = round(float(np.abs(f[ok] - o[ok]).mean()), 3)
        out.append(row)
    return sorted(out, key=lambda r: r["init"], reverse=True)


def main() -> int:
    A = M.load_archive()
    w = weights()
    rows = []
    files = [(p, 1) for p in sorted(DATA.glob("outlook_[0-9]*.npz"))] + [
        (p, 3) for p in sorted(DATA.glob("season_*.npz"))
    ]
    for p, span in files:
        tag = p.stem.split("_")[1]
        y, m = int(tag[:4]), int(tag[4:6])
        with np.load(p) as f:
            o = {k: f[k] for k in f.files}
        variables = [v for v in M.TARGETS if f"{v}_fc" in o]
        obs = observed(A, y, m, variables, span)
        if obs is None:
            continue
        summ = json.loads(p.with_suffix(".json").read_text())
        row = {
            "target": f"{y}-{m:02d}",
            "tag": p.stem,
            "label": summ["target_label"],
            "issued": summ["issued"],
            "span": span,
            "lead": summ.get("lead", 1),
        }
        if "update" in summ:
            row["label"] += " (update)"
            row["update"] = True
        if "late" in summ:  # an issue after the 15th: listed, the 15th's counts in the tally
            row["update"] = True
        bench = (
            None
            if span > 1 or row["lead"] > 1 or any(f"{v}_c3s_fc" in o for v in variables)
            else c3s_benchmark(A, y, m)
        )
        for v in variables:
            s = scores(o[f"{v}_fc"], obs[v], w)
            tr = scores(o[f"{v}_comp"][M.COMPONENTS.index("TR")], obs[v], w)
            s["acc_trend"], s["rmse_trend"] = tr["acc"], tr["rmse"]
            if f"{v}_p_below" in o and f"{v}_tlo" in o:
                s["rpss"] = rpss(o[f"{v}_p_below"], o[f"{v}_p_above"], obs[v], o[f"{v}_tlo"], o[f"{v}_thi"], w)
            for key, lab in (("stat_fc", "stat"), ("c3s_fc", "c3s"), ("models_fc", "models")):  # a blend's inputs
                if f"{v}_{key}" in o:
                    s[f"{lab}_acc"] = scores(o[f"{v}_{key}"], obs[v], w)["acc"]
            if bench is not None and v in bench:
                b = scores(bench[v], obs[v], w)
                s["c3s_acc"], s["c3s_rmse"], s["c3s_n"] = b["acc"], b["rmse"], int(bench[f"{v}_n"])
            row[v] = s
        row["figures"] = {}
        for v in variables:
            fp = R.ASSETS / f"verify_{p.stem}_{v}.webp"
            if not fp.exists():  # drawn once; the scores are recomputed every run (ERA5T is replaced by ERA5 later)
                figure(row["label"], summ["issued"], o, obs, v, fp)
            row["figures"][v] = fp.name
        rows.append(row)
        print(f"verified {p.stem}: " + ", ".join(f"{v} ACC {row[v]['acc']:+.2f}" for v in variables), flush=True)
    rows.sort(key=lambda r: (r["target"], r["issued"]), reverse=True)
    (DATA / "verification.json").write_text(json.dumps(rows, indent=1))
    (DATA / "verification_enso.json").write_text(json.dumps(enso_rows(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
