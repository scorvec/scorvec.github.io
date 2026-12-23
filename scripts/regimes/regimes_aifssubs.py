#!/usr/bin/env python3
"""AIFS-SUBS's own weather-regime forecast and 500 hPa scenarios, days 1-46, from the members the multi-model view uses.

forecast   the members' regime labels regimes_ecmwf.py wrote for this run: the daily share of members in each regime
           and, by week, how far it lies from the 1991-2020 normal where that departure is significant
           (regimes_combined.weekly_vs_clim). Its regimes have not been scored on its hindcast, so nothing here says how good it is.
           The observed regimes of the last days are GEFS's analyses, as in the multi-model view.
scenarios  each week's member patterns clustered as on the GEFS page (gefs_clusters: k-means, the number of clusters
           tested against random rotations, more strictly: NULL), matched with the regimes of the season most of the week falls in
previous   the last run's daily shares, kept in the data file, as an outline on the forecast

  python scripts/regimes/regimes_aifssubs.py --date 20261221 --npz aifssubs_z500_20261221.npz --out assets/aifssubs
  -> OUT/aifssubs_regimes_{ea,na}_fc.webp, OUT/aifssubs_clusters_{ea,na}.webp, OUT/data/aifssubs_regimes.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "gefs"))
import gefs_clusters as GC
import regime_core as RC
import regime_figure as RF
import regimes_combined as CO
import regimes_ecmwf as RE

MODEL, LABEL = "aifssubs", RE.LABEL["aifssubs"]
# three cluster counts are tried a week: a 95th percentile would let a week of plain spread pass as scenarios about one
# time in seven
NULL = (300, 98)
GEFS_MEMBERS = REPO / "assets" / "gefs" / "data" / "gefs_regimes_members.json"  # its analyses: the observed regimes
FOOT = (
    "k-means regimes (k = 4) on 5-day-mean 500 hPa anomalies, NCEP/NCAR R1 1991–2020, one set for Oct–Mar and one for "
    "Apr–Sep; every day is classified with the set of its own season. A member-day with pattern correlation below 0.25 "
    "to its nearest centroid is 'no regime'. Small numbers: the forecast minus the normal (the 1991–2020 share of days "
    "in that regime within ±15 days of the date) in percentage points, printed where its 95% interval excludes zero, "
    "else 'n.s.': a significant departure is the members' agreement, not a verified skill, which has not been measured"
)


def forecast(rec: dict, ref: RC.Ref, base: dt.date, prev: dict, out: Path) -> dict:
    """The regime forecast of both sectors -> what the data file keeps of it."""
    days = [RC.parse_date(t) for t in rec["valid"]]
    weeks = [(a, min(b, len(days))) for a, b in RC.LONG_WEEKS if a <= len(days)]
    gefs = json.loads(GEFS_MEMBERS.read_text()) if GEFS_MEMBERS.exists() else None
    drift = "; its drift with lead time is " + (
        "removed at the leads with enough past runs"
        if any(v["leads_corrected"] for v in rec["drift"]["applied"].values())
        else "not yet removed"
    )
    kept = {}
    for sk, spec in RC.SECTORS.items():
        lab = np.array(rec["sectors"][sk]["lab"])
        P = RC.family_probs(ref, sk, lab, days)
        fam = RC.family_of_labels(ref, sk, lab, days)
        C, CB = RC.climatology(ref, sk, days)
        vs = CO.weekly_vs_clim(P, C, CB, CO.boot_combined([fam], len(P)), [fam.shape[1]], weeks)
        obs = CO.observed_tail([("gefs", gefs)], ref, sk, base) if gefs else None
        pv = None
        if prev.get("sectors"):
            p0 = RC.parse_date(prev["date"])
            pp = np.array(prev["sectors"][sk]["p"])
            pv = ([p0 + dt.timedelta(days=i) for i in range(pp.shape[1])], pp)
        p = out / f"{MODEL}_regimes_{sk}_fc.webp"
        RF.render(
            p,
            ref,
            sk,
            base,
            P,
            title=f"{spec['label']} weather regimes — {LABEL}, {fam.shape[1]} members, init {base:%Y-%m-%d} 00Z",
            subtitle=f"Share of members in each regime by day, days 1–{len(days)}"
            + ("; the observed regime (GEFS analyses) runs into the forecast from the left" if obs else ""),
            obs=obs[:2] if obs else None,
            obs_label="observed",
            prev=pv,
            prev_label=f"previous run ({RC.parse_date(prev['date']):%b %-d})" if pv else None,
            footer=FOOT + drift + ".",
            n_label=f"% of {fam.shape[1]} members",
            vs_clim=vs,
            weeks=weeks,
        )
        print(f"  {p.name}", flush=True)
        kept[sk] = {"p": np.round(P, 3).tolist(), "weeks": vs}
    return kept


def scenarios(npz: Path, ref: RC.Ref, base: dt.date, out: Path) -> dict:
    """The scenario sheets of both sectors -> their record."""
    z = RE.daily_reduced(npz, RE.NDAYS[MODEL])
    days = [base + dt.timedelta(days=d) for d in range(len(z))]
    an = RE.member_anoms(z, days)
    del z
    table = RE.drift_table(json.loads((RE.OUT / f"regimes_drift_{MODEL}.json").read_text()), base, len(days))
    weeks = [(a, min(b, len(days))) for a, b in RC.LONG_WEEKS if a <= len(days)]
    members = [str(m) for m in range(an.shape[1])]
    js = {}
    for sk, spec in RC.SECTORS.items():
        sec, lat, lon = RC.sector_cut(an, spec)
        sec, done = RE.without_drift(sec, table.get(sk))

        def regimes_on(w0, w1, sk=sk):
            season = RC.season_of_date(days[(w0 + w1) // 2 - 1])
            cent = ref.centroids(sk, season)[0]
            return cent, [ref.name(sk, season, k) for k in range(len(cent))]

        rows = GC.scenarios(sec, lat, lon, members, weeks, regimes_on, sk, NULL)
        corrected = bool(done and done["leads_corrected"])
        GC.draw(
            rows,
            spec,
            lat,
            lon,
            base,
            out / f"{MODEL}_clusters_{sk}.webp",
            LABEL,
            "anomalies against the ERA5 1991–2020 normal, the model's drift with lead time "
            + ("removed at the leads with enough past runs" if corrected else "not removed")
            + " (it shifts every scenario alike and not the split between them)",
            null=NULL,
        )
        js[sk] = GC.record(rows, spec)
    return js


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--npz", required=True, help="the run's member 500 hPa heights (release aifs-subs-run)")
    ap.add_argument("--members", default=str(RE.OUT / f"regimes_members_{MODEL}.json"))
    ap.add_argument("--out", default=str(REPO / "assets" / MODEL))
    a = ap.parse_args()
    base, out = RC.parse_date(a.date), Path(a.out)
    rec = json.loads(Path(a.members).read_text())
    if RC.parse_date(rec["init"]) != base:
        print(f"::warning::the regime labels are of {rec['init']}, not {base}: figures not drawn")
        return 0
    (out / "data").mkdir(parents=True, exist_ok=True)
    kept = out / "data" / f"{MODEL}_regimes.json"
    old = json.loads(kept.read_text()) if kept.exists() else {}
    prev = old.get("prev", {}) if old.get("date") == base.isoformat() else old
    prev = {k: prev[k] for k in ("date", "sectors") if k in prev}
    ref = RC.Ref()
    js = {"date": base.isoformat(), "sectors": forecast(rec, ref, base, prev, out)}
    js["scenarios"] = scenarios(Path(a.npz), ref, base, out)
    kept.write_text(json.dumps({**js, "prev": prev}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
