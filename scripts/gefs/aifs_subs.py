#!/usr/bin/env python3
"""AIFS-SUBS on the days 1-35 page: weekly-mean maps and the change since the previous run, drawn by the GEFS page's
own map code (gefs_live.map_figure) from a run file in the GEFS format.

The model is ECMWF's sub-seasonal machine-learning ensemble (AIFS-SUBS v0.1, a beta: 46 days at a 24 h step, about
100 km), run here from the IFS analysis because ECMWF publishes the weights and not the forecasts. Release
`aifs-subs-run` holds, per run, the members reduced as gefs_daily.Acc reduces GEFS (aifssubs2_<date>.npz) and the
normals the anomalies are taken against (aifssubs_clim_<date>.npz).

Anomalies are against the ERA5 1991-2020 normal of the 00Z state on each valid day (the model's daily output is its
00Z state; rain and outgoing longwave radiation are 24 h totals). No hindcast of the model is held yet, so its drift
with lead time is NOT removed and no skill mask is drawn; 500 hPa height has its daily global mean removed, as on the
GEFS and GEPS maps.

    python aifs_subs.py --date YYYYMMDD --work DIR --site SITE
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before eccodes)
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "lib")]
import gefs_live as L
import gefs_reforecast as R

NAME, PREFIX = "AIFS-SUBS", "aifssubs"
NOTE = "against the ERA5 1991–2020 normal; the model's drift with lead time is not removed"


def valid_days(base: dt.date):
    """Day d (1..35) is the model's state at 00Z, d days after the start."""
    return [base + dt.timedelta(days=d) for d in range(1, 36)]


def anomalies(z, clim):
    """Daily ensemble-mean anomalies of the fields that have a normal, (35, lat, lon) each."""
    A = {}
    for t in L.ANIM_ORDER:
        if f"d_{t}" not in clim.files:
            continue
        a = z[f"e_{t}"].astype("float64") - clim[f"d_{t}"]
        if L.FIELDS[t][3]:
            a = a - np.array([L.global_mean(x) for x in a])[:, None, None]
        A[t] = a
    return A


def load_prev(work: Path, base: dt.date, max_gap=7):
    for g in range(1, max_gap + 1):
        p = work / f"{PREFIX}_run_{base - dt.timedelta(days=g):%Y%m%d}.npz"
        if p.exists():
            return g, np.load(p, allow_pickle=False)
    return None, None


def render(date: str, work: Path, site: Path) -> None:
    L.MODEL, L.PREFIX = NAME, PREFIX
    # the global maps side by side: five stacked panels are several screens tall
    L.DOMAINS["glb"] = {**L.DOMAINS["glb"], "stack": False}
    base = dt.date(int(date[:4]), int(date[4:6]), int(date[6:]))
    out = site / "assets" / PREFIX
    (out / "data").mkdir(parents=True, exist_ok=True)
    z = np.load(work / f"{PREFIX}2_{date}.npz")
    A = anomalies(z, np.load(work / f"{PREFIX}_clim_{date}.npz"))
    days = valid_days(base)
    titles = [f"Week {i + 1}   {days[a - 1]:%b %d} – {days[b - 1]:%b %d}" for i, (a, b) in enumerate(R.WEEKS)]
    gap, prev = load_prev(work, base)
    names = []
    for tag, a in A.items():
        wk = L.weekly_of(a)
        fc = L.weekly_of(z[f"e_{tag}"].astype("float64"))
        note = NOTE + ("   ·   global mean removed per day" if L.FIELDS[tag][3] else "")
        for key, dom in L.DOMAINS.items():
            names.append(L.map_figure(tag, wk, fc, base, key, dom, out, "weekly", titles, note))
        if prev is not None and f"A_{tag}" in prev.files:
            pa = prev[f"A_{tag}"].astype("float64")
            diffs, ttl = [], []
            for i, (w0, w1) in enumerate(R.WEEKS):
                com = [d for d in range(w0, w1 + 1) if d + gap <= 35]
                diffs.append(np.mean([a[d - 1] - pa[d + gap - 1] for d in com], axis=0))
                ttl.append(titles[i] + ("" if len(com) == 7 else f" ({len(com)} common days)"))
            for key, dom in L.DOMAINS.items():
                names.append(
                    L.map_figure(
                        tag,
                        diffs,
                        None,
                        base,
                        key,
                        dom,
                        out,
                        "change",
                        ttl,
                        f"this run minus the run of {base - dt.timedelta(days=gap):%Y-%m-%d}, weekly means over the "
                        "valid days both forecast; red = this run more positive",
                        f"{L.FIELDS[tag][0]}: this run minus the previous run ({L.FIELDS[tag][1]})",
                    )
                )
    np.savez_compressed(
        work / f"{PREFIX}_run_{date}.npz", date=np.array(date), **{f"A_{t}": a.astype("float16") for t, a in A.items()}
    )
    for q in out.glob(f"{PREFIX}_*.webp"):  # a field or a change map this run did not draw
        if q.name not in names:
            q.unlink()
    meta = {
        "cycle": date,
        "init": f"{base:%Y-%m-%d} 00Z",
        "valid": f"{days[0]:%b %d} – {days[-1]:%b %d}",
        "members": len(z["members"]),
        "fields": list(A),
        "change_vs": f"{base - dt.timedelta(days=gap):%Y%m%d}" if gap else None,
        "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "figures": names,
    }
    (out / "data" / f"{PREFIX}.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(names)} figures, {len(A)} fields; change maps vs {meta['change_vs'] or 'none'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--work", required=True, help="directory holding the run and normals files of the release")
    ap.add_argument("--site", default=str(HERE.parents[1]))
    a = ap.parse_args()
    L.fetch_features()
    render(a.date, Path(a.work), Path(a.site))
    return 0


if __name__ == "__main__":
    sys.exit(main())
