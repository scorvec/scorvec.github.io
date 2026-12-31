#!/usr/bin/env python3
"""AIFS-SUBS, ECMWF's subseasonal machine-learning ensemble (46 days), as a predictor of the long-range outlook.

The site runs the model every night (scripts/aifssubs). For an issue made between 22 December and 23 February the
newest runs give two predictors for a target month, as the GEFS and GEPS runs do: its mean anomaly over the month's days
it reaches and over its days before the month (the lead-in). A January forecast from late December has the whole month,
a February one its first week or so and all of January as the lead-in.

Hindcast. Release aifs-subs-hindcast-v1: ten weekly starts, 20 years, two members a start. A table is built for a run
of a given day from the two starts either side of it, their predictors averaged with weights by distance: a
four-member lagged mean, whose noise is still larger than that of the live runs' 153, so the weight fitted on it
errs on the low side. Anomalies are about the twenty years' mean; the live runs' are against the ERA5 1991-2020 normal
with the model's drift taken off (scripts/gefs/aifs_subs.py). The model was trained on most of the hindcast's years:
2007-2011 are its validation years, where January's pattern correlations were no lower than in the others.

    python aifs_guide.py --month 1 2 --issue 2026-12-26 --hindcast DIR    # the tables, from the packed hindcast files in DIR
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "aifssubs"), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
import mo_grid as G

DATA = HERE / "data"
RUN_URL = "https://github.com/scorvec/scorvec.github.io/releases/download/aifs-subs-run/aifssubs_run_{d}.npz"
TAGS = {"z500": "zg500", "t2m": "t2m", "prcp": "pr"}  # outlook variable -> field of the run and hindcast files
DEMEAN = ("z500",)
DAYS = 46
MIN_DAYS = 5  # a run must reach at least this many days of the target month
RUNS = 3  # the newest runs averaged (one a day, 51 members each)
NAME = "AIFS-SUBS"
LAT = np.arange(90.0, -90.0 - 1e-6, -1.5)
LON = np.arange(0.0, 360.0 - 1e-6, 1.5)


def table(month: int, issue: dt.date) -> Path:
    """The hindcast table of target month `month` for runs of the issue's calendar day."""
    return DATA / f"aifs_hc_{month:02d}_from{issue:%m%d}.npz"


def windows(init: dt.date, first: dt.date) -> tuple[np.ndarray, np.ndarray] | None:
    """Masks over a run's days 1-46 (day d is the 24 hours to init + d, 00 UTC: the calendar day init + d - 1): the
    target month's days and those before it; None when the run reaches fewer than MIN_DAYS of the month."""
    valid = np.array([init + dt.timedelta(days=k) for k in range(DAYS)])
    tw = np.array([v >= first and (v.year, v.month) == (first.year, first.month) for v in valid])
    lw = valid < first
    return (tw, lw) if tw.sum() >= MIN_DAYS and lw.any() else None


def reduce(daily: np.ndarray, v: str, tw, lw, co: G.Coarsener) -> tuple[np.ndarray, np.ndarray]:
    """(target, lead-in) (P,) on the outlook's cells from (46, 121, 240) daily values, height less its global mean."""
    if v in DEMEAN:
        w = np.cos(np.deg2rad(LAT))[:, None] * np.ones(len(LON))
        daily = daily - np.einsum("dij,ij->d", daily, w)[:, None, None] / w.sum()
    return co(daily[tw].mean(0), "nh").ravel(), co(daily[lw].mean(0), "nh").ravel()


def build(month: int, issue: dt.date, src: Path) -> Path:
    """The table for target `month` from runs of the issue's calendar day."""
    import gefs_daily as GD
    from hindcast import STARTS, YEARS

    co = G.Coarsener(LAT, LON)
    ref = dt.date(2001 + (issue.month < 7), issue.month, issue.day)
    gap = {s: (dt.date(2001 + (s < "0701"), int(s[:2]), int(s[2:])) - ref).days for s in STARTS}
    lo = max((s for s in STARTS if gap[s] <= 0), key=gap.get)
    hi = min((s for s in STARTS if gap[s] > 0), key=gap.get)
    span = gap[hi] - gap[lo]
    weight = {lo: gap[hi] / span, hi: -gap[lo] / span}
    out = {f"{v}{k}": [] for v in TAGS for k in ("", "_lead")}
    for y in YEARS:
        got = dict.fromkeys(out, 0.0)
        for s, w in weight.items():
            init = dt.date(y + (s < "0701"), int(s[:2]), int(s[2:]))
            win = windows(init, dt.date(y + 1, month, 1))
            with np.load(src / f"hc_{s}_{y}.npz") as z:
                for v, tag in TAGS.items():
                    t, lead = reduce(GD.unpack(tag, z[f"d_{tag}"]).astype(np.float64), v, *win, co)
                    got[v] = got[v] + w * t
                    got[f"{v}_lead"] = got[f"{v}_lead"] + w * lead
        for k, x in got.items():
            out[k].append(x)
    arr = {k: np.array(x) for k, x in out.items()}
    p = table(month, issue)
    np.savez_compressed(p, years=np.array(YEARS) + 1, starts=np.array([lo, hi]),
                        **{k: (x - x.mean(0)).astype(np.float16) for k, x in arr.items()})  # fmt: skip
    print(f"{p.name}: {len(YEARS)} years, starts {lo} and {hi} ({weight[lo]:.2f}, {weight[hi]:.2f})", flush=True)
    return p


def hindcast(month: int, v: str, issue: dt.date) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(target years, (n, P) target, (n, P) lead-in), anomalies about the years' mean; None without a table."""
    p = table(month, issue)
    if not p.exists():
        return None
    with np.load(p) as f:
        return f["years"], f[v].astype(np.float64), f[f"{v}_lead"].astype(np.float64)


def live(year: int, month: int, issue: dt.date) -> dict | None:
    """The mean of the runs of the issue date and the RUNS - 1 days before it, each reduced like the hindcast, against
    the 1991-2020 normal: {"init" (the newest), "ndays", "runs", v, v_lead}; None without a table or a run."""
    if not table(month, issue).exists():
        return None
    co = G.Coarsener(LAT, LON)
    got = []
    for back in range(RUNS):
        d = issue - dt.timedelta(days=back)
        win = windows(d, dt.date(year, month, 1))
        if win is None:
            continue
        try:
            with urllib.request.urlopen(RUN_URL.format(d=f"{d:%Y%m%d}"), timeout=300) as r:
                z = np.load(io.BytesIO(r.read()))
        except Exception:  # noqa: BLE001  no run that day
            continue
        out = {"init": d.isoformat(), "ndays": int(win[0].sum())}
        for v, tag in TAGS.items():
            out[v], out[f"{v}_lead"] = reduce(z[f"A_{tag}"].astype(np.float64), v, *win, co)
        got.append(out)
    if not got:
        return None
    mean = {k: np.mean([g[k] for g in got], 0) for v in TAGS for k in (v, f"{v}_lead")}
    return {**got[0], **mean, "runs": [g["init"] for g in got]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", type=int, nargs="+", required=True)
    ap.add_argument("--issue", type=dt.date.fromisoformat, required=True)
    ap.add_argument("--hindcast", type=Path, required=True)
    a = ap.parse_args()
    for m in a.month:
        build(m, a.issue, a.hindcast)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
