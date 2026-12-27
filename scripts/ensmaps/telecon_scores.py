#!/usr/bin/env python3
"""How the ensembles' teleconnection forecasts verify, for verification.html#telecon: each archived 00Z run's
ensemble-mean index at days 1-15 against ERA5's index on the same day, from the hindcast table of telecon15.py (the
same definitions as the forecasts of circulation.html#telecon15). Twice: as the models give them, and under "corrected"
as that page corrects them, each run from the runs ERA5 had reached on its day (ensmaps_telecon.replay), over the
windows it covers at every lead.

Over each of WINDOWS (the newest days ERA5 has), per index and lead, on the days every model scored there has:
  * bias: the mean of forecast less ERA5, its 95 % interval and p from Student's t on the effective number of days
    (``effective``: errors of neighbouring days are alike, more so at long leads)
  * r: the correlation with ERA5
  * neg: the share of days the index is below zero, forecast and in ERA5
  * obs: ERA5's mean index over those days. A forecast of zero every day would have the bias -obs, and an ensemble
    mean tends to zero as skill runs out, so a bias is a model's own only beyond that.
A model needs COVER of a window's days at a lead to be scored there. ``days`` holds the newest DAILY days themselves.

    python scripts/ensmaps/telecon_scores.py --table tbl --out assets/verification/telecon.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import ensmaps_telecon as E
import pandas as pd
import telecon15 as T

MODELS = ("IFS-ENS", "AIFS-ENS", "GEFS", "GEPS")
INDICES = {
    "ao": "Arctic Oscillation",
    "nao": "North Atlantic Oscillation",
    "pna": "Pacific–North American",
    "epo": "East Pacific Oscillation",
    "wpo": "West Pacific Oscillation",
    "ea": "East Atlantic",
    "sca": "Scandinavia",
    "gbi": "Greenland Blocking Index",
}
WINDOWS = {"30": 30, "90": 90, "180": 180, "365": 365, "all": None}  # days
COVER = 0.8
DAILY = 120


def effective(e: pd.Series) -> float:
    """The effective number of values in a daily series: n / (1 + 2 x the sum of its autocorrelations up to the first
    that is not positive), at lags to 30 days or a third of the series."""
    d, n = e.asfreq("D"), len(e)
    tau = 1.0
    for k in range(1, min(31, n // 3)):
        r = d.corr(d.shift(k))
        if not r > 0:
            break
        tau += 2 * r
    return n / tau


def bias(e: pd.Series) -> tuple[float, float, float, float]:
    """The mean of a daily series, its 95 % interval and the two-sided p of a zero mean (``effective``)."""
    from scipy.stats import t

    ne = max(effective(e), 2.0)
    m, se = float(e.mean()), float(e.std(ddof=1)) / ne**0.5
    half = float(t.ppf(0.975, ne - 1)) * se
    return m, m - half, m + half, float(2 * t.sf(abs(m) / se, ne - 1))


def lead_scores(f: pd.DataFrame, o: pd.Series, n: int) -> dict:
    """One lead's scores of a window of n days: f the forecasts (valid day x model), o ERA5's index."""
    f = f.reindex(o.index)
    f = f.loc[:, f.notna().sum() >= COVER * n].dropna()
    if f.empty:
        return {}
    o = o.reindex(f.index)
    out = {"n": len(f), "obs": float(o.mean()), "neg": float((o < 0).mean()), "models": {}}
    for m in f:
        b, lo, hi, p = bias(f[m] - o)
        out["models"][m] = {"bias": b, "lo": lo, "hi": hi, "p": p, "r": float(f[m].corr(o)),
                            "neg": float((f[m] < 0).mean())}  # fmt: skip
    return out


def window(f: pd.DataFrame, o: pd.Series, days: int | None) -> dict | None:
    """The scores of the newest `days` days of o by lead, as lists along telecon15.LEADS; None without a model."""
    o = o.dropna()
    o = o[o.index > o.index.max() - pd.Timedelta(days=days)] if days else o
    by = [
        lead_scores(f[f["lead_h"] == h].pivot(index="valid", columns="model", values="v"), o, len(o)) for h in T.LEADS
    ]
    models = [m for m in MODELS if any(m in b.get("models", {}) for b in by)]
    if not models:
        return None
    at = lambda b, m, k: _r(b["models"][m][k], 5 if k == "p" else 3) if m in b.get("models", {}) else None  # noqa: E731
    return {
        "first": f"{o.index.min():%Y%m%d}",
        "last": f"{o.index.max():%Y%m%d}",
        **{k: [_r(b[k], 3) if b else None for b in by] for k in ("n", "obs", "neg")},
        "models": {m: {k: [at(b, m, k) for b in by] for k in ("bias", "lo", "hi", "p", "r", "neg")} for m in models},
    }


def daily(f: pd.DataFrame, o: pd.Series) -> dict:
    """The newest DAILY days: ERA5's index, and each model's forecast of it at every lead."""
    t = pd.date_range(o.dropna().index.max() - pd.Timedelta(days=DAILY - 1), o.dropna().index.max())
    f = f[f["valid"].isin(t)]
    row = lambda s: [_r(v, 2) for v in s.reindex(t)]  # noqa: E731
    return {
        "first": f"{t[0]:%Y%m%d}",
        "obs": row(o),
        "models": {
            m: [row(g[g["lead_h"] == h].set_index("valid")["v"]) for h in T.LEADS]
            for m in MODELS
            if not (g := f[f["model"] == m].dropna(subset="v")).empty
        },
    }


def _r(x: float, nd: int) -> float | None:
    return round(float(x), nd) if np.isfinite(x) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, required=True, help="telecon15.py's hindcast table")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fc, obs = T.tables(a.table)
    if fc is None:
        raise SystemExit("the table holds no forecasts")
    fc["valid"] = fc["init"] + pd.to_timedelta(fc["lead_h"].astype(int), unit="h")
    past = {m: E.pairs(fc.drop(columns="valid"), obs, m) for m in MODELS}
    obs = obs.set_index("valid").sort_index()
    out = {
        "generated": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC",
        "days": [h // 24 for h in T.LEADS],
        "indices": {},
    }
    for s, name in INDICES.items():
        f = fc[["model", "valid", "lead_h"]].assign(v=fc[s].astype(float))
        o = obs[s].astype(float)
        cards = {k: c for k, d in WINDOWS.items() if (c := window(f, o, d))}
        fixed = pd.concat(
            pd.DataFrame({"model": m, "lead_h": h, "v": v.to_numpy(), "valid": v.index + pd.Timedelta(hours=h)})
            for m, p in past.items()
            for h in T.LEADS
            if not (v := E.replay(p, s, h).dropna()).empty
        )
        out["indices"][s] = {
            "name": name,
            "windows": cards,
            "daily": daily(f, o),
            "corrected": {
                "windows": {k: c for k, d in WINDOWS.items() if (c := window(fixed, o, d)) and None not in c["n"]},
                "daily": daily(fixed, o),
            },
        }
        c = cards["90"]
        print(
            f"{s}: ERA5 {c['obs'][9]:+.2f}, day-10 bias "
            + ", ".join(f"{m} {v['bias'][9]}" for m, v in c["models"].items())
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
