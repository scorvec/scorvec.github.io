#!/usr/bin/env python3
"""Teleconnection indices from every AIFS-SUBS member, days 1-46: the extended page's board, plumes and weekly
probabilities, by the projections and figures of the GEFS ones (gefs_telecon.py, gefs_patterns.py).

  members    500 hPa height, sea-level pressure and 100 hPa height at 00 UTC on the 2.5 deg grid (scripts/aifssubs/
             reduce.py); day d is valid d days after the start
  anomaly    against the ERA5 1991-2020 normal of the 00 UTC state on the valid day, so the tides at that hour, which
             would shift the Southern Oscillation indices, are in both and cancel; the model's drift
             is not removed: that did not improve the hindcast years left out of it (scripts/aifssubs/drift_test.py)
  observed   the GEFS page's analysis tail (its telecon file), with the days since then added from the same analyses
  no skill   figures: there is no scored hindcast, so a week whose members do not agree on the sign is faded

    python aifs_telecon.py --date 20261222 --work DIR --site SITE --cache DIR [--ref DIR]
    -> assets/aifssubs/aifssubs_telecon_{series,plume_<id>,probs,probs_nao,runs,runs_<id>}.webp, data/aifssubs_telecon.json;
       CACHE/telecon/aifssubs_telecon_<date>.npz, for the next runs' comparisons
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import gefs_patterns as GP
import gefs_telecon as T

DAYS = 46
WEEKS = [(1, 7), (8, 14), (15, 21), (22, 28), (29, 35), (36, 42), (43, 46)]
MODEL = T.Model(
    "aifssubs", "AIFS-SUBS", "AIFS-SUBS (ECMWF beta, run for this site)",
    "anomalies against the ERA5 1991–2020 normal at 00 UTC, model drift not removed", 1,
)  # fmt: skip


def to25(a: np.ndarray) -> np.ndarray:
    """(day, 121, 240) on the 1.5 deg grid -> (day, 73, 144), bilinear, both from 90 N and 0 E."""
    y, x = np.arange(73) * 2.5 / 1.5, np.arange(144) * 2.5 / 1.5
    i, j = np.minimum(y.astype(int), 119), x.astype(int)
    wy, wx = (y - i)[:, None], x - j
    k = (j + 1) % 240
    top, low = (a[:, r][:, :, j] * (1 - wx) + a[:, r][:, :, k] * wx for r in (i, i + 1))
    return top * (1 - wy) + low * wy


def members(work: Path, date: str) -> tuple[dict, int]:
    """({tag: (day, member, 73, 144)} anomalies in the patterns' units, members)."""
    clim = np.load(work / f"aifssubs_clim_{date}.npz")
    z, low = np.load(work / f"aifssubs_z500_{date}.npz"), np.load(work / f"aifssubs_low_{date}.npz")
    raw = {
        "zg500": lambda: z["q"] / float(z["scale"]) + float(z["offset"]),
        "mslp": lambda: low["qmsl"] * 10.0 + 100000.0,
        "zg100": lambda: low["q100"] + 16000.0,
    }
    out = {}
    for tag, get in raw.items():
        a = get()
        rows = a.shape[2]
        a = (a - to25(clim[f"d_{tag}"].astype("float64"))[None, :, :rows]) * GP.UNITS[tag]
        # rows south of what is kept are not in that field's patterns
        full = np.zeros((a.shape[1], a.shape[0], 73, 144), "float32")
        full[:, :, :rows] = np.moveaxis(a, 0, 1)
        out[tag] = full
    return out, len(z["q"])


def tail(ref, site: Path, base: dt.date, runs: Path) -> dict:
    """{index: (dates, values)} of the observed days before `base`."""
    f = site / "assets" / "gefs" / "data" / "gefs_telecon.json"
    held = json.loads(f.read_text())["indices"] if f.exists() else {}
    held = {sid: x["obs"] for sid, x in held.items() if "obs" in x}
    last = max((dt.date.fromisoformat(o["t"][-1]) for o in held.values() if o["t"]), default=base)
    new = T.observed(ref, base, runs, min((base - last).days - 1, 10)) if last < base - dt.timedelta(days=1) else {}
    out = {}
    for sid, o in held.items():
        t, v = [dt.date.fromisoformat(d) for d in o["t"]], list(o["v"])
        for d, x in zip(*new.get(sid, ((), ()))):
            if d > last and np.isfinite(x):
                t.append(d)
                v.append(float(x))
        keep = [i for i, d in enumerate(t) if d < base]
        out[sid] = ([t[i] for i in keep], np.array([v[i] for i in keep]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--work", required=True, help="directory holding the run's files of the release")
    ap.add_argument("--site", default=str(HERE.parents[1]))
    ap.add_argument("--cache", required=True, help="kept between runs: the references, published indices and past runs")
    ap.add_argument("--ref", help="directory holding the GEFS pattern reference (else its release)")
    a = ap.parse_args()
    GP.DAYS, GP.WEEKS = DAYS, WEEKS
    warnings.filterwarnings("ignore", message="All-NaN slice")  # days a pattern is not defined on
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    site, cache = Path(a.site), Path(a.cache) / "telecon"
    out = site / "assets" / "aifssubs"
    (out / "data").mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    local = Path(a.ref) if a.ref else None
    ref = GP.Ref(GP.ref_path(GP.REF_NAME, cache, local), GP.ref_path(GP.CALIB_NAME, cache, local))
    base = GP.parse_date(a.date) + dt.timedelta(days=1)
    days = GP.valid_days(base, DAYS)
    fields, n = members(Path(a.work), a.date)
    fc = {sid: (days, v) for sid, v in GP.indices_from(ref, fields, days).items()}
    prev_date, pz = GP.previous_run(cache, "telecon", a.date, prefix=MODEL.prefix)
    pfc = None
    if pz is not None:
        pdays = GP.valid_days(GP.parse_date(prev_date) + dt.timedelta(days=1), DAYS)
        pfc = {sid: (pdays, pz[sid].astype("float64")) for sid in pz.files}
    obs = tail(ref, site, base, cache)
    GP.prune_tail(cache, base)
    weeks = {sid: T.weekly_stats(t, M, base, (pfc or {}).get(sid)) for sid, (t, M) in fc.items()}
    for sid, rows in weeks.items():
        o = obs.get(sid, ((), ()))[1]
        print(
            f"  {sid:11s} observed {o[-1] if len(o) else np.nan:+.2f}, day 1 {fc[sid][1][0].mean():+.2f}; "
            + "  ".join(
                f"{r['mean']:+.1f} [{r['p_neg']:.0%}/{r['p_pos']:.0%}]{'~' if r['split'] else ''}" for r in rows
            )
        )
    T.plot_series(ref, base, fc, obs, n, out, model=MODEL)
    T.plot_plumes(ref, base, prev_date, fc, pfc, obs, T.published(ref, cache, base, era5=False), n, out, model=MODEL)
    for nao in (False, True):
        T.plot_probs(ref, base, prev_date, weeks, n, out, nao=nao, model=MODEL)
    js = {
        "cycle": a.date,
        "prev_cycle": prev_date,
        "runs": T.plot_runs(ref, base, cache, fc, obs, out, model=MODEL),
        "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "threshold": T.THR,
        "n_members": n,
        "hindcast": None,
        "indices": T.records(ref, fc, weeks, obs),
    }
    (out / "data" / "aifssubs_telecon.json").write_text(json.dumps(js, allow_nan=False))
    np.savez_compressed(
        cache / f"aifssubs_telecon_{a.date}.npz", **{sid: M.astype("float16") for sid, (_, M) in fc.items()}
    )
    GP.prune_runs(cache, "telecon", base, prefix=MODEL.prefix)
    return 0


if __name__ == "__main__":
    sys.exit(main())
