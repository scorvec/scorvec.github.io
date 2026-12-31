#!/usr/bin/env python3
"""Weeks 1-5 of AIFS-SUBS on its hindcast, scored as weeks_acc.py scores the live runs (verification.html#weeks).

forecast  the two-member mean of every start of release aifs-subs-hindcast-v1 (scripts/aifssubs/hindcast.py: ten
          weekly starts from 22 December to 23 February in twenty years of 1991-2020, from ERA5), its state at
          00 UTC of each day on the 1.5 deg grid, as an anomaly the way the model's page draws its weekly maps
          (scripts/gefs/aifs_subs.py): against the ERA5 1991-2020 normal of 00 UTC (aifs-subs-ref-v1,
          era5_00z_1991-2020.npz), and for 2 m temperature also less the model's drift, here that of the other
          nineteen years (drift_test.drifts, the shrunk one)
truth     ERA5 at 00 UTC of the same days on the same grid (drift_test.observed), less the same normal
score     weeks_acc's centred anomaly correlation per field, week and region, and that of persistence, the observed
          anomaly of the seven days to the start. The mean over the starts has a 90% interval from resampling the
          winters, a winter's starts together (successive starts share their weather), and is published only where
          its test passes the Benjamini-Hochberg procedure at weeks_acc's false-discovery rate over every test of
          the table: each mean against zero and the model against persistence.
held      the model's score in HELD, the years it was not trained on, less its score in the others, against the same
          difference for every other choice of as many of the hindcast's years: an exact two-sided test per field,
          week and region, under the same procedure over its own tests.
gefs      the GEFSv12 reforecast beside it (--gefs, the weekly member fields of release gefs-clim-v3): for every
          hindcast start in a year the reforecast has, its Wednesday start nearest (three days at most), the mean of
          two perturbed members as an anomaly from the reforecast's own mean at that lead, and ERA5 sampled as the
          reforecast's days are (12 and 00 UTC) from its own mean; both means from the other winters' starts within
          15 days. The model less GEFS on those starts, tested as the rest, under the procedure over its own tests.
          -> assets/verification/weeks_hindcast.json

  python weeks_hindcast.py --normal era5_00z_1991-2020.npz --clim clim_weeks_1p5.npz --out weeks_hindcast.json
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("aifssubs", "gefs", "lib"))]
import drift_test as DT
import gefs_reforecast as R
import weeks_acc as WA

MODEL = WA.SUBS
DRIFTING = ("t2m",)  # of weeks_acc.TAGS, the fields the model's page takes the drift off
BEFORE = 7  # days to the start that persistence is the mean of
HELD = range(2007, 2012)  # the years the model was not trained on (its validation years)
GEFS = WA.MODELS[0]
GEFS_YEARS = range(2000, 2020)  # the reforecast's
GEFS_PAIR = ("p01", "p02")  # as many members as the hindcast has
GEFS_POOL = 15  # days: the other winters' starts this near make a start's normal
GEFS_ERA5 = {"t2m": ("2m_temperature", None), "mslp": ("mean_sea_level_pressure", None), "zg500": ("geopotential", 500)}


def days_of():
    """(every day read once, the position in them of each start's and year's lead days, and of its days to the start)."""
    init = pd.DatetimeIndex([f"{y}-{md[:2]}-{md[2:]}" for md in DT.STARTS for y in DT.YEARS]).to_numpy()[:, None]
    lead = init + np.arange(1, DT.DAYS + 1) * np.timedelta64(1, "D")
    before = init - np.arange(BEFORE)[::-1] * np.timedelta64(1, "D")
    days, at = np.unique(np.concatenate([lead, before], 1), return_inverse=True)
    at = at.reshape(len(DT.STARTS), len(DT.YEARS), -1)
    return pd.DatetimeIndex(days), at[..., : DT.DAYS], at[..., DT.DAYS :]


def weekly_anomalies(tag: str, fc: np.ndarray, ob: np.ndarray, lead: np.ndarray, before: np.ndarray):
    """(forecast, observed) (start, year, week, lat, lon) and persistence (start, year, lat, lon), all anomalies:
    `fc` (start, year, lead day, lat, lon) and `ob` (day, lat, lon) are already less the normal."""
    weeks = [slice(a - 1, b) for a, b in R.WEEKS]
    shape = (*fc.shape[:2], len(weeks), *fc.shape[-2:])
    f, o = np.empty(shape, "float32"), np.empty(shape, "float32")
    for i in range(0, fc.shape[-1], 20):  # a twelfth of the longitudes at a time
        c = slice(i, i + 20)
        x, truth = fc[..., c].astype("float64"), ob[..., c][lead]
        if tag in DRIFTING:
            x = x - DT.drifts((x - truth).reshape(*x.shape[:3], -1))["shrunk"][1].reshape(x.shape)
        for k, w in enumerate(weeks):
            f[:, :, k, :, c], o[:, :, k, :, c] = x[:, :, w].mean(2), truth[:, :, w].mean(2)
    return f, o, ob[before].mean(2)


def acc(f: np.ndarray, o: np.ndarray, w: np.ndarray) -> np.ndarray:
    """weeks_acc.acc over the last two axes of f and o, which broadcast against each other."""
    m = w > 0
    f, o, w = f[..., m].astype("float64"), o[..., m].astype("float64"), w[m]
    f, o = f - (f @ w)[..., None] / w.sum(), o - (o @ w)[..., None] / w.sum()
    return ((f * o) @ w) / np.sqrt(((f * f) @ w) * ((o * o) @ w))


def winters(years=DT.YEARS) -> np.ndarray:
    """(start, year): the winter each start belongs to, a December start with the year after."""
    return np.array([[y + (md[:2] == "12") for y in years] for md in DT.STARTS])


def summary(x: np.ndarray, rng: np.random.Generator, years=DT.YEARS) -> dict:
    """The mean of (start, year) scores, its interval and two-sided p against zero from resampling the winters."""
    ids, k = np.unique(winters(years), return_inverse=True)
    S, C = np.bincount(k.ravel(), x.ravel()), np.bincount(k.ravel()).astype(float)
    pick = rng.integers(0, ids.size, (WA.NBOOT, ids.size))
    boot = S[pick].sum(1) / C[pick].sum(1)
    lo, hi = np.percentile(boot, [50 * (1 - WA.LEVEL), 50 * (1 + WA.LEVEL)])
    p = min(1.0, 2 * (min((boot <= 0).sum(), (boot >= 0).sum()) + 1) / (WA.NBOOT + 1))
    return {"n": int(x.size), "w": int(ids.size), "mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "p": p}


def held_out(x: np.ndarray) -> dict:
    """The mean of (start, year) scores in HELD and in the other years, and how often a choice of as many years
    differs from the rest by as much: every choice counted, the years' own among them."""
    year = x.mean(0)
    held = np.isin(DT.YEARS, HELD)
    pick = np.array(list(combinations(range(year.size), int(held.sum()))))
    part = year[pick].sum(1)
    diff = part / pick.shape[1] - (year.sum() - part) / (year.size - pick.shape[1])
    here = year[held].mean() - year[~held].mean()
    p = float((np.abs(diff) >= abs(here) - 1e-12).mean())
    return {"held": float(year[held].mean()), "rest": float(year[~held].mean()), "p": p}


def gefs_starts(years) -> np.ndarray:
    """(start, year) datetime64[D]: the Wednesday nearest each hindcast start of these years."""
    init = pd.DatetimeIndex([f"{y}-{md[:2]}-{md[2:]}" for md in DT.STARTS for y in years])
    near = init + pd.to_timedelta((2 - init.weekday + 3) % 7 - 3, unit="D")
    return near.to_numpy().astype("datetime64[D]").reshape(len(DT.STARTS), len(years))


def gefs_library(folder: Path, tag: str):
    """(start days, (start, member, week, lat, lon) float32, the members' names) of every start the files hold."""
    days, fields, names = [], [], None
    for f in sorted(folder.glob("gefs_hindw_*.npz")):
        with np.load(f) as z:
            for key in z.files:
                if key.endswith(f"_w_{tag}"):
                    days.append(np.datetime64(f"{key[:4]}-{key[4:6]}-{key[6:8]}"))
                    fields.append(R.unpack(tag, z[key]).astype("float32"))
                    names = names or [str(m) for m in z[f"{key[:8]}_members"]]
    order = np.argsort(days)
    return np.array(days)[order], np.stack(fields)[order], names


def gefs_truth(tag: str, starts: np.ndarray) -> np.ndarray:
    """(start, week, lat, lon): ERA5 over each start's weeks, a day the mean of its 12 UTC and the next 00 UTC as the
    reforecast's days are (gefs_reforecast.py)."""
    k = np.arange(1, R.WEEKS[-1][1] + 1) * np.timedelta64(24, "h")
    t0 = starts.astype("datetime64[h]")[:, None]
    stamps, at = np.unique(np.stack([t0 + k - np.timedelta64(12, "h"), t0 + k], -1), return_inverse=True)
    name, level = GEFS_ERA5[tag]
    x = DT.wb2(name, None if level is None else [level], pd.DatetimeIndex(stamps))
    x = x if level is None else x[:, 0] / DT.G0
    at = at.reshape(len(starts), len(k), 2)
    return np.stack([np.stack([x[at[i, a - 1 : b]].mean((0, 1)) for a, b in R.WEEKS]) for i in range(len(starts))])


def gefs_anomalies(tag: str, folder: Path, want: np.ndarray):
    """(forecast, observed) (start, year, week, lat, lon) anomalies of the starts `want`: each from the mean of the
    other winters' starts within GEFS_POOL days on the common-year calendar, the forecast's over every member."""
    days, lib, names = gefs_library(folder, tag)
    missing = np.setdiff1d(want, days)
    if missing.size:
        raise SystemExit(f"the reforecast files lack {missing.size} starts, the first {missing[0]}")
    truth = gefs_truth(tag, days)
    print(f"{tag}: {len(days)} reforecast starts, members {names}, ERA5 read", flush=True)
    doy = R.noleap_doy(days)
    stamp = pd.DatetimeIndex(days)
    winter = (stamp.year + (stamp.month == 12)).to_numpy()
    pair = [names.index(m) for m in GEFS_PAIR]
    f = np.empty((*want.shape, *truth.shape[1:]), "float32")
    o = np.empty_like(f)
    for at in np.ndindex(*want.shape):
        i = int(np.searchsorted(days, want[at]))
        gap = np.abs(doy - doy[i])
        pool = (np.minimum(gap, 365 - gap) <= GEFS_POOL) & (winter != winter[i])
        f[at] = lib[i, pair].mean(0) - lib[pool].mean((0, 1))
        o[at] = truth[i] - truth[pool].mean(0)
    return f, o


def publish(res: dict, ok: bool) -> None:
    """A summary as it is written: rounded where its test passed, otherwise only that it was tested."""
    p = res.pop("p")
    if ok:
        res.update({k: round(res[k], 3) for k in ("mean", "lo", "hi")}, p=float(f"{p:.2g}"))
    else:
        for k in ("mean", "lo", "hi"):
            res.pop(k)
        res["ns"] = True


def main() -> None:
    from quantmet.stats import benjamini_hochberg

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--normal", type=Path, required=True, help="era5_00z_1991-2020.npz of release aifs-subs-ref-v1")
    ap.add_argument("--clim", type=Path, required=True, help="clim_weeks_1p5.npz, for its land fraction")
    ap.add_argument("--gefs", type=Path, help="folder of gefs_hindw_MM.npz (release gefs-clim-v3), December to March")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import gefs_daily as GD

    with np.load(a.clim) as c:
        W = WA.regions(c["land"] >= 0.5)
    days, lead, before = days_of()
    rng = np.random.default_rng(20261229)
    cells, tests, apart = {}, [], {}
    common = [y for y in DT.YEARS if y in GEFS_YEARS] if a.gefs else []
    cols = [DT.YEARS.index(y) for y in common]
    beside, paired = {}, []
    for t in WA.TAGS:
        fc = DT.hindcast([f"d_{t}"], lambda z, t=t: {t: GD.unpack(t, z[f"d_{t}"])})[t]
        with np.load(a.normal) as n:
            usual = WA.between(n[f"n_{t}"].astype("float64"), days).astype("float32")
        ob = DT.observed(t, days) - usual
        print(f"{t}: ERA5 read, {len(days)} days", flush=True)
        f, o, pers = weekly_anomalies(t, fc - usual[lead], ob, lead, before)
        del fc, ob, usual
        for r, (_, ws) in W.items():
            model, still = acc(f, o, ws[t]), acc(pers[:, :, None], o, ws[t])
            series = {MODEL: model, "persistence": still, f"{MODEL}-persistence": model - still}
            cell = cells.setdefault(f"{t}/{r}", {k: [] for k in series})
            for key, s in series.items():
                for k in range(len(R.WEEKS)):
                    cell[key].append(summary(s[:, :, k], rng))
                    tests.append(cell[key][-1])
            apart[f"{t}/{r}"] = [held_out(model[:, :, k]) for k in range(len(R.WEEKS))]
            beside[t, r] = model[:, cols]
            print(f"{t} {r}: " + " ".join(f"{x['mean']:+.2f}" for x in cell[MODEL]), flush=True)
            print(
                f"{t} {r}, {HELD[0]}-{HELD[-1]} less the rest: "
                + " ".join(f"{x['held'] - x['rest']:+.2f} (p {x['p']:.2f})" for x in apart[f"{t}/{r}"]),
                flush=True,
            )
    side = {}
    for t in WA.TAGS if common else ():
        f, o = gefs_anomalies(t, a.gefs, gefs_starts(common))
        for r, (_, ws) in W.items():
            other = acc(f, o, ws[t])
            series = {GEFS: other, MODEL: beside[t, r], f"{MODEL}-{GEFS}": beside[t, r] - other}
            side[f"{t}/{r}"] = {
                key: [summary(s[:, :, k], rng, common) for k in range(len(R.WEEKS))] for key, s in series.items()
            }
            paired += [x for rows in side[f"{t}/{r}"].values() for x in rows]
            print(
                f"{t} {r}, {len(common)} years: "
                + "; ".join(
                    f"{key} " + " ".join(f"{x['mean']:+.2f}" for x in rows) for key, rows in side[f"{t}/{r}"].items()
                ),
                flush=True,
            )
        del f, o
    for group in (tests, paired):
        if not group:
            continue
        for res, ok in zip(group, benjamini_hochberg(np.array([x["p"] for x in group]), WA.FDR), strict=True):
            publish(res, ok)
    both = [x for rows in apart.values() for x in rows]
    for res, ok in zip(both, benjamini_hochberg(np.array([x["p"] for x in both]), WA.FDR), strict=True):
        p = res.pop("p")
        if ok:
            res.update({k: round(res[k], 3) for k in ("held", "rest")}, p=float(f"{p:.2g}"))
        else:
            res.clear()
            res["ns"] = True
    out = {
        "model": MODEL,
        "years": [min(DT.YEARS), max(DT.YEARS), len(DT.YEARS)],
        "runs": len(DT.STARTS) * len(DT.YEARS),
        "starts": [f"{pd.Timestamp(f'2001-{md[:2]}-{md[2:]}'):%-d %b}" for md in (DT.STARTS[0], DT.STARTS[-1])],
        "fields": [[t, WA.NAMES[t]] for t in WA.TAGS],
        "regions": [[r, label] for r, (label, _) in W.items()],
        "weeks": [f"{w0}–{w1}" for w0, w1 in R.WEEKS],
        "test": {"level": WA.LEVEL, "fdr": WA.FDR, "tests": len(tests)},
        "cells": cells,
        "held": {"years": [HELD[0], HELD[-1]], "runs": len(DT.STARTS) * len(HELD), "tests": len(both), "cells": apart},
    }
    if side:
        out["beside"] = {
            "model": GEFS,
            "members": len(GEFS_PAIR),
            "years": [min(common), max(common), len(common)],
            "runs": len(DT.STARTS) * len(common),
            "tests": len(paired),
            "cells": side,
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    passed = [sum(1 for x in group if not x.get("ns")) for group in (tests, both, paired)]
    print(
        f"{a.out}: {passed[0]} of {len(tests)} tests pass; {passed[1]} of {len(both)} of the years held out; "
        f"{passed[2]} of {len(paired)} beside {GEFS}",
        flush=True,
    )


if __name__ == "__main__":
    main()
