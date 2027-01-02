#!/usr/bin/env python3
"""The MJO index and the polar vortex in the AIFS-SUBS hindcast beside the GEFSv12 reforecast (verification.html#mjo
and #strat).

starts    every AIFS-SUBS hindcast start (scripts/aifssubs/hindcast.py) in a year the reforecast has, and the
          reforecast's Wednesday start nearest it, three days at most (weeks_hindcast.gefs_starts); two members each
mjo       AIFS-SUBS: the index of the model's chart (scripts/aifssubs/mjo_drift.py), its drift that of the other
          years. GEFS: the members of gefs_mjo_hindcast.npz (scripts/gefs/build_gefs_mjo.py). Both against ERA5's
          index, by the bivariate correlation over the starts
vortex    the numbers of gefs_daily.SCALARS that NUMBERS names, each model's as an anomaly from its own mean at that
          lead and ERA5's from its own (AIFS-SUBS at 00 UTC; a GEFS day is its 12 UTC and the next 00 UTC), both means
          from the other winters' starts within POOL days; the correlation of the anomalies over the starts
score     the correlation at the lead days DAYS and the last day its three-day mean holds CLEAR, each with a 90%
          interval from resampling the winters, a winter's starts together; the model less GEFS the same way. A
          number is published only where its test passes the Benjamini-Hochberg procedure at weeks_acc's
          false-discovery rate over every test of the file.
          -> assets/verification/index_hindcast.json

  python index_hindcast.py --series aifssubs_hcseries.npz --ref DIR --gefs DIR --out index_hindcast.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("aifssubs", "gefs", "lib"))]
import drift_test as DT
import gefs_reforecast as R
import weeks_acc as WA
import weeks_hindcast as WH

MODEL, GEFS = WH.MODEL, WH.GEFS
LEADS = 35  # days both hindcasts reach
DAYS = (5, 10, 15, 20, 25, 30, 35)
CLEAR = 0.5
POOL = 15  # days: the other winters' starts this near make a start's normal
NUMBERS = (  # (name in gefs_daily.SCALARS, label, ERA5 field, level)
    ("u6010N", "Zonal-mean zonal wind at 60°N, 10 hPa", "u", 10),
    ("u60100N", "Zonal-mean zonal wind at 60°N, 100 hPa", "u", 100),
    ("capZ100N", "Polar-cap height, 100 hPa", "z", 100),
    ("capT100N", "Polar-cap temperature, 100 hPa", "t", 100),
)


# ------------------------------------------------------------------------------------------------- the score
def sums(f: np.ndarray, o: np.ndarray, winter: np.ndarray):
    """(winter, lead day) sums of f.o, f.f and o.o over each winter's starts: f and o (start, year, lead, part)."""
    ids, k = np.unique(winter, return_inverse=True)
    k = k.ravel()

    def by(x):
        x = x.sum(-1).reshape(-1, x.shape[2])
        return np.stack([np.bincount(k, x[:, d], ids.size) for d in range(x.shape[1])], 1)

    return by(f * o), by(f * f), by(o * o)


def cor(s, pick) -> np.ndarray:
    """The correlation by lead day over the winters `pick`, (..., winter) -> (..., lead)."""
    fo, ff, oo = (x[pick].sum(-2) for x in s)
    return fo / np.sqrt(ff * oo)


def last_day(c: np.ndarray) -> np.ndarray:
    """The last day before the three-day mean of the correlation (..., lead) falls under CLEAR."""
    c = np.concatenate([c[..., :1], c, c[..., -1:]], -1)
    c = (c[..., :-2] + c[..., 1:-1] + c[..., 2:]) / 3
    under = c < CLEAR
    return np.where(under.any(-1), under.argmax(-1), c.shape[-1])


def scored(pairs: dict, winter: np.ndarray, rng: np.random.Generator) -> tuple[dict, dict, list]:
    """({row: [a summary per day of DAYS]}, {row: [last day, lo, hi]}, the summaries) of {model: (forecast,
    observed)}: each model and the first less the second."""
    s = {m: sums(f, o, winter) for m, (f, o) in pairs.items()}
    n = next(iter(s.values()))[0].shape[0]
    pick = rng.integers(0, n, (WA.NBOOT, n))
    every = np.arange(n)
    a, b = pairs
    here = {m: cor(s[m], every) for m in pairs}
    boot = {m: cor(s[m], pick) for m in pairs}
    here[f"{a}-{b}"], boot[f"{a}-{b}"] = here[a] - here[b], boot[a] - boot[b]
    edges = [50 * (1 - WA.LEVEL), 50 * (1 + WA.LEVEL)]
    rows, reach, tests = {}, {}, []
    for m in here:
        lo, hi = np.percentile(boot[m], edges, 0)
        rows[m] = []
        for d in DAYS:
            x = boot[m][:, d - 1]
            p = min(1.0, 2 * (min((x <= 0).sum(), (x >= 0).sum()) + 1) / (WA.NBOOT + 1))
            rows[m].append({"w": n, "mean": float(here[m][d - 1]), "lo": float(lo[d - 1]), "hi": float(hi[d - 1]), "p": p})  # fmt: skip
        tests += rows[m]
        if m in pairs:
            reach[m] = [int(last_day(here[m])), *(int(v) for v in np.percentile(last_day(boot[m]), edges))]
    gap = last_day(boot[a]) - last_day(boot[b])
    reach[f"{a}-{b}"] = [reach[a][0] - reach[b][0], *(int(v) for v in np.percentile(gap, edges))]
    return rows, reach, tests


# ------------------------------------------------------------------------------------------------- the MJO
def mjo(a, common: list[int], want: np.ndarray):
    """{model: (forecast, observed)} (start, year, lead, 2) of the starts both models have an index for."""
    import mjo_drift as MD
    import xarray as xr

    _, years, fc, ob = MD.index(np.load(a.series), str(a.ref))
    err = fc - ob
    fixed = np.stack([fc[:, y] - MD.drift(np.delete(err, y, 1)) for y in range(len(years))], 1)
    cols = [list(years).index(y) for y in common]
    with np.load(a.ref / "gefs_mjo_hindcast.npz") as g:
        at = np.searchsorted(np.array(g["starts"], dtype="datetime64[D]"), want)
        gf = np.stack([g[k][at][:, :, [g_member(m) for m in WH.GEFS_PAIR]].mean(2) for k in ("fm1", "fm2")], -1)
    with xr.open_dataset(MD.OBSERVED) as d:
        obs = pd.DataFrame({"a": d.rmm1.values, "b": d.rmm2.values}, index=pd.DatetimeIndex(d.time.values))
    go = np.stack(
        [[obs.reindex(pd.date_range(pd.Timestamp(x), periods=LEADS)).to_numpy() for x in row] for row in want]
    )
    out = {MODEL: (fixed[:, cols, :LEADS], ob[:, cols, :LEADS]), GEFS: (gf[:, :, :LEADS], go)}
    ok = np.isfinite(gf).all((-1, -2)) & np.isfinite(go).all((-1, -2))
    print(f"MJO: {int(ok.sum())} of {ok.size} starts have both indices", flush=True)
    return {m: tuple(np.where(ok[:, :, None, None], x, np.nan) for x in fo) for m, fo in out.items()}


def g_member(name: str) -> int:
    """The position of a member in gefs_mjo_hindcast.npz (c00, p01, p02, p03)."""
    return R.MEMBERS.index(name)


# ------------------------------------------------------------------------------------------------- the vortex
def era5_numbers(stamps: pd.DatetimeIndex) -> np.ndarray:
    """(stamp, number of NUMBERS) from ERA5's zonal means: the wind at 60 N and the means poleward of 65 N."""
    lat = DT.LAT
    w = np.cos(np.deg2rad(lat)) * (lat >= 65)
    low = {v: DT.wb2(DT.UPPER[v], [100], stamps, lambda x: x.mean(-1))[:, 0] for v in "uzt"}
    top = DT.high(DT.UPPER["u"], 10, stamps)
    out = []
    for name, _, v, level in NUMBERS:
        if name.startswith("u60"):
            out.append(
                top[:, np.argmin(np.abs(DT.HALF - 60))] if level == 10 else low[v][:, np.argmin(np.abs(lat - 60))]
            )
        else:
            out.append(low[v] @ w / w.sum() / (DT.G0 if v == "z" else 1))
    return np.stack(out, -1).astype("float64")


def anomalies(fc: np.ndarray, truth: np.ndarray, day: np.ndarray, target: np.ndarray):
    """(forecast, observed) anomalies (target, lead, number) of the two-member means at `target`, positions in the
    library fc (start, member, lead, number) with its truth (start, lead, number) and start days `day`: each less the
    mean of the other winters' starts within POOL days on the common-year calendar, the forecast's over every member."""
    doy = R.noleap_doy(day)
    stamp = pd.DatetimeIndex(day)
    winter = (stamp.year + (stamp.month == 12)).to_numpy()
    f, o = np.empty((len(target), *truth.shape[1:])), np.empty((len(target), *truth.shape[1:]))
    for n, i in enumerate(target):
        gap = np.abs(doy - doy[i])
        pool = (np.minimum(gap, 365 - gap) <= POOL) & (winter != winter[i])
        f[n] = fc[i, :2].mean(0) - fc[pool].mean((0, 1))
        o[n] = truth[i] - truth[pool].mean(0)
    return f, o


def vortex(a, common: list[int], want: np.ndarray):
    """{number: {model: (forecast, observed)}} (start, year, lead, 1) anomalies of the paired starts."""
    import gefs_daily as GD

    names = [s[0] for s in GD.SCALARS]
    k = [names.index(n[0]) for n in NUMBERS]
    hc = DT.hindcast(("s",), lambda z: {"s": np.moveaxis(z["s"], 1, -1)[:, :LEADS, k]})["s"]  # start, year, member
    init = pd.DatetimeIndex([f"{y}-{md[:2]}-{md[2:]}" for md in DT.STARTS for y in DT.YEARS]).to_numpy()
    lib, days = {}, []
    for f in sorted(a.gefs.glob("gefs_hind2_*.npz")):
        with np.load(f) as z:
            pos = [[str(x) for x in z["scalars"]].index(n[0]) for n in NUMBERS]
            for key in z.files:
                if key.endswith("_s"):
                    days.append(np.datetime64(f"{key[:4]}-{key[4:6]}-{key[6:8]}"))
                    members = [str(m) for m in z[f"{key[:8]}_members"]]
                    order = [members.index(m) for m in (*WH.GEFS_PAIR, *(m for m in members if m not in WH.GEFS_PAIR))]
                    lib[days[-1]] = np.moveaxis(z[key][order][:, pos, :LEADS], 1, -1)
    days = np.array(sorted(days))
    missing = np.setdiff1d(want, days)
    if missing.size:
        raise SystemExit(f"the reforecast files lack {missing.size} starts, the first {missing[0]}")
    lead = np.arange(1, LEADS + 1) * np.timedelta64(24, "h")
    at00 = init.astype("datetime64[h]")[:, None] + lead
    g0 = days.astype("datetime64[h]")[:, None] + lead
    both = np.stack([g0 - np.timedelta64(12, "h"), g0], -1)
    stamps, where = np.unique(np.concatenate([at00.ravel(), both.ravel()]), return_inverse=True)
    era5 = era5_numbers(pd.DatetimeIndex(stamps))
    print(f"vortex: {len(days)} reforecast starts, ERA5 at {len(stamps)} times", flush=True)
    t_subs = era5[where[: at00.size]].reshape(*at00.shape, -1)
    t_gefs = era5[where[at00.size :]].reshape(*both.shape, -1).mean(2)
    shape = (len(DT.STARTS), len(DT.YEARS))
    f1, o1 = anomalies(hc.reshape(-1, *hc.shape[2:]), t_subs, init.astype("datetime64[D]"), np.arange(init.size))
    cols = [DT.YEARS.index(y) for y in common]
    f1, o1 = (x.reshape(*shape, *x.shape[1:])[:, cols] for x in (f1, o1))
    f2, o2 = anomalies(np.stack([lib[d] for d in days]), t_gefs, days, np.searchsorted(days, want.ravel()))
    f2, o2 = (x.reshape(*want.shape, *x.shape[1:]) for x in (f2, o2))
    return {
        n[0]: {MODEL: (f1[..., i : i + 1], o1[..., i : i + 1]), GEFS: (f2[..., i : i + 1], o2[..., i : i + 1])}
        for i, n in enumerate(NUMBERS)
    }


def main() -> None:
    from quantmet.stats import benjamini_hochberg

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", type=Path, required=True, help="aifssubs_hcseries.npz of release aifs-subs-ref-v1")
    ap.add_argument("--ref", type=Path, required=True, help="folder of gefs_mjo_ref.npz and gefs_mjo_hindcast.npz")
    ap.add_argument("--gefs", type=Path, required=True, help="folder of gefs_hind2_MM.npz, December to March")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    common = [y for y in DT.YEARS if y in WH.GEFS_YEARS]
    want = WH.gefs_starts(common)
    winter = WH.winters(common)
    rng = np.random.default_rng(20261229)
    groups, tests = {}, []

    def add(group: str, key: str, label: str, pairs: dict) -> None:
        ok = np.isfinite(pairs[GEFS][0][:, :, 0, 0])
        rows, reach, new = scored({m: tuple(np.nan_to_num(x) for x in fo) for m, fo in pairs.items()}, winter, rng)
        for r in new:
            r["n"] = int(ok.sum())
        tests.extend(new)
        groups.setdefault(group, []).append({"key": key, "label": label, "runs": int(ok.sum()), "rows": rows, "reach": reach})  # fmt: skip
        print(f"{label}: " + "; ".join(f"{m} " + " ".join(f"{x['mean']:+.2f}" for x in r) for m, r in rows.items()), flush=True)  # fmt: skip
        print(f"{label}, last day at {CLEAR}: {reach}", flush=True)

    add("mjo", "rmm", "MJO index (RMM1, RMM2)", mjo(a, common, want))
    for (key, label, *_), pairs in zip(NUMBERS, vortex(a, common, want).values(), strict=True):
        add("strat", key, label, pairs)
    for res, ok in zip(tests, benjamini_hochberg(np.array([x["p"] for x in tests]), WA.FDR), strict=True):
        WH.publish(res, ok)
    out = {
        "models": [MODEL, GEFS],
        "members": len(WH.GEFS_PAIR),
        "years": [min(common), max(common), len(common)],
        "starts": [f"{pd.Timestamp(f'2001-{md[:2]}-{md[2:]}'):%-d %b}" for md in (DT.STARTS[0], DT.STARTS[-1])],
        "days": list(DAYS),
        "clear": CLEAR,
        "test": {"level": WA.LEVEL, "fdr": WA.FDR, "tests": len(tests)},
        "groups": groups,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"{a.out}: {sum(1 for x in tests if not x.get('ns'))} of {len(tests)} tests pass", flush=True)


if __name__ == "__main__":
    main()
