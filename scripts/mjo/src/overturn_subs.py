#!/usr/bin/env python3
"""AIFS-SUBS weeks 3-6 of the Hadley cells: the model's drift there against ERA5, measured on its hindcast, and the
skill that decides which weeks the strength chart shows (hadley_timeseries.py).

  HINDCAST  release aifs-subs-hindcast-zonal-v1 (scripts/aifssubs/hindcast.py): the two members' mean zonal-mean v by lead
            day, ten weekly starts from 22 December to 23 February in each of twenty years, on build_hadley_clim's rows.
  TRUTH     ERA5 at 00 UTC on the same days (WeatherBench2, the same rows).
  DRIFT     per start date, week, level and row: the twenty years' mean error. A run takes the start dates near its own,
            the nearer the more (hindcast.start_weights), and has no drift outside the hindcast's season.
  SKILL     the hindcast less the drift, measured without the start's July-June year, as the streamfunction from 40S to
            40N and as the chart's four metrics, against the ERA5 1991-2020 normals the chart uses: the mean-squared-error
            skill score, its interval and one-sided p-value from a bootstrap over whole July-June years, Benjamini-
            Hochberg over every target and week. A target shows a week when it survives and reaches
            hadley_slp_ref.MIN_SKILL, from week 3 up to the first that fails.
  FAIR      the hindcast holds the mean of two members, which misses by more than the live run's 101 do. How much more is
            measured on a live run: the mean squared distance of its pairs' means from the whole run, per target and week,
            taken off every start's squared error (overturn_rf.py takes it from its own members).

    python src/overturn_subs.py verify --held DIR --live aifssubs_hadley_<date>.npz     # DIR: hcv_<MMDD>_<year>.npz
                                                                                       # -> REF (committed)
"""

from __future__ import annotations

import pyproj  # noqa: F401  (load pyproj's libproj before xarray)

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
sys.path.append(str(Path(__file__).resolve().parents[2] / "aifssubs"))
import build_hadley_clim as B
import hadley_enso as E
import hadley_slp_ref as R
import mmsf
from hindcast import STARTS, drift_at, start_weights
from overturn_rf import HADLEY_LAT, P_HPA, P_PA, season_year

REF = Path(__file__).resolve().parent.parent / "data" / "reference" / "overturn_subs.npz"  # drift, and skill as JSON
WEEKS = ((15, 21), (22, 28), (29, 35), (36, 42))  # lead days, 00 UTC of each
TARGETS = ("psi", *E.KEYS)


def week_mid(start: pd.Timestamp, w: int) -> float:
    """The common-year day of the middle of week w of the run started on start."""
    return float(R.doy_of(pd.DatetimeIndex([start + pd.Timedelta(days=sum(WEEKS[w]) / 2)]))[0])


def weekly(q: np.ndarray, scale: float) -> np.ndarray:
    """(..., week, lev, row) means of a packed file's days (..., lead day from day 1, lev, row)."""
    return np.stack([q[..., a - 1 : z, :, :].mean(-3) for a, z in WEEKS], axis=-3) / scale


def hindcast(held: Path) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Every held start and its weekly means (start, week, lev, row)."""
    starts, rows = [], []
    for p in sorted(held.glob("hcv_*.npz")):
        _, md, year = p.stem.split("_")
        with np.load(p) as f:
            if not (np.allclose(f["lat"], B.LAT15) and np.allclose(f["lev"], P_HPA)):
                raise SystemExit(f"{p.name}: not on the climatology's rows and levels")
            rows.append(weekly(f["q"].astype(np.float32), float(f["scale"])))
        starts.append(pd.Timestamp(f"{year}-{md[:2]}-{md[2:]}"))
    return pd.DatetimeIndex(starts), np.stack(rows)


def truth(starts: pd.DatetimeIndex) -> np.ndarray:
    """ERA5's weekly means on the same days (start, week, lev, row)."""
    out = np.full((len(starts), len(WEEKS), P_HPA.size, B.LAT15.size), np.nan, np.float32)
    season = season_year(starts)
    for y in np.unique(season):
        mine = np.flatnonzero(season == y)
        first, last = starts[mine].min(), starts[mine].max()
        era = B.fetch_wb2(first + pd.Timedelta(days=WEEKS[0][0]), last + pd.Timedelta(days=WEEKS[-1][1]))
        row = {pd.Timestamp(d): i for i, d in enumerate(era["date"])}
        for i in mine:
            for w, (a, z) in enumerate(WEEKS):
                days = [row.get(starts[i] + pd.Timedelta(days=d)) for d in range(a, z + 1)]
                if None not in days:
                    out[i, w] = era["vbar"][days].mean(0)
    return out


def by_start(err: np.ndarray, starts: pd.DatetimeIndex, keep: np.ndarray) -> np.ndarray:
    """The mean error of each start date (STARTS, week, lev, row) over the starts in keep."""
    md = starts.strftime("%m%d").to_numpy()
    return np.stack([err[keep & (md == s)].mean(0) for s in STARTS])


def scores(vb: np.ndarray) -> tuple[np.ndarray, dict]:
    """The streamfunction of a week's zonal-mean v, and its cells' metrics."""
    psi = mmsf.streamfunction(vb, P_PA, B.LAT15)
    return psi, B.sample_metrics(psi, P_HPA, B.LAT15)


def run_members(path: Path) -> tuple[pd.Timestamp, np.ndarray]:
    """A live run's date and its members' weekly means (member, week, lev, row)."""
    with np.load(path) as f:
        return pd.Timestamp(path.stem.rsplit("_", 1)[1]), weekly(f["q"].astype(np.float32), float(f["scale"]))


def pair_excess(vb: np.ndarray, seed: int = 1) -> np.ndarray:
    """(week, target): how much larger the squared error of two members' mean is than that of all of vb's members (member,
    week, lev, row): the pairs' mean squared distance from the whole run, less the share the whole run itself misses by."""
    order = np.random.default_rng(seed).permutation(len(vb))[: len(vb) // 2 * 2].reshape(-1, 2)
    out = np.full((vb.shape[1], len(TARGETS)), np.nan)
    for w in range(vb.shape[1]):
        psi, met = zip(*(scores(v[w]) for v in vb), strict=True)
        psi2, met2 = zip(*(scores(vb[p, w].mean(0)) for p in order), strict=True)
        psi = np.stack(psi)[:, :, HADLEY_LAT]
        far = ((np.stack(psi2)[:, :, HADLEY_LAT] - psi.mean(0)) ** 2).sum((1, 2)).mean()
        out[w, 0] = far - psi.var(0, ddof=1).sum() / len(vb)
        for t, key in enumerate(E.KEYS, start=1):
            one, two = (np.array([m[key] for m in x], float) for x in (met, met2))
            one, two = one[np.isfinite(one)], two[np.isfinite(two)]
            if one.size > 1 and two.size:
                out[w, t] = ((two - one.mean()) ** 2).mean() - one.var(ddof=1) / one.size
    return out


def verify(held: Path, newest: Path, seed: int = 1) -> dict:
    starts, fc = hindcast(held)
    obs = truth(starts)
    err = fc - obs
    if not np.isfinite(err).all():
        raise SystemExit("ERA5 is missing days of the hindcast's weeks")
    season = season_year(starts)
    drift = by_start(err, starts, np.ones(len(starts), bool)).astype(np.float32)
    run, members = run_members(newest)
    if (now := drift_at(run, {"starts": np.array(STARTS), "drift": drift}, "drift")) is None:
        raise SystemExit(f"{newest.name}: outside the hindcast's season")
    excess = pair_excess(members - now, seed)
    cm, cl = xr.open_dataarray(mmsf.CLIM), xr.open_dataset(B.OUT)
    S = {k: np.full((len(starts), len(WEEKS), len(TARGETS)), np.nan) for k in ("fc", "raw", "ref")}
    for y in np.unique(season):
        table = by_start(err, starts, season != y)
        for i in np.flatnonzero(season == y):
            off = np.tensordot(start_weights(starts[i], STARTS), table, 1)
            for w in range(len(WEEKS)):
                mid = week_mid(starts[i], w)
                psi_o, met_o = scores(obs[i, w])
                S["ref"][i, w, 0] = ((mmsf.clim_psi(cm, mid) - psi_o)[:, HADLEY_LAT] ** 2).sum()
                got = {
                    "fc": scores(fc[i, w] - off[w]),
                    "raw": scores(fc[i, w]),
                }
                for k, (psi, _) in got.items():
                    S[k][i, w, 0] = ((psi - psi_o)[:, HADLEY_LAT] ** 2).sum()
                for t, key in enumerate(E.KEYS, start=1):
                    e = {k: (met[key] - met_o[key]) ** 2 for k, (_, met) in got.items()}
                    e["ref"] = (E.clim_at(cl, key, [mid], "mean")[0] - met_o[key]) ** 2
                    if np.isfinite(list(e.values())).all():
                        for k, v in e.items():
                            S[k][i, w, t] = v
    S["fc"] -= excess
    names, block = np.unique(season, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, names.size, (R.BOOT, names.size))
    counts = np.stack([np.bincount(x, minlength=names.size) for x in draws])
    res = {
        kind: [R.skill_test(S[kind][..., t], S["ref"][..., t], block, names.size, counts) for t in range(len(TARGETS))]
        for kind in ("fc", "raw")
    }
    passed = R.bh(np.concatenate([r[3] for r in res["fc"]])).reshape(len(TARGETS), len(WEEKS))
    doc = {
        "starts": len(starts),
        "first": f"{starts.min():%Y-%m-%d}",
        "last": f"{starts.max():%Y-%m-%d}",
        "years": int(names.size),
        "fair": {"run": f"{run:%Y-%m-%d}", "members": len(members)},
        "weeks": [list(w) for w in WEEKS],
        "targets": {},
    }
    for t, name in enumerate(TARGETS):
        s, lo, hi, p = res["fc"][t]
        ok = passed[t] & (s >= R.MIN_SKILL)
        doc["targets"][name] = {
            "show": int(np.cumprod(ok).sum()),  # weeks 3 .. 3 + show - 1
            "msss": np.round(s, 3).tolist(),
            "ci": [np.round(lo, 3).tolist(), np.round(hi, 3).tolist()],
            "p": np.round(p, 4).tolist(),
            "excess": np.round(excess[:, t] * len(starts) / np.nansum(S["ref"][..., t], 0), 3).tolist(),  # in MSSS
            "msss_no_drift": np.round(res["raw"][t][0], 3).tolist(),
            "scored": np.isfinite(S["fc"][..., t]).sum(0).tolist(),
        }
        print(f"  {name:13s}", json.dumps(doc["targets"][name]))
    np.savez_compressed(REF, starts=np.array(STARTS), drift=drift, skill=json.dumps(doc))
    return doc


def live(path: Path) -> dict | None:
    """The weeks a run's file (reduce.py's aifssubs_hadley_<date>.npz) puts on the chart: {"run", "end", "members", and per
    metric (member, week shown)}, every member less the drift; None out of the hindcast's season or with no week that
    passed."""
    if not REF.exists():
        return None
    run, vb = run_members(path)
    with np.load(REF) as ref:
        drift = drift_at(run, ref, "drift")
        show = {k: v["show"] for k, v in json.loads(str(ref["skill"]))["targets"].items() if k in E.KEYS}
    if drift is None or not any(show.values()):
        return None
    vb = vb - drift
    met = [[scores(vb[m, w])[1] for w in range(len(WEEKS))] for m in range(len(vb))]
    return {
        "run": run,
        "end": pd.DatetimeIndex([run + pd.Timedelta(days=z) for _, z in WEEKS]),
        "members": len(vb),
        **{k: np.array([[x[k] for x in m[: show[k]]] for m in met], float) for k in E.KEYS},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True).add_parser("verify")
    s.add_argument("--held", type=Path, required=True)
    s.add_argument("--live", type=Path, required=True, help="a live run in the hindcast's season")
    a = ap.parse_args()
    verify(a.held, a.live)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
