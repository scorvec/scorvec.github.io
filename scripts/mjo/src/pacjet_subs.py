#!/usr/bin/env python3
"""The North Pacific jet in weeks 3-6 from AIFS-SUBS, member by member: skill on its hindcast, and the live figure.

The jet indices are defined on the 250 hPa zonal wind (pacjet_ref.nc); AIFS-SUBS keeps 200 hPa. Its anomaly from ERA5's
200 hPa normal is projected on the same patterns: in ERA5, November to April 1991-2020, weekly means of the indices read
that way correlate at 0.99 (PC1) and 0.98 (PC2) with the 250 hPa ones, SCALE being the slope between them.

    python pacjet_subs.py test --ref era5_00z_1991-2020.npz            aifs-subs-drift.yml, jet=true: -> SKILL
    python pacjet_subs.py live --date 20261225 --npz aifssubs_jet_20261225.npz --clim aifssubs_clim_20261225.npz
        --out-dir assets/aifssubs

test    the hindcast (release aifs-subs-hindcast-v1: ten weekly starts, 22 December to 23 February, twenty years, two
        members) against ERA5's own indices. The model's drift is one number per index and week, the mean error over
        the starts of the other winters, scaled down by the share of its square that sampling does not explain. Score,
        bootstrap over winters and the rule for showing a week are those of the GEFS weeks (pacjet_rf.py); the members'
        mean error is made fair for the live ensemble.
live    every member of a run started within a week of the hindcast's dates (hindcast.start_weights), less the drift:
        -> data/pacjet_aifssubs.json, pacjet_aifssubs_ext.webp and, where both indices passed, the phase diagram of the
        first week, pacjet_aifssubs_phase.webp (drawn by pacjet_ext.py). Outside those dates nothing is written.
"""

from __future__ import annotations

import pyproj  # noqa: F401  (load pyproj's libproj before xarray/eccodes)

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parents[1] / d) for d in ("aifssubs", "gefs", "lib"))]
import hadley_slp_ref as R
import hindcast as HI
import pacjet_core as PC
import pacjet_ext as X
from doycal import noleap_doy

REF = HERE.parent / "data" / "reference"
SKILL = REF / "pacjet_subs_skill.json"
WEEKS = [(15, 21), (22, 28), (29, 35), (36, 42)]
FIRST = 2  # their place in reduce.py's weeks
LIVE = 101
SCALE = np.array([1.05, 1.00])
NAMES = ("pc1", "pc2")
ROWS = np.round((90.0 - PC.EOF_LAT) / 1.5).astype(int)  # of the 1.5 deg grid, north to south from 90 N, east from 0
COLS = np.round(PC.EOF_LON / 1.5).astype(int)


def sector(x: np.ndarray) -> np.ndarray:
    """(..., 121, 240) of the 1.5 deg grid -> the jet's (..., 47, 133), latitude ascending."""
    return x[..., ROWS[:, None], COLS]


def days_of(init: pd.Timestamp, w: int) -> pd.DatetimeIndex:
    return pd.date_range(init + pd.Timedelta(days=WEEKS[w][0]), init + pd.Timedelta(days=WEEKS[w][1]))


def indices(anom: np.ndarray, init: pd.Timestamp, ref: xr.Dataset) -> np.ndarray:
    """(..., week, 47, 133) 200 hPa wind anomalies -> (..., week, 2) indices on each week's month; NaN out of season."""
    out = np.full((*anom.shape[:-2], 2), np.nan)
    for w in range(len(WEEKS)):
        month = int(days_of(init, w)[3].month)
        if bool(ref.in_season.sel(month=month)):
            out[..., w, :] = PC.project(anom[..., w, :, :], ref.proj.sel(month=month).values) * SCALE
    return out


def normals(path: str) -> np.ndarray:
    """ERA5's 00 UTC 200 hPa zonal wind normal on the jet's grid, (73 five-day centres, 47, 133)."""
    with np.load(path) as f:
        return sector(f[next(k for k in f.files if k.endswith("_u200"))].astype("float64"))


def normal_at(n: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    """The five-day centres (days 1, 6, ... of the common year) between which reduce.py's normals are read."""
    doy = np.asarray(noleap_doy(days), float)
    k = np.floor((doy - 1) / 5).astype(int) % 73
    w = ((doy - (1 + 5 * k)) / 5.0)[:, None, None]
    return (1 - w) * n[k] + w * n[(k + 1) % 73]


def shrunk(err: np.ndarray, winter: np.ndarray) -> np.ndarray:
    """(start, ...) errors -> their mean over winters, scaled by the share of its square sampling does not explain."""
    m = np.stack([np.nanmean(err[winter == y], axis=0) for y in np.unique(winter)])
    mean, var = np.nanmean(m, 0), np.nanvar(m, 0, ddof=1) / np.isfinite(m).sum(0)
    return mean * np.clip(1 - var / np.maximum(mean**2, 1e-12), 0, 1)


def test(a) -> int:
    import drift_test as DT
    import gefs_daily as GD
    import tail_test as TT

    ref = xr.open_dataset(REF / "pacjet_ref.nc").load()
    pc = pd.DataFrame(ref.pc.values.astype(float), index=pd.DatetimeIndex(ref.time.values).normalize())
    norm = normals(a.ref)
    inits = [pd.Timestamp(f"{y}-{md[:2]}-{md[2:]}") for md in HI.STARTS for y in HI.YEARS]

    def one(init):
        z = TT.arrays(f"{DT.RELEASE}hc_{init:%m%d}_{init.year}.npz", ("w_u200",))
        u = sector(GD.unpack("u200", z["w_u200"]))[:, FIRST : FIRST + len(WEEKS)]
        clim = np.stack([normal_at(norm, days_of(init, w)).mean(0) for w in range(len(WEEKS))])
        return indices(u - clim, init, ref)

    with ThreadPoolExecutor(8) as pool:
        f = np.stack(list(pool.map(one, inits)))  # (start, member, week, index)
    o = np.full((len(inits), len(WEEKS), 2), np.nan)
    for i, init in enumerate(inits):
        for w in range(len(WEEKS)):
            o[i, w] = pc.reindex(days_of(init, w)).mean(skipna=False).values
    o[~np.isfinite(f[:, 0])] = np.nan
    starts = pd.DatetimeIndex(inits)
    winter = (starts.year + (starts.month >= 7)).to_numpy()
    err = f.mean(1) - o
    cv = np.stack([shrunk(err[winter != y], winter[winter != y]) for y in winter])
    names, block = np.unique(winter, return_inverse=True)
    rng = np.random.default_rng(1)
    counts = np.stack([np.bincount(x, minlength=names.size) for x in rng.integers(0, names.size, (R.BOOT, names.size))])
    fair = (1.0 / f.shape[1] - 1.0 / LIVE) * f.var(1, ddof=1)
    res = {
        kind: [
            np.stack(x)
            for x in zip(*(R.skill_test(((e**2) - fair)[..., k], (o**2)[..., k], block, names.size, counts) for k in (0, 1)), strict=True)
        ]
        for kind, e in (("fc", err - cv), ("raw", err))
    }  # fmt: skip
    passed = R.bh(res["fc"][3].ravel()).reshape(2, len(WEEKS))
    drift = shrunk(err, winter)
    doc = {
        "members": int(f.shape[1]),
        "live_members": LIVE,
        "starts": len(inits),
        "scored": np.isfinite(o[..., 0]).sum(0).tolist(),
        "winters": int(names.size),
        "weeks": [list(w) for w in WEEKS],
        "score": "MSSS against ERA5's climatology; the members' mean error made fair for the live ensemble",
        "bootstrap": R.BOOT,
        "blocks": "winters",
        "cross_validation": "drift refitted without the start's winter",
        "fdr_q": R.FDR_Q,
        "min_skill": R.MIN_SKILL,
        "targets": {},
    }
    for k, name in enumerate(NAMES):
        ok = passed[k] & (res["fc"][0][k] >= R.MIN_SKILL)
        show = int(np.argmin(np.r_[ok, False]))
        x, y = (err - cv + o)[..., k], o[..., k]
        good = np.isfinite(x) & np.isfinite(y)
        doc["targets"][name] = {
            "show": show,
            "msss": np.round(res["fc"][0][k], 3).tolist(),
            "ci": np.round([res["fc"][1][k], res["fc"][2][k]], 3).tolist(),
            "p": np.round(res["fc"][3][k], 4).tolist(),
            "msss_no_drift": np.round(res["raw"][0][k], 3).tolist(),
            "correlation": [round(float(np.corrcoef(x[g, w], y[g, w])[0, 1]), 3) for w, g in enumerate(good.T)],
            "obs_sd": [round(float(y[g, w].std()), 3) for w, g in enumerate(good.T)],
            "drift": np.round(drift[:, k], 3).tolist(),
        }
        print(name, json.dumps(doc["targets"][name]), flush=True)
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    return 0


def live(a) -> int:
    import gefs_daily as GD

    init = pd.Timestamp(a.date)
    skill = json.loads(SKILL.read_text())
    if HI.start_weights(init, HI.STARTS) is None:
        print(f"{init:%Y-%m-%d} is outside the hindcast's start dates: nothing drawn")
        return 0
    ref = xr.open_dataset(REF / "pacjet_ref.nc").load()
    with np.load(a.npz) as z, np.load(a.clim) as c:
        u = GD.unpack("u200", z["w_u200"])[:, FIRST : FIRST + len(WEEKS)]
        daily = sector(c["d_u200"].astype("float64"))
    clim = np.stack([daily[p - 1 : q].mean(0) for p, q in WEEKS])
    drift = np.stack([skill["targets"][k]["drift"] for k in NAMES], -1)
    pcs = indices(u - clim, init, ref) - drift
    doc = {
        "model": "aifssubs",
        "label": "AIFS-SUBS",
        "init": f"{init:%Y-%m-%dT00:00Z}",
        "members": len(pcs),
        "show": {k: skill["targets"][k]["show"] for k in NAMES},
        "weeks": [],
    }
    for w in range(max(doc["show"].values())):
        days = days_of(init, w)
        row = {"week": w + 3, "from": f"{days[0]:%Y-%m-%d}", "to": f"{days[-1]:%Y-%m-%d}", "month": int(days[3].month)}
        ok = np.isfinite(pcs[0, w, 0])
        row["targets"] = {k: X.summary(pcs[:, w, i]) for i, k in enumerate(NAMES) if ok and doc["show"][k] > w}
        if len(row["targets"]) == len(NAMES):
            row["phase"] = X.phase_odds(ref, pcs[:, w, 0], pcs[:, w, 1], row["month"])
        doc["weeks"].append(row)
    X.mark(doc)
    doc["generated"] = f"{dt.datetime.now(dt.UTC):%Y-%m-%dT%H:%MZ}"
    out = Path(a.out_dir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    if any(r["targets"] for r in doc["weeks"]):
        X.render(doc, skill, out / "pacjet_aifssubs_ext.webp")
    if any("phase" in r for r in doc["weeks"]):
        X.render_phase(
            doc, HERE.parents[2] / "assets" / "sst" / "data" / "pacjet_aifs.json", out / "pacjet_aifssubs_phase.webp"
        )
    (out / "data" / "pacjet_aifssubs.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    for r in doc["weeks"]:
        print(r["week"], r["from"], {k: (t["mean"], t["above"], t["sig"]) for k, t in r["targets"].items()})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("test")
    s.add_argument("--ref", required=True)
    s.add_argument("--out", type=Path, default=SKILL)
    s = sub.add_parser("live")
    for k in ("--date", "--npz", "--clim", "--out-dir"):
        s.add_argument(k, required=True)
    a = ap.parse_args()
    return test(a) if a.cmd == "test" else live(a)


if __name__ == "__main__":
    raise SystemExit(main())
