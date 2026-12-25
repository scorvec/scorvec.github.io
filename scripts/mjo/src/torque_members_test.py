#!/usr/bin/env python3
"""Do the IFS-ENS members spread as widely over each mountain range's torque as the forecast errs? The test behind the
"Share of members" view of the angular-momentum page.

Input: the members of past 00 UTC runs (torque-backfill.yml's tq-members artifacts, torque_forecast.py
--members-archive) and ERA5's daily torques. Each range's anomalies lose the forecasts' standing offset from ERA5 (the
mean over days 1 to 5 of the other winter's runs, or of the same winter's where there is one winter only), as on the page.
By range and by forecast day:
  spread    the members' variance times (n + 1) / n over the squared error of their mean: 1 for honest members, below 1
            where they agree too much;
  bss       the Brier skill of the share of members beyond one standard deviation (either sign) over how often ERA5 is
            there at that time of year, with a 95 % interval from resampling BLOCK consecutive runs;
and over all ranges, by thirds of the forecast, the share the members gave against how often it happened.

    python src/torque_members_test.py --members parts/*/members.nc --out data/reference/torque_members_test.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import xarray as xr

from aam_page import NORMAL, RANGE_LEADS, RANGES, SHARE_HALF, era5, harm_eval, harm_fit, in_years
from doycal import noleap_doy

BLOCK, BOOT = 5, 2000  # runs three days apart: a block is two weeks
BINS = np.array([0, 5, 15, 30, 50, 70, 90, 100.01])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    M = xr.concat([xr.open_dataset(f).load() for f in a.members], "init").sortby("init")["mountain"]
    init, day = pd.DatetimeIndex(M.init.values), M.day.values
    winter = (init + pd.DateOffset(months=4)).year
    e = era5()
    norm = in_years(e.index, NORMAL)
    rng = np.random.default_rng(0)
    pick = [
        np.concatenate(
            [np.arange(s, s + BLOCK) % len(init) for s in rng.integers(0, len(init), len(init) // BLOCK + 1)]
        )
        for _ in range(BOOT)
    ]
    res = {"runs": len(init), "first": f"{init[0]:%Y-%m-%d}", "last": f"{init[-1]:%Y-%m-%d}", "ranges": {}}
    pool = []
    for c, nm in RANGES.items():
        y = e[f"rng_{c}"]
        anom = y - harm_eval(harm_fit(e.index[norm], y[norm]), e.index)
        sd = float(anom[norm].std(ddof=0))
        x = M.sel(range=nm).transpose("init", "member", "day").values.astype(float)
        obs = np.stack([anom.reindex(init + pd.Timedelta(days=int(d) - 1)).to_numpy() for d in day], 1)
        miss = (x.mean(1) - obs)[:, :RANGE_LEADS]
        for w in np.unique(winter):
            other = winter != w if (winter != w).any() else winter == w
            x[winter == w] -= np.nanmean(miss[other])
        n = x.shape[1]
        spread = (x.var(1, ddof=1) * (n + 1) / n).mean(0) / np.nanmean((x.mean(1) - obs) ** 2, 0)
        doy, z = noleap_doy(e.index[norm]), anom[norm].to_numpy() / sd
        gap = np.abs(doy[None] - noleap_doy(init)[:, None])
        near = np.minimum(gap, 365 - gap) <= SHARE_HALF
        gain = base = 0.0
        for way in (1, -1):
            usual = np.array([(way * z[k] >= 1).mean() for k in near])[:, None]
            share, hit = (way * x / sd >= 1).mean(1), (way * obs / sd >= 1).astype(float)
            gain, base = gain + (share - hit) ** 2, base + (usual - hit) ** 2
            pool.append((share, hit))
        bss = 1 - gain.mean(0) / base.mean(0)
        boot = np.array([1 - gain[k].mean(0) / base[k].mean(0) for k in pick])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        res["ranges"][c] = {
            k: np.round(v, 2).tolist() for k, v in (("spread", spread), ("bss", bss), ("lo", lo), ("hi", hi))
        }
        print(f"{c}  sd {sd:.1f}\n  spread " + " ".join(f"{v:5.2f}" for v in spread))
        print("  bss    " + " ".join(f"{v:5.2f}" for v in bss) + "\n  lo     " + " ".join(f"{v:5.2f}" for v in lo))
    share, hit = (np.stack([p[i] for p in pool]) * 100 for i in (0, 1))
    res["reliability"] = {}
    for tag, d0, d1 in (("1-5", 0, 5), ("6-10", 5, 10), ("11-15", 10, 15)):
        s, h = share[:, :, d0:d1].ravel(), hit[:, :, d0:d1].ravel()
        k = np.digitize(s, BINS) - 1
        rows = [
            [round(s[k == i].mean(), 1), round(h[k == i].mean(), 1), int((k == i).sum())]
            for i in range(len(BINS) - 1)
            if (k == i).any()
        ]
        res["reliability"][tag] = rows
        print(
            f"days {tag}: members' share -> happened (cases)  "
            + "  ".join(f"{p:.0f}->{q:.0f} ({m})" for p, q, m in rows)
        )
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, separators=(",", ":"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
