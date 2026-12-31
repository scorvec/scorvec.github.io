#!/usr/bin/env python3
"""The MJO and the nation's gas-weighted degree days in the AIFS-SUBS hindcast: the series the comparison is made from.

    python mjo_degdays.py --fit aifssubs_degdays_fit.npz --bands era5_rmm_bands.npz --out aifssubs_hcseries.npz

Every packed start of release aifs-subs-hindcast-v1 (hindcast.py) that exists is read in turn and dropped again:
  start, year    the start date MMDD and its year
  band           (start, member, field, lead day, 144): the 15S-15N means of gefs_daily.BANDF on the RMM longitudes
  prior          (start, field, 144): ERA5's means over the 120 days before the start, the index's low-frequency filter
  daily          (start, lead day, division): the two members' mean 00 UTC temperature at each climate division's cell, F
  weekly         (start, member, week, division): the same for each member's weekly means
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
from hindcast import STARTS, YEARS

RELEASE = "https://github.com/scorvec/scorvec.github.io/releases/download/aifs-subs-hindcast-v1/"
FILTER = 120  # days


def main(a):
    import gefs_mjo as M
    import reduce

    GD, _ = reduce.modules()

    cell = np.load(a.fit)["cell"]
    era5 = np.load(a.bands)
    day = pd.DatetimeIndex(era5["time"])
    era5 = np.stack([era5[t] for t in GD.BANDF], 1)  # (day, field, 144)

    def divisions(q):
        t = GD.unpack("t2m", q)[..., *reduce.US_BOX]
        return ((t.reshape(*t.shape[:-2], -1)[..., cell] - 273.15) * 1.8 + 32.0).astype("float32")

    out = {k: [] for k in ("start", "year", "band", "prior", "daily", "weekly")}
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "hc.npz"
        for md in STARTS:
            for y in YEARS:
                try:
                    urllib.request.urlretrieve(f"{RELEASE}hc_{md}_{y}.npz", f)
                except urllib.error.HTTPError as e:
                    if e.code != 404:
                        raise
                    continue
                with np.load(f) as z:
                    out["band"].append(M.to25(z["band"].astype("float64")).astype("float32"))
                    out["daily"].append(divisions(z["d_t2m"]))
                    out["weekly"].append(divisions(z["w_t2m"]))
                init = pd.Timestamp(f"{y}-{md[:2]}-{md[2:]}")
                before = (day < init) & (day >= init - pd.Timedelta(days=FILTER))
                if before.sum() != FILTER:
                    sys.exit(f"{init:%Y-%m-%d}: {before.sum()} of the {FILTER} days before it")
                out["prior"].append(era5[before].mean(0).astype("float32"))
                out["start"].append(md)
                out["year"].append(y)
            print(md, out["start"].count(md), "years", flush=True)
    np.savez_compressed(a.out, weeks=np.array(GD.WEEKS), **{k: np.stack(v) for k, v in out.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", required=True, help="the degree-day fit (degdays_fit.py), for the divisions' cells")
    p.add_argument("--bands", required=True, help="ERA5's band means (scripts/mjo/src/rmm_era5.py)")
    p.add_argument("--out", required=True)
    main(p.parse_args())
