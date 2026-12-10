#!/usr/bin/env python3
"""Build the seed of the MJO chart's drift archive (mjo_chi.py): the AIFS-ENS control's 200 hPa velocity potential,
15°S-15°N, at days 1-15 of the given 00 UTC runs, from the Google mirror. Writes scripts/mjo/data/reference/
mjo_chi_drift_seed.nc (committed), which stands in for the rolling archive on the frames branch until that holds
DRIFT_WINDOW days of runs of its own. With --map, the seed of the maps' archive instead (mjo_chi_map.py): the whole
tropical strip in zonal wavenumbers, mjo_chi_drift_map_seed.nc, from the mean of all 51 members (the maps' archive
holds ensemble means, and a single member's errors would weigh on a drift fitted at every latitude). Each run's 0-h field is printed against the χ history's analysis of that
time: the two come from one solver, so they should agree to rounding. Run by hand; no workflow runs it.

    python src/build_mjo_chi_drift.py 20260729 20260803 20260808
    python src/build_mjo_chi_drift.py --map 20261012 20261016 ...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
sys.path.insert(0, str(Path(__file__).parent))
import mjo_chi
import mjo_chi_map
import store as ecmwf
import walker_chi as wc

STEPS = tuple(range(24, 361, 24))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="+", help="00 UTC run dates, YYYYMMDD")
    ap.add_argument("--map", action="store_true", help="the maps' seed (whole strip, 51 members), not the chart's")
    a = ap.parse_args()
    t0 = time.time()
    ku = dict(engine="cfgrib", backend_kwargs={"indexpath": ""})
    hours = np.array(STEPS)
    hist = wc.load_history(wc.SEED)
    types = ("cf", "pf") if a.map else ("cf",)
    runs = []
    for date in sorted(set(a.dates)):
        cyc = ecmwf.Cycle(date, "00")
        try:
            w = {
                (typ, par): xr.open_dataset(
                    ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", typ, par, "pl", (200,), (0, *STEPS))), **ku
                )[par]
                for typ in types
                for par in "uv"
            }
        except Exception as ex:  # noqa: BLE001
            print(f"  {cyc.tag}: not available ({str(ex)[:60]})", flush=True)
            continue
        fc, strip = [], []
        for h in (0, *STEPS):
            step = np.timedelta64(h, "h")
            chis = []
            for typ in types:
                u, v = (w[typ, par].sel(step=step).load() for par in "uv")
                pairs = zip(
                    *(x.transpose("number", ...) if "number" in x.dims else x.expand_dims("number") for x in (u, v))
                )
                for uk, vk in pairs:
                    chi, lat, lon = wc.chi_strip(uk, vk)
                    chis.append(chi.astype(float))
            chi = np.mean(chis, 0)
            fc.append(mjo_chi.band_mean(chi, lat))
            strip.append(chi / 1e6)
        at = pd.Timestamp(date)
        if hist is not None and at in hist.time.values:
            an = mjo_chi.band_mean(hist.sel(level=200, time=at).values.astype(float), lat)
            check = f", 0 h against the history: rms {np.sqrt(((fc[0] - an) ** 2).mean()):.3f}"
        else:
            check = ""
        lon = lon[:-1] if np.isclose(lon[-1] - lon[0], 360.0) else lon
        if a.map:
            runs.append(mjo_chi_map.drift_entry(at, hours, np.stack(strip[1:])[..., : lon.size], lat, len(chis)))
        else:
            runs.append(mjo_chi.drift_entry(at, hours, np.stack(fc[1:])[:, : lon.size], lon, 1))
        print(f"  {cyc.tag} ok ({len(runs)}, {time.time() - t0:.0f}s){check}", flush=True)
    if not runs:
        print("no run found: the seed stays")
        return 1
    ds = xr.concat(runs, dim="init")
    out = mjo_chi_map.MAP_SEED if a.map else mjo_chi.DRIFT_SEED
    mjo_chi.write_drift(out, ds)
    print(
        f"seed: {ds.sizes['init']} runs {str(ds.init.values[0])[:10]} … {str(ds.init.values[-1])[:10]}, "
        f"{out.stat().st_size / 1e3:.0f} kB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
