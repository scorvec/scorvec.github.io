#!/usr/bin/env python3
"""Reference for the surface response of the CMIP6 coupling test (ssw_imprint.py): the pattern and the ERA5 baseline.

    python build_ssw_imprint.py        # -> reference/ssw_imprint.nc (inputs: ERA5_STORE, committed references)

INPUTS. The CMIP6 composite (reference/cmip6_follow.nc); ERA5 daily sea-level pressure, WeatherBench2 1.5 deg, 0-90N,
1959- (the local ERA5 store, wb2_1p5_daily/slp: "Pa" in the attributes, hPa in the values).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "lib"))
import ssw_imprint as SI
from localdirs import env_dir
from strat_history import robust

FOLLOW = HERE / "reference" / "cmip6_follow.nc"
BASE = (1991, 2020)


def pattern():
    """(pattern, robust mask, lat, lon, models, leave-one-out patterns): the models' mean days 1-60 composite, zero where
    it is not robust; and the same from all models but one, for testing a model on a pattern it did not help make."""
    F = xr.open_dataset(FOLLOW)
    X = F.psl.sel(set="ssw_all").mean("window").values  # (model, lat, lon), hPa; both windows are 30 days
    m, sig, _, _ = robust(X)
    loo = []
    for k in range(X.shape[0]):
        mk, sk, _, _ = robust(np.delete(X, k, axis=0))
        loo.append(np.where(sk, mk, 0.0))
    return np.where(sig, m, 0.0), sig, F.lat.values, F.lon.values, [str(x) for x in F.model.values], np.array(loo)


def era5_boxes():
    """(times, (time, lat, lon) hPa) ERA5 daily sea-level pressure on the pattern's boxes."""
    files = sorted(env_dir("ERA5_STORE", "wb2_1p5_daily", "slp").glob("slp_*.nc"))
    times, parts, boxes = [], [], None
    for f in files:
        a = xr.open_dataset(f).slp.transpose("time", "latitude", "longitude")
        if boxes is None:
            boxes = SI.Boxes(a.latitude.values, a.longitude.values)
        v = a.values.astype(float)
        if np.nanmedian(v) > 5000:  # some years may hold Pa as the attribute says
            v /= 100.0
        parts.append(boxes(v))
        times.append(pd.DatetimeIndex(a.time.values))
    return times[0].append(times[1:]), np.concatenate(parts)


def main() -> int:
    P, sig, lat, lon, models, loo = pattern()
    nmod = len(models)
    print(f"pattern: {int(sig.sum())} of {sig.size} boxes robust, {P.min():+.2f} to {P.max():+.2f} hPa", flush=True)
    t, S = era5_boxes()
    print(f"ERA5: {len(t)} days, {t[0]:%Y-%m-%d} to {t[-1]:%Y-%m-%d}", flush=True)
    X = SI.design(t)
    base = (t.year >= BASE[0]) & (t.year <= BASE[1])
    V = S.reshape(len(t), -1)
    # the seasonal cycle from the base period, then each box's linear trend over the whole record
    harm = np.linalg.lstsq(X[base, :-1], V[base], rcond=None)[0]
    slope, icpt = np.polyfit(X[:, -1], V - X[:, :-1] @ harm, 1)
    harm[0] += icpt
    coef = np.vstack([harm, slope]).reshape(X.shape[1], *S.shape[1:])

    ds = xr.Dataset(
        {
            "pattern": (("lat", "lon"), P.astype("float32")),
            "robust": (("lat", "lon"), sig.astype("int8")),
            "baseline": (("term", "lat", "lon"), coef.astype("float64")),
            "pattern_loo": (("model", "lat", "lon"), loo.astype("float32")),
        },
        coords={"lat": lat, "lon": lon, "term": np.arange(X.shape[1]), "model": models},
    )
    ds.attrs = {
        "title": "CMIP6 post-SSW sea-level pressure pattern and the ERA5 baseline of its projection",
        "builder": "scripts/strat/build_ssw_imprint.py",
        "pattern": f"cmip6_follow.nc psl, set ssw_all, days 1-60, mean of {nmod} models, robust boxes only (FDR 10 %, "
        ">= 80 % sign agreement)",
        "baseline": f"ERA5 {BASE[0]}-{BASE[1]}, {SI.HARMONICS} annual harmonics on the 366-slot day of year, linear "
        f"trend per box over the whole record, years from {SI.EPOCH:%Y-%m-%d}",
        "units": "index: 1 = the CMIP6 composite's amplitude; pattern and baseline hPa",
    }
    ds.to_netcdf(SI.REF)
    print(f"wrote {SI.REF.relative_to(REPO)} ({SI.REF.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
