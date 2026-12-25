#!/usr/bin/env python3
"""Which reference pressure and terrain leave the mountain torque maps least of the model's distance from ERA5.

column_torque's zonal totals are the same whatever sea-level pressure it is given, but point by point the extrapolation
under a plateau is not: here the sea-level pressure is smoothed by a Gaussian of 0, 1, 2 and 4 degrees, with the model on
its own terrain (own) and with its surface pressure moved hydrostatically to ERA5's (era). For the first day of the
control's 00 UTC runs, saves the forecast-minus-ERA5 maps of each variant and ERA5's own maps (npz, 10^6 N m per m^2).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import scipy.ndimage as ndi

from aam import model_orography
from build_torque_map_clim import FINE, MSL, SP, cells, column_torque
from build_torque_map_offset import control
from torque_history_era5 import Grid, _open

SIGMAS = (0, 1, 2, 4)  # degrees
LAPSE, T0, G0, RD = 0.0065, 288.0, 9.80665, 287.05


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--every", type=int, default=9)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    G, era = Grid(), _open()
    t0 = pd.Timestamp(era.time.values[0])

    def era5(name, t):
        return np.asarray(era[name].isel(time=int((t - t0) / pd.Timedelta(hours=1))).values, dtype=np.float64)[::-1]

    def smooth(x, s):
        return ndi.gaussian_filter(x, 4 * s, mode=("nearest", "wrap")) if s else x

    def one(d):
        day, out = f"{d:%Y%m%d}", {}
        try:
            h = model_orography(day, "00")[0].reindex(latitude=G.lat, longitude=G.lon, method="nearest").values
            move = np.exp(-G0 * (G.h - h) / (RD * (T0 - LAPSE * 0.5 * (G.h + h))))
            for step, w in ((0, 0.25), (12, 0.5), (24, 0.25)):
                t = d + pd.Timedelta(hours=step)
                sp, msl, esp, emsl = (
                    control(day, step, "sp", G),
                    control(day, step, "msl", G),
                    era5(SP, t),
                    era5(MSL, t),
                )
                for s in SIGMAS:
                    m, e = smooth(msl, s), smooth(emsl, s)
                    obs = column_torque(G.h, esp, e, G.dl)
                    for k, v in (
                        (f"obs{s}", obs),
                        (f"own{s}", column_torque(h, sp, m, G.dl) - obs),
                        (f"era{s}", column_torque(G.h, sp * move, m, G.dl) - obs),
                    ):
                        out[k] = out.get(k, 0.0) + w * cells(v, FINE) / 1e6
        except Exception as e:  # noqa: BLE001
            return d, f"{type(e).__name__}: {e}"[:200]
        return d, {k: v.astype(np.float16) for k, v in out.items()}

    days, got, maps = pd.date_range(a.start, a.end, freq=f"{a.every}D"), [], []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for d, x in ex.map(one, days):
            print(f"  {d:%Y-%m-%d} {x if isinstance(x, str) else 'ok'}", flush=True)
            if not isinstance(x, str):
                got.append(f"{d:%Y-%m-%d}")
                maps.append(x)
    np.savez_compressed(a.out, days=np.array(got), **{k: np.stack([m[k] for m in maps]) for k in maps[0]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
