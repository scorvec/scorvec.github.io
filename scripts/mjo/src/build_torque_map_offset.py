#!/usr/bin/env python3
"""The standing distance of the IFS torque maps from ERA5 (torque_maps.py takes it off), cell by cell.

The forecast's surface pressure sits on the model's terrain and ERA5's on its own, and the mountain torque density of the
two differs by a nearly constant pattern along every steep slope. It is measured where the
forecast has had least time to err: the first day of the control's 00 UTC runs (stream oper; the ensemble shares its grid
and terrain since cycle 48r1) minus ERA5 over the same 24 hours, both in the form of torque_forecast.py:
  mountain  the trapezoid of column_torque at 0, 12 and 24 h, each on its own terrain, on 0.5-degree cells;
  friction  -a cos(phi) tau, the model's from ewss accumulated over the day, ERA5's the mean of the stress at 00, 06, 12
            and 18 UTC (build_torque_map_clim.py).
Mean and one annual harmonic over the runs taken (friction on 1.25-degree cells). It belongs to a model cycle: run it again
when ECMWF changes the model or its terrain (--start at the first run of the new cycle once a season is in).

    python src/build_torque_map_offset.py --start 2025-12-20 --end 2026-12-18 --every 3 --out data/reference/torque_map_offset.nc
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
import rangefetch as rf
from aam import decode, model_orography
from build_torque_map_clim import BLOCK, FINE, FRIC_HOURS, MSL, SP, STRESS, cells, column_torque, harmonics
from torque_history_era5 import HU, A, Grid, _open

NCOEF = 3  # mean and one annual harmonic
MIN_RUNS = 60


def control(day: str, step: int, param: str, G: Grid) -> np.ndarray:
    """A surface field of the 00 UTC control at `step`, on ERA5's grid."""
    for path, idx in rf.oper_files(day, "00", "ifs", step, levtypes=("sfc",)):
        want = [e for e in idx if e.get("param") == param and e.get("levtype", "sfc") == "sfc"]
        if want:
            x = decode(rf.fetch_ranges(path, rf.coalesce(want[:1]))).isel(step=0, drop=True)
            return x.reindex(latitude=G.lat, longitude=G.lon, method="nearest").values.astype(np.float64)
    raise LookupError(f"no {param} at {step} h")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--every", type=int, default=3, help="days between the runs taken")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs-out", help="every run's difference maps as well: the start of two npz files' names")
    a = ap.parse_args()

    G, era = Grid(), _open()
    t0 = pd.Timestamp(era.time.values[0])
    drag = -(A * np.cos(np.deg2rad(G.lat))[:, None])

    def era5(name, t):
        x = np.asarray(era[name].isel(time=int((t - t0) / pd.Timedelta(hours=1))).values, dtype=np.float64)[::-1]
        if not np.isfinite(x).all():
            raise ValueError(f"ERA5 {name} {t:%Y-%m-%d %HZ}: not finite")
        return x

    def one(d):
        """(day, (mountain, friction) forecast minus ERA5, on their cells) or (day, the reason there is none)."""
        day = f"{d:%Y%m%d}"
        try:
            h = model_orography(day, "00")[0].reindex(latitude=G.lat, longitude=G.lon, method="nearest").values
            mtn = fric = 0.0
            for step, w in ((0, 0.25), (12, 0.5), (24, 0.25)):
                t = d + pd.Timedelta(hours=step)
                own = column_torque(h, control(day, step, "sp", G), control(day, step, "msl", G), G.dl)
                mtn = mtn + w * (own - column_torque(G.h, era5(SP, t), era5(MSL, t), G.dl))
            tau = control(day, 24, "ewss", G) / 86400.0
            fric = drag * (tau - np.mean([era5(STRESS, d + pd.Timedelta(hours=k)) for k in FRIC_HOURS], axis=0))
        except Exception as e:  # noqa: BLE001
            return d, f"{type(e).__name__}: {e}"[:200]
        return d, (cells(mtn, FINE).astype(np.float32), cells(fric).astype(np.float32))

    days = pd.date_range(a.start, a.end, freq=f"{a.every}D")
    got, maps = [], []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for d, x in ex.map(one, days):
            if isinstance(x, str):
                print(f"  skip {d:%Y-%m-%d}: {x}", flush=True)
                continue
            got.append(d)
            maps.append(x)
            five = cells(x[0].repeat(FINE, 0).repeat(FINE, 1), 20) * G.dA5[:, None] / HU
            print(
                f"  {d:%Y-%m-%d} " + " ".join(f"{r} {five[ym][:, xm].sum():+.1f}" for r, (ym, xm) in G.m5.items()),
                flush=True,
            )
    if len(got) < MIN_RUNS:
        raise SystemExit(f"{len(got)} of {len(days)} runs: too few")
    X = harmonics(pd.DatetimeIndex(got))[:, :NCOEF]
    out = {}
    for j, (name, k) in enumerate((("mountain_map", FINE), ("friction", BLOCK))):
        y = np.stack([m[j] for m in maps])
        coef = np.linalg.lstsq(X, y.reshape(len(y), -1), rcond=None)[0].reshape(NCOEF, *y.shape[1:])
        held = 1 - (y - np.tensordot(X, coef, axes=(1, 0))).var() / (y**2).mean()
        print(f"{name}: {len(got)} runs, the fit holds {held:.1%} of their differences from ERA5")
        tag = "_map" if name == "mountain_map" else ""
        at = [0.25 * (k - 1) / 2 + 0.25 * k * np.arange(n) for n in y.shape[1:]]
        out[name] = xr.DataArray(
            coef.astype(np.float32),
            dims=("coef", f"latitude{tag}", f"longitude{tag}"),
            coords={f"latitude{tag}": at[0] - 90, f"longitude{tag}": at[1]},
        )
        if a.runs_out:
            np.savez_compressed(f"{a.runs_out}_{name}.npz", days=np.array([f"{d:%Y-%m-%d}" for d in got]), maps=y)
    note = (
        "IFS control's first forecast day minus ERA5, torque density (N m per m^2): mean and one annual harmonic of the "
        "common-year day (build_torque_map_offset.py)"
    )
    enc = {"zlib": True, "complevel": 5, "significant_digits": 4, "quantize_mode": "BitGroom"}
    xr.Dataset(
        out, attrs={"note": note, "first": f"{got[0]:%Y-%m-%d}", "last": f"{got[-1]:%Y-%m-%d}", "runs": len(got)}
    ).to_netcdf(a.out, encoding=dict.fromkeys(out, enc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
