"""The mountain torque of the IFS, AIFS, GDPS and GFS, run after run, by latitude and forecast day, beside ERA5's on the
days they were for: what each model's torque is off by on average, and where (aam.html#drag, "Models against ERA5").

A run's row is the torque each 2.5 degrees of latitude puts on the air (Hadley), the mean of 6, 12, 18 and 24 hours into a
forecast day, days 1 to 10 of the 00 UTC run, on the model's own terrain. Every model is read at 0.25 degrees but the GDPS
(0.15; fitted terrain, see drag_live.py). ERA5's row is the same four hours of its own day.

ECMWF open data from the Google Cloud mirror, the GDPS from ECCC's HPFX server (about 50 days), the GFS from NOAA's S3
bucket, ERA5 from the public ARCO-ERA5 bucket (about six days behind).

    python torque_record.py update --record record.npz [--most 3]    # the runs and the ERA5 days it lacks
    python torque_record.py geps --record record.npz --out geps.npz    # the same runs of the GEPS's control, once
    python torque_record.py start --record record.npz --out start.npz    # every model and ERA5 from hour 0 to 48

Since May 2026 the GDPS is drawn toward an AI model as it runs. The control of Canada's ensemble (GEPS) runs the same
model, GEM, freely on a 25 km grid; its torque is worked out on its published terrain and on the one its pressure fits.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests as web
import xarray as xr
from drag_live import CELL, DAYS, LAT, PARTS, Cells, terrain, torque, under
from drag_parts import STORE
from resolved_drag import H as ERA5_TERRAIN
from resolved_models import GEPS_COLUMN, fields, rf

MODELS = {"ifs": "ifs-0p25", "aifs": "aifs-single", "gdps": "gdps", "gfs": "gfs"}
BLOCK = 5  # cells of latitude in a belt
BELTS = LAT.reshape(-1, BLOCK).mean(1)
FIRST = pd.Timestamp("2026-11-12")  # the oldest run HPFX still had when the record began
KEPT = 49  # days a run can still be fetched
UNIT = 2e-3  # Hadley: the record holds whole numbers of it
NONE = np.iinfo(np.int16).min
JOBS = 3
START = range(0, 49, 6)  # hours
STEPS = [24 * (d - 1) + h for d in DAYS for h in PARTS]


def belts(grid: Cells, sp: np.ndarray) -> np.ndarray:
    """The torque on each belt; the pressure at sea level, the same everywhere, has none."""
    push = torque(grid.mountain(sp, np.full_like(sp, 101325))) * CELL
    return push.reshape(-1, BLOCK).sum(1)


def runs(dates: list) -> dict:
    """{date: (model, day, belt)}; a model's terrain is read once, for it changes only with the model."""
    grids, out = {}, {}
    for date in dates:
        t0, x = time.time(), np.full((len(MODELS), len(DAYS), len(BELTS)), np.nan)
        for i, (model, source) in enumerate(MODELS.items()):

            def pressure(step, date=date, source=source):
                return fields(date, source, step, [("sp", None)])["sp", None]

            try:
                pressure(STEPS[-1])
                if model not in grids:
                    grids[model] = Cells(terrain(date, "00", source))
                with ThreadPoolExecutor(4) as pool:  # the sums stay on this thread
                    rows = [belts(grids[model], sp) for sp in pool.map(pressure, STEPS)]
            except (web.HTTPError, rf.IndexUnavailable) as e:
                print(f"::warning::mountain torque record: no {model} run of {date} ({e})", flush=True)
                continue
            x[i] = np.reshape(rows, (len(DAYS), len(PARTS), -1)).mean(1)
        totals = " ".join(f"{m} {v:+.1f}" for m, v in zip(MODELS, x.sum(-1).mean(-1), strict=True))
        print(f"{date}: {totals} Hadley, {time.time() - t0:.0f} s", flush=True)
        out[date] = x
    return out


def analysed(days: list) -> dict:
    """{day: (belt,)} of ERA5 on its own terrain, for the days the store has."""
    ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})
    times, grid, out = ds.indexes["time"], Cells(ERA5_TERRAIN), {}
    last = pd.Timestamp(ds.attrs.get("valid_time_stop_era5t") or ds.attrs["valid_time_stop"]) + pd.Timedelta(hours=23)

    def pressure(t):
        return np.asarray(ds["surface_pressure"].isel(time=times.get_loc(t)).values, np.float32)

    with ThreadPoolExecutor(4) as pool:
        for day in days:
            hours = [pd.Timestamp(day) + pd.Timedelta(hours=h) for h in PARTS]
            if hours[-1] > last:
                break
            rows = [belts(grid, sp) for sp in pool.map(pressure, hours)]
            if np.isfinite(rows).all():
                out[day] = np.mean(rows, axis=0)
    return out


def load(path: Path) -> tuple[dict, dict]:
    """({run: (model, day, belt)}, {day: (belt,)}), in Hadley."""
    if not path.exists():
        return {}, {}
    with np.load(path) as z:
        assert list(z["models"]) == list(MODELS), "the record is of other models"
        x, y = (np.where(z[k] == NONE, np.nan, z[k] * UNIT) for k in ("torque", "era5"))
        return dict(zip(z["runs"].tolist(), x, strict=True)), dict(zip(z["days"].tolist(), y, strict=True))


def save(path: Path, forecasts: dict, era5: dict) -> None:
    def packed(rows):
        x = np.array(rows) / UNIT
        assert np.nanmax(np.abs(x)) < -NONE, "a torque too large for the record"
        return np.where(np.isfinite(x), np.rint(np.nan_to_num(x)), NONE).astype(np.int16)

    names, days = sorted(forecasts), sorted(era5)
    np.savez_compressed(
        path, models=list(MODELS), belts=BELTS, runs=names, days=days,
        torque=packed([forecasts[k] for k in names]), era5=packed([era5[k] for k in days]),
    )  # fmt: skip


def update(a: argparse.Namespace) -> None:
    path = Path(a.record)
    forecasts, era5 = load(path)
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    span = pd.date_range(max(FIRST, today - pd.Timedelta(days=KEPT)), today).strftime("%Y%m%d")
    todo = [d for d in span if d not in forecasts or not np.isfinite(forecasts[d]).all()][: a.most]
    parts = [p.tolist() for p in np.array_split(todo, min(JOBS, len(todo)) or 1) if len(p)]
    with ProcessPoolExecutor(JOBS) as pool:
        for got in pool.map(runs, parts):
            for date, x in got.items():
                if np.isfinite(x).any():
                    forecasts[date] = np.where(np.isfinite(x), x, forecasts.get(date, np.nan))
    days = pd.date_range(FIRST, today).strftime("%Y%m%d")
    era5 |= analysed([d for d in days if d not in era5])
    save(path, forecasts, era5)
    print(f"{len(forecasts)} runs to {max(forecasts)}, ERA5 to {max(era5)}, {path.stat().st_size / 1e3:.0f} kB")


def control_runs(dates: list) -> dict:
    """{date: (terrain, day, belt)} of the GEPS's control, on its published and its fitted terrain."""
    grids, out = [], {}
    for date in dates:
        t0 = time.time()

        def pressure(step, date=date):
            return fields(date, "geps", step, [("sp", None)])["sp", None]

        try:
            if not grids:
                both = terrain(date, "00", "geps"), under(date, "00", "geps", GEPS_COLUMN)
                print(
                    f"fitted less published terrain: {np.std(both[1] - both[0]):.0f} m (standard deviation)", flush=True
                )
                grids = [Cells(h) for h in both]
            with ThreadPoolExecutor(4) as pool:
                rows = [[belts(g, sp) for g in grids] for sp in pool.map(pressure, STEPS)]
        except web.HTTPError as e:
            print(f"::warning::no GEPS control of {date} ({e})", flush=True)
            continue
        x = np.reshape(rows, (len(DAYS), len(PARTS), len(grids), -1)).mean(1).swapaxes(0, 1)
        out[date] = x
        print(
            f"{date}: {x[0].sum(-1).mean():+.1f} {x[1].sum(-1).mean():+.1f} Hadley, {time.time() - t0:.0f} s",
            flush=True,
        )
    return out


def geps(a: argparse.Namespace) -> None:
    names = sorted(load(Path(a.record))[0])
    with ProcessPoolExecutor(JOBS) as pool:
        got = {k: x for part in pool.map(control_runs, [names[i::JOBS] for i in range(JOBS)]) for k, x in part.items()}
    dates = sorted(got)
    np.savez_compressed(a.out, runs=dates, belts=BELTS, terrain=["published", "fitted"], torque=[got[k] for k in dates])
    print(f"{len(dates)} of {len(names)} runs")


def first_hours(dates: list) -> dict:
    """{date: (model, step, belt)} of the record's models and the GEPS's control, every six hours from the analysis on."""
    grids, out = {}, {}
    for date in dates:
        x = np.full((len(MODELS) + 1, len(START), len(BELTS)), np.nan)
        for i, source in enumerate([*MODELS.values(), "geps"]):

            def pressure(step, date=date, source=source):
                return fields(date, source, step, [("sp", None)])["sp", None]

            try:
                if source not in grids:
                    grids[source] = Cells(terrain(date, "00", source))
                with ThreadPoolExecutor(4) as pool:
                    x[i] = [belts(grids[source], sp) for sp in pool.map(pressure, START)]
            except (web.HTTPError, rf.IndexUnavailable, AssertionError) as e:
                print(f"::warning::no {source} of {date} ({e})", flush=True)
        out[date] = x
        print(date, " ".join(f"{v:+.1f}" for v in x[:, 0].sum(-1)), "Hadley at the start", flush=True)
    return out


def start(a: argparse.Namespace) -> None:
    names = sorted(load(Path(a.record))[0])
    with ProcessPoolExecutor(JOBS) as pool:
        got = {k: x for part in pool.map(first_hours, [names[i::JOBS] for i in range(JOBS)]) for k, x in part.items()}
    ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})
    times, grid, truth = ds.indexes["time"], Cells(ERA5_TERRAIN), {}
    last = pd.Timestamp(ds.attrs.get("valid_time_stop_era5t") or ds.attrs["valid_time_stop"])
    wanted = {pd.Timestamp(k) + pd.Timedelta(hours=h) for k in got for h in START}
    for t in sorted(t for t in wanted if t < last):
        truth[t] = belts(grid, np.asarray(ds["surface_pressure"].isel(time=times.get_loc(t)).values, np.float32))
    dates, hours = sorted(got), sorted(truth)
    np.savez_compressed(a.out, runs=dates, steps=START, belts=BELTS, models=[*MODELS, "geps"], torque=[got[k] for k in dates],
                        hours=[f"{t:%Y%m%d%H}" for t in hours], era5=[truth[t] for t in hours])  # fmt: skip
    print(f"{len(dates)} runs, {len(hours)} hours of ERA5")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    u = sub.add_parser("update")
    u.add_argument("--record", required=True)
    u.add_argument("--most", type=int, default=4, help="runs fetched at a time, the oldest first")
    u.set_defaults(do=update)
    for name, do in (("geps", geps), ("start", start)):
        g = sub.add_parser(name)
        g.add_argument("--record", required=True)
        g.add_argument("--out", required=True)
        g.set_defaults(do=do)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
