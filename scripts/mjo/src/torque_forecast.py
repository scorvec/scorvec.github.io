#!/usr/bin/env python3
"""The surface torques of the IFS-ENS forecast, days 1-15: the ensemble mean's friction and mountain torque against
normal, as maps (--fields-out, drawn by torque_maps.py), over the mountain ranges and the hemispheres (--series-out, for
aam_page.py and pacjet.py) and in the archive aam_page.py verifies (--archive).

IFS-ENS, a physics model, so the torques are its own and its budget closes (aifs-aam-budget.html): the 50 perturbed
members of the 00/12 UTC run (open data, Google Cloud mirror). Every quantity is a mean over a forecast DAY, the
window from day d-1 to day d:
  friction  -a cosφ τ, τ = the window difference of the accumulated eastward turbulent surface stress ewss / 86400 s
            (the model's own stress, turbulent orographic form drag included; linear, so the member mean is exact),
            against the climatology of ERA5's same stress (build_torque_map_clim.py);
  mountain  h ∂p_s/∂λ from the members' mean surface pressure on the model's own orography (the control's surface
            geopotential: a surface pressure carries the imprint of the terrain it sits on, and on another terrain,
            ERA5's until 2026-11-30, that imprint leaves a standing torque of about +11 Hadley in the Northern
            Hemisphere and -4 in the Southern), the trapezoid of its 12-hourly values over the window - the 00/12 UTC
            sampling of the ERA5 climatology, so its aliasing of the semidiurnal pressure tide cancels in the anomaly;
            the climatology is ERA5's pressure on ERA5's orography.
The anomalies are against ERA5 1991-2020 (build_torque_map_clim.py), on 5-degree blocks for the totals; the maps have
friction on 1.25-degree cells and the mountain torque on 0.5-degree ones, in the form that is clean on a slope
(column_torque: the same total around every latitude). Only anomalies are given: the absolute budget does not close
(the resolved mountain torque is not converged with the grid, +3.1 Hadley at 0.25 degrees and -23.7 at 1.0, and 00/12
UTC sampling aliases the semidiurnal tide), and those errors sit in the mean and cancel in the difference. The
parameterised gravity-wave and blocking drag stresses are not in open data. The model's remaining standing distance
from ERA5 is in everything written here: aam_page.py measures it over the ranges and the hemispheres,
build_torque_map_offset.py cell by cell.
--record-only stops at the archive (no msl), for past runs (torque-backfill.yml).

    python src/torque_forecast.py --date 20260602 --time 00 --series-out assets/sst/data/torque_ranges.json \
        --fields-out /tmp/torque_fields.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
import store as ecmwf  # shared ECMWF download manager
from aam import DAILY_STEPS, SP_STEPS, append_run, member_mean, model_orography
from build_torque_map_clim import FINE, cells, coarser, column_torque, evaluate
from doycal import noleap_doy  # common-year day of year (29 Feb = 59.5)
from pacjet_core import by_day

REF = Path(__file__).resolve().parent.parent / "data" / "reference"
OROG = REF / "era5_orography.nc"
MAP_CLIM = REF / "torque_map_clim_1p25.nc"
MSL_CLIM = REF / "msl_clim_monthly.nc"  # ERA5 1991-2020 monthly means, hPa, 1 degree
RANGE_SD = REF / "torque_range_sd.nc"  # per-barrier 1-sigma, for scale context
HEMI_SD = REF / "torque_hemi_sd.nc"  # net-torque anomaly 1-sigma, G/NH/SH, by day of year (build_torque_hemi_sd.py)
TQ_ARCHIVE = REF / "torque_forecast_archive_ifs.nc"  # every run's daily friction and mountain anomalies, G/NH/SH
DAYS = list(range(1, 16))  # forecast days: the windows ending 24, 48 ... 360 h
SECTION = (40.0, 230.0, 290.0)  # latitude, west and east end (Pacific to Atlantic) of the worked example
# major orographic barriers (lon0, lon1, lat0, lat1) on 0..360°E — for the by-range breakdown
RANGES = {
    "Himalaya/Tibet": (70, 105, 25, 45),
    "Rockies/W. N.America": (232, 258, 30, 62),
    "Andes": (282, 296, -56, 12),
    "Greenland": (300, 345, 58, 84),
    "Antarctica": (0, 360, -90, -66),
    "Alps/Europe": (0, 45, 36, 50),
}
A = 6.371e6
HU = 1e18
DAY_S = 86400.0


def _open_ifs(path: Path, short: str | None = None) -> xr.DataArray:
    """An IFS-ENS GRIB -> (number, step, lat, lon) on a 0..360, ascending-latitude grid. Lazy, one member a chunk.
    `short` filters one field out of a batched multi-param surface file."""
    bk = {"indexpath": ""}
    if short:
        bk["filter_by_keys"] = {"shortName": short}
    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs=bk, chunks={"number": 1})
    da = ds[next(iter(ds.data_vars))].sortby("latitude")
    if float(da.longitude.min()) < 0:
        da = da.assign_coords(longitude=da.longitude % 360).sortby("longitude")
    return da


def _at(da: xr.DataArray, hours) -> xr.DataArray:
    """The steps at `hours` (forecast hours)."""
    hrs = (da.step / np.timedelta64(1, "h")).values.astype(int)
    return da.isel(step=[int(np.flatnonzero(hrs == h)[0]) for h in hours])


def _pressure(sp: xr.DataArray, h: np.ndarray, lat, lon, dlam) -> tuple[xr.DataArray, np.ndarray]:
    """One pass over the members' surface pressure (each is decoded once): the members' mean, on ERA5's grid, and every
    member's mountain torque density on the 5-degree blocks (member, step, lat, lon)."""
    acc, blocks = 0.0, []
    for m in range(sp.sizes["number"]):
        x = sp.isel(number=m, drop=True).load().reindex(latitude=lat, longitude=lon, method="nearest")
        x = x.transpose("step", "latitude", "longitude")
        v = x.values.astype(np.float64)
        acc = acc + v
        blocks.append(coarser(cells(h * (np.roll(v, -1, axis=2) - np.roll(v, 1, axis=2)) / (2 * dlam))))
    return x.copy(data=acc / sp.sizes["number"]), np.stack(blocks)


def _day_means(x: np.ndarray) -> np.ndarray:
    """12-hourly values from 0 h (time first) -> each forecast day's mean, the trapezoid over its 24 hours."""
    return 0.25 * x[0:-1:2] + 0.5 * x[1::2] + 0.25 * x[2::2]


def _msl_normal(clat, clon, mids) -> np.ndarray:
    """ERA5's normal sea-level pressure at each date, hPa, on the map cells."""
    with xr.open_dataset(MSL_CLIM) as c:
        m = c["mean"].sortby("latitude").pad(longitude=1, mode="wrap")
        x = m.longitude.values.copy()
        x[0], x[-1] = x[0] - 360, x[-1] + 360
        y = np.clip(clat, float(m.latitude[0]), float(m.latitude[-1]))  # its rows end short of the South Pole
        norm = m.assign_coords(longitude=x).interp(latitude=y, longitude=clon).values
    return np.stack([by_day(norm, t) for t in mids])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", default="00")
    ap.add_argument(
        "--series-out",
        default="assets/sst/data/torque_ranges.json",
        help="ensemble-mean torque anomaly by range per forecast day (read by pacjet.py)",
    )
    ap.add_argument(
        "--fields-out", help="the anomaly maps and the sea-level pressure anomaly (npz, for torque_maps.py)"
    )
    ap.add_argument("--archive", default=str(TQ_ARCHIVE), help="the run archive the anomalies are added to ('' = none)")
    ap.add_argument("--members-archive", help="every member's mountain torque by range is added to this file (netCDF)")
    ap.add_argument("--record-only", action="store_true", help="archive the run's anomalies and stop")
    args = ap.parse_args()
    init = pd.Timestamp(f"{args.date}T{args.time}:00")
    D, T = args.date, args.time

    o = xr.open_dataarray(OROG)
    lat = o.latitude.values
    lon = o.longitude.values
    dlam = np.deg2rad(abs(lon[1] - lon[0]))

    def grid(da):
        return da.reindex(latitude=lat, longitude=lon, method="nearest")

    h = grid(model_orography(D, T)[0])  # the forecast's own terrain, on the climatology's points

    # --- shared store: sp (12-hourly, aam.py's file) and ewss (daily, accumulated) of the 50 IFS-ENS members ---
    cyc = ecmwf.Cycle(D, T)
    sp = _open_ifs(ecmwf.ensure(cyc, ecmwf.Spec("ifs", "pf", "sp", "sfc", (), SP_STEPS)))
    ewss = _open_ifs(ecmwf.ensure(cyc, ecmwf.Spec("ifs", "pf", "ewss", "sfc", (), tuple(DAILY_STEPS))))
    print(f"  IFS-ENS members: sp={sp.sizes['number']} ewss={ewss.sizes['number']}", flush=True)
    days = DAYS
    end_h = [24 * d for d in days]  # each day's window ends here

    # Linear in every member field, so the means are taken first, one member at a time (aam.member_mean).
    def mean(da):
        return grid(da.isel(number=0, drop=True).copy(data=member_mean(da)))

    spm, blocks = _pressure(sp, h.values, lat, lon, dlam)
    ewm = mean(ewss)

    # friction: the model's own surface stress, the window mean from the accumulated ewss (N m^-2 s)
    cosn = np.cos(np.deg2rad(lat))[:, None]
    tau = (_at(ewm, end_h).values - _at(ewm, [h - 24 for h in end_h]).values) / DAY_S
    fricD = xr.DataArray(
        -(A * cosn)[None] * tau,
        dims=("day", "latitude", "longitude"),
        coords={"day": days, "latitude": lat, "longitude": lon},
    )
    # mountain (form-drag) torque density as h·∂p_s/∂λ — identical net to -p_s ∂h/∂λ
    # (integration by parts in λ) without that form's pair of opposite signs on every range's two sides: it reads
    # directly with the pressure difference across the mountains (high west, low east: braking).
    # Each day: the trapezoid of the 12-hourly values over its window (weights 1/4, 1/2, 1/4).
    lonax = spm.get_axis_num("longitude")
    dpdlam = (np.roll(spm.values, -1, axis=lonax) - np.roll(spm.values, 1, axis=lonax)) / (2 * dlam)  # periodic
    mtn12 = spm.copy(data=h.values[None] * dpdlam)
    mtnD = xr.concat(
        [
            0.25 * _at(mtn12, [h - 24]).squeeze("step", drop=True)
            + 0.5 * _at(mtn12, [h - 12]).squeeze("step", drop=True)
            + 0.25 * _at(mtn12, [h]).squeeze("step", drop=True)
            for h in end_h
        ],
        dim=xr.DataArray(days, dims="day", name="day"),
    )
    # against ERA5's normal at each window's midpoint; the mountain's coefficients are per hour (00 and 12 UTC), and a
    # forecast day's trapezoid of its 12-hourly values takes the mean of the two
    mids = [init + pd.Timedelta(hours=24 * d - 12) for d in days]
    with xr.open_dataset(MAP_CLIM) as c:
        clat, clon = c.latitude.values, c.longitude.values
        fric1 = cells(fricD.values) - evaluate(c["friction"].values, mids)
        mtn1 = cells(mtnD.values) - evaluate(c["mountain"].mean("hour").values, mids)

    # the totals: over 5-degree blocks, as every ERA5 reference of these torques
    fa, ma = coarser(fric1), coarser(mtn1)
    lat5, lon5 = clat.reshape(-1, 4).mean(1), clon.reshape(-1, 4).mean(1)
    dA5 = (A * np.deg2rad(5.0)) ** 2 * np.cos(np.deg2rad(lat5))

    def box(dens, b):
        lo0, lo1, la0, la1 = b
        ym, xm = (lat5 >= la0) & (lat5 <= la1), (lon5 >= lo0) & (lon5 <= lo1)
        return (dens * dA5[None, :, None])[:, ym][:, :, xm].sum((1, 2)) / HU

    parts = {"G": (0, 360, -90, 90), "NH": (0, 360, 0, 90), "SH": (0, 360, -90, 0)}
    arows = {nm: {"fric": box(fa, b), "mtn": box(ma, b)} for nm, b in parts.items()}
    if args.archive:
        terms = ("mtn", "fric")
        run = xr.Dataset(
            {"anom": (("region", "term", "day"), np.array([[arows[nm][t] for t in terms] for nm in parts]))},
            coords={"region": list(parts), "term": list(terms), "day": days, "init": init},
            attrs={"units": "Hadley (1e18 N m), ensemble-mean anomaly vs ERA5 1991-2020, each forecast day's mean"},
        )
        print(f"  torque archive {args.archive}: {append_run(Path(args.archive), run)} runs", flush=True)
    # every member's mountain torque anomaly over each range and the globe, the same trapezoid less the same normal
    at = [list(SP_STEPS).index(k) for k in range(0, end_h[-1] + 1, 12)]
    daily = np.stack([_day_means(b) for b in blocks[:, at]])
    with xr.open_dataset(MAP_CLIM) as c:
        daily = daily - evaluate(coarser(c["mountain"].mean("hour").values), mids)[None]
    each = {nm: np.stack([box(d, b) for d in daily]) for nm, b in (RANGES | {"__global__": parts["G"]}).items()}
    if args.members_archive:
        run = xr.Dataset(
            {"mountain": (("range", "member", "day"), np.stack(list(each.values())).astype(np.float32))},
            coords={"range": list(each), "member": np.arange(1, len(daily) + 1), "day": days, "init": init},
        )
        print(f"  members archive: {append_run(Path(args.members_archive), run)} runs", flush=True)
    if args.record_only:
        return 0

    hsd = {}
    with xr.open_dataset(HEMI_SD) as c:  # each day's sigma at its midpoint; 29 Feb takes its neighbours'
        x = noleap_doy(mids)
        for k in c.region.values:
            sd = c["sd"].sel(region=k)
            hsd[str(k)] = 0.5 * (sd.sel(doy=np.floor(x).astype(int)) + sd.sel(doy=np.ceil(x).astype(int))).values
    with xr.open_dataset(RANGE_SD) as c:
        rsd = {str(k): float(v) for k, v in zip(c["range"].values, c["sd"].values)}

    def series(v):
        return [round(float(x), 2) for x in v]

    out = Path(args.series_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "model": "IFS-ENS",
                "init": init.strftime("%Y-%m-%dT%HZ"),
                "valid": [v.strftime("%Y-%m-%dT%H:00") for v in mids],  # each day's window midpoint
                "units": "Hadley (1e18 N m), ensemble-mean mountain-torque anomaly vs ERA5 1991-2020",
                "ranges": {nm: series(box(ma, b)) for nm, b in RANGES.items()},
                "global": series(arows["G"]["mtn"]),
                "members": {nm: [[round(float(v), 1) for v in m] for m in x] for nm, x in each.items()},
                "sd": {k: round(v, 2) for k, v in rsd.items()},
                # the hemispheric budget (the angular-momentum page): friction and mountain anomalies, and 1-sigma of
                # their single-day sum at each valid date
                "hemi": {nm: {t: series(arows[nm][t]) for t in ("fric", "mtn")} for nm in arows},
                "hemi_sd": {k: series(v) for k, v in hsd.items()},
            },
            separators=(",", ":"),
        )
    )
    print(f"saved {out}")
    if args.fields_out:
        # the mountain torque as it is mapped (column_torque, linear in the pressures: the members' means will do)
        msl = mean(_open_ifs(ecmwf.ensure(cyc, ecmwf.Spec("ifs", "pf", "msl", "sfc", (), SP_STEPS))))
        s12, m12 = (_at(x, range(0, end_h[-1] + 1, 12)).values for x in (spm, msl))
        column = np.stack([column_torque(h.values, p, m, dlam) for p, m in zip(s12, m12)])
        fine = np.stack([cells(x, FINE) for x in column])
        # the first day along one latitude, coast to coast, not against normal: the explainer's worked example
        j, west = int(np.abs(lat - SECTION[0]).argmin()), (lon >= SECTION[1]) & (lon <= SECTION[2])
        one = {"lat": lat[j], "lon": lon[west], "h": h.values[j, west], "column": _day_means(column[:3])[0, j, west]}
        one |= {"msl": _day_means(m12[:3])[0, j, west], "usual": mtnD.values[0, j, west]}
        with xr.open_dataset(MAP_CLIM) as c:
            at = {"map_lat": c.latitude_map.values, "map_lon": c.longitude_map.values}
            fine = _day_means(fine) - evaluate(c["mountain_map"].values, mids)
        np.savez_compressed(
            args.fields_out,
            init=init.strftime("%Y-%m-%dT%HZ"),
            lat=clat,
            lon=clon,
            **at,
            **{f"section_{k}": v for k, v in one.items()},
            mountain=fine.astype(np.float32),
            friction=fric1.astype(np.float32),
            msl=(_day_means(cells(m12)) / 100.0 - _msl_normal(clat, clon, mids)).astype(np.float32),
        )
        print(f"saved {args.fields_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
