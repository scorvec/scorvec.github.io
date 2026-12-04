#!/usr/bin/env python3
"""How the IFS mountain torque depends on the grid and on whose orography it is computed against, and which choice
closes the model's own angular momentum budget.

For the first perturbed member of each run asked for (ECMWF open data, Google Cloud mirror only; the control's
pressure-level fields are in another stream, and one member is enough for a level):
  the change of angular momentum over each forecast day (wind term on aam.LEVELS, mass term from surface pressure),
  the friction torque from the model's own turbulent surface stress, and the mountain torque h dp_s/dlambda four ways:
    era5      0.25-degree surface pressure against ERA5's orography (what torque_map_anim.py does)
    own25     0.25-degree surface pressure against the model's own orography at 0.25 degrees
    own10     0.1-degree surface pressure against the model's own orography at 0.1 degrees, 12-hourly
    own10_6h  the same from 6-hourly surface pressure
each a mean over the forecast day (the trapezoid of its 12- or 6-hourly values).
Residual = tendency - friction - mountain. A physics model's should equal the torque of its gravity-wave and blocking
drag, which open data does not carry: steady and a few Hadley. The choice that leaves the smallest, steadiest residual
is the better estimate of the model's own mountain torque.

Centred differences on a full latitude circle make h dp/dlambda and -p dh/dlambda sum to the same number and make the
zonal-mean pressure drop out exactly, so neither is a separate check here: the grid and the orography are what differ.

    python src/torque_resolution.py --dates 20261128 20261125 --time 00 --out torque_resolution.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rangefetch as rf
import store as ecmwf
from aam import A, DAILY_STEPS, LEVELS, SCALE, aam_of, decode, mass_of, model_orography, tidy

REF = Path(__file__).resolve().parent.parent / "data" / "reference"
HU = 1e18  # N m in a Hadley
HADLEY_DAY = 86400 * HU / SCALE  # one Hadley held for a day, in 1e25 kg m2 s-1
DAYS = list(range(1, 16))
REGIONS = ("G", "NH", "SH")
MEMBER = 1  # the perturbed member followed


def bits(blob: bytes) -> int:
    """The packing width (bits per value) of the first message."""
    import eccodes

    h = eccodes.codes_new_from_message(blob)
    try:
        return int(eccodes.codes_get(h, "bitsPerValue"))
    finally:
        eccodes.codes_release(h)


def member(date: str, hh: str, step: int, params, resol: str) -> tuple[xr.DataArray, int, str]:
    """(the member's (latitude, longitude) surface field of the first of `params` the step's file holds, its packing
    width, the parameter)."""
    lt = "sfc" if resol != "0p25" else None
    idx = rf.fetch_index(date, hh, "ifs", step, "ef", resol=resol, levtype=lt)
    sfc = [
        e
        for e in idx
        if e.get("levtype", "sfc") == "sfc" and e.get("type") == "pf" and str(e.get("number")) == str(MEMBER)
    ]
    want = next(([e for e in sfc if e.get("param") == p] for p in params if any(e.get("param") == p for e in sfc)), [])
    if not want:
        raise SystemExit(
            f"IFS {date} {hh}Z +{step} h at {resol}: none of {params} in {sorted({e.get('param') for e in sfc})}"
        )
    path = rf.path_for(date, hh, "ifs", step, "ef", resol=resol, levtype=lt) + ".grib2"
    blob = rf.fetch_ranges(path, rf.coalesce(want[:1]))
    return decode(blob).isel(step=0, drop=True), bits(blob), want[0]["param"]


def torque(h: np.ndarray, sp: np.ndarray, lat: np.ndarray, dlam: float) -> np.ndarray:
    """[region] mountain torque (Hadley) of h and surface pressure (lat, lon): the sum of h dp_s/dlambda a^2 cos(phi)
    dlambda dphi with centred, periodic differences; the equator row is split between the hemispheres."""
    dphi = np.deg2rad(abs(float(lat[1] - lat[0])))
    sp = sp.astype(np.float64)
    dens = (h * (np.roll(sp, -1, 1) - np.roll(sp, 1, 1)) / (2 * dlam)).sum(1)  # per latitude and unit dlambda
    row = dens * A**2 * np.cos(np.deg2rad(lat)) * dlam * dphi / HU
    eq = 0.5 * row[np.isclose(lat, 0.0)].sum()
    return np.array([row.sum(), row[lat > 0].sum() + eq, row[lat < 0].sum() + eq])


def day_means(t: np.ndarray, hours: np.ndarray, every: int) -> np.ndarray:
    """[day, region] means over each forecast day of values (time, region) every `every` hours: the trapezoid."""
    n = 24 // every
    w = np.array([0.5, *[1.0] * (n - 1), 0.5]) / n
    pos = {int(h): i for i, h in enumerate(hours)}
    return np.stack([sum(w[k] * t[pos[24 * (d - 1) + every * k]] for k in range(n + 1)) for d in DAYS])


def store_field(cyc, param: str, levtype: str, levels: tuple, steps: tuple) -> xr.DataArray:
    p = ecmwf.ensure(cyc, ecmwf.Spec("ifs", "pf", param, levtype, levels, steps, nmembers=MEMBER))
    ds = xr.open_dataset(p, engine="cfgrib", backend_kwargs={"indexpath": ""})
    da = ds[next(iter(ds.data_vars))]
    if "number" in da.dims:
        da = da.sel(number=MEMBER, drop=True)
    return tidy(da)


def run(date: str, hh: str) -> dict:
    cyc = ecmwf.Cycle(date, hh)
    h12, h6 = tuple(range(0, 361, 12)), tuple(range(0, 361, 6))
    # the budget's left side and the friction, at 0.25 degrees
    u = store_field(cyc, "u", "pl", tuple(LEVELS), tuple(DAILY_STEPS)).sortby("isobaricInhPa")
    sp25 = store_field(cyc, "sp", "sfc", (), h12).load()
    ew = store_field(cyc, "ewss", "sfc", (), tuple(DAILY_STEPS)).load()
    lat, lon = sp25.latitude.values, sp25.longitude.values
    dlam, dphi = np.deg2rad(abs(lon[1] - lon[0])), np.deg2rad(abs(lat[1] - lat[0]))
    hrs = (sp25.step / np.timedelta64(1, "h")).values.astype(int)
    p_pa = u.isobaricInhPa.values * 100.0
    M = []
    for k, st in enumerate(DAILY_STEPS):
        s = sp25.values[int(np.flatnonzero(hrs == st)[0])]
        M.append(np.add(aam_of(u.isel(step=k).values, p_pa, s, lat, dlam, dphi), mass_of(s, lat, dlam, dphi)) / SCALE)
    dmdt = np.diff(np.array(M), axis=0) / HADLEY_DAY  # (day, region), Hadley
    tau = np.diff(ew.values, axis=0) / 86400.0  # the day's mean stress from the accumulation
    frow = -(tau.sum(2) * (A**3 * np.cos(np.deg2rad(lat)) ** 2 * dlam * dphi)[None]) / HU
    eq = 0.5 * frow[:, np.isclose(lat, 0.0)].sum(1)
    fric = np.stack([frow.sum(1), frow[:, lat > 0].sum(1) + eq, frow[:, lat < 0].sum(1) + eq], 1)

    era5 = tidy(xr.open_dataarray(REF / "era5_orography.nc")).reindex(latitude=lat, longitude=lon, method="nearest")
    own25, src25 = model_orography(date, hh, "0p25")
    own25 = own25.reindex(latitude=lat, longitude=lon, method="nearest")
    own10, src10 = model_orography(date, hh, "0p1")
    _, width25, _ = member(date, hh, 0, ("sp",), "0p25")
    lat10, lon10 = own10.latitude.values, own10.longitude.values
    dlam10 = np.deg2rad(abs(lon10[1] - lon10[0]))
    t10, width10 = [], 0
    for step in h6:  # one 0.1-degree field at a time: 6.5 million points each
        s, width10, _ = member(date, hh, step, ("sp",), "0p1")
        t10.append(
            torque(own10.values, s.reindex(latitude=lat10, longitude=lon10, method="nearest").values, lat10, dlam10)
        )
    t10 = np.array(t10)
    mtn = dict(
        era5=day_means(np.array([torque(era5.values, s, lat, dlam) for s in sp25.values]), hrs, 12),
        own25=day_means(np.array([torque(own25.values, s, lat, dlam) for s in sp25.values]), hrs, 12),
        own10=day_means(t10[::2], np.array(h12), 12),
        own10_6h=day_means(t10, np.array(h6), 6),
    )
    return dict(
        init=f"{date}T{hh}",
        days=DAYS,
        regions=list(REGIONS),
        dmdt=dmdt.tolist(),
        friction=fric.tolist(),
        mountain={k: v.tolist() for k, v in mtn.items()},
        packing_bits=dict(sp_0p25=width25, sp_0p1=width10),
        orography=dict(
            source_0p25=src25,
            source_0p1=src10,
            max_m=dict(era5=float(era5.max()), own25=float(own25.max()), own10=float(own10.max())),
            rms_own25_minus_era5_m=float(np.sqrt(((own25.values - era5.values) ** 2).mean())),
        ),
    )


def summary(runs: list[dict]) -> str:
    """The mean and spread of each mountain torque and of the residual it leaves, by region."""
    L = [f"{len(runs)} forecasts (member {MEMBER}) x {len(DAYS)} days: {runs[-1]['init']} to {runs[0]['init']}"]
    dm = np.concatenate([np.array(r["dmdt"]) for r in runs])
    fr = np.concatenate([np.array(r["friction"]) for r in runs])
    L.append(f"packing of sp: {runs[0]['packing_bits']}; orography: {runs[0]['orography']}")
    for j, reg in enumerate(REGIONS):
        L.append(f"{reg}: tendency sd {dm[:, j].std():.1f} Hadley, friction mean {fr[:, j].mean():+.1f}")
        for k in runs[0]["mountain"]:
            m = np.concatenate([np.array(r["mountain"][k]) for r in runs])[:, j]
            res = dm[:, j] - fr[:, j] - m
            r = np.corrcoef(dm[:, j], fr[:, j] + m)[0, 1]
            L.append(
                f"  {k:9s} mountain mean {m.mean():+7.1f}  residual mean {res.mean():+6.1f}  sd {res.std():5.1f}  "
                f"r(tendency, torques) {r:.3f}"
            )
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dates", nargs="+", required=True, help="run dates, YYYYMMDD")
    ap.add_argument("--time", default="00")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, runs = Path(a.out), []
    for d in a.dates:
        try:
            runs.append(run(d, a.time))
        except (rf.IndexUnavailable, ecmwf.NotPublished) as e:
            print(f"::warning::IFS {d} {a.time}Z: not on the mirror ({e})", flush=True)
            continue
        print(f"  {d} {a.time}Z done", flush=True)
        out.write_text(json.dumps(dict(made=pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"), runs=runs)))
    if not runs:
        raise SystemExit("no run could be read")
    print(summary(runs), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
