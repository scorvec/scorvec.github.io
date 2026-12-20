#!/usr/bin/env python3
"""El Nino with and without the Andes, in the Isca idealised general circulation model (ExeClim/Isca).

Does the atmosphere's angular momentum rise in El Nino because of the mountain torque across the Andes? Four runs of
Isca's realistic-continents, prescribed-SST case (T42, 40 levels, 360-day years), differing in two inputs only:

    sst   clim  the case's climatological sea surface temperature
          nino  the same plus a steady equatorial Pacific warming (NINO_PEAK K at NINO_LON, 0 N)
    orog  real  the case's orography
          flat  the same with the Andes box lowered to sea level (land, and its roughness, stay)

Each model month is reduced as soon as it is written to daily series (scripts/isca/reduce.py): the angular momentum of
the winds and its mass term, the mountain torque of the globe and of the Andes box, the friction torque by latitude
band (the Andes torque over SECTOR, wide enough to hold the range as T42 smears it), the Hadley cells' strength and the zonal-mean upper wind. The model's own files are not kept.

    python scripts/isca/enso_orography.py --exp nino_flat --year 1 --out out      # one model year; year 1 spins up
    python scripts/isca/enso_orography.py --exp nino_flat --year 2 --out out      # needs year 1's restart archive

A year writes <exp>_y<YY>.npz to --out and leaves its last restart archive in the experiment's restart folder
($GFDL_DATA/<exp>/restarts/res<run>.tar.gz), where the next year looks for it. Isca's environment variables
(GFDL_BASE, GFDL_ENV, GFDL_WORK, GFDL_DATA) must be set, as for any Isca run.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np
import xarray as xr

import reduce

MONTHS = 12  # 30-day runs in a model year
NCORES = 4
ANDES = (282.0, 296.0, -56.0, 12.0)  # the site's Andes box: west, east, south, north
TAPER = 6.0  # degrees over which the lowering fades out beyond the box
# the box of the Andes torque: at T42 the range is smeared well beyond the site's box, and a box that cuts terrain
# picks up the hydrostatic pressure on the cut
SECTOR = (ANDES[0] - 12.0, ANDES[1] + 14.0, ANDES[2] - 4.0, ANDES[3] + 4.0)
NINO_PEAK, NINO_LON, NINO_HALF_LON, NINO_LAT = 2.5, 230.0, 60.0, 10.0  # K, deg E, half-width deg, e-folding deg
EXPERIMENTS = {f"{sst}_{orog}": (sst, orog) for sst in ("clim", "nino") for orog in ("real", "flat")}
DAILY = (("dynamics", "ps"), ("dynamics", "ucomp"), ("dynamics", "vcomp"), ("atmosphere", "flux_u"))
STATIC = (("dynamics", "bk"), ("dynamics", "pk"), ("dynamics", "zsurf"))


def field(ds: xr.Dataset, *names: str) -> str:
    """The data variable holding a field, by any of its known names, else the only one on a lat-lon grid."""
    for n in names:
        if n in ds.data_vars:
            return n
    grids = [v for v in ds.data_vars if {"lat", "lon"} <= set(ds[v].dims)]
    if len(grids) != 1:
        raise KeyError(f"none of {names} in {list(ds.data_vars)}")
    return grids[0]


def nino_sst(src: Path, dst: Path) -> None:
    """The climatological SST plus a steady warming on the equatorial Pacific: a cosine-squared bump in longitude and
    a Gaussian in latitude."""
    ds = xr.open_dataset(src, decode_times=False).load()
    v = field(ds, src.stem)
    lon = (ds.lon - NINO_LON + 180.0) % 360.0 - 180.0
    zonal = xr.where(abs(lon) < NINO_HALF_LON, np.cos(0.5 * np.pi * lon / NINO_HALF_LON) ** 2, 0.0)
    ds[v] = (ds[v] + NINO_PEAK * zonal * np.exp(-((ds.lat / NINO_LAT) ** 2))).transpose(*ds[v].dims).astype(ds[v].dtype)
    ds.to_netcdf(dst, format="NETCDF3_CLASSIC")


def flat_andes(src: Path, dst: Path) -> None:
    """The land file with the surface height taken to zero in the Andes box, fading back over TAPER degrees."""
    ds = xr.open_dataset(src, decode_times=False).load()
    v = field(ds, "zsurf")
    west, east, south, north = ANDES
    lon_c, lat_c = 0.5 * (west + east), 0.5 * (south + north)
    ramp = lambda d, half: np.clip((abs(d) - half) / TAPER, 0.0, 1.0)  # noqa: E731
    keep = np.maximum(
        ramp((ds.lon - lon_c + 180.0) % 360.0 - 180.0, 0.5 * (east - west)), ramp(ds.lat - lat_c, 0.5 * (north - south))
    )
    ds[v] = (ds[v] * keep).transpose(*ds[v].dims).astype(ds[v].dtype)
    ds.to_netcdf(dst, format="NETCDF3_CLASSIC")


def experiment(name: str, work: Path):
    """The Isca experiment of a name: the test case's namelist and inputs, with this run's SST and orography."""
    import f90nml
    from isca import GFDL_BASE, DiagTable, Experiment, IscaCodeBase

    sst, orog = EXPERIMENTS[name]
    case = Path(GFDL_BASE) / "exp/test_cases/realistic_continents"
    land, sea = Path(GFDL_BASE) / "input/land_masks/era_land_t42.nc", case / "input/sst_clim_amip.nc"
    work.mkdir(parents=True, exist_ok=True)
    if orog == "flat":
        flat_andes(land, land := work / land.name)
    if sst == "nino":
        nino_sst(sea, sea := work / sea.name)
    cb = IscaCodeBase.from_directory(GFDL_BASE)
    exp = Experiment(name, codebase=cb)
    exp.inputfiles = [
        str(land),
        str(sea),
        str(Path(GFDL_BASE) / "input/rrtm_input_files/ozone_1990.nc"),
        str(case / "input/siconc_clim_amip.nc"),
    ]
    diag = DiagTable()
    diag.add_file("atmos_daily", 1, "days", time_units="days")
    for module, name_ in DAILY:
        diag.add_field(module, name_, time_avg=True, files=["atmos_daily"])
    for module, name_ in STATIC:
        diag.add_field(module, name_, files=["atmos_daily"])
    exp.diag_table = diag
    exp.namelist = f90nml.read(str(case / "namelist_basefile.nml"))
    exp.update_namelist(
        {
            "mixed_layer_nml": {
                "do_qflux": False,
                "do_read_sst": True,
                "do_sc_sst": True,
                "sst_file": "sst_clim_amip",
                "specify_sst_over_ocean_only": True,
            }
        }
    )
    return cb, exp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--year", type=int, required=True, help="model year, from 1")
    ap.add_argument("--months", type=int, default=MONTHS, help="fewer than a year's, for a test")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cb, exp = experiment(a.exp, Path(os.environ["GFDL_WORK"]) / "inputs" / a.exp)
    cb.compile()
    first = MONTHS * (a.year - 1) + 1
    months = []
    for run in range(first, first + a.months):
        t0 = time.time()
        exp.run(run, use_restart=run > 1, num_cores=NCORES)
        folder = Path(exp.get_outputdir(run))
        months.append(reduce.month(folder / "atmos_daily.nc", SECTOR))
        shutil.rmtree(folder)
        if run > first:
            exp.delete_restart(run - 1)
        print(f"{a.exp} run {run}: {time.time() - t0:.0f} s", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    year = reduce.join(months)
    np.savez_compressed(a.out / f"{a.exp}_y{a.year:02d}.npz", **year)
    keys = ("aam_glob", "mtn_glob", "mtn_andes", "fric_glob", "fric_trop", "psi_north", "psi_south")
    print(f"{a.exp} year {a.year}: " + ", ".join(f"{k} {year[k].mean():+.2f}" for k in keys), flush=True)
    west, east, south, north = ANDES
    box = year["h"][(year["lat"] >= south) & (year["lat"] <= north)][:, (year["lon"] >= west) & (year["lon"] <= east)]
    print(
        f"highest ground in the Andes box {box.max():.0f} m, stress sign {float(year['stress_sign']):+.0f}", flush=True
    )


if __name__ == "__main__":
    main()
