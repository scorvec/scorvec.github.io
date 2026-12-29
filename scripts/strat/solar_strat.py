#!/usr/bin/env python3
"""Solar ultraviolet, energetic particles and the stratosphere: three tests on observations. The report, JSON and
figures go to release solar-strat-v1 and an artifact (solar-strat.yml); the study page is written from the JSON and
shows the maps and sections of solar_strat_maps.py.

QUESTIONS
  A  Does stratospheric ozone follow the 11-year ultraviolet cycle, where, and by how much?
  B  Does energetic particle precipitation (geomagnetic activity, Ap) lower polar upper-stratospheric ozone?
  C  Do solar ultraviolet (F10.7) and geomagnetic activity (Ap) change the polar vortex beyond what the QBO and ENSO
     explain, and does the QBO's effect on the vortex depend on the solar cycle (Labitzke and van Loon)?

DATA (fetched in GitHub Actions only, each source once; the release keeps what was fetched)
  Ozone  SWOOSH v2.74 (NOAA CSL; Davis et al. 2016, Earth Syst. Sci. Data 8, 461), zonal monthly means 1984-01 to
         2026-09 on the 5° latitude-pressure grid: the merged multi-instrument mixing ratio (combinedo3q) and, where
         the file has one, its equivalent-latitude twin. Before Aura MLS (2004-08) the merged record is solar
         occultation, which never sees the polar night, so test B starts in 2004-08.
  Sun    GFZ Potsdam Kp_ap_Ap_SN_F107_since_1932.txt (Matzka et al. 2021, CC BY 4.0; F10.7 from Natural Resources
         Canada): daily Ap (from 1932) and the 10.7 cm flux adjusted to 1 AU (from 1947-02-14); monthly means of the
         days present (a month needs 20).
  ENSO   CPC's ONI (ERSST, centred 3-month means, from 1950), keyed by the centre month.
  Winds  To 1979 ERA5 monthly means (CDS reanalysis-era5-pressure-levels-monthly-means; contains modified Copernicus
         Climate Change Service information), u at 1-100 hPa on a 2.5° grid, reduced to zonal means; fetched for
         1958-1987, the 1980s being the overlap that sets the join. From 1980 MERRA-2 (GMAO 2015, M2I3NPASM,
         doi:10.5067/QBZ6MG944HW0), held as daily zonal means of the 00/06/12/18 UTC fields (40-90N on 42 levels;
         50S-50N at 100-10 hPa): monthly means of the days present (a month needs 20), on ERA5's latitudes and levels.
         ERA5 before 1980 is shifted by the mean MERRA-2 - ERA5 difference of the same calendar month in 1980-1987, at
         each level and latitude; a point is used only where both reanalyses have it. MERRA-2 also leaves out ERA5's
         2000-2006 stratospheric temperature bias (corrected in ERA5.1, which the monthly-means dataset does not carry).
         From 1958: the radiosonde network of the IGY; ERA5's stratosphere before it rests on very few observations.
         The QBO is the reanalyses' own (5S-5N zonal-mean u).

DESIGN (fixed before the first run; a change after it is an amendment, reported as one)
  A  Each SWOOSH cell (5° latitude, 100-1 hPa): the monthly anomaly from the cell's calendar-month mean, in % of the
     cell's mean, regressed on F10.7 (per 100 sfu), the first two EOFs of the equatorial u at 10-70 hPa (the QBO),
     the ONI two months earlier and a piecewise-linear trend hinged at 1997-01, with AR(1) errors (Prais-Winsten; a
     gap starts a new segment); June 1991 to December 1993 left out (Pinatubo: aerosol and SAGE-II/HALOE artefacts);
     a cell needs 60 % of its months.
     PRIMARY: the 20S-20N area mean at each SWOOSH level from 10 to 1 hPa, one Holm family (alpha 0.05, two-sided).
     DESCRIPTIVE: the latitude-pressure map, Benjamini-Hochberg FDR 5 % over its cells.
  B  Polar ozone from 2004-08: the equivalent-latitude 65-90 mean (the vortex interior) if SWOOSH has it, otherwise
     the geographic bins centred 67.5-82.5 (MLS reaches 82°). Each month's anomaly from that month's mean over the
     years, in %, regressed across winters on the winter's mean Ap (south: May-July; north: November-January), with
     F10.7 over the same months and a linear trend (upper-stratospheric ozone is recovering); OLS, two-sided; Ap's
     coefficient is per standard deviation of the winter means.
     PRIMARY: the south (the cleaner vortex), the 1-3.2 hPa layer, July, August and September: Holm family of 3.
     SECONDARY: the north, the same layer, February, March and April (elevated-stratopause winters bring NOx down
     whatever Ap was: a confounder this design cannot remove). DESCRIPTIVE: month x level, each hemisphere, FDR 5 %.
  C  Winters 1958/59-2025/26 less the two after each large eruption (Agung 1963/64-1964/65, El Chichón 1982/83-
     1983/84, Pinatubo 1991/92-1992/93): 62 winters. Target: the zonal-mean u at 60N, 10 hPa, in December, January,
     February and DJF (weighted by days: a leap February counts 29). Predictors, each standardised over the winters
     used: the QBO (equatorial u at 30 and at 50 hPa, October-November), the ONI of DJF, F10.7 (November-January) and
     Ap (October-December).
       M0  QBO30 + QBO50 + ONI
       M1  M0 + F10.7 + Ap                -> the solar and the geomagnetic coefficients
       M2  M1 + F10.7 x QBO30             -> the solar modulation of the QBO's effect
     68 winters hold six solar cycles, so a coefficient's p comes from 5000 phase-randomised surrogates of the monthly
     F10.7 and Ap series from 1948 (one set of random phases for both: their spectra and cross-spectrum are kept),
     carried through the same winter means and fits. PRIMARY: 4 targets x 3 coefficients (F10.7 and Ap in M1, the
     interaction in M2), one Holm family of 12, two-sided; with the R² that M1 and M2 add to M0 (surrogate p).
     SENSITIVITY: the satellite era alone (1979/80 on) and every winter kept. DESCRIPTIVE: F10.7's coefficient (M1) in
     u at 60N at each level 1-100 hPa, November to March, 1979/80 on, FDR 5 %; the Labitzke-van Loon split
     (January-February u at 60N, 10 hPa, against F10.7, by the sign of QBO30).

AMENDMENT 11 (2026-12-29; maps for the page, made after every result was seen: descriptive, none of them a test, and
  no verdict rests on one; solar_strat_maps.py):
  ERA5's monthly zonal wind on its 2.5° grid at 1, 3 and 10 hPa, reduced from the GRIBs the release holds (no new
  request; era5_maps.npz), as M1's F10.7 and Ap coefficients and M2's interaction at every grid cell: the
  December-February wind at 10 hPa north of 20N in the winters of C's primary set that ERA5 holds whole (C's own
  target is the joined ERA5 and MERRA-2 wind; the maps are ERA5 alone), the November and December wind at 1-3 hPa
  north of 10N in F's winters, December again without the winter F's one-left-out check names, and the
  September-October wind at 10 hPa south of 20S in G's years. Each cell's p from one set of surrogates drawn in that
  script's own run, so no test's draws change; dots where a map's cells pass FDR 5 % within the map.
AMENDMENT 10 (2026-12-29; two checks asked for by a second review of the page, neither of them a test):
  C  Power by simulation. The page had taken the effect this record finds four times in five from a normal
     approximation (2.8 standard errors; Holm's first step likewise), which is not the test in use: the surrogates'
     null widens when the target itself holds an 11-year signal. Here, for each target of the primary set: synthetic
     targets made of M0's fit to the real one, a planted F10.7 coefficient times the winters' own standardised F10.7
     and white noise with M1's residual standard deviation, 2000 for each planted size (1.5 to 8 OLS standard errors
     of the real fit, in steps of a quarter); each one's p from C's own surrogates; the size at which four in five
     have p < 0.05, and p < 0.05 / 12 (Holm's first step), by linear interpolation between the sizes.
  F, H  F10.7's coefficient in each month with one winter left out in turn, with the surrogates' p: its range, and
     the largest p with the winter that gives it (as amendment 6 has for B).
AMENDMENT 9 (2026-11-30; a check asked for after F's results were seen: F's December map looked like a larger
  temperature contrast across the subtropics. The contrast the wind shear implies had already been worked out from the
  held winds by thermal wind, +2.5 K per 100 sfu between 1 and 10 hPa in December with an interval of -1.3 to +6.3, so
  this asks whether ERA5's temperatures say the same as its winds; it is not an independent test):
  H  ERA5's own zonal-mean temperature (monthly means; fetched for 1998-2025, the earlier years being in the GRIBs
     already held), the mean over ln p of 1-10 hPa (trapezoid over 1, 3, 5 and 10 hPa), the cos-weighted mean of
     20-30N less that of 50-60N, in November and in December of F's winters, with C's predictors, model M1 and
     surrogates, and the trend check of amendment 8. F10.7's coefficient in the two months, one Holm family of 2,
     two-sided. DESCRIPTIVE: F10.7's coefficient in the temperature at every latitude from the equator to the pole
     and level 1-100 hPa, November to February, FDR 5 %. A difference between two latitude bands, because ERA5's
     upper-stratospheric temperatures step when the satellite instruments change, and a step common to both bands
     cancels in it.
AMENDMENT 8 (2026-11-30; a sensitivity check, not a test, written down before any result of E, F or G had been seen):
  C, E, F, G  M1 with a linear trend in the year added, as D has it: the coefficients of F10.7 and Ap and the trend
     itself (per decade), with OLS errors. The stratosphere has trends of its own (cooling aloft, the ozone hole's
     growth and recovery in the southern vortex) and Ap declines over the record, so a trend left out could pass for
     a solar signal or hide one.
AMENDMENT 7 (2026-11-30; three tests a review named as missing, written down here before any of them was run; they
  are additions to the plan, so each is reported as exploratory):
  E  Sudden warmings. The number of major warmings in each winter 1980/81-2025/26 (Charlton and Polvani 2007 on
     MERRA-2's daily u at 60N, 10 hPa; the catalogue of scripts/strat/build_strat_history.py, marginal events left
     out), less the eruption winters, with C's predictors, models and surrogates. PRIMARY: F10.7 and Ap in M1 and the
     F10.7 x QBO30 term in M2, one Holm family of 3, two-sided. DESCRIPTIVE: the warmings and winters in the four cells
     of solar flux (above or below the median of the winters used) and QBO30 phase.
  F  The ultraviolet route's middle link. ERA5's own zonal-mean u (monthly means, fetched for 1988-2025 as well), the
     mean of 30-40N and 1-3 hPa, in November and in December of the winters 1979/80-2025/26 less the eruption winters,
     with C's predictors, model M1 and surrogates. PRIMARY: F10.7's coefficient in the two months, one Holm family of
     2, two-sided. DESCRIPTIVE: F10.7's coefficient in u at every latitude from the equator to the pole and level
     1-100 hPa, November to February, FDR 5 %.
  G  The southern vortex. ERA5's u at 60S, 10 hPa, the means of July-August and of September-October (weighted by
     days), 1979-2025 less the two years after El Chichón and after Pinatubo. Predictors, standardised: the QBO at 30
     and 50 hPa (May-June), the ONI of June-August, F10.7 (June-August) and Ap (May-July); models M0-M2 and
     surrogates as C. PRIMARY: 2 targets x 3 coefficients, one Holm family of 6, two-sided.
  The tropical stratosphere's temperature stays untested: no homogeneous record of it is held.
AMENDMENT 6 (2026-11-30; sensitivity checks asked for by a review of the finished results, none of them a test):
  B  each primary coefficient with one winter left out in turn (the range, and the largest p); in the north the same
     fit with the winter's January-February u at 60N, 10 hPa added, because a winter with a sudden warming changes
     February's upper-stratospheric ozone whatever Ap was.
  C  the standard deviation of each coefficient over the surrogates, beside its OLS standard error, so an interval can
     rest on the same error model as the p; and the Labitzke-van Loon split on its authors' own QBO (the equatorial u
     at 50 hPa in January-February) with the January-February and the February u at 60N, 10 hPa.
  D  M1 with a linear trend added (the upper stratosphere cools and both solar series decline over 1980-2025).
AMENDMENT 1 (2026-11-29; two of the eight ERA5 requests had come back, no test had been run): the winds from 1980 are
  MERRA-2's, held already, in place of ERA5's, so ERA5 is fetched for 1958-1987 only; the check of ERA5 against
  MERRA-2 at 60N, 10 hPa became the check of the 1980-1987 overlap. Tests, targets, predictors, winters and Holm
  families are unchanged.
AMENDMENT 5 (2026-11-29; a test added after A, B, C and A2 had been seen, so it is exploratory by the study's own rule):
  D  Does geomagnetic activity change the temperature of the winter polar stratosphere? The mechanism proposed for
     particles is less ozone, so less infrared cooling in the dark (a warmer upper stratosphere in midwinter) and less
     solar heating once the sun returns (a colder polar stratosphere and a stronger vortex in late winter).
     Target: MERRA-2's 65-90N cap temperature (held daily zonal means; a month needs 20 days), winters 1980/81-2025/26
     less the eruption winters, with C's predictors and model M1 (QBO30, QBO50, ONI, F10.7, Ap) and C's surrogates.
     PRIMARY: Ap's coefficient on four targets, the upper layer (1, 3, 5 hPa) and the lower layer (30, 50, 70, 100 hPa),
     each in December-January and in February-March (weighted by days): one Holm family of 4, two-sided.
     DESCRIPTIVE: Ap's and F10.7's coefficients at each level 1-100 hPa, November to March, FDR 5 %.
     The Northern Hemisphere only: the held MERRA-2 files stop at 40N.
AMENDMENT 4 (2026-11-29; the SWOOSH results of B had been seen): test B is run again on Aura MLS's own monthly ozone
  (ML3MBO3 v005, doi:10.5067/AURA/MLS/DATA/3546; NASA GES DISC, one file a year, 2004-08 on), the instrument SWOOSH's
  polar-night record rests on. Same model, months, layer (the MLS levels from 1 to 3.2 hPa) and Holm families.
  PRIMARY (B2): the zonal means on pressure (group "O3 PressureZM"), the 4° bins centred 68-80 (66-82, MLS reaches 82°),
  area weighted: geographic latitude, the fallback B names, because MLS gives equivalent latitude on potential
  temperature only.
AMENDMENT 3 (2026-11-29; the SWOOSH results of A had been seen): test A is run again on a second, independent record,
  NASA's SBUV Merged Ozone Data v8.7 (MOD v2 release 3; Frith et al. 2020, Atmos. Meas. Tech. 13, 2733; Ziemke et al.
  2021, Atmos. Meas. Tech. 14, 6407): nadir backscatter instruments only, monthly 5° zonal-mean layer amounts, 1970-01
  to 2025-12. Same model, same months left out, same area (20S-20N, a month needs 75 % of its bands).
  PRIMARY (A2): the six layers between 16.06 and 1.013 hPa (layers 10-15), 1984-01 on as SWOOSH, one Holm family.
  DESCRIPTIVE: the same layers from 1970-01, El Chichón's months (1982-04 to 1983-12) left out too; the 5° bands at
  each layer, FDR 5 %.
AMENDMENT 2 (2026-11-29; the first build stopped on a month GFZ's file lacks, before any test): the surrogates span the
  longest unbroken run of months both series have, ending at the last of them, instead of 1948-01 to 2026-10; it
  must open by October 1958 (the first winter's Ap window). The report gives the span and the months left out.

    python solar_strat.py merra2                                  # the MERRA-2 monthly table from the held daily files
    python solar_strat.py fetch [--budget-min 200] [--refresh]   # Actions only: CDS + HTTP, each unit uploaded
    python solar_strat.py build                                   # the tests, solar_strat.json, figures, report
    python solar_strat.py site --dest studies/solar-strat         # the results file the page is written from
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "scripts" / "lib"), str(REPO / "scripts" / "sst")]
from cpc_official_enso import ONI_URL, parse_oni
from localdirs import env_dir
from webget import DEFAULT_UA

TAG = os.environ.get("SOLAR_TAG", "")  # release each fetched unit and the results go to (Actions)

SWOOSH_URL = "https://csl.noaa.gov/groups/csl8/swoosh/data/v02.7/swoosh-v02.74-198401-202609-latpress-5deg-L31.nc"
SBUV_URL = "https://acd-ext.gsfc.nasa.gov/Data_services/merged/data/sbuv_v87_mod.int_lyr.70-25.za.r3.txt"
SBUV_LAYERS = tuple(range(10, 16))  # layer n lies between 1013.25 x 10^(-0.2 (n - 1)) hPa and the next: 16.06-1.013 hPa
GFZ_URL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
ERA5_SET = "reanalysis-era5-pressure-levels-monthly-means"
ERA5_LEVELS = (1, 3, 5, 10, 20, 30, 50, 70, 100)
ERA5_SPANS = ((1958, 1967), (1968, 1977), (1978, 1987))  # one CDS request each
ERA5_LATE = ((1988, 1997), (1998, 2007), (2008, 2017), (2018, 2025))  # the rest of ERA5, for tests F and G only
ERA5_T_HELD = ((1978, 1987), (1988, 1997))  # test H's temperature: these spans' wind GRIBs hold it too
ERA5_T = ((1998, 2007), (2008, 2017), (2018, 2025))  # and these are one CDS request each
SSW_CATALOGUE = HERE / "reference" / "strat_history_events.json"  # build_strat_history.py: MERRA-2, 1980 on
JOIN = 1980  # MERRA-2's first year: the winds are ERA5's before it, MERRA-2's from it
M2_STRAT = REPO / "scripts" / "telecon" / "data" / "m2_strat"  # daily zonal means 40-90N, 42 levels (held)
M2_ZMU = HERE / "data" / "m2_zmu"  # daily zonal-mean u 50S-50N, 100-10 hPa (held)
SERIES_END = (2026, 10)  # the monthly F10.7 and Ap the surrogates span end here
LAST_WINTER = 2025  # December's year
QBO_LEVELS = (10, 20, 30, 50, 70)
VOLCANIC = (1963, 1964, 1982, 1983, 1991, 1992)  # winters (December's year) after Agung, El Chichón, Pinatubo
PINATUBO = (pd.Period("1991-06", "M"), pd.Period("1993-12", "M"))
CHICHON = (pd.Period("1982-04", "M"), pd.Period("1983-12", "M"))
SURROGATES = 5000
RNG = np.random.default_rng(20261129)
ALPHA, FDR = 0.05, 0.05


def folder() -> Path:
    return env_dir("SOLAR_DIR")


# ── fetch (Actions only) ─────────────────────────────────────────────────────
def era5_units(spans=ERA5_SPANS, variable: str = "u_component_of_wind", stem: str = "era5") -> list[dict]:
    """One CDS request per span of years."""
    return [
        dict(
            unit=f"{stem}_{a}_{b}",
            req={
                "product_type": ["monthly_averaged_reanalysis"],
                "variable": [variable],
                "pressure_level": [str(p) for p in ERA5_LEVELS],
                "year": [str(y) for y in range(a, b + 1)],
                "month": [f"{m:02d}" for m in range(1, 13)],
                "time": ["00:00"],
                "grid": [2.5, 2.5],
                "data_format": "grib",
            },
        )
        for a, b in spans
    ]


def upload(*paths: Path) -> None:
    if not TAG:
        return
    for _ in range(3):
        r = subprocess.run(
            ["gh", "release", "upload", TAG, "--clobber", *map(str, paths)], capture_output=True, text=True, check=False
        )
        if r.returncode == 0:
            print(f"    uploaded {', '.join(p.name for p in paths)} → {TAG}", flush=True)
            return
        print(f"    upload failed: {r.stderr.strip()[:300]}", flush=True)
        time.sleep(10)
    raise RuntimeError("release upload failed")


def release_file(dest: Path) -> bool:
    """A file the release already holds, by its name, into dest's folder."""
    if not TAG:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["gh", "release", "download", TAG, "-p", dest.name, "-D", str(dest.parent), "--clobber"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode:
        print(f"    {dest.name}: not downloaded from {TAG}: {r.stderr.strip()[:300]}", flush=True)
    return r.returncode == 0 and dest.exists()


def download(url: str, dest: Path, tries: int = 3) -> None:
    """Stream url to dest (written atomically) with the pipeline's User-Agent."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_UA})
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, dest)
            print(f"  {dest.name}: {dest.stat().st_size / 1e6:.1f} MB from {url}", flush=True)
            return
        except Exception as e:  # noqa: BLE001  retried, then raised
            print(f"  {url}: try {i + 1} failed ({e})", flush=True)
            if i == tries - 1:
                raise
            time.sleep(15 * (i + 1))


def reduce_swoosh(raw: Path, dest: Path) -> None:
    """Keep the merged ozone mixing ratio (geographic and, if present, equivalent-latitude grid) and the month axis;
    list every merged ozone variable the file has."""
    import xarray as xr

    with xr.open_dataset(raw, decode_times=False) as ds:
        print(f"  SWOOSH dims {dict(ds.sizes)}", flush=True)
        o3 = sorted(v for v in ds.data_vars if v.startswith("combined") and "o3" in v)
        for v in o3:
            print(f"    {v} {ds[v].dims} {ds[v].attrs.get('units', '')} {ds[v].attrs.get('long_name', '')}", flush=True)
        keep = [v for v in ("combinedo3q", "combinedo3qeq", "year", "month") if v in ds]
        if "combinedo3q" not in keep or not {"year", "month"} <= set(keep):
            raise SystemExit(f"SWOOSH file lacks combinedo3q, year or month: {sorted(ds.variables)}")
        ds[keep].load().to_netcdf(dest, encoding={v: {"zlib": True, "complevel": 4} for v in keep})
    print(f"  {dest.name}: {', '.join(keep)}", flush=True)


def reduce_sbuv(raw: Path, dest: Path) -> None:
    """SBUV MOD's text file (a block per month: 'Jan 1970', then a row per 5° band of layer amounts) -> the layers
    SBUV_LAYERS [month, layer, lat]; a zero is a band without data."""
    lines = raw.read_text().splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.split()[:2] == ["Lat", "Bin"])
    print("\n".join("    " + ln for ln in lines[: head + 1]), flush=True)
    names = [x.strip() for x in lines[head].split("  ") if x.strip()][1:]
    cols = [names.index(f"Lyr {n}") for n in SBUV_LAYERS]
    months, blocks, lat = [], [], None
    for ln in lines[head - 2 :]:  # the first month's heading stands above the column names
        f = ln.split()
        if len(f) == 2 and f[0][:3] in calendar.month_abbr[1:] and f[1].isdigit():
            months.append(int(f[1]) * 100 + list(calendar.month_abbr).index(f[0][:3]))
            blocks.append([])
        elif len(f) == len(names) + 2 and blocks:
            blocks[-1].append([float(x) for x in f])
    a = np.array(blocks)  # [month, band, 2 + columns]
    if a.ndim != 3 or a.shape[1] != 36:
        raise SystemExit(f"SBUV blocks are not 36 bands a month: {a.shape}")
    lat = a[0, :, :2].mean(1)
    o3 = a[:, :, 2:][:, :, cols].transpose(0, 2, 1)
    o3[o3 <= 0] = np.nan
    top = 1013.25 * 10 ** (-0.2 * (np.array(SBUV_LAYERS) - 1))
    np.savez_compressed(dest, ym=np.array(months), lat=lat, bottom=top, top=top * 10**-0.2, o3=o3.astype(np.float32))
    print(
        f"  {dest.name}: {len(months)} months {months[0]}..{months[-1]}, columns {[names[c] for c in cols]}", flush=True
    )


def mls_granules() -> list:
    """Aura MLS Level 3 monthly binned ozone (ML3MBO3 v005): one netCDF file a year from 2004, at NASA GES DISC behind
    an Earthdata login (EARTHDATA_USERNAME / EARTHDATA_PASSWORD)."""
    import earthaccess

    earthaccess.login(strategy="environment")
    return sorted(earthaccess.search_data(short_name="ML3MBO3", version="005"), key=lambda g: g.data_links()[0])


def reduce_mls(raw: Path, dest: Path) -> None:
    """One year's file -> the monthly zonal means on pressure, 100-0.1 hPa, in ppmv [month, level, lat]."""
    import netCDF4

    with netCDF4.Dataset(raw) as ds:
        g = ds["O3 PressureZM"]
        lev = np.asarray(g["lev"][:], float)
        keep = (lev <= 100.5) & (lev >= 0.099)
        v = g["value"]
        if v.dimensions != ("time", "lev", "lat") or "vmr" not in v.units:
            raise SystemExit(f"{raw.name}: O3 PressureZM value is {v.dimensions} in {v.units}")
        o3 = np.ma.filled(v[:].astype(float), np.nan)[:, keep] * 1e6
        o3[o3 < -900] = np.nan
        days = pd.Timestamp("1950-01-01") + pd.to_timedelta(np.asarray(g["time"][:], float), unit="D")
        ym = np.array([d.year * 100 + d.month for d in days])
        np.savez_compressed(dest, ym=ym, level=lev[keep], lat=np.asarray(g["lat"][:], float), o3=o3.astype(np.float32))
    print(f"  {dest.name}: {len(ym)} months {ym[0]}..{ym[-1]}, {int(np.isfinite(o3).sum())} values", flush=True)


def fetch_mls(d: Path) -> list:
    """Every year's file not yet reduced: fetched, reduced, uploaded, deleted. Returns the years still missing."""
    if not (os.environ.get("EARTHDATA_USERNAME") and os.environ.get("EARTHDATA_PASSWORD")):
        print("::warning::no Earthdata login: Aura MLS not fetched", flush=True)
        return ["mls"]
    import earthaccess

    missing = []
    for g in mls_granules():
        name = g.data_links()[0].rsplit("/", 1)[1]
        table = d / f"mls_o3_{name[-7:-3]}.npz"
        if table.exists():
            print(f"  {table.name}: held", flush=True)
            continue
        try:
            raw = Path(earthaccess.download([g], str(d / "raw"))[0])
            reduce_mls(raw, table)
            upload(table)
            raw.unlink()
        except Exception as e:  # noqa: BLE001  one year's failure leaves the others
            print(f"::warning::{name}: {e}", flush=True)
            missing.append(table.stem)
    return missing


def mls_probe() -> None:
    """Fetch the newest year's file and print what it holds: every group, variable, shape and the ends of each
    coordinate. The reader is written against this."""
    import earthaccess
    import netCDF4

    g = mls_granules()
    print(
        f"{len(g)} files: {g[0].data_links()[0].rsplit('/', 1)[1]} .. {g[-1].data_links()[0].rsplit('/', 1)[1]}",
        flush=True,
    )
    raw = Path(earthaccess.download([g[-1]], str(folder() / "raw"))[0])
    print(f"{raw.name}: {raw.stat().st_size / 1e6:.0f} MB", flush=True)

    def walk(grp, pad=""):
        for k in grp.ncattrs():
            print(f"{pad}@{k} = {str(grp.getncattr(k))[:120]}")
        for name, v in grp.variables.items():
            numeric = getattr(v.dtype, "kind", "") in "fiu" and getattr(
                v.dtype, "kind", ""
            )  # a text variable has dtype str
            a = np.ma.filled(v[:].astype(float), np.nan).ravel() if numeric and v.size < 5000 else None
            ends = f" [{a[0]:g} .. {a[-1]:g}]" if a is not None and a.size else ""
            attrs = ", ".join(
                f"{k}={str(v.getncattr(k))[:40]}" for k in v.ncattrs() if k in ("units", "long_name", "_FillValue")
            )
            print(f"{pad}{name} {v.dimensions} {v.shape} {v.dtype}{ends} {attrs}")
        for name, sub in grp.groups.items():
            print(f"{pad}[{name}]")
            walk(sub, pad + "  ")

    with netCDF4.Dataset(raw) as ds:
        walk(ds)


def reduce_era5(raw: Path, dest: Path, name: str = "u") -> None:
    """GRIB of monthly means -> the zonal mean of `name` (u or t) [month, level, lat] (lat north to south)."""
    import eccodes

    fields, lat = {}, None
    with open(raw, "rb") as fh:
        while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
            try:
                var = eccodes.codes_get(h, "shortName")
                if var != name:  # the first wind requests asked for temperature too
                    continue
                lev = eccodes.codes_get_long(h, "level")
                ym = eccodes.codes_get_long(h, "dataDate") // 100
                nj, ni = eccodes.codes_get_long(h, "Nj"), eccodes.codes_get_long(h, "Ni")
                la1 = eccodes.codes_get_double(h, "latitudeOfFirstGridPointInDegrees")
                la2 = eccodes.codes_get_double(h, "latitudeOfLastGridPointInDegrees")
                v = eccodes.codes_get_values(h).reshape(nj, ni)
                if eccodes.codes_get_long(h, "bitmapPresent"):
                    raise ValueError(f"{var} {lev} hPa {ym}: missing points")
                if la1 < la2:
                    v = v[::-1]
                lat = np.linspace(max(la1, la2), min(la1, la2), nj)
                fields[(var, lev, ym)] = v.mean(1)
            finally:
                eccodes.codes_release(h)
    months = sorted({k[2] for k in fields})
    zm = np.stack([np.stack([fields[(name, p, m)] for p in ERA5_LEVELS]) for m in months]).astype(np.float32)
    np.savez_compressed(dest, ym=np.array(months), level=np.array(ERA5_LEVELS), lat=lat, **{name: zm})
    print(f"  {dest.name}: {len(months)} months {months[0]}..{months[-1]}", flush=True)


MAP_LEVELS = (1, 3, 10)  # the levels the page's maps are drawn at


def reduce_maps(raws: list[Path], dest: Path) -> None:
    """The wind GRIBs -> u on the grid at MAP_LEVELS [month, level, lat, lon] (lat north to south), for the maps."""
    import eccodes

    fields, lat, lon = {}, None, None
    for raw in raws:
        with open(raw, "rb") as fh:
            while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
                try:
                    lev = eccodes.codes_get_long(h, "level")
                    if eccodes.codes_get(h, "shortName") != "u" or lev not in MAP_LEVELS:
                        continue
                    ym = eccodes.codes_get_long(h, "dataDate") // 100
                    nj, ni = eccodes.codes_get_long(h, "Nj"), eccodes.codes_get_long(h, "Ni")
                    la1 = eccodes.codes_get_double(h, "latitudeOfFirstGridPointInDegrees")
                    la2 = eccodes.codes_get_double(h, "latitudeOfLastGridPointInDegrees")
                    lo1 = eccodes.codes_get_double(h, "longitudeOfFirstGridPointInDegrees")
                    step = eccodes.codes_get_double(h, "iDirectionIncrementInDegrees")
                    if eccodes.codes_get_long(h, "bitmapPresent") or eccodes.codes_get_long(h, "iScansNegatively"):
                        raise ValueError(f"u {lev} hPa {ym}: missing points, or longitudes that run westward")
                    v = eccodes.codes_get_values(h).reshape(nj, ni)
                    lat, lon = np.linspace(max(la1, la2), min(la1, la2), nj), lo1 + step * np.arange(ni)
                    fields[(lev, ym)] = v[::-1] if la1 < la2 else v
                finally:
                    eccodes.codes_release(h)
    months = sorted({k[1] for k in fields})
    u = np.stack([np.stack([fields[(p, m)] for p in MAP_LEVELS]) for m in months]).astype(np.float16)
    np.savez_compressed(dest, ym=np.array(months), level=np.array(MAP_LEVELS), lat=lat, lon=lon, u=u)
    print(f"  {dest.name}: {len(months)} months {months[0]}..{months[-1]}, {u.shape[2]} x {u.shape[3]}", flush=True)


def reduce_merra2(dest: Path) -> None:
    """The held MERRA-2 daily zonal-mean u -> monthly means of the days present (a month needs 20) on ERA5's 2.5°
    latitudes and ERA5_LEVELS, from 1980-01: m2_strat north of 40N (every level), m2_zmu at 50S-37.5N (100-10 hPa);
    NaN where neither has the point. Nothing is downloaded."""
    import xarray as xr

    lat = np.arange(90, -90.1, -2.5)

    def monthly(days: pd.DatetimeIndex, u: np.ndarray) -> tuple[pd.PeriodIndex, np.ndarray, np.ndarray]:
        g = pd.DataFrame(u.reshape(len(days), -1), index=days.to_period("M")).groupby(level=0)
        n = g.size()
        return n.index, g.mean().to_numpy().reshape(len(n), *u.shape[1:]), n.to_numpy()

    days, north, cap = [], [], []
    north_lat = lat[lat >= 40]
    for f in sorted(M2_STRAT.glob("m2_strat_*.nc")):
        with xr.open_dataset(f) as ds:
            u = ds["ubar"].sel(lev=list(ERA5_LEVELS), method="nearest").transpose("time", "lev", "lat")
            if not np.allclose(u.lev, ERA5_LEVELS):
                raise SystemExit(f"{f.name} lacks a level of {ERA5_LEVELS}")
            x, la = u.to_numpy(), u.lat.to_numpy()
            north.append(np.apply_along_axis(lambda v, la=la: np.interp(north_lat, la, v), 2, x))
            cap.append(ds["cap_T"].sel(lev=list(ERA5_LEVELS), method="nearest").transpose("time", "lev").to_numpy())
            days.append(pd.DatetimeIndex(ds.time.values))
    mn, un, nn = monthly(days[0].append(days[1:]), np.concatenate(north))
    _, tn, _ = monthly(days[0].append(days[1:]), np.concatenate(cap))
    tn[nn < 20] = np.nan
    days, eq = [], []
    eq_lat = lat[(lat >= -50) & (lat < 40)]
    for f in sorted(M2_ZMU.glob("zmu_*.npz")):
        z = np.load(f)
        j = [int(np.flatnonzero(np.isclose(z["lat"], v))[0]) for v in eq_lat]
        x = np.full((len(z["time"]), len(ERA5_LEVELS), len(eq_lat)), np.nan, np.float32)
        for k, p in enumerate(ERA5_LEVELS):
            if p in z["lev"]:
                x[:, k] = z["u"][:, int(np.flatnonzero(z["lev"] == p)[0])][:, j]
        eq.append(x)
        days.append(pd.DatetimeIndex(z["time"]))
    me, ue, ne = monthly(days[0].append(days[1:]), np.concatenate(eq))
    months = pd.period_range(f"{JOIN}-01", max(mn[nn >= 20][-1], me[ne >= 20][-1]), freq="M")
    u = np.full((len(months), len(ERA5_LEVELS), len(lat)), np.nan, np.float32)
    count = {}
    for m, x, n, sel, name in ((me, ue, ne, np.isin(lat, eq_lat), "eq"), (mn, un, nn, lat >= 40, "north")):
        x[n < 20] = np.nan
        u[months.get_indexer(m)[:, None], :, np.flatnonzero(sel)[None]] = x.transpose(0, 2, 1)
        count[name] = pd.Series(n, m).reindex(months, fill_value=0).to_numpy()
    ym = np.array([p.year * 100 + p.month for p in months])
    cap_t = np.full((len(months), len(ERA5_LEVELS)), np.nan, np.float32)  # the 65-90N cap temperature, K
    cap_t[months.get_indexer(mn[mn <= months[-1]])] = tn[mn <= months[-1]]
    np.savez_compressed(
        dest,
        ym=ym,
        level=np.array(ERA5_LEVELS),
        lat=lat,
        u=u,
        cap_t=cap_t,
        days_north=count["north"],
        days_eq=count["eq"],
    )
    print(f"  {dest.name}: {len(months)} months {ym[0]}..{ym[-1]}", flush=True)


def fetch(budget_min: float, refresh: bool) -> int:
    if not os.environ.get("GITHUB_ACTIONS"):
        raise SystemExit("fetch runs in GitHub Actions only (solar-strat.yml)")
    from cds_seq import retrieve

    d, t0, missing = folder(), time.time(), []
    for url, name in ((GFZ_URL, "gfz_kp_ap_sn_f107.txt"), (ONI_URL, "cpc_oni.txt")):
        dest = d / name
        if dest.exists() and not refresh:
            print(f"  {name}: held", flush=True)
            continue
        download(url, dest)
        upload(dest)
    sw = d / "swoosh_o3.nc"
    if sw.exists() and not refresh:
        print(f"  {sw.name}: held", flush=True)
    else:
        raw = d / "raw" / SWOOSH_URL.rsplit("/", 1)[1]
        download(SWOOSH_URL, raw)
        reduce_swoosh(raw, sw)
        upload(sw)
    sb = d / "sbuv_mod.npz"
    if sb.exists() and not refresh:
        print(f"  {sb.name}: held", flush=True)
    else:
        raw = d / "raw" / SBUV_URL.rsplit("/", 1)[1]
        download(SBUV_URL, raw)
        reduce_sbuv(raw, sb)
        upload(sb)
    missing += fetch_mls(d)
    if not (d / "merra2_zm.npz").exists():
        print(
            "::warning::merra2_zm.npz is not in the release: `solar_strat.py merra2` where MERRA-2 is held", flush=True
        )
        missing.append("merra2_zm")
    late = {u["unit"] for u in era5_units(ERA5_LATE)}  # tests F and G wait for these; the others do not
    for u in era5_units() + era5_units(ERA5_LATE):
        table, raw = d / f"{u['unit']}.npz", d / "raw" / f"{u['unit']}.grib"
        if table.exists():
            print(f"  {table.name}: held", flush=True)
            continue
        if not raw.exists():
            ok = retrieve(ERA5_SET, u["req"], raw, u["unit"], start_by=t0 + budget_min * 60)
            if not ok:
                print(f"::warning::{u['unit']}: no ERA5 file this run", flush=True)
                if u["unit"] not in late:
                    missing.append(u["unit"])
                continue
            upload(raw)
        reduce_era5(raw, table)
        upload(table)
    for a, b in ERA5_T_HELD + ERA5_T:  # test H waits for these; no other test does
        u = era5_units(((a, b),), "temperature", "era5_t")[0]
        table = d / f"{u['unit']}.npz"
        if table.exists():
            print(f"  {table.name}: held", flush=True)
            continue
        if (a, b) in ERA5_T_HELD:
            raw = d / "raw" / f"era5_{a}_{b}.grib"
            if not raw.exists() and not release_file(raw):
                print(f"::warning::{u['unit']}: the wind GRIB that holds it is not in the release", flush=True)
                continue
        else:
            raw = d / "raw" / f"{u['unit']}.grib"
            if not raw.exists():
                if not retrieve(ERA5_SET, u["req"], raw, u["unit"], start_by=t0 + budget_min * 60):
                    print(f"::warning::{u['unit']}: no ERA5 file this run", flush=True)
                    continue
                upload(raw)
        reduce_era5(raw, table, "t")
        upload(table)
    maps = d / "era5_maps.npz"  # no request: the wind GRIBs the release holds, on their grid (no test waits for it)
    if maps.exists():
        print(f"  {maps.name}: held", flush=True)
    else:
        raws = [d / "raw" / f"{u['unit']}.grib" for u in era5_units(ERA5_SPANS + ERA5_LATE)]
        if all(r.exists() or release_file(r) for r in raws):
            reduce_maps(raws, maps)
            upload(maps)
        else:
            print("::warning::era5_maps.npz: a wind GRIB is not in the release, so the page's maps wait", flush=True)
    print(f"fetch done in {(time.time() - t0) / 60:.1f} min; missing: {missing or 'none'}", flush=True)
    return 0 if not missing else 2


# ── inputs ───────────────────────────────────────────────────────────────────
def gfz_monthly(path: Path) -> pd.DataFrame:
    """Monthly means of daily Ap and F10.7 (1 AU) from GFZ's file; a month needs 20 days."""
    lines = path.read_text().splitlines()
    names = next(ln for ln in lines if ln.startswith("#YYY"))[1:].split()
    rows = [ln.split() for ln in lines if ln.strip() and not ln.startswith("#")]
    if any(len(r) != len(names) for r in rows):
        raise SystemExit(f"GFZ rows do not match the header {names}")
    a = np.array(rows, dtype=float)
    df = pd.DataFrame({"ap": a[:, names.index("Ap")], "f107": a[:, names.index("F10.7adj")]})
    df[df < 0] = np.nan  # GFZ marks a missing value with -1
    df.index = pd.PeriodIndex([pd.Period(year=int(y), month=int(m), freq="M") for y, m in a[:, :2]])
    g = df.groupby(level=0)
    return g.mean().where(g.count() >= 20)


def oni_monthly(path: Path) -> pd.Series:
    s = pd.Series(parse_oni(path.read_text()))
    s.index = pd.PeriodIndex(s.index, freq="M")
    return s.sort_index()


def _months(ym) -> pd.PeriodIndex:
    return pd.PeriodIndex([pd.Period(year=int(x // 100), month=int(x % 100), freq="M") for x in ym])


class Winds:
    """Monthly zonal-mean u [month, level, lat] on one continuous axis from 1958-01: ERA5 before JOIN, shifted by the
    mean MERRA-2 - ERA5 difference of its calendar month over the overlap (JOIN to ERA5's end), MERRA-2 from JOIN."""

    def __init__(self, d: Path):
        parts = [np.load(d / f"{u['unit']}.npz") for u in era5_units()]
        em = _months(np.concatenate([p["ym"] for p in parts]))
        if not em.equals(pd.period_range(f"{ERA5_SPANS[0][0]}-01", f"{ERA5_SPANS[-1][1]}-12", freq="M")):
            raise SystemExit("ERA5 months are not continuous over the requested decades")
        self.lat, self.level = parts[0]["lat"], tuple(int(p) for p in parts[0]["level"])
        e = np.concatenate([p["u"] for p in parts]).astype(float)
        m2 = np.load(d / "merra2_zm.npz")
        mm = _months(m2["ym"])
        if not (np.allclose(m2["lat"], self.lat) and tuple(int(p) for p in m2["level"]) == self.level):
            raise SystemExit("the MERRA-2 table is not on ERA5's levels and latitudes")
        if mm[0] != pd.Period(f"{JOIN}-01", "M") or not mm.equals(pd.period_range(mm[0], mm[-1], freq="M")):
            raise SystemExit(f"the MERRA-2 table is not one monthly axis from {JOIN}-01")
        m = m2["u"].astype(float)
        before, over = em < pd.Period(f"{JOIN}-01", "M"), em >= pd.Period(f"{JOIN}-01", "M")
        self.overlap = em[over], e[over], m[: over.sum()]
        diff = self.overlap[2] - self.overlap[1]
        cal = self.overlap[0].month
        shift = np.stack([np.nanmean(diff[cal == k], 0) for k in range(1, 13)])  # [calendar month, level, lat]
        self.months = em[before].append(mm)
        self.u = np.concatenate([e[before] + shift[em[before].month - 1], m])
        self.days = {k: m2[k] for k in ("days_north", "days_eq")}
        self.cap_t = (
            pd.DataFrame(m2["cap_t"].astype(float), index=mm, columns=self.level) if "cap_t" in m2.files else None
        )

    def _at(self, x: np.ndarray, lev: int, lat: float) -> np.ndarray:
        return x[:, self.level.index(lev), int(np.argmin(np.abs(self.lat - lat)))]

    def _band(self, x: np.ndarray, lev: int, lo: float, hi: float) -> np.ndarray:
        m = (self.lat >= lo) & (self.lat <= hi)
        w = np.cos(np.deg2rad(self.lat[m]))
        return x[:, self.level.index(lev)][:, m] @ w / w.sum()

    def at(self, lev: int, lat: float) -> pd.Series:
        return pd.Series(self._at(self.u, lev, lat), index=self.months)

    def band(self, lev: int, lo: float, hi: float) -> pd.Series:
        return pd.Series(self._band(self.u, lev, lo, hi), index=self.months)

    def join(self) -> dict:
        """ERA5 against MERRA-2 over the overlap, before the shift: u at 60N, 10 hPa and the equatorial u at 30 and
        50 hPa; and how many MERRA-2 months lack days."""
        months, e, m = self.overlap
        win = months.month.isin([11, 12, 1, 2, 3])

        def pair(a, b):
            d = b - a
            return dict(r=float(np.corrcoef(a, b)[0, 1]), mean_diff=float(d.mean()), sd_diff=float(d.std()))

        out = dict(span=f"{months[0]} to {months[-1]}", months=len(months))
        out["u60_10"] = pair(self._at(e, 10, 60), self._at(m, 10, 60))
        out["u60_10"]["r_nov_mar"] = float(np.corrcoef(self._at(e, 10, 60)[win], self._at(m, 10, 60)[win])[0, 1])
        for lev in (30, 50):
            out[f"eq_{lev}"] = pair(self._band(e, lev, -5, 5), self._band(m, lev, -5, 5))
        full = self.months[-len(self.days["days_north"]) :].days_in_month.to_numpy()
        for k, n in self.days.items():
            short = (n > 0) & (n < full)
            out[k] = dict(months_short=int(short.sum()), fewest=int(n[n > 0].min()))
        return out


class Era5:
    """ERA5's own monthly zonal-mean u from 1958, unjoined: for latitudes and levels MERRA-2 is not held at."""

    def __init__(self, d: Path):
        parts = [np.load(d / f"{u['unit']}.npz") for u in era5_units(ERA5_SPANS + ERA5_LATE)]
        self.months = _months(np.concatenate([p["ym"] for p in parts]))
        if not self.months.equals(pd.period_range(self.months[0], self.months[-1], freq="M")):
            raise SystemExit("ERA5 months are not continuous over the requested spans")
        self.lat, self.level = parts[0]["lat"], tuple(int(p) for p in parts[0]["level"])
        self.u = np.concatenate([p["u"] for p in parts]).astype(float)

    @staticmethod
    def held(d: Path) -> bool:
        return all((d / f"{u['unit']}.npz").exists() for u in era5_units(ERA5_SPANS + ERA5_LATE))

    def at(self, lev: int, lat: float) -> pd.Series:
        return pd.Series(self.u[:, self.level.index(lev), int(np.argmin(np.abs(self.lat - lat)))], index=self.months)

    def box(self, levels, lo: float, hi: float) -> pd.Series:
        """The mean over `levels` of the cos-weighted mean of the latitudes lo..hi."""
        m = (self.lat >= lo) & (self.lat <= hi)
        w = np.cos(np.deg2rad(self.lat[m]))
        k = [self.level.index(p) for p in levels]
        return pd.Series((self.u[:, k][:, :, m] @ w / w.sum()).mean(1), index=self.months)


class Era5T:
    """ERA5's monthly zonal-mean temperature from 1978 (test H)."""

    def __init__(self, d: Path):
        parts = [np.load(f) for f in self.files(d)]
        self.months = _months(np.concatenate([p["ym"] for p in parts]))
        if not self.months.equals(pd.period_range(self.months[0], self.months[-1], freq="M")):
            raise SystemExit("ERA5 temperature months are not continuous over the requested spans")
        self.lat, self.level = parts[0]["lat"], tuple(int(p) for p in parts[0]["level"])
        self.t = np.concatenate([p["t"] for p in parts]).astype(float)

    @staticmethod
    def files(d: Path) -> list[Path]:
        return [d / f"era5_t_{a}_{b}.npz" for a, b in ERA5_T_HELD + ERA5_T]

    @classmethod
    def held(cls, d: Path) -> bool:
        return all(f.exists() for f in cls.files(d))

    def at(self, lev: int, lat: float) -> pd.Series:
        return pd.Series(self.t[:, self.level.index(lev), int(np.argmin(np.abs(self.lat - lat)))], index=self.months)

    def layer(self, levels, lo: float, hi: float) -> pd.Series:
        """The mean over ln p (trapezoid over `levels`) of the cos-weighted mean of the latitudes lo..hi."""
        m = (self.lat >= lo) & (self.lat <= hi)
        w = np.cos(np.deg2rad(self.lat[m]))
        x = np.log(np.asarray(levels, float))
        wl = np.empty(len(x))
        wl[0], wl[-1], wl[1:-1] = (x[1] - x[0]) / 2, (x[-1] - x[-2]) / 2, (x[2:] - x[:-2]) / 2
        k = [self.level.index(p) for p in levels]
        return pd.Series((self.t[:, k][:, :, m] @ w / w.sum()) @ wl / wl.sum(), index=self.months)


def deseason(s: pd.Series | pd.DataFrame):
    return s - s.groupby(s.index.month).transform("mean")


def qbo_eofs(w: Winds) -> tuple[pd.DataFrame, list[float]]:
    """The first two principal components (unit variance) of the deseasonalised equatorial u at 10-70 hPa."""
    U = deseason(pd.DataFrame({p: w.band(p, -5, 5) for p in QBO_LEVELS})).dropna()
    A = U.to_numpy() - U.to_numpy().mean(0)
    u_, s, _ = np.linalg.svd(A, full_matrices=False)
    pcs = u_[:, :2] * s[:2]
    pcs /= pcs.std(0)
    for k, lev in enumerate((30, 50)):  # orient: PC1 westerly at 30 hPa, PC2 westerly at 50 hPa
        if np.corrcoef(pcs[:, k], U[lev])[0, 1] < 0:
            pcs[:, k] *= -1
    return pd.DataFrame(pcs, index=U.index, columns=["qbo1", "qbo2"]), (s[:2] ** 2 / (s**2).sum()).tolist()


def holm(p) -> np.ndarray:
    """Holm-adjusted p of a 1-D array."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1.0, (p.size - np.arange(p.size)) * p[o]))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def tdist_p(beta, se, dof):
    """Two-sided p of beta / se on dof degrees of freedom."""
    from scipy import stats

    return 2 * stats.t.sf(np.abs(np.asarray(beta) / np.asarray(se)), dof)


def ols(X: np.ndarray, Y: np.ndarray):
    """beta (k, m), se (k, m), R² (m,), two-sided p (k, m) of OLS on Y (n, m)."""
    n, k = X.shape
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    ssr = ((Y - X @ beta) ** 2).sum(0)
    r2 = 1 - ssr / ((Y - Y.mean(0)) ** 2).sum(0)
    se = np.sqrt(np.outer(np.diag(np.linalg.inv(X.T @ X)), ssr / (n - k)))
    return beta, se, r2, tdist_p(beta, se, n - k)


# ── test A: ultraviolet and ozone ───────────────────────────────────────────
def swoosh(d: Path):
    """(months, level hPa, lat, {name: [month, level, lat]}) of the merged ozone (ppmv)."""
    import xarray as xr

    with xr.open_dataset(d / "swoosh_o3.nc", decode_times=False) as ds:
        months = pd.PeriodIndex(
            [pd.Period(year=int(y), month=int(m), freq="M") for y, m in zip(ds["year"].values, ds["month"].values)]
        )
        grids = {}
        for v in (v for v in ds.data_vars if v.startswith("combined")):
            da = ds[v]
            tdim = ds["year"].dims[0]
            ldim = next(x for x in da.dims if "lev" in x)
            adim = next(x for x in da.dims if "lat" in x)
            grids[v] = (da.transpose(tdim, ldim, adim).values.astype(float), ds[ldim].values, ds[adim].values)
    level, lat = grids["combinedo3q"][1], grids["combinedo3q"][2]
    return months, level, lat, grids


def test_a(d: Path, ix: pd.DataFrame, qbo: pd.DataFrame) -> dict:
    months, level, lat, grids = swoosh(d)
    return ozone_fit(months, level, lat, grids["combinedo3q"][0], ix, qbo, primary=level <= 10)


def test_a2(d: Path, ix: pd.DataFrame, qbo: pd.DataFrame) -> dict:
    """Test A on SBUV MOD's layers: 1984 on (primary), and from 1970 with El Chichón's months out (descriptive)."""
    z = np.load(d / "sbuv_mod.npz")
    months, level = _months(z["ym"]), np.sqrt(z["bottom"] * z["top"])
    o3, since = z["o3"].astype(float), months >= pd.Period("1984-01", "M")
    out = ozone_fit(months[since], level, z["lat"], o3[since], ix, qbo, primary=np.ones(level.size, bool))
    out["layers_hpa"] = [[float(b), float(t)] for b, t in zip(z["bottom"], z["top"])]
    long = ozone_fit(months, level, z["lat"], o3, ix, qbo, primary=np.zeros(level.size, bool), out=(PINATUBO, CHICHON))
    out["from_1970"] = dict(months=long["months"], tropics=long["tropics"])
    return out


def ozone_fit(months, level, lat, o3, ix, qbo, primary, out=(PINATUBO,)) -> dict:
    """The solar regression of test A on an ozone record [month, level, lat]; `primary` marks the Holm family's levels,
    `out` the spans left out."""
    from quantmet.stats import fdr_adjust, prais_winsten, segment_starts

    clim = np.stack([np.nanmean(o3[months.month == m], 0) for m in range(1, 13)])
    pct = (o3 - clim[months.month - 1]) / np.nanmean(clim, 0) * 100
    for a, b in out:
        pct[(months >= a) & (months <= b)] = np.nan
    t = (months.year + (months.month - 0.5) / 12 - 1984).to_numpy(float)
    X = np.column_stack(
        [
            np.ones(len(months)),
            ix["f107"].reindex(months).to_numpy() / 100,
            qbo.reindex(months).to_numpy(),
            ix["oni"].reindex(months - 2).to_numpy(),
            t,
            np.maximum(0, t - 13),  # hinge at 1997-01
        ]
    )
    okx = np.isfinite(X).all(1)
    strat = (level <= 100) & (level >= 1)

    def fit(y):
        keep = np.isfinite(y) & okx
        if keep.sum() < 0.6 * len(y):
            return np.nan, np.nan, np.nan, np.nan
        r = prais_winsten(y[keep], X[keep], start=segment_starts(keep))
        return r.beta[1], r.se[1], float(tdist_p(r.beta[1], r.se[1], r.dof)), float(r.rho[0])

    cells = np.full((4, level.size, lat.size), np.nan)
    for k in np.flatnonzero(strat):
        for j in range(lat.size):
            cells[:, k, j] = fit(pct[:, k, j])
    q = np.full(cells[2].shape, np.nan)
    q[strat] = fdr_adjust(cells[2][strat])
    trop = np.abs(lat) <= 20
    w = np.cos(np.deg2rad(lat[trop]))
    prof = []
    for k in np.flatnonzero(strat):
        x = pct[:, k][:, trop]
        ok = np.isfinite(x)
        ym = np.where(ok.sum(1) >= 0.75 * trop.sum(), np.nansum(x * w, 1) / (ok * w).sum(1), np.nan)
        b, s, p, rho = fit(ym)
        prof.append(dict(level=float(level[k]), beta=b, se=s, p=p, rho=rho, primary=bool(primary[k])))
    prim = [r for r in prof if r["primary"] and np.isfinite(r["p"])]
    for r, h in zip(prim, holm([r["p"] for r in prim])):
        r["p_holm"] = float(h)
    return dict(
        unit="% of the cell's mean per 100 sfu of F10.7",
        months=f"{months[0]}..{months[-1]}",
        level=level.tolist(),
        lat=lat.tolist(),
        beta=cells[0].tolist(),
        se=cells[1].tolist(),
        p=cells[2].tolist(),
        q=q.tolist(),
        rho=cells[3].tolist(),
        tropics=prof,
        f107_range_sfu=[float(ix["f107"].reindex(months).min()), float(ix["f107"].reindex(months).max())],
    )


# ── test B: particles and polar ozone ───────────────────────────────────────
# months counted from January of the winter's first year (13 = the next January); Ap over (first month, n months)
POLAR = {
    "south": dict(ap=(5, 3), months=range(6, 12), primary=(7, 8, 9)),
    "north": dict(ap=(11, 3), months=range(12, 18), primary=(14, 15, 16)),
}
LAYER = (1.0, 3.2)


def period(year: int, month: int) -> pd.Period:
    """The month `month` counted from January of `year` (13 = the next January)."""
    return pd.Period(year=year + (month - 1) // 12, month=(month - 1) % 12 + 1, freq="M")


def winter_mean(s: pd.Series, year: int, start: int, n: int) -> float:
    """Mean of n months from month `start` of `year` (see period); NaN if any is missing."""
    x = s.reindex(pd.period_range(period(year, start), periods=n, freq="M"))
    return float(x.mean()) if x.notna().all() else np.nan


def month_pct(S: pd.DataFrame, years, m: int) -> np.ndarray:
    """[year, level] anomaly of month m of each winter from its mean over the years, in % of that mean."""
    Y = S.reindex([period(y, m) for y in years]).to_numpy()
    return (Y / np.nanmean(Y, 0) - 1) * 100


def fit_b(y, ap, f, years, extra=None):
    """OLS of y on standardised Ap and F10.7 and a linear trend (and `extra`, standardised, if given): (Ap's beta, se,
    p, n, residual lag-1 r, r(y, Ap))."""
    ok = np.isfinite(y) & np.isfinite(ap) & np.isfinite(f)
    if extra is not None:
        ok &= np.isfinite(extra)
    if ok.sum() < 15:
        return (np.nan,) * 6
    yr = np.asarray(years, float)[ok]
    X = np.column_stack([np.ones(ok.sum()), zs(ap[ok]), zs(f[ok]), yr - yr.mean()])
    if extra is not None:
        X = np.column_stack([X, zs(extra[ok])])
    beta, se, _, p = ols(X, y[ok][:, None])
    res = y[ok] - X @ beta[:, 0]
    rho = float(np.corrcoef(res[1:], res[:-1])[0, 1])
    return (
        float(beta[1, 0]),
        float(se[1, 0]),
        float(p[1, 0]),
        int(ok.sum()),
        rho,
        float(np.corrcoef(y[ok], ap[ok])[0, 1]),
    )


def zs(v) -> np.ndarray:
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def with_trend(sub: pd.DataFrame, Y: np.ndarray) -> dict:
    """M1 with a linear trend in the year added: the coefficients of F10.7 and Ap (per standard deviation) and of the
    trend (per decade) for each column of Y, with their OLS standard errors and p. A sensitivity check, not a test."""
    t = np.asarray(sub.index, float)
    X = np.column_stack(
        [np.ones(len(sub)), zs(sub.qbo30), zs(sub.qbo50), zs(sub.oni), zs(sub.f107), zs(sub.ap), (t - t.mean()) / 10]
    )
    b, se, _, pt = ols(X, np.asarray(Y, float).reshape(len(sub), -1))
    return {
        name: dict(beta=b[k].tolist(), se=se[k].tolist(), p_t=pt[k].tolist())
        for name, k in (("f107", 4), ("ap", 5), ("trend", 6))
    }


def left_out(y, ap, f, years) -> dict:
    """Ap's coefficient with each winter left out in turn: its range, and the largest p with the winter that gives it."""
    idx = np.flatnonzero(np.isfinite(y) & np.isfinite(ap) & np.isfinite(f))
    fits = []
    for i in idx:
        keep = np.ones(len(y), bool)
        keep[i] = False
        b, _, p, *_ = fit_b(y[keep], ap[keep], f[keep], np.asarray(years)[keep])
        fits.append((b, p, int(years[i])))
    fits = [x for x in fits if np.isfinite(x[0])]
    if not fits:
        return {}
    worst = max(fits, key=lambda x: x[1])
    return dict(beta_min=min(x[0] for x in fits), beta_max=max(x[0] for x in fits), p_max=worst[1], p_max_year=worst[2])


def test_b(d: Path, ix: pd.DataFrame) -> dict:
    months, level, _, grids = swoosh(d)
    eq = next((v for v in grids if v.endswith("o3qeq")), None)
    o3, _, glat = grids[eq or "combinedo3q"]
    cap = (65, 90) if eq else (67.5, 82.5)
    grid = "equivalent latitude 65-90" if eq else "geographic bins centred 67.5-82.5"
    return polar_fit(months, level, glat, o3, ix, cap, grid, eq or "combinedo3q")


def test_b2(d: Path, ix: pd.DataFrame, wind: pd.Series | None = None) -> dict:
    """Test B on Aura MLS's own monthly zonal means: geographic 4° bins centred 68-80. `wind`: the January-February
    u at 60N, 10 hPa of each winter (December's year), the north's sensitivity covariate."""
    parts = [np.load(f) for f in sorted(d.glob("mls_o3_????.npz"))]
    months = _months(np.concatenate([p["ym"] for p in parts]))
    full = pd.period_range(months[0], months[-1], freq="M")
    o3 = np.full((len(full), *parts[0]["o3"].shape[1:]), np.nan)
    o3[full.get_indexer(months)] = np.concatenate([p["o3"] for p in parts])
    return polar_fit(
        full, parts[0]["level"], parts[0]["lat"], o3, ix, (66, 82), "geographic 66-82", "ML3MBO3 O3 PressureZM", wind
    )


def polar_fit(months, level, glat, o3, ix, cap, grid_name: str, variable: str, wind: pd.Series | None = None) -> dict:
    """Test B on an ozone record [month, level, lat]: the cap between the latitudes `cap` of each hemisphere. With
    `wind` (by winter) the north's primary fits are repeated with it as a covariate."""
    from quantmet.stats import fdr_adjust

    layer = (level >= LAYER[0] * 0.999) & (level <= LAYER[1])
    out = dict(
        grid=grid_name,
        variable=variable,
        layer_hpa=[float(level[layer].min()), float(level[layer].max())],
        unit="% of the month's mean per standard deviation of the winter-mean Ap",
    )
    for hemi, cfg in POLAR.items():
        lat = glat if hemi == "north" else -glat
        band = (lat >= cap[0]) & (lat <= cap[1])
        w = np.cos(np.deg2rad(glat[band]))
        x = o3[:, :, band]
        ok = np.isfinite(x)
        series = np.where(ok.sum(2) >= max(1, band.sum() // 2), np.nansum(x * w, 2) / (ok * w).sum(2), np.nan)
        series[months < pd.Period("2004-08", "M")] = np.nan  # Aura MLS: the polar night is seen from here on
        S = pd.DataFrame(series, index=months, columns=level)
        years = list(range(2004, months[-1].year + 1))
        ap = np.array([winter_mean(ix["ap"], y, *cfg["ap"]) for y in years])
        f = np.array([winter_mean(ix["f107"], y, *cfg["ap"]) for y in years])
        grid = np.full((3, len(cfg["months"]), level.size), np.nan)
        prim, series_out = [], {}
        for i, m in enumerate(cfg["months"]):
            Y = month_pct(S, years, m)
            for k in range(level.size):
                grid[:, i, k] = fit_b(Y[:, k], ap, f, years)[:3]
            if m in cfg["primary"]:
                yl = np.nanmean(Y[:, layer], 1)
                b, s, p, n, rho, r = fit_b(yl, ap, f, years)
                name = calendar.month_abbr[period(2000, m).month]
                row = dict(
                    month=name, beta=b, se=s, p=p, n=n, rho_resid=rho, r_ap=r, left_out=left_out(yl, ap, f, years)
                )
                if hemi == "north" and wind is not None:
                    u = wind.reindex(years).to_numpy(float)
                    bw, sw, pw, nw, *_ = fit_b(yl, ap, f, years, u)
                    row["with_wind"] = dict(beta=bw, se=sw, p=pw, n=nw)
                prim.append(row)
                series_out[name] = yl.tolist()
        for r, h in zip(prim, holm([r["p"] for r in prim])):
            r["p_holm"] = float(h)
        okp = np.isfinite(ap) & np.isfinite(f)
        out[hemi] = dict(
            ap_window=[calendar.month_abbr[period(2000, cfg["ap"][0] + k).month] for k in range(cfg["ap"][1])],
            years=years,
            ap=ap.tolist(),
            f107=f.tolist(),
            corr_ap_f107=float(np.corrcoef(ap[okp], f[okp])[0, 1]),
            months=[calendar.month_abbr[period(2000, m).month] for m in cfg["months"]],
            level=level.tolist(),
            beta=grid[0].tolist(),
            se=grid[1].tolist(),
            p=grid[2].tolist(),
            q=fdr_adjust(grid[2]).tolist(),
            primary=prim,
            layer_series=series_out,
        )
    return out


# ── test C: the polar vortex ────────────────────────────────────────────────
TARGETS = ("Dec", "Jan", "Feb", "DJF")
TERMS = ("f107", "ap", "f107 x qbo30")
GRID_MONTHS = (11, 12, 13, 14, 15)  # November to March


def days_mean(s: pd.Series, year: int, months) -> float:
    per = [period(year, m) for m in months]
    w = np.array([p.days_in_month for p in per], float)
    return float(s.reindex(per).to_numpy() @ w / w.sum())


def winters(ix: pd.DataFrame, w: Winds) -> pd.DataFrame:
    """One row per winter (December's year): predictors and the u at 60N, 10 hPa targets."""
    u10 = w.at(10, 60)
    q30, q50 = w.band(30, -5, 5), w.band(50, -5, 5)
    rows = [
        dict(
            year=y,
            qbo30=winter_mean(q30, y, 10, 2),
            qbo50=winter_mean(q50, y, 10, 2),
            oni=float(ix["oni"].get(period(y, 13), np.nan)),
            f107=winter_mean(ix["f107"], y, 11, 3),
            ap=winter_mean(ix["ap"], y, 10, 3),
            Dec=days_mean(u10, y, (12,)),
            Jan=days_mean(u10, y, (13,)),
            Feb=days_mean(u10, y, (14,)),
            DJF=days_mean(u10, y, (12, 13, 14)),
            JF=days_mean(u10, y, (13, 14)),
            qbo50_jf=winter_mean(q50, y, 13, 2),
        )
        for y in range(ERA5_SPANS[0][0], LAST_WINTER + 1)
    ]
    W = pd.DataFrame(rows).set_index("year")
    if W.isna().any().any():
        raise SystemExit(f"winter table has gaps:\n{W[W.isna().any(axis=1)]}")
    return W


def surrogate_span(ix: pd.DataFrame) -> tuple[pd.PeriodIndex, list[str]]:
    """The longest unbroken run of months from 1948-01 to SERIES_END with both F10.7 and Ap that ends at the last such
    month, and the months before its end that lack one; it must open by the first winter's Ap window."""
    full = pd.period_range("1948-01", f"{SERIES_END[0]}-{SERIES_END[1]:02d}", freq="M")
    ok = ix[["f107", "ap"]].reindex(full).notna().all(axis=1).to_numpy()
    if not ok.any():
        raise SystemExit("F10.7 and Ap have no month in common")
    end = int(np.flatnonzero(ok)[-1])
    start = end - int(np.argmin(ok[end::-1])) + 1 if not ok[: end + 1].all() else 0
    gaps = [str(m) for m in full[: end + 1][~ok[: end + 1]]]
    if full[start] > period(ERA5_SPANS[0][0], 10):
        raise SystemExit(f"F10.7 or Ap lacks months the winters need: {', '.join(gaps)}")
    return full[start : end + 1], gaps


def surrogates(ix: pd.DataFrame) -> tuple[pd.PeriodIndex, np.ndarray]:
    """[N, month, 2] phase-randomised monthly F10.7 and Ap (one set of phases for both) over surrogate_span."""
    span, _ = surrogate_span(ix)
    X = ix[["f107", "ap"]].reindex(span).to_numpy()
    F = np.fft.rfft(X - X.mean(0), axis=0)
    ph = RNG.uniform(0, 2 * np.pi, (SURROGATES, F.shape[0], 1))
    ph[:, 0] = 0
    if len(span) % 2 == 0:
        ph[:, -1] = 0
    return span, np.fft.irfft(F[None] * np.exp(1j * ph), n=len(span), axis=1) + X.mean(0)


def window_means(span: pd.PeriodIndex, S: np.ndarray, years, col: int, start: int, n: int) -> np.ndarray:
    pos = {p: i for i, p in enumerate(span)}
    idx = np.array([[pos[period(y, start + k)] for k in range(n)] for y in years])
    return S[:, idx, col].mean(-1)  # [N, year]


def r2(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    return beta, 1 - ((Y - X @ beta) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)


def vortex_fits(W: pd.DataFrame, Y: np.ndarray, fs: np.ndarray, aps: np.ndarray) -> dict:
    """M0-M2 on the winters of W (targets Y [winter, m]); surrogate nulls from fs, aps [N, winter]."""
    base = np.column_stack([np.ones(len(W)), zs(W.qbo30), zs(W.qbo50), zs(W.oni)])
    zf, za, zq = zs(W.f107), zs(W.ap), zs(W.qbo30)
    X1 = np.column_stack([base, zf, za])
    X2 = np.column_stack([X1, zf * zq])
    b0, se0, r20, p0 = ols(base, Y)
    b1, se1, r21, p1 = ols(X1, Y)
    b2, se2, r22, p2 = ols(X2, Y)
    obs = np.stack([b1[4], b1[5], b2[6]])  # [term, m]
    null = np.empty((SURROGATES, 3, Y.shape[1]))
    dr = np.empty((SURROGATES, 2, Y.shape[1]))
    for i in range(SURROGATES):
        zfi, zai = zs(fs[i]), zs(aps[i])
        c1, s1 = r2(np.column_stack([base, zfi, zai]), Y)
        c2, s2 = r2(np.column_stack([base, zfi, zai, zfi * zq]), Y)
        null[i] = (c1[4], c1[5], c2[6])
        dr[i] = (s1 - r20, s2 - r20)
    p_sur = (1 + (np.abs(null) >= np.abs(obs)).sum(0)) / (1 + SURROGATES)
    d_obs = np.stack([r21 - r20, r22 - r20])
    p_dr = (1 + (dr >= d_obs).sum(0)) / (1 + SURROGATES)
    se = np.stack([se1[4], se1[5], se2[6]])
    p_t = np.stack([p1[4], p1[5], p2[6]])
    return dict(
        n=len(W),
        beta=obs,
        se=se,
        p_t=p_t,
        p_sur=p_sur,
        sd_sur=null.std(0),
        r2=np.stack([r20, r21, r22]),
        dr2=d_obs,
        p_dr2=p_dr,
        m0=dict(beta=b0[1:], se=se0[1:], p=p0[1:]),
    )


POWER_SIZES = np.arange(1.5, 8.01, 0.25)  # the planted coefficients, in OLS standard errors of the real fit
POWER_REPLICATES = 2000


def power(W: pd.DataFrame, Y: np.ndarray, fs: np.ndarray, aps: np.ndarray, family: int) -> dict:
    """The F10.7 coefficient (M1, per standard deviation) that the surrogate test finds four times in five in each
    column of Y, at the 5 % level and at Holm's first step of `family` tests. Synthetic targets: M0's fit to the real
    one, a planted coefficient and white noise with M1's residual spread, each tested against the null of fs, aps
    [N, winter] exactly as vortex_fits tests the real one."""
    rng = np.random.default_rng(20261229)  # its own stream, so the tests' surrogates stay as they were
    base = np.column_stack([np.ones(len(W)), zs(W.qbo30), zs(W.qbo50), zs(W.oni)])
    zf = zs(W.f107)
    X1 = np.column_stack([base, zf, zs(W.ap)])
    # a coefficient is one row of its design's pseudo-inverse times the target: a row per surrogate, and the real one
    null = np.stack([np.linalg.pinv(np.column_stack([base, zs(f), zs(a)]))[4] for f, a in zip(fs, aps)])
    real = np.linalg.pinv(X1)[4]
    b1, se1, *_ = ols(X1, Y)
    fit0 = base @ np.linalg.lstsq(base, Y, rcond=None)[0]
    sd = np.sqrt(((Y - X1 @ b1) ** 2).sum(0) / (len(W) - X1.shape[1]))
    levels = (ALPHA, ALPHA / family)
    found = []
    for m in range(Y.shape[1]):
        sizes = POWER_SIZES * se1[4, m]
        share = np.empty((len(sizes), len(levels)))
        for i, b in enumerate(sizes):
            T = fit0[:, [m]] + b * zf[:, None] + rng.normal(0, sd[m], (len(W), POWER_REPLICATES))
            p = (1 + (np.abs(null @ T) >= np.abs(real @ T)).sum(0)) / (1 + len(null))
            share[i] = [(p < a).mean() for a in levels]
        row = []
        for k in range(len(levels)):
            i = int(np.argmax(share[:, k] >= 0.8))
            if i == 0:
                raise SystemExit(f"power: four in five is outside the planted sizes ({share[:, k].round(2).tolist()})")
            row.append(float(np.interp(0.8, share[i - 1 : i + 1, k], sizes[i - 1 : i + 1])))
        found.append(row)
    return dict(levels=list(levels), replicates=POWER_REPLICATES, found_4_in_5=found)


def left_out_m1(W: pd.DataFrame, Y: np.ndarray, fs: np.ndarray, aps: np.ndarray) -> dict:
    """F10.7's coefficient (M1) in each column of Y with one winter left out in turn, per 100 sfu: its range, and the
    largest surrogate p with the winter that gives it and the coefficient without that winter."""
    beta, p = np.empty((len(W), Y.shape[1])), np.empty((len(W), Y.shape[1]))
    for i in range(len(W)):
        keep = np.arange(len(W)) != i
        r = vortex_fits(W[keep], Y[keep], fs[:, keep], aps[:, keep])
        beta[i], p[i] = r["beta"][0] * 100 / W.f107[keep].std(ddof=0), r["p_sur"][0]
    worst, cols = p.argmax(0), np.arange(Y.shape[1])
    return dict(
        unit="per 100 sfu",
        beta_min=beta.min(0).tolist(),
        beta_max=beta.max(0).tolist(),
        p_max=p[worst, cols].tolist(),
        p_max_year=[int(W.index[i]) for i in worst],
        beta_at_p_max=beta[worst, cols].tolist(),
    )


def test_c(ix: pd.DataFrame, w: Winds) -> dict:
    from quantmet.stats import fdr_adjust

    W = winters(ix, w)
    span, S = surrogates(ix)
    sets = {
        "primary": [y for y in W.index if y not in VOLCANIC],
        "satellite_era": [y for y in W.index if y >= 1979 and y not in VOLCANIC],
        "all_winters": list(W.index),
    }
    out = dict(targets=list(TARGETS), terms=list(TERMS), unit="m/s per standard deviation of the predictor")
    out["surrogate_span"] = f"{span[0]} to {span[-1]}"
    out["surrogate_gaps"] = surrogate_span(ix)[1]
    for name, yrs in sets.items():
        sub = W.loc[yrs]
        Y = sub[list(TARGETS)].to_numpy()
        fs, aps = window_means(span, S, yrs, 0, 11, 3), window_means(span, S, yrs, 1, 10, 3)
        r = vortex_fits(sub, Y, fs, aps)
        res = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if k != "m0"}
        res["m0"] = {k: v.tolist() for k, v in r["m0"].items()}
        res["m0_terms"] = ["qbo30", "qbo50", "oni"]
        res["winters"] = [f"{y}/{(y + 1) % 100:02d}" for y in yrs]
        if name == "primary":
            res["p_holm"] = holm(r["p_sur"].ravel()).reshape(r["p_sur"].shape).tolist()
            res["with_trend"] = with_trend(sub, Y)
            res["power"] = power(sub, Y, fs, aps, r["p_sur"].size)
        out[name] = res
    yrs = sets["satellite_era"]
    sub = W.loc[yrs]
    cols = [(lev, m) for lev in ERA5_LEVELS for m in GRID_MONTHS]
    Y = np.column_stack([[days_mean(w.at(lev, 60), y, (m,)) for y in yrs] for lev, m in cols])
    g = vortex_fits(sub, Y, window_means(span, S, yrs, 0, 11, 3), window_means(span, S, yrs, 1, 10, 3))
    shape = (len(ERA5_LEVELS), len(GRID_MONTHS))
    out["grid"] = dict(
        level=list(ERA5_LEVELS),
        months=[calendar.month_abbr[period(2000, m).month] for m in GRID_MONTHS],
        beta=g["beta"][0].reshape(shape).tolist(),
        p_sur=g["p_sur"][0].reshape(shape).tolist(),
        q=fdr_adjust(g["p_sur"][0]).reshape(shape).tolist(),
        winters=f"{yrs[0]}/{(yrs[0] + 1) % 100:02d}-{yrs[-1]}/{(yrs[-1] + 1) % 100:02d}, eruption winters out",
    )
    P = W.loc[sets["primary"]]
    split = {}
    for phase, sel in (("west", P.qbo30 > 0), ("east", P.qbo30 <= 0)):
        q = P[sel]
        split[phase] = dict(
            n=len(q),
            r=float(np.corrcoef(q.f107, q.JF)[0, 1]),
            f107=q.f107.tolist(),
            u=q.JF.tolist(),
            years=q.index.tolist(),
        )
    out["labitzke"] = split
    out["labitzke_jf50"] = {  # sorted as Labitzke and van Loon sort: the 50 hPa wind of January-February
        phase: dict(years=q.index.tolist(), f107=q.f107.tolist(), u=q.JF.tolist(), feb=q.Feb.tolist())
        for phase, q in (("west", P[P.qbo50_jf > 0]), ("east", P[P.qbo50_jf <= 0]))
    }
    out["winter_table"] = W.reset_index().to_dict("list")
    return out


# ── test D: the polar-cap temperature (exploratory) ─────────────────────────
D_LAYERS = {"upper (1-5 hPa)": (1, 3, 5), "lower (30-100 hPa)": (30, 50, 70, 100)}
D_SPANS = {"Dec-Jan": (12, 13), "Feb-Mar": (14, 15)}


def test_d(ix: pd.DataFrame, w: Winds) -> dict:
    from quantmet.stats import fdr_adjust

    W = winters(ix, w)
    T = w.cap_t
    yrs = [y for y in W.index if y >= JOIN and y not in VOLCANIC and pd.notna(T[10].get(period(y, 15), np.nan))]
    sub = W.loc[yrs]
    span, S = surrogates(ix)
    fs, aps = window_means(span, S, yrs, 0, 11, 3), window_means(span, S, yrs, 1, 10, 3)
    names = [f"{layer}, {when}" for layer in D_LAYERS for when in D_SPANS]
    Y = np.column_stack(
        [
            [days_mean(T[list(levs)].mean(axis=1), y, months) for y in yrs]
            for levs in D_LAYERS.values()
            for months in D_SPANS.values()
        ]
    )
    r = vortex_fits(sub, Y, fs, aps)
    cols = [(lev, m) for lev in ERA5_LEVELS for m in GRID_MONTHS]
    g = vortex_fits(sub, np.column_stack([[days_mean(T[lev], y, (m,)) for y in yrs] for lev, m in cols]), fs, aps)
    shape = (len(ERA5_LEVELS), len(GRID_MONTHS))
    grid = {
        name: dict(
            beta=g["beta"][k].reshape(shape).tolist(),
            p_sur=g["p_sur"][k].reshape(shape).tolist(),
            q=fdr_adjust(g["p_sur"][k]).reshape(shape).tolist(),
        )
        for k, name in ((1, "ap"), (0, "f107"))
    }
    return dict(
        unit="K per standard deviation of the predictor",
        winters=f"{yrs[0]}/{(yrs[0] + 1) % 100:02d}-{yrs[-1]}/{(yrs[-1] + 1) % 100:02d}, eruption winters out",
        n=len(yrs),
        targets=names,
        ap=dict(
            beta=r["beta"][1].tolist(),
            se=r["se"][1].tolist(),
            p_t=r["p_t"][1].tolist(),
            p_sur=r["p_sur"][1].tolist(),
            sd_sur=r["sd_sur"][1].tolist(),
            p_holm=holm(r["p_sur"][1]).tolist(),
        ),
        f107=dict(
            beta=r["beta"][0].tolist(),
            se=r["se"][0].tolist(),
            p_sur=r["p_sur"][0].tolist(),
            sd_sur=r["sd_sur"][0].tolist(),
        ),
        with_trend=with_trend(sub, Y),
        sd=Y.std(0).tolist(),
        level=list(ERA5_LEVELS),
        months=[calendar.month_abbr[period(2000, m).month] for m in GRID_MONTHS],
        grid=grid,
    )


# ── tests E, F, G: what a review named as missing (exploratory) ──────────────
F_LEVELS, F_LATS, F_MONTHS = (1, 3), (30, 40), (11, 12)  # the subtropical stratopause jet of early winter
F_GRID_MONTHS = (11, 12, 13, 14)
G_TARGETS = {"Jul-Aug": (7, 8), "Sep-Oct": (9, 10)}


def _terms(r: dict, k: int) -> dict:
    return {key: r[key][k].tolist() for key in ("beta", "se", "p_t", "p_sur", "sd_sur")}


def test_e(ix: pd.DataFrame, w: Winds) -> dict:
    """The number of major sudden warmings a winter against C's predictors."""
    count = {r["y"]: r["n_ssw"] for r in json.loads(SSW_CATALOGUE.read_text())["winters"]}
    W = winters(ix, w)
    yrs = [y for y in W.index if y in count and y not in VOLCANIC]
    sub = W.loc[yrs]
    span, S = surrogates(ix)
    n = np.array([count[y] for y in yrs], float)
    r = vortex_fits(sub, n[:, None], window_means(span, S, yrs, 0, 11, 3), window_means(span, S, yrs, 1, 10, 3))
    active, west = (sub.f107 > sub.f107.median()).to_numpy(), (sub.qbo30 > 0).to_numpy()
    cells = [
        dict(sun=sun, qbo=qbo, winters=int(m.sum()), warmings=int(n[m].sum()), with_one=int((n[m] > 0).sum()))
        for sun, a in (("quiet", ~active), ("active", active))
        for qbo, q in (("west", west), ("east", ~west))
        for m in [a & q]
    ]
    return dict(
        unit="major warmings a winter per standard deviation of the predictor",
        winters=f"{yrs[0]}/{(yrs[0] + 1) % 100:02d}-{yrs[-1]}/{(yrs[-1] + 1) % 100:02d}, eruption winters out",
        n=len(yrs),
        warmings=int(n.sum()),
        mean=float(n.mean()),
        sd=float(n.std()),
        terms=list(TERMS),
        beta=r["beta"][:, 0].tolist(),
        se=r["se"][:, 0].tolist(),
        sd_sur=r["sd_sur"][:, 0].tolist(),
        p_sur=r["p_sur"][:, 0].tolist(),
        p_holm=holm(r["p_sur"][:, 0]).tolist(),
        with_trend=with_trend(sub, n),
        f107_median=float(sub.f107.median()),
        cells=cells,
        table=dict(year=yrs, n=n.tolist(), f107=sub.f107.tolist(), qbo30=sub.qbo30.tolist()),
    )


def test_f(ix: pd.DataFrame, w: Winds, e: Era5) -> dict:
    """The subtropical stratopause jet of early winter in ERA5 against C's predictors (M1)."""
    from quantmet.stats import fdr_adjust

    W = winters(ix, w)
    yrs = [y for y in W.index if y >= 1979 and y not in VOLCANIC]
    sub = W.loc[yrs]
    span, S = surrogates(ix)
    fs, aps = window_means(span, S, yrs, 0, 11, 3), window_means(span, S, yrs, 1, 10, 3)
    jet = e.box(F_LEVELS, *F_LATS)
    Y = np.column_stack([[days_mean(jet, y, (m,)) for y in yrs] for m in F_MONTHS])
    r = vortex_fits(sub, Y, fs, aps)
    lats = [float(v) for v in e.lat if v >= 0]
    cols = [(m, lev, la) for m in F_GRID_MONTHS for lev in e.level for la in lats]
    series = {(lev, la): e.at(lev, la) for lev in e.level for la in lats}
    Yg = np.column_stack([[days_mean(series[lev, la], y, (m,)) for y in yrs] for m, lev, la in cols])
    full = np.isfinite(Yg).all(1)  # the newest winter's January and February may not be held yet
    g = vortex_fits(sub[full], Yg[full], fs[:, full], aps[:, full])
    shape = (len(F_GRID_MONTHS), len(e.level), len(lats))
    names = [calendar.month_abbr[period(2000, m).month] for m in F_MONTHS]
    return dict(
        unit="m/s per standard deviation of the predictor",
        box=dict(levels=list(F_LEVELS), lat=list(F_LATS)),
        winters=f"{yrs[0]}/{(yrs[0] + 1) % 100:02d}-{yrs[-1]}/{(yrs[-1] + 1) % 100:02d}, eruption winters out",
        n=len(yrs),
        targets=names,
        f107=dict(_terms(r, 0), p_holm=holm(r["p_sur"][0]).tolist()),
        ap=_terms(r, 1),
        with_trend=with_trend(sub, Y),
        left_out=left_out_m1(sub, Y, fs, aps),
        sd=Y.std(0).tolist(),
        table=dict(year=yrs, f107=sub.f107.tolist(), **{nm: Y[:, i].tolist() for i, nm in enumerate(names)}),
        grid=dict(
            months=[calendar.month_abbr[period(2000, m).month] for m in F_GRID_MONTHS],
            level=list(e.level),
            lat=lats,
            n=int(full.sum()),
            beta=g["beta"][0].reshape(shape).tolist(),
            p_sur=g["p_sur"][0].reshape(shape).tolist(),
            q=fdr_adjust(g["p_sur"][0]).reshape(shape).tolist(),
        ),
    )


H_LEVELS, H_WARM, H_COLD = (1, 3, 5, 10), (20, 30), (50, 60)  # the layer under the jet, and the two latitude bands


def test_h(ix: pd.DataFrame, w: Winds, e: Era5T) -> dict:
    """The temperature contrast under the subtropical stratopause jet in ERA5 against C's predictors (M1)."""
    from quantmet.stats import fdr_adjust

    W = winters(ix, w)
    yrs = [y for y in W.index if y >= 1979 and y not in VOLCANIC]
    sub = W.loc[yrs]
    span, S = surrogates(ix)
    fs, aps = window_means(span, S, yrs, 0, 11, 3), window_means(span, S, yrs, 1, 10, 3)
    contrast = e.layer(H_LEVELS, *H_WARM) - e.layer(H_LEVELS, *H_COLD)
    Y = np.column_stack([[days_mean(contrast, y, (m,)) for y in yrs] for m in F_MONTHS])
    r = vortex_fits(sub, Y, fs, aps)
    lats = [float(v) for v in e.lat if v >= 0]
    cols = [(m, lev, la) for m in F_GRID_MONTHS for lev in e.level for la in lats]
    series = {(lev, la): e.at(lev, la) for lev in e.level for la in lats}
    Yg = np.column_stack([[days_mean(series[lev, la], y, (m,)) for y in yrs] for m, lev, la in cols])
    full = np.isfinite(Yg).all(1)  # the newest winter's January and February may not be held yet
    g = vortex_fits(sub[full], Yg[full], fs[:, full], aps[:, full])
    shape = (len(F_GRID_MONTHS), len(e.level), len(lats))
    names = [calendar.month_abbr[period(2000, m).month] for m in F_MONTHS]
    return dict(
        unit="K per standard deviation of the predictor",
        box=dict(levels=list(H_LEVELS), warm=list(H_WARM), cold=list(H_COLD)),
        winters=f"{yrs[0]}/{(yrs[0] + 1) % 100:02d}-{yrs[-1]}/{(yrs[-1] + 1) % 100:02d}, eruption winters out",
        n=len(yrs),
        targets=names,
        f107=dict(_terms(r, 0), p_holm=holm(r["p_sur"][0]).tolist()),
        ap=_terms(r, 1),
        with_trend=with_trend(sub, Y),
        left_out=left_out_m1(sub, Y, fs, aps),
        mean=Y.mean(0).tolist(),
        sd=Y.std(0).tolist(),
        table=dict(year=yrs, f107=sub.f107.tolist(), **{nm: Y[:, i].tolist() for i, nm in enumerate(names)}),
        grid=dict(
            months=[calendar.month_abbr[period(2000, m).month] for m in F_GRID_MONTHS],
            level=list(e.level),
            lat=lats,
            n=int(full.sum()),
            beta=g["beta"][0].reshape(shape).tolist(),
            p_sur=g["p_sur"][0].reshape(shape).tolist(),
            q=fdr_adjust(g["p_sur"][0]).reshape(shape).tolist(),
        ),
    )


def southern_years() -> list[int]:
    return [y for y in range(1979, ERA5_LATE[-1][1] + 1) if y not in VOLCANIC]


def southern(ix: pd.DataFrame, w: Winds, yrs: list[int]) -> pd.DataFrame:
    """One row per southern winter: the QBO of May-June, the ONI of July, F10.7 of June-August, Ap of May-July."""
    q30, q50 = w.band(30, -5, 5), w.band(50, -5, 5)
    return pd.DataFrame(
        [
            dict(
                year=y,
                qbo30=winter_mean(q30, y, 5, 2),
                qbo50=winter_mean(q50, y, 5, 2),
                oni=float(ix["oni"].get(period(y, 7), np.nan)),
                f107=winter_mean(ix["f107"], y, 6, 3),
                ap=winter_mean(ix["ap"], y, 5, 3),
            )
            for y in yrs
        ]
    ).set_index("year")


def southern_windows(span: pd.PeriodIndex, S: np.ndarray, yrs: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The surrogates' F10.7 and Ap over the same months as `southern`."""
    return window_means(span, S, yrs, 0, 6, 3), window_means(span, S, yrs, 1, 5, 3)


def test_g(ix: pd.DataFrame, w: Winds, e: Era5) -> dict:
    """The southern vortex (ERA5's u at 60S, 10 hPa) against the QBO, ENSO, F10.7 and Ap of the southern winter."""
    u = e.at(10, -60)
    yrs = southern_years()
    W = southern(ix, w, yrs).assign(
        **{name: [days_mean(u, y, months) for y in yrs] for name, months in G_TARGETS.items()}
    )
    if W.isna().any().any():
        raise SystemExit(f"the southern table has gaps:\n{W[W.isna().any(axis=1)]}")
    span, S = surrogates(ix)
    Y = W[list(G_TARGETS)].to_numpy()
    r = vortex_fits(W, Y, *southern_windows(span, S, yrs))
    res = {k: v.tolist() for k, v in r.items() if isinstance(v, np.ndarray)}
    return dict(
        unit="m/s per standard deviation of the predictor",
        years=f"{yrs[0]}-{yrs[-1]}, the two years after El Chichón and after Pinatubo out",
        n=len(yrs),
        targets=list(G_TARGETS),
        terms=list(TERMS),
        **res,
        p_holm=holm(r["p_sur"].ravel()).reshape(r["p_sur"].shape).tolist(),
        m0={k: v.tolist() for k, v in r["m0"].items()},
        with_trend=with_trend(W, Y),
        sd=Y.std(0).tolist(),
        table=W.reset_index().to_dict("list"),
    )


def fig_d(D: dict, dest: Path) -> None:
    plt, house = _plt()
    lev = np.array(D["level"], float)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    lim = _lim(np.array([D["grid"][k]["beta"] for k in ("ap", "f107")], float), 6)
    for ax, key, name in zip(axes, ("ap", "f107"), ("geomagnetic activity (Ap)", "the solar cycle (F10.7)")):
        G = D["grid"][key]
        x = np.arange(len(D["months"]))
        pc = ax.pcolormesh(x, lev, np.array(G["beta"], float), cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        house.stipple(ax, x, lev, np.array(G["q"], float) < FDR)
        ax.set_xticks(x, D["months"])
        _logp(ax)
        ax.set_title(name, loc="left")
    fig.colorbar(pc, ax=axes, pad=0.015, label="K per standard deviation")
    fig.suptitle(
        f"Polar-cap temperature (65–90N) per standard deviation of each, {D['winters']} (dots: FDR 5 %)",
        x=0.01,
        ha="left",
        fontweight="semibold",
    )
    house.source(
        fig,
        "MERRA-2 (NASA GMAO); Ap and F10.7 from GFZ; with the QBO at 30 and 50 hPa and ENSO; exploratory: added after the other tests",
    )
    house.clear(fig, 110)
    fig.savefig(dest, dpi=110)
    plt.close(fig)


# ── figures and report ──────────────────────────────────────────────────────
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt

    house.apply()
    return plt, house


def _logp(ax, top: float = 1, bottom: float = 100) -> None:
    from matplotlib.ticker import FixedLocator, NullLocator

    ax.set_yscale("log")
    ax.set_ylim(bottom, top)
    ticks = [p for p in (100, 50, 30, 20, 10, 5, 3, 2, 1) if top <= p <= bottom]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{p:g}" for p in ticks])
    ax.set_ylabel("hPa")


def _lim(a, cap: float) -> float:
    v = np.nanmax(np.abs(a)) if np.isfinite(a).any() else 1.0
    return float(min(cap, np.ceil(v * 2) / 2))


def fig_a(
    A: dict, dest: Path, record: str = "SWOOSH v2.74", credit: str = "SWOOSH v2.74 merged ozone (NOAA CSL)"
) -> None:
    plt, house = _plt()
    lat, lev = np.array(A["lat"]), np.array(A["level"])
    rows = (lev <= 100) & (lev >= 1)
    bottom = 100 if lev[rows].max() > 20 else 20  # a record that stops at 16 hPa
    B, q = np.array(A["beta"], float)[rows], np.array(A["q"], float)[rows]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw=dict(width_ratios=(1.7, 1)))
    lim = _lim(B, 8)
    pc = ax.pcolormesh(lat, lev[rows], B, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
    house.stipple(ax, lat, lev[rows], np.nan_to_num(q, nan=1) < FDR)
    _logp(ax, bottom=bottom)
    ax.set_xlabel("latitude")
    ax.set_title("ozone change per 100 sfu of F10.7 (%); dots: FDR 5 %", loc="left")
    fig.colorbar(pc, ax=ax, pad=0.015, label="% per 100 sfu")
    for r in A["tropics"]:
        sig = r.get("p_holm", 1) < ALPHA
        bx.errorbar(
            r["beta"],
            r["level"],
            xerr=1.96 * r["se"],
            fmt="o",
            color=house.ACCENT,
            mfc=house.ACCENT if sig else "white",
            ms=6,
            lw=1.2,
        )
    bx.axvline(0, color=house.MUTED, lw=0.8)
    _logp(bx, bottom=bottom)
    bx.set_xlabel("% per 100 sfu")
    bx.set_title("20S–20N, 95 % interval; filled: Holm p < 0.05", loc="left")
    fig.suptitle(
        f"Stratospheric ozone and the solar cycle, {record} {A['months']}", x=0.01, ha="left", fontweight="semibold"
    )
    house.source(
        fig,
        f"{credit}; F10.7 at 1 AU (GFZ, NRCan); QBO: two EOFs of MERRA-2 equatorial u 10–70 hPa; "
        "with ONI (2-month lag), a trend hinged at 1997 and AR(1) errors; June 1991 to December 1993 left out",
    )
    house.clear(fig, 110)
    fig.savefig(dest, dpi=110)
    plt.close(fig)


def fig_b(
    Bres: dict,
    dest: Path,
    record: str = "SWOOSH",
    credit: str = "SWOOSH v2.74 merged ozone from 2004-08 (Aura MLS era)",
) -> None:
    plt, house = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw=dict(width_ratios=(1, 1, 1.05)))
    maps = [np.array(Bres[h]["beta"], float) for h in ("south", "north")]
    lim = _lim(np.concatenate([m.ravel() for m in maps]), 20)
    for ax, hemi, M in zip(axs[:2], ("south", "north"), maps):
        h = Bres[hemi]
        lev, q = np.array(h["level"]), np.array(h["q"], float)
        rows = (lev <= 100) & (lev >= 1)
        x = np.arange(len(h["months"]))
        pc = ax.pcolormesh(x, lev[rows], M[:, rows].T, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        house.stipple(ax, x, lev[rows], np.nan_to_num(q[:, rows].T, nan=1) < FDR)
        ax.set_xticks(x, h["months"])
        _logp(ax)
        ax.set_title(f"{hemi}, Ap {h['ap_window'][0]}–{h['ap_window'][-1]}", loc="left")
    fig.colorbar(pc, ax=axs[:2], pad=0.015, label="% per standard deviation of Ap")
    s = Bres["south"]
    ax = axs[2]
    yl = np.array(s["layer_series"]["Aug"], float)
    ap = np.array(s["ap"], float)
    ok = np.isfinite(yl) & np.isfinite(ap)
    ax.scatter(ap[ok], yl[ok], s=30, color=house.ACCENT, zorder=3)
    for a, y, yr in zip(ap[ok], yl[ok], np.array(s["years"])[ok]):
        ax.annotate(str(yr), (a, y), xytext=(3, 2), textcoords="offset points", fontsize=7.5, color=house.MUTED)
    ax.axhline(0, color=house.MUTED, lw=0.8)
    ax.set_xlabel("May–July mean Ap (nT)")
    ax.set_ylabel("% anomaly")
    lo, hi = Bres["layer_hpa"]
    ax.set_title(f"south, August, {hi:g}–{lo:g} hPa layer", loc="left")
    fig.suptitle(
        f"Polar ozone and geomagnetic activity, {record} {Bres['grid']} (dots: FDR 5 %)",
        x=0.01,
        ha="left",
        fontweight="semibold",
    )
    house.source(
        fig,
        f"{credit}; Ap and F10.7 from GFZ; OLS with F10.7 and a linear trend",
    )
    house.clear(fig, 110)
    fig.savefig(dest, dpi=110)
    plt.close(fig)


def fig_c(C: dict, dest: Path) -> None:
    plt, house = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=(1.1, 0.9, 1)))
    ax = axs[0]
    P = C["primary"]
    beta, se, ph = (np.array(P[k], float) for k in ("beta", "se", "p_holm"))
    colours = (house.ACCENT, house.WARM, house.COOL)
    labels = ("F10.7", "Ap", "F10.7 × QBO30")
    x = np.arange(len(TARGETS))
    for k in range(3):
        for j in range(len(TARGETS)):
            ax.errorbar(
                x[j] + (k - 1) * 0.22,
                beta[k, j],
                yerr=1.96 * se[k, j],
                fmt="o",
                ms=6,
                lw=1.2,
                color=colours[k],
                mfc=colours[k] if ph[k, j] < ALPHA else "white",
                label=labels[k] if j == 0 else None,
            )
    ax.axhline(0, color=house.MUTED, lw=0.8)
    ax.set_xticks(x, TARGETS)
    ax.set_ylabel("m/s per standard deviation")
    ax.set_title(f"u 60N 10 hPa, {P['n']} winters; filled: Holm p < 0.05 (surrogates)", loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    g = C["grid"]
    ax = axs[1]
    M, q = np.array(g["beta"], float), np.array(g["q"], float)
    xm = np.arange(len(g["months"]))
    lim = _lim(M, 10)
    pc = ax.pcolormesh(xm, g["level"], M, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
    house.stipple(ax, xm, np.array(g["level"], float), np.nan_to_num(q, nan=1) < FDR)
    ax.set_xticks(xm, g["months"])
    _logp(ax)
    ax.set_title("F10.7 in u 60N, 1979/80 on; dots: FDR 5 %", loc="left")
    fig.colorbar(pc, ax=ax, pad=0.02, label="m/s per sd of F10.7")
    ax = axs[2]
    for phase, colour in (("west", house.ACCENT), ("east", house.WARM)):
        s = C["labitzke"][phase]
        f, u = np.array(s["f107"]), np.array(s["u"])
        ax.scatter(f, u, s=26, color=colour, label=f"QBO30 {phase}: r {s['r']:+.2f}, n {s['n']}", zorder=3)
        c = np.polyfit(f, u, 1)
        xx = np.array([f.min(), f.max()])
        ax.plot(xx, np.polyval(c, xx), color=colour, lw=1.3)
    ax.axhline(0, color=house.MUTED, lw=0.8)
    ax.set_xlabel("F10.7, November–January (sfu)")
    ax.set_ylabel("u 60N 10 hPa, January–February (m/s)")
    ax.set_title("Labitzke–van Loon split (QBO at 30 hPa, Oct–Nov)", loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(
        "The polar vortex, the solar cycle and geomagnetic activity beyond the QBO and ENSO, 1958/59–2025/26",
        x=0.01,
        ha="left",
        fontweight="semibold",
    )
    house.source(
        fig,
        "ERA5 monthly means (Copernicus) to 1979, MERRA-2 (NASA GMAO) from 1980; F10.7 and Ap from GFZ; ONI from CPC; "
        "eruption winters (Agung, El Chichón, Pinatubo) left out",
    )
    house.clear(fig, 110)
    fig.savefig(dest, dpi=110)
    plt.close(fig)


def clean(x):
    """JSON-safe: NaN -> None, numpy scalars -> Python."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def left_out_line(res: dict, unit: str) -> str:
    """One line of the report: F10.7's coefficient with a winter left out in turn."""
    lo = res["left_out"]
    return "  one winter left out, per 100 sfu: " + "  ".join(
        f"{t} {lo['beta_min'][j]:+.2f} to {lo['beta_max'][j]:+.2f} {unit}, largest sur p {lo['p_max'][j]:.3f} "
        f"without {lo['p_max_year'][j]} ({lo['beta_at_p_max'][j]:+.2f})"
        for j, t in enumerate(res["targets"])
    )


def report(res: dict) -> str:
    L = []
    c = res["join"]
    u, a, b = c["u60_10"], c["eq_30"], c["eq_50"]
    L += [
        f"ERA5 against MERRA-2 over the join, {c['span']} ({c['months']} months; MERRA-2 - ERA5, before the shift)",
        f"  u 60N 10 hPa: r {u['r']:.3f} (Nov-Mar {u['r_nov_mar']:.3f}), {u['mean_diff']:+.2f} m/s (sd {u['sd_diff']:.2f})",
        f"  equatorial u 30 hPa: r {a['r']:.3f}, {a['mean_diff']:+.2f} m/s; 50 hPa: r {b['r']:.3f}, {b['mean_diff']:+.2f} m/s",
        f"  MERRA-2 months with days missing: 40-90N {c['days_north']['months_short']} (fewest "
        f"{c['days_north']['fewest']}), 50S-37.5N {c['days_eq']['months_short']}",
        f"QBO EOFs: variance {res['qbo_eof_variance'][0]:.2f}, {res['qbo_eof_variance'][1]:.2f}",
        "",
        f"A  ozone per 100 sfu (% of mean), 20S-20N, SWOOSH {res['A']['months']}",
    ]
    for r in res["A"]["tropics"]:
        tag = f"Holm p {r['p_holm']:.3g}" if "p_holm" in r else ""
        L.append(
            f"  {r['level']:6.2f} hPa  {r['beta']:+6.2f} ± {1.96 * r['se']:.2f}  p {r['p']:.3g}  AR1 {r['rho']:.2f}  {tag}"
        )
    A2 = res["A2"]
    L += [
        "",
        f"A2 the same on SBUV MOD v8.7 layers, {A2['months']} (in brackets: from {A2['from_1970']['months'][:7]}, descriptive)",
    ]
    for r, (b, t), g in zip(A2["tropics"], A2["layers_hpa"], A2["from_1970"]["tropics"]):
        L.append(
            f"  {b:5.2f}-{t:5.2f} hPa  {r['beta']:+6.2f} ± {1.96 * r['se']:.2f}  p {r['p']:.3g}  AR1 {r['rho']:.2f}  "
            f"Holm p {r['p_holm']:.3g}  [{g['beta']:+.2f} ± {1.96 * g['se']:.2f}, p {g['p']:.3g}]"
        )
    for key, name in (("B", "B  polar ozone, SWOOSH"), ("B2", "B2 polar ozone, Aura MLS")):
        B = res[key]
        L += ["", f"{name} ({B['grid']}, {B['layer_hpa'][1]:g}-{B['layer_hpa'][0]:g} hPa layer), {B['unit']}"]
        for hemi in ("south", "north"):
            h = B[hemi]
            L.append(f"  {hemi}: Ap {'-'.join(h['ap_window'])}; corr(Ap, F10.7) {h['corr_ap_f107']:+.2f}")
            for r in h["primary"]:
                L.append(
                    f"    {r['month']}: {r['beta']:+6.2f} ± {1.96 * r['se']:.2f} %  p {r['p']:.3g}  Holm {r['p_holm']:.3g}  "
                    f"n {r['n']}  r(Ap) {r['r_ap']:+.2f}  resid AR1 {r['rho_resid']:+.2f}"
                )
                if lo := r.get("left_out"):
                    L.append(
                        f"         one winter out: {lo['beta_min']:+.2f} to {lo['beta_max']:+.2f}, largest p "
                        f"{lo['p_max']:.3g} (without {lo['p_max_year']})"
                    )
                if ww := r.get("with_wind"):
                    L.append(
                        f"         with u 60N 10 hPa JF: {ww['beta']:+.2f} ± {1.96 * ww['se']:.2f}  p {ww['p']:.3g}  n {ww['n']}"
                    )
    C = res["C"]
    gaps = ", ".join(C["surrogate_gaps"]) or "none"
    L += ["", f"C  u 60N 10 hPa, {C['unit']}", f"  surrogates over {C['surrogate_span']}; F10.7 or Ap missing: {gaps}"]
    for name in ("primary", "satellite_era", "all_winters"):
        P = C[name]
        L.append(f"  {name} ({P['n']} winters)")
        for j, t in enumerate(C["targets"]):
            terms = "  ".join(
                f"{term} {P['beta'][k][j]:+5.2f} (se {P['se'][k][j]:.2f}, surrogate sd {P['sd_sur'][k][j]:.2f}; "
                f"t p {P['p_t'][k][j]:.3f}, sur p {P['p_sur'][k][j]:.3f}"
                + (f", Holm {P['p_holm'][k][j]:.3f}" if "p_holm" in P else "")
                + ")"
                for k, term in enumerate(C["terms"])
            )
            m0 = "  ".join(
                f"{n} {P['m0']['beta'][i][j]:+5.2f} (p {P['m0']['p'][i][j]:.3f})" for i, n in enumerate(P["m0_terms"])
            )
            L.append(f"    {t:4s} M0: {m0}")
            L.append(
                f"         {terms}\n         R² M0 {P['r2'][0][j]:.2f}, +M1 {P['dr2'][0][j]:+.3f} (p {P['p_dr2'][0][j]:.3f}), "
                f"+M2 {P['dr2'][1][j]:+.3f} (p {P['p_dr2'][1][j]:.3f})"
            )
        if pw := P.get("power"):
            L.append(
                f"    F10.7 found four times in five ({pw['replicates']} synthetic targets a size): "
                + "  ".join(
                    f"{t} {a:.2f} (Holm's first step {b:.2f})" for t, (a, b) in zip(C["targets"], pw["found_4_in_5"])
                )
            )
    for phase in ("west", "east"):
        s = C["labitzke"][phase]
        L.append(f"  Labitzke split, QBO30 {phase}: r(F10.7, u JF) {s['r']:+.2f}, n {s['n']}")
    for phase in ("west", "east"):
        s = C["labitzke_jf50"][phase]
        L.append(
            f"  the same on the 50 hPa wind of January-February, {phase}: r(F10.7, u JF) "
            f"{np.corrcoef(s['f107'], s['u'])[0, 1]:+.2f}, r(F10.7, u Feb) {np.corrcoef(s['f107'], s['feb'])[0, 1]:+.2f}, "
            f"n {len(s['years'])}"
        )
    if D := res.get("D"):
        L += ["", f"D  polar-cap temperature 65-90N (exploratory), {D['unit']}; {D['winters']} ({D['n']} winters)"]
        for j, t in enumerate(D["targets"]):
            a, f = D["ap"], D["f107"]
            L.append(
                f"  {t:30s} Ap {a['beta'][j]:+5.2f} ± {1.96 * a['se'][j]:.2f} (sur p {a['p_sur'][j]:.3f}, Holm {a['p_holm'][j]:.3f})  "
                f"F10.7 {f['beta'][j]:+5.2f} (sur p {f['p_sur'][j]:.3f})  sd of the target {D['sd'][j]:.1f} K"
            )
            tr = D["with_trend"]["ap"]
            L.append(
                f"  {'':30s} with a trend: Ap {tr['beta'][j]:+5.2f} ± {1.96 * tr['se'][j]:.2f} (t p {tr['p_t'][j]:.3f})"
            )
    if E := res.get("E"):
        L += [
            "",
            f"E  major warmings a winter (exploratory), {E['unit']}; {E['winters']} ({E['n']} winters, {E['warmings']} warmings)",
        ]
        L.append(
            "  "
            + "  ".join(
                f"{t} {E['beta'][k]:+.2f} ± {1.96 * max(E['se'][k], E['sd_sur'][k]):.2f} (sur p {E['p_sur'][k]:.3f}, Holm {E['p_holm'][k]:.3f})"
                for k, t in enumerate(E["terms"])
            )
        )
        L += [
            f"  {c['sun']} Sun, QBO {c['qbo']}: {c['warmings']} warmings in {c['winters']} winters" for c in E["cells"]
        ]
    if F := res.get("F"):
        L += [
            "",
            f"F  u {F['box']['lat'][0]}-{F['box']['lat'][1]}N, {F['box']['levels'][0]}-{F['box']['levels'][-1]} hPa, ERA5 (exploratory), {F['unit']}; {F['winters']} ({F['n']} winters)",
        ]
        for j, t in enumerate(F["targets"]):
            f = F["f107"]
            L.append(
                f"  {t}: F10.7 {f['beta'][j]:+.2f} ± {1.96 * max(f['se'][j], f['sd_sur'][j]):.2f} (sur p {f['p_sur'][j]:.3f}, Holm {f['p_holm'][j]:.3f})  "
                f"Ap {F['ap']['beta'][j]:+.2f} (sur p {F['ap']['p_sur'][j]:.3f})  sd of the target {F['sd'][j]:.1f} m/s"
            )
        L.append(left_out_line(F, "m/s"))
    if G := res.get("G"):
        L += ["", f"G  u 60S 10 hPa, ERA5 (exploratory), {G['unit']}; {G['years']} ({G['n']} years)"]
        for j, t in enumerate(G["targets"]):
            L.append(
                f"  {t}: "
                + "  ".join(
                    f"{term} {G['beta'][k][j]:+.2f} ± {1.96 * max(G['se'][k][j], G['sd_sur'][k][j]):.2f} (sur p {G['p_sur'][k][j]:.3f}, Holm {G['p_holm'][k][j]:.3f})"
                    for k, term in enumerate(G["terms"])
                )
                + f"  sd of the target {G['sd'][j]:.1f} m/s"
            )
    if H := res.get("H"):
        b = H["box"]
        L += [
            "",
            f"H  T {b['warm'][0]}-{b['warm'][1]}N less {b['cold'][0]}-{b['cold'][1]}N, {b['levels'][0]}-{b['levels'][-1]} hPa, ERA5 (a check on F), {H['unit']}; {H['winters']} ({H['n']} winters)",
        ]
        for j, t in enumerate(H["targets"]):
            f = H["f107"]
            L.append(
                f"  {t}: F10.7 {f['beta'][j]:+.2f} ± {1.96 * max(f['se'][j], f['sd_sur'][j]):.2f} (sur p {f['p_sur'][j]:.3f}, Holm {f['p_holm'][j]:.3f})  "
                f"Ap {H['ap']['beta'][j]:+.2f} (sur p {H['ap']['p_sur'][j]:.3f})  the target: mean {H['mean'][j]:.1f} K, sd {H['sd'][j]:.1f} K"
            )
        L.append(left_out_line(H, "K"))
    return "\n".join(L)


def indices(d: Path) -> pd.DataFrame:
    """Monthly F10.7, Ap and the ONI."""
    ix = gfz_monthly(d / "gfz_kp_ap_sn_f107.txt")
    ix["oni"] = oni_monthly(d / "cpc_oni.txt")
    return ix


def build() -> None:
    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)  # cells and months without data
    warnings.filterwarnings("ignore", "invalid value encountered", RuntimeWarning)
    d = folder()
    out = d / "out"
    out.mkdir(parents=True, exist_ok=True)
    ix = indices(d)
    w = Winds(d)
    qbo, var = qbo_eofs(w)
    res = dict(
        generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        sources=dict(
            swoosh=SWOOSH_URL,
            sbuv=SBUV_URL,
            mls="ML3MBO3 v005, doi:10.5067/AURA/MLS/DATA/3546",
            gfz=GFZ_URL,
            era5=f"{ERA5_SET}, to {JOIN - 1}",
            merra2=f"M2I3NPASM daily zonal means (doi:10.5067/QBZ6MG944HW0), from {JOIN}",
            oni="CPC oni.ascii.txt",
        ),
        join=w.join(),
        qbo_eof_variance=var,
        A=test_a(d, ix, qbo),
        A2=test_a2(d, ix, qbo),
        B=test_b(d, ix),
        C=test_c(ix, w),
    )
    wt = res["C"]["winter_table"]
    res["B2"] = test_b2(d, ix, pd.Series(wt["JF"], index=wt["year"]))
    if w.cap_t is not None:
        res["D"] = test_d(ix, w)
    res["E"] = test_e(ix, w)
    if Era5.held(d):
        e5 = Era5(d)
        res["F"], res["G"] = test_f(ix, w, e5), test_g(ix, w, e5)
    else:
        print("ERA5 from 1988 is not all held yet: tests F and G wait for it", flush=True)
    if Era5T.held(d):
        res["H"] = test_h(ix, w, Era5T(d))
    else:
        print("ERA5's temperature is not all held yet: test H waits for it", flush=True)
    res = clean(res)
    text = report(res)
    print(text)
    paths = [out / "solar_strat.json", out / "solar_strat_report.txt"]
    paths[0].write_text(json.dumps(res, separators=(",", ":")))
    paths[1].write_text(text + "\n")
    for name, fn, key in (("ozone", fig_a, "A"), ("particles", fig_b, "B"), ("vortex", fig_c, "C")):
        p = out / f"solar_strat_{name}.png"
        fn(res[key], p)
        paths.append(p)
    if "D" in res:
        p = out / "solar_strat_temperature.png"
        fig_d(res["D"], p)
        paths.append(p)
    p = out / "solar_strat_particles_mls.png"
    fig_b(res["B2"], p, "Aura MLS", "Aura MLS v5 monthly zonal-mean ozone (NASA, doi:10.5067/AURA/MLS/DATA/3546)")
    paths.append(p)
    p = out / "solar_strat_ozone_sbuv.png"
    fig_a(res["A2"], p, "SBUV MOD v8.7 layers", "SBUV Merged Ozone Data v8.7 (NASA GSFC)")
    paths.append(p)
    upload(*paths)


def site(dest: Path) -> None:
    """What the study page is written from, into `dest`: solar_strat.json (the page draws its charts from it) and the
    maps and sections solar_strat_maps.py drew. The page rests on the records that carry no notice-before-publication
    request, so SWOOSH's tests (A, B) stay in the release's report only."""
    out = folder() / "out"
    dest.mkdir(parents=True, exist_ok=True)
    res = json.loads((out / "solar_strat.json").read_text())
    for k in ("A", "B"):
        res.pop(k, None)
    res["sources"].pop("swoosh", None)
    (dest / "solar_strat.json").write_text(json.dumps(res, separators=(",", ":")))
    print(f"  {dest / 'solar_strat.json'}", flush=True)
    for p in sorted((out / "site").glob("*.webp")):
        shutil.copy2(p, dest / p.name)
        print(f"  {dest / p.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--budget-min", type=float, default=200)
    f.add_argument("--refresh", action="store_true", help="fetch GFZ, the ONI and SWOOSH again")
    sub.add_parser("build")
    st = sub.add_parser("site", help="the results file the study page is written from")
    st.add_argument("--dest", required=True)
    sub.add_parser("mls-probe", help="print the layout of one Aura MLS monthly ozone file (Actions, Earthdata login)")
    sub.add_parser("merra2", help="the MERRA-2 monthly table from the held daily zonal means (no download)")
    a = ap.parse_args()
    if a.cmd == "fetch":
        sys.exit(fetch(a.budget_min, a.refresh))
    if a.cmd == "site":
        site(Path(a.dest))
        return
    if a.cmd == "mls-probe":
        mls_probe()
        return
    if a.cmd == "merra2":
        dest = folder() / "merra2_zm.npz"
        reduce_merra2(dest)
        upload(dest)
        return
    build()


if __name__ == "__main__":
    main()
