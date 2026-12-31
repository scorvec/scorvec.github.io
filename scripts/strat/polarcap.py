#!/usr/bin/env python3
"""The polar vortex and the troposphere under it, days 1-15, from every ensemble: the polar cap at sea level and 500
hPa, the Arctic and North Atlantic Oscillations, the 100 hPa height, and at 10 hPa the temperature and the vortex's
shape member by member (split, displaced: vortex_shape.py) - plumes, maps and run records.

Each member's sea-level pressure, 500 and 100 hPa height against the ERA5 1991-2020 normal of that day and hour (high
pressure over the Arctic is the negative Arctic Oscillation that often follows a sudden warming). Every model's fields
are averaged onto the 1.5-deg cells the normals are on (ERA5's in WeatherBench 2; reference/{msl,z500,z100,z10}_clim.nc
from build_polarcap_clim.py; scripts/lib/cellmeans.py), so the models compare cell for cell:
  aifs  AIFS-ENS control + 50 perturbed members: msl and t at 10 hPa from the 90-18N rows of each message (all the
        cells need, store.ensure_rows), and z at 500, 100 and 10 hPa from the wave maps' file; ECMWF open data, Google
        Cloud mirror. The control (member 0) is also drawn on the AIFS-ENS plumes and recorded and mapped on its own
        (aifsc), as the IFS control is.
  ifs   IFS-ENS, all 50 perturbed members, from the shared IFS-ENS files (ifs_ens.py gh, gh_wind, msl and t10), and
        the IFS control (its own stream: ctrl_gh, ctrl_msl), drawn on the IFS-ENS plumes and recorded and mapped as a
        model of its own (hres; its 10 hPa temperature maps are t10_maps.py's).
  gefs  GEFS control + 30 members, geps GEPS control + 20 members: strat_ens.py's "polarcap" part (PRMSL, HGT 500, 100,
        10, TMP 10).
  aifs1 AIFS single, ECMWF's deterministic AIFS run, on its own (no ensemble): msl and t at 10 hPa from the 90-18N rows
        of each message, gh at 500, 100 and 10 hPa from the shared files of its stratosphere products (aifs_single.py);
        recorded and mapped (100 hPa, 10 hPa) as the control runs are.
Daily to 360 h, each value the field at its valid time (00, 06, 12 or 18 UTC, as the normal: AIFS-ENS runs four times a
day, the others at 00 and 12 UTC). Raw model output: no drift is removed (the dripping paint's cap heights are
drift-corrected and standardised).

  polar cap  65-90N means. The sea-level pressure cap leaves out the cells whose ERA5 surface lies above HIGH
             (Greenland's ice sheet, the higher Siberian and Canadian ranges), where sea-level pressure is an
             extrapolation each model makes its own way; the maps leave it unshaded above MAP_HIGH.
  AO, NAO    each member's anomalies projected on the site's teleconnection patterns (the GEPS and GEFS pages' CPC-style
             projectors on NCEP/NCAR R1 1991-2020: the AO the leading sea-level pressure EOF, the NAO the rotated 500
             hPa mode; gefs_patterns.Ref, release gefs-ref-v3), the cells' anomalies averaged onto the patterns' 2.5 deg
             grid first; in standard deviations of the daily index at that time of year. The NAO also by its other
             definitions (Hurrell's and Jones's station pairs, Hurrell's principal component) with the Greenland
             Blocking Index, a set of its own (NAO_PANELS).
  100 hPa    the height anomaly and its 24 h change: where a lobe of the lower-stratospheric vortex fills or deepens.
  10 hPa     the temperature anomaly (the normal: t10_maps.py's ERA5 1991-2020 monthly means, averaged onto the cells)
             under the height, and every member's vortex outline coloured by its shape that day.
Maps show the ensemble mean, an anomaly or change coloured only where enough members give it its sign for a two-sided
sign test at 5 % (agreeing()); a control run, one run, is drawn as it is.

Outputs, model m:
  assets/sst/polarcap_{m}.webp, telecon_{m}.webp, nao_{m}.webp   plumes: every member, the members' mean (IFS-ENS:
                                                   the control)
  assets/sst/anim/polarcap_{m}/ + manifest         sea level and 500 hPa: days 1-5, 6-10, 11-15, then each day
  assets/sst/anim/z100_{m}/ + manifest (+ hres)    100 hPa anomaly and 24 h change, each day
  assets/sst/anim/t10_{m}/ + manifest (+ aifsc)    10 hPa temperature and every member's vortex, days 0-15
  assets/sst/anim/z10m_{m}/ + manifest             an ensemble's members one by one: each one's 10 hPa height and
                                                   anomaly, a sheet a day, days 0-15 (member_sheets.py)
  assets/sst/vshape_{m}.webp                       every member's vortex shape each day, the shares beneath
  assets/sst/data/runs/{polarcap,telecon,nao,vshape}_{m}.json (+ hres)   the run records (run_record.py draws the
                                                   run-to-run figures)
  assets/sst/dwatch_ring_{m}.webp                  an ensemble's descent watch (descent_watch.ring): the cap by sector,
                                                   the westerlies' shift
  aifs1, a single run: its records and its z100_aifs1 and t10_aifs1 loops only (no plumes, sea-level maps or shape
  barcode of its own)
  --combined: assets/sst/polarcap_models.webp, telecon_models.webp, nao_models.webp, every model's newest run
  (strat-combine.yml)

    python polarcap.py --model ifs --date 20261024 --time 00
    python polarcap.py --combined
    python polarcap.py --model gefs --date 20261010 --time 12 --record-only     # the records only (strat-backfill.yml)
"""

from __future__ import annotations

import pyproj  # noqa: F401  (load pyproj's libproj before xarray/eccodes)

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "scripts" / "lib"), str(REPO / "scripts" / "ecmwf")]
sys.path.append(str(REPO / "scripts" / "gefs"))  # the teleconnection patterns; last, so it shadows nothing
import cellmeans as CM
import harmonic_clim as HC
import run_record as RR

CELL = 1.5
CLAT = np.round(np.arange(13, 61) * CELL, 2)  # 19.5..90 N: the normals' cells
CLON = np.round(np.arange(240) * CELL, 2)  # 0..358.5 E
CAP = 65.0
HIGH = 500.0  # m: the sea-level pressure cap leaves out cells whose ERA5 surface is higher
MAP_HIGH = 1500.0  # m: the maps leave sea-level pressure anomalies unshaded above this
LEADS = tuple(range(0, 361, 24))
WINDOWS = ((1, 5), (6, 10), (11, 15))
FIELDS = ("msl", "t2m", "z500", "z100", "z10", "t10")  # each member's, on the cells
NORMALS = FIELDS  # the fields with an ERA5 normal (anomalies)
ROWS = tuple(range(round((90.0 - (CLAT[0] - CELL)) / 0.25) + 1))  # 90-18N: the ECMWF 0.25 deg rows the cells need
G = 9.80665
OUT = REPO / "assets" / "sst"
ANIM = OUT / "anim"
ENSEMBLES = ("aifs", "ifs", "gefs", "geps")
CONTROL = {"aifs": "aifsc", "ifs": "hres"}  # an ensemble's control run, drawn on its plumes and recorded on its own
SINGLE = (*CONTROL.values(), "aifs1")  # one run: recorded and mapped on its own, no plumes or shape barcode of its own
CREDIT = {
    "aifs": "ECMWF AIFS-ENS open data (CC BY 4.0), Google Cloud mirror",
    "ifs": "ECMWF IFS-ENS and IFS control open data (CC BY 4.0), Google Cloud mirror",
    "hres": "ECMWF IFS control open data (CC BY 4.0), Google Cloud mirror",
    "aifsc": "ECMWF AIFS-ENS open data (CC BY 4.0), the control (member 0), Google Cloud mirror",
    "aifs1": "ECMWF AIFS single open data (CC BY 4.0), Google Cloud mirror",
    "gefs": "NOAA GEFS (AWS Open Data)",
    "geps": "ECCC GEPS (MSC Datamart)",
}
NEUTRAL = "#d9d6d0"
MSL_LEVELS = np.arange(-20, 21, 2)  # hPa
Z_LEVELS = np.arange(-200, 201, 20)  # m
Z100_LEVELS = np.arange(-400, 401, 40)  # m
T10_LEVELS = np.arange(-36, 37, 4)  # K, as the IFS control's 10 hPa maps (t10_maps.py)
TEND_LEVELS = np.arange(-200, 201, 20)  # m per day
CAP_PANELS = (
    ("msl", "Sea-level pressure, 65–90°N (cells below 500 m)", "hPa"),
    ("z500", "500 hPa height, 65–90°N", "m"),
)
TELE_PANELS = (("ao", "Arctic Oscillation", "sd"), ("nao", "North Atlantic Oscillation", "sd"))
NAO_PANELS = (
    ("nao", "NAO, CPC 500 hPa pattern", "sd"),
    ("nao_hurrell", "NAO, Hurrell station-based", "sd"),
    ("nao_pc", "NAO, Hurrell PC-based", "sd"),
    ("nao_jones", "NAO, Jones station-based", "sd"),
    ("gbi", "Greenland Blocking Index", "sd"),
)
TELE_FIELD = {"ao": "msl", "nao": "z500", "nao_hurrell": "msl", "nao_pc": "msl", "nao_jones": "msl", "gbi": "z500"}
TELE_REF = HERE / "data" / "telecon_ref"  # gefs_patterns_ref.npz, fetched from release gefs-ref-v3 once per job


# ── the grid, the normals, the cap ───────────────────────────────────────────────────────────────────────────────
def coarse(f: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Cell means on CLAT x CLON of f (..., lat, lon) on a regular global grid (rows south of the cells left out)."""
    rows = lat >= CLAT[0] - CELL
    h = abs(float(lat[1] - lat[0]))
    return CM.coarsen(f[..., rows, :], lat[rows], lon, h, CLAT, CLON, CELL, 360.0)


class Normals:
    """ERA5 1991-2020 on the cells: sea-level pressure (hPa) and 2 m temperature (deg C) at 00, 06, 12 and 18 UTC, 500,
    100 and 10 hPa height (m), 10 hPa temperature (K), the surface height (m)."""

    def __init__(self):
        import xarray as xr

        self.coef = {}
        with xr.open_dataset(HERE / "reference" / "t10_clim.nc") as d:  # 1 deg (t10_maps.py's): averaged onto the cells
            self.coef["t10"] = coarse(d["coef"].values.astype(np.float64), d.latitude.values, d.longitude.values)
        for f in ("msl", "t2m", "z500", "z100", "z10"):  # on the cells already (build_polarcap_clim.py)
            with xr.open_dataset(HERE / "reference" / f"{f}_clim.nc") as d:
                if not (np.allclose(d.latitude, CLAT) and np.allclose(d.longitude, CLON)):
                    raise SystemExit(f"{f}_clim.nc is not on the cells CLAT x CLON")
                if "hour" in d.dims:
                    self.coef[f] = {int(h): d["coef"].sel(hour=h).values.astype(np.float64) for h in d.hour.values}
                    if "orog" in d:
                        self.orog = d["orog"].values.astype(np.float64)
                else:
                    self.coef[f] = d["coef"].values.astype(np.float64)

    def at(self, field: str, valid: pd.Timestamp) -> np.ndarray:
        """The field's normal at that day and hour, (CLAT, CLON)."""
        c = self.coef[field]
        if isinstance(c, dict):
            if valid.hour not in c:
                raise SystemExit(f"no {field} normal for {valid:%H} UTC")
            c = c[valid.hour]
        return HC.evaluate(c, HC.times_of([valid]))[0]


def cap(x: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """The 65-90N area mean of x (..., CLAT, CLON) over the cells `keep` (every cell when None)."""
    rows = CLAT >= CAP
    w = np.cos(np.deg2rad(CLAT[rows]))[:, None] * np.ones(CLON.size)
    if keep is not None:
        w = w * keep[rows]
    return (x[..., rows, :] * w).sum((-2, -1)) / w.sum()


# ── the fields ───────────────────────────────────────────────────────────────────────────────────────────────────
def read_grib(path: Path, short: str, levels=(None,), scale: float = 1.0) -> dict:
    """{level: {(member, step h): cell means}} of the messages of `short` at each of `levels` (None: any level) in a
    GRIB file of global regular grids; a message without a member number is member 0 (the control)."""
    import eccodes

    out, grid = {lev: {} for lev in levels}, None
    with open(path, "rb") as fh:
        while (gid := eccodes.codes_grib_new_from_file(fh)) is not None:
            try:
                if eccodes.codes_get(gid, "shortName") != short:
                    continue
                lev = None if levels == (None,) else eccodes.codes_get(gid, "level")
                if lev not in out:
                    continue
                try:
                    num = int(eccodes.codes_get(gid, "number"))
                except eccodes.KeyValueNotFoundError:
                    num = 0
                step = int(eccodes.codes_get(gid, "endStep"))
                if step not in LEADS:
                    continue
                if grid is None:
                    ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
                    la0 = eccodes.codes_get_double(gid, "latitudeOfFirstGridPointInDegrees")
                    lo0 = eccodes.codes_get_double(gid, "longitudeOfFirstGridPointInDegrees")
                    dj = eccodes.codes_get_double(gid, "jDirectionIncrementInDegrees")
                    di = eccodes.codes_get_double(gid, "iDirectionIncrementInDegrees")
                    up = eccodes.codes_get(gid, "jScansPositively")
                    lat = la0 + (dj if up else -dj) * np.arange(nj)
                    grid = (nj, ni, lat, lo0 + di * np.arange(ni))
                nj, ni, lat, lon = grid
                v = eccodes.codes_get_values(gid).reshape(nj, ni) * scale
                out[lev][num, step] = coarse(v, lat, lon)
            finally:
                eccodes.codes_release(gid)
    return out


def _cells(v: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    return coarse(v.astype(np.float64), lat, lon).astype(np.float32)


def read_rows(cyc, spec, scale: float = 1.0) -> dict:
    """read_grib's {level: {(member, step h): cell means}} (level None at the surface) of an AIFS-ENS or AIFS single
    spec, from the 90-18N rows of each message (store.ensure_rows, ~45 % of its bytes)."""
    import store as E

    a, mems, steps, levs = E.load_rows(E.ensure_rows(cyc, spec, ROWS, reduce=_cells, tag="cells"))
    return {
        (None if spec.levtype == "sfc" else L): {
            (m, s): a[i, j, k] * scale for i, m in enumerate(mems) for j, s in enumerate(steps) if s in LEADS
        }
        for k, L in enumerate(levs)
    }


def stack(*parts: dict) -> np.ndarray:
    """(member, lead, CLAT, CLON) from read_grib dicts, NaN where a member lacks a lead; members with nothing dropped."""
    got = {k: v for p in parts for k, v in p.items()}
    mems = sorted({m for m, _ in got})
    a = np.full((len(mems), len(LEADS), CLAT.size, CLON.size), np.nan, np.float32)
    for (m, s), v in got.items():
        a[mems.index(m), LEADS.index(s)] = v
    return a


def celsius(got: dict) -> dict:
    return {k: v - 273.15 for k, v in got.items()}


def load_aifs(date: str, hh: str) -> dict:
    import store as E
    import wave_maps as WM

    cyc, steps = E.Cycle(date, hh), tuple(E.STEPS)
    got = {f: [] for f in FIELDS}
    for kind in ("cf", "pf"):
        got["msl"].append(read_rows(cyc, E.Spec("aifs-ens", kind, "msl", "sfc", (), steps), 0.01)[None])
        got["t2m"].append(celsius(read_rows(cyc, E.Spec("aifs-ens", kind, "2t", "sfc", (), steps))[None]))
        z = read_grib(E.ensure(cyc, E.Spec("aifs-ens", kind, "z", "pl", WM.LEVELS, steps)), "z", (500, 100, 10), 1 / G)
        for lev in (500, 100, 10):  # the wave maps' file
            got[f"z{lev}"].append(z[lev])
        got["t10"].append(read_rows(cyc, E.Spec("aifs-ens", kind, "t", "pl", (10,), steps))[10])
    return {
        "aifs": {f: stack(*parts) for f, parts in got.items()},
        "aifsc": {f: stack(parts[0]) for f, parts in got.items()},
    }


def load_aifs1(date: str, hh: str) -> dict:
    """AIFS single: msl and t at 10 hPa from the rows, gh at 500, 100 and 10 hPa from the shared files (aifs_single.py;
    read_grib keeps the daily steps of the 12-hourly one)."""
    import aifs_single as A1
    import store as E

    cyc = E.Cycle(date, hh)
    msl = read_rows(cyc, E.Spec("aifs-single", "fc", "msl", "sfc", (), A1.STEPS), 0.01)[None]
    t10 = read_rows(cyc, E.Spec("aifs-single", "fc", "t", "pl", (10,), A1.STEPS))[10]
    z = {lev: read_grib(A1.height(cyc, lev), "gh", (lev,))[lev] for lev in A1.HEIGHTS}
    return {"aifs1": {"msl": stack(msl), **{f"z{lev}": stack(z[lev]) for lev in A1.HEIGHTS}, "t10": stack(t10)}}


def load_ifs(date: str, hh: str) -> dict:
    """IFS-ENS (when complete on the mirror) and the IFS control, from the shared files. The control has no temperatures
    here: its own maps at 10 hPa (t10_maps.py) are 12-hourly and in both hemispheres, and the 2 m one is for the
    one-member view."""
    import ifs_ens as IE

    cyc, out = IE.E.Cycle(date, hh), {}
    for m, ready, msl, gh, t10 in (
        ("ifs", IE.published, IE.spec_msl, IE.gh_spec, IE.spec_t10),
        ("hres", IE.ctrl_published, IE.spec_ctrl_msl, lambda lev: IE.spec_ctrl_gh(), None),
    ):
        if ready(date, hh):
            z = {lev: read_grib(IE.ensure(cyc, gh(lev)), "gh", (lev,))[lev] for lev in (500, 100, 10)}
            out[m] = {"msl": stack(read_grib(IE.ensure(cyc, msl()), "msl", scale=0.01)[None]),
                      **{f"z{lev}": stack(z[lev]) for lev in (500, 100, 10)}}  # fmt: skip
            if t10 is not None:
                out[m]["t10"] = stack(read_grib(IE.ensure(cyc, t10()), "t", (10,))[10])
                out[m]["t2m"] = stack(celsius(read_grib(IE.ensure(cyc, IE.spec_t2m()), "2t")[None]))
    return out


def load_strat_ens(model: str, date: str, hh: str) -> dict:
    import strat_ens as SE

    d = SE.load(model, date, hh, ("polarcap",))
    keep = SE.complete_members(d, "pc_z500")
    return {model: {f: d[f"pc_{f}"][keep] for f in FIELDS if f"pc_{f}" in d}}


# ── one run ──────────────────────────────────────────────────────────────────────────────────────────────────────
def anomalies(init: pd.Timestamp, fields: dict, N: Normals) -> tuple[dict, pd.DatetimeIndex]:
    """The members' anomalies {field: (member, lead, CLAT, CLON)} of the fields with a normal, and the valid times."""
    valid = pd.DatetimeIndex([init + pd.Timedelta(hours=h) for h in LEADS])
    return {f: x - np.stack([N.at(f, v) for v in valid])[None] for f, x in fields.items() if f in NORMALS}, valid


def caps(A: dict, N: Normals) -> dict:
    """{msl, z500: (member, lead)} cap anomalies: sea-level pressure over the cells below HIGH, 500 hPa height over all."""
    return {"msl": cap(A["msl"], N.orog < HIGH), "z500": cap(A["z500"])}


def rows25() -> np.ndarray:
    """The 2.5-deg rows whose cells the 1.5-deg cells cover: 20 N and north, from the pole down."""
    lat25, _ = grid25(whole=True)
    return lat25 - 2.5 / 2 >= CLAT[0] - CELL / 2


def grid25(whole: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(lat, lon) of the patterns' 2.5-deg grid, its rows25() only unless `whole`."""
    import gefs_daily as GD

    lat, lon = GD.LAT25, np.arange(0.0, 360.0, 2.5)
    return (lat if whole else lat[rows25()]), lon


def on25(a: np.ndarray) -> np.ndarray:
    """A field on the cells (..., CLAT, CLON) as cell means on the 2.5-deg grid's rows25()."""
    lat, lon = grid25()
    return CM.coarsen(a, CLAT, CLON, CELL, lat, lon, 2.5, 360.0)


def index25(sid: str, anom: np.ndarray, valid: pd.DatetimeIndex) -> np.ndarray:
    """(member, lead) of one of TELE_FIELD's indices, as teleconnections(), from anomalies already on rows25()."""
    import gefs_patterns as GP

    ref = GP.Ref(GP.ref_path(GP.REF_NAME, TELE_REF))
    n, L = anom.shape[:2]
    full = np.full((n * L, GP.LAT25.size, GP.LON25.size), np.nan)
    full[:, rows25()] = anom.reshape(n * L, *anom.shape[2:])
    months = np.array([t.month for t in valid])
    doys = np.array([GP.doy(t.date()) for t in valid])
    return ref.index(sid, full, np.tile(months, n), np.tile(doys, n)).reshape(n, L)


def teleconnections(A: dict, valid: pd.DatetimeIndex) -> dict:
    """{index: (member, lead)} of TELE_FIELD's indices in seasonal standard deviations of the daily index
    (gefs_patterns.Ref.index)."""
    import gefs_patterns as GP

    ref = GP.Ref(GP.ref_path(GP.REF_NAME, TELE_REF))
    lat25 = GP.LAT25
    rows = rows25()
    months = np.array([t.month for t in valid])
    doys = np.array([GP.doy(t.date()) for t in valid])
    out = {}
    for f in ("msl", "z500"):
        a = A[f]
        on25 = np.full((*a.shape[:2], GP.LAT25.size, GP.LON25.size), np.nan)
        on25[..., rows, :] = CM.coarsen(a, CLAT, CLON, CELL, lat25[rows], GP.LON25, 2.5, 360.0)
        n, L = a.shape[:2]
        for sid in [k for k, v in TELE_FIELD.items() if v == f]:
            flat = ref.index(sid, on25.reshape(n * L, *on25.shape[2:]), np.tile(months, n), np.tile(doys, n))
            out[sid] = flat.reshape(n, L)
    return out


def record(product: str, model: str, init: pd.Timestamp, series: dict, valid: pd.DatetimeIndex, scalars=None) -> None:
    frames = {k: pd.DataFrame(v.T, index=valid) for k, v in series.items()}
    RR.record(product, model, init, RR.entry(product, frames, scalars))
    RR.render(product, model)


def agreeing(n: int) -> int:
    """The fewest of n members that must share a sign for a two-sided sign test against an even split to pass at 5 %
    (16 of 21, 22 of 31, 33 of 50 or 51)."""
    from quantmet.stats import sign_test_k

    return sign_test_k(n, 0.05)


def agreed(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the members' mean, where enough members share its sign: agreeing) for x (member, ...) without gaps; a single
    run is shown everywhere."""
    m = x.mean(0)
    if x.shape[0] == 1:
        return m, np.ones(m.shape, bool)
    same = (np.sign(x) == np.sign(m)[None]).sum(0)
    return m, (same >= agreeing(x.shape[0])) & (m != 0)


# ── figures ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _style(ax, ylab: str) -> None:
    import matplotlib.dates as mdates

    ax.axhline(0, color="#8a8680", lw=1.0, zorder=2)
    ax.set_ylabel(ylab, fontsize=9.5)
    ax.grid(alpha=0.22)
    ax.tick_params(labelsize=9)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))


def plumes(model: str, init: pd.Timestamp, valid, series: dict, panels, title: str, ctrl=None, out=None) -> Path:
    """Every member's series (member, lead), the members' mean bold (the control dashed), one panel per (key, title,
    unit)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()

    col, lab = RR.MODEL_COLOUR[model], RR.MODEL_LABEL[model]
    fig, H, axes = _panels(plt, panels)
    for ax, (key, name, unit) in zip(axes, panels):
        x = series[key]
        for row in x:
            ax.plot(valid, row, color=col, lw=0.8, alpha=0.35, zorder=3)
        ax.plot(valid, np.nanmean(x, 0), color=col, lw=2.8, zorder=5, label=f"{lab} mean, {x.shape[0]} members")
        if ctrl is not None:
            ax.plot(valid, ctrl[key], color="#1f1f1f", lw=1.6, ls="--", zorder=6, label=RR.MODEL_LABEL[CONTROL[model]])
        late = (valid >= init + pd.Timedelta(days=6)) & (valid <= init + pd.Timedelta(days=15))
        lm = np.nanmean(x[:, late], 1)
        fmt = "{:+.0f}" if unit == "m" else "{:+.1f}"
        ax.set_title(f"{name}: anomaly from ERA5 1991–2020" if unit != "sd" else name, fontsize=11,
                     fontweight="bold", loc="left", pad=16)  # fmt: skip
        ax.text(
            0,
            1.015,
            f"days 6–15: members' mean {fmt.format(np.nanmean(lm)).replace('-', '−')} {unit}, "
            f"{(lm > 0).mean():.0%} of the members above zero",
            transform=ax.transAxes,
            fontsize=9,
            color="0.25",
        )
        _style(ax, unit if unit != "sd" else "sd of the daily index")
        ax.legend(fontsize=8.5, loc="upper left", framealpha=0.9)
    fig.suptitle(f"{lab} · {title} · run {init:%Y-%m-%d %HZ}", fontsize=13.5, fontweight="bold", x=0.07, ha="left",
                 y=1 - 0.123 / H)  # fmt: skip
    fig.text(0.07, 1 - 0.451 / H, SUBTITLE[panels], fontsize=9.5, color="0.25")
    fig.text(0.07, 0.066 / H, textwrap.fill(f"{NOTE[panels]} {CREDIT[model]}.", 190), fontsize=8, color="#6f6b64",
             linespacing=1.4)  # fmt: skip
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - 0.984 / H, bottom=0.697 / H, hspace=0.32)
    house.clear(fig, 105)
    fig.savefig(out, dpi=105, facecolor="white", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)
    print(f"  wrote {out}", flush=True)
    return out


SUBTITLE = {
    CAP_PANELS: "every member thin, the members' mean bold · above zero: high pressure and heights over the Arctic "
    "(the negative Arctic Oscillation)",
    TELE_PANELS: "every member thin, the members' mean bold · negative AO and NAO: high pressure over the Arctic and "
    "Greenland, the westerlies pushed south",
    NAO_PANELS: "every member thin, the members' mean bold · negative NAO and positive Greenland Blocking Index: high "
    "pressure over Greenland, the westerlies pushed south",
}
NOTE = {
    CAP_PANELS: "Raw model output against the ERA5 normal of each day and hour.",
    TELE_PANELS: "Raw model output: anomalies against ERA5 1991–2020 on the site's CPC-style patterns (NCEP/NCAR R1); "
    "in standard deviations of the daily index at this time of year.",
    NAO_PANELS: "Raw model output: anomalies against ERA5 1991–2020; CPC's 500 hPa pattern, Hurrell's (Lisbon minus "
    "Iceland) and Jones's (Gibraltar minus Iceland) sea-level pressure station pairs, Hurrell's leading Atlantic "
    "sea-level pressure pattern and the 500 hPa height over Greenland (60–80°N, 80–20°W), each built on NCEP/NCAR R1; "
    "in standard deviations of the daily index at this time of year.",
}


def _panels(plt, panels):
    """The figure, its height in inches and an axes per panel: two in a column, more in two columns, so that the figure
    stays wider than tall and fits a screen without its text shrinking."""
    cols = 1 if len(panels) <= 2 else 2
    rows = -(-len(panels) // cols)
    H = 1.0 + (3.6 if cols == 1 else 3.2) * rows
    fig, axes = plt.subplots(rows, cols, figsize=(11.5 if cols == 1 else 15.0, H), sharex=True, squeeze=False)
    for ax in axes.flat[len(panels) :]:
        ax.remove()
    if cols > 1:  # the panel over an empty cell keeps its dates
        for ax in axes.flat[: len(panels)]:
            ax.xaxis.set_tick_params(labelbottom=True)
    return fig, H, axes.flat[: len(panels)]


def _pole(a: np.ndarray) -> np.ndarray:
    """The cells' 90N row (wedges of the pole cap, a different value at each longitude) as one value, the pole's: a map
    draws the row as a single point, where differing values would meet in a star."""
    a = a.copy()
    a[-1] = a[-1].mean() >= 0.5 if a.dtype == bool else a[-1].mean()
    return a


def _panel(fig, pos, mean, anom, gate, levels, contour_step, label, title, high=None):
    """One polar panel: `anom` shaded where `gate` passes, grey elsewhere, and `mean` (None: nothing) contoured in
    black every `contour_step`."""
    import cartopy.crs as ccrs
    import house
    import matplotlib.pyplot as plt
    import vortex_winds as VW
    from matplotlib.axes import Axes

    pc, proj = ccrs.PlateCarree(), ccrs.NorthPolarStereo(central_longitude=0)
    ax = fig.add_axes(pos, projection=proj)
    ax.set_extent([-180, 180, CLAT[0] + 0.5, 90], crs=pc)
    VW.circular_boundary(ax)
    # the cells in the map's own coordinates, contoured by matplotlib's Axes: GeoAxes.contourf projects the filled
    # polygons one by one, and one that comes out inside-out fills the whole map (the grey lost, a colour everywhere)
    x, y = proj.transform_points(pc, *np.meshgrid(np.append(CLON, 360.0), CLAT))[..., :2].transpose(2, 0, 1)
    cyc = lambda a: np.concatenate([a, a[:, :1]], axis=1)  # noqa: E731
    anom, gate = _pole(anom), _pole(gate)
    Axes.contourf(ax, x, y, cyc(np.where(gate, np.nan, 1.0)), levels=[0.5, 1.5], colors=[NEUTRAL], zorder=1)
    shown = np.where(gate, anom, np.nan)
    cf = Axes.contourf(ax, x, y, cyc(shown), levels=levels, cmap="RdBu_r", extend="both", zorder=2)
    if high is not None:
        Axes.contourf(ax, x, y, cyc(np.where(high, 1.0, np.nan)), levels=[0.5, 1.5], colors=["white"], zorder=2.5)
    if mean is not None:
        mean = _pole(mean)
        lo, hi = (
            np.floor(np.nanmin(mean) / contour_step) * contour_step,
            np.ceil(np.nanmax(mean) / contour_step) * contour_step,
        )
        cs = Axes.contour(ax, x, y, cyc(mean), levels=np.arange(lo, hi + 1, contour_step), colors="#111",
                        linewidths=0.8, zorder=3)  # fmt: skip
        ax.clabel(cs, fmt="%d", fontsize=6.5, inline_spacing=2)
    house.coasts(ax)
    gl = ax.gridlines(linewidth=0.3, color="#8a8a8a", alpha=0.5, zorder=5)
    gl.ylocator = plt.FixedLocator([30, 45, 60, 75])
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    cax = fig.add_axes([pos[0] + 0.04, pos[1] - 0.05, pos[2] - 0.08, 0.018])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=levels[::2])
    cb.set_label(label, fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)


ANOM_LABEL = "anomaly from ERA5 1991–2020, {}"


def _frame(title: str, sub: str, credit: str, out: Path, draw) -> None:
    """One frame of a loop: `draw(fig)` for the panels, under a title and one line of what is drawn, the data's credit
    beneath. What a panel means is in the page's guide, not on every frame."""
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt

    house.apply()
    with house.scaled(house.FRAME_TYPE):
        fig = plt.figure(figsize=(13.0, 7.4), dpi=110)
    draw(fig)
    fig.text(0.02, 0.962, title, fontsize=14, fontweight="bold")
    fig.text(0.02, 0.922, sub, fontsize=9.5, color="#333")
    fig.text(0.02, 0.012, credit, fontsize=8, color="#6f6b64")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white", pil_kwargs={"quality": 80, "method": 6})
    plt.close(fig)


def _how(n: int, step: str) -> str:
    """The frame's line of what is drawn, for `n` members and the black contours' `step`."""
    if n == 1:
        return f"one run, drawn as it is · black every {step}"
    return f"mean of {n} members, black every {step} · shaded where {agreeing(n)} or more agree on the sign, grey where split"


def map_frame(model, init, span, n, mm, ma, mg, zm, za, zg, high, out: Path) -> None:
    """Two polar panels: the mean sea-level pressure (hPa) and 500 hPa height (zm, dam) contoured, their anomalies (m)
    shaded where the gates mg, zg pass."""

    def draw(fig):
        _panel(fig, [0.02, 0.175, 0.46, 0.68], mm, ma, mg, MSL_LEVELS, 4, ANOM_LABEL.format("hPa"),
               "Sea-level pressure", high)  # fmt: skip
        _panel(fig, [0.52, 0.175, 0.46, 0.68], zm, za, zg, Z_LEVELS, 6, ANOM_LABEL.format("m"), "500 hPa height")

    lab = RR.MODEL_LABEL[model]
    _frame(f"{lab} · sea-level pressure and 500 hPa height: {span}",
           f"Run {init:%Y-%m-%d %HZ} · {_how(n, '4 hPa and 6 dam')}", CREDIT[model], out, draw)  # fmt: skip


def maps(model: str, init: pd.Timestamp, msl, z, am, az, N: Normals) -> None:
    """The frames and the manifest: days 1-5, 6-10, 11-15, then each day."""
    d = ANIM / f"polarcap_{model}"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.webp"):
        old.unlink()
    high = N.orog > MAP_HIGH
    spans = [(f"P{i + 1}", a, b) for i, (a, b) in enumerate(WINDOWS)] + [(f"D{k:02d}", k, k) for k in range(1, 16)]
    frames = []
    for name, a, b in spans:
        sel = [LEADS.index(24 * k) for k in range(a, b + 1)]
        v0, v1 = init + pd.Timedelta(days=a), init + pd.Timedelta(days=b)
        what = f"day {a}" if a == b else f"days {a}–{b}"
        when = f"{v0:%a %-d %b %HZ}" if a == b else f"{v0:%a %-d %b} – {v1:%a %-d %b}"
        span = f"{what}, {when}"
        mm, (ma, mg) = np.nanmean(msl[:, sel], (0, 1)), agreed(np.nanmean(am[:, sel], 1))
        zm, (za, zg) = np.nanmean(z[:, sel], (0, 1)), agreed(np.nanmean(az[:, sel], 1))
        map_frame(model, init, span, msl.shape[0], mm, ma, mg, zm / 10.0, za, zg, high, d / f"{name}.webp")
        frames.append(
            {"file": f"{name}.webp", "date": f"{v0:%Y-%m-%d}", "label": f"{what[0].upper()}{what[1:]} · {when}"}
        )
    manifest(f"polarcap_{model}", init, f"Sea-level pressure and 500 hPa height, {RR.MODEL_LABEL[model]}", frames)
    print(f"  {len(frames)} map frames -> {d}", flush=True)


def manifest(rid: str, init: pd.Timestamp, label: str, frames: list) -> None:
    man = {"ver": f"{init:%Y%m%d%H}", "days": len(frames), "selectorLabel": "Model", "default": rid,
           "regions": {rid: {"label": label, "n_frames": len(frames), "frames": [dict(f, idx=i) for i, f in enumerate(frames)]}}}  # fmt: skip
    (ANIM / f"{rid}_manifest.json").write_text(json.dumps(man))


def z100_frame(model, init, valid, n, zm, za, zg, tm, tg, out: Path) -> None:
    """Two polar panels at 100 hPa: the height (zm, dam) contoured on both, its anomaly and its 24 h change shaded."""

    def draw(fig):
        _panel(fig, [0.02, 0.175, 0.46, 0.68], zm, za, zg, Z100_LEVELS, 16, ANOM_LABEL.format("m"), "Height anomaly")
        _panel(fig, [0.52, 0.175, 0.46, 0.68], zm, tm, tg, TEND_LEVELS, 16, "change over the last 24 h, m",
               "Height change over 24 h")  # fmt: skip

    lab = RR.MODEL_LABEL[model]
    _frame(f"{lab} · 100 hPa height: {valid:%a %-d %b %HZ} (day {(valid - init).days})",
           f"Run {init:%Y-%m-%d %HZ} · {_how(n, '16 dam')}", CREDIT[model], out, draw)  # fmt: skip


def z100_maps(model: str, init: pd.Timestamp, z, az) -> None:
    """Each day 1-15: the 100 hPa height anomaly and 24 h change (ensemble means, gated; the control as it is)."""
    d = ANIM / f"z100_{model}"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.webp"):
        old.unlink()
    frames = []
    for k in range(1, len(LEADS)):
        valid = init + pd.Timedelta(hours=LEADS[k])
        za, zg = agreed(az[:, k])
        tm, tg = agreed(z[:, k] - z[:, k - 1])
        z100_frame(model, init, valid, z.shape[0], z[:, k].mean(0) / 10.0, za, zg, tm, tg, d / f"D{k:02d}.webp")
        frames.append(
            {"file": f"D{k:02d}.webp", "date": f"{valid:%Y-%m-%d}", "label": f"Day {k} · {valid:%a %-d %b %HZ}"}
        )
    manifest(f"z100_{model}", init, f"100 hPa height, {RR.MODEL_LABEL[model]}", frames)
    print(f"  {len(frames)} 100 hPa frames -> {d}", flush=True)


def _vortices(fig, pos, z, states, title) -> None:
    """Every member's vortex: its contour at the split level of z (member, CLAT, CLON), coloured by its shape that
    day (vortex_shape.py), the splits drawn last."""
    import cartopy.crs as ccrs
    import house
    import matplotlib.pyplot as plt
    import vortex_shape as VS
    import vortex_winds as VW
    from matplotlib.lines import Line2D

    pc = ccrs.PlateCarree()
    ax = fig.add_axes(pos, projection=ccrs.NorthPolarStereo(central_longitude=0))
    ax.set_extent([-180, 180, CLAT[0] + 0.5, 90], crs=pc)
    VW.circular_boundary(ax)
    lon = np.append(CLON, 360.0)
    lw = 1.8 if len(z) == 1 else 0.8
    for i in sorted(range(len(z)), key=lambda i: (states[i] == 2, states[i] == 1)):
        f = _pole(z[i])
        ax.contour(lon, CLAT, np.concatenate([f, f[:, :1]], axis=1), levels=[VS.EDGE - VS.SPLIT_OFFSET],
                   colors=[VS.LINE_COLOUR[VS.STATES[states[i]]]], linewidths=lw, transform=pc, zorder=3)  # fmt: skip
    house.coasts(ax)
    gl = ax.gridlines(linewidth=0.3, color="#8a8a8a", alpha=0.5, zorder=5)
    gl.ylocator = plt.FixedLocator([30, 45, 60, 75])
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
    counts = [(k, int((states == VS.STATES.index(k)).sum())) for k in VS.STATES]
    handles = [Line2D([], [], color=VS.LINE_COLOUR[k], lw=2) for k, c in counts if c]
    labels = [f"{VS.STATE_LABEL[k]}: {c}" for k, c in counts if c]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(pos[0] + pos[2] / 2, pos[1] - 0.012), ncol=2,
               fontsize=8.5, frameon=False)  # fmt: skip


def t10_frame(model, init, valid, n, zm, ta, tg, z, states, out: Path) -> None:
    """Two polar panels at 10 hPa: the temperature anomaly shaded under the height (zm, dam), and every member's
    vortex."""

    def draw(fig):
        _panel(fig, [0.02, 0.175, 0.46, 0.68], zm, ta, tg, T10_LEVELS, 24, ANOM_LABEL.format("K"),
               "Temperature anomaly")  # fmt: skip
        _vortices(fig, [0.52, 0.175, 0.46, 0.68], z, states, "The vortex" if n == 1 else "Every member's vortex")

    lab = RR.MODEL_LABEL[model]
    _frame(f"{lab} · 10 hPa temperature and the vortex: {valid:%a %-d %b %HZ} (day {(valid - init).days})",
           f"Run {init:%Y-%m-%d %HZ} · {_how(n, '24 dam')}", CREDIT[model], out, draw)  # fmt: skip


def t10_maps(model: str, init: pd.Timestamp, at, z, shape: dict) -> None:
    """Each day 0-15: the 10 hPa temperature anomaly (the ensemble mean, gated; a single run as it is) under the mean
    height, and every member's vortex."""
    d = ANIM / f"t10_{model}"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.webp"):
        old.unlink()
    frames = []
    for k in range(len(LEADS)):
        valid = init + pd.Timedelta(hours=LEADS[k])
        ta, tg = agreed(at[:, k])
        t10_frame(model, init, valid, z.shape[0], z[:, k].mean(0) / 10.0, ta, tg, z[:, k], shape["state"][:, k],
                  d / f"D{k:02d}.webp")  # fmt: skip
        frames.append(
            {"file": f"D{k:02d}.webp", "date": f"{valid:%Y-%m-%d}", "label": f"Day {k} · {valid:%a %-d %b %HZ}"}
        )
    manifest(f"t10_{model}", init, f"10 hPa temperature and the vortex, {RR.MODEL_LABEL[model]}", frames)
    print(f"  {len(frames)} 10 hPa frames -> {d}", flush=True)


def member_sheets(model: str, init: pd.Timestamp, kept, z, az, shape: dict, lower: dict, indices: dict) -> None:
    """Each day 0-15: every member's 10 hPa height and its anomaly, a stamp each (member_sheets.py). `kept` are the
    rows of the model's members drawn: its control first, but for IFS-ENS, whose files hold the perturbed members only."""
    import member_sheets as MS

    first = 1 if model == "ifs" else 0
    names = ["Control" if i + first == 0 else str(i + first) for i in kept]
    rid = f"z10m_{model}"
    frames = MS.sheets(rid, RR.MODEL_LABEL[model], init, LEADS, z, az, CLAT, CLON, CREDIT[model], ANIM, names,
                       shape["state"], lower=lower, indices=indices)  # fmt: skip
    manifest(rid, init, f"Every member's 10 hPa height, {RR.MODEL_LABEL[model]}", frames)


def combined(product: str, panels, title: str, out: Path, max_age_days: float = 2.0) -> Path | None:
    """Every model's newest run from the records: the members' mean and 10-90 % band, the single runs dashed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()

    newest = {m: rs[-1] for m in (*ENSEMBLES, *SINGLE) if (rs := RR.runs(product, m))}
    if not newest:
        return None
    t1 = max(pd.Timestamp(r["init"]) for r in newest.values())
    newest = {m: r for m, r in newest.items() if t1 - pd.Timestamp(r["init"]) <= pd.Timedelta(days=max_age_days)}
    note = textwrap.fill(f"Each model's members' mean and 10–90 % range, the single runs dashed, each labelled with "
                         f"its run. {NOTE[panels]}", 190)  # fmt: skip
    extra = 0.16 * max(note.count("\n") - 1, 0)  # inches: the note's lines past two
    fig, H, axes = _panels(plt, panels)
    H += extra
    fig.set_figheight(H)
    for ax, (key, name, unit) in zip(axes, panels):
        for m, r in newest.items():
            mean = RR.series(r, key)
            col = RR.MODEL_COLOUR[m]
            lab = f"{RR.MODEL_LABEL[m]} {pd.Timestamp(r['init']):%-d %b %HZ}"
            if m in SINGLE:
                ax.plot(mean.index, mean.values, color="#1f1f1f" if m == "hres" else col, lw=1.6, ls="--", zorder=6,
                        label=lab)  # fmt: skip
                continue
            ax.fill_between(mean.index, RR.series(r, key, "p10"), RR.series(r, key, "p90"), color=col, alpha=0.13, lw=0)
            ax.plot(mean.index, mean.values, color=col, lw=2.4, zorder=5, label=f"{lab}, {r['members']} members")
        ax.set_title(f"{name}: anomaly from ERA5 1991–2020" if unit != "sd" else name, fontsize=11, fontweight="bold",
                     loc="left")  # fmt: skip
        _style(ax, unit if unit != "sd" else "sd of the daily index")
    fig.suptitle(f"Every model's newest run · {title}", fontsize=13.5, fontweight="bold",
                 x=0.07, ha="left", y=1 - 0.123 / H)  # fmt: skip
    fig.text(0.07, 1 - 0.451 / H, SUBTITLE[panels].split(" · ", 1)[1], fontsize=9.5, color="0.25")
    fig.text(0.07, 0.066 / H, note, fontsize=8, color="#6f6b64", linespacing=1.4)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8.5, loc="lower center",
               bbox_to_anchor=(0.53, (0.426 + extra) / H), ncol=4, frameon=False)  # fmt: skip
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - 0.984 / H, bottom=(1.23 + extra) / H, hspace=0.32)
    house.clear(fig, 105)
    fig.savefig(out, dpi=105, facecolor="white", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)
    print(f"wrote {out}", flush=True)
    return out


CAP_TITLE = "the troposphere under the polar vortex"
TELE_TITLE = "the Arctic and North Atlantic Oscillations"
NAO_TITLE = "the NAO by its definitions and Greenland blocking"


def run(model: str, date: str, hh: str, figures: bool = True) -> int:
    init = pd.Timestamp(f"{date} {hh}:00")
    N = Normals()
    load = {"aifs": load_aifs, "aifs1": load_aifs1, "ifs": load_ifs}.get(model) or (
        lambda d, h: load_strat_ens(model, d, h)
    )
    got = load(date, hh)
    if not got:
        print(f"::warning::{model} {date} {hh}Z: nothing on the mirror to draw", flush=True)
        return 1
    import descent_watch as DW
    import vortex_shape as VS

    done, ctrls, shapes = {}, {}, {}
    for m, raw in got.items():
        full = np.logical_and.reduce([np.isfinite(x).all((1, 2, 3)) for x in raw.values()])  # every lead, field
        fields = {f: x[full] for f, x in raw.items()}
        A, valid = anomalies(init, fields, N)
        cp, tc = caps(A, N), teleconnections(A, valid)
        print(f"  {RR.MODEL_LABEL[m]}: {full.sum()} members; cap {np.nanmean(cp['msl'][:, 0]):+.1f} hPa, "
              f"{np.nanmean(cp['z500'][:, 0]):+.0f} m at the start, {np.nanmean(cp['msl'][:, 6:]):+.1f} hPa, "
              f"{np.nanmean(cp['z500'][:, 6:]):+.0f} m days 6-15; AO {np.nanmean(tc['ao'][:, 0]):+.2f} -> "
              f"{np.nanmean(tc['ao'][:, 6:]):+.2f}, NAO {np.nanmean(tc['nao'][:, 0]):+.2f} -> {np.nanmean(tc['nao'][:, 6:]):+.2f}",
              flush=True)  # fmt: skip
        record("polarcap", m, init, cp, valid)
        record("telecon", m, init, tc, valid)
        record("nao", m, init, {k: tc[k] for k, _, _ in NAO_PANELS}, valid)
        if "z100" in fields and figures:
            z100_maps(m, init, fields["z100"], A["z100"])
        if "z10" in fields:
            shapes[m] = vs = VS.shape(fields["z10"], CLAT, CLON)
            share = [f"{100 * (vs['state'][:, k] == 2).mean():.0f}" for k in (0, 5, 10, 15)]
            print(f"  {RR.MODEL_LABEL[m]}: vortex split in {'/'.join(share)} % of members on days 0/5/10/15, on any "
                  f"day 1-15 in {VS.any_split(vs):.0%}", flush=True)  # fmt: skip
            record("vshape", m, init, VS.series(vs), valid, {"anysplit": round(VS.any_split(vs), 3)})
            if "t10" in fields and figures:
                t10_maps(m, init, A["t10"], fields["z10"], vs)
            if figures and m not in SINGLE:
                try:  # the other figures stand whatever becomes of the sheets
                    lower = {lev: (fields[f], (fields[f] - A[f]).mean(0), CLAT, CLON)
                             for lev, f in ((100, "z100"), (500, "z500"), ("msl", "msl"), ("t2m", "t2m")) if f in fields}  # fmt: skip
                    lower["msl"] += (N.orog > MAP_HIGH,)
                    member_sheets(
                        m,
                        init,
                        np.flatnonzero(full),
                        fields["z10"],
                        A["z10"],
                        vs,
                        lower,
                        {k: tc[k] for k in ("ao", "nao")},
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"::warning::{m}: the member sheets failed ({e!r})", flush=True)
        if m in SINGLE:
            ctrls[m] = {**{k: v[0] for k, v in cp.items()}, **{k: v[0] for k, v in tc.items()}}
        else:
            done[m] = (fields, A, cp, tc, valid)
            try:  # the polar-cap figures stand whatever becomes of the watch
                if figures:
                    DW.ring(m, init, valid, A, CLAT, CLON, N.orog < HIGH, cap, agreed, CREDIT[m])
            except Exception as e:  # noqa: BLE001
                print(f"::warning::{m}: the descent watch's ring failed ({e!r})", flush=True)
    if not figures:
        return 0
    for m, (fields, A, cp, tc, valid) in done.items():
        c = ctrls.get(CONTROL.get(m))
        plumes(m, init, valid, cp, CAP_PANELS, CAP_TITLE, c, OUT / f"polarcap_{m}.webp")
        plumes(m, init, valid, tc, TELE_PANELS, TELE_TITLE, c, OUT / f"telecon_{m}.webp")
        plumes(m, init, valid, tc, NAO_PANELS, NAO_TITLE, c, OUT / f"nao_{m}.webp")
        maps(m, init, fields["msl"], fields["z500"], A["msl"], A["z500"], N)
        if m in shapes:
            cm = CONTROL.get(m)
            cs = {**shapes[cm], "model": cm} if cm in shapes else None
            VS.members(m, init, shapes[m], cs, CREDIT[m], OUT / f"vshape_{m}.webp")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=(*ENSEMBLES, "aifs1"))
    ap.add_argument("--date")
    ap.add_argument("--time")
    ap.add_argument("--combined", action="store_true", help="every model's newest run from the records")
    ap.add_argument("--record-only", action="store_true", help="the run into the records, no figures (a backfill)")
    a = ap.parse_args()
    if a.combined:
        combined("polarcap", CAP_PANELS, CAP_TITLE, OUT / "polarcap_models.webp")
        combined("telecon", TELE_PANELS, TELE_TITLE, OUT / "telecon_models.webp")
        combined("nao", NAO_PANELS, NAO_TITLE, OUT / "nao_models.webp")
        return 0
    if not (a.model and a.date and a.time):
        ap.error("--model, --date and --time are required (or --combined)")
    return run(a.model, a.date, f"{int(a.time):02d}", figures=not a.record_only)


if __name__ == "__main__":
    raise SystemExit(main())
