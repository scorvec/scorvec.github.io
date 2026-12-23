#!/usr/bin/env python3
"""GEFS and GEPS for the days 1-15 stratosphere products: one shared fetch per model per cycle, reduced on the way in
to exactly what each product reads, so no product downloads a field another has already pulled.

THE MODELS
  gefs  NOAA GEFS, control gec00 + 30 perturbed members, 0.5 deg, every message byte-ranged from NOAA's S3 bucket
        (noaa-gefs-pds) through its .idx file - the site rule for NOAA models: the pgrb2a files, and the pgrb2b files
        for what they lack (the heights at 7, 5, 3, 2 and 1 hPa). Every cycle reaches 384 h.
  geps  ECCC GEPS, control + 20 perturbed members, 0.5 deg, the MSC Datamart's raw `allmbrs` GRIBs (one file per
        variable, level and step, all 21 members in it) through scripts/geps/datamart.py (the site's honest User-Agent,
        retries, the fetch ledger), cached under strat_maps.DL with the names nh_vortex and strat_maps use, so a job
        that runs both downloads each file once. The 00Z and 12Z cycles reach 384 h. Its isobaric levels stop at 10 hPa
        and carry only 50 and 10 hPa above 100 hPa (index probed 2026-10-20: HGT at 11 levels 1000..10 hPa, TMP at 10,
        UGRD/VGRD at 12), which is why the E-P flux and the upper-stratosphere products have no GEPS: the flux's
        divergence needs the stratosphere resolved in the vertical, and the upper stratosphere lies above 10 hPa.

THE PARTS (fetch only what the caller needs; the job that runs every product fetches them all at once)
  vortex  daily 0-384 h      UGRD 10/100, HGT 100,    u60 (member, lead, 2) zonal-mean u at 60N, 10 and 100 hPa;
                             TMP 10                   zcap (member, lead) 65-90N height at 100 hPa; t10 (member,
                                                       lead, 2) the 10 hPa cap temperature and gradient
                                                       (nh_vortex.polar_t)                                nh_vortex
  drip    daily 0-360 h      HGT at the drip levels   caps (member, lead, level) 65-90N height  forecast_drip --cache
                             (GEFS 16 to 1 hPa, GEPS 11 to 10 hPa)
  flux    daily 0-360 h      VGRD 100, TMP 100        flux_tot/_k1/_k2 (member, lead, lat) 100 hPa [v'T'] by latitude
                                                       (heatflux100.fluxes: per member, waves 1-72)   heatflux100_ext
                                                       flux_sib/_can (member, lead) v*T* over Siberia / Canada
                                                       (heatflux100.regional: the regional reflection index)
  fluxmap 12-hourly 0-360 h  VGRD 100, TMP 100        flux_map (member, lead, lat, lon) v*T* on polarcap.py's
                                                       cells (heatflux_map.cells)                     heatflux100_ext
  waves   daily 0-360 h      HGT 500/100/10           zwave (member, lead, level, lat, lon) on 1 deg       wave_maps
  winds   12-hourly 0-360 h  UGRD, VGRD, HGT 10/100   wind (lead, level, u|v|gh, lat, lon) ensemble mean, 0.5 deg,
                                                       step 0 the CONTROL (the analysis)                 vortex_winds
  polarcap daily 0-360 h     PRMSL, HGT 500, 100, 10, pc_msl (hPa), pc_z500, pc_z100, pc_z10, pc_t10 (K), pc_t2m (deg C)
                             TMP 10, TMP 2 m          (member, lead, lat, lon) on polarcap.py's 1.5 deg cells, 19.5-90N (cell
                                                       means)                                             polarcap
  omega   daily 0-360 h      VGRD, TMP at 17 levels   om_cap, om_res (member, lead, level) the polar cap's Eulerian
          (GEFS only)        850..1 hPa               descent from continuity and its residual descent, from v and T
                                                       on the cap's edge (polar_descent.edge_step)       polar_descent
Members are kept whole only on 1 deg for the wave maps and on 1.5 deg for the polar cap; everything else is reduced as
each step arrives.
The reductions of one cycle sit in data/strat_ens/{model}_{YYYYMMDDHH}.npz (control = member 0).

    python strat_ens.py fetch --model gefs --date 20261020 --time 00   # every part
    python strat_ens.py fetch --model geps --date 20261020 --time 00 --parts flux,drip
    python strat_ens.py fetch --model geps --date 20261021 --time 12 --skip-shown   # nothing when main shows it
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before xarray/eccodes)
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import geosfp_cap as FP
import polar_descent as PD
import polarcap as PC

DATA = HERE / "data" / "strat_ens"
MODELS = {"gefs": "GEFS", "geps": "GEPS"}
# the drip's levels: GEFS 925 ... 1 hPa (15; above 10 hPa from its pgrb2b files), GEPS 925 ... 10 hPa (10)
LEV_DRIP = {
    "gefs": tuple(int(x) for x in FP.LEVELS if x < 1000),
    "geps": tuple(int(x) for x in FP.LEVELS if 10 <= x < 1000),
}
LEV_WAVE = (500, 100, 10)  # wave_maps.LEVELS
LEV_WIND = (10, 100)  # vortex_winds.LEVELS
LEADS_DAILY = tuple(range(0, 361, 24))  # the days 1-15 products: analysis + 15 days
LEADS_VORTEX = tuple(range(0, 385, 24))  # nh_vortex shows every ensemble to its end (day 16)
LEADS_12H = tuple(range(0, 361, 12))  # the vortex-wind and heat-flux map loops
PARTS = ("vortex", "drip", "flux", "fluxmap", "waves", "winds", "polarcap", "omega")
MODEL_PARTS = {"gefs": PARTS, "geps": tuple(p for p in PARTS if p != "omega")}  # GEPS: v and T at 11 levels only
# the arrays each part keeps (the last one decides which members are complete) and the members a part needs
PART_KEYS = {
    "vortex": ("u60", "t10", "zcap"),
    "drip": ("caps",),
    "flux": ("flux_sib", "flux_can", "flux_tot", "flux_k1", "flux_k2"),
    "fluxmap": ("flux_map",),
    "waves": ("zwave",),
    "winds": ("wind_n", "wind"),
    "polarcap": ("pc_msl", "pc_t2m", "pc_z100", "pc_z10", "pc_t10", "pc_z500"),
    "omega": ("om_n", "om_res", "om_cap"),
}
FLOOR = {"gefs": 16, "geps": 11}  # of 31 and 21
EVERY_H = {"gefs": 6, "geps": 12}  # hours between cycles: GEFS runs at 00, 06, 12 and 18Z, GEPS at 00 and 12Z
LAT = np.arange(90.0, -90.0 - 1e-6, -0.5)  # both models' 0.5 deg grid, north to south
LON = np.arange(0.0, 360.0 - 1e-6, 0.5)  # from 0 E
GEFS_S3 = "https://noaa-gefs-pds.s3.amazonaws.com"
GEFS_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]


def need(parts, L: int, model: str) -> set[tuple[str, int | str]]:
    """{(variable, level hPa, or "msl" or "2m")} the given parts read at lead L hours."""
    out = set()
    if "vortex" in parts and L in LEADS_VORTEX:
        out |= {("UGRD", 10), ("UGRD", 100), ("HGT", 100), ("TMP", 10)}
    if "drip" in parts and L in LEADS_DAILY:
        out |= {("HGT", lev) for lev in LEV_DRIP[model]}
    if "flux" in parts and L in LEADS_DAILY:
        out |= {("VGRD", 100), ("TMP", 100)}
    if "fluxmap" in parts and L in LEADS_12H:
        out |= {("VGRD", 100), ("TMP", 100)}
    if "waves" in parts and L in LEADS_DAILY:
        out |= {("HGT", lev) for lev in LEV_WAVE}
    if "winds" in parts and L in LEADS_12H:
        out |= {(v, lev) for v in ("UGRD", "VGRD", "HGT") for lev in LEV_WIND}
    if "polarcap" in parts and L in LEADS_DAILY:
        out |= {("PRMSL", "msl"), ("TMP", "2m"), ("HGT", 500), ("HGT", 100), ("HGT", 10), ("TMP", 10)}
    if "omega" in parts and L in LEADS_DAILY:
        out |= {(v, lev) for v in ("VGRD", "TMP") for lev in PD.LEVELS_GEFS}
    return out


def leads_for(parts, model: str) -> list[int]:
    return sorted({L for L in (*LEADS_VORTEX, *LEADS_12H) if need(parts, L, model)})


def path(model: str, date: str, hh: str) -> Path:
    return DATA / f"{model}_{date}{hh}.npz"


# ---------------------------------------------------------------------------------------------------------- GEFS ---
def _gefs_lib():
    sys.path.insert(0, str(REPO / "scripts" / "gefs"))
    import gefs_reforecast as R  # .idx parsing, byte ranges, decoding (north-to-south)

    return R


def gefs_url(date: str, hh: str, mem: str, L: int, ab: str = "a") -> str:
    """A member's pgrb2a file (the common fields) or pgrb2b file (the rest, among them the heights above 10 hPa)."""
    return f"{GEFS_S3}/gefs.{date}/{hh}/atmos/pgrb2{ab}p5/{mem}.t{hh}z.pgrb2{ab}.0p50.f{L:03d}"


def gefs_ready(date: str, hh: str, last_h: int = 384) -> bool:
    """True when the last perturbed member's last step is on S3."""
    try:
        _gefs_lib().get(gefs_url(date, hh, GEFS_MEMBERS[-1], last_h) + ".idx")
        return True
    except Exception:  # noqa: BLE001
        return False


def gefs_step(date: str, hh: str, L: int, want: set, workers: int = 32) -> dict:
    """{member index: {(var, lev): (lat, lon) float32}} for one lead (lev as need()'s), each field from the pgrb2a
    file, or the pgrb2b file when the a file has not got it; a member missing any field is left out."""
    R = _gefs_lib()
    step = "anl" if L == 0 else f"{L} hour fcst"

    def one(mi):
        idx = {}
        out = {}
        for var, lev in sorted(want, key=str):
            level = {"msl": "mean sea level", "2m": "2 m above ground"}.get(lev, f"{lev} mb")
            for ab in ("a", "b"):
                url = gefs_url(date, hh, GEFS_MEMBERS[mi], L, ab)
                if ab not in idx:
                    try:
                        idx[ab] = R.index(url)
                    except Exception:  # noqa: BLE001  (not on S3: the member is left out of this step)
                        return mi, None
                hit = [e for e in idx[ab] if e[4] == var and e[2] == level and e[3] == step]
                if hit:
                    out[(var, lev)] = R.decode(R.get(url, (hit[0][0], hit[0][1]))).astype("float32")
                    break
            else:
                return mi, None
        return mi, out

    with ThreadPoolExecutor(workers) as ex:
        return {mi: o for mi, o in ex.map(one, range(len(GEFS_MEMBERS))) if o is not None}


# ---------------------------------------------------------------------------------------------------------- GEPS ---
def geps_ready(date: str, hh: str, last_h: int = 384) -> bool:
    import strat_maps as sm

    return sm.datamart.exists(sm.GEPS.format(d=date, c=hh, v="HGT", lev=10, L=last_h))


def _messages(f: Path) -> dict:
    """{member: (lat, lon) float32 on LAT x LON} from one allmbrs GRIB (control = perturbationNumber 0)."""
    import eccodes

    out = {}
    with open(f, "rb") as fh:
        while True:
            gid = eccodes.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                nj, ni = eccodes.codes_get(gid, "Nj"), eccodes.codes_get(gid, "Ni")
                v = eccodes.codes_get_values(gid).reshape(nj, ni).astype("float32")
                la0 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                lo0 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                try:
                    num = int(eccodes.codes_get(gid, "perturbationNumber"))
                except Exception:  # noqa: BLE001  (a control message may carry none)
                    num = 0
            finally:
                eccodes.codes_release(gid)
            if (nj, ni) != (LAT.size, LON.size):
                raise ValueError(f"{f.name}: grid {nj}x{ni}, expected {LAT.size}x{LON.size}")
            if la0 < 0:  # south to north: flip to 90 -> -90
                v = v[::-1]
            out[num] = np.roll(v, round(lo0 / 0.5), axis=-1)  # column j at j x 0.5 deg E
    return out


def geps_step(date: str, hh: str, L: int, want: set) -> dict:
    """{member: {(var, lev): (lat, lon)}} for one lead from the Datamart files (cached in strat_maps.DL); empty when
    any file of the step is missing."""
    import strat_maps as sm

    def one(vl):
        f = sm.fetch(date, hh, vl[0], vl[1], L)
        return vl, (_messages(f) if f is not None else None)

    per = {}
    with ThreadPoolExecutor(sm.datamart.WORKERS) as ex:  # polite: the Datamart is a shared public service
        for vl, msgs in ex.map(one, sorted(want, key=str)):
            if msgs is None:
                return {}
            for num, v in msgs.items():
                per.setdefault(num, {})[vl] = v
    return {m: d for m, d in per.items() if len(d) == len(want)}


# -------------------------------------------------------------------------------------------------------- reduce ---
def cap(field: np.ndarray) -> float:
    """65-90N cos-weighted mean of the zonal mean (forecast_drip.cap_of, nh_vortex.cap_mean)."""
    m = LAT >= 65.0
    w = np.cos(np.deg2rad(LAT[m]))
    return float((np.nanmean(field[m], axis=-1) * w).sum() / w.sum())


def _empty(key: str, nmem: int, model: str) -> np.ndarray:
    if key == "wind_n":
        return np.zeros(len(LEADS_12H), "int16")
    if key == "om_n":
        return np.zeros(len(LEADS_DAILY), "int16")
    if key in ("flux_sib", "flux_can"):
        return np.full((nmem, len(LEADS_DAILY)), np.nan, "float32")
    if key in ("flux_tot", "flux_k1", "flux_k2"):
        return np.full((nmem, len(LEADS_DAILY), LAT.size), np.nan, "float32")
    shape = {
        "u60": (nmem, len(LEADS_VORTEX), 2),
        "t10": (nmem, len(LEADS_VORTEX), 2),
        "zcap": (nmem, len(LEADS_VORTEX)),
        "caps": (nmem, len(LEADS_DAILY), len(LEV_DRIP[model])),
        "zwave": (nmem, len(LEADS_DAILY), len(LEV_WAVE), LAT.size // 2 + 1, LON.size // 2),
        "wind": (len(LEADS_12H), len(LEV_WIND), 3, LAT.size, LON.size),
        "flux_map": (nmem, len(LEADS_12H), PC.CLAT.size, PC.CLON.size),
        "pc_msl": (nmem, len(LEADS_DAILY), PC.CLAT.size, PC.CLON.size),
        "pc_t2m": (nmem, len(LEADS_DAILY), PC.CLAT.size, PC.CLON.size),
        "pc_z500": (nmem, len(LEADS_DAILY), PC.CLAT.size, PC.CLON.size),
        "pc_z100": (nmem, len(LEADS_DAILY), PC.CLAT.size, PC.CLON.size),
        "pc_z10": (nmem, len(LEADS_DAILY), PC.CLAT.size, PC.CLON.size),
        "pc_t10": (nmem, len(LEADS_DAILY), PC.CLAT.size, PC.CLON.size),
        "om_cap": (nmem, len(LEADS_DAILY), len(PD.LEVELS_GEFS)),
        "om_res": (nmem, len(LEADS_DAILY), len(PD.LEVELS_GEFS)),
    }[key]
    return np.full(shape, np.nan, "float32")


def fetch(model: str, date: str, hh: str, parts=PARTS, workers: int = 32) -> Path:
    """Fetch and reduce the parts not yet in this cycle's file; returns the file. Raises when a step has no member
    complete, or a part ends with fewer complete members than FLOOR."""
    import xarray as xr

    import heatflux100 as HF
    import heatflux_map as HM
    from nh_vortex import polar_t

    dest = path(model, date, hh)
    have = {}
    if dest.exists():
        with np.load(dest) as z:
            have = {k: z[k] for k in z.files}
    todo = [p for p in parts if f"done_{p}" not in have and p in MODEL_PARTS[model]]
    if not todo:
        return dest
    nmem = len(GEFS_MEMBERS) if model == "gefs" else 21
    acc = {k: _empty(k, nmem, model) for p in todo for k in PART_KEYS[p]}
    j60 = int(np.argmin(np.abs(LAT - 60.0)))
    t0, nbytes = time.time(), 0
    for L in leads_for(todo, model):
        want = need(todo, L, model)
        got = gefs_step(date, hh, L, want, workers) if model == "gefs" else geps_step(date, hh, L, want)
        if not got:
            raise SystemExit(f"{MODELS[model]} {date} {hh}Z: no member complete at +{L} h")
        ms = sorted(got)
        nbytes += sum(a.nbytes for d in got.values() for a in d.values())
        if "vortex" in todo and L in LEADS_VORTEX:
            i = LEADS_VORTEX.index(L)
            for m in ms:
                acc["u60"][m, i] = [got[m][("UGRD", lev)][j60].mean() for lev in (10, 100)]
                acc["t10"][m, i] = polar_t(got[m][("TMP", 10)].mean(-1), LAT)
                acc["zcap"][m, i] = cap(got[m][("HGT", 100)])
        if L in LEADS_DAILY:
            i = LEADS_DAILY.index(L)
            if "drip" in todo:
                for m in ms:
                    acc["caps"][m, i] = [cap(got[m][("HGT", lev)]) for lev in LEV_DRIP[model]]
            if "waves" in todo:
                for m in ms:
                    acc["zwave"][m, i] = [got[m][("HGT", lev)][::2, ::2] for lev in LEV_WAVE]
            if "polarcap" in todo:
                for m in ms:
                    acc["pc_msl"][m, i] = PC.coarse(got[m][("PRMSL", "msl")] / 100.0, LAT, LON)
                    acc["pc_t2m"][m, i] = PC.coarse(got[m][("TMP", "2m")] - 273.15, LAT, LON)
                    acc["pc_z500"][m, i] = PC.coarse(got[m][("HGT", 500)], LAT, LON)
                    acc["pc_z100"][m, i] = PC.coarse(got[m][("HGT", 100)], LAT, LON)
                    acc["pc_z10"][m, i] = PC.coarse(got[m][("HGT", 10)], LAT, LON)
                    acc["pc_t10"][m, i] = PC.coarse(got[m][("TMP", 10)], LAT, LON)
            if "omega" in todo:
                edge = np.abs(LAT - PD.PHI0) <= 0.3  # the rows on the polar cap's edge
                v, t = (
                    np.stack([[got[m][(x, lev)][edge] for lev in PD.LEVELS_GEFS] for m in ms]) for x in ("VGRD", "TMP")
                )
                r = PD.edge_step(v, t, LAT[edge], PD.LEVELS_GEFS)
                acc["om_cap"][ms, i], acc["om_res"][ms, i], acc["om_n"][i] = r["cap"], r["res"], len(ms)
            if "flux" in todo:
                vt = [
                    xr.DataArray(
                        np.stack([got[m][(var, 100)] for m in ms])[:, None],
                        dims=("number", "step", "latitude", "longitude"),
                        coords={"latitude": LAT},
                    )
                    for var in ("VGRD", "TMP")
                ]
                _, f = HF.fluxes(*vt)  # per member, waves 1-72
                for k in ("tot", "k1", "k2"):
                    acc[f"flux_{k}"][ms, i] = f[k][:, 0]
                reg = HF.regional(LAT, LON, vt[0].values[:, 0], vt[1].values[:, 0])  # Siberia and Canada v*T*
                for k in HF.REGIONS:
                    acc[f"flux_{k}"][ms, i] = reg[k]
        if "fluxmap" in todo and L in LEADS_12H:
            v, t = (np.stack([got[m][(x, 100)] for m in ms]) for x in ("VGRD", "TMP"))
            acc["flux_map"][ms, LEADS_12H.index(L)] = HM.cells(LAT, LON, v, t)
        if "winds" in todo and L in LEADS_12H:
            i = LEADS_12H.index(L)
            if L == 0 and 0 not in got:
                raise SystemExit(f"{MODELS[model]} {date} {hh}Z: no control at the analysis step")
            use = [0] if L == 0 else ms  # step 0: the control IS the analysis; the members' mean smooths it
            for li, lev in enumerate(LEV_WIND):
                for fi, var in enumerate(("UGRD", "VGRD", "HGT")):
                    acc["wind"][i, li, fi] = np.mean([got[m][(var, lev)] for m in use], axis=0)
            acc["wind_n"][i] = len(use)
        print(
            f"  {MODELS[model]} {date} {hh}Z +{L:03d} h: {len(ms)} members x {len(want)} fields "
            f"({time.time() - t0:.0f} s, {nbytes / 1e9:.1f} GB decoded)",
            flush=True,
        )
    for p in todo:
        if p == "winds":
            continue
        a = acc[PART_KEYS[p][-1]]
        if not np.isfinite(a).any(axis=tuple(k for k in range(a.ndim) if k != 1)).all():
            raise SystemExit(f"{MODELS[model]} {date} {hh}Z {p}: a lead with no member")
        n = int(_complete(a).sum())
        if n < FLOOR[model]:
            raise SystemExit(f"{MODELS[model]} {date} {hh}Z {p}: only {n} complete members")
    out = {**have, **acc, **{f"done_{p}": np.array(True) for p in todo}}
    out.update(
        model=np.array(model),
        init=np.array(f"{date}{hh}"),
        lat=LAT,
        lon=LON,
        leads_daily=np.array(LEADS_DAILY),
        leads_vortex=np.array(LEADS_VORTEX),
        leads_12h=np.array(LEADS_12H),
        lev_drip=np.array(LEV_DRIP[model]),
        lev_wave=np.array(LEV_WAVE),
        lev_wind=np.array(LEV_WIND),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".part.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dest)
    print(
        f"  {MODELS[model]} {date} {hh}Z: {', '.join(todo)} -> {dest.name} "
        f"({dest.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f} s)",
        flush=True,
    )
    return dest


def load(model: str, date: str, hh: str, parts) -> dict:
    """This cycle's reductions for the parts asked, fetching whatever is missing first."""
    with np.load(fetch(model, date, hh, parts)) as z:
        return {k: z[k] for k in z.files}


def _complete(a: np.ndarray) -> np.ndarray:
    """Per member (the rows of a member-first array): every value present that some member has. A value no member has
    is structural, not missing: the kinematic cap above its top level, the residual below RES_BOTTOM."""
    f = np.isfinite(a.reshape(a.shape[0], -1))
    return (f | ~f.any(axis=0)).all(axis=1)


def complete_members(d: dict, key: str) -> np.ndarray:
    """Indices of the members (rows of a member-first array) with every value of `key` present (_complete)."""
    return np.flatnonzero(_complete(d[key]))


def resolve(model: str, date: str, hh: str, last_h: int = 384, back_h: int = 24) -> tuple[str, str]:
    """The asked-for cycle if it has reached last_h, else the newest of the model's cycles in the back_h hours before
    it that has (strat-ifs.yml passes the IFS-ENS cycle, which GEFS and GEPS normally complete hours before, or with
    only=gefs/geps the model's own newest)."""
    ready = gefs_ready if model == "gefs" else geps_ready
    every = EVERY_H[model]
    t = dt.datetime.strptime(date + hh, "%Y%m%d%H")
    for k in range(back_h // every + 1):
        c = t - dt.timedelta(hours=every * k)
        d, h = c.strftime("%Y%m%d"), c.strftime("%H")
        if ready(d, h, last_h):
            if k:
                print(f"  {MODELS[model]} {date} {hh}Z not complete to {last_h} h; using {d} {h}Z", flush=True)
            return d, h
    raise SystemExit(f"no {MODELS[model]} cycle complete to {last_h} h within {back_h} h of {date} {hh}Z")


def shown(model: str, ref: str = "origin/main") -> str:
    """The cycle (YYYYMMDDHH) that EVERY one of the model's days 1-15 products shows on `ref` (the oldest of them), or
    "" when one has not been published. Read from git, not the checkout: a queued run checks out an older commit."""

    def doc(rel: str) -> dict | None:
        r = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{ref}:{rel}"], check=False, capture_output=True, text=True
        )
        return json.loads(r.stdout) if r.returncode == 0 else None

    got = []
    for rel, key, fmt in (
        (f"assets/sst/data/{model}_drip.json", "init", "%Y-%m-%d %HZ"),
        (f"assets/sst/data/{model}_heatflux100.json", "init", "%Y-%m-%dT%H:%M:%S"),
        (f"assets/sst/anim/heatflux_map_{model}_manifest.json", "ver", "%Y%m%d%H"),
        (f"assets/sst/anim/wave1_maps_{model}_manifest.json", "ver", "%Y%m%d%H"),
        (f"assets/sst/anim/wave2_maps_{model}_manifest.json", "ver", "%Y%m%d%H"),
        (f"assets/sst/anim/vortex_winds_{model}_manifest.json", "ver", "%Y%m%d%H"),
        (f"assets/sst/anim/polarcap_{model}_manifest.json", "ver", "%Y%m%d%H"),
        (f"assets/sst/anim/z100_{model}_manifest.json", "ver", "%Y%m%d%H"),
        (f"assets/sst/anim/t10_{model}_manifest.json", "ver", "%Y%m%d%H"),
    ):
        d = doc(rel)
        if not d or not d.get(key):
            return ""
        got.append(dt.datetime.strptime(d[key], fmt).strftime("%Y%m%d%H"))
    return min(got)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="fetch and reduce one cycle (the asked-for one, or the newest complete before it)")
    f.add_argument("--model", required=True, choices=tuple(MODELS))
    f.add_argument("--date", required=True)
    f.add_argument("--time", required=True)
    f.add_argument("--parts", default=",".join(PARTS))
    f.add_argument("--github-output", action="store_true", help="write the cycle used as <model>_date/_time lines")
    f.add_argument(
        "--skip-shown",
        action="store_true",
        help="fetch nothing (and write <model>_skip=true) when main already shows this cycle in every product",
    )
    a = ap.parse_args()
    parts = [p for p in a.parts.split(",") if p]
    bad = set(parts) - set(PARTS)
    if bad:
        ap.error(f"unknown part(s): {', '.join(sorted(bad))}")
    date, hh = resolve(a.model, a.date, f"{int(a.time):02d}")
    skip = a.skip_shown and shown(a.model) >= f"{date}{hh}"
    if skip:
        print(f"  {MODELS[a.model]} {date} {hh}Z is already on the page in every product; nothing to fetch", flush=True)
    else:
        fetch(a.model, date, hh, parts)
    if a.github_output:
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write(f"{a.model}_date={date}\n{a.model}_time={hh}\n{a.model}_skip={str(skip).lower()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
