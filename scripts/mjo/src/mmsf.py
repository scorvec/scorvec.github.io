#!/usr/bin/env python3
"""Meridional mass streamfunction Ψ(φ,p) from the AIFS-ENS 0-h analysis.

    Ψ(φ,p) = (2π a cosφ / g) ∫_0^p ([v] - <[v]>) dp'     [v] = zonal-mean meridional wind, <.> its column mean
    units 10^10 kg s^-1.  Ψ>0 ⇒ clockwise cell in the (φ,p) plane (northward aloft).

Each cycle's zonal-mean v is appended to a rolling history (HIST, the last MAXN cycles, gaps filled from ERA5). The
loops are drawn elsewhere from it: overturn_hist.py keeps every day's mean for good and draws the analysed 7-day
means, overturn_fc.py the forecasts; both use this module's streamfunction, climatology and cell finder, and draw with
cells_frame.py.

    python src/mmsf.py --date 20260602 --time 00
"""

from __future__ import annotations
import argparse
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ecmwf"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "era5"))
import store as ecmwf  # shared ECMWF download manager
import era5_store  # ARCO-ERA5 gap-fill for outages

LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
A = 6.371e6
G = 9.80665
SCALE = 1e10  # Earth radius, gravity, plot units
REF = Path(__file__).resolve().parent.parent / "data" / "reference"
CLIM = REF / "mmsf_clim_coeffs.nc"  # ERA5 1991-2020 Ψ harmonic coeffs
HIST = REF / "mmsf_vbar_history.nc"  # rolling per-cycle zonal-mean v
MAXN = 120  # frames to keep (≈ 60 days twice-daily)


def download_v(date: str, time: str, dd: Path | None = None) -> Path:
    """0-h analysis meridional wind on the 13 pressure levels (control = analysis at
    t=0), via the shared ECMWF store. Returns the cache path."""
    cyc = ecmwf.Cycle(date, time)
    return ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", "cf", "v", "pl", tuple(LEVELS), (0,)))


def streamfunction(vbar: np.ndarray, p_pa: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Ψ(p,lat) in 10^10 kg/s from zonal-mean v (lev,lat), p ascending (Pa): the mass flux summed down from the top
    level, less the column's net flux spread evenly in pressure, so Ψ is zero at the top and at the bottom level.

    On these levels a column's flux never sums to zero: some lie below the ground, the air above the top one is left
    out, and a model need not conserve mass (AIFS-ENS forecasts leave about twice the residual of IFS-ENS or GEFS).
    Summed downward the residual grows into the lower half of the cells; taking it out is the same as taking the
    column-mean [v] off every level."""
    psi = np.zeros_like(vbar)
    for k in range(1, len(p_pa)):
        dp = p_pa[k] - p_pa[k - 1]
        psi[k] = psi[k - 1] + 0.5 * (vbar[k] + vbar[k - 1]) * dp
    psi -= psi[-1] * ((p_pa - p_pa[0]) / (p_pa[-1] - p_pa[0]))[:, None]
    psi *= 2 * np.pi * A * np.cos(np.deg2rad(lat))[None, :] / G
    return psi / SCALE


def zonal_mean_v(vpath: Path):
    ds = xr.open_dataset(vpath, engine="cfgrib", backend_kwargs={"indexpath": ""})
    v = ds["v"].sortby("isobaricInhPa")
    lat = v.latitude.values
    p_pa = v.isobaricInhPa.values * 100.0
    vbar = v.mean("longitude").values  # (lev, lat)
    return vbar, p_pa, lat


def update_history(vbar, p_pa, lat, valid: datetime) -> xr.DataArray:
    """Append this cycle's zonal-mean v to the rolling history; dedupe + prune to MAXN."""
    cur = xr.DataArray(
        vbar[None],
        dims=("time", "level", "latitude"),
        coords={"time": [pd.Timestamp(valid)], "level": (np.asarray(p_pa) / 100).astype(int), "latitude": lat},
        name="vbar",
    )
    if HIST.exists():
        old = xr.open_dataarray(HIST)
        old = old.sel(time=old.time != np.datetime64(valid))  # drop same cycle on re-run
        da = xr.concat([old, cur], dim="time").sortby("time") if old.time.size else cur
    else:
        da = cur
    da = da.isel(time=slice(-MAXN, None))
    HIST.parent.mkdir(parents=True, exist_ok=True)
    tmp = HIST.with_suffix(".tmp.nc")
    da.to_netcdf(tmp)
    tmp.replace(HIST)
    return da


def backfill_history_gaps(hist: xr.DataArray) -> xr.DataArray:
    """Fill missing 12Z days in the trailing 30 days of the history from ERA5
    (ARCO), so pipeline outages don't stall the weekly-mean frames: after a
    multi-day gap no trailing window spans the required ~week and the newest
    emitted frame freezes at the last dense stretch. ERA5 lags ~5 days; days
    ARCO hasn't published yet come back all-NaN and are simply skipped."""
    t = pd.to_datetime(hist.time.values)
    end = t.max().normalize()
    have_days = {x.normalize() for x in t}
    days = pd.date_range(end - pd.Timedelta(days=30), end, freq="D")
    lat = hist.latitude.values
    added = 0
    for day in days:
        if day in have_days:
            continue
        stamp = day + pd.Timedelta(hours=12)
        try:
            v = era5_store.get_v(stamp, LEVELS)
        except Exception as e:  # noqa: BLE001
            print(f"  gap-fill {stamp:%Y-%m-%d}: ERA5 unavailable ({repr(e)[:60]})")
            continue
        if bool(np.isnan(v.values).all()):  # ARCO NaN padding: not published yet
            continue
        vbar = v.mean("longitude").interp(latitude=lat).values
        hist = update_history(vbar, np.asarray(LEVELS, float) * 100.0, lat, stamp.to_pydatetime())
        added += 1
    if added:
        print(f"  gap-fill: appended {added} ERA5 day(s) to the v̄ history")
    return hist


def clim_psi(coeffs: xr.DataArray, doy: float) -> np.ndarray:
    """Evaluate the mean+annual+semiannual Ψ climatology for a common-year day (doycal.noleap_doy) → (lev,lat)."""
    w = 2 * np.pi * doy / 365.25
    basis = np.array([1.0, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    return np.tensordot(basis, coeffs.values, axes=(0, 0))


# ── Hadley-cell strength ────────────────────────────────────────────────────
# The two Hadley cells are the two same-sign Ψ bands either side of the ITCZ
# rising branch, NOT the two hemispheres: in solstice season the winter cell is
# cross-equatorial (right now its core sits ON the equator), so splitting at 0°
# measures the same cell twice. Sign identifies the cell — Ψ>0 is northward flow
# aloft, i.e. sinking to the north = the NORTHERN cell; Ψ<0 = the southern one.
# The band walk is also what keeps the SH Ferrel cell (positive, like the
# northern Hadley cell, and in JJA the stronger of the two) out of the answer.
HAD_LAT = 45.0  # search limit: Ferrel cell cores sit poleward of this
HAD_P = (200.0, 900.0)  # excludes the TOA zero line the integral starts from
# and the shallow surface return flow


def _sign_band(row, j, eps):
    """Index range of the same-sign run of `row` containing j. `eps` is a
    deadband: near-zero wobble does not end a band, a real opposite cell does."""
    s = 1.0 if row[j] >= 0 else -1.0
    a = b = j
    while a > 0 and row[a - 1] * s > -eps:
        a -= 1
    while b < row.size - 1 and row[b + 1] * s > -eps:
        b += 1
    return a, b


def psi_mid(psi, p_hpa):
    """Mid-tropospheric mean Ψ(lat), 300-700 hPa — the smooth single-valued
    profile the cell EDGES are read off. Ψ itself is used for intensity."""
    return psi[(p_hpa >= 300) & (p_hpa <= 700)].mean(axis=0)


def _zero_cross(prof, la, j0, step):
    """Latitude of the first Ψ_mid = 0 crossing walking from index j0 north
    (step=+1) or south (step=-1), linearly interpolated. NaN if the profile
    never changes sign inside the search box (then the cell is unbounded there
    and an edge latitude would be fiction)."""
    s = 1.0 if prof[j0] >= 0 else -1.0
    j = j0
    while 0 <= j + step < prof.size:
        k = j + step
        if prof[k] * s <= 0:
            d = abs(prof[j]) + abs(prof[k])
            f = abs(prof[j]) / d if d else 0.0
            return float(la[j] + f * (la[k] - la[j]))
        j = k
    return float("nan")


def cell_edges(pm, la, core_lat):
    """(equatorward, poleward) edge latitudes of the cell containing core_lat,
    from the mid-tropospheric profile. Returned in south→north order."""
    j0 = int(np.argmin(np.abs(la - core_lat)))
    lo, hi = _zero_cross(pm, la, j0, -1), _zero_cross(pm, la, j0, +1)
    # a crossing sitting on the search boundary is the box edge, not a cell edge
    lim = HAD_LAT - 1.0
    lo = lo if abs(lo) <= lim else float("nan")
    hi = hi if abs(hi) <= lim else float("nan")
    return lo, hi


def hadley_cells(psi, p_hpa, lat):
    """Both Hadley cells of one Ψ field → {'nh': {...}, 'sh': {...}}, values in
    10¹⁰ kg s⁻¹, keyed by the sign convention above (missing cell → None)."""
    o = np.argsort(lat)  # ECMWF grids run 90 → -90
    la = lat[o]
    ml = np.abs(la) <= HAD_LAT
    mp = (p_hpa >= HAD_P[0]) & (p_hpa <= HAD_P[1])
    box = psi[np.ix_(mp, o)][:, ml]  # (lev, lat) inside the search box
    lb, pb = la[ml], p_hpa[mp]
    pm = psi_mid(psi, p_hpa)[o][ml]  # edge profile, same box
    if not np.isfinite(box).any():
        return {"nh": None, "sh": None}

    # Cell profile: the mid-tropospheric mean decides which cell a latitude belongs to, and the
    # column's strongest Ψ of that sign is its strength there. A single level instead loses the
    # summer cell at solstice — it is strong near 400 hPa and ~0 at the winter cell's 600 hPa core
    # level, so the band walk sails straight through it and returns a Ferrel cell. The sign of the
    # column's hardest overturning instead hands the shallow flow that crosses the equator under
    # the winter cell to the summer cell, whose deep part further out then goes unreported.
    sg = np.where(pm >= 0, 1.0, -1.0)
    row = sg * np.max(np.where(np.isfinite(box), box * sg, -np.inf), axis=0)
    row[~np.isfinite(row)] = np.nan
    kj = int(np.nanargmax(np.abs(row)))
    peak = abs(float(row[kj]))
    # deadband: near-zero wobble must not end a band, but keep an absolute
    # floor so a weak Ferrel cell still stops the walk when peak is large.
    eps = min(0.02 * peak, 0.3)
    a, b = _sign_band(row, kj, eps)

    # Which edge of the dominant band is the ITCZ? The one where air RISES.
    # Crossing the ITCZ the two Hadley cells hand over, so Ψ increases northward
    # (dΨ/dφ > 0 = ascent); at the subtropical edge it decreases (descent). A
    # nearest-the-equator rule gets this wrong whenever the summer cell is too
    # weak to stop the walk: the band then runs to the search limit, the
    # subtropical edge looks "nearer", and the companion picked up is the FERREL
    # cell — which shares the summer cell's sign and outweighs it, so the cell
    # is reported at ~25-30 deg in the wrong hemisphere. Ascent settles it, and
    # when neither edge ascends there is genuinely no second cell to report.
    cand = []
    if a > 0 and row[a] - row[a - 1] > 0:
        cand.append((abs(lb[a]), a - 1))
    if b < row.size - 1 and row[b + 1] - row[b] > 0:
        cand.append((abs(lb[b]), b + 1))
    bands = [(a, b)]
    if cand:
        bands.append(_sign_band(row, min(cand)[1], eps))

    out = {"nh": None, "sh": None}
    for i0, i1 in bands:
        sub = np.array(box[:, i0 : i1 + 1], dtype=float)
        bs = 1.0 if row[i0 : i1 + 1][np.nanargmax(np.abs(row[i0 : i1 + 1]))] >= 0 else -1.0
        sub[sub * bs < 0] = np.nan  # never let a leaked Ferrel cell win
        if not np.isfinite(sub).any():
            continue
        vi, vj = np.unravel_index(np.nanargmax(np.abs(sub)), sub.shape)
        val = float(sub[vi, vj])
        clat = float(lb[i0 : i1 + 1][vj])
        if abs(clat) > 38.0:
            continue  # a Ferrel cell core, not a Hadley one
        key = "nh" if val >= 0 else "sh"
        if out[key] is not None and abs(val) <= abs(out[key]["psi"]):
            continue  # keep the stronger claimant
        # The edges are read off the mid-tropospheric profile, so the walk starts where that profile
        # is strongest inside the band, which need not be the latitude of the core.
        mid = pm[i0 : i1 + 1] * bs
        e_lo, e_hi = cell_edges(pm, lb, lb[i0 + int(np.argmax(mid))]) if mid.max() > 0 else (np.nan, np.nan)
        out[key] = {
            "psi": round(val, 2),
            "core_lat": round(clat, 1),
            "core_p": round(float(pb[vi]), 0),
            # edges from Ψ_mid = 0, south→north; the poleward one is the
            # descending branch (north for the NH cell, south for the SH)
            "edges": [None if np.isnan(e_lo) else round(e_lo, 1), None if np.isnan(e_hi) else round(e_hi, 1)],
        }
    return out


HADCLIM = REF / "hadley_clim.nc"  # per-sample ERA5 metric climatology
_HC = {}


def _hadclim(doy: float):
    """Median/mean/sd of each metric for this day of year, from hadley_clim.nc.

    Preferred over reading the normals off the harmonic Ψ field: that field is a
    30-YEAR MEAN circulation, and cell edges wander ~10° between years, so its
    summer cell is washed out — it puts the late-August northern normal at 1.8
    against a true across-year median of 3.6. Returns None if the file has not
    been built (build_hadley_clim.py), and the caller falls back."""
    if not HADCLIM.exists():
        return None
    if "ds" not in _HC:
        try:
            _HC["ds"] = xr.open_dataset(HADCLIM)
        except Exception:  # noqa: BLE001
            _HC["ds"] = None
    ds = _HC["ds"]
    if ds is None:
        return None
    x = min(max(float(doy), 1.0), 365.0)  # common-year day; 29 Feb (59.5) between 28 Feb and 1 Mar
    r = 0.5 * (ds.sel(doy=int(np.floor(x))) + ds.sel(doy=int(np.ceil(x))))
    out = {}
    for key in ("nh", "sh"):
        out[key] = {st: float(r[f"{key}_psi"].sel(stat=st)) for st in ("p50", "mean", "sd")}
    return out


def hadley_strength(psi_abs, psi_clim, p_hpa, lat, doy=None):
    """This frame's cells against the ERA5 normal for the same day of year —
    each field's cells found independently, then paired by sign."""
    now, nor = hadley_cells(psi_abs, p_hpa, lat), hadley_cells(psi_clim, p_hpa, lat)
    hc = _hadclim(doy) if doy is not None else None
    out = {}
    for key in ("nh", "sh"):
        c, n = now.get(key), nor.get(key)
        if c is None:
            out[key] = None
            continue
        d = dict(c)
        d["normal_core_lat"] = n["core_lat"] if n else None
        if hc and np.isfinite(hc[key]["p50"]):
            ref, sd = hc[key]["p50"], abs(hc[key]["sd"])
            d["normal_basis"] = "era5_median"
            d["sigma"] = (
                round((c["psi"] - hc[key]["mean"]) / sd * (1.0 if key == "nh" else -1.0), 2)
                if np.isfinite(sd) and sd
                else None
            )
        else:  # harmonic-Ψ fallback
            ref = n["psi"] if n else None
            d["normal_basis"] = "harmonic_psi"
            d["sigma"] = None
        d["normal"] = None if ref is None else round(ref, 2)
        d["anom"] = None if ref is None else round(c["psi"] - ref, 2)
        # % of normal is meaningless against a near-zero normal (the summer cell
        # nearly vanishes at solstice) — the absolute anomaly carries it there.
        d["pct_of_normal"] = round(100.0 * c["psi"] / ref, 1) if ref is not None and abs(ref) >= 2.0 else None
        out[key] = d
    return out


def strength_line(hs) -> str:
    """The cells' strengths against normal, as one line over a frame."""
    parts = []
    for key, name in (("nh", "Northern"), ("sh", "Southern")):
        d = hs.get(key)
        if not d or d.get("normal") is None:
            continue
        sig = "" if d.get("sigma") is None else f" ({d['sigma']:+.1f}\u03c3)"
        against = (
            f"{d['pct_of_normal']:.0f} % of normal"
            if d["pct_of_normal"] is not None
            else f"{abs(d['psi']) - abs(d['normal']):+.1f} against normal"
        )
        parts.append(f"{name} cell {abs(d['psi']):.1f}, {against}{sig}")
    return "  \u00b7  ".join([*parts, "\u00d710\u00b9\u2070 kg/s"]) if parts else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", default="00")
    ap.add_argument("--data-dir", default="data/mmsf")
    args = ap.parse_args()
    dd = Path(args.data_dir)
    dd.mkdir(parents=True, exist_ok=True)
    vbar, p_pa, lat = zonal_mean_v(download_v(args.date, args.time, dd))
    valid = datetime.strptime(f"{args.date}{args.time}", "%Y%m%d%H")
    hist = update_history(vbar, p_pa, lat, valid)
    hist = backfill_history_gaps(hist)
    print(f"  history: {hist.time.size} cycles ({pd.to_datetime(hist.time.values[0]):%Y-%m-%d} … {valid:%Y-%m-%d %HZ})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
