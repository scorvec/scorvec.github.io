#!/usr/bin/env python3
"""Walker circulation: equatorial zonal overturning streamfunction Ψ_W(λ,p) from
the AIFS-ENS 0-h analysis — the zonal-cell analog of the Hadley-cell MMSF plot.

    Ψ_W(λ,p) = (Δy/g) ∫_0^p u_D dp′       u_D = 5°S–5°N mean DIVERGENT zonal wind
    Δy = a·Δφ_band (the meridional width of the band, m); units 10^10 kg s^-1.
    Band continuity gives [ω] ∝ −∂Ψ_W/∂λ: ascent where Ψ_W increases eastward.
    The climatological Pacific cell (warm-pool ascent ~130°E, east-Pacific
    descent) is therefore a POSITIVE Ψ_W hump over the Pacific — eastward
    divergent flow aloft, westward at the surface, clockwise as drawn (pressure
    increasing downward). El Niño weakens the hump toward zero.

The divergent wind comes from the velocity potential (∇²χ = δ solved in spherical
harmonics per pressure level — the same solver as the 200 hPa χ product), so the
rotational flow (which dwarfs u_D near the equator) is cleanly removed.

Each cycle's u_D(λ, p) is appended to a rolling history (HIST), and the tropical χ strip to the weekly-departure
history in the --anim-dir on the frames branch. The loops are drawn elsewhere from it (overturn_hist.py, the analysed
7-day means kept since July 2025; overturn_fc.py, the forecasts) with this module's streamfunction, climatology and
Pacific Walker cell index (mean Ψ_W over 140°E–160°W, 300–700 hPa: positive = normal circulation; near zero or negative =
collapsed/reversed, as in a strong El Niño), and drawn with cells_frame.py.

    python src/walker.py --date 20260718 --time 00 --anim-dir assets/sst/anim/walker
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
import store as ecmwf
from wind200_vpot import velocity_potential, irrotational_wind
import walker_chi as wc

LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
A = 6.371e6
G = 9.80665
SCALE = 1e10
BAND = 5.0  # ± latitude of the equatorial band (°)
DY = A * np.deg2rad(2 * BAND)  # band width (m)
LMAX = 42  # χ truncation — u_D is planetary-scale
REF = Path(__file__).resolve().parent.parent / "data" / "reference"
CLIM = REF / "walker_clim_coeffs.nc"  # ERA5 1991-2020 Ψ_W harmonic coeffs
HIST = REF / "walker_ud_history.nc"  # rolling per-cycle equatorial u_D(λ,p)
MAXN = 120
# Pacific Walker cell index: MEAN Ψ_W over the west-central Pacific mid-troposphere.
# Validated on ERA5 Decembers: La Niñas (1988/98/2007/2010) give +0.28…+0.41,
# super El Niños (1982/97/2015) give −0.08…−0.13 — the box mean cleanly separates
# strength from the eastward SHIFT of the cell (a max-based index conflated both).
PAC = dict(lon=(140.0, 200.0), p=(300.0, 700.0))


def download_uv(date: str, time: str):
    """0-h analysis u and v on the 13 levels (member 0), via the shared store.
    The v file is the SAME spec mmsf.py pulls, so it is always a cache hit when the
    heavy-atmos cycle fetch ran; u@13lev step0 is a small one-off (~8 MB)."""
    cyc = ecmwf.Cycle(date, time)
    up = ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", "cf", "u", "pl", tuple(LEVELS), (0,)))
    vp = ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", "cf", "v", "pl", tuple(LEVELS), (0,)))
    return up, vp


def equatorial_ud(upath: Path, vpath: Path, chis: dict | None = None):
    """5°S–5°N mean divergent zonal wind u_D(lev, lon) from the analysis u, v.
    χ is solved per level at LMAX on a pole-free grid; the returned longitude
    axis is the χ solver's own (DH2) grid."""
    ku = dict(engine="cfgrib", backend_kwargs={"indexpath": ""})
    u = xr.open_dataset(upath, **ku)["u"].sortby("isobaricInhPa")
    v = xr.open_dataset(vpath, **ku)["v"].sortby("isobaricInhPa")
    rows, lon_out = [], None
    for lev in u.isobaricInhPa.values:
        ul, vl = u.sel(isobaricInhPa=lev), v.sel(isobaricInhPa=lev)
        row, lon_out = band_ud(ul, vl)
        if chis is not None and int(lev) in wc.LEVELS:  # the tropical χ strip of the history
            chis[int(lev)], chis["lat"], chis["lon"] = wc.chi_strip(ul, vl)
        rows.append(row)
    p_pa = u.isobaricInhPa.values * 100.0
    return np.stack(rows), p_pa, lon_out  # (lev, lon), Pa, °E


def band_ud(u2d: xr.DataArray, v2d: xr.DataArray):
    """One level: the 5°S–5°N mean divergent zonal wind (lon,) on the χ solver's DH2 longitudes, with those
    longitudes. Every u_D here (analysis, ERA5, forecast members) comes through this."""
    chi, dlat, dlon = velocity_potential(u2d, v2d, lmax=LMAX)
    uchi, _ = irrotational_wind(chi, dlat, dlon)
    band = np.abs(dlat) <= BAND
    # cosφ-weighted band mean (≈ unweighted at ±5°, but exact costs nothing)
    w = np.cos(np.deg2rad(dlat[band]))
    return (uchi[band] * w[:, None]).sum(0) / w.sum(), dlon


def streamfunction(ud: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    """Ψ_W(p,lon) in 10^10 kg/s from u_D (lev,lon), p ascending (Pa). Same
    top-down trapezoid as the MMSF (Ψ=0 at the model top)."""
    psi = np.zeros_like(ud)
    for k in range(1, len(p_pa)):
        dp = p_pa[k] - p_pa[k - 1]
        psi[k] = psi[k - 1] + 0.5 * (ud[k] + ud[k - 1]) * dp
    return psi * (DY / G) / SCALE


# Indo-Pacific ascent: the centroid of rising motion (where Ψ_W increases eastward) in the mid-troposphere between the
# eastern Indian Ocean and the eastern Pacific - the warm-pool branch of the Pacific cell, which El Niño carries east.
ASC = dict(lon=(90.0, 240.0), p=(300.0, 700.0))


def ascent_lon(psi: np.ndarray, p_hpa: np.ndarray, lon: np.ndarray) -> float:
    """Longitude (°E) of the Indo-Pacific ascent: the dΨ_W/dλ > 0 weighted centroid in the ASC box. NaN if no ascent."""
    prof = psi[(p_hpa >= ASC["p"][0]) & (p_hpa <= ASC["p"][1])].mean(0)
    d = np.gradient(prof, lon)
    m = (lon >= ASC["lon"][0]) & (lon <= ASC["lon"][1])
    w = np.clip(d[m], 0.0, None)
    return float((lon[m] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


def pac_index(psi: np.ndarray, p_hpa: np.ndarray, lon: np.ndarray) -> float:
    """Pacific Walker cell index: mean Ψ_W in the PAC box (10^10 kg/s). Positive
    in climatology; collapses toward zero — and goes NEGATIVE (reversed cell)
    during strong El Niños."""
    mp = (p_hpa >= PAC["p"][0]) & (p_hpa <= PAC["p"][1])
    ml = (lon >= PAC["lon"][0]) & (lon <= PAC["lon"][1])
    return float(np.nanmean(psi[np.ix_(mp, ml)]))


def update_history(ud, p_pa, lon, valid: datetime) -> xr.DataArray:
    cur = xr.DataArray(
        ud[None],
        dims=("time", "level", "longitude"),
        coords={"time": [pd.Timestamp(valid)], "level": (np.asarray(p_pa) / 100).astype(int), "longitude": lon},
        name="ud",
    )
    if HIST.exists():
        old = xr.open_dataarray(HIST)
        old = old.sel(time=old.time != np.datetime64(valid))
        da = xr.concat([old, cur], dim="time").sortby("time") if old.time.size else cur
    else:
        da = cur
    da = da.isel(time=slice(-MAXN, None))
    HIST.parent.mkdir(parents=True, exist_ok=True)
    tmp = HIST.with_suffix(".tmp.nc")
    da.to_netcdf(tmp)
    tmp.replace(HIST)
    return da


def clim_psi(coeffs: xr.DataArray, doy: float) -> np.ndarray:
    """Evaluate the mean+annual+semiannual Ψ_W climatology for a common-year day (doycal.noleap_doy)."""
    w = 2 * np.pi * doy / 365.25
    basis = np.array([1.0, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    return np.tensordot(basis, coeffs.values, axes=(0, 0))


METRICS = REF / "walker_metric_clim.nc"  # ERA5's weekly Pacific index and ascent longitude by day of year
_MC = {}


def metric_normal(doy: float) -> dict | None:
    """ERA5's median, mean and sd of the Pacific cell index ("pac") and the ascent longitude ("asc_lon") for a
    common-year day (build_walker_metrics.py); None where the file is not there."""
    if not METRICS.exists():
        return None
    if "ds" not in _MC:
        _MC["ds"] = xr.open_dataset(METRICS)
    x = min(max(float(doy), 1.0), 365.0)  # 29 Feb (59.5) between 28 Feb and 1 Mar
    r = 0.5 * (_MC["ds"].sel(doy=int(np.floor(x))) + _MC["ds"].sel(doy=int(np.ceil(x))))
    return {k: {st: float(r[k].sel(stat=st)) for st in ("p50", "mean", "sd")} for k in ("pac", "asc_lon")}


def east(lon: float) -> str:
    """A longitude's name: 175°E, 140°W."""
    v = (round(lon) + 180) % 360 - 180
    return f"{abs(v)}°" + ("" if v in (0, -180) else "EW"[v < 0])


def strength_line(psi: np.ndarray, p_hpa: np.ndarray, lon: np.ndarray, doy: float) -> str:
    """The Pacific cell and the rising branch against ERA5's normal for the day, as one line over a frame."""
    pac, asc = pac_index(psi, p_hpa, lon), ascent_lon(psi, p_hpa, lon)
    n = metric_normal(doy)

    def against(v, k, name):
        return f" (normal {name(n[k]['p50'])}, {(v - n[k]['mean']) / n[k]['sd']:+.1f}\u03c3)" if n else ""

    line = f"Pacific cell {pac:+.2f} \u00d710\u00b9\u2070 kg/s" + against(pac, "pac", lambda v: f"{v:+.2f}")
    if np.isfinite(asc):
        line += f"  \u00b7  Indo-Pacific rising branch centred {east(asc)}" + against(asc, "asc_lon", east)
    return line


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", default="00")
    ap.add_argument("--anim-dir", default="assets/sst/anim/walker", help="where the chi history rides (frames branch)")
    args = ap.parse_args()
    up, vp = download_uv(args.date, args.time)
    chis: dict = {}
    ud, p_pa, lon = equatorial_ud(up, vp, chis)
    valid = datetime.strptime(f"{args.date}{args.time}", "%Y%m%d%H")
    hist = update_history(ud, p_pa, lon, valid)
    try:  # χ history rides on the frames branch with the loop frames
        h = wc.update_history(Path(args.anim_dir) / wc.HIST_NAME, wc.record(chis, chis["lat"], chis["lon"], valid))
        print(f"  χ history: {h.time.size} analyses", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"  χ history not updated ({str(ex)[:80]})", flush=True)
    print(f"  history: {hist.time.size} cycles ({pd.to_datetime(hist.time.values[0]):%Y-%m-%d} … {valid:%Y-%m-%d %HZ})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
