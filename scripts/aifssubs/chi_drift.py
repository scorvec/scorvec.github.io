#!/usr/bin/env python3
"""The drift of AIFS-SUBS's 200 hPa velocity potential and tropical winds, for the MJO page's index, maps and
time-longitude chart.

    python chi_drift.py --normals DIR --bands aifssubs_hcseries.npz --era5 DIR --era5-bands era5_rmm_bands.npz
                        --ref era5_00z_1991-2020.npz --rmm-ref DIR --out aifssubs_chi_drift.npz

  drift    the hindcast's mean less ERA5's over the same twenty years and days, by start date and lead day: a straight
           line in the start date, averaged over SMOOTH lead days, each value scaled by the share of its square that
           sampling does not explain (mjo_drift.py). ERA5's fields are daily means and the model's are of 00 UTC, so the
           mean difference between the two in ERA5 comes off
  χ        from the hindcast's normals (hindcast.py normals), χ being linear in the wind (scripts/lib/chi_strip.py), in
           zonal wavenumbers 0-KMAX. The normals hold no single years, so the sampling error is set at its upper bound:
           forecast and observation independent, each as variable from year to year as ERA5
  winds    from the single hindcasts (mjo_degdays.py), and tested: every year corrected with the drift of the other
           nineteen, the change of the error by week with 95 % ranges from resampling years

The file holds, by start date and lead day: chi (its wavenumbers, real parts then imaginary, 1e6 m2 s-1, by latitude of
the strip), wind (the 15S-15N mean u850 and u200 on the RMM's longitudes, m s-1) and rmm_wind (the wind-only RMM).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
import chi_strip
from hindcast import STARTS, YEARS
from mjo_drift import WEEKS, drift, line, ranged, smooth

KMAX = 6


def to_coef(x):
    """(..., lon) -> zonal wavenumbers 0..KMAX, real parts then imaginary (mjo_chi_map.to_coef)."""
    f = np.fft.rfft(x, axis=-1)[..., : KMAX + 1]
    return np.concatenate([f.real, f.imag], -1)


def era5_daily(root: Path, tag: str, days):
    """Daily-mean `tag` on `days`, (day, 90 -> -90, lon), from the yearly files of a folder a variable, or None where
    a year is not held."""
    import xarray as xr

    parts = []
    if not all((root / tag / f"{tag}_{y}.nc").exists() for y in set(days.year)):
        return None
    for y in sorted(set(days.year)):
        with xr.open_dataset(root / tag / f"{tag}_{y}.nc") as d:
            x = d[tag].transpose("time", "latitude", "longitude").sortby("latitude", ascending=False)
            parts.append(x.sel(time=days[days.year == y]).values.astype("float64"))
    return np.concatenate(parts)


def start_of(md, y):
    return pd.Timestamp(f"{y}-{md[:2]}-{md[2:]}")


def era5_chi(job):
    """(year, lead, lat, lon): ERA5's χ on one start date's forecast days; a year whose days are not all held takes the
    mean of the others."""
    root, md, n = job
    out = np.full((len(YEARS), n, chi_strip.LAT.size, chi_strip.LON.size), np.nan)
    for j, y in enumerate(YEARS):
        days = pd.date_range(start_of(md, y), periods=n + 1)[1:]
        u, v = (era5_daily(root, t, days) for t in ("u200", "v200"))
        if u is not None and v is not None:
            out[j] = chi_strip.strip(u, v)
    lacking = np.isnan(out[:, 0, 0, 0])
    out[lacking] = out[~lacking].mean(0)
    return out


def bounded(mean, seen):
    """mjo_drift.drift with the sampling error's upper bound: mean (start, lead, x), seen (start, year, lead, x) ERA5."""
    year = np.stack([smooth(line(seen[:, y])) for y in range(seen.shape[1])], 1)
    noise = 2 * year.var(1, ddof=1) / seen.shape[1]
    d = smooth(line(mean))
    return d * np.clip(1 - noise / np.maximum(d**2, 1e-12), 0, 1), d, noise


def tested(name, err):
    """Print the change of the error's size when each year is corrected with the others' drift; -> the drift."""
    ny = err.shape[1]
    left = np.stack([err[:, y] - drift(np.delete(err, y, 1)) for y in range(ny)], 1)
    before, after = ((x**2).sum(-1) for x in (err, left))
    rng = np.random.default_rng(0)
    for p, q in WEEKS:
        s = slice(p - 1, q)
        c, lo, hi = ranged(lambda y, s=s: 100 * ((after[:, y, s].mean() / before[:, y, s].mean()) ** 0.5 - 1), ny, rng)
        print(f"  {name}: days {p}-{q}, error {c:+.1f} % ({lo:+.1f} to {hi:+.1f}) with the drift off")
    return drift(err)


def main(a):
    import gefs_mjo as M
    import reduce
    import xarray as xr

    GD, R = reduce.modules()
    root, ns, ny, n = Path(a.era5), len(STARTS), len(YEARS), GD.DAYS
    grid = (chi_strip.LAT.size, chi_strip.LON.size)
    model, normal = np.empty((ns, n, *grid)), np.empty((ns, n, *grid))
    with ProcessPoolExecutor(5) as pool:
        seen = np.stack(list(pool.map(era5_chi, [(root, md, n) for md in STARTS])))
    hc = np.load(a.bands)
    with np.load(a.era5_bands) as z:
        bands = {t: pd.DataFrame(z[t], index=pd.DatetimeIndex(z["time"])) for t in ("u850", "u200")}
    band = np.empty((ns, ny, n, 2, 144))
    for i, md in enumerate(STARTS):
        with np.load(Path(a.normals) / f"aifssubs_hcnormal_{md}.npz") as z:
            if tuple(z["years"]) != YEARS:
                sys.exit(f"{md}: the normal's years are not the hindcast's")
            model[i] = chi_strip.strip(*(GD.unpack(t, z[f"d_{t}"]) for t in ("u200", "v200")))
        c = reduce.normals(start_of(md, 2001), GD, R, a.ref)
        normal[i] = chi_strip.strip(*(c[f"d_{t}"].astype("float64") for t in ("u200", "v200")))
        for j, y in enumerate(YEARS):
            days = pd.date_range(start_of(md, y), periods=n + 1)[1:]
            k = np.flatnonzero((hc["start"] == md) & (hc["year"] == y))[0]
            for f, t in enumerate(("u850", "u200")):
                band[i, j, :, f] = hc["band"][k, :, GD.BANDF.index(t)].mean(0) - bands[t].loc[days].to_numpy()
    hour = (normal - seen.mean(1)).mean((0, 1))
    chi, plain, noise = bounded(
        *(x.reshape(*x.shape[:-2], -1) for x in (to_coef(model - seen.mean(1) - hour), to_coef(seen)))
    )
    print(
        f"χ: 00 UTC less the daily mean, rms {np.sqrt((hour**2).mean()):.2f}; wavenumbers 0-{KMAX}, size of the drift"
    )
    print("   at days 5, 10, 20, 30, 40 (as found, sampling's bound, as removed):")
    size = [np.sqrt(2 * (x**2).sum(-1).mean(0) / grid[0]) / grid[1] for x in (plain, noise**0.5, chi)]
    for d in (5, 10, 20, 30, 40):
        print("   ", d, *(f"{s[d - 1]:.2f}" for s in size))

    ref = M.load_ref([a.rmm_ref])
    norm = json.loads((HERE.parent / "gefs" / "data" / "mjo_wind_norm.json").read_text())["pc_wind_std"]
    with xr.open_dataset(HERE.parent / "mjo" / "data" / "reference" / "rmm_era5.nc") as d:
        o = pd.DataFrame({"a": d.rmm1_wind.values, "b": d.rmm2_wind.values}, index=pd.DatetimeIndex(d.time.values))
    idx = np.empty((ns, ny, n, 2))
    for k, (md, y) in enumerate(zip(hc["start"], hc["year"])):
        days = pd.date_range(start_of(md, y), periods=n)  # lead day 1 is matched with the start's day, as on the chart
        clim = np.stack([M.obs_clim(ref, M.dkey(d.date())) for d in days], 1)
        z = (hc["band"][k].mean(0) - clim) / ref["std"][:, None, None]
        r, s = np.stack(M.channels_rmm_wind(np.moveaxis(z, 1, 0), ref, norm), -1), o.reindex(days).to_numpy()
        idx[STARTS.index(md), YEARS.index(y)] = (r - r[0]) - (s - s[0])
    if not np.isfinite(idx).all():
        sys.exit("the observed index does not cover every hindcast")
    rmm = tested("RMM from the winds", idx)
    wind = tested("u850 and u200, 15S-15N", band.reshape(ns, ny, n, -1))
    np.savez_compressed(
        a.out,
        starts=np.array(STARTS),
        chi=chi.reshape(ns, n, grid[0], -1).astype("float32"),
        wind=wind.reshape(ns, n, 2, 144).astype("float32"),
        rmm_wind=rmm.astype("float32"),
    )
    print("RMM from the winds, drift at days 10, 20, 30, 40:")
    for md, x in zip(STARTS, rmm):
        print("  ", md, x[[9, 19, 29, 39]].round(2).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--normals", required=True, help="the directory of the start dates' normals (hindcast.py normals)")
    p.add_argument("--bands", required=True, help="the hindcast's band means (mjo_degdays.py)")
    p.add_argument("--era5", required=True, help="daily-mean ERA5 at 1.5 deg, <variable>/<variable>_<year>.nc")
    p.add_argument("--era5-bands", required=True, help="ERA5's daily band means (scripts/mjo/src/rmm_era5.py)")
    p.add_argument("--ref", required=True, help="the ERA5 00 UTC normals")
    p.add_argument("--rmm-ref", required=True, help="the directory of gefs_mjo_ref.npz (release gefs-ref-v1)")
    p.add_argument("--out", required=True)
    main(p.parse_args())
