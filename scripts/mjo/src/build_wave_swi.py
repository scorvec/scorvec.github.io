#!/usr/bin/env python3
"""The usual spread of the stationary wave index: the reference of waf.py's "stationary wave" view.

waf.swi projects a day's 250 hPa wave pattern anomaly on the normal stationary wave, by zonal wavenumber. Here every
second day of ERA5 1991-2020 goes through the same projection, about the same normal (waf.CLIM), and the mean and
standard deviation within WINDOW days of each calendar day are kept, so the page can give the index in standard
deviations for the time of year. As attributes, the correlation of the wave-1 and wave-2 index with the 100 hPa heat
flux of the same wavenumber over that day and the LEAD - 1 after it, November to March, both less their normal.

    ERA5_STORE=... python src/build_wave_swi.py        # offline; writes data/reference/wave_swi.nc
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from build_wave_heat import daily, mirrored
from doycal import noleap_doy
from waf import CLIM, SWI, SWI_WAVES, eval_clim, streamfunction_psi, swi, waves

YEARS = range(1991, 2021)
STRIDE, WINDOW, LEAD = 2, 30, 5
VT = Path(__file__).resolve().parents[3] / "scripts" / "strat" / "reference" / "vt100_era5.nc"


def one_year(year: int) -> pd.DataFrame:
    """The index of every STRIDE-th day, not yet scaled."""
    clim = xr.open_dataset(CLIM)["psi"].load()
    lat = clim.latitude.values
    u, v = (mirrored(daily("wb2_1p5_daily", n, year), s) for n, s in (("u250", 1), ("v250", -1)))
    days = pd.DatetimeIndex(u.time.values)[::STRIDE]
    out = []
    for d in days:
        normal = eval_clim(clim.values, float(noleap_doy(d)))
        psi = streamfunction_psi(u.sel(time=d), v.sel(time=d))[0]
        out.append(swi(waves(psi - normal), waves(normal), lat))
    return pd.DataFrame(out, index=days, columns=SWI_WAVES)


def usual(x: pd.DataFrame, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation (day, wave) of the days within WINDOW days of each common-year day."""
    doy = np.array([float(noleap_doy(d)) for d in x.index])
    apart = np.abs((doy[None] - slots[:, None] + 182.5) % 365 - 182.5) <= WINDOW
    return np.stack([x.values[a].mean(0) for a in apart]), np.stack([x.values[a].std(0, ddof=1) for a in apart])


def flux_r(x: pd.DataFrame, wave: int) -> float:
    """Correlation with the 100 hPa heat flux of the wave over the LEAD days from the index's, November to March."""
    with xr.open_dataset(VT) as d:
        h = d[f"nh_k{wave}"].mean("hour").to_series()
    h = h.rolling(LEAD).mean().shift(1 - LEAD)
    h = h - h.groupby([h.index.month, h.index.day]).mean().rolling(15, center=True, min_periods=1).mean().reindex(
        pd.MultiIndex.from_arrays([h.index.month, h.index.day])
    ).to_numpy()  # fmt: skip
    both = pd.concat([x[wave], h], axis=1, join="inner").dropna()
    both = both[both.index.month.isin([11, 12, 1, 2, 3])]
    return float(both.corr().iloc[0, 1])


def main() -> int:
    with ProcessPoolExecutor(6) as pool:
        x = pd.concat(list(pool.map(one_year, YEARS)))
    slots = np.arange(1, 366)
    mean, sd = usual(x, slots)
    ds = xr.Dataset(
        {"mean": (("doy", "wave"), mean.astype("float32")), "sd": (("doy", "wave"), sd.astype("float32"))},
        coords={"doy": slots, "wave": list(SWI_WAVES)},
        attrs={
            "note": "projection of the 250 hPa wave anomaly on the normal stationary wave (waf.swi), by calendar day",
            "source": f"ERA5 {YEARS[0]}-{YEARS[-1]}, every {STRIDE}nd day, within {WINDOW} days of the calendar day",
            "flux_r": [flux_r(x, k) for k in (1, 2)],
        },
    )
    ds.to_netcdf(SWI)
    print(f"wrote {SWI.name}: sd on 27 Dec {ds.sd.sel(doy=361).values}, flux r {ds.attrs['flux_r']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
