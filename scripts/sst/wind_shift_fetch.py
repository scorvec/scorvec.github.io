#!/usr/bin/env python3
"""Monthly 850 hPa zonal wind over the central Pacific by latitude, ERA5 from 1979: the table behind the wind-shift
view of the El Niño wind-down clock (enso_winddown.py).

One small Climate Data Store request of ERA5 monthly means (u at 850 hPa, 160°E-150°W, 20°S-20°N on a 1° grid),
averaged over longitude into a month x latitude table. With the table already there only the last two years are
asked for again, which brings in the newest month and any month ERA5 has since made final.

    python scripts/sst/wind_shift_fetch.py            # needs a CDS key (~/.cdsapirc); runs in GitHub Actions
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import xarray as xr

OUT = Path(__file__).resolve().parent / "reference" / "u850_cpac_profile.csv"
DATASET = "reanalysis-era5-pressure-levels-monthly-means"
FIRST = 1979
AREA = [20, 160, -20, 210]  # north, west, south, east
RELEASE_DAY = 8  # a month's mean is out by about the 6th of the next


def request(years: list[int], months: list[int]) -> dict:
    return {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["u_component_of_wind"],
        "pressure_level": ["850"],
        "year": [str(y) for y in years],
        "month": [f"{m:02d}" for m in months],
        "time": ["00:00"],
        "area": AREA,
        "grid": [1.0, 1.0],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


def profile(path: Path) -> pd.DataFrame:
    """month x latitude (south to north) of the longitude-mean wind, m/s."""
    ds = xr.open_dataset(path)
    u = ds["u"].squeeze(drop=True)
    time = "valid_time" if "valid_time" in u.dims else "time"
    df = u.mean("longitude").transpose(time, "latitude").to_pandas()
    df.index = pd.PeriodIndex(pd.to_datetime(df.index), freq="M").astype(str)
    df.columns = [f"{float(c):g}" for c in df.columns]
    return df[sorted(df.columns, key=float)].dropna(how="all").round(3)


def save(parts: list[pd.DataFrame], last: pd.Period) -> None:
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < 12 * (last.year - FIRST):
        raise RuntimeError(f"only {len(df)} months from {df.index[0]} to {df.index[-1]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index_label="month")
    print(f"wrote {OUT}: {len(df)} months to {df.index[-1]}, {df.shape[1]} latitudes")


def main() -> int:
    from cds_seq import retrieve

    last = (pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=RELEASE_DAY)).to_period("M") - 1
    have = pd.read_csv(OUT, index_col=0, dtype={0: str}) if OUT.exists() else None
    start = FIRST if have is None else last.year - 1
    asks = [(list(range(start, last.year)), list(range(1, 13)))] if start < last.year else []
    asks.append(([last.year], list(range(1, last.month + 1))))
    parts = [] if have is None else [have]
    with tempfile.TemporaryDirectory() as tmp:
        for k, (years, months) in enumerate(asks):  # one request at a time on the shared key (cds_seq)
            dest = Path(tmp) / f"u850_{k}.nc"
            if not retrieve(DATASET, request(years, months), dest, f"u850 {years[0]}-{years[-1]}"):
                raise SystemExit("the Climate Data Store did not deliver the 850 hPa wind")
            parts.append(profile(dest))
            save(parts, last)  # written after each request: a later one stuck in the queue keeps what came
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
