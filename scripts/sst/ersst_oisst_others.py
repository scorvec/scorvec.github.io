"""ERSST and OISST study: the same autumn in records made by other groups, each set against ERSSTv6.

    python scripts/sst/ersst_oisst_others.py --data DIR --out studies/ersst-oisst

--data holds what ersst_oisst.py reads, and (ersst-oisst.yml fetches them):
  hadsst4.nc       HadSST.4.2.0.0 anomalies at 5 degrees (Met Office): ships and buoys, empty where nothing reported
  cobe2.nc         COBE-SST2 monthly means at 1 degree (JMA, through NOAA PSL)
  hadisst.npz      HadISST1 monthly Niño-3.4 (Met Office), from release sst-records-v1; a month behind, so September and
                   October
  amsr2/YYYY-MM.nc AMSR2 v8.2 microwave satellite monthly means (Remote Sensing Systems), September and October from 2012
  giops.csv        daily Niño-3.4 of Canada's GIOPS ocean analysis at 0.5 m, 00Z, 6-30 November 2026 (kept beside the study:
                   ECCC's server holds about 50 days)

A gap is a record's Niño-3.4 anomaly less ERSSTv6's, both on the same base years, months and, for HadSST4, the same 5-degree
boxes. Writes others.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from ersst_oisst import NOW, anomaly, box, load, months


def autumns(s: pd.Series, first: int = 9, last: int = 11) -> pd.Series:
    """Means over the autumn months, for the years that have them all."""
    s = s[(s.index.month >= first) & (s.index.month <= last)].dropna()
    g = s.groupby(s.index.year)
    return g.mean()[g.size() == last - first + 1]


def gap(name: pd.Series, ersst: pd.Series, since: int) -> dict:
    d = (name - ersst).loc[since:].dropna()
    past = d.loc[: NOW - 1]
    return {
        "now": round(float(d[NOW]), 2),
        "past_max": round(float(past.max()), 2),
        "past_max_year": int(past.idxmax()),
        "past_sd": round(float(past.std()), 2),
        "years": f"{past.index[0]}-{past.index[-1]}",
        "record": round(float(name[NOW]), 2),
        "ersst6": round(float(ersst[NOW]), 2),
    }


def five_degree(da: xr.DataArray, like: xr.DataArray) -> xr.DataArray:
    """2-degree cells averaged onto HadSST4's 5-degree boxes."""
    at = np.arange(-2, 2.1, 1)
    rows = [
        da.interp(lat=la + at).mean("lat").interp(lon=(like["lon"].values[:, None] + at).ravel()).values.reshape(
            da.sizes["time"], like.sizes["lon"], at.size
        ).mean(-1)
        for la in like["lat"].values
    ]  # fmt: skip
    return xr.DataArray(
        np.stack(rows, 1), dims=("time", "lat", "lon"), coords=dict(time=da["time"], lat=like["lat"], lon=like["lon"])
    )


def hadsst(data: Path, d: dict) -> dict:
    with xr.open_dataset(data / "hadsst4.nc") as ds:
        h = ds["tos"].rename(latitude="lat", longitude="lon").sel(lat=slice(-5, 5), lon=slice(-170, -120)).load()
    h = h.assign_coords(time=months(h["time"].values), lon=h["lon"] % 360).sel(time=slice("1991", None))
    boxes = {"hadsst4": anomaly(h)}
    boxes |= {k: anomaly(five_degree(d[k].sel(time=slice("1991", None)), h)) for k in ("oi", "ersst6")}
    boxes = dict(zip(boxes, xr.align(*boxes.values(), join="inner"), strict=True))
    there = np.logical_and.reduce([b.notnull() for b in boxes.values()])
    s = {k: autumns(b.where(there).mean(["lat", "lon"]).to_series()) for k, b in boxes.items()}
    filled = pd.Series(there.sum(axis=(1, 2)), h["time"].values[: there.shape[0]])
    return gap(s["hadsst4"], s["ersst6"], 1991) | {
        "oisst_same_boxes": round(float(s["oi"][NOW]), 2),
        "boxes_of_20": [int(x) for x in filled[f"{NOW}-09" : f"{NOW}-11"]],
    }


def cobe(data: Path, ersst: pd.Series) -> dict:
    with xr.open_dataset(data / "cobe2.nc") as ds:
        c = ds["sst"].sortby("lat").sel(lat=slice(-5, 5), lon=slice(190, 240), time=slice("1991", None)).load()
    c = c.assign_coords(time=months(c["time"].values))
    return gap(autumns(box(anomaly(c))), ersst, 1991)


def hadisst(data: Path, d: dict) -> dict:
    with np.load(data / "hadisst.npz") as z:
        h = pd.Series(z["n34"], pd.to_datetime(z["months"]))
    s = {"hadisst": h} | {k: box(d[k]) for k in ("oi", "ersst6")}
    s = {k: autumns(v, 9, 10) for k, v in s.items()}
    s = {k: v - v.loc[1991:2020].mean() for k, v in s.items()}
    return gap(s["hadisst"], s["ersst6"], 1991) | {
        "oisst": round(float(s["oi"][NOW]), 2),
        "less_oisst": gap(s["hadisst"], s["oi"], 1991)["now"],
        "less_oisst_past_min": round(float((s["hadisst"] - s["oi"]).loc[1991 : NOW - 1].min()), 2),
    }


def amsr2(data: Path, d: dict) -> dict:
    out = {}
    for f in sorted((data / "amsr2").glob("*.nc")):
        with xr.open_dataset(f) as ds:
            x = ds["SST"].squeeze(drop=True).sel(lat=slice(-5, 5), lon=slice(190, 240)).load()
        x = x.where(x > 5)
        w = np.cos(np.deg2rad(x["lat"]))
        out[pd.Timestamp(f"{f.stem}-01")] = float(x.weighted(w).mean())
    s = {"amsr2": pd.Series(out)} | {k: box(d[k]) for k in ("oi", "ersst6")}
    s = {k: autumns(v, 9, 10) for k, v in s.items()}
    s = {k: v - v.loc[2012:2020].mean() for k, v in s.items()}
    return gap(s["amsr2"], s["ersst6"], 2012) | {"oisst": round(float(s["oi"][NOW]), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    d = load(args.data)
    s = {k: autumns(box(anomaly(d[k]))) for k in ("oi", "ersst6", "ersst5")}
    giops = pd.read_csv(args.data / "giops.csv", index_col=0)["nino34"]
    november = {k: round(float(box(d[k])[f"{NOW}-11-01"]), 2) for k in ("oi", "ersst6")}
    out = {
        "oisst": gap(s["oi"], s["ersst6"], 1991),
        "ersst5": gap(s["ersst5"], s["ersst6"], 1991),
        "hadsst4": hadsst(args.data, d),
        "cobe2": cobe(args.data, s["ersst6"]),
        "hadisst_sep_oct": hadisst(args.data, d),
        "amsr2_sep_oct": amsr2(args.data, d),
        "giops_november_temperature": {"giops": round(giops.mean(), 2), "days": len(giops)} | november,
    }
    (args.out / "others.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
