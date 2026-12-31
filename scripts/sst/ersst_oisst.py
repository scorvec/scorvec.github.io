"""Study figures: how far NOAA's two sea-surface temperature records, ERSST and OISST, part in the 2026 El Niño.

    python scripts/sst/ersst_oisst.py --data DIR --out studies/ersst-oisst

--data holds (ersst-oisst.yml fetches them):
  oisst.nc    OISST v2.1 monthly means at 0.25 degree (NOAA PSL)
  ersst6.nc   ERSSTv6 at 2 degrees (NOAA PSL), the record of CPC's official ONI and RONI
  ersst5.nc   ERSSTv5, its predecessor (NOAA PSL)
  tao.csv     monthly temperatures of the TAO/TRITON buoys (PMEL, through CoastWatch ERDDAP, 26 December 2026; kept beside the study)
  mur.json    daily Niño-3.4 temperature of NASA's MUR analysis (release mur-series-v1)

OISST is averaged onto ERSST's 2-degree cells before the two are compared; at a buoy each is interpolated to its position.
Anomalies are departures from each record's own 1991-2020 months. Writes five figures and numbers.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house
import palette

LATS, LONS = np.arange(-20.0, 21, 2), np.arange(120.0, 291, 2)
BASE = slice("1991", "2020")
NINO34 = (-5, 5, 190, 240)
NOW = 2026
PAST = (1982, 1997, 2015, 2023)
OI, ER = house.WARM, house.ACCENT
SOURCE = "Data: NOAA OISST v2.1 and ERSSTv6 (PSL)"


def months(times) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(times)).to_period("M").to_timestamp()


def two_degree(da: xr.DataArray) -> xr.DataArray:
    """Quarter-degree cells averaged onto ERSST's 2-degree cells, by area; a cell needs half its water."""
    w = np.cos(np.deg2rad(da["lat"])) * da.notnull()
    size = dict(lat=8, lon=8)
    out = (da.fillna(0) * w).coarsen(size).sum() / w.coarsen(size).sum().where(da.notnull().coarsen(size).mean() > 0.5)
    return out.assign_coords(lat=LATS, lon=LONS)


def anomaly(da: xr.DataArray) -> xr.DataArray:
    return (da.groupby("time.month") - da.sel(time=BASE).groupby("time.month").mean()).drop_vars("month")


def load(data: Path) -> dict:
    out = {}
    with xr.open_dataset(data / "oisst.nc") as ds:
        cut = ds["sst"].sel(lat=slice(-21, 21), lon=slice(119, 291))  # rows run south to north
        # a few years at a time: the global file is ~2 GB
        full = xr.concat(
            [cut.isel(time=slice(k, k + 48)).load() for k in range(0, cut.sizes["time"], 48)], "time"
        ).astype("float32")
    out["fine"] = full.assign_coords(time=months(full["time"].values))
    out["oi"] = two_degree(out["fine"])
    for k in ("ersst6", "ersst5"):
        with xr.open_dataset(data / f"{k}.nc") as ds:
            da = ds["sst"].sortby("lat").sel(lat=slice(-20, 20), lon=slice(120, 290), time=slice("1950", None)).load()
        out[k] = da.assign_coords(time=months(da["time"].values))
    return out


def box(da: xr.DataArray, b=NINO34) -> pd.Series:
    x = da.sel(lat=slice(b[0], b[1]), lon=slice(b[2], b[3]))
    return x.weighted(np.cos(np.deg2rad(x["lat"]))).mean(["lat", "lon"]).to_series()


def autumn(da: xr.DataArray, year: int) -> xr.DataArray:
    return da.sel(time=slice(f"{year}-09", f"{year}-11")).mean("time")


def at_buoys(d: dict, data: Path) -> pd.DataFrame:
    t = pd.read_csv(data / "tao.csv", skiprows=[1])
    t["m"] = months(pd.to_datetime(t["time"]).dt.tz_localize(None))
    t = t[t["T_25"].notna() & (t["latitude"].abs() <= 9) & t["longitude"].between(150, 270)]
    t = t[t["m"].isin(d["oi"]["time"].values) & t["m"].isin(d["ersst6"]["time"].values)].copy()
    spots = t[["latitude", "longitude"]].drop_duplicates()
    lat, lon = (xr.DataArray(spots[c].values, dims="spot") for c in ("latitude", "longitude"))
    names = pd.MultiIndex.from_frame(spots)
    rows = pd.MultiIndex.from_frame(t[["m", "latitude", "longitude"]])
    for k in ("fine", "ersst6"):  # each buoy's whole series once, then its months
        at = d[k].sel(time=slice("1977", None)).interp(lat=lat, lon=lon)
        series = pd.DataFrame(
            at.transpose("time", "spot").values, index=pd.DatetimeIndex(at["time"].values), columns=names
        )
        t[k] = series.stack(["latitude", "longitude"], future_stack=True).reindex(rows).values - t["T_25"].values
    return t


def beyond(d: dict, a: dict, year: int) -> pd.DataFrame:
    """Every 2-degree cell within 10 degrees of the equator east of the dateline, September to November of a year:
    OISST's margin over ERSST's own record for that month to the year before, and ERSST less OISST."""
    top = a["ersst6"].sel(time=slice("1950", str(year - 1))).groupby("time.month").max("time")
    rows = []
    for m in (9, 10, 11):
        o, e = (
            a[k].sel(time=f"{year}-{m:02d}-01").sel(lat=slice(-10, 10), lon=slice(180, 280)) for k in ("oi", "ersst6")
        )
        rows.append(pd.DataFrame({"margin": (o - top.sel(month=m)).values.ravel(), "gap": (e - o).values.ravel()}))
    return pd.concat(rows).dropna()


def sel(f, year: int):
    """The September to November rows of a year."""
    return f.loc[f"{year}-09" : f"{year}-11"]


def r3(x: pd.Series) -> dict:
    return json.loads(x.round(3).to_json())


def save(fig, out: Path, name: str) -> None:
    fig.get_layout_engine().set(
        rect=(0, 0.45 / fig.get_figheight(), 1, 1 - 0.45 / fig.get_figheight())
    )  # the source line
    fig.savefig(out / f"{name}.webp", dpi=130)
    plt.close(fig)


def fig_gap(gap: pd.Series, out: Path) -> None:
    g = gap.rolling(3, center=True).mean().dropna()
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    ax.axhline(0, color=palette.ROLE["zero"], lw=1)
    ax.plot(g.index, g.values, color=house.INK, lw=1.8)
    now = g[str(NOW)]
    ax.plot(now.index, now.values, color=palette.EVENT_NOW, lw=3)
    for y in PAST:
        ax.axvspan(pd.Timestamp(f"{y}-06-01"), pd.Timestamp(f"{y + 1}-04-01"), color=house.GRID, alpha=0.6, lw=0)
        ax.text(pd.Timestamp(f"{y}-11-01"), 0.63, f"{y}–{(y + 1) % 100:02d}", ha="center", color=house.MUTED)
    ax.annotate(
        f"Sep–Nov {NOW}: {now.iloc[-1]:+.2f} °C",
        (now.index[-1], now.iloc[-1]),
        (-14, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=palette.EVENT_NOW,
        weight="semibold",
    )
    ax.set(ylabel="OISST minus ERSSTv6 (°C)", ylim=(-0.45, 0.7), xlim=(g.index[0], pd.Timestamp("2027-06-01")))
    ax.set_title("Niño-3.4 anomaly: how far the two records differ, 3-month means")
    house.source(fig, SOURCE + ". Each against its own 1991–2020 average.")
    save(fig, out, "gap")


def geo(fig, spec):
    ax = fig.add_subplot(spec, projection=ccrs.PlateCarree(central_longitude=200))
    ax.set_extent([140, 285, -15, 15], ccrs.PlateCarree())
    house.coasts(ax)
    x = np.array([190, 240, 240, 190, 190])
    ax.plot(x, [-5, -5, 5, 5, -5], color=house.INK, lw=1.2, transform=ccrs.PlateCarree())
    return ax


def paint(ax, z, levels, cmap):
    return ax.contourf(LONS, LATS, z, levels=levels, cmap=cmap, extend="both", transform=ccrs.PlateCarree())


def fig_maps(a: dict, out: Path) -> None:
    fig = plt.figure(figsize=(11, 8.6), layout="constrained")
    gs = fig.add_gridspec(3, 1)
    o, e = autumn(a["oi"], NOW), autumn(a["ersst6"], NOW)
    warm = np.arange(-6, 6.1, 0.5)
    for k, (z, name) in enumerate(
        ((o, "OISST: satellites, buoys, ships and floats"), (e, "ERSSTv6: buoys, ships and floats only"))
    ):
        ax = geo(fig, gs[k])
        ax.set_title(name)
        c = paint(ax, z, warm, "RdBu_r")
        fig.colorbar(c, ax=ax, label="Anomaly (°C)", ticks=np.arange(-6, 7, 2), shrink=0.9)
    ax = geo(fig, gs[2])
    ax.set_title("ERSSTv6 minus OISST")
    c = paint(ax, e - o, np.arange(-1.4, 1.41, 0.2), "PuOr_r")
    fig.colorbar(c, ax=ax, label="Difference (°C)", ticks=[-1.2, -0.6, 0, 0.6, 1.2], shrink=0.9)
    fig.suptitle(f"September–November {NOW}. Box: the Niño-3.4 region")
    house.source(fig, SOURCE)
    save(fig, out, "maps")


def fig_events(a: dict, out: Path) -> None:
    years = (*PAST, NOW)
    fig = plt.figure(figsize=(11, 11.5), layout="constrained")
    gs = fig.add_gridspec(len(years), 1)
    axes = []
    for k, y in enumerate(years):
        ax = geo(fig, gs[k])
        c = paint(ax, autumn(a["ersst6"], y) - autumn(a["oi"], y), np.arange(-1.4, 1.41, 0.2), "PuOr_r")
        ax.set_title(str(y), color=palette.EVENT_NOW if y == NOW else house.INK)
        axes.append(ax)
    fig.colorbar(c, ax=axes, label="ERSSTv6 minus OISST (°C)", ticks=[-1.2, -0.6, 0, 0.6, 1.2], shrink=0.5)
    fig.suptitle("The same difference in five El Niño autumns, September–November")
    house.source(fig, SOURCE)
    save(fig, out, "events")


def fig_buoys(d: dict, t: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    x = np.arange(160, 270.1, 0.5)
    for k, name, colour in (("fine", "OISST", OI), ("ersst6", "ERSSTv6", ER)):
        ax.plot(x, autumn(d[k], NOW).interp(lat=0, lon=x), color=colour, lw=2.8, label=name)
    b = (
        t[(t["latitude"] == 0) & (t["m"] >= f"{NOW}-09") & (t["m"] <= f"{NOW}-11")]
        .groupby("longitude")["T_25"]
        .agg(["mean", "size"])
    )
    b = b[b["size"] == 3]
    ax.plot(b.index, b["mean"], "o", ms=10, color=house.INK, label="Buoys", zorder=5)
    ax.set_xticks(
        [165, 180, 190, 205, 220, 235, 250, 265], ["165°E", "180°", "170°W", "155°W", "140°W", "125°W", "110°W", "95°W"]
    )
    ax.set(ylabel="Sea-surface temperature (°C)", xlim=(160, 270))
    ax.set_title(f"Along the equator, September–November {NOW}")
    ax.legend(loc="lower left")
    house.source(fig, SOURCE + "; TAO/TRITON buoys (NOAA PMEL)")
    save(fig, out, "buoys")


def fig_beyond(tables: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    edges = np.arange(-1.25, 2.3, 0.5)
    ax.axhline(0, color=palette.ROLE["zero"], lw=1)
    ax.axvline(0, color=palette.ROLE["zero"], lw=1, ls="--")
    for y, t in tables.items():
        g = t.groupby(pd.cut(t["margin"], edges), observed=False)["gap"].agg(["mean", "size"])
        g = g[g["size"] >= 20]
        mid = [i.mid for i in g.index]
        colour, w = (palette.EVENT_NOW, 3.2) if y == NOW else (palette.EVENT.get(y, house.MUTED), 2)
        ax.plot(mid, g["mean"], "-o", color=colour, lw=w, ms=6, label=str(y))
    ax.set(xlabel="How far OISST was above ERSST's own record for the month (°C)", ylabel="ERSSTv6 minus OISST (°C)")
    ax.set_title("The further past the record, the more ERSST falls short")
    ax.legend(title="Sep–Nov", loc="lower left")
    house.source(fig, SOURCE + ". 2° cells, 10°S–10°N, 180°–80°W; averages of 20 cells or more.")
    save(fig, out, "beyond")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    house.apply()
    d = load(args.data)
    a = {k: anomaly(d[k]) for k in ("oi", "ersst6", "ersst5")}
    n = pd.DataFrame({k: box(a[k]) for k in a})
    n["abs_oi"], n["abs_ersst6"], n["abs_ersst5"] = box(d["oi"]), box(d["ersst6"]), box(d["ersst5"])
    mur = json.loads((args.data / "mur.json").read_text())
    s = pd.Series(mur["sst"], index=pd.to_datetime(mur["dates"]), dtype=float)
    n["abs_mur"] = s.groupby(months(s.index)).mean()
    n = n.dropna(subset=["oi", "ersst6"])
    t = at_buoys(d, args.data)
    tables = {y: beyond(d, a, y) for y in (*PAST, NOW)}
    gap = n["oi"] - n["ersst6"]
    fig_gap(gap, args.out)
    fig_maps(a, args.out)
    fig_events(a, args.out)
    fig_buoys(d, t, args.out)
    fig_beyond(tables, args.out)

    three = gap.rolling(3).mean().dropna()
    inside = t[(t["latitude"].abs() <= 5) & t["longitude"].between(190, 240)].groupby("m")
    miss = inside[["fine", "ersst6"]].mean().assign(n=inside.size())
    miss = miss[miss["n"] >= 5]
    equator = t[(t["latitude"] == 0) & (t["m"] >= f"{NOW}-09")].groupby("longitude")[["T_25", "fine", "ersst6"]].mean()
    numbers = {
        "through": str(n.index[-1])[:7],
        "nino34_by_month": {str(k)[:7]: r3(v) for k, v in n[f"{NOW}-01":].iterrows()},
        "autumn": {y: r3(sel(n, y).mean()) for y in (*PAST, NOW)},
        "gap_past_3mo": {"max": round(three[: str(NOW - 1)].max(), 3), "min": round(three[: str(NOW - 1)].min(), 3)},
        "gap_v5_past_3mo_sd": round((n["oi"] - n["ersst5"])[: str(NOW - 1)].rolling(3).mean().std(), 3),
        "gap_past_3mo_sd": round(three[: str(NOW - 1)].std(), 3),
        "buoys_autumn": {y: r3(sel(miss, y).mean()) for y in (1997, 2015, 2023, NOW)},
        "buoys_past_months": {"n": int((miss.index.year < NOW).sum()), "sd": r3(miss[miss.index.year < NOW].std()), "mean": r3(miss[miss.index.year < NOW].mean())},
        "buoys_equator": {str(k): r3(v) for k, v in equator.iterrows()},
        "beyond": {y: {"r": round(float(x.corr().iloc[0, 1]), 2), "slope": round(float(np.polyfit(x["margin"], x["gap"], 1)[0]), 2),
                       "bins": {str(k): [round(v["mean"], 2), int(v["size"])] for k, v in x.groupby(pd.cut(x["margin"], [-9, 0, 0.5, 1, 1.5, 9]), observed=False)["gap"].agg(["mean", "size"]).iterrows() if v["size"]}}
                   for y, x in tables.items()},
    }  # fmt: skip
    (args.out / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
