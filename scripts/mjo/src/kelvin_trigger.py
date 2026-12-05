#!/usr/bin/env python3
"""Kelvin wave trigger watch: the South Pacific wave train that sets off convectively coupled Kelvin waves over the
eastern Pacific, in every AIFS-ENS member to day 10.

In May-September (build_kelvin_trigger.py, ERA5 1991-2020) a wave train along 20-35S whose northern end reaches the
equator near 110-100W comes before the Kelvin waves that cross 90W: on a day its index is in the top fifth of the
season's days, a passage follows within 2-5 days 1.4 times as often as on the other days. This product projects each
member's 200 hPa meridional wind on that pattern:

  forecast   the control and the 50 perturbed members' v at 200 hPa at each 00 UTC valid time to day 10 (the files the
             MJO chart's run already fetched), as 1.5-degree means (7 x 7 points of 0.25 degrees), less the ERA5
             normal, projected on the pattern and standardised as in the reference
  record     the control's 0-h field of each 00 UTC run (its analysis), one value a day, for the watch's own track
             record; a 12 UTC run adds nothing to it

Outputs
  assets/sst/kelvin_trigger.webp       the members' index by day with the threshold, and the share of members above it
  assets/sst/data/kelvin_trigger.json  the same numbers, the record and the reference's statistics

The tropical waves page shows it in May-September only (season:kwtrig); it runs year-round so the record is unbroken.

    python kelvin_trigger.py --date 20261205 --time 00
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts" / "ecmwf"))
sys.path.insert(0, str(REPO / "scripts" / "lib"))
from doycal import noleap_doy

REF = HERE.parent / "data" / "reference" / "kelvin_trigger_ref.nc"
DAYS = 10  # forecast days shown
RECORD = 150  # days of the record kept
SHOW = 45  # days of the record drawn
BOX = 3  # half-width of the 7 x 7 mean (0.25-degree points)
HARM = 3  # harmonics of the common-year day in the v200 normal


def harmonics(dates) -> np.ndarray:
    """The normal's regressors at `dates`: a constant and HARM sine-cosine pairs of the common-year day."""
    x = 2 * np.pi * (noleap_doy(dates) - 1) / 365.0
    return np.column_stack([np.ones_like(x)] + [f(k * x) for k in range(1, HARM + 1) for f in (np.sin, np.cos)])


def coarse(da: xr.DataArray, lat: np.ndarray, lon: np.ndarray) -> xr.DataArray:
    """0.25-degree fields -> 1.5-degree means centred on (lat, lon), as the ERA5 store's grid."""
    da = da.assign_coords(longitude=da.longitude % 360).sortby("longitude").sortby("latitude")
    da = da.sel(latitude=slice(lat.min() - 1, lat.max() + 1), longitude=slice(lon.min() - 1, lon.max() + 1))
    m = da.rolling(latitude=2 * BOX + 1, longitude=2 * BOX + 1, center=True).mean()
    return m.sel(latitude=lat, longitude=lon, method="nearest", tolerance=0.01)


def member_index(date: str, hh: str, ref: xr.Dataset):
    """(valid days, z (day, member)) to DAYS, the control first, and the record's (day, value) (None from a 12 UTC
    run)."""
    import download_aifs
    import store as ecmwf

    steps = tuple(download_aifs.rmm_steps(hh))
    cyc = ecmwf.Cycle(date, hh)
    init = pd.Timestamp(f"{date[:4]}-{date[4:6]}-{date[6:]}T{hh}:00")
    lat, lon = ref.latitude.values, ref.longitude.values
    pat = ref["pattern"].values
    coef = ref["coef"].values.reshape(ref.sizes["harmonic"], -1)

    def open_v(typ):
        da = xr.open_dataset(
            ecmwf.ensure(cyc, ecmwf.Spec("aifs-ens", typ, "v", "pl", (200,), steps)),
            engine="cfgrib",
            backend_kwargs={"indexpath": ""},
        )["v"]
        return da.sel(isobaricInhPa=200) if "isobaricInhPa" in da.dims else da

    cf, pf = open_v("cf"), open_v("pf")
    days, zm, first = [], [], None
    for h in steps:
        valid = init + pd.Timedelta(hours=int(h))
        lead = (valid.normalize() - init.normalize()).days
        if valid.hour != 0 or lead > DAYS:
            continue
        step = np.timedelta64(int(h), "h")
        p = pf.sel(step=step).load()
        if p.sizes["number"] != ecmwf.PF_MEMBERS:
            raise SystemExit(f"kelvin_trigger: {p.sizes['number']} members of v at +{h} h")
        c = cf.sel(step=step).load()
        fields = np.concatenate([coarse(c, lat, lon).values[None], coarse(p, lat, lon).values])
        if not np.isfinite(fields).all():
            raise SystemExit(f"kelvin_trigger: the members' v at +{h} h does not cover 40S-10N, 180-40W")
        normal = (harmonics(pd.DatetimeIndex([valid])) @ coef).reshape(lat.size, lon.size)
        z = (((fields - normal) * pat).sum(axis=(1, 2)) - ref.attrs["mean"]) / ref.attrs["std"]
        if int(h) == 0:  # a 00 UTC run's analysis; a 12 UTC run's first 00 UTC field is a forecast
            first = (valid.normalize(), float(z[0]))
        if lead >= 1:
            days.append(valid.normalize())
            zm.append(z)
    if len(days) < DAYS:
        raise SystemExit(f"kelvin_trigger: only {len(days)} forecast days in the run")
    return init, pd.DatetimeIndex(days), np.array(zm), first


def render(init, days, zm, rec: pd.Series, thr: float, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    house.apply()
    fig = plt.figure(figsize=(15, 5.6), dpi=110)
    ax = fig.add_axes([0.055, 0.36, 0.93, 0.5])
    bx = fig.add_axes([0.055, 0.1, 0.93, 0.19], sharex=ax)
    rec = rec[rec.index >= days[0] - pd.Timedelta(days=SHOW)]
    for k in range(zm.shape[1]):
        ax.plot(days, zm[:, k], color="#8aa3c4", lw=0.7, alpha=0.45)
    ax.plot(days, np.median(zm, axis=1), color="#274b7a", lw=2.2, label="Member median")
    if len(rec):
        ax.plot(rec.index, rec.values, color=house.INK, lw=1.8, marker="o", ms=3, label="Analysis")
    ax.axhline(thr, color="#b4541f", lw=1.4, ls=(0, (5, 3)))
    ax.text(days[-1], thr, "  top fifth of May–September days", color="#b4541f", fontsize=9.5, va="bottom", ha="right")
    ax.axhline(0, color="#9a958c", lw=0.8)
    ax.axvline(init.normalize(), color="#9a958c", lw=0.8, ls=":")
    ax.set_ylabel("Wave train index (sd)")
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, ncol=2)
    share = (zm >= thr).mean(axis=1) * 100
    bx.bar(days, share, width=0.7, color="#274b7a")
    bx.set_ylim(0, 100)
    bx.set_yticks([0, 50, 100])
    bx.set_ylabel("Members above (%)")
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    for a in (ax, bx):
        a.grid(axis="y", color="#e4e2dc", lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), visible=False)
    fig.text(0.055, 0.965, f"Kelvin wave triggers · AIFS-ENS · {init:%-d %b %Y %H} UTC", fontsize=13,
             fontweight=600, color=house.INK, va="top")  # fmt: skip
    fig.text(0.055, 0.915, "Each member's South Pacific wave train into the eastern Pacific (200 hPa), days 1–10",
             fontsize=10, color=house.MUTED, va="top")  # fmt: skip
    house.clear(fig, 110)
    fig.savefig(out, dpi=110, facecolor="white", pil_kwargs={"quality": 86, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", required=True)
    ap.add_argument("--time", default="00")
    ap.add_argument("--json", default=str(REPO / "assets/sst/data/kelvin_trigger.json"))
    ap.add_argument("--out", default=str(REPO / "assets/sst/kelvin_trigger.webp"))
    a = ap.parse_args()
    with xr.open_dataset(REF) as r:
        ref = r.load()
    init, days, zm, first = member_index(a.date, a.time, ref)
    thr = float(ref.attrs["threshold"])
    try:
        old = json.loads(Path(a.json).read_text())
        rec = pd.Series(old["record"]["z"], index=pd.DatetimeIndex(old["record"]["dates"]))
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        rec = pd.Series(dtype=float)
    if first is not None:
        rec[first[0]] = first[1]
    rec = rec.sort_index()
    if len(rec):
        rec = rec[rec.index > rec.index[-1] - pd.Timedelta(days=RECORD)]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    render(init, days, zm, rec, thr, out)
    season = json.loads(ref.attrs["season"])
    doc = {
        "generated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%MZ"),
        "init": init.strftime("%Y-%m-%dT%HZ"),
        "model": "AIFS-ENS",
        "in_season": bool(init.month in season),
        "threshold": round(thr, 3),
        "dates": days.strftime("%Y-%m-%d").tolist(),
        "members": np.round(zm, 2).tolist(),
        "share_above": np.round((zm >= thr).mean(axis=1), 3).tolist(),
        "record": {"dates": rec.index.strftime("%Y-%m-%d").tolist(), "z": [round(float(x), 2) for x in rec.values]},
        "reference": json.loads(ref.attrs["stats"]),
    }
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(doc, separators=(",", ":")))
    print(f"kelvin_trigger {init:%Y-%m-%d %H}Z: members above the line by day {doc['share_above']}; analysis {first}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
