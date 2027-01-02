#!/usr/bin/env python3
"""What the colder members of an AIFS-SUBS run have in common: the 500 hPa pattern that goes before its coldest week.

    python aifs_ddcause.py --date 20261224 --work DIR --site SITE     (after aifs_ddtail.py, with its files, the members'
                                                                      500 hPa heights and the run's own file)
    -> assets/aifssubs/aifssubs_ddcause.webp, assets/aifssubs/data/aifssubs_ddcause.json

  week     of the weeks of aifs_ddtail.py from day FIRST on, the one with the highest chance of a cold day of SIGMAS or
           more; with none, the one whose coldest members come nearest to it
  members  the SHOWN members with the coldest day in that week, each as its height departure from the ERA5 1991-2020
           normal over the BEFORE days ahead of the week
  link     over all the members, a member's mean heating demand in the week (departure in standard deviations) against
           its heights before the week and during it: the height that goes with one standard deviation more demand
           between the members. Dots: the correlation differs from zero by its t test, Benjamini-Hochberg at Q over the
           points north of SOUTH of both maps
  places   the same correlation for the means of a few regions and the 10 hPa wind at 60 N before the week, with its 95 %
           range; Benjamini-Hochberg at Q over them

The members of one run started on one day: the figure says what sets its colder members apart, not what brings cold in
general.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import aifs_ddtail as T
import house
import subx_maps

FIRST, BEFORE, SHOWN, Q, SOUTH = 8, 10, 3, 0.05, 20.0
LAT, LON = np.arange(90, -90.1, -2.5), np.arange(0, 360, 2.5)
PLACES = (  # name, the words of a colder member's higher and lower value, south, north, west, east
    ("Alaska and Yukon height", "higher heights over Alaska", "lower heights over Alaska", 55, 75, 190, 235),
    ("North Pacific height", "higher heights over the North Pacific", "a deeper Aleutian low", 35, 50, 170, 220),
    ("Greenland height", "higher heights over Greenland", "lower heights over Greenland", 60, 80, 280, 340),
    ("Polar cap height", "higher heights over the pole", "lower heights over the pole", 65, 90, 0, 360),
)
WIND = ("Zonal-mean zonal wind, 60°N 10 hPa", "a stronger polar vortex", "a weaker polar vortex")


def heights(work: Path, date: str) -> np.ndarray:
    """(member, lead day, lat, lon): 500 hPa height less the ERA5 normal, m, on the members' 2.5 deg grid."""
    f = np.load(work / f"aifssubs_z500_{date}.npz")
    normal = np.load(work / f"aifssubs_clim_{date}.npz")["d_zg500"]
    # the normal's 1.5 deg rows and columns to 2.5 deg, longitude round the date line
    lat, lon = np.arange(90, -90.1, -1.5), np.arange(0, 361, 1.5)
    x = np.concatenate([normal, normal[..., :1]], -1)
    j = np.searchsorted(lon, LON, "right") - 1
    w = (LON - lon[j]) / 1.5
    x = x[..., j] * (1 - w) + x[..., j + 1] * w
    i = np.minimum(np.searchsorted(-lat, -LAT, "right") - 1, len(lat) - 2)
    w = ((lat[i] - LAT) / 1.5)[:, None]
    x = x[:, i] * (1 - w) + x[:, i + 1] * w
    return f["q"].astype("float32") / float(f["scale"]) + float(f["offset"]) - x.astype("float32")


def region(field, south, north, west, east) -> np.ndarray:
    """Area means of (..., lat, lon)."""
    i = np.flatnonzero((LAT >= south) & (LAT <= north))  # noqa: SIM300
    j = np.flatnonzero((LON >= west) & (LON <= east))  # noqa: SIM300
    w = np.cos(np.deg2rad(LAT[i])) + 1e-9
    return (field[..., i, :][..., j].mean(-1) * w).sum(-1) / w.sum()


def linked(x, y) -> tuple:
    """(correlation, p, the change of x with one standard deviation of y) between the members, (member, ...)."""
    n = len(y)
    a, b = x - x.mean(0), (y - y.mean()) / y.std()
    slope = np.tensordot(b, a, 1) / n
    r = slope / np.maximum(a.std(0), 1e-9)
    return r, 2 * stats.t.sf(np.abs(r) * np.sqrt((n - 2) / np.maximum(1 - r**2, 1e-12)), n - 2), slope


def beyond(p) -> np.ndarray:
    """Benjamini-Hochberg at Q."""
    p = np.asarray(p)
    order = np.sort(p.ravel())
    ok = order <= Q * np.arange(1, p.size + 1) / p.size
    return p <= (order[ok].max() if ok.any() else -1)


def coldest_week(days, z) -> slice:
    """The days of the week with the highest chance of a cold day, among those from day FIRST on."""
    weeks = [slice(i, i + 7) for i in range(FIRST - 1, len(days) - 6, 7)]
    return max(weeks, key=lambda s: (T.chance(z[..., s], 1), np.percentile(z[..., s].max(-1).mean(0), 97), -s.start))


def headline(places) -> str:
    """What sets the colder members apart before the week, in words."""
    said = [p["words"] for p in sorted(places, key=lambda p: -abs(p["r"])) if p["sure"]][:2]
    return (
        f"Before the week, the colder members have {' and '.join(said)}"
        if said
        else "Nothing before the week sets the colder members apart"
    )


def figure(init, span, ahead, members, maps, dots, places, out: Path):
    house.apply()
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt

    plate = ccrs.PlateCarree()
    week = f"{span[0]:%-d %b} – {span[-1]:%-d %b}"
    before = f"{ahead[0]:%-d %b} – {ahead[-1]:%-d %b}"
    fig = plt.figure(figsize=(16, 12.6))
    grid = fig.add_gridspec(2, 3, left=0.03, right=0.97, top=0.835, bottom=0.115, hspace=0.42, wspace=0.08)
    around = np.r_[LON, 360]
    closed = lambda x: np.concatenate([x, x[:, :1]], 1)  # noqa: E731

    def draw(at, field, step, title, mask=None):
        ax = fig.add_subplot(at, projection=ccrs.NorthPolarStereo(central_longitude=-100))
        ax.set_extent([-180, 180, SOUTH, 90], plate)
        levels = step * np.r_[-6:0, 1:7]
        north = LAT >= 0
        im = ax.contourf(
            around,
            LAT[north],
            closed(field[north]),
            levels,
            colors=subx_maps.shades(levels, "RdBu_r"),
            extend="both",
            transform=plate,
        )
        ax.add_feature(cfeature.COASTLINE.with_scale("110m"), lw=0.8, edgecolor="#4a4a46")
        if mask is not None:
            i, j = np.nonzero(mask & (LAT < 87)[:, None] & (LAT >= SOUTH)[:, None])
            every = np.maximum(2, np.round(2 / np.cos(np.deg2rad(LAT[i])))).astype(int)  # wider apart near the pole
            thin = (i % 2 == 0) & (j % every == 0)
            ax.scatter(LON[j[thin]], LAT[i[thin]], s=5, color=house.INK, lw=0, transform=plate)
        ax.set_title(title, loc="left", fontsize=12.5)
        return ax, im

    def bar(axes, im, label):
        a, b = (ax.get_position() for ax in (axes[0], axes[-1]))
        wide = min(0.42, 0.9 * (b.x1 - a.x0))
        cax = fig.add_axes([(a.x0 + b.x1 - wide) / 2, a.y0 - 0.025, wide, 0.011])
        fig.colorbar(im, cax=cax, orientation="horizontal", label=label, ticks=im.levels[[0, 2, 4, 7, 9, 11]])

    top = [
        draw(grid[0, k], m["map"], 50, f"Member {m['name']}: {m['peak']:.1f}σ on {m['day']:%-d %b}")
        for k, m in enumerate(members)
    ]
    bar([ax for ax, _ in top], top[0][1], f"500 hPa height against normal over {before}, m")
    low = [
        draw(grid[1, k], maps[k], 10, title, dots[k])
        for k, title in enumerate((f"All members, before: {before}", f"All members, that week: {week}"))
    ]
    bar(
        [ax for ax, _ in low],
        low[0][1],
        "height that goes with 1σ more demand between the members, m (dots: significant)",
    )

    box = grid[1, 2].get_position(fig)
    ax = fig.add_axes([box.x0 + 0.03, box.y0 + 0.035, box.width - 0.03, box.height - 0.035])
    for y, p in enumerate(places):
        colour = house.ACCENT if p["sure"] else "#a8b4c4"
        ax.barh(y, p["r"], 0.42, color=colour)
        ax.plot([0, 0], [y - 0.24, y + 0.24], color=house.INK, lw=1)
        ax.plot(p["range"], [y, y], color=house.INK, lw=1.6)
        ax.text(-0.72, y - 0.42, f"{p['name']}: {p['r']:+.2f}".replace("-", "−"), fontsize=11.5, color=house.INK)
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(len(places) - 0.5, -0.85)
    ax.set_yticks([])
    ax.set_xlabel("correlation with demand that week")
    ax.set_title(f"Before: {before} (pale: could be chance)", loc="left", fontsize=12.5)

    fig.text(0.03, 0.966, "AIFS-SUBS: what goes before the coldest members' cold", fontsize=17, fontweight="semibold")
    fig.text(0.03, 0.938, headline(places), fontsize=15, fontweight="semibold", color=house.INK)
    fig.text(
        0.03,
        0.888,
        f"The week with the highest risk of a cold day in US gas-weighted heating demand: {week}. Top: its {len(members)} coldest members.\n"
        f"Bottom: what goes with more demand across all the members. Run of {init:%-d %b %Y} 00Z; one run, not a general rule.",
        fontsize=11,
        color=house.INK2,
    )
    house.source(
        fig, "ECMWF AIFS-SUBS v0.1 (beta), run for this site. Normal: ERA5 1991–2020. Demand by NOAA CPC's method."
    )
    fig.savefig(out, dpi=125)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--work", required=True, help="the directory aifs_ddtail.py reads")
    ap.add_argument("--site", default=str(HERE.parents[1]))
    a = ap.parse_args()
    init, work = pd.Timestamp(a.date), Path(a.work)
    out = Path(a.site) / "assets" / "aifssubs"
    page = out / "data" / "aifssubs.json"
    meta = json.loads(page.read_text()) if page.exists() else {}
    record = T.Record(np.load(work / "aifssubs_degdays_fit.npz"))
    run = T.standard(a.date, work, record, np.load(work / "aifssubs_drift_t2m.npz"))
    if run is None:  # out of the hindcast's season
        page.write_text(json.dumps(meta | {"ddcause": False}, indent=1))
        return 0
    days, z = run  # days[i] is lead day i + 1, as in the height files
    week = coldest_week(days, z)
    ahead = slice(max(0, week.start - BEFORE), week.start)
    each = z.mean(0)[:, week]
    demand, peak = each.mean(1), each.max(1)
    names = [str(int(str(m).lstrip("m"))) for m in np.load(work / f"aifssubs_t2m_{a.date}.npz")["members"]]

    height = heights(work, a.date)
    before, during = height[:, ahead].mean(1), height[:, week].mean(1)
    own = np.load(work / f"aifssubs2_{a.date}.npz")
    wind = own["s"][:, own["scalars"].astype(str).tolist().index("u6010N"), ahead].mean(1)

    maps = [linked(x, demand) for x in (before, during)]
    north = LAT >= SOUTH
    sure = beyond(np.stack([p[north] for _, p, _ in maps]))
    dots = np.zeros((2, *before.shape[1:]), bool)
    dots[:, north] = sure

    places = []
    values = [(name, up, down, region(before, *box)) for name, up, down, *box in PLACES] + [(*WIND, wind)]
    for name, up, down, x in values:
        r, p, _ = linked(x, demand)
        reach = np.tanh(np.arctanh(r) + np.array([-1.96, 1.96]) / np.sqrt(len(x) - 3))
        places.append(
            {
                "name": name,
                "words": up if r > 0 else down,
                "r": round(float(r), 3),
                "range": [round(float(v), 3) for v in reach],
                "p": round(float(p), 5),
            }
        )
    for place, ok in zip(places, beyond([p["p"] for p in places])):
        place["sure"] = bool(ok)

    members = [
        {"name": names[m], "peak": float(peak[m]), "day": days[week][each[m].argmax()], "map": before[m]}
        for m in np.argsort(-peak)[:SHOWN]
    ]
    figure(init, days[week], days[ahead], members, [m[2] for m in maps], dots, places, out / "aifssubs_ddcause.webp")
    (out / "data" / "aifssubs_ddcause.json").write_text(
        json.dumps(
            {
                "init": f"{init:%Y-%m-%d} 00Z",
                "week": [f"{d:%Y-%m-%d}" for d in days[week][[0, -1]]],
                "before": [f"{d:%Y-%m-%d}" for d in days[ahead][[0, -1]]],
                "headline": headline(places),
                "members": [
                    {"name": m["name"], "peak": round(m["peak"], 2), "day": f"{m['day']:%Y-%m-%d}"} for m in members
                ],
                "places": places,
                "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
            }
        )
    )
    page.write_text(json.dumps(meta | {"ddcause": headline(places)}, indent=1))
    print(headline(places), places)
    return 0


if __name__ == "__main__":
    sys.exit(main())
