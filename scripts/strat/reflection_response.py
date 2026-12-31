#!/usr/bin/env python3
"""What the AIFS-SUBS members with a reflection event do after it, for reflection.html.

    python reflection_response.py build     -> reference/reflection_response.nc, from the past forecasts (offline)

`build` takes every member of the model's past forecasts that starts an event (reflection.py) after its first day, and
averages 500 hPa height, sea-level pressure and 2 m temperature over WINDOWS of days from the start, less the mean of all
the members of the same start date and lead and their trend over the years. The members of one winter count as one sample.

draw() is called by reflection_ext.py live: assets/aifssubs/aifssubs_reflection_after_<field>.webp, one row each for ERA5's
events (reference/reflection_after.nc), the past forecasts' and the run's own, whose event members are set against its other
members on the same days and tested on as many members drawn at random. With fewer than LEAST events the run has no row.
<field>_phone.webp has the same maps one below the other, by window.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyproj  # noqa: F401  before eccodes loads its own libproj

import numpy as np
import pandas as pd
import xarray as xr
from quantmet.stats import benjamini_hochberg

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(HERE.parent / d) for d in ("aifssubs", "gefs", "lib"))]
import reflection as RI

OUT = RI.REF / "reflection_response.nc"
WINDOWS = ((1, 5), (6, 12), (13, 24))  # days from the start of the event, the first counted as 0
LEAST = 5  # events
DRAWS = 1000
LAT, LON = 90.0 - 2.5 * np.arange(29), 2.5 * np.arange(144)
SHOWN = np.ix_((LAT >= 20) & (LAT <= 80), (LON >= 150) & (LON <= 310))
LEVELS = {"z500": np.arange(-120, 121, 20), "slp": np.arange(-9, 9.1, 1.5), "t2m": np.arange(-6, 6.1, 1)}


def after(x: np.ndarray, start: int) -> np.ndarray:
    """(window, field, lat, lon) of one member's (field, day, lat, lon); NaN where the forecast ends too early."""
    out = np.full((len(WINDOWS), x.shape[0], *x.shape[2:]), np.nan, "float32")
    for w, (a, b) in enumerate(WINDOWS):
        part = x[:, start + a : start + b + 1]
        if part.shape[1] >= 0.6 * (b - a + 1):
            out[w] = part.mean(1)
    return out


def coarse(x: np.ndarray) -> np.ndarray:
    """The 1.5 degree globe on LAT, LON."""
    i, j = (90 - LAT) / 1.5, LON / 1.5
    i0, j0 = np.minimum(i.astype(int), 119), j.astype(int)
    u, v = (i - i0)[:, None], j - j0
    x = x[..., i0, :] * (1 - u) + x[..., i0 + 1, :] * u
    return x[..., j0] * (1 - v) + x[..., (j0 + 1) % 240] * v


def past_fields(init: pd.Timestamp) -> np.ndarray:
    """(member, field, day, lat, lon) of one past forecast."""
    import drift_test as DT
    import gefs_daily as GD
    import tail_test as TT

    name = f"{init:%m%d}_{init.year}.npz"
    z = TT.arrays(f"{DT.RELEASE}hc_{name}", ("m_zg500", "m_mslp", "d_t2m"))
    first = GD.unpack("t2m", TT.arrays(f"{TT.DAILY}hcd_{name}", ("m0_t2m",))["m0_t2m"])
    t2m = np.stack([first, 2 * GD.unpack("t2m", z["d_t2m"]) - first])  # d_: the mean of the two members
    z500, slp = (GD.unpack(k, z[f"m_{k}"])[:, :, : len(LAT)] for k in ("zg500", "mslp"))
    return np.stack([z500, slp / 100, coarse(t2m)], 1).astype("float32")


def build() -> int:
    from types import SimpleNamespace

    import reflection_ext as RE
    from build_reflection_twins import tested

    obs, vortex = RI.era5_boxes(), RI.vortex()
    scale = RI.norm(obs)
    inits, raw = RE.past(SimpleNamespace(model="aifssubs"))
    with ThreadPoolExecutor(12) as pool:
        x = np.stack(list(pool.map(past_fields, inits)))
    starts = pd.DatetimeIndex(inits)
    winter, date = np.asarray(starts.year + (starts.month >= 8)), starts.strftime("%m%d")
    for d in np.unique(date):
        x[date == d] -= x[date == d].mean((0, 1), keepdims=True)
    year = (winter - winter.mean()) / np.sum((winter - winter.mean()) ** 2) ** 0.5
    slope = np.einsum("s,smfdij->fdij", year, x) / x.shape[1]
    cases, of = [], []
    for i, init in enumerate(inits):
        day1 = RE.days_of(init, 1)[0]
        ri = RI.index(RI.joined(obs, day1, raw[i, ..., :2], scale))
        v = RI.joined_vortex(vortex, day1, raw[i, ..., 2:])
        for m in range(x.shape[1]):
            found = RI.verdict(ri[m], v[m], RI.BEFORE)
            if found and found[0] == "event" and found[1] >= RI.BEFORE:
                cases.append(after(x[i, m] - year[i] * slope, found[1] - RI.BEFORE))
                of.append(winter[i])
    cases, of = np.stack(cases), np.array(of)
    data = {}
    for f, k in enumerate(LEVELS):
        mean, p = [], []
        for w in range(len(WINDOWS)):
            c = cases[:, w, f][:, *SHOWN]
            ok = np.isfinite(c[:, 0, 0])
            for q, value in zip((mean, p), tested(c[ok], of[ok]), strict=True):
                q.append(value)
        sig = benjamini_hochberg(np.stack(p).ravel(), 0.10).reshape(np.shape(p))
        print(k, "share of the cells significant", sig.mean((1, 2)).round(2))
        dims = ("window", "latitude", "longitude")
        data[f"{k}_mean"], data[f"{k}_sig"] = (dims, np.stack(mean).astype("float32")), (dims, sig.astype("int8"))
    out = xr.Dataset(data, {"window": [a for a, _ in WINDOWS], "latitude": LAT[SHOWN[0].ravel()], "longitude": LON[SHOWN[1].ravel()]})  # fmt: skip
    out.attrs = {"events": len(of), "winters": len(set(of)), "first": int(of.min()), "last": int(of.max())}
    out.to_netcdf(OUT, encoding={k: {"zlib": True, "complevel": 9} for k in data})
    print(f"wrote {OUT.name}: {out.attrs}")
    return 0


def run_fields(folder: Path, init: pd.Timestamp) -> np.ndarray | None:
    """(member, field, day, lat, lon) of a live run, or None where the folder lacks its files."""
    low, high = (folder / f"aifssubs_{k}_{init:%Y%m%d}.npz" for k in ("low", "z500"))
    if not (low.exists() and high.exists()):
        return None
    with np.load(low) as f, np.load(high) as g:
        z500 = g["q"][:, :, : len(LAT)] / float(g["scale"]) + float(g["offset"])
        return np.stack([z500, f["qmsl"][:, :, : len(LAT)] / 10.0, f["qt2m"] / 10.0], 1).astype("float32")


def against_the_rest(x: np.ndarray, first: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean of the members whose event starts on forecast day `first` (counted from 0; negative for none) less the others
    on the same days, and its p on as many of the others drawn at random -> (window, field, lat, lon) each."""
    has = np.flatnonzero(first >= 0)
    rest = np.flatnonzero(first == RI.NO_EVENT)
    x = x[..., SHOWN[0], SHOWN[1]] - x[rest][..., SHOWN[0], SHOWN[1]].mean(0)
    mean = np.mean([after(x[m], first[m]) for m in has], 0)
    pool = {d: np.stack([after(x[m], d) for m in rest]) for d in set(first[has])}
    rng = np.random.default_rng(2022)
    beyond = np.zeros(mean.shape)
    for _ in range(DRAWS):
        beyond += np.abs(np.mean([pool[first[m]][rng.integers(len(rest))] for m in has], 0)) >= np.abs(mean)
    return mean, np.where(np.isfinite(mean), (beyond + 1) / (DRAWS + 1), 1.0)


def draw(doc: dict, first: np.ndarray, folder: Path, out: Path) -> None:
    """The figures of the run of `doc` (reflection_ext.py's), its members' events starting on the days `first`."""
    import house
    import matplotlib.pyplot as plt
    from reflection_past import FIELDS, save, sector

    init = pd.Timestamp(doc["init"])
    x = run_fields(folder, init)
    if x is None:
        print("no member fields of the run: the figures of what follows an event keep the previous run")
        return
    n, rest = int((first >= 0).sum()), int((first == RI.NO_EVENT).sum())
    mean, p = against_the_rest(x, first) if n >= LEAST else (None, None)
    with xr.open_dataset(RI.REF / "reflection_after.nc") as f, xr.open_dataset(OUT) as g:
        era5, past = f.sel(window=[a for a, _ in WINDOWS]).load(), g.load()
    lat, lon = LAT[SHOWN[0].ravel()], LON[SHOWN[1].ravel()]
    begin = sorted(init + pd.Timedelta(days=int(d) + 1) for d in first[first >= 0])
    when = f", starting {begin[0]:%-d %b} to {begin[-1]:%-d %b}" if begin else ""
    for k, (name, _, unit, cmap) in FIELDS.items():
        i = list(LEVELS).index(k)
        rows = [
            (f"Observed: {era5.attrs['events']} such events since {era5.attrs['first']}", era5.latitude, era5.longitude, era5[f"{k}_mean"].values, era5[f"{k}_sig"].values == 1),
            (f"AIFS-SUBS past forecasts: {past.attrs['events']} members with an event, {past.attrs['winters']} winters", lat, lon, past[f"{k}_mean"].values, past[f"{k}_sig"].values == 1),
        ]  # fmt: skip
        if mean is not None:
            sig = benjamini_hochberg(p[:, i].ravel(), 0.10).reshape(p[:, i].shape)
            rows.append(
                (f"This run: {n} members with an event{when}, less the {rest} without", lat, lon, mean[:, i], sig)
            )
        fig = plt.figure(figsize=(14.0, 12.6), dpi=112, facecolor=house.PAPER)
        gs = fig.add_gridspec(3, 3, left=0.03, right=0.97, top=0.84, bottom=0.088, hspace=0.36, wspace=0.04)
        for r, (label, la, lo, m, s) in enumerate(rows):
            for w, (a, b) in enumerate(WINDOWS):
                if not np.isfinite(m[w]).any():
                    continue
                ax, fill = sector(fig, gs[r, w], la, lo, m[w], s[w], LEVELS[k], cmap)
                ax.set_title(f"Days {a} to {b}", loc="left", fontsize=11.5)
            top = gs[r, 0].get_position(fig).y1
            fig.text(0.03, top + 0.033, label, fontsize=13.5, fontweight="bold", color=house.INK)
        if mean is None:
            box = gs[2, 0].get_position(fig)
            fig.text(0.03, box.y1 - 0.02, f"This run: {n} of {doc['members']} members start an event, too few to average.", fontsize=13.5, fontweight="bold", color=house.INK, va="top")  # fmt: skip
        bar = fig.colorbar(fill, cax=fig.add_axes([0.25, 0.052, 0.5, 0.013]), orientation="horizontal")
        bar.set_label(f"{name}, difference ({unit})")
        house.masthead(
            fig,
            f"AIFS-SUBS, RUN OF {init:%-d %b %Y}".upper(),
            f"{name} after a reflection event with a strong vortex",
            "Days from the start of the event. Dots where the difference is significant.",
        )
        save(fig, out / f"aifssubs_reflection_after_{k}.webp", house.PAPER)
        few = (
            ""
            if mean is not None
            else f"This run: {n} of {doc['members']} members start an event,\ntoo few to average."
        )
        stacked(
            rows,
            k,
            init,
            f"This run: {n} with an event less {rest} without",
            few,
            out / f"aifssubs_reflection_after_{k}_phone.webp",
        )


def stacked(rows: list, k: str, init: pd.Timestamp, run: str, few: str, path: Path) -> None:
    """The maps of draw()'s rows one below the other for a phone, those of one window together. `run` is the title of
    the run's own maps; `few` stands in for them where it has none."""
    import house
    import matplotlib.pyplot as plt
    from reflection_past import FIELDS, save, sector

    name, _, unit, cmap = FIELDS[k]
    shown = [(w, [q for q in rows if np.isfinite(q[3][w]).any()]) for w in range(len(WINDOWS))]
    wide, tall, title, head, top, foot = 6.0, 3.52, 0.34, 0.5, 1.75, 1.0  # inches: a map, its title, a window's heading
    high = top + sum(head + len(q) * (tall + title) for _, q in shown) + foot + (0.7 if few else 0)
    fig = plt.figure(figsize=(wide, high), dpi=112, facecolor=house.PAPER)
    y = high - top
    for w, maps in shown:
        a, b = WINDOWS[w]
        fig.text(0.03, (y - 0.12) / high, f"Days {a} to {b}", fontsize=15, fontweight="bold", color=house.INK, va="top")
        y -= head
        for label, la, lo, m, s in maps:
            y -= tall + title
            at = fig.add_gridspec(1, 1, left=0.03, right=0.97, bottom=y / high, top=(y + tall) / high)[0]
            ax, fill = sector(fig, at, la, lo, m[w], s[w], LEVELS[k], cmap)
            ax.set_title(label.split(":")[0] if label[0] != "T" else run, loc="left", fontsize=11.5)
    if few:
        fig.text(0.03, (y - 0.15) / high, few, fontsize=11.5, fontweight="bold", color=house.INK, va="top")
    bar = fig.colorbar(fill, cax=fig.add_axes([0.1, 0.62 / high, 0.8, 0.15 / high]), orientation="horizontal")
    bar.set_label(f"{name}, difference ({unit})")
    house.masthead(
        fig,
        f"AIFS-SUBS, RUN OF {init:%-d %b %Y}".upper(),
        f"{name} after a strong-vortex event",
        "Days from the event's start. Dots: significant.",
    )
    save(fig, path, house.PAPER, dpi=180)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("task", choices=["build"])
    ap.parse_args()
    return build()


if __name__ == "__main__":
    raise SystemExit(main())
