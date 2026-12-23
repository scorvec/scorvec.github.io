#!/usr/bin/env python3
"""AIFS-SUBS on the extended-range page, days 1-46: weekly-mean maps, the change since the previous run, the trend of each
calendar week over the last days' runs (TREND) and the daily loop of the fields in LOOPS, drawn by the GEFS page's own map code (gefs_live.map_figure, daily_loops) from a run file in the GEFS format.

The model is ECMWF's sub-seasonal machine-learning ensemble (AIFS-SUBS v0.1, a beta: 46 days at a 24 h step, about
100 km), run here from the IFS analysis because ECMWF publishes the weights and not the forecasts. Release
`aifs-subs-run` holds, per run, the members reduced as gefs_daily.Acc reduces GEFS (aifssubs2_<date>.npz) and the
normals the anomalies are taken against (aifssubs_clim_<date>.npz).

Anomalies are against the ERA5 1991-2020 normal of the start's hour on each valid day (the model's daily output is its
state at that hour; rain and outgoing longwave radiation are 24 h totals). No skill mask is drawn; 500 hPa height has its daily
global mean removed, as on the GEFS and GEPS maps. The fields of DRIFTING are taken against the model's own hindcast
climatology at the same lead: the ERA5 normal plus the model's drift, scaled down where twenty years cannot tell it from
sampling noise. That made them better in hindcast years left out of the drift (scripts/aifssubs/drift_test.py), the raw
climatology made rain worse, and on the other fields the drift did nothing or harm, so it is left in.
Outgoing longwave radiation is the exception: its normal is the model's own hindcast mean at the same lead
(scripts/aifssubs/hindcast.py normals), which takes the drift out with it, between the two weekly start dates about the
run's. A run more than a week outside the hindcast's season has no OLR maps.

A 12Z run (YYYYMMDD12) draws the maps alone: everything else on the page is made from the 00Z members.

    python aifs_subs.py --date YYYYMMDD[12] --work DIR --site SITE
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before eccodes)
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "lib"), str(HERE.parents[0] / "aifssubs")]
import gefs_daily as GD
import gefs_live as L
import member_detail as MD
import palette
import pandas as pd
import subx_maps as SM
from hindcast import STARTS, drift_at
from mjo_drift import smooth

NAME, PREFIX = "AIFS-SUBS", "aifssubs"
MODEL_COLOUR = palette.MODEL["aifs"]  # ECMWF's AIFS family
DRIFTING = ("t2m", "pr")
LOOPS = ("zg500",)  # the fields with a daily loop
# the trend figures: fields, views, and how many runs, a day or more apart (the archive holds a week of them)
TREND, TREND_VIEWS, TREND_RUNS = ("t2m", "pr", "zg500"), ("na", "nh"), 5
NOTE = "against the ERA5 1991–2020 normal"
NOTE_DRIFT = (
    "against the model's hindcast climatology at the same lead (20 winters), drawn toward the ERA5 1991–2020 normal "
    "where the two differ by no more than chance"
)
NOTE_OLR = "against the model's own hindcast of 20 winters in 1991–2020 at the same lead, so its drift is removed"
NORMALS = "https://github.com/scorvec/scorvec.github.io/releases/download/aifs-subs-ref-v1/aifssubs_hcnormal_{}.npz"


WEEKS = [(1, 7), (8, 14), (15, 21), (22, 28), (29, 35), (36, 42), (43, 46)]  # the model's 46 days; the last is short


def start_of(stamp: str) -> dt.datetime:
    """The start of the run named YYYYMMDD (00Z) or YYYYMMDDHH."""
    return dt.datetime.strptime(stamp.ljust(10, "0"), "%Y%m%d%H")


def valid_days(base: dt.date, n: int):
    """Day d (1..n) is the model's state d days after the start, at its hour."""
    return [base + dt.timedelta(days=d) for d in range(1, n + 1)]


def weeks(n: int) -> list:
    """The weeks a run of n days holds."""
    return [(a, b) for a, b in WEEKS if b <= n]


def span(i: int, w: tuple, days: list) -> str:
    a, b = w
    return f"{'Week ' + str(i + 1) if b - a == 6 else f'Days {a}–{b}'}   {days[a - 1]:%b %d} – {days[b - 1]:%b %d}"


def weekly_of(a, n: int):
    return np.stack([a[w0 - 1 : w1].mean(0) for w0, w1 in weeks(n)])


def olr_normal(base: dt.date, work: Path):
    """The hindcast's mean outgoing longwave radiation by lead day for a start on base, (days, lat, lon): linear between
    the weekly start dates either side, the nearest one alone up to a week outside them, None beyond. It is smoothed over
    lead days as the drifts are (mjo_drift.smooth): twenty years leave weather in a single day's mean."""
    first = base.year if base.month > 6 else base.year - 1  # the winter's December
    dates = [dt.date(first + (md[0] == "0"), int(md[:2]), int(md[2:])) for md in STARTS]
    gap = {md: abs((d - base).days) for md, d in zip(STARTS, dates)}
    out = 0
    if min(gap.values()) > 7:
        return None
    inside = dates[0] <= base <= dates[-1]
    near = [md for md in STARTS if gap[md] < 7] if inside else [min(gap, key=gap.get)]
    for md in near:
        p = work / f"aifssubs_hcnormal_{md}.npz"
        if not p.exists():
            urllib.request.urlretrieve(NORMALS.format(md), p)
        w = 1 - gap[md] / 7 if inside else 1.0
        with np.load(p) as f:
            out = out + w * GD.unpack("olr", f["d_olr"])
    return smooth(out.reshape(len(out), -1)).reshape(out.shape)


def drift_of(base: dt.date, work: Path) -> dict:
    """{tag: (days, lat, lon)}: the drift of the fields of DRIFTING for a start on base; empty out of season."""
    got = {}
    for tag in DRIFTING:
        p = work / f"aifssubs_drift_{tag}.npz"
        if not p.exists():
            print(f"::warning::{tag}: no drift table, so its drift is left in", flush=True)
        elif (d := drift_at(pd.Timestamp(base).normalize(), np.load(p), tag)) is not None:
            got[tag] = d
    return got


def anomalies(z, clim):
    """Daily ensemble-mean anomalies of the fields that have a normal, (days, lat, lon) each."""
    A = {}
    for t in L.ANIM_ORDER:
        if f"d_{t}" not in clim:
            continue
        if not np.isfinite(clim[f"d_{t}"]).all():
            print(f"::warning::{t}: its normal has missing values, so it is not drawn", flush=True)
            continue
        n = min(len(z[f"e_{t}"]), len(clim[f"d_{t}"]))
        a = z[f"e_{t}"][:n].astype("float64") - clim[f"d_{t}"][:n]
        if L.FIELDS[t][3]:
            a = a - np.array([L.global_mean(x) for x in a])[:, None, None]
        A[t] = a
    return A


def past_runs(work: Path, base: dt.datetime) -> list:
    """The earlier runs held, newest first: (start, its anomalies file)."""
    runs = [(start_of(p.stem.split("_")[-1]), p) for p in work.glob(f"{PREFIX}_run_*.npz")]
    return [(t, np.load(p, allow_pickle=False)) for t, p in sorted(runs, reverse=True) if t < base]


def on_days_of(base: dt.datetime, n: int, start: dt.datetime, f, tag: str, drift: dict, work: Path):
    """The anomalies of the run f started at `start` on the n valid days of the run started at base, (n, lat, lon), NaN
    where it does not reach: linear between its days when the two start at different hours. Its drift is taken off or
    left in as this run's is, so that the two are compared alike; None if it does not hold the field."""
    if f"A_{tag}" not in f.files:
        return None
    a = f[f"A_{tag}"].astype("float64")
    held = "drift" in f.files and tag in f["drift"]
    if tag in drift and not held:  # the drift off both runs, or off neither
        a -= drift_of(start, work)[tag][: len(a)]
    elif held and tag not in drift:
        a += drift_of(start, work)[tag][: len(a)]
    at = np.arange(n) + (base - start) / dt.timedelta(days=1)  # this run's days on the other's, counted from 0
    i = np.floor(at).astype(int)
    w = (at - i)[:, None, None]
    out = np.full((n, *a.shape[1:]), np.nan)
    ok = np.ceil(at).astype(int) < len(a)
    out[ok] = (1 - w[ok]) * a[i[ok]] + w[ok] * a[np.ceil(at[ok]).astype(int)]
    return out


def trend_runs(runs: list, base: dt.datetime) -> list:
    """The runs of a trend figure from the earlier ones held: at least a day apart, newest first."""
    got, last = [], base
    for t, f in runs:
        if last - t >= dt.timedelta(days=1) and len(got) < TREND_RUNS - 1:
            got.append((t, f))
            last = t
    return got


def trend_figure(tag, maps, key, period: str, week: int, out: Path) -> str:
    """One calendar week as the last days' runs forecast it, oldest first, and the newest minus the oldest. maps: (start,
    (lat, lon)) per run, oldest first."""
    plt = L._plt()
    title, unit, cmap, _demean, scale = L.FIELDS[tag]
    dom = SM.DOMAINS[key] | {"cols": (2 if len(maps) == 3 else 3,) * 2}
    rows = SM.in_view(L.R.LAT, dom)
    lat = L.R.LAT[rows]
    shown = [m[rows] * scale for _, m in maps]
    change = shown[-1] - shown[0]
    levels, dlevels = (SM.bands(SM.limit(x, lat, L.R.LON, dom, tag)) for x in (shown, [change]))
    fig, rects, (_, y, _, h), _, title_y = SM.weekly_grid(dom, len(shown) + 1)
    names = [f"Run of {L.run_name(t, '%b %d')}" for t, _ in maps]
    span = (maps[-1][0] - maps[0][0]) / dt.timedelta(days=1)
    names.append(f"Change over {span:g} day{'s' if span != 1 else ''}")
    for v, name, lev, rect in zip([*shown, change], names, [levels] * len(shown) + [dlevels], rects):
        ax = fig.add_axes(rect, projection=SM.projection(dom))
        mesh = SM.panel(ax, lat, L.R.LON, v, dom, lev, cmap)
        ax.set_title(name, fontsize=10.5, fontweight="bold", pad=4)
        if lev is levels:
            runs_mesh = mesh
    SM.colorbar(fig, runs_mesh, fig.add_axes([0.06, y, 0.40, h]), f"anomaly vs 1991–2020 ({unit})")
    SM.colorbar(fig, mesh, fig.add_axes([0.54, y, 0.40, h]), f"change, newest minus oldest run ({unit})")
    fig.suptitle(
        f"{dom['label']} — {title}, {period} as each {NAME} run forecast it",
        fontsize=15,
        fontweight="bold",
        y=title_y,
        va="top",
    )
    p = out / f"{PREFIX}_{key}_{tag}_trend_w{week}.webp"
    fig.savefig(p, dpi=130, facecolor="white", pil_kwargs={"quality": 78, "method": 6})
    plt.close(fig)
    return p.name


def trends(A: dict, base: dt.datetime, runs: list, drift: dict, work: Path, out: Path) -> list:
    """The trend figures of the full weeks at least one earlier run also reaches."""
    names = []
    for tag in (t for t in TREND if t in A):
        n = len(A[tag])
        held = [(t, on_days_of(base, n, t, f, tag, drift, work)) for t, f in trend_runs(runs, base)]
        held = [(base, A[tag]), *((t, a) for t, a in held if a is not None)][::-1]
        for k, (d0, d1) in enumerate(weeks(n), 1):
            maps = [(t, a[d0 - 1 : d1].mean(0)) for t, a in held]
            maps = [(t, m) for t, m in maps if np.isfinite(m).all()]
            if d1 - d0 == 6 and len(maps) > 1:
                days = valid_days(base, n)
                period = f"{days[d0 - 1]:%b %d} – {days[d1 - 1]:%b %d}"
                names += [trend_figure(tag, maps, key, period, k, out) for key in TREND_VIEWS]
    return names


def vortex_series(z, base: dt.date, hemi: str, prev: dict, out: Path):
    """The GEFS page's four vortex panels for this model, without a drift correction: every
    member's 10 hPa wind at 60 degrees, the 100 hPa wind and the 100 hPa polar-cap temperature and height as
    percentile bands. Winds are drawn with the ERA5 1991-2020 normal beside them; the cap panels are anomalies from
    that normal, carried to the valid year along ERA5's trend as on the GEFS figure. -> (figure name, {panel: mean})."""
    plt = L._plt()
    import matplotlib.dates as mdates

    vref = json.loads(L.VREF.read_text())
    north = hemi == "nh"
    H = "N" if north else "S"
    names = [str(x) for x in z["scalars"]]
    days = valid_days(base, z["s"].shape[-1])
    t = [dt.datetime.combine(d, dt.time(0)) for d in days]  # the model's days are its 00Z states
    fig = plt.figure(figsize=(13.4, 8.4))
    L0, R0, T0, B0 = 0.055, 0.988, 0.885, 0.070
    PW, PH = (R0 - L0) / 2, (T0 - B0) / 2
    means = {}
    for pi, (kind, lev, title, unit, as_anom) in enumerate(L.PANELS):
        name = f"{kind}{lev}{H}"
        v = z["s"][:, names.index(name), :].astype("float64")  # members x days
        normal = L._normal(vref, name, days)
        if as_anom:
            v = v - (normal + vref["trend_per_yr"][name] * (np.array([L._yearfrac(d) for d in days]) - 2005.5))[None]
        means[name] = v.mean(0)
        ax = fig.add_axes([L0 + (pi % 2) * PW + 0.042, T0 - (pi // 2 + 1) * PH + 0.070, PW * 0.895, PH * 0.735])
        if (kind, lev) == ("u60", 10):  # every member, the ones turning easterly picked out
            L.VM.draw_members(ax, t, v.T, north)
        else:
            for (lo, hi), alpha in (((10, 90), 0.16), ((25, 75), 0.28)):
                ax.fill_between(
                    t,
                    np.percentile(v, lo, 0),
                    np.percentile(v, hi, 0),
                    color=MODEL_COLOUR,
                    alpha=alpha,
                    lw=0,
                    label=f"p{lo}–p{hi}",
                )
        ax.plot(t, v.mean(0), color=MODEL_COLOUR, lw=2.2, label="ensemble mean")
        if prev and name in prev.get("means", {}):
            pt = [dt.datetime.fromisoformat(x) for x in prev["t"]]
            keep = [i for i, x in enumerate(pt) if t[0] <= x <= t[-1]]
            if keep:
                ax.plot(
                    [pt[i] for i in keep],
                    [prev["means"][name][i] for i in keep],
                    ls=(0, (4, 2)),
                    color=MODEL_COLOUR,
                    lw=1.7,
                    label=f"previous run mean, init {dt.date.fromisoformat(prev['date']):%b %d}",
                )
        if as_anom:
            ax.axhline(0, color=palette.ROLE["zero"], lw=0.9)
        else:
            ax.plot(t, normal, ls="--", color=palette.ROLE["normal"], lw=1.5, label="1991–2020 normal (ERA5)")
            ax.axhline(0, color="k", lw=1.6)
        if (kind, lev) == ("u60", 10) and north:
            n_rev = int((L.VM.first_reversal(t, v.T, north) >= 0).sum())
            ax.set_title(
                f"{n_rev} of {v.shape[0]} members turn easterly within {len(days)} days",
                loc="right",
                pad=4,
                fontsize=8.5,
                color="#a33",
                style="italic",
            )
        ax.set_ylabel(unit, fontsize=9.5)
        ax.set_title(title.format(h=H), fontsize=11, fontweight="bold", loc="left", pad=4)
        ax.tick_params(labelsize=8.5)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=10))
        ax.grid(alpha=0.25, lw=0.5)
        if pi == 0:  # the key goes above the panels: inside this one it would cover the members
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper center",
                bbox_to_anchor=(0.5, 0.957),
                ncol=5,
                fontsize=7.6,
                frameon=False,
                columnspacing=1.6,
                handlelength=2.2,
            )
    fig.text(
        0.5,
        0.018,
        "The model as it ran: removing its drift did not improve its hindcast, so none is removed. The anomaly "
        "panels are against the ERA5 1991–2020 normal, carried to the valid year along ERA5's trend.",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#5c6b73",
    )
    fig.suptitle(
        f"{'Northern' if north else 'Southern'} polar vortex · {NAME} · init {base:%Y-%m-%d} 00Z",
        fontsize=13,
        fontweight="bold",
        y=0.985,
        va="top",
    )
    p = out / f"{PREFIX}_strat_{hemi}_series.webp"
    fig.savefig(p, dpi=110, facecolor="white", pil_kwargs={"quality": 90, "method": 6})
    plt.close(fig)
    return p.name, means


def vortex(z, base: dt.date, out: Path) -> list:
    """The vortex panels of both hemispheres, and every member's 10 hPa wind for the other jobs."""
    names, days = [], valid_days(base, z["s"].shape[-1])
    # the vortex panels, with the previous run's means (kept beside the page's metadata) dashed
    vfile = out / "data" / f"{PREFIX}_vortex.json"
    vprev = json.loads(vfile.read_text()) if vfile.exists() else {}
    vprev = vprev.get("prev", {}) if vprev.get("date") == base.isoformat() else vprev
    vmeans = {}
    for hemi in ("nh", "sh"):
        name, m = vortex_series(z, base, hemi, vprev, out)
        names.append(name)
        vmeans.update({k: [round(float(x), 3) for x in v] for k, v in m.items()})
    # every member's 10 hPa wind at 60N, for the regimes split by what the vortex does (scripts/geps/vortex_regimes.py)
    u10 = z["s"][:, [str(x) for x in z["scalars"]].index("u6010N"), :]
    times = [dt.datetime.combine(d, dt.time(0)) for d in days]
    (out / "data" / f"{PREFIX}_vortex_members.json").write_text(
        json.dumps(MD.series(base, times, MD.names_of(z["members"]), "u6010", u10, 2))
    )
    vt = [t.isoformat() for t in times]
    keep = {k: vprev[k] for k in ("date", "t", "means") if k in vprev}
    vfile.write_text(json.dumps({"date": base.isoformat(), "t": vt, "means": vmeans, "prev": keep}))
    return names


def render(date: str, work: Path, site: Path) -> None:
    L.MODEL, L.PREFIX = NAME, PREFIX
    base = start_of(date)
    out = site / "assets" / PREFIX
    (out / "data").mkdir(parents=True, exist_ok=True)
    z = np.load(work / f"{PREFIX}2_{date}.npz")
    with np.load(work / f"{PREFIX}_clim_{date}.npz") as f:
        clim = {k: f[k] for k in f.files if k != "d_olr"}
    if (olr := olr_normal(base.date(), work)) is not None:
        clim["d_olr"] = olr
    drift = drift_of(base, work)
    for tag, d in drift.items():
        clim[f"d_{tag}"] = clim[f"d_{tag}"] + d
    A = anomalies(z, clim)
    nd = z["s"].shape[-1]
    days = valid_days(base, nd)
    titles = [span(i, w, days) for i, w in enumerate(weeks(nd))]
    runs = past_runs(work, base)
    before = runs[0][0] if runs else None
    names = []
    for tag, a in A.items():
        wk = weekly_of(a, len(a))
        fc = weekly_of(z[f"e_{tag}"].astype("float64"), len(a))
        note = (NOTE_OLR if tag == "olr" else NOTE_DRIFT if tag in drift else NOTE) + (
            "   ·   global mean removed per day" if L.FIELDS[tag][3] else ""
        )
        for key, dom in SM.DOMAINS.items():
            names.append(L.map_figure(tag, wk, fc, base, key, dom, out, "weekly", titles, note))
        names += L.week_maps(tag, wk, fc, base, titles, out)
        pa = on_days_of(base, len(a), *runs[0], tag, drift, work) if runs else None
        if pa is not None:
            diffs, ttl = [], []
            for i, (w0, w1) in enumerate(weeks(len(a))):
                com = [d for d in range(w0, w1 + 1) if np.isfinite(pa[d - 1]).all()]
                if not com:  # the previous run stopped short of this week
                    continue
                diffs.append(np.mean([a[d - 1] - pa[d - 1] for d in com], axis=0))
                ttl.append(titles[i] + ("" if len(com) == w1 - w0 + 1 else f" ({len(com)} common days)"))
            for key, dom in SM.DOMAINS.items():
                names.append(
                    L.map_figure(
                        tag,
                        diffs,
                        None,
                        base,
                        key,
                        dom,
                        out,
                        "change",
                        ttl,
                        f"this run minus the run of {L.run_name(before)}, weekly means over the "
                        "valid days both forecast; red = this run more positive",
                        f"{L.FIELDS[tag][0]}: this run minus the previous run ({L.FIELDS[tag][1]})",
                    )
                )
    anim = out / "anim"
    anim.mkdir(exist_ok=True)
    n_frames = L.daily_loops({t: A[t] for t in LOOPS if t in A}, z, base, anim, os.cpu_count() or 2, days[0])
    names += trends(A, base, runs, drift, work, out)
    if not base.hour:
        names += vortex(z, base.date(), out)
    np.savez_compressed(
        work / f"{PREFIX}_run_{date}.npz",
        date=np.array(date),
        drift=np.array(list(drift), "U8"),
        **{f"A_{t}": a.astype("float16") for t, a in A.items()},
    )
    for q in out.glob(f"{PREFIX}_*.webp"):  # a field, a change map or a trend this run did not draw
        if re.search(r"_(weekly|change|w\d)\.webp$", q.name) and q.name not in names:
            q.unlink()
    meta = {
        "cycle": date,
        "init": L.run_name(base),
        "valid": f"{days[0]:%b %d} – {days[-1]:%b %d}",
        "members": len(z["members"]),
        "fields": list(A),
        "change_vs": f"{before:%Y%m%d%H}" if before else None,
        "generated": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "figures": names,
    }
    page = out / "data" / f"{PREFIX}.json"
    if base.hour and page.exists():  # the degree days on the page are still the 00Z run's
        meta |= {k: v for k, v in json.loads(page.read_text()).items() if k in ("degdays", "ddtail")}
    page.write_text(json.dumps(meta, indent=1))
    print(
        f"{len(names)} figures, {len(A)} fields, {n_frames} loop frames; change maps vs {meta['change_vs'] or 'none'}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--work", required=True, help="directory holding the run and normals files of the release")
    ap.add_argument("--site", default=str(HERE.parents[1]))
    a = ap.parse_args()
    L.fetch_features()
    render(a.date, Path(a.work), Path(a.site))
    return 0


if __name__ == "__main__":
    sys.exit(main())
