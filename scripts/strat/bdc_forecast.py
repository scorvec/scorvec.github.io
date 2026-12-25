#!/usr/bin/env python3
"""The Brewer-Dobson circulation the planetary waves drive, week by week in a forecast: GEFS to day 15, AIFS-SUBS to day 46.

    python bdc_forecast.py --model aifssubs --date 20261225 --npz aifssubs_strat_20261225.npz --out-dir assets/aifssubs
    python bdc_forecast.py normal-merra2        # offline: reference/bdc_normal_merra2.npz from data/m2gmi_tem
    python bdc_forecast.py normal-aifssubs      # reference/bdc_normal_aifssubs.npz from the hindcast (release)

qbo_duct.py calls `gefs` with the members' fluxes it has just read. The streamfunction is residual_circ.weekly_psi's: waves
1-3, the week's wind change included, no gravity-wave drag. On 15 winters of MERRA-2 (December-February, single days) this
form on GEFS's levels correlates at 0.92-0.98 with the one of all resolved waves from 0.1 hPa down, poleward of 60 deg
between 10 and 100 hPa, and at 0.91-0.97 on AIFS-SUBS's; at 5 hPa, with the driving above the top level missing, at 0.88 and
0.80. The normal is made the same way, so what is left out is left out of both:
  GEFS        MERRA-2 (GMI replay) 1991-2019, every tenth day, three harmonics of the season
  AIFS-SUBS   its own hindcast, twenty winters, the same weeks of the start dates nearest the run's (hindcast.start_weights)
Outlined: the members' mean differs from the normal, t-test with the error of both, false-discovery rate 10 %.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib"), str(HERE.parent / "aifssubs")]
from residual_circ import LAT, fill_tropics, weekly_psi

REF = HERE / "reference"
WEEKS = ((1, 7), (8, 14), (15, 21), (22, 28), (29, 35), (36, 42), (43, 46))
GEFS_WEEKS = ((1, 7), (8, 15))
GEFS_LEVS = (1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 150, 200)
SHOWN = (5.0, 100.0)  # hPa
FIELDS = ("u", "uv", "vth", "th")
SHADES = [-100, -75, -50, -25, -10, 10, 25, 50, 100, 150]
COLOURS = ["#3b4f8f", "#5a78b4", "#8ea8d2", "#c3d1e8", "#ffffff", "#f3c9a8", "#e59c6c", "#cc6a3a", "#9c3f1c"]
LINES = np.array([0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
DAYS = np.arange(0, 365, 5)  # the MERRA-2 normal's rows, days after 1 January of a common year


# ----------------------------------------------------------------------------------------------------- the normals ---
def harmonics(day):
    x = 2 * np.pi * np.asarray(day, float)[:, None] * np.arange(1, 4) / 365.0
    return np.concatenate([np.ones((len(x), 1)), np.cos(x), np.sin(x)], 1)


def common_day(t) -> np.ndarray:
    """Days since 1 January in a common year; 29 February falls between its neighbours."""
    t = pd.DatetimeIndex(t)
    d = t.dayofyear.to_numpy(float) - 1
    after = t.is_leap_year & (d >= 59)
    return d - np.where(after, np.where(d == 59, 0.5, 1.0), 0.0)


def normal_merra2():
    """The season's course of the steady streamfunction, and on top of it that of the wind's own change."""
    psi, wind, when = [], [], []
    for f in sorted((HERE / "data" / "m2gmi_tem").glob("tem_*.npz")):
        z = np.load(f)
        z = {k: z[k] for k in z.files}
        at = [int(np.argmin(np.abs(z["lev"] - p))) for p in GEFS_LEVS]
        lev = np.array(GEFS_LEVS, float)
        to_theta = (1000.0 / lev)[:, None] ** 0.2857
        uv, vt = (sum(z[f"{n}_k{k}"] for k in (1, 2, 3))[:, at] for n in ("uv", "vT"))
        u, th = z["ubar"][:, at], z["tbar"][:, at] * to_theta
        for i, t in enumerate(z["time"].astype(str)):
            # one day has no slope: the steady part alone
            row = [x[i : i + 1] for x in (u, uv, vt * to_theta, th)]
            psi.append(weekly_psi(z["lat"], lev, *row, np.arange(1))[1])
            when.append(t)
        wind.append(u)
    psi, u, day = np.array(psi), np.concatenate(wind), common_day(when)
    X, at = harmonics(day), harmonics(DAYS)
    XX = np.linalg.inv(X.T @ X)

    def fit(y):
        return (XX @ X.T @ y.reshape(len(y), -1)).reshape(-1, *y.shape[1:])

    c = fit(psi)
    var = ((psi - np.tensordot(X, c, 1)) ** 2).sum(0) / (len(psi) - X.shape[1])
    se = np.sqrt(np.einsum("ij,jk,ik->i", at, XX, at)[:, None, None] * var)
    cu = fit(u)
    steady = np.tensordot(at, c, 1)
    for i, d in enumerate(DAYS):  # the normal's own spin-up and spin-down, a small term
        week = np.tensordot(harmonics((d + np.arange(-3, 4)) % 365), cu, 1)
        none = np.zeros_like(week)
        th = np.broadcast_to(300.0 + 100.0 * np.log(1000.0 / lev)[:, None], week.shape)
        steady[i] += weekly_psi(z["lat"], lev, week, none, none, th, np.arange(7))[1]
    keep = (lev >= SHOWN[0]) & (lev <= SHOWN[1])
    np.savez_compressed(
        REF / "bdc_normal_merra2.npz", lev=lev[keep], psi=steady[:, keep].astype("f4"), se=se[:, keep].astype("f4")
    )
    print(f"MERRA-2: {len(psi)} days, {when[0]} to {when[-1]}")


def normal_aifssubs():
    from concurrent.futures import ThreadPoolExecutor

    import tail_test
    from drift_test import RELEASE
    from hindcast import STARTS, YEARS

    names = [f"p_ep_{k}" for k in (*FIELDS, "lev", "lat")]

    def one(job):
        z = tail_test.arrays(f"{RELEASE}hc_{job[0]}_{job[1]}.npz", (*names, "ep_n"))
        x = [z[f"p_ep_{k}"] / float(z["ep_n"]) for k in FIELDS]
        return [weekly_psi(z["p_ep_lat"], z["p_ep_lev"], *x, np.arange(a - 1, b)) for a, b in WEEKS]

    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, [(s, y) for s in STARTS for y in YEARS]))
    lev = got[0][0][0]
    psi = np.array([[p for _, p in g] for g in got]).reshape(len(STARTS), len(YEARS), len(WEEKS), len(lev), len(LAT))
    keep = (lev >= SHOWN[0]) & (lev <= SHOWN[1])
    psi = psi[..., keep, :]
    np.savez_compressed(
        REF / "bdc_normal_aifssubs.npz",
        starts=np.array(STARTS),
        lev=lev[keep],
        psi=psi.mean(1).astype("f4"),
        se=(psi.std(1, ddof=1) / np.sqrt(len(YEARS))).astype("f4"),
    )
    print(f"AIFS-SUBS: {len(STARTS)} starts of {len(YEARS)} years")


# ---------------------------------------------------------------------------------------------------- the forecast ---
def outlined(members, normal, se):
    """Where the members' mean differs from the normal, false-discovery rate 10 % over the extratropics and subtropics."""
    from quantmet.stats import benjamini_hochberg
    from scipy.stats import t as student

    n = len(members)
    err = np.sqrt(members.var(0, ddof=1) / n + se**2)
    p = 2 * student.sf(np.abs(members.mean(0) - normal) / err, n - 1)
    return benjamini_hochberg(np.where((np.abs(LAT) >= 15) & (np.abs(LAT) <= 80), p, np.nan), 0.10)


def figure(lev, mean, normal, sure, title, sub, against, credit, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt
    from bdc_dc import flow_arrows
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from scipy.ndimage import gaussian_filter1d

    house.apply()
    floor = 0.1 * np.nanmax(np.abs(normal), axis=1, keepdims=True)
    pct = np.where(np.abs(normal) > floor, 100 * (mean - normal) * np.sign(normal) / np.abs(normal), np.nan)
    pct[:, np.abs(LAT) < 15] = np.nan
    lines = gaussian_filter1d(fill_tropics(mean, LAT), 1.5, axis=1, mode="nearest")
    cmap = ListedColormap(COLOURS)
    cmap.set_over("#6e2710")
    cmap.set_under("#26345f")
    fig = plt.figure(figsize=(11.6, 6.7), dpi=130)
    ax = fig.add_axes([0.065, 0.225, 0.915, 0.63])
    norm = BoundaryNorm(SHADES, cmap.N)
    cf = ax.contourf(LAT, lev, np.ma.masked_invalid(pct), levels=SHADES, cmap=cmap, norm=norm, extend="both")
    if sure is not None and sure.any():
        ax.contour(LAT, lev, sure.astype(float), levels=[0.5], colors="#0b6b3a", linewidths=1.8)
    sets = [
        ax.contour(LAT, lev, lines, levels=v, colors=house.INK, linewidths=1.0, linestyles=s)
        for v, s in ((LINES, "solid"), (-LINES[::-1], "dashed"))
    ]
    for cs in sets:
        ax.clabel(cs, fontsize=8, fmt=lambda v: f"{v:g}", inline_spacing=2)
    ax.axvspan(-15, 15, facecolor="none", edgecolor="#c3c8ce", hatch="////", lw=0)
    ax.set_yscale("log")
    ax.set_ylim(SHOWN[1], SHOWN[0])
    ax.set_xlim(-80, 80)
    ticks = [100, 70, 50, 30, 20, 10, 7, 5]
    ax.set_yticks(ticks, [str(y) for y in ticks])
    ax.minorticks_off()
    ax.set_xticks(range(-80, 81, 20), [f"{abs(x)}°{'S' if x < 0 else 'N' if x else ''}" for x in range(-80, 81, 20)])
    ax.grid(False)
    flow_arrows(ax, LAT, lev, lines, sets)
    ax.set_ylabel("hPa")
    fig.text(0.065, 0.972, title, fontsize=15, fontweight="bold", color=house.INK, va="top")
    fig.text(0.065, 0.918, sub, fontsize=10, color=house.INK2, va="top")
    cb = fig.colorbar(cf, cax=fig.add_axes([0.27, 0.135, 0.50, 0.023]), orientation="horizontal", ticks=SHADES)
    cb.outline.set_visible(False)
    cb.set_label(f"Ψ* difference from {against}, % (positive: stronger)", fontsize=9.5)
    fig.text(0.065, 0.015, credit, fontsize=8.5, color=house.MUTED, va="bottom")
    house.clear(fig)
    fig.savefig(out, format="webp", pil_kwargs={"quality": 90})
    plt.close(fig)


def draw(name, init, k, days, lev, mean, members, n, normal, se, against, credit, out: Path):
    a, b = (init + pd.Timedelta(days=d) for d in days)
    sure = None if members is None else outlined(members, normal, se)
    sub = "Residual streamfunction Ψ*, planetary waves 1–3, 10⁹ kg s⁻¹ · solid: northern cell, dashed: southern"
    figure(
        lev, mean, normal, sure,
        f"{name} · Brewer–Dobson circulation Ψ*, {a:%-d %b} – {b:%-d %b} (days {days[0]}–{days[1]})",
        sub + (" · green outline: significant" if sure is not None and sure.any() else ""),
        against, f"Run {init:%-d %b %Y %HZ}, mean of {n} members · hatched: interpolated · {credit}", out,
    )  # fmt: skip
    j = int(np.argmin(np.abs(LAT - 60)))
    at = {f"{p:g}": round(float(100 * (mean[i, j] / normal[i, j] - 1))) for i, p in enumerate(lev)}
    print(f"  {out.name}: 60N % of normal by hPa {at}, outlined {0 if sure is None else sure.mean():.2f}", flush=True)


def shown(lev, psi):
    keep = (lev >= SHOWN[0]) & (lev <= SHOWN[1])
    return lev[keep], psi[..., keep, :]


def gefs(members, lat, init, out: Path):
    """members: {member: (levels, {u, uv, vth, th}: (day from 0, level, latitude))}, every member with the same levels."""
    ref = np.load(REF / "bdc_normal_merra2.npz")
    for k, days in enumerate(GEFS_WEEKS, 1):
        rows = np.arange(days[0], days[1] + 1)
        got = [weekly_psi(lat, lev, *(x[f] for f in FIELDS), rows) for lev, x in members.values()]
        lev, psi = shown(got[0][0], np.array([p for _, p in got]))
        at = common_day([init + pd.Timedelta(days=sum(days) / 2)])[0] / 5.0
        i, w = int(at) % len(DAYS), at - int(at)
        normal, se = ((1 - w) * ref[f][i] + w * ref[f][(i + 1) % len(DAYS)] for f in ("psi", "se"))
        draw(
            "GEFS", init, k, days, lev, psi.mean(0), psi, len(psi), normal, se, "the MERRA-2 normal",
            "NOAA GEFS (AWS Open Data), NASA MERRA-2", out / f"bdc_gefs_w{k}.webp",
        )  # fmt: skip


def aifssubs(npz, init, out: Path):
    from hindcast import drift_at

    ref, z = np.load(REF / "bdc_normal_aifssubs.npz"), np.load(npz)
    normal, se = drift_at(init, ref, "psi"), drift_at(init, ref, "se")
    if normal is None:
        print("  the hindcast has no start near this date: nothing drawn")
        return
    for k, days in enumerate(WEEKS):
        lev, psi = weekly_psi(
            z["ep_lat"], z["ep_lev"], *(z[f"ep_{f}"] for f in FIELDS), np.arange(days[0] - 1, days[1])
        )
        each = shown(lev, z["psi"][:, k].astype(float))[1] if "psi" in z.files else None
        lev, psi = shown(lev, psi)
        draw(
            "AIFS-SUBS", init, k + 1, days, lev, psi if each is None else each.mean(0), each, int(z["ep_n"]), normal[k],
            se[k], "the model's own normal", "AIFS-SUBS v0.1 (ECMWF, CC BY 4.0), run for this site",
            out / f"aifssubs_bdc_w{k + 1}.webp",
        )  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", nargs="?", default="draw", choices=("draw", "normal-merra2", "normal-aifssubs"))
    ap.add_argument("--model", choices=("aifssubs",), default="aifssubs")
    ap.add_argument("--date")
    ap.add_argument("--npz")
    ap.add_argument("--out-dir", type=Path)
    a = ap.parse_args()
    if a.cmd == "draw":
        aifssubs(a.npz, pd.Timestamp(a.date), a.out_dir)
    else:
        {"normal-merra2": normal_merra2, "normal-aifssubs": normal_aifssubs}[a.cmd]()


if __name__ == "__main__":
    main()
