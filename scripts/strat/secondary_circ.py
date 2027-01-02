#!/usr/bin/env python3
"""The secondary circulation the planetary waves drive in the stratosphere: the overturning that keeps the zonal-mean
wind and temperature in thermal wind balance while the waves slow the wind.

Quasi-geostrophic transformed Eulerian mean, zonal means, pressure coordinates (Andrews, Holton and Leovy 1987):
    u_t = f v* + G        T_t = S omega*        f u_p = R/(a p) T_phi        S = kappa T/p - T_p
with G the zonal force of the waves (the E-P flux divergence qbo_duct.py makes) and no heating. The waves alone would
break the balance: they slow the wind and leave the temperature. The circulation v* cos = psi_p, omega* cos = -psi_phi/a
that restores it at every moment solves (in x = ln p, multiplied by p)
    f^2/cos d/dx(psi_x / p) + R/a^2 d/dphi(S/cos psi_phi) = -f G_x
an elliptic problem with one answer: psi = 0 at the poles, at the ground and at TOP, above which no force is assumed.
It is the waves' part only. Heating, chiefly the infrared cooling of air warmed by the sinking, and the drag of gravity
waves drive circulations of their own; the whole residual circulation is upperstrat_data.residual's.
"""

from __future__ import annotations

import numpy as np

A, OMEGA, R, KAPPA = 6.371e6, 7.292e-5, 287.0, 0.2854
TOP, GROUND, NX = 0.2, 1000.0, 90  # hPa, hPa, levels
DAY = 86400.0


def to_poles(force: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """The force (level, lat) with the rows left blank round each pole filled in, falling to zero at the pole as it must
    (a stop at the last row would drive a circulation of its own there); zero elsewhere it is missing."""
    out = np.nan_to_num(force)
    for s in (1, -1):
        blank = np.isnan(force).all(0) & (s * lat > 0)
        if blank.any():
            edge = np.flatnonzero(~blank & (s * lat > 0))[-1 if s == 1 else 0]
            out[:, blank] = out[:, [edge]] * ((90 - s * lat[blank]) / (90 - s * lat[edge]))
    return out


def solve(levs: np.ndarray, lat: np.ndarray, theta: np.ndarray, force: np.ndarray) -> dict:
    """levs hPa (top first), lat degrees ascending with both poles, theta [K] and force [m/s a day, NaN: none] (level,
    lat) -> on the same grid v* (m/s), omega* (Pa/s, positive down), and the rates a day they and the force give:
    push = f v* (m/s), wind = push + force, warming = S omega* (K)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    x = np.linspace(np.log(TOP * 100), np.log(GROUND * 100), NX)
    dx, xl = x[1] - x[0], np.log(levs * 100.0)
    phi = np.deg2rad(lat)
    dy, cos, f = phi[1] - phi[0], np.cos(phi), 2 * OMEGA * np.sin(phi)
    p = np.exp(x)

    def down(q, above):  # to the solver's levels; `above`: what lies over the top level
        return np.stack([np.interp(x, np.r_[x[0], xl], np.r_[above(col), col]) for col in q.T], 1)

    g = down(to_poles(force, lat) / DAY, lambda col: 0.0)
    lnth = down(np.log(theta), lambda col: col[0] + (col[0] - col[1]) / (xl[0] - xl[1]) * (x[0] - xl[0]))
    t = np.exp(lnth) * (p[:, None] / 1e5) ** KAPPA
    s = np.maximum(-t * np.gradient(lnth, x, axis=0) / p[:, None], 1e-8)
    n, m = len(x), len(lat)
    half = lambda q: 0.5 * (q[..., 1:] + q[..., :-1])  # noqa: E731
    # the coefficients on the faces between points; interior points only, psi = 0 on every side
    ax = 1.0 / np.exp(half(x)) / dx**2
    ay = R / A**2 * half(s) / half(cos) / dy**2
    at = np.arange(n * m).reshape(n, m)[1:-1, 1:-1]
    fc = np.broadcast_to((f**2 / np.maximum(cos, 1e-6))[1:-1], at.shape)
    up, lo = fc * ax[:-1, None], fc * ax[1:, None]
    so, no = ay[1:-1, :-1], ay[1:-1, 1:]
    rows = [at.ravel()] * 5
    cols = [at, at - m, at + m, at - 1, at + 1]
    vals = [-(up + lo + so + no), up, lo, so, no]
    edge = np.setdiff1d(np.arange(n * m), at)
    mat = coo_matrix(
        (np.r_[np.concatenate([v.ravel() for v in vals]), np.ones(edge.size)],
         (np.r_[np.concatenate(rows), edge], np.r_[np.concatenate([c.ravel() for c in cols]), edge])),
        shape=(n * m, n * m),
    ).tocsr()  # fmt: skip
    rhs = np.zeros((n, m))
    rhs[1:-1, 1:-1] = -(f * np.gradient(g, x, axis=0))[1:-1, 1:-1]
    psi = spsolve(mat, rhs.ravel()).reshape(n, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.gradient(psi, x, axis=0) / p[:, None] / cos
        om = -np.gradient(psi, phi, axis=1) / A / cos
    v[:, [0, -1]] = 0.0
    om[:, 0], om[:, -1] = om[:, 1], om[:, -2]
    back = lambda q: np.stack([np.interp(xl, x, col) for col in q.T], 1)  # noqa: E731
    v, om, warm = back(v), back(om), back(s * om) * DAY
    push = f * v * DAY
    return {"v": v, "omega": om, "push": push, "wind": push + to_poles(force, lat), "warming": warm}


SHOWN = (5.0, 100.0)  # hPa: above, the answer hangs on the force at 1 hPa, which is one-sided (r 0.6-0.8 without it)
PATH_D = 3  # days the arrows span
F_LEV = [-30, -20, -10, -5, -2, -1, 1, 2, 5, 10, 20, 30]  # m/s a day
W_LEV = [-10, -6, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 6, 10]  # K a day


def balanced(fields: tuple, lat: np.ndarray) -> dict:
    """qbo_duct's fields of one step -> solve()'s answer with the wind and the force on a 1 deg grid, south to north."""
    o = np.argsort(lat)
    o = o[:: max(round(1.0 / abs(lat[1] - lat[0])), 1)]
    levs, wind, force, theta = fields[0], fields[2][:, o], fields[3][:, o], fields[8][:, o]
    return {"levs": levs, "lat": lat[o], "u": wind, "force": force} | solve(levs, lat[o], theta, force)


def points(q: np.ndarray, x: np.ndarray, y: np.ndarray, at_x: np.ndarray, at_y: np.ndarray) -> np.ndarray:
    """q (y, x), y in either order, interpolated to the grid of at_y and at_x."""
    o = np.argsort(y)
    rows = np.array([np.interp(at_x, x, row) for row in q])[o]
    return np.stack([np.interp(at_y, y[o], col) for col in rows.T], 1)


def frame(d: dict, north: bool, title: str, sub: str, credit: str):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    import house

    sign = 1 if north else -1
    use = sign * d["lat"] >= 25
    order = np.argsort(sign * d["lat"][use])
    rows = (d["levs"] >= SHOWN[0]) & (d["levs"] <= SHOWN[1])
    pick = lambda q: q[rows][:, use][:, order]  # noqa: E731
    x, y = np.sort(sign * d["lat"][use]), -np.log(d["levs"][rows])
    fig = plt.figure(figsize=(12.4, 6.9), dpi=100)
    panels = (
        ("E–P flux divergence, waves 1–3", pick(d["force"]), F_LEV, "RdBu_r", "zonal wind tendency, m/s per day"),
        (f"Adiabatic warming · arrows: {PATH_D}-day air displacement", pick(d["warming"]), W_LEV, "RdBu_r",
         "temperature tendency, K per day"),
    )  # fmt: skip
    for n, (name, q, levels, cmap, label) in enumerate(panels):
        ax = fig.add_axes([0.06 + 0.49 * n, 0.235, 0.435, 0.6])
        cm = ListedColormap(plt.get_cmap(cmap)(np.linspace(0.03, 0.97, len(levels) + 1)))
        shaded = ax.contourf(
            x, y, q, levels=levels, cmap=cm, norm=BoundaryNorm(levels, cm.N, extend="both"), extend="both"
        )
        if n == 0:
            ax.set_facecolor("#e4e2dd")  # no force is computed next to the pole
            cs = ax.contour(
                x,
                y,
                np.where(x > 87, np.nan, pick(d["u"])),
                levels=np.arange(-80, 121, 10),
                colors=house.INK,
                linewidths=1.1,
            )
            ax.clabel(cs, cs.levels[::2], fmt="%d", fontsize=9, inline_spacing=2)
        else:
            gx, gy = np.meshgrid(np.arange(30, 90, 7.5), np.linspace(y.min() + 0.15, y.max() - 0.15, 8))
            along = np.rad2deg(sign * pick(d["v"]) / A) * DAY * PATH_D
            down = pick(d["omega"]) / (d["levs"][rows][:, None] * 100.0) * DAY * PATH_D
            dx, dy = (points(q, x, y, gx[0], gy[:, 0]) for q in (along, -down))
            ok = np.hypot(dx / 60, dy / np.ptp(y)) > 0.008
            ax.quiver(
                gx[ok], gy[ok], dx[ok], dy[ok], color="#0b6e4f", angles="xy", scale_units="xy", scale=1, pivot="mid", units="inches",
                width=0.036, headwidth=3.6, headlength=3.8, headaxislength=3.5, minlength=0, minshaft=1.4, ec="white", lw=0.6, zorder=5,
            )  # fmt: skip
        ax.set_xlim(25, 90)
        ax.set_xticks([30, 45, 60, 75, 90], [f"{t}°{'N' if north else 'S'}" for t in (30, 45, 60, 75, 90)])
        ax.set_ylim(y.min(), y.max())
        ticks = [100, 50, 30, 20, 10, 7, 5]
        ax.set_yticks(-np.log(ticks), [str(t) for t in ticks] if n == 0 else [""] * len(ticks))
        if n == 0:
            ax.set_ylabel("hPa")
        ax.set_title(name, loc="left", fontsize=11.5, fontweight="bold")
        cb = fig.colorbar(
            shaded, cax=fig.add_axes([0.085 + 0.49 * n, 0.135, 0.385, 0.022]), orientation="horizontal", ticks=levels
        )
        cb.ax.set_xticklabels([f"{t:g}" for t in levels])
        cb.set_label(label)
    fig.text(0.02, 0.965, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 0.915, sub, fontsize=10.5, color=house.INK2, va="top")
    fig.text(0.02, 0.012, credit, fontsize=9, color=house.MUTED)
    return fig


def ledger(d: dict, north: bool, change: float) -> str:
    """The wind's account at 10 hPa, 60 degrees, in words, beside the change the forecast itself has (m/s a day)."""
    j, i = int(np.argmin(np.abs(d["lat"] - (60 if north else -60)))), int(np.argmin(np.abs(d["levs"] - 10)))
    a, b, c = (f"{v:+.1f}".replace("-", "−") for v in (np.nan_to_num(d["force"][i, j]), d["push"][i, j], change))
    return f"At 10 hPa, 60°{'N' if north else 'S'}, m/s per day: E–P flux divergence {a}, Coriolis force on the circulation {b}, forecast wind change {c}"


def render(by_step: dict, nmem: int, lat: np.ndarray, base, repo, name: str = "GEFS") -> None:
    """The winter hemisphere's loop: assets/sst/anim/balance_gefs/ and its manifest."""
    import json
    import time

    import matplotlib.pyplot as plt
    import pandas as pd

    north = base.month in (10, 11, 12, 1, 2, 3, 4)
    region = "balance_gefs"
    out = repo / "assets" / "sst" / "anim" / region
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("F*.webp"):
        f.unlink()
    frames = []
    steps = sorted(by_step)
    row = int(np.argmin(np.abs(lat - (60 if north else -60))))
    wind = [by_step[s][2][int(np.argmin(np.abs(by_step[s][0] - 10))), row] for s in steps]
    change = np.gradient(wind, np.array(steps) / 24)
    for n, s in enumerate(steps):
        valid = base + pd.Timedelta(hours=s)
        d = balanced(by_step[s], lat)
        fig = frame(
            d, north, f"{name}: the circulation the planetary waves drive, {valid:%a %-d %b %HZ} (day {s // 24})",
            f"{ledger(d, north, change[n])} · black: zonal-mean zonal wind, m/s", f"Run {base:%-d %b %Y %HZ}, mean of {nmem} members' wave fluxes, waves 1–3 · NOAA GEFS (AWS Open Data)",
        )  # fmt: skip
        fig.savefig(out / f"F{n:02d}.webp", dpi=100, pil_kwargs={"quality": 86, "method": 6})
        plt.close(fig)
        frames.append(
            {"idx": n, "file": f"F{n:02d}.webp", "date": f"{valid:%Y-%m-%d}", "label": f"day {s // 24} · {valid:%b %d}"}
        )
    label = "The circulation the planetary waves drive, GEFS ensemble"
    man = {"ver": int(time.time()), "days": len(frames), "init": f"{base:%Y-%m-%d %HZ}",
           "regions": {region: {"label": label, "n_frames": len(frames), "frames": frames}}}  # fmt: skip
    (out.parent / f"{region}_manifest.json").write_text(json.dumps(man))
    print(f"wrote {len(frames)} {region} frames", flush=True)
