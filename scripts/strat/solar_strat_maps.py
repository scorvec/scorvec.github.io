#!/usr/bin/env python3
"""The solar study's maps and sections for its page (solar-strat.html): one picture per panel, which the page lays out.
Run in the study's own job (solar-strat.yml) after `solar_strat.py build`.

Maps (amendment 11 of solar_strat.py; descriptive, none of them a test). ERA5's monthly zonal wind on its 2.5° grid,
as the coefficient of each solar term at every grid cell, in the model and the winters of the test the map sits beside:
  vortex  the December-February wind at 10 hPa north of 20N: F10.7 and Ap (M1) and F10.7 x QBO (M2), in the winters of
          C's primary set that ERA5 holds whole;
  jet     the December wind at 1-3 hPa north of 10N: F10.7 (M1), in F's winters, and again without the winter F's
          one-left-out check names for that month;
  south   the September-October wind at 10 hPa south of 20S: F10.7 and Ap (M1), in G's years.
Each cell's p is the share of one set of phase-randomised surrogates whose coefficient is at least as large; dots mark
the cells that pass a false-discovery rate of 5 % within their map (the row at the pole is left out of that count).

Sections: the latitude-level and month-level grids the tests gave (solar_strat.json), drawn as they are.

    python solar_strat_maps.py     # reads SOLAR_DIR; writes out/site/*.webp and "maps" into out/solar_strat.json
"""

from __future__ import annotations

import calendar
import json
import sys
from pathlib import Path

import pyproj  # noqa: F401  first, before cartopy loads another libproj
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import house

house.apply()
import solar_strat as ss

WIDTH, DPI = 4.32, 256  # a panel as drawn, in inches, and dots to the inch before the type scale: 1382 pixels wide
HEAD, FOOT = 0.66, 0.8  # inches for a panel's title and for its colour scale
WEBP = dict(dpi=DPI, pil_kwargs={"quality": 90})
CMAP = "RdBu_r"
TITLE, SUB, TICK, LABEL = 13.5, 10.5, 10.5, 11.5  # points
SECTION_LIM = dict(ozone=(2.0, 0.25), particles=(8.0, 1.0), temperature=(3.0, 0.5), vortex=(7.0, 1.0), jet=(5.0, 1.0))
NORTH_VIEW = -100  # the meridian at the foot of a northern map


# ── the fits ─────────────────────────────────────────────────────────────────
class Fields:
    """ERA5's monthly u on its grid at solar_strat.MAP_LEVELS (era5_maps.npz)."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.months = {p: i for i, p in enumerate(ss._months(z["ym"]))}
        self.level, self.lat, self.lon, self.u = [int(p) for p in z["level"]], z["lat"], z["lon"], z["u"]

    def mean(self, levels, years, months, rows) -> np.ndarray:
        """[year, lat, lon]: the mean over `levels` of the day-weighted mean of `months` (13 is the next January),
        on the latitude rows `rows`; a year lacking one of its months is all NaN."""
        k = [self.level.index(p) for p in levels]
        out = np.full((len(years), int(rows.sum()), self.lon.size), np.nan, np.float32)
        for n, y in enumerate(years):
            per = [ss.period(y, m) for m in months]
            if all(p in self.months for p in per):
                w = np.array([p.days_in_month for p in per], float)
                at = [self.months[p] for p in per]
                u = self.u[at][:, k][:, :, rows].astype(np.float32).mean(1)
                out[n] = np.tensordot(w / w.sum(), u, 1)
        return out


def rows(W: pd.DataFrame, fs: np.ndarray, aps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows of M1's and M2's pseudo-inverses that give the F10.7, Ap and F10.7 x QBO coefficients (the models of
    solar_strat.vortex_fits): for the real predictors [3, winter] and for every surrogate's [N, 3, winter]."""
    base = np.column_stack([np.ones(len(W)), ss.zs(W.qbo30), ss.zs(W.qbo50), ss.zs(W.oni)])
    zq = ss.zs(W.qbo30)

    def pick(zf, za):
        X1 = np.column_stack([base, zf, za])
        return np.stack([*np.linalg.pinv(X1)[4:6], np.linalg.pinv(np.column_stack([X1, zf * zq]))[6]])

    return pick(ss.zs(W.f107), ss.zs(W.ap)), np.stack([pick(ss.zs(f), ss.zs(a)) for f, a in zip(fs, aps)])


def fit(Y: np.ndarray, real: np.ndarray, null: np.ndarray, term: int, tested: np.ndarray) -> dict:
    """One term's coefficient at every cell of Y [winter, lat, lon], with the surrogates' p and, over the latitude
    rows `tested`, the false-discovery q."""
    from quantmet.stats import fdr_adjust

    shape = Y.shape[1:]
    flat = Y.reshape(len(Y), -1).astype(np.float32)
    beta = real[term].astype(np.float32) @ flat
    p = (1 + (np.abs(null[:, term].astype(np.float32) @ flat) >= np.abs(beta)).sum(0)) / (1 + len(null))
    p, q = p.reshape(shape), np.full(shape, np.nan)
    q[tested] = fdr_adjust(p[tested].ravel()).reshape(p[tested].shape)
    return dict(beta=beta.reshape(shape).astype(float), p=p, q=q, sig=q < ss.FDR)


def tidy(top: float, bands: int = 6) -> tuple[float, float]:
    """The limit and step of a colour scale of `bands` steps a side that takes in `top`."""
    step = next((s for s in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10) if s * bands >= top), 20)
    return step * bands, step


def reach(panels) -> float:
    """What a set's colour scale should take in: all but the largest cells of its maps."""
    return float(np.percentile(np.abs(np.concatenate([p["beta"].ravel() for p in panels])), 99.5))


def winter(y: int) -> str:
    return f"{y}/{(y + 1) % 100:02d}"


def analyse(d: Path, res: dict) -> dict:
    """The three sets of maps: for each, the panels' fields and what the page says of them."""
    ix, w, F = ss.indices(d), ss.Winds(d), Fields(d / "era5_maps.npz")
    span, S = ss.surrogates(ix)
    W = ss.winters(ix, w)
    north, tropics, south = F.lat >= 20, F.lat >= 10, F.lat <= -20
    sets = {}

    def group(key, table, fs, aps, Y, lat, terms, **more):
        """A set of maps on one field Y in the winters of `table`; terms: {panel: index of the model's term}."""
        full = np.isfinite(Y).all((1, 2))
        table, Y, fs, aps = table[full], Y[full], fs[:, full], aps[:, full]
        real, null = rows(table, fs, aps)
        tested = np.abs(lat) < 89
        sets[key] = dict(
            lat=lat,
            lon=F.lon,
            years=list(table.index),
            mean=Y.mean(0),
            panels={name: fit(Y, real, null, t, tested) for name, t in terms.items()},
            cells=int(tested.sum() * F.lon.size),
            **more,
        )
        return table, Y, fs, aps

    yrs = [y for y in W.index if y not in ss.VOLCANIC]
    group(
        "vortex",
        W.loc[yrs],
        ss.window_means(span, S, yrs, 0, 11, 3),
        ss.window_means(span, S, yrs, 1, 10, 3),
        F.mean((10,), yrs, (12, 13, 14), north),
        F.lat[north],
        dict(f107=0, ap=1, qbo=2),
        ring=(60,),
    )
    yrs = [y for y in W.index if y >= 1979 and y not in ss.VOLCANIC]
    table, Y, fs, aps = group(
        "jet",
        W.loc[yrs],
        ss.window_means(span, S, yrs, 0, 11, 3),
        ss.window_means(span, S, yrs, 1, 10, 3),
        F.mean(ss.F_LEVELS, yrs, (12,), tropics),
        F.lat[tropics],
        dict(f107=0),
        ring=ss.F_LATS,
    )
    out = int(res["F"]["left_out"]["p_max_year"][res["F"]["targets"].index("Dec")])
    keep = np.array(table.index) != out
    real, null = rows(table[keep], fs[:, keep], aps[:, keep])
    sets["jet"]["panels"]["without"] = fit(Y[keep], real, null, 0, np.abs(F.lat[tropics]) < 89)
    sets["jet"]["out"] = out
    yrs = ss.southern_years()
    group(
        "south",
        ss.southern(ix, w, yrs),
        *ss.southern_windows(span, S, yrs),
        F.mean((10,), yrs, (9, 10), south),
        F.lat[south],
        dict(f107=0, ap=1),
        ring=(-60,),
    )
    return sets


# ── drawing ──────────────────────────────────────────────────────────────────
def levels(lim: float, step: float) -> np.ndarray:
    return np.round(np.arange(-lim, lim + step / 2, step), 6)


def canvas(height: float):
    """A panel `height` inches tall as drawn, and the box of a part of it given in inches from its left and its foot.
    (The house style draws a figure at its type scale: it is asked for that much larger.)"""
    k = house.type_scale()
    fig = plt.figure(figsize=(WIDTH * k, height * k))
    return fig, lambda x, y, dx, dy: [x / WIDTH, y / height, dx / WIDTH, dy / height]


def head(fig, title: str, sub: str) -> None:
    h = fig.get_figheight()
    fig.text(0.15 / WIDTH, 1 - 0.1 / h, title, fontsize=TITLE, fontweight="semibold", va="top")
    fig.text(0.15 / WIDTH, 1 - 0.36 / h, sub, fontsize=SUB, color=house.MUTED, va="top")


def key(fig, box, shading, lev, unit: str, span=(0.16, 0.84)) -> None:
    """The colour scale along the panel's foot, named at every second step (every fourth of many) from zero out."""
    cax = fig.add_axes(box(span[0] * WIDTH, 0.47, (span[1] - span[0]) * WIDTH, 0.1))
    step, every = lev[1] - lev[0], 2 if len(lev) < 16 else 4
    ticks = [v for v in lev if round((v - min(lev, key=abs)) / step) % every == 0]
    cb = fig.colorbar(shading, cax=cax, orientation="horizontal", ticks=ticks, extendfrac=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=TICK, length=0, pad=3)
    cb.set_label(unit, fontsize=LABEL, labelpad=3)


def save(fig, dest: Path) -> dict:
    fig.savefig(dest, **WEBP)
    plt.close(fig)
    from PIL import Image

    with Image.open(dest) as im:
        w, h = im.size
    print(f"  {dest.name}: {w} x {h}", flush=True)
    return dict(file=dest.name, w=w, h=h)


def polar(
    dest: Path, title: str, sub: str, G: dict, field, lev, unit: str, dots=None, mean_step: float = 10, cmap=CMAP
):
    """A hemisphere from the pole to the set's last latitude: `field` shaded, the set's mean wind as lines, the tested
    latitude dashed, dots on the cells of `dots`."""
    import cartopy.crs as ccrs
    import matplotlib.path as mpath

    lat, lon = G["lat"], G["lon"]
    southern = lat.mean() < 0
    pc = ccrs.PlateCarree()
    proj = ccrs.SouthPolarStereo(central_longitude=0) if southern else ccrs.NorthPolarStereo(NORTH_VIEW)
    side = WIDTH * 0.94
    fig, box = canvas(HEAD + side + FOOT)
    ax = fig.add_axes(box((WIDTH - side) / 2, FOOT, side, side), projection=proj)
    edge = float(np.abs(lat).min())
    ax.set_extent([-180, 180, -90, -edge] if southern else [-180, 180, edge, 90], crs=pc)
    turn = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(mpath.Path(np.column_stack([np.sin(turn), np.cos(turn)]) * 0.5 + 0.5), transform=ax.transAxes)
    # contoured on the map's own plane, the seam closed: shapes projected after contouring can come out inside out
    xy = proj.transform_points(pc, *np.meshgrid(np.append(lon, lon[0] + 360.0), lat))
    x, y = (np.where(np.abs(lat)[:, None] < 90, xy[..., k], 0.0) for k in (0, 1))  # the pole is the plane's origin

    def cyc(a):
        return np.concatenate([a, a[:, :1]], axis=1)

    cf = ax.contourf(x, y, cyc(field), levels=lev, cmap=cmap, extend="both", zorder=1)
    top = np.ceil(np.abs(G["mean"]).max() / mean_step) * mean_step
    lines = [v for v in np.arange(-top, top + 1, mean_step) if v]
    cs = ax.contour(x, y, cyc(G["mean"]), levels=lines, colors=house.INK, linewidths=0.75, zorder=3)
    ax.clabel(cs, cs.levels[::2], fmt="%d", fontsize=8.5, inline_spacing=2)
    house.coasts(ax, lw=0.6, zorder=2)
    for v in G.get("ring", ()):
        ax.plot(np.linspace(0, 360, 361), np.full(361, v), transform=pc, color=house.INK, lw=1.5, ls=(0, (1.2, 1.6)),
                zorder=5)  # fmt: skip
    if dots is not None:
        house.dots(ax, lat, lon, dots, size=1.6)
    head(fig, title, sub)
    key(fig, box, cf, lev, unit)
    return save(fig, dest)


def frame(height: float = 4.1, left: float = 0.68, foot: float = 0.32):
    """A panel with one plot above its colour scale."""
    fig, box = canvas(height)
    ax = fig.add_axes(box(left, FOOT + foot, WIDTH - left - 0.26, height - HEAD - FOOT - foot))
    ax.tick_params(labelsize=TICK, length=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    return fig, box, ax


def pressure(ax, lo: float, hi: float, names=(100, 30, 10, 3, 1, 0.3, 0.1)) -> None:
    """The level axis, in log pressure with the surface downward."""
    ax.set_ylim(np.log10(lo), np.log10(hi))
    shown = [p for p in names if hi * 0.999 <= p <= lo * 1.001]
    ax.set_yticks(np.log10(shown), [f"{float(f'{p:.2g}'):g}" for p in shown])
    ax.set_ylabel("pressure (hPa)", fontsize=LABEL)


def edges(v: np.ndarray) -> np.ndarray:
    """The bounds of cells centred on `v`."""
    mid = (v[1:] + v[:-1]) / 2
    return np.r_[2 * v[0] - mid[0], mid, 2 * v[-1] - mid[-1]]


def marks(ax, x, y, sig) -> None:
    """Dots on the cells of `sig`; a line in the corner where there are none."""
    i, j = np.nonzero(sig)
    if i.size:
        ax.scatter(np.asarray(x)[j], np.asarray(y)[i], s=9, c=house.INK, lw=0, zorder=4)
    else:
        ax.text(0.015, 0.025, "Nothing significant", transform=ax.transAxes, fontsize=9, color=house.INK2, va="bottom",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=9)  # fmt: skip


def boxed(ax, x0, x1, y0, y1) -> None:
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=house.INK, lw=1.8, zorder=5, clip_on=False))


GAP = dict(facecolor="#e2dfd8", edgecolor="#b3afa5", hatch="////", linewidth=0)  # a cell with no data


def blocks(dest, title, sub, x, y, M, sig, lim, unit, xticks, box=None, gaps=False):
    """A grid of cells, one value each: columns at `x` (cell centres or bounds), rows at the pressures `y` (centres,
    or bounds when there is one more of them than rows, and then the axis names them). gaps: some cells hold nothing,
    and are hatched."""
    lev = levels(*lim)
    cmap = plt.get_cmap(CMAP)
    M = np.ma.masked_invalid(np.asarray(M, float))
    xe = np.asarray(x, float) if len(x) == M.shape[1] + 1 else edges(np.asarray(x, float))
    ly = np.log10(np.asarray(y, float))
    ye = ly if len(y) == M.shape[0] + 1 else edges(ly)
    fig, part, ax = frame()
    if gaps:
        ax.patch.set(**GAP)
    pc = ax.pcolormesh(xe, ye, M, cmap=cmap, norm=BoundaryNorm(lev, cmap.N, extend="both"), shading="flat")
    marks(ax, (xe[1:] + xe[:-1]) / 2, (ye[1:] + ye[:-1]) / 2, sig)
    if box:
        boxed(ax, *box[:2], *np.log10(box[2:]))
    ax.set_xlim(xe[0], xe[-1])
    ax.set_xticks(*xticks)
    pressure(ax, 10 ** ye.max(), 10 ** ye.min(), **(dict(names=y) if len(y) == M.shape[0] + 1 else {}))
    head(fig, title, sub)
    key(fig, part, pc, lev, unit, span=(0.16, 0.66) if gaps else (0.16, 0.84))
    if gaps:
        fig.add_artist(
            plt.Rectangle(part(0.72 * WIDTH, 0.47, 0.2, 0.1)[:2], 0.2 / WIDTH, 0.1 / fig.get_figheight(), **GAP)
        )
        fig.text(
            0.72 + 0.27 / WIDTH, 0.52 / fig.get_figheight(), "no data", fontsize=TICK, color=house.INK2, va="center"
        )
    return save(fig, dest)


def section(dest, title, sub, lat, level, M, sig, mean, lim, unit, box=None):
    """Latitude against level, equator to pole: the coefficient shaded, the months' mean wind as lines."""
    lev = levels(*lim)
    ly = np.log10(np.asarray(level, float))
    fig, part, ax = frame()
    cf = ax.contourf(lat, ly, M, levels=lev, cmap=CMAP, extend="both")
    top = np.ceil(np.abs(mean).max() / 10) * 10
    cs = ax.contour(
        lat, ly, mean, levels=[v for v in np.arange(-top, top + 1, 10) if v], colors=house.INK, linewidths=0.75
    )
    ax.clabel(cs, cs.levels[::2], fmt="%d", fontsize=8.5, inline_spacing=2)
    marks(ax, lat, ly, sig)
    if box:
        boxed(ax, *box[:2], *np.log10(box[2:]))
    ax.set_xlim(0, 90)
    ax.set_xticks([0, 30, 60, 90], ["Eq", "30°N", "60°N", "90°N"])
    pressure(ax, max(level), min(level))
    head(fig, title, sub)
    key(fig, part, cf, lev, unit)
    return save(fig, dest)


# ── the page's panels ────────────────────────────────────────────────────────
def draw_maps(sets: dict, site: Path) -> dict:
    per = "m/s per standard deviation"

    def one(name: str, title: str, sub: str, G: dict, panel: dict, lim: tuple, **kw) -> dict:
        drawn = polar(site / f"map_{name}.webp", title, sub, G, panel["beta"], levels(*lim), per, panel["sig"], **kw)
        return dict(drawn, **told(panel, G["lat"]))

    V = sets["vortex"]
    years = f"{winter(V['years'][0])} to {winter(V['years'][-1])}"
    lim = tidy(reach(V["panels"].values()))
    sub = "change in that wind for one standard deviation more"
    names = (("f107", "Solar cycle"), ("ap", "Geomagnetic activity"), ("qbo", "Solar cycle × QBO"))
    out = dict(
        vortex=dict(
            n=len(V["years"]),
            winters=years,
            cells=V["cells"],
            lim=lim[0],
            mean=polar(
                site / "map_vortex_mean.webp",
                "The polar vortex",
                f"average December–February wind at 10 hPa, {years}",
                V,
                V["mean"],
                np.arange(0, 45.1, 5),
                "westerly wind (m/s)",
                cmap="YlGnBu",
            ),
            panels={k: one(f"vortex_{k}", name, sub, V, V["panels"][k], lim) for k, name in names},
        )
    )
    J = sets["jet"]
    lim = tidy(reach(J["panels"].values()))
    sub = "December wind at 1–3 hPa, per standard deviation of solar flux"
    shown = (("f107", "Every winter"), ("without", f"Without {winter(J['out'])}"))
    out["jet"] = dict(
        n=len(J["years"]),
        winters=f"{winter(J['years'][0])} to {winter(J['years'][-1])}",
        cells=J["cells"],
        lim=lim[0],
        out=J["out"],
        panels={k: one(f"jet_{k}", name, sub, J, J["panels"][k], lim, mean_step=20) for k, name in shown},
    )
    Sth = sets["south"]
    lim = tidy(reach(Sth["panels"].values()))
    sub = "September–October wind at 10 hPa, per standard deviation"
    out["south"] = dict(
        n=len(Sth["years"]),
        years=f"{Sth['years'][0]} to {Sth['years'][-1]}",
        cells=Sth["cells"],
        lim=lim[0],
        panels={k: one(f"south_{k}", name, sub, Sth, Sth["panels"][k], lim) for k, name in names[:2]},
    )
    return out


def told(panel: dict, lat: np.ndarray) -> dict:
    """What the page says of a map: its extremes, the cells that pass, the smallest q and, where cells pass, their
    latitudes and how many of them are positive."""
    b, q, sig = panel["beta"], panel["q"], panel["sig"]
    out = dict(min=float(b.min()), max=float(b.max()), sig=int(sig.sum()), q_min=float(np.nanmin(q)))
    if sig.any():
        rows = lat[sig.any(1)]
        out.update(sig_lat=[float(rows.min()), float(rows.max())], sig_up=int((b[sig] > 0).sum()))
    return out


def nan(a) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in row] for row in a], float)


def draw_sections(res: dict, d: Path, site: Path) -> dict:
    out, per = {}, "per standard deviation"
    A = res["A2"]
    bounds = np.array(A["layers_hpa"], float)  # (bottom, top) of each layer, the lowest first
    lat = np.array(A["lat"], float)
    out["ozone"] = blocks(
        site / "section_ozone.webp",
        "Since 1984, by latitude and layer",
        "ozone change per 100 units of solar flux",
        np.r_[lat - 2.5, lat[-1] + 2.5],
        np.r_[bounds[:, 0], bounds[-1, 1]],
        nan(A["beta"]),
        nan(A["q"]) < ss.FDR,
        SECTION_LIM["ozone"],
        "%",
        ([-60, -30, 0, 30, 60], ["60°S", "30°S", "Eq", "30°N", "60°N"]),
        box=(-20, 20, bounds[0, 0], bounds[-1, 1]),
        gaps=True,
    )
    lo, hi = res["B2"]["layer_hpa"]
    for hemi in ("north", "south"):
        h = res["B2"][hemi]
        first, last = (h["months"].index(r["month"]) for r in (h["primary"][0], h["primary"][-1]))
        lev = np.array(h["level"], float)
        le = 10 ** edges(np.log10(lev))
        inside = (lev >= lo * 0.99) & (lev <= hi * 1.01)
        out[f"particles_{hemi}"] = blocks(
            site / f"section_particles_{hemi}.webp",
            f"{hemi.capitalize()}: polar ozone by month and level",
            "change per standard deviation of geomagnetic activity",
            np.arange(len(h["months"])),
            lev,
            nan(h["beta"]).T,
            nan(h["q"]).T < ss.FDR,
            SECTION_LIM["particles"],
            "%",
            (range(len(h["months"])), h["months"]),
            box=(first - 0.5, last + 0.5, le[:-1][inside].max(), le[1:][inside].min()),
        )
    D = res.get("D")
    for key, name in (("ap", "Geomagnetic activity"), ("f107", "The solar cycle")) if D else ():
        g = D["grid"][key]
        out[f"temperature_{key}"] = blocks(
            site / f"section_temperature_{key}.webp",
            name,
            f"polar-cap temperature {per}",
            np.arange(len(D["months"])),
            D["level"],
            nan(g["beta"]),
            nan(g["q"]) < ss.FDR,
            SECTION_LIM["temperature"],
            "K",
            (range(len(D["months"])), D["months"]),
        )
    g = res["C"]["grid"]
    out["vortex"] = blocks(
        site / "section_vortex.webp",
        "Solar cycle, by month and level",
        f"zonal-mean zonal wind at 60°N {per} of solar flux",
        np.arange(len(g["months"])),
        g["level"],
        nan(g["beta"]),
        nan(g["q"]) < ss.FDR,
        SECTION_LIM["vortex"],
        "m/s",
        (range(len(g["months"])), g["months"]),
    )
    if "F" in res:
        J, e = res["F"], ss.Era5(d)
        G = J["grid"]
        order = np.argsort(G["lat"])
        lat = np.array(G["lat"], float)[order]
        years, where = J["table"]["year"], {p: i for i, p in enumerate(e.months)}
        rows_ = [int(np.argmin(np.abs(e.lat - v))) for v in lat]
        full = {calendar.month_abbr[k]: calendar.month_name[k] for k in range(1, 13)}
        for m, name in enumerate(G["months"]):
            month = list(calendar.month_abbr).index(name)
            when = [ss.period(y, month if month > 6 else month + 12) for y in years]
            at = [where[p] for p in when if p in where]
            box = J["box"] if name in J["targets"] else None
            out[f"jet_{name.lower()}"] = section(
                site / f"section_jet_{name.lower()}.webp",
                full[name],
                f"westerly wind {per} of solar flux; lines: its average",
                lat,
                G["level"],
                nan([[G["beta"][m][k][i] for i in order] for k in range(len(G["level"]))]),
                nan([[G["q"][m][k][i] for i in order] for k in range(len(G["level"]))]) < ss.FDR,
                e.u[at].mean(0)[:, rows_],
                SECTION_LIM["jet"],
                "m/s",
                box=box and (box["lat"][0], box["lat"][1], box["levels"][-1], box["levels"][0]),
            )
    return {k: dict(v, lim=SECTION_LIM[k.split("_")[0]][0]) for k, v in out.items()}


def main() -> None:
    d = ss.folder()
    out = d / "out"
    site = out / "site"
    site.mkdir(parents=True, exist_ok=True)
    path = out / "solar_strat.json"
    res = json.loads(path.read_text())
    maps = dict(sections=draw_sections(res, d, site))
    if (d / "era5_maps.npz").exists() and "F" in res:
        maps.update(draw_maps(analyse(d, res), site))
    else:
        print("::warning::era5_maps.npz or the ERA5 tests are not held: no maps this run", flush=True)
    res["maps"] = maps
    path.write_text(json.dumps(res, separators=(",", ":")))
    ss.upload(path)


if __name__ == "__main__":
    main()
