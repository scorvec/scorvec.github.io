"""The angular-momentum page's charts as still figures, drawn from the page's own data file.

    python src/aam_stills.py --data ../../assets/sst/data/aam_page.json --out ../../assets/sst/charts/aam

Nothing is downloaded: every figure is drawn from aam_page.json (aam_page.py), one WebP per view of the page, named
<view>[_<option>[_<option>]].webp. A view with nothing to show (no data, or nothing significant) has no file, and one
left by an earlier run is removed. Each figure is as wide as the others and as tall as its subject wants: a series
through time is wide, a scatter of two like quantities is square (and so narrower, at the same type size).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import house

WIDTH, DPI = 13.0, 130  # a full-width figure: 1690 px
SQUARE = 8.2  # the width of a figure whose plot is square
INK, MUTED, GRID = house.INK, house.MUTED, "#d5d1c7"
IFS, AIFS = house.MODEL["ifs"], house.MODEL["aifs"]
NORMAL, ZERO = house.ROLE["normal"], house.ROLE["zero"]
RAW, ATM, OCN, LAND = "#b3aea3", "#1b8a8f", "#2a6db0", "#c98500"
MTN, FRIC = "#b4541f", "#2a6db0"
DMDT = "#6a3d9a"  # the momentum's rate of change beside the torques: not the ink of the momentum itself
FC_LS = (0, (4, 2))  # a forecast continuing an analysed line in its colour, after the mark
SINCE_LS = (0, (1, 1.1))  # the runs' first days, until ERA5 arrives
SINCE = "IFS-ENS runs’ first days"
SD1, SD2 = "#e3dfd6", "#efece6"
SHARE = {"up": ("#e58a6b", "#a3201f"), "down": ("#7fb0d3", "#1f5a96")}  # members beyond one and two deviations
PALE = 0.35  # what could be chance
REGION = {"G": "Global", "NH": "Northern Hemisphere", "SH": "Southern Hemisphere"}
REGION_COLOUR = {"G": INK, "NH": "#2a6db0", "SH": "#b4541f"}
RUN_KEY = {"G": "global", "NH": "nh", "SH": "sh"}
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
UNIT = "10²⁵ kg m² s⁻¹"
LW = 2.6  # a main line


def arr(v) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def days(v) -> np.ndarray:
    return np.array([np.datetime64(str(s)[:16]) for s in v], dtype="datetime64[m]")


def dmy(s, year: bool = False) -> str:
    t = np.datetime64(str(s)[:10]).astype(object)
    return f"{t.day} {MON[t.month - 1]}" + (f" {t.year}" if year else "")


def run_name(D: dict) -> str:
    """The forecast's name for a title: IFS-ENS, run of 17 Dec 2026 12 UTC."""
    return (
        f"{D['model']}, run of {dmy(D['init'], True)} {D['init'][11:13]} UTC" if D.get("init") else D.get("model", "")
    )


def roll(y: np.ndarray, n: int) -> np.ndarray:
    """A centred running mean over n days (n odd), missing where any of them is."""
    if n <= 1:
        return y
    out, h = np.full(y.size, np.nan), (n - 1) // 2
    for i in range(h, y.size - h):
        w = y[i - h : i + h + 1]
        if np.isfinite(w).all():
            out[i] = w.mean()
    return out


# ── one figure: a title, a key under it, and the panels below ───────────────────────────────────────────────────────
def line_key(label: str, colour: str, lw: float = LW, ls="-", marker=None) -> Line2D:
    return Line2D([], [], color=colour, lw=lw, ls=ls, marker=marker, markersize=6, label=label)


def band_key(label: str, colour: str, alpha: float = 1.0) -> Patch:
    return Patch(facecolor=colour, alpha=alpha, lw=0, label=label)


class Fig:
    """A figure ``width`` wide and ``height`` tall (inches) under the house type scale: the title and the key are
    measured, and ``axes`` places panels in what is left."""

    def __init__(self, title: str, width: float, height: float, handles=(), left: float = 0.95, right: float = 0.3):
        self.fig = fig = plt.figure(figsize=(width, height))
        self.w, self.h = fig.get_size_inches()
        self.u = u = self.w / width  # a nominal inch
        self.left, self.right = left * u, right * u
        y = self.h - 0.16 * u
        t = fig.text(self.left / self.w, y / self.h, title, fontsize=13.5, fontweight="semibold", color=INK, va="top")
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        y -= t.get_window_extent(r).height / fig.dpi + 0.1 * u
        leg = self._key(list(handles), y, r) if handles else None
        if leg is not None:
            y -= leg.get_window_extent(r).height / fig.dpi + 0.06 * u
        self.top = y - 0.1 * u

    def _key(self, handles: list, y: float, r):
        room = (self.w - self.left - self.right) * self.fig.dpi
        for ncol in range(len(handles), 0, -1):
            leg = self.fig.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(self.left / self.w, y / self.h),
                ncol=ncol,
                frameon=False,
                borderaxespad=0,
                borderpad=0,
                handlelength=2.2,
                columnspacing=1.6,
                handletextpad=0.55,
                labelspacing=0.4,
                fontsize=10,
                labelcolor=INK,
            )
            self.fig.canvas.draw()
            if leg.get_window_extent(r).width <= room or ncol == 1:
                return leg
            leg.remove()
        return None

    def axes(self, x0=0.0, y0=0.0, w=1.0, h=1.0, bottom: float = 0.62, top: float = 0.0, square: bool = False):
        """A panel over the given fractions of the room under the key, less ``top`` inches for panels that carry a
        title; ``square`` makes it as wide as it is tall."""
        bw, bh = self.w - self.left - self.right, self.top - (bottom + top) * self.u
        rect = [self.left + x0 * bw, bottom * self.u + y0 * bh, w * bw, h * bh]
        if square:
            side = min(rect[2], rect[3])
            rect = [rect[0] + (rect[2] - side) / 2, rect[1] + rect[3] - side, side, side]
        ax = self.fig.add_axes([rect[0] / self.w, rect[1] / self.h, rect[2] / self.w, rect[3] / self.h])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3.5, labelsize=10.5)
        return ax

    def save(self, path: Path) -> None:
        self.fig.savefig(path, dpi=DPI, facecolor="white", pil_kwargs={"quality": 84, "method": 6})
        plt.close(self.fig)


def panel_key(ax, handles: list) -> None:
    """A panel's own key on one row above it, for a figure whose panels show different quantities."""
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.03),
        ncol=len(handles),
        frameon=False,
        borderaxespad=0,
        borderpad=0,
        handlelength=2.2,
        columnspacing=1.6,
        handletextpad=0.55,
        fontsize=10,
        labelcolor=INK,
    )


def date_axis(ax, t0, t1) -> None:
    """Ticks that suit the span: days and months for a season, months for a year or two, years beyond."""
    span = (np.datetime64(t1) - np.datetime64(t0)).astype("timedelta64[D]").astype(int)
    ax.set_xlim(t0, t1)
    if span <= 150:
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    elif span <= 1100:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1 if span <= 450 else 2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _month(v)))
    else:
        ax.xaxis.set_major_locator(mdates.YearLocator(4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _month(v: float) -> str:
    t = mdates.num2date(v)
    return f"{MON[t.month - 1]}\n{t.year}" if t.month == 1 else MON[t.month - 1]


def fit_y(ax, x, series, t0, t1, pad: float = 0.07) -> None:
    """The y-range of what the span shows."""
    keep = (x >= np.datetime64(t0)) & (x <= np.datetime64(t1))
    v = np.concatenate([s[keep[: s.size]] if s.size == x.size else s for s in series])
    v = v[np.isfinite(v)]
    if v.size and v.max() > v.min():
        d = pad * (v.max() - v.min())
        ax.set_ylim(v.min() - d, v.max() + d)


def forecast_mark(ax, t, label: bool = True) -> None:
    ax.axvline(t, color=MUTED, lw=1.1, ls=":")
    lo, hi = ax.get_xlim()
    late = mdates.date2num(t) > hi - 0.1 * (hi - lo)  # fifteen days of two years leave no room after the line
    if label:
        ax.annotate(
            "forecast",
            (t, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-4 if late else 4, -4),
            textcoords="offset points",
            ha="right" if late else "left",
            va="top",
            fontsize=9.5,
            color=MUTED,
        )


def bridged(ax, t, y, before, after, colour: str, lw: float = 1.8) -> None:
    """The first day of each run since ERA5 ends, joined to ERA5's last value and to the newest forecast's first."""
    ends = [q for q in (before, after) if q is not None and np.isfinite(q[1])]
    x = np.concatenate([t, np.array([q[0] for q in ends], dtype="datetime64[m]")])
    v = np.concatenate([y, [q[1] for q in ends]])
    i = np.argsort(x)
    ax.plot(x[i], v[i], color=colour, lw=lw, ls=SINCE_LS, zorder=2.6)


def zero(ax) -> None:
    ax.axhline(0, color=ZERO, lw=1.1, zorder=1.5)


def whiskers(ax, x, y, lo, hi, colour: str, line: bool = True, lw: float = 2.2, ms: float = 6.5, **kw) -> None:
    ok = np.isfinite(y)
    ax.errorbar(
        np.asarray(x)[ok],
        y[ok],
        yerr=[(y - lo)[ok], (hi - y)[ok]],
        color=colour,
        lw=lw if line else 0,
        marker="o",
        ms=ms,
        elinewidth=1.4,
        capsize=3,
        ecolor=kw.pop("ecolor", colour),
        **kw,
    )


RANGE_LS = (0, (2, 2))  # the record's lowest and highest: shorter dashes than the normal's


# ── the winds' angular momentum ─────────────────────────────────────────────────────────────────────────────────────
def aam(D: dict, out: Path, view: str) -> bool:
    """The momentum itself: the last year and the IFS-ENS forecast ("year"), or the coming weeks from AIFS-SUBS ("weeks")."""
    A = D.get({"year": "absolute", "weeks": "weeks"}[view])
    if not A:
        return False
    span, obs_t = days(A["span"]), days(A["dates"])
    fc_t = days(A["valid"]) if "valid" in A else None
    run = f" and {run_name(D)}" if fc_t is not None else ""
    if view == "weeks":
        run = f" and AIFS-SUBS, run of {dmy(A['init'], year=True)} 00 UTC"
    F = Fig(
        f"Atmospheric angular momentum: {'the coming weeks' if view == 'weeks' else 'the globe and each hemisphere'} · ERA5{run}",
        WIDTH,
        6.4,
        [
            line_key("ERA5, then the forecast mean", INK),
            band_key("members 10–90%", INK, 0.3),
            line_key("1991–2020 normal", INK, 1.3, (0, (5, 3))),
            band_key("±1σ of a single day", INK, 0.12),
            line_key(f"lowest and highest, {D['record']['years'][0]}–{D['record']['years'][1]}", INK, 1.1, RANGE_LS),
            line_key(SINCE, INK, 1.8, SINCE_LS),
        ],
        right=2.6,
    )
    ax = F.axes()
    ends = []
    for reg, colour in REGION_COLOUR.items():
        R = A[reg]
        normal, sd, obs = arr(R["normal"]), arr(R["sd"]), arr(R["obs"])
        ax.fill_between(span, normal - sd, normal + sd, color=colour, alpha=0.12, lw=0)
        ax.plot(span, normal, color=colour, lw=1.3, ls=(0, (5, 3)))
        for edge in ("low", "high"):
            if edge in R:
                ax.plot(span, arr(R[edge]), color=colour, lw=1.1, ls=RANGE_LS, alpha=0.8)
        ax.plot(obs_t, obs, color=colour, lw=LW)
        end = obs[np.isfinite(obs)][-1]
        if fc_t is not None and "fc" in R:
            f = {k: arr(v) for k, v in R["fc"].items()}
            ax.fill_between(fc_t, f["p10"], f["p90"], color=colour, alpha=0.3, lw=0)
            ax.plot(fc_t, f["mean"], color=colour, lw=LW)
            b = D["bridge"]
            bridged(ax, days(b["valid"]), arr(b[reg]["aam"]), (obs_t[-1], end), (fc_t[0], f["mean"][0]), colour)
            end = f["mean"][-1]
        ends.append([end, end, f"{REGION[reg].replace('Global', 'Globe')} {end:.1f}", colour])
    # each line named at its end, the names moved apart where two lines end together
    room = 0.055 * np.diff(ax.get_ylim())[0]
    ends.sort(key=lambda e: e[0])
    for lo, hi in itertools.pairwise(ends):
        hi[1] = max(hi[1], lo[1] + room)
    for _, at, text, colour in ends:
        ax.annotate(
            text,
            (1, at),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color=colour,
            annotation_clip=False,
        )
    if fc_t is not None:
        forecast_mark(ax, fc_t[0])
    zero(ax)
    ax.set_xlim(span[0], span[-1])
    if view == "weeks":
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    else:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _month(v)))
    ax.set_ylabel(f"atmospheric angular momentum, {UNIT}")
    F.save(out / f"aam_{view}.webp")
    return True


# ── length of day ───────────────────────────────────────────────────────────────────────────────────────────────────
def lod(D: dict, out: Path, view: str, span: str) -> bool:
    L, F_ = D["lod"], D.get("lod_fc") or {}
    path = out / f"lod_{view}_{span}.webp"
    if span == "all":
        M = L["monthly"]
        F = Fig("Length of day since 1992: monthly means, tides removed · IERS", WIDTH, 5.6)
        ax = F.axes()
        x = days([f"{m}-15" if len(m) == 7 else m for m in M["dates"]])
        ax.plot(x, arr(M["lod_tf"]), color=INK, lw=2.0)
        zero(ax)
        date_axis(ax, x[0], x[-1])
        ax.set_ylabel("ms over 86,400 s")
        F.save(path)
        return True
    x, fx = days(L["dates"]), days(F_["valid"]) if F_.get("valid") else None
    last = np.datetime64(L["last_obs"])
    t0, t1 = last - np.timedelta64({"3m": 90, "1y": 365, "2y": 730}[span], "D"), (fx[-1] if fx is not None else x[-1])
    init = np.datetime64(D["init"][:16]) if D.get("init") else last
    run = f" · {run_name(D)}" if fx is not None else ""
    if view == "dev":
        pred = arr(L["pred_tf"]) - arr(L["normal"])
        H = [line_key("measured, tides removed", INK), line_key("the atmosphere’s share (GFZ)", ATM)]
        H += [line_key("IERS prediction", INK, 1.8, ":")]
        if fx is not None:
            H.append(line_key("IFS-ENS mean", IFS))
        F = Fig(f"Length of day against normal · IERS{run}", WIDTH, 6.0, H)
        ax = F.axes()
        series = [arr(L["dev"]), arr(L["dev_atm"]), pred]
        ax.plot(x, series[1], color=ATM, lw=2.2)
        ax.plot(x, series[0], color=INK, lw=LW)
        ax.plot(x, pred, color=INK, lw=1.8, ls=":")
        if fx is not None:
            ax.plot(fx, arr(F_["dev_mean"]), color=IFS, lw=LW)
            series.append(arr(F_["dev_mean"]))
            forecast_mark(ax, init)
        zero(ax)
        ax.set_ylabel("ms against normal")
    else:
        H = [line_key("tides removed", INK), line_key("measured, with tides", RAW, 1.6)]
        H += [line_key("what the atmosphere explains", ATM), line_key("normal", NORMAL, 1.6, "--")]
        H += [line_key("IERS prediction", INK, 1.8, ":")]
        if fx is not None:
            H += [line_key("IFS-ENS mean", IFS), band_key("members 10–90%", IFS, 0.25)]
        F = Fig(f"Length of day · IERS{run}", WIDTH, 6.0, H)
        ax = F.axes()
        series = [arr(L[k]) for k in ("lod", "normal", "atm_line", "lod_tf", "pred_tf")]
        ax.plot(x, series[0], color=RAW, lw=1.6)
        ax.plot(x, series[1], color=NORMAL, lw=1.6, ls="--")
        ax.plot(x, series[2], color=ATM, lw=2.2)
        ax.plot(x, series[3], color=INK, lw=LW)
        ax.plot(x, series[4], color=INK, lw=1.8, ls=":")
        if fx is not None:
            ax.fill_between(fx, arr(F_["p10"]), arr(F_["p90"]), color=IFS, alpha=0.25, lw=0)
            ax.plot(fx, arr(F_["mean"]), color=IFS, lw=LW)
            series += [arr(F_["p10"]), arr(F_["p90"])]
            forecast_mark(ax, init)
        ax.set_ylabel("ms over 86,400 s")
    date_axis(ax, t0, t1)
    fit_y(ax, x, series, t0, t1)
    F.save(path)
    return True


# ── the day length against the atmosphere ───────────────────────────────────────────────────────────────────────────
def _changes(L: dict, K: dict, n: int):
    def chg(v):
        d = np.full(v.size, np.nan)
        d[n:] = v[n:] - v[:-n]
        return d

    x = days(L["dates"])
    final, atm, rapid = chg(arr(L["lod_b"])), chg(arr(L["atm"])), chg(arr(L["lod_tf"]))
    rapid[x <= np.datetime64(K["all"]["last"])] = np.nan
    return x, final, atm, rapid


def check_changes(D: dict, out: Path, n: int) -> bool:
    L, K = D["lod"], D.get("check") or {}
    if not K.get("lags"):
        return False
    x, final, atm, rapid = _changes(L, K, n)
    last = np.datetime64(L["last_obs"])
    H = [line_key("measured (IERS final)", INK), line_key("measured (IERS rapid, not scored)", INK, 1.8, ":")]
    F = Fig(
        f"{n}-day changes in the length of day: measured and the atmosphere’s",
        WIDTH,
        5.8,
        [*H, line_key("the atmosphere (GFZ)", ATM)],
    )
    ax = F.axes()
    ax.plot(x, atm, color=ATM, lw=2.2)
    ax.plot(x, final, color=INK, lw=LW)
    ax.plot(x, rapid, color=INK, lw=1.8, ls=":")
    zero(ax)
    t0 = last - np.timedelta64(365, "D")
    date_axis(ax, t0, last)
    fit_y(ax, x, [final, atm, rapid], t0, last)
    ax.set_ylabel(f"{n}-day change, ms")
    F.save(out / f"check_changes_{n}.webp")
    return True


def check_scatter(D: dict, out: Path, n: int) -> bool:
    L, K = D["lod"], D.get("check") or {}
    if not K.get("lags"):
        return False
    x, final, atm, _ = _changes(L, K, n)
    ok = np.isfinite(final) & np.isfinite(atm)
    new = x > np.datetime64(K["all"]["last"]) - np.timedelta64(365, "D")
    m = 1.08 * max(0.01, np.nanmax(np.abs(np.concatenate([final[ok], atm[ok]]))))
    H = [Line2D([], [], color=RAW, marker="o", lw=0, ms=6, label="the year before")]
    H += [Line2D([], [], color=ATM, marker="o", lw=0, ms=6, label="the last year"), line_key("1:1", NORMAL, 1.4, "--")]
    F = Fig(f"{n}-day changes in the length of day", SQUARE, 8.0, H)
    ax = F.axes(square=True)
    ax.plot([-m, m], [-m, m], color=NORMAL, lw=1.4, ls="--")
    for sel, colour in ((ok & ~new, RAW), (ok & new, ATM)):
        ax.scatter(atm[sel], final[sel], s=26, color=colour, alpha=0.8, edgecolors="white", linewidths=0.5, zorder=3)
    ax.axhline(0, color=ZERO, lw=1.0)
    ax.axvline(0, color=ZERO, lw=1.0)
    ax.set(xlim=(-m, m), ylim=(-m, m), aspect="equal")
    ax.set_xlabel("the atmosphere’s change (GFZ), ms")
    ax.set_ylabel("measured change (IERS), ms")
    F.save(out / f"check_scatter_{n}.webp")
    return True


def check_lags(D: dict, out: Path) -> bool:
    K = D.get("check") or {}
    if not K.get("lags"):
        return False
    lags, sets = (
        [str(v) for v in K["lags"]],
        (("all", f"since {K['all']['first'][:4]}", INK), ("year", "the last year", ATM)),
    )
    F = Fig(
        "Share of the measured change in the length of day that the atmosphere accounts for",
        WIDTH,
        5.6,
        [line_key(name, colour, 2.2, marker="o") for _, name, colour in sets],
    )
    ax = F.axes()
    drawn = False
    for key, _, colour in sets:
        W = K[key]
        sig = np.array(W["significant"], dtype=bool)
        y = np.where(sig, arr(W["ve"]), np.nan)
        whiskers(ax, np.arange(len(lags)), y, arr(W["lo"]), arr(W["hi"]), colour)
        drawn |= bool(sig.any())
    ax.set_xticks(np.arange(len(lags)), lags)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("change over (days)")
    ax.set_ylabel("share of the measured change")
    if drawn:
        F.save(out / "check_lags.webp")
    plt.close(F.fig)
    return drawn


def check_years(D: dict, out: Path) -> bool:
    K = D.get("check") or {}
    Y = K.get("years")
    if not Y:
        return False
    sig = np.array(Y["significant"], dtype=bool)
    if not sig.any():
        return False
    yr, ve, lo, hi = (arr(Y[k])[sig] for k in ("year", "ve", "lo", "hi"))
    F = Fig(
        f"Share of the measured {K['n_head']}-day changes that the atmosphere accounts for, year by year", WIDTH, 5.4
    )
    ax = F.axes()
    whiskers(ax, yr, ve, lo, hi, INK, line=False, ecolor=MUTED)
    ax.set_ylim(max(0, np.floor((lo.min() - 0.03) * 20) / 20), 1.005)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_ylabel(f"share of the measured {K['n_head']}-day change")
    F.save(out / "check_years.webp")
    return True


# ── oceans and land water ───────────────────────────────────────────────────────────────────────────────────────────
def water_year(D: dict, out: Path) -> bool:
    S = (D.get("water") or {}).get("season")
    if not S or not S.get("significant"):
        return False
    H = [Line2D([], [], color=INK, marker="o", lw=0, ms=7, label="measured less the atmosphere, 95%")]
    H += [line_key("oceans, land water and sea level", INK), line_key("oceans", OCN, 1.8, "--")]
    F = Fig(
        f"The seasonal cycle the atmosphere leaves in the length of day, {S['years'][0]}–{S['years'][1]}",
        WIDTH,
        5.6,
        [*H, line_key("land water and sea level", LAND, 1.8, "--")],
    )
    ax = F.axes()
    x = np.arange(12)
    ax.plot(x, arr(S["ocn"]), color=OCN, lw=1.8, ls="--")
    ax.plot(x, arr(S["land"]), color=LAND, lw=1.8, ls="--")
    ax.plot(x, arr(S["water"]), color=INK, lw=LW)
    whiskers(ax, x, arr(S["resid"]), arr(S["resid_lo"]), arr(S["resid_hi"]), INK, line=False, ms=7.5)
    zero(ax)
    ax.set_xticks(x, MON)
    ax.set_ylabel("day length, ms")
    F.save(out / "water_year.webp")
    return True


def water_lags(D: dict, out: Path) -> bool:
    W = D.get("water") or {}
    if not W.get("lags"):
        return False
    steps = (("atm", "the atmosphere", ATM), ("ocn", "+ the oceans", OCN), ("all", "+ land water and sea level", LAND))
    left = lambda v: (1 - arr(v)) * 100  # noqa: E731
    rows = []  # the steps that add significantly somewhere
    for key, name, colour in steps:
        R = W[key]
        shown = arr(R["lo"]) > 0 if key == "atm" else np.array(R["gain_sig"], dtype=bool)
        if shown.any():
            rows.append((np.where(shown, left(R["ve"]), np.nan), left(R["hi"]), left(R["lo"]), name, colour))
    if not rows:
        return False
    F = Fig(
        f"What is left of the measured change in the length of day, {W['first'][:4]}–{W['last'][:4]}",
        WIDTH,
        5.8,
        [line_key(name, colour, 2.2, marker="o") for *_, name, colour in rows],
    )
    ax = F.axes()
    x = np.arange(len(W["lags"]))
    for y, lo, hi, _, colour in rows:
        whiskers(ax, x, y, lo, hi, colour)
    ax.set_yscale("log")
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
    lo, hi = ax.get_ylim()
    ax.set_yticks([t for t in ticks if lo * 0.8 <= t <= hi * 1.25])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.minorticks_off()
    ax.set_xticks(x, [str(v) for v in W["lags"]])
    ax.set_xlabel("change over (days)")
    ax.set_ylabel("measured change left unexplained")
    F.save(out / "water_lags.webp")
    return True


# ── El Niño ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def enso_events(D: dict, out: Path) -> bool:
    E = D.get("enso") or {}
    if not E.get("events"):
        return False
    cur = next((e for e in E["events"] if e.get("current")), None)
    styles = itertools.cycle([("#4a4744", "-"), (MUTED, "--"), ("#a39e94", ":")])
    H, lines = [], []
    for e in E["events"]:
        colour, ls = (AIFS, "-") if e.get("current") else next(styles)
        lw = 3.2 if e.get("current") else 2.0
        lines.append((arr(e["atm"]), colour, ls, lw))
        H.append(line_key(e["label"], colour, lw, ls))
    if cur and cur.get("pred"):
        H.append(band_key("what Niño-3.4 alone predicts, 95%", AIFS, 0.2))
    F = Fig("The atmosphere’s part of the length of day in the big El Niños · GFZ, monthly means", WIDTH, 6.0, H)
    ax = F.axes()
    if cur and cur.get("pred"):
        x = np.arange(len(cur["pred_lo"]))
        ax.fill_between(x, arr(cur["pred_lo"]), arr(cur["pred_hi"]), color=AIFS, alpha=0.2, lw=0)
    for y, colour, ls, lw in lines:
        ax.plot(np.arange(y.size), y, color=colour, ls=ls, lw=lw)
    zero(ax)
    n = max(y.size for y, *_ in lines)
    ax.set_xticks(np.arange(0, n, 2), [MON[i % 12] for i in range(0, n, 2)])
    ax.set_xlim(-0.4, n - 0.6)
    ax.set_xlabel("from January of the onset year")
    ax.set_ylabel("day length from the atmosphere, ms")
    F.save(out / "enso_events.webp")
    return True


def enso_link(D: dict, out: Path) -> bool:
    E = D.get("enso") or {}
    if not E.get("events") or not E.get("significant"):
        return False
    S, fit = E["scatter"], E["line"]
    years = f"{E['fit'][0]}–{E['fit'][1]}"
    cur = next((e for e in E["events"] if e.get("current")), None)
    H = [Line2D([], [], color=RAW, marker="o", lw=0, ms=6, label=f"months {years}")]
    H += [line_key("fit", INK, 2.0), band_key("its 95% range", SD1)]
    if cur:
        H.append(Line2D([], [], color=AIFS, marker="o", lw=0, ms=8, label=cur["label"]))
    F = Fig("The atmosphere’s part of the length of day against Niño-3.4", SQUARE, 7.6, H)
    ax = F.axes()
    ax.fill_between(arr(fit["x"]), arr(fit["lo"]), arr(fit["hi"]), color=SD1, lw=0)
    ax.plot(arr(fit["x"]), arr(fit["y"]), color=INK, lw=2.0)
    ax.scatter(arr(S["n34"]), arr(S["atm"]), s=24, color=RAW, alpha=0.85, edgecolors="white", linewidths=0.5, zorder=3)
    if cur:
        onset = (E.get("onset") or {}).get("month")
        cx, cy = arr(cur["n34"]), arr(cur["atm"])
        ok = np.isfinite(cx) & np.isfinite(cy)
        ax.scatter(cx[ok], cy[ok], s=62, color=AIFS, edgecolors="white", linewidths=0.9, zorder=4)
        for i in np.flatnonzero(ok):
            month = f"{cur['year'] + i // 12}-{i % 12 + 1:02d}"
            if onset and month >= onset:
                ax.annotate(
                    MON[i % 12],
                    (cx[i], cy[i]),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9.5,
                    color=INK,
                )
    ax.axhline(0, color=ZERO, lw=1.0)
    ax.axvline(0, color=ZERO, lw=1.0)
    ax.set_xlabel("Niño-3.4, °C")
    ax.set_ylabel("day length from the atmosphere, ms")
    F.save(out / "enso_link.webp")
    return True


def enso_lags(D: dict, out: Path) -> bool:
    E = D.get("enso") or {}
    G = E.get("lags")
    if not G:
        return False
    sig = np.array(G["sig"], dtype=bool)
    if not sig.any():
        return False
    k, r, lo, hi = (arr(G[key])[sig] for key in ("k", "r", "lo", "hi"))
    F = Fig(
        f"Correlation of the atmosphere’s part of the length of day with Niño-3.4, {E['fit'][0]}–{E['fit'][1]}",
        WIDTH,
        5.4,
    )
    ax = F.axes()
    whiskers(ax, k, r, lo, hi, INK, ecolor=MUTED)
    ax.axvline(0, color=ZERO, lw=1.0)
    ax.set_xlim(k[0] - 0.6, k[-1] + 0.6)
    ax.set_ylim(0, hi.max() + 0.05)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel("Niño-3.4 ahead by (months); negative: the atmosphere ahead")
    ax.set_ylabel("correlation")
    F.save(out / "enso_lags.webp")
    return True


# ── the spin-up meter's days ahead, and the day-length forecasts' record ────────────────────────────────────────────
def meter(D: dict, out: Path) -> bool:
    fc = (D.get("budget") or {}).get("fc")
    if not fc or not D.get("meter"):
        return False
    f = {k: arr(v) for k, v in fc["G"]["dmdt"].items()}
    x = days(fc["mid"])
    H = [band_key("gaining westerly momentum", MTN), band_key("losing it", FRIC), line_key("members 10–90%", INK, 1.4)]
    F = Fig(
        f"Change in the atmosphere’s angular momentum, days 1–15 · {run_name(D)}",
        WIDTH,
        4.6,
        [*H, band_key("normal ±1σ", SD1)],
    )
    ax = F.axes()
    ax.fill_between(x, f["clim"] - f["sd"], f["clim"] + f["sd"], color=SD1, lw=0)
    ax.bar(x, f["mean"], width=0.62, color=np.where(f["mean"] > 0, MTN, FRIC), zorder=3)
    ax.errorbar(
        x,
        f["mean"],
        yerr=[f["mean"] - f["p10"], f["p90"] - f["mean"]],
        color=INK,
        lw=0,
        elinewidth=1.4,
        capsize=3,
        zorder=4,
    )
    zero(ax)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_ylabel("Hadley")
    ax.grid(axis="x", visible=False)
    F.save(out / "meter.webp")
    return True


def skill(D: dict, out: Path) -> bool:
    """The day-length forecasts' skill: IFS-ENS's once enough of its runs are verified, AIFS-ENS's until then."""
    S = D.get("skill") or {}
    model = S.get("shown")
    pair = [
        ((S.get(k) or {}).get(model), name, colour)
        for k, name, colour in (
            ("lod", "against the measured day length (IERS)", INK),
            ("atm", "against the atmosphere’s share (GFZ)", ATM),
        )
    ]
    pair = [p for p in pair if p[0] and any(p[0]["significant"])]
    if not pair:
        return False
    F = Fig(
        f"{model} forecasts of the change in the length of day: skill over holding the departure from normal",
        WIDTH,
        5.0,
        [band_key(name, colour) for _, name, colour in pair],
    )
    ax = F.axes()
    leads, w = arr(S["leads"]), 0.8 / len(pair)
    for i, (s, _, colour) in enumerate(pair):
        sig = np.array(s["significant"], dtype=bool)
        y, lo, hi = (np.where(sig, arr(s[k]), np.nan) for k in ("ss", "lo", "hi"))
        at = leads + (i - (len(pair) - 1) / 2) * w
        ax.bar(at, y, width=w * 0.92, color=colour, zorder=3)
        ok = np.isfinite(y)
        ax.errorbar(
            at[ok], y[ok], yerr=[(y - lo)[ok], (hi - y)[ok]], color=MUTED, lw=0, elinewidth=1.4, capsize=3, zorder=4
        )
    ax.set_ylim(0, 1)
    ax.set_xticks(leads)
    ax.set_xlim(leads[0] - 0.6, leads[-1] + 0.6)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("lead (days)")
    ax.set_ylabel("skill")
    F.save(out / "skill.webp")
    return True


# ── the budget ──────────────────────────────────────────────────────────────────────────────────────────────────────
def budget(D: dict, out: Path, reg: str, n: int) -> bool:
    B = D.get("budget") or {}
    if not B.get("obs"):
        return False
    O, fc = B["obs"][reg], B.get("fc")
    P = fc[reg] if fc else None
    x = days([f"{d}T12:00" for d in B["obs"]["dates"]])
    above = [line_key("angular momentum (winds), ERA5", INK), line_key("mass term, ERA5", NORMAL, 1.6, "--")]
    if P:
        above += [
            line_key("IFS-ENS mean", IFS),
            band_key("members 10–90%", IFS, 0.25),
            line_key(SINCE, INK, 1.8, SINCE_LS),
        ]
    below = [
        line_key("change in angular momentum", DMDT),
        line_key("mountain torque with gravity-wave drag", MTN, 2.0),
        line_key("friction torque", FRIC, 2.0),
    ]
    if n == 1:
        below.append(band_key("±1σ of a day’s net torque", SD1))
    mean = "" if n == 1 else f", {n}-day means"
    F = Fig(
        f"{REGION[reg]} momentum budget against normal{mean} · ERA5{' and ' + run_name(D) if P else ''}",
        WIDTH,
        8.2,
    )
    top, low = F.axes(y0=0.68, h=0.32, bottom=0.62, top=0.3), F.axes(h=0.58, top=0.3)
    panel_key(top, above)
    panel_key(low, below)
    top.plot(x, roll(arr(O["aamm"]), n), color=NORMAL, lw=1.6, ls="--")
    top.plot(x, roll(arr(O["aam"]), n), color=INK, lw=LW)
    sd = arr(O["net_sd"])
    if n == 1:
        low.fill_between(x, -sd, sd, color=SD1, lw=0)
    low.plot(x, roll(arr(O["fric"]), n), color=FRIC, lw=2.0)
    # one orographic torque: how it splits between the resolved terrain and the drag scheme is the grid's doing
    low.plot(x, roll(arr(O["mtn"]) + arr(O["gwd"]), n), color=MTN, lw=2.0)
    low.plot(x, roll(arr(O["dmdt"]), n), color=DMDT, lw=LW)
    end = x[-1]
    if P:
        valid, mid = days(fc["valid"]), days(fc["mid"])
        tmid = days(fc.get("torque_mid") or fc["mid"])
        top.fill_between(valid, arr(P["mr_anom"]["p10"]), arr(P["mr_anom"]["p90"]), color=IFS, alpha=0.25, lw=0)
        top.plot(valid, arr(P["mr_anom"]["mean"]), color=IFS, lw=LW)
        S = D["bridge"]
        first = (valid[0], P["mr_anom"]["mean"][0])
        if n == 1:
            bridged(top, days(S["valid"]), arr(S[reg]["anom"]), (x[-1], O["aam"][-1]), first, INK)
        whole = lambda d, k: arr(d[k]) + (arr(d["gwd"]) if k == "mtn" and d.get("gwd") else 0.0)  # noqa: E731
        for key, colour, last in (("fric", FRIC, O["fric"][-1]), ("mtn", MTN, O["mtn"][-1] + O["gwd"][-1])):
            if P.get(key):
                y = whole(P, key)
                low.plot(tmid, y, color=colour, lw=2.0, ls=FC_LS)
                if n == 1:
                    bridged(low, days(S["torque_valid"]), whole(S[reg], key), (x[-1], last), (tmid[0], y[0]), colour)
        low.plot(mid, arr(P["dmdt"]["anom"]), color=DMDT, lw=2.4, ls=FC_LS)
        end = valid[-1]
        init = np.datetime64(D["init"][:16])
        forecast_mark(top, init)
        forecast_mark(low, init)
    for ax in (top, low):
        zero(ax)
        ax.set_xlim(x[0], end)
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    top.tick_params(labelbottom=False)
    top.set_ylabel(f"momentum, {UNIT}")
    low.set_ylabel("torque, Hadley")
    F.save(out / f"budget_{reg}_{n}.webp")
    return True


def recent(ax, sd: float, obs: tuple, fc: tuple, band: tuple | None, between: tuple | None) -> float:
    """One panel of the last weeks and the forecast, each a (times, values): ERA5, the runs' first days since, the
    forecast and its 10-90 % band, over one and two standard deviations of a day. Returns the reach of the values."""
    ax.axhspan(-2 * sd, 2 * sd, color=SD2, lw=0)
    ax.axhspan(-sd, sd, color=SD1, lw=0)
    ax.plot(*obs, color=INK, lw=2.0)
    if fc[1].size:
        if band:
            ax.fill_between(fc[0], *band, color=IFS, alpha=0.25, lw=0)
        ax.plot(*fc, color=IFS, lw=LW)
        if between:
            bridged(ax, *between, (obs[0][-1], obs[1][-1]), (fc[0][0], fc[1][0]), INK)
    zero(ax)
    ax.axvline(fc[0][0], color=MUTED, lw=1.0, ls=":")
    ax.set_xlim(obs[0][0], fc[0][-1])
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    return 1.1 * max(2.2 * sd, np.nanmax(np.abs(np.concatenate([obs[1], fc[1]]))))


def drag(D: dict, out: Path) -> bool:
    """The gravity-wave torque's own forecast: globe and hemispheres on one scale, then the ranges."""
    B = D.get("budget") or {}
    G = B.get("drag")
    if not G:
        return False
    names = {"G": "Globe", "NH": REGION["NH"], "SH": REGION["SH"]} | B["ranges_fc"]["names"]
    H = [
        line_key("ERA5", INK, 2.0),
        line_key("forecast", IFS),
        band_key("10–90% range", IFS, 0.25),
        line_key("runs’ first days", INK, 1.8, SINCE_LS),
        band_key("±1σ of a single day", SD1),
        band_key("±2σ", SD2),
    ]
    F = Fig(
        f"Gravity-wave drag torque against normal, estimated · {run_name(D).replace('IFS-ENS', 'IFS control')}",
        WIDTH,
        9.6,
        H,
    )
    xo, xf, xs = days(G["obs_valid"]), days(G["valid"]), days(G["since"])
    wide = []
    for i, (c, name) in enumerate(names.items()):
        row, k = divmod(i, 3)
        ax = F.axes(x0=k / 3 + 0.035 * (k > 0), y0=(2 - row) * 0.345, w=1 / 3 - 0.035, h=0.25, bottom=0.45)
        g = G["areas"][c]
        m = recent(
            ax,
            g["sd"],
            (xo, arr(g["obs"])),
            (xf, arr(g["mean"])),
            (arr(g["p10"]), arr(g["p90"])),
            (xs, arr(g["since"])),
        )
        if row == 0:
            wide.append((ax, m))
        ax.set_ylim(-m, m)
        ax.set_title(name, loc="left", fontsize=11, fontweight="semibold", color=INK, pad=4)
        if k == 0:
            ax.set_ylabel("Hadley")
    for ax, _ in wide:
        ax.set_ylim(-max(m for _, m in wide), max(m for _, m in wide))
    F.save(out / "drag.webp")
    return True


def ranges(D: dict, out: Path) -> bool:
    B = D.get("budget") or {}
    R = B.get("ranges_fc")
    if not R:
        return False
    each = (R.get("members") or {}).get("ranges", {})
    peak = lambda c: max(np.abs(arr(R["series"].get(c) or [0])) / (R["sd"].get(c) or 1))  # noqa: E731
    codes = sorted(R["names"], key=peak, reverse=True)
    xo, xf = days([f"{d}T12:00" for d in B["obs"]["dates"][-60:]]), days(R["valid"])
    H = [
        line_key("ERA5", INK, 2.0),
        line_key("IFS-ENS mean", IFS),
        *([band_key("10–90% of members", IFS, 0.25)] if each else []),
        line_key(SINCE, INK, 1.8, SINCE_LS),
        band_key("±1σ of a single day", SD1),
        band_key("±2σ", SD2),
    ]
    F = Fig(f"Mountain torque against normal, range by range · ERA5 and {run_name(D)}", WIDTH, 7.0, H)
    since, ncol = R.get("since"), 3
    nrow = -(-len(codes) // ncol)
    for i, c in enumerate(codes):
        r, k = divmod(i, ncol)
        ax = F.axes(
            x0=k / ncol + 0.035 * (k > 0), y0=(nrow - 1 - r) / nrow, w=1 / ncol - 0.035, h=1 / nrow - 0.14, bottom=0.45
        )
        sd, obs, fc = R["sd"][c], arr(B["obs"]["ranges"][c][-60:]), arr(R["series"].get(c) or [])
        band = (arr(each[c]["p10"]), arr(each[c]["p90"])) if c in each else None
        between = (days(since["valid"]), arr(since["series"][c])) if since else None
        m = recent(ax, sd, (xo, obs), (xf, fc), band, between)
        ax.set_ylim(-m, m)
        ax.set_title(
            f"{R['names'][c]} · peak {peak(c) * np.sign(fc[np.argmax(np.abs(fc))]) if fc.size else 0:+.1f}σ".replace(
                "-", "−"
            ),
            loc="left",
            fontsize=11,
            fontweight="semibold",
            color=INK,
            pad=4,
        )
        if k == 0:
            ax.set_ylabel("Hadley")
    F.save(out / "ranges.webp")
    return True


def ranges_share(D: dict, out: Path) -> bool:
    """The share of the members beyond one and two standard deviations over each range, day by day, above normal upward
    and below it downward, against how often ERA5 is there at this time of year; pale where it could be chance."""
    R = (D.get("budget") or {}).get("ranges_fc") or {}
    M = R.get("members")
    if not M:
        return False
    x = np.floor(mdates.date2num(days(R["valid"][: M["days"]])))  # each bar on its day
    H = [
        band_key("members above +1σ", SHARE["up"][0]),
        band_key("above +2σ", SHARE["up"][1]),
        band_key("below −1σ", SHARE["down"][0]),
        band_key("below −2σ", SHARE["down"][1]),
        line_key("usual share beyond ±1σ", INK, 1.6, (0, (4, 2))),
        band_key("pale: may be chance", MUTED, PALE),
    ]
    F = Fig(f"How many members have a strong mountain torque · {run_name(D)}, {M['n']} members", WIDTH, 7.0, H)
    ncol, nrow = 3, -(-len(M["ranges"]) // 3)
    top = max(max(m[k]) for m in M["ranges"].values() for k in ("up1", "down1"))
    top = min(100, 10 * np.ceil((top + 4) / 10))
    for i, (c, m) in enumerate(M["ranges"].items()):
        r, k = divmod(i, ncol)
        ax = F.axes(
            x0=k / ncol + 0.035 * (k > 0), y0=(nrow - 1 - r) / nrow, w=1 / ncol - 0.035, h=1 / nrow - 0.14, bottom=0.45
        )
        for way, sign in ((1, "up"), (-1, "down")):
            alpha = np.where(m[f"{sign}_differs"], 1.0, PALE)
            for level, colour in zip((1, 2), SHARE[sign]):
                y = way * arr(m[f"{sign}{level}"])
                ax.bar(x, y, width=0.78, color=[(*to_rgb(colour), a) for a in alpha], lw=0, zorder=2 + level)
            usual = way * arr(m[f"{sign}1_usual"])
            ax.plot(x, usual, color=INK, lw=1.6, ls=(0, (4, 2)), zorder=6)
        zero(ax)
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
        ax.set_ylim(-top, top)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}%"))
        ax.set_title(R["names"][c], loc="left", fontsize=11, fontweight="semibold", color=INK, pad=4)
        if k == 0:
            ax.set_ylabel("below    above")
    F.save(out / "ranges_share.webp")
    return True


def runs(D: dict, out: Path, reg: str) -> bool:
    R = (D.get("runs") or {}).get("runs")
    B = D.get("budget") or {}
    if not R or not B.get("obs"):
        return False
    key, n = RUN_KEY[reg], len(R)
    H = [
        line_key("ERA5", INK),
        line_key(f"newest run, {R[-1]['init'].replace('T', ' ')}", IFS, 3.2),
        line_key(f"earlier runs, from {R[0]['init'].replace('T', ' ')}", "#9fb4c6", 1.8),
    ]
    F = Fig(
        f"{REGION[reg]} atmospheric angular momentum against normal: the last {n} {D['runs']['model']} runs",
        WIDTH,
        5.8,
        H,
    )
    ax = F.axes()
    t0 = days([R[0]["valid"][0]])[0] - np.timedelta64(21, "D")
    x, obs = days([f"{d}T12:00" for d in B["obs"]["dates"]]), arr(B["obs"][reg]["aam"])
    pale, dark = np.array(to_rgb("#cfdae4")), np.array(to_rgb(IFS))
    series = [obs[x >= t0]]
    for i, r in enumerate(R[:-1]):
        ax.plot(days(r["valid"]), arr(r[key]), color=pale + (dark - pale) * 0.75 * i / max(1, n - 2), lw=1.8)
        series.append(arr(r[key]))
    ax.plot(x, obs, color=INK, lw=LW)
    ax.plot(days(R[-1]["valid"]), arr(R[-1][key]), color=IFS, lw=3.2)
    series.append(arr(R[-1][key]))
    v = np.concatenate(series)
    v = v[np.isfinite(v)]
    ax.set_ylim(v.min() - 0.08 * np.ptp(v), v.max() + 0.08 * np.ptp(v))
    zero(ax)
    ax.set_xlim(t0, days([R[-1]["valid"][-1]])[0])
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 8, 15, 22)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_ylabel(f"against normal, {UNIT}")
    F.save(out / f"runs_{reg}.webp")
    return True


def torque_skill(D: dict, out: Path, view: str, reg: str) -> bool:
    Q = D.get("torque_skill") or {}
    R = Q.get(reg)
    if not R or not Q.get("first"):
        return False
    path = out / f"tqskill_{view}_{reg}.webp"
    if view == "last":
        Z = Q.get("last") or {}
        G = Z.get(reg)
        if not G:
            return False
        H = [line_key("mountain, ERA5", MTN), line_key("mountain, IFS-ENS", MTN, 2.0, "--")]
        H += [line_key("friction, ERA5", FRIC), line_key("friction, IFS-ENS", FRIC, 2.0, "--")]
        F = Fig(
            f"{REGION[reg]}: day length added by the torques since the IFS-ENS run of {dmy(Z['init'], True)} 00 UTC",
            WIDTH,
            5.6,
            H,
        )
        ax = F.axes()
        x = days(Z["end"])
        for key, colour, ls, lw in (
            ("obs_mtn", MTN, "-", LW),
            ("fc_mtn", MTN, "--", 2.0),
            ("obs_fric", FRIC, "-", LW),
            ("fc_fric", FRIC, "--", 2.0),
        ):
            ax.plot(x, arr(G[key]), color=colour, ls=ls, lw=lw)
        zero(ax)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        ax.set_ylabel("day length added, µs")
        F.save(path)
        return True
    sets = (("both", "mountain + friction", INK, LW), ("mtn", "mountain", MTN, 2.0), ("fric", "friction", FRIC, 2.0))
    v, lo, hi = ("ss", "lo", "hi") if view == "skill" else ("rms", "rms_lo", "rms_hi")
    leads, drawn, H = arr(Q["leads"]), [], []
    for key, name, colour, lw in sets:
        S = R[key]
        keep = np.array(S["significant"], dtype=bool) if view == "skill" else np.isfinite(arr(S[v]))
        if keep.any():
            drawn.append((np.where(keep, arr(S[v]), np.nan), arr(S[lo]), arr(S[hi]), colour, lw))
            H.append(line_key(name, colour, lw, marker="o"))
    if not drawn:
        return False
    what = "skill against the normal" if view == "skill" else "error"
    F = Fig(
        f"{REGION[reg]}: IFS-ENS torque forecasts against ERA5, {what} · runs {dmy(Q['first'], True)} to {dmy(Q['last_init'], True)}",
        WIDTH,
        5.6,
        H,
    )
    ax = F.axes()
    for y, a, b, colour, lw in drawn:
        whiskers(ax, leads, y, a, b, colour, lw=lw)
    ax.set_xticks(leads)
    ax.set_xlabel("days summed from the start")
    if view == "skill":
        ax.set_ylim(min(0, ax.get_ylim()[0]), 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylabel("skill against the normal")
    else:
        ax.set_ylim(0, None)
        ax.set_ylabel("rms error, µs of day length")
    F.save(path)
    return True


# ── where the momentum is ───────────────────────────────────────────────────────────────────────────────────────────
def zonal(D: dict, out: Path) -> bool:
    Z = D.get("zonal")
    if not Z:
        return False
    lat = arr(Z["lat"])
    to, tf = days(Z["obs_t"]), days(Z["fc_t"])
    obs, fc = np.array([arr(c) for c in Z["obs"]]).T, np.array([arr(c) for c in Z["fc"]]).T
    both = np.abs(np.concatenate([obs.ravel(), fc.ravel()]))
    lim = max(1.0, np.nanpercentile(both, 99))
    cmap = LinearSegmentedColormap.from_list("aam", ["#1f5c99", "#7ea6cf", "#f3f1ec", "#e3a074", "#9c3d10"])
    F = Fig(
        f"Atmospheric angular momentum against normal by latitude · ERA5, then {run_name(D)}", WIDTH, 6.4, right=1.25
    )
    ax = F.axes()
    ax.grid(visible=False)
    for t, z in ((to, obs), (tf, fc)):
        mesh = ax.pcolormesh(t, lat, z, cmap=cmap, vmin=-lim, vmax=lim, shading="nearest", rasterized=True)
    ax.axhline(0, color=INK, lw=0.8, alpha=0.5)
    forecast_mark(ax, tf[0])
    ax.set_xlim(to[0], tf[-1])
    ax.set_ylim(lat.min(), lat.max())
    ax.yaxis.set_major_locator(MultipleLocator(15))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0°" if v == 0 else f"{abs(v):g}°{'N' if v > 0 else 'S'}"))
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    box = ax.get_position()
    cax = F.fig.add_axes([box.x1 + 0.012, box.y0, 0.013, box.height])
    bar = F.fig.colorbar(mesh, cax=cax)
    bar.set_label("10²³ kg m² s⁻¹ in each 1.5° band")
    bar.outline.set_visible(False)
    F.save(out / "zonal.webp")
    return True


# ── every figure of the page ────────────────────────────────────────────────────────────────────────────────────────
def figures() -> list:
    """(file stem, function, its arguments after the data and the folder), one per view of the page."""
    jobs = [
        ("aam_year", aam, ("year",)),
        ("aam_weeks", aam, ("weeks",)),
        ("check_lags", check_lags, ()),
        ("check_years", check_years, ()),
    ]
    jobs += [(f"lod_{v}_{s}", lod, (v, s)) for v, s in itertools.product(("lod", "dev"), ("3m", "1y", "2y"))]
    jobs.append(("lod_lod_all", lod, ("lod", "all")))
    for n in (1, 5, 10, 30):
        jobs += [(f"check_changes_{n}", check_changes, (n,)), (f"check_scatter_{n}", check_scatter, (n,))]
    jobs += [("water_lags", water_lags, ()), ("water_year", water_year, ())]
    jobs += [("enso_events", enso_events, ()), ("enso_link", enso_link, ()), ("enso_lags", enso_lags, ())]
    jobs += [
        ("meter", meter, ()),
        ("ranges", ranges, ()),
        ("ranges_share", ranges_share, ()),
        ("drag", drag, ()),
        ("skill", skill, ()),
        ("zonal", zonal, ()),
    ]
    for reg in REGION:
        jobs += [(f"budget_{reg}_{n}", budget, (reg, n)) for n in (1, 5)]
        jobs.append((f"runs_{reg}", runs, (reg,)))
        jobs += [(f"tqskill_{v}_{reg}", torque_skill, (v, reg)) for v in ("skill", "errors", "last")]
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="aam_page.json")
    ap.add_argument("--out", required=True, help="the folder of the figures")
    ap.add_argument("--only", help="draw the figures whose name starts with this")
    a = ap.parse_args()
    D = json.loads(Path(a.data).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    house.apply()
    drawn = failed = 0
    for stem, fn, args in figures():
        if a.only and not stem.startswith(a.only):
            continue
        try:
            made = fn(D, out, *args)
        except Exception as e:  # one figure's failure leaves the others
            print(f"::warning::aam_stills {stem}: {type(e).__name__}: {e}")
            failed += 1
            continue
        finally:
            plt.close("all")
        if made:
            drawn += 1
        else:
            (out / f"{stem}.webp").unlink(missing_ok=True)
    print(f"{drawn} figures in {out}" + (f", {failed} failed" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
