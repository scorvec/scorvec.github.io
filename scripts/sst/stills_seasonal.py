"""The seasonal page's time-series and city charts, and the stratosphere page's SEAS5 charts, as still figures drawn
from the pages' published JSON.

    python scripts/sst/stills_seasonal.py                 # every set whose inputs changed
    python scripts/sst/stills_seasonal.py --only seas5    # one set: seas5, tele, strat, c3s, cansips, cities
    python scripts/sst/stills_seasonal.py --force --out /tmp/charts

Nothing is downloaded: each set reads files under assets/sst/data and writes WebP figures to assets/sst/charts, with
assets/sst/data/seasonal_charts.json naming them for the page (a logical id -> file, and one version per set, the
hash of the set's inputs and of this script, so an unchanged set is left alone).

  seas5    ENSO and ocean indices of ECMWF SEAS5: this issue's members, fan and mean against the last three issues,
           the hindcast spread and the observed index; monthly and 3-month running mean       (seas5_outlook.json)
  tele     SEAS5 teleconnection indices: calibrated to observations, and the raw members      (seas5_tele.json)
  strat    SEAS5 on the stratosphere page: vortex wind, QBO, annular mode and 100 hPa wave indices, and the
           polar-cap height anomalies                                     (seas5_tele.json, seas5_outlook.json)
  c3s      every C3S system on one axis (ocean indices) and the population-weighted
           temperature fans, monthly and daily                        (c3s_indices.json, c3s_popt[_daily].json)
  cansips  the twelve-month CanSIPS Nino-3.4 plume      (cansips_dd.json, enso_forecast.json, nino_history.json)
  cities   one sheet a city: threshold days, runs of extreme days, wind days and snowfall
                                                    (seas5_extremes.json, seas5_runs.json, seas5_wind.json,
                                                     seas5_snow.json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house

ROOT = Path(os.environ.get("SST_SITE_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "assets" / "sst" / "data"
MANIFEST = DATA / "seasonal_charts.json"

WIDTH, DPI = 11.5, 160  # every figure: 1840 px wide
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
HISTORY = 4  # observed months drawn before the first forecast month
SEAS5 = house.MODEL["ifs"]
CANSIPS = house.MODEL["geps"]
OBS, NORMAL, ZERO = house.ROLE["observed"], house.ROLE["normal"], house.ROLE["zero"]
CLIM = "#e6e4de"  # the hindcast's spread, behind everything
C3S_REF = house.COOL
SYSTEM = {"mmm": house.ACCENT, "eccc_5": "#e377c2"}  # beside the colours the C3S tables carry


# ── numbers ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def arr(v, n: int | None = None) -> np.ndarray:
    """A JSON list as floats (null -> NaN), padded or cut to ``n`` values when given."""
    a = np.array([np.nan if x is None else x for x in (v or [])], float)
    if n is None or a.size == n:
        return a
    return np.concatenate([a, np.full(max(0, n - a.size), np.nan)])[:n]


def mnum(ym: str) -> int:
    """'2026-12' -> months since year 0 (one unit a month on every monthly axis)."""
    return int(ym[:4]) * 12 + int(ym[5:7]) - 1


def mname(n: int, year: bool = True) -> str:
    return MON[n % 12] + (f" {n // 12}" if year else "")


def issue_name(ym: str) -> str:
    """'202612' or '2026-12' -> 'Dec 2026'."""
    ym = ym.replace("-", "")
    return f"{MON[int(ym[4:6]) - 1]} {ym[:4]}"


def rows(members, n: int) -> np.ndarray:
    """Members as [member, lead], whichever way the file holds them."""
    a = np.array([[np.nan if x is None else x for x in r] for r in members], float)
    return a.T if a.shape[0] == n and a.shape[1] != n else a


def quant(a: np.ndarray, ps=(10, 25, 75, 90)) -> dict:
    """Per-lead percentiles and mean of [member, lead], NaNs left out."""
    out = {f"p{p}": np.nanpercentile(a, p, axis=0) for p in ps}
    out["mean"] = np.nanmean(a, axis=0)
    return out


def signed(v: float, d: int = 2) -> str:
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{d}f}"


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def num(s: str) -> str:
    """A threshold key as text: a true minus sign, no trailing '.0'."""
    f = float(s)
    return ("−" if f < 0 else "") + (f"{abs(f):g}")


# ── the sheet: title, note, legend and panels, laid out from their measured sizes ───────────────────────────────────
class Sheet:
    """A figure WIDTH wide whose head (title, one note line, legend) is measured before the panels are placed, so the
    head never touches them and the figure is exactly as tall as its parts."""

    def __init__(
        self, title: str, note: str = "", handles=(), body: float = 4.5, left: float = 0.72, right: float = 0.9
    ):
        self.fig = fig = plt.figure(figsize=(WIDTH, 6))
        self.u = u = fig.get_size_inches()[0] / WIDTH  # a nominal inch on this figure (the house type scale)
        self.fw, self.left, self.right, self.body = fig.get_size_inches()[0], left * u, right * u, body * u
        pad, gap = 0.14 * u, 0.1 * u
        parts = []  # (artist, height in inches), top first
        t = fig.text(0, 0, title, fontsize=14, fontweight="semibold", ha="left", va="top")
        parts.append(t)
        if note:
            parts.append(
                fig.text(
                    0, 0, self._wrap(note, 9.6), fontsize=9.6, color=house.INK2, ha="left", va="top", linespacing=1.35
                )
            )
        if handles:
            parts.append(self._legend(list(handles)))
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        hs = [p.get_window_extent(r).height / fig.dpi for p in parts]
        self.head = pad + sum(hs) + gap * len(hs)
        self.fh = self.head + self.body
        fig.set_size_inches(self.fw, self.fh)
        y = self.fh - pad
        for p, h in zip(parts, hs, strict=True):
            if isinstance(p, matplotlib.legend.Legend):
                p.set_bbox_to_anchor((self.left / self.fw, y / self.fh), transform=fig.transFigure)
            else:
                p.set_position((self.left / self.fw, y / self.fh))
            y -= h + gap

    def _wrap(self, text: str, size: float) -> str:
        """Break a note at the width of the panels (measured, not counted)."""
        fig, room = self.fig, (self.fw - self.left - self.right) * self.fig.dpi
        probe = fig.text(0, 0, "", fontsize=size)
        r = fig.canvas.get_renderer()
        lines, cur = [], ""
        for w in text.split():
            probe.set_text((cur + " " + w).strip())
            if cur and probe.get_window_extent(r).width > room:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        probe.remove()
        return "\n".join([*lines, cur])

    def _legend(self, handles):
        fig, room = self.fig, (self.fw - self.left - self.right) * self.fig.dpi
        for ncol in range(len(handles), 0, -1):
            leg = fig.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(0, 1),
                ncol=ncol,
                frameon=False,
                borderaxespad=0,
                borderpad=0,
                handlelength=2.3,
                columnspacing=1.7,
                handletextpad=0.6,
                labelspacing=0.45,
                fontsize=9.8,
                labelcolor=house.INK2,
            )
            fig.canvas.draw()
            if leg.get_window_extent(fig.canvas.get_renderer()).width <= room or ncol == 1:
                return leg
            leg.remove()
        return None

    def axes(
        self, x0: float = 0.0, y0: float = 0.0, w: float = 1.0, h: float = 1.0, bottom: float = 0.5, top: float = 0.0
    ):
        """A panel over the given fractions of the body (x0, y0 from its lower left), with room below for its ticks
        and, for panels that carry titles, ``top`` inches above the upper row."""
        u, bw = self.u, self.fw - self.left - self.right
        bh = self.body - (bottom + top) * u
        ax = self.fig.add_axes(
            [(self.left + x0 * bw) / self.fw, (bottom * u + y0 * bh) / self.fh, w * bw / self.fw, h * bh / self.fh]
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=house.GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
        return ax

    def save(self, path: Path) -> None:
        self.fig.savefig(path, dpi=DPI, pil_kwargs={"quality": 82, "method": 6})
        plt.close(self.fig)


def month_axis(ax, n0: int, n1: int) -> None:
    """Months n0..n1, one tick each; the year under the first month and under every January."""
    ax.set_xlim(n0 - 0.5, n1 + 0.5)
    ticks = list(range(n0, n1 + 1))
    ax.set_xticks(ticks)
    ax.set_xticklabels([MON[n % 12] + (f"\n{n // 12}" if n == n0 or n % 12 == 0 else "") for n in ticks])
    ax.tick_params(axis="x", length=0, pad=6)
    for n in ticks[1:]:
        if n % 12 == 0:
            ax.axvline(n - 0.5, color=house.EDGE, lw=0.8, zorder=0.5)


def fit(ax, series, zero: bool = True, pad: float = 0.08, floor: float | None = None) -> None:
    """The y range of what is drawn (the hindcast's band never sets it), padded; zero kept in view for an anomaly."""
    v = np.concatenate([np.ravel(np.asarray(s, float)) for s in series if s is not None and np.size(s)])
    v = v[np.isfinite(v)]
    if not v.size:
        return
    lo, hi = float(v.min()), float(v.max())
    if zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = (hi - lo) or abs(hi) or 1.0
    ax.set_ylim(lo - pad * span if floor is None else floor, hi + pad * span)


def end_label(ax, x: float, y: float, text: str, colour: str) -> None:
    t = ax.annotate(
        text,
        (x, y),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=10.5,
        fontweight="semibold",
        color=colour,
        annotation_clip=False,
        zorder=9,
    )
    house.halo(t, width=3.6)


def spread(ys: list[float], gap: float) -> list[float]:
    """Positions no closer than ``gap``, each as near its own as that allows (labels at the ends of bunched lines)."""
    order = np.argsort(ys)
    p = np.array(ys, float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(p)):
            d = gap - (p[i] - p[i - 1])
            if d > 1e-9:
                p[i - 1] -= d / 2
                p[i] += d / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(p)
    out[order] = p
    return list(out)


def fan(ax, x, q: dict, colour: str, keys=(("p10", "p90", 0.16), ("p25", "p75", 0.30))) -> None:
    for lo, hi, alpha in keys:
        ax.fill_between(x, q[lo], q[hi], color=colour, alpha=alpha, lw=0, zorder=2)


def fan_handles(colour: str, names=("members 10–90%", "members 25–75%"), alphas=(0.16, 0.30 + 0.16)) -> list:
    return [Patch(facecolor=colour, alpha=a, lw=0, label=n) for n, a in zip(names, alphas, strict=True)]


def line_handle(label: str, colour: str, lw: float = 2.6, ls="-", marker=None, **kw) -> Line2D:
    return Line2D([], [], color=colour, lw=lw, ls=ls, marker=marker, label=label, **kw)


def mean_line(ax, x, y, colour: str, lw: float = 2.8, **kw):
    return ax.plot(
        x, y, color=colour, lw=lw, marker="o", ms=6.5, mec="white", mew=1.0, zorder=6, solid_capstyle="round", **kw
    )


def observed(ax, months: list[str], y: np.ndarray, cut: str | None) -> tuple[list, list]:
    """The record's months solid; the site's own estimate after ``cut`` dashed with open markers, joined to it. Returns
    the legend handles and the values drawn."""
    x = np.array([mnum(m) for m in months])
    rec = np.array([not (cut and m > cut) for m in months])
    hs = []
    if rec.any():
        ax.plot(x[rec], y[rec], color=OBS, lw=2.4, marker="o", ms=4.5, zorder=7)
        hs.append(line_handle("observed", OBS, 2.4, marker="o", ms=4.5))
    if (~rec).any():
        i0 = max(0, int(np.argmax(~rec)) - 1) if rec.any() else 0
        ax.plot(x[i0:], y[i0:], color=OBS, lw=1.8, ls=(0, (4, 2.5)), zorder=7)
        ax.plot(x[~rec], y[~rec], ls="none", marker="o", ms=5.5, mfc="white", mec=OBS, mew=1.5, zorder=7.1)
        hs.append(
            line_handle(
                "our OISST v2.1 estimate (provisional)",
                OBS,
                1.8,
                ls=(0, (4, 2.5)),
                marker="o",
                ms=5.5,
                mfc="white",
                mec=OBS,
            )
        )
    return hs, list(y)


def window(valid: list[str], obs_months: list[str]) -> list[int]:
    """The observed months to draw: the last HISTORY before the forecast's first, and never one inside it."""
    f0 = mnum(valid[0])
    return [i for i, m in enumerate(obs_months) if f0 - HISTORY <= mnum(m)]


# ── SEAS5 ENSO and ocean indices ─────────────────────────────────────────────────────────────────────────────────────
PREV_STYLE = [((0, (1, 1.6)), 0.55), ((0, (4, 2.2)), 0.7), ((0, (7, 2, 1.5, 2)), 0.85)]  # oldest first
OBS_KEY = {"nino12": "nino12", "nino3": "nino3", "nino34": "nino34", "nino4": "nino4", "rnino34": "roni"}


def _trail3(lead: list[float], a: np.ndarray) -> np.ndarray:
    """The 3-month running mean ending on each month, bridged with the observed months before the first."""
    full = np.concatenate([np.array(lead, float), a])
    out = np.full(full.shape, np.nan)
    for i in range(2, len(full)):
        out[i] = full[i - 2 : i + 1].mean()
    return out[len(lead) :]


def seas5(out: Path) -> dict:
    J = json.loads((DATA / "seas5_outlook.json").read_text())
    files, meta = {}, {m["key"]: m for m in J["index_meta"]}
    O = J.get("observed") or {}
    prev = sorted(i for i in J["issues"] if i != J["issue"])[-3:]
    for key in [*J["enso_keys"], *J["other_keys"]]:
        if key not in J["indices"][J["issue"]]:
            continue
        ok = OBS_KEY.get(key)
        obs = (O["months"], arr(O[ok])) if ok and O.get(ok) and O.get("months") else None
        for sm in (0, 1):

            def series(entry, key=key, sm=sm, obs=obs):
                e, valid = entry.get(key), entry["valid"]
                if not e:
                    return None
                lead = []
                if sm and obs:
                    tail = [(m, v) for m, v in zip(obs[0], obs[1], strict=True) if m < valid[0] and np.isfinite(v)][-2:]
                    if tail and mnum(tail[-1][0]) + 1 == mnum(valid[0]):
                        lead = [v for _, v in tail]
                f = (lambda v: _trail3(lead, np.asarray(v, float))) if sm else (lambda v: np.asarray(v, float))
                x = np.array([mnum(v) for v in valid])
                mem = np.array([f(r) for r in rows(e["members"], len(valid))]) if e.get("members") else None
                if sm and mem is not None:  # the fan of the 3-month means is the members' own, smoothed first
                    q = quant(mem)
                else:
                    q = {k: f(arr(e[k])) for k in ("mean", "p10", "p25", "p75", "p90")}
                return {"x": x, "q": q, "members": mem, "sd": arr(e.get("clim_sd")), "valid": valid}

            cur = series(J["indices"][J["issue"]])
            m = meta.get(key, {"label": key, "units": "", "note": ""})
            name, units = m["label"], m["units"]
            handles = [Patch(facecolor=CLIM, lw=0, label="hindcast ±1σ")]
            past = [(i, series(J["indices"][i])) for i in prev]
            past = [(i, s) for i, s in past if s]
            styles = PREV_STYLE[-len(past) :] if past else []
            handles += [
                line_handle(f"{issue_name(i)} issue", SEAS5, 1.9, ls=ls, alpha=a)
                for (i, _), (ls, a) in zip(past, styles, strict=True)
            ]
            handles += fan_handles(SEAS5)
            n_mem = 0 if cur["members"] is None else len(cur["members"])
            if n_mem:
                handles.append(line_handle(f"members ({n_mem})", SEAS5, 0.8, alpha=0.45))
            handles.append(
                line_handle(f"{issue_name(J['issue'])} issue, mean", SEAS5, 2.8, marker="o", ms=6.5, mec="white")
            )
            title = (
                f"{name}{'' if key in ('pdo', 'amo', 'iod', 'tni') else ' anomaly'}, ECMWF SEAS5 {issue_name(J['issue'])} issue"
                + (" · 3-month running mean" if sm else "")
            )
            # the observed lead-in is drawn before the sheet is laid out only to learn its legend entries
            oi = window(cur["valid"], obs[0]) if obs else []
            rel = key == "rnino34"
            cut = O.get("provisional_after" if rel else "regional_provisional_after")
            if oi:
                om = [obs[0][i] for i in oi]
                has_est = any(cut and mm > cut for mm in om)
                handles.append(
                    line_handle(
                        "observed (CPC RONI, 3-month)" if rel else "observed (ERSSTv6)", OBS, 2.4, marker="o", ms=4.5
                    )
                )
                if has_est:
                    handles.append(
                        line_handle(
                            "our OISST v2.1 estimate (provisional)",
                            OBS,
                            1.8,
                            ls=(0, (4, 2.5)),
                            marker="o",
                            ms=5.5,
                            mfc="white",
                            mec=OBS,
                        )
                    )
            sh = Sheet(title, m.get("note", ""), handles)
            ax = sh.axes()
            x, q = cur["x"], cur["q"]
            ax.fill_between(x, -cur["sd"], cur["sd"], color=CLIM, lw=0, zorder=1)
            ax.axhline(0, color=ZERO, lw=1.3, zorder=1.5)
            drawn = [q["p10"], q["p90"], q["mean"]]
            for (_, s), (ls, a) in zip(past, styles, strict=True):
                ax.plot(s["x"], s["q"]["mean"], color=SEAS5, lw=1.9, ls=ls, alpha=a, zorder=4)
                drawn.append(s["q"]["mean"][s["x"] >= x[0] - HISTORY])
            fan(ax, x, q, SEAS5)
            if n_mem:
                ax.plot(x, cur["members"].T, color=SEAS5, lw=0.6, alpha=0.3, zorder=3)
                drawn += [np.nanpercentile(cur["members"], 1, axis=0), np.nanpercentile(cur["members"], 99, axis=0)]
            mean_line(ax, x, q["mean"], SEAS5)
            n0 = int(x[0])
            if oi:
                om, oy = [obs[0][i] for i in oi], obs[1][oi]
                observed(ax, om, oy, cut)
                drawn.append(oy)
                n0 = min(n0, mnum(om[0]))
                last = np.flatnonzero(np.isfinite(oy))
                if last.size:
                    end_label(ax, mnum(om[last[-1]]), oy[last[-1]], signed(oy[last[-1]]), OBS)
            last = np.flatnonzero(np.isfinite(q["mean"]))
            end_label(ax, x[last[-1]], q["mean"][last[-1]], signed(q["mean"][last[-1]]), SEAS5)
            month_axis(ax, n0, int(x[-1]))
            fit(ax, drawn)
            ax.set_ylabel(units)
            f = f"s5idx_{key}_{'s' if sm else 'm'}.webp"
            sh.save(out / f)
            files[f"s5idx/{key}/{sm}"] = f
    return files


# ── SEAS5 teleconnection indices ─────────────────────────────────────────────────────────────────────────────────────
def has_cal(e: dict) -> bool:
    return any(
        c and c.get("mu") is not None and c.get("s") is not None and not c.get("no_skill") for c in e.get("cal") or []
    )


def index_sheet(e: dict, pe: dict | None, issue: str, previous: str | None, key: str, cal: bool, path: Path) -> None:
    """One member index of an issue: the hindcast's spread, last issue's mean, the fan, the members (or the fit to
    observations) and the observed months. An index in its own units is drawn about the hindcast mean."""
    absolute, wind = bool(e.get("absolute")), key.startswith(("u60", "qbo"))
    both = has_cal(e) and not absolute  # the index has a calibrated sheet too: this one says which it is
    x = np.array([mnum(v) for v in e["valid"]])
    base = arr(e["clim_mean"], len(x)) if absolute else np.zeros(len(x))
    handles = [Patch(facecolor=CLIM, lw=0, label="hindcast mean ±1σ" if absolute else "hindcast ±1σ")]
    if absolute:
        handles.append(line_handle("hindcast mean", NORMAL, 1.6, ls=(0, (4, 2.2))))
    if pe:
        handles.append(
            line_handle(
                f"{issue_name(previous)} issue mean" + (" (raw)" if both else ""),
                SEAS5,
                1.9,
                ls=(0, (4, 2.2)),
                alpha=0.7,
            )
        )
    if cal:
        mu = np.array(
            [
                c["mu"] if c and c.get("mu") is not None and (c.get("q") or not c.get("no_skill")) else m
                for c, m in zip(e["cal"], e["mean"], strict=True)
            ],
            float,
        )
        sd = arr([c.get("s") if c else None for c in e["cal"]])

        def qk(z, k):
            return np.array(
                [c["q"][k] if c and c.get("q") else m + z * s for c, m, s in zip(e["cal"], mu, sd, strict=True)],
                float,
            )

        q = {"p10": qk(-1.2816, 0), "p25": qk(-0.6745, 1), "p75": qk(0.6745, 2), "p90": qk(1.2816, 3), "mean": mu}
        handles += fan_handles(SEAS5, ("calibrated 10–90%", "calibrated 25–75%"))
        handles.append(
            line_handle(
                f"{issue_name(issue)} issue, calibrated to observations", SEAS5, 2.8, marker="o", ms=6.5, mec="white"
            )
        )
        handles.append(line_handle("raw model mean", SEAS5, 1.5, ls=(0, (1, 1.6))))
    else:
        q = {k: arr(e[k]) for k in ("mean", "p10", "p25", "p75", "p90")}
        handles += fan_handles(SEAS5)
        if e.get("members"):
            handles.append(line_handle(f"members ({len(e['members'])})", SEAS5, 0.8, alpha=0.45))
        handles.append(line_handle(f"{issue_name(issue)} issue, mean", SEAS5, 2.8, marker="o", ms=6.5, mec="white"))
    ot, ct = e.get("obs_tail") or [], e.get("cpc_tail") or []
    f0 = mnum(e["valid"][0])
    ot = [r for r in ot if mnum(r[0]) >= f0 - HISTORY and r[1] is not None]
    ct = [r for r in ct if mnum(r[0]) >= f0 - HISTORY and r[1] is not None] if e.get("obs_source") != "CPC" else []
    if ot:
        lab = (
            ("observed (CPC index)" if cal else "observed (CPC index, its own scale)")
            if e.get("obs_source") == "CPC"
            else "observed (ERA5, same projection)"
        )
        handles.append(line_handle(lab, OBS, 2.4, marker="o", ms=4.5))
    if ct:
        handles.append(
            Line2D(
                [],
                [],
                ls="none",
                marker="x",
                ms=7,
                mew=1.8,
                color="#8b1a1a",
                label="published index (CPC), its own scale",
            )
        )
    sh = Sheet(
        f"{e['label']}, ECMWF SEAS5 {issue_name(issue)} issue"
        + (" · calibrated to observations" if cal else " · raw members" if both else ""),
        "",
        handles,
    )
    ax = sh.axes()
    sdc = arr(e.get("clim_sd"), len(x))
    ax.fill_between(x, base - sdc, base + sdc, color=CLIM, lw=0, zorder=1)
    drawn = [q["p10"], q["p90"], q["mean"]]
    if absolute:
        ax.plot(x, base, color=NORMAL, lw=1.6, ls=(0, (4, 2.2)), zorder=1.6)
        drawn.append(base)
    if wind or not absolute:
        ax.axhline(0, color=ZERO, lw=1.3, zorder=1.5)
    n0 = f0
    if pe:
        px, py = np.array([mnum(v) for v in pe["valid"]]), arr(pe["mean"])
        ax.plot(px, py, color=SEAS5, lw=1.9, ls=(0, (4, 2.2)), alpha=0.7, zorder=4)
        drawn.append(py[px >= f0 - HISTORY])
        n0 = max(f0 - HISTORY, min(n0, int(px[0])))
    fan(ax, x, q, SEAS5)
    if cal:
        ax.plot(x, arr(e["mean"]), color=SEAS5, lw=1.5, ls=(0, (1, 1.6)), zorder=5)
        drawn.append(arr(e["mean"]))
    elif e.get("members"):
        mem = rows(e["members"], len(x))
        ax.plot(x, mem.T, color=SEAS5, lw=0.6, alpha=0.3, zorder=3)
        drawn += [np.nanpercentile(mem, 1, axis=0), np.nanpercentile(mem, 99, axis=0)]
    mean_line(ax, x, q["mean"], SEAS5)
    last = q["mean"][-1]
    digits = 0 if e.get("units") == "m" else 1 if absolute else 2
    end_label(ax, x[-1], last, signed(last, digits) if wind or not absolute else f"{last:.{digits}f}", SEAS5)
    if ot:
        ox, oy = np.array([mnum(r[0]) for r in ot]), arr([r[1] for r in ot])
        ax.plot(ox, oy, color=OBS, lw=2.4, marker="o", ms=4.5, zorder=7)
        drawn.append(oy)
        n0 = min(n0, int(ox[0]))
    if ct:
        cx, cy = np.array([mnum(r[0]) for r in ct]), arr([r[1] for r in ct])
        ax.plot(cx, cy, ls="none", marker="x", ms=7, mew=1.8, color="#8b1a1a", zorder=7)
        drawn.append(cy)
        n0 = min(n0, int(cx[0]))
    month_axis(ax, n0, int(x[-1]))
    fit(ax, drawn, zero=wind or not absolute)
    ax.set_ylabel(e.get("units", ""))
    sh.save(path)


def index_group(T: dict, keys: list[str], out: Path) -> dict:
    """The sheets of some indices of seas5_tele.json: calibrated where the hindcast fit exists, and the raw members."""
    files = {}
    for key in keys:
        e = T["indices"].get(key)
        if not e:
            continue
        pe = (T.get("previous_indices") or {}).get(key)
        for mode in ("cal", "raw") if has_cal(e) and not e.get("absolute") else ("raw",):
            f = f"s5tele_{key}_{mode}.webp"
            index_sheet(e, pe, T["issue"], T.get("previous"), key, mode == "cal", out / f)
            files[f"s5tele/{key}/{mode}"] = f
    return files


def tele(out: Path) -> dict:
    T = json.loads((DATA / "seas5_tele.json").read_text())
    return index_group(T, [k for g in ("tele", "nao") for k in T["groups"].get(g, [])], out)


def strat(out: Path) -> dict:
    """The stratosphere page's SEAS5 charts: the vortex, QBO, annular-mode and wave indices, and the polar-cap
    height anomaly of each hemisphere at 100, 50 and 10 hPa."""
    T = json.loads((DATA / "seas5_tele.json").read_text())
    files = index_group(T, T["groups"].get("strat", []), out)
    J = json.loads((DATA / "seas5_outlook.json").read_text()) if (DATA / "seas5_outlook.json").exists() else {}
    for key, e in (J.get("polar") or {}).items():
        hemi, lev = key.split("_z")
        label = f"{'Northern' if hemi == 'nh' else 'Southern'} polar cap, {lev} hPa height anomaly"
        f = f"s5polar_{key}.webp"
        index_sheet(
            {**e, "label": label},
            (J.get("polar_previous") or {}).get(key),
            J["issue"],
            J.get("previous"),
            key,
            False,
            out / f,
        )
        files[f"s5polar/{key}"] = f
    return files


# ── every C3S system ─────────────────────────────────────────────────────────────────────────────────────────────────
def sys_colour(m: dict) -> str:
    return SYSTEM.get(m["id"]) or m.get("color") or house.MUTED


def cat_axis(ax, labels: list[str]) -> None:
    """Month names ('Nov 2026') as categories: the year under the first and under every January."""
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(
        [s.split()[0] + (f"\n{s.split()[1]}" if i == 0 or s.startswith("Jan") else "") for i, s in enumerate(labels)]
    )
    ax.tick_params(axis="x", length=0, pad=6)


def c3s(out: Path) -> dict:
    files = {}
    J = json.loads((DATA / "c3s_indices.json").read_text())
    for ix in J["indices"]:
        key = ix["key"]
        got = [(m, arr(J["values"].get(m["id"], {}).get(key))) for m in J["models"]]
        got = [(m, y) for m, y in got if y.size and np.isfinite(y).any()]
        if not got:
            continue
        sh = Sheet(
            f"{ix['label']}, every C3S system · {J['issue_label']} issue",
            f"{ix.get('note', '').rstrip('. ')}. Each line is a system's ensemble mean against its own 1993–2016 hindcast.".lstrip(
                ". "
            ),
            right=2.45,
        )
        ax = sh.axes()
        ax.axhline(0, color=ZERO, lw=1.3, zorder=1.5)
        x = np.arange(len(J["months"]))
        ends = []
        for m, y in got:
            mmm = m["id"] == "mmm"
            ax.plot(
                x,
                y,
                color=sys_colour(m),
                lw=3.2 if mmm else 1.8,
                marker="o",
                ms=6 if mmm else 4,
                mec="white" if mmm else None,
                mew=0.9 if mmm else 0,
                zorder=6 if mmm else 4,
            )
            i = np.flatnonzero(np.isfinite(y))[-1]
            ends.append((x[i], y[i], m["label"], sys_colour(m), mmm))
        cat_axis(ax, J["months"])
        fit(ax, [y for _, y in got])
        ax.set_ylabel(ix.get("units", ""))
        # the systems' names at the ends of their lines, moved apart where the lines bunch
        sh.fig.canvas.draw()
        py = [ax.transData.transform((ex, ey))[1] for ex, ey, *_ in ends]
        to_data = ax.transData.inverted()
        for (ex, ey, lab, col, mmm), yy in zip(ends, spread(py, 15 * sh.fig.dpi / 72), strict=True):
            ly = to_data.transform((0, yy))[1]
            ax.annotate(
                f"{lab}  {signed(ey)}",
                (ex, ey),
                xytext=(len(x) - 0.5 + 0.12, ly),
                textcoords="data",
                va="center",
                ha="left",
                fontsize=10,
                fontweight="semibold" if mmm else "normal",
                color=col,
                annotation_clip=False,
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7, "alpha": 0.6, "shrinkA": 1, "shrinkB": 3},
            )
        f = f"c3sidx_{key}.webp"
        sh.save(out / f)
        files[f"c3sidx/{key}"] = f

    for tag, name, daily in (("c3spop", "c3s_popt.json", False), ("c3sday", "c3s_popt_daily.json", True)):
        P = json.loads((DATA / name).read_text())
        models = {m["id"]: m for m in P["models"]}
        for rk, R in (P.get("regions") or {}).items():
            unit, months, Ob = R["unit"], R["months"], R.get("observed") or {}
            om = Ob.get("months") or []
            cats = [*om, *months]
            x = np.arange(len(om), len(cats))
            for mid, V in R["values"].items():
                M = models.get(mid, {"id": mid, "label": mid})
                col = sys_colour(M)
                for kind in ("anom", "raw"):
                    q = V.get(kind)
                    centre = "p50" if daily else None
                    y = (
                        arr(q.get("p50"), len(months))
                        if daily and q
                        else arr(V.get("mean_anom" if kind == "anom" else "mean_raw"), len(months))
                    )
                    if not q or not np.isfinite(y).any():
                        continue
                    bands = (
                        (("p1", "p99", 0.10), ("p5", "p95", 0.14), ("p25", "p75", 0.26))
                        if daily
                        else (("p10", "p90", 0.16), ("p25", "p75", 0.30))
                    )
                    qa = {k: arr(q[k], len(months)) for lo, hi, _ in bands for k in (lo, hi)}
                    names = ("1–99%", "5–95%", "25–75%") if daily else ("members 10–90%", "members 25–75%")
                    alphas = np.cumsum([a for *_, a in bands])
                    handles = [
                        Patch(facecolor=col, alpha=min(0.9, a), lw=0, label=n)
                        for n, a in zip(names, alphas, strict=True)
                    ]
                    handles.append(
                        line_handle("median" if centre else "mean", col, 2.8, marker="o", ms=6.5, mec="white")
                    )
                    oy = arr(
                        Ob.get(
                            ("anom_p50" if daily else "anom_mean") if kind == "anom" else ("p50" if daily else "mean")
                        )
                    )
                    if om and oy.size:
                        handles.append(line_handle("observed (CPC)", OBS, 2.4, marker="o", ms=4.5))
                        if daily and kind == "raw":
                            handles.append(Patch(facecolor=OBS, alpha=0.12, lw=0, label="observed days 10–90%"))
                    others = [models[k] for k in R["values"] if k != "mmm" and k in models] if mid == "mmm" else []
                    handles += [line_handle(o["label"], sys_colour(o), 1.5) for o in others]
                    what = "daily" if daily else "monthly"
                    basis = "anomaly against each system's own hindcast" if kind == "anom" else "as forecast"
                    sh = Sheet(
                        f"{R['label']}: population-weighted temperature, {what} · {M['label']}, {P['issue_label']} issue",
                        (
                            "Every member's days of the month pooled: the bands are days, not monthly means; "
                            if daily
                            else "Monthly means; the bands are the spread across members; "
                        )
                        + basis
                        + ".",
                        handles,
                    )
                    ax = sh.axes()
                    if kind == "anom":
                        ax.axhline(0, color=ZERO, lw=1.3, zorder=1.5)
                    fan(ax, x, qa, col, bands)
                    drawn = [qa[bands[0][0]], qa[bands[0][1]], y]
                    for o in others:
                        ov = R["values"][o["id"]]
                        oyv = (
                            arr((ov.get(kind) or {}).get("p50"), len(months))
                            if daily
                            else arr(ov.get("mean_anom" if kind == "anom" else "mean_raw"), len(months))
                        )
                        if np.isfinite(oyv).any():
                            ax.plot(x, oyv, color=sys_colour(o), lw=1.5, alpha=0.85, zorder=4)
                            drawn.append(oyv)
                    mean_line(ax, x, y, col)
                    if om and oy.size:
                        xo = np.arange(len(om))
                        if daily and kind == "raw":
                            ax.fill_between(xo, arr(Ob["p10"]), arr(Ob["p90"]), color=OBS, alpha=0.12, lw=0, zorder=1.8)
                            drawn += [arr(Ob["p10"]), arr(Ob["p90"])]
                        ax.plot(xo, oy, color=OBS, lw=2.4, marker="o", ms=4.5, zorder=7)
                        ax.plot([xo[-1], x[0]], [oy[-1], y[0]], color=OBS, lw=1.0, ls=(0, (1, 2)), zorder=5)
                        drawn.append(oy)
                    last = np.flatnonzero(np.isfinite(y))[-1]
                    end_label(ax, x[last], y[last], signed(y[last], 1) if kind == "anom" else f"{y[last]:.1f}", col)
                    cat_axis(ax, cats)
                    fit(ax, drawn, zero=kind == "anom")
                    ax.set_ylabel(f"anomaly ({unit})" if kind == "anom" else unit)
                    f = f"{tag}_{rk}_{mid}_{kind}.webp"
                    sh.save(out / f)
                    files[f"{tag}/{rk}/{mid}/{kind}"] = f
    return files


# ── CanSIPS twelve-month plume ───────────────────────────────────────────────────────────────────────────────────────
def nino_obs(H: dict, rel: bool, valid: list[str], smooth3: bool) -> dict | None:
    """The observed lead-in: monthly Nino-3.4 re-based onto 1993-2016 (the forecast's own base), or CPC's 3-month
    RONI as published; ``shown`` is its centred 3-month mean when the forecast is drawn that way."""
    s = (H.get("series") or {}).get("roni" if rel else "nino34")
    if not s:
        return None
    months, a = H["months"], arr(s.get("anom") if isinstance(s, dict) else s)
    if not rel and isinstance(s, dict) and s.get("abs"):
        ab = arr(s["abs"])

        def clim(y0, y1):
            return {
                k: np.nanmean(
                    [v for m, v in zip(months, ab, strict=True) if y0 <= int(m[:4]) <= y1 and int(m[5:7]) == k]
                )
                for k in range(1, 13)
            }

        c91, c93 = clim(1991, 2020), clim(1993, 2016)
        a = np.array([v + c91[int(m[5:7])] - c93[int(m[5:7])] for m, v in zip(months, a, strict=True)])
    shown = a
    if smooth3 and not rel:
        shown = np.array(
            [
                np.nanmean(a[max(0, i - 1) : i + 2]) if np.isfinite(a[max(0, i - 1) : i + 2]).any() else np.nan
                for i in range(len(a))
            ]
        )
    idx = window(valid, months)
    return {
        "months": [months[i] for i in idx],
        "y": a[idx],
        "shown": shown[idx],
        "cut": H.get("provisional_after") if rel else H.get("regional_provisional_after"),
    }


def _centre3(lead: np.ndarray, a: np.ndarray) -> np.ndarray:
    full = np.concatenate([lead, a])
    out = np.array([np.nanmean(full[max(0, i - 1) : i + 2]) for i in range(len(full))])
    return out[len(lead) :]


def cansips(out: Path) -> dict:
    C = json.loads((DATA / "cansips_dd.json").read_text())
    F = json.loads((DATA / "enso_forecast.json").read_text()) if (DATA / "enso_forecast.json").exists() else None
    H = json.loads((DATA / "nino_history.json").read_text()) if (DATA / "nino_history.json").exists() else {}
    E = C["issues"][C["latest"]]
    valid, files = E["valid_months"], {}
    x = np.array([mnum(v) for v in valid])
    for idx in ("n34", "roni"):
        rel = idx == "roni"
        mem = np.array(
            [[np.nan if v is None else v for v in r] for r in (E["rnino"] if rel else E["n34"])], float
        ).T  # [member, lead]
        for sm in (0, 1):
            ob = nino_obs(H, rel, valid, bool(sm)) if H else None
            ob = ob if ob and len(ob["months"]) else None
            lead = ob["y"][np.isfinite(ob["y"])][-2:] if ob is not None else np.array([])

            def f(a, sm=sm, lead=lead):
                return _centre3(lead, np.asarray(a, float)) if sm else np.asarray(a, float)

            q0 = quant(mem)
            q = {k: f(v) for k, v in q0.items()}
            name = "Relative Niño-3.4" if rel else "Niño-3.4"
            handles = fan_handles(CANSIPS)
            handles.append(line_handle(f"members ({mem.shape[0]})", CANSIPS, 0.8, alpha=0.5))
            handles.append(
                line_handle(
                    f"CanSIPS ensemble mean ({mem.shape[0]} members)", CANSIPS, 2.8, marker="o", ms=6.5, mec="white"
                )
            )
            ref = None
            if F and F.get("issue") == E["issue"]:
                labs = [m for m in F["models"] if "DWD" not in m]
                k = "rnino" if rel else "n34"
                cy = np.array(
                    [
                        np.nanmean([np.nanmean(arr(F["models"][m][k][L])) for m in labs])
                        for L in range(len(F["valid_months"]))
                    ]
                )
                ref = (np.array([mnum(v) for v in F["valid_months"]]), f(cy), len(labs))
                handles.append(
                    line_handle(
                        f"C3S multi-model mean ({len(labs)} systems, months 1–6)",
                        C3S_REF,
                        2.0,
                        ls=(0, (4, 2.2)),
                        marker="D",
                        ms=4.5,
                    )
                )
            if ob is not None:
                has_est = any(ob["cut"] and m > ob["cut"] for m in ob["months"])
                handles.append(
                    line_handle(
                        "observed (CPC RONI, 3-month)" if rel else "observed (ERSSTv6, on 1993–2016)",
                        OBS,
                        2.4,
                        marker="o",
                        ms=4.5,
                    )
                )
                if has_est:
                    handles.append(
                        line_handle(
                            "our OISST v2.1 estimate (provisional)",
                            OBS,
                            1.8,
                            ls=(0, (4, 2.5)),
                            marker="o",
                            ms=5.5,
                            mfc="white",
                            mec=OBS,
                        )
                    )
            sh = Sheet(
                f"{name} anomaly, CanSIPS {issue_name(E['issue'])} issue" + (" · 3-month running mean" if sm else ""),
                "Each of CanSIPS's two models against its own 1993–2016 hindcast. No other system on the page reaches months 7–12.",
                handles,
            )
            ax = sh.axes()
            ax.axvspan(x[6] - 0.5, x[-1] + 0.5, color=house.RULE, alpha=0.55, lw=0, zorder=0.4)
            ax.axhline(0, color=ZERO, lw=1.3, zorder=1.5)
            for lev in (0.5, 1.0, 1.5, 2.0):
                ax.axhline(lev, color=house.WARM, lw=0.9, ls=(0, (1, 3)), alpha=0.7, zorder=1.4)
                ax.axhline(-lev, color=house.COOL, lw=0.9, ls=(0, (1, 3)), alpha=0.7, zorder=1.4)
            fan(ax, x, q, CANSIPS)
            sm_mem = np.array([f(r) for r in mem])
            ax.plot(x, sm_mem.T, color=CANSIPS, lw=0.6, alpha=0.32, zorder=3)
            drawn = [q["p10"], q["p90"], np.nanpercentile(sm_mem, 1, axis=0), np.nanpercentile(sm_mem, 99, axis=0)]
            if ref:
                ax.plot(ref[0], ref[1], color=C3S_REF, lw=2.0, ls=(0, (4, 2.2)), marker="D", ms=4.5, zorder=5)
                drawn.append(ref[1])
            mx, my, n0 = x, q["mean"], int(x[0])
            if ob is not None:
                n0 = min(n0, mnum(ob["months"][0]))
                if mnum(ob["months"][-1]) < x[0] and np.isfinite(
                    ob["shown"][-1]
                ):  # the mean starts from the last observed month
                    ax.plot(
                        [mnum(ob["months"][-1]), x[0]],
                        [ob["shown"][-1], my[0]],
                        color=CANSIPS,
                        lw=2.8,
                        zorder=5.9,
                        solid_capstyle="round",
                    )
            mean_line(ax, mx, my, CANSIPS)
            end_label(ax, mx[-1], my[-1], signed(my[-1]), CANSIPS)
            if ob is not None:
                observed(ax, ob["months"], ob["shown"], ob["cut"])
                drawn.append(ob["shown"])
            month_axis(ax, n0, int(x[-1]))
            fit(ax, drawn)
            ax.set_ylabel("anomaly (°C)")
            ax.text(
                x[6] - 0.4,
                0.985,
                "months 7–12: CanSIPS only",
                transform=ax.get_xaxis_transform(),
                va="top",
                ha="left",
                fontsize=10,
                color=house.INK2,
            )
            fn = f"csplume_{idx}_{'s' if sm else 'm'}.webp"
            sh.save(out / fn)
            files[f"csplume/{idx}/{sm}"] = fn
    return files


# ── city sheets ──────────────────────────────────────────────────────────────────────────────────────────────────────
def box(ax, i: float, v, colour: str, width: float = 0.5) -> tuple[float, float]:
    """Members as a box (p25-p75, the median across it) with whiskers to p10 and p90. Returns (mean, p90)."""
    v = np.asarray(v, float)
    p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
    ax.plot([i, i], [p10, p90], color=colour, lw=1.3, zorder=3)
    for y in (p10, p90):
        ax.plot([i - width * 0.22, i + width * 0.22], [y, y], color=colour, lw=1.3, zorder=3)
    ax.add_patch(Rectangle((i - width / 2, p25), width, p75 - p25, facecolor="white", edgecolor="none", zorder=3.1))
    ax.add_patch(
        Rectangle((i - width / 2, p25), width, p75 - p25, facecolor=colour, alpha=0.22, edgecolor="none", zorder=3.2)
    )
    ax.add_patch(
        Rectangle((i - width / 2, p25), width, p75 - p25, facecolor="none", edgecolor=colour, lw=1.3, zorder=3.3)
    )
    ax.plot([i - width / 2, i + width / 2], [p50, p50], color=colour, lw=2.2, zorder=3.4, solid_capstyle="butt")
    return float(v.mean()), float(p90)


BOX_HANDLES = [
    Patch(facecolor=SEAS5, alpha=0.22, edgecolor=SEAS5, lw=1.0, label="members 25–75%, line = median"),
    line_handle("whiskers 10–90%", SEAS5, 1.3),
]


def pair(entry: dict | None, members: str = "m", normal: str = "n"):
    """A month's (members, normal) from its entry, or None where it has no members."""
    return (entry[members], entry.get(normal)) if entry and entry.get(members) else None


def normal_handle(label: str) -> Line2D:
    return Line2D([], [], color=NORMAL, lw=1.3, ls=(0, (4, 2.2)), marker="D", ms=6, label=label)


def month_boxes(
    ax, months: list[str], get, unit: str, floor_normal: float = 0.5, digits: int = 1, wide: bool = True
) -> bool:
    """One box a month from ``get(month) -> (members, normal) | None``; the label over each is its mean and, where
    the panel is ``wide`` enough and the normal large enough to divide by, the mean as a share of it. False when no
    month has data."""
    top, nx, ny, any_ = 1.0, [], [], False
    labels = []
    for i, mo in enumerate(months):
        d = get(mo)
        if not d or not len(d[0]):
            continue
        any_ = True
        mean, p90 = box(ax, i, d[0], SEAS5)
        n = d[1]
        if n is not None:
            nx.append(i)
            ny.append(n)
        top = max(top, p90, n or 0)
        share = f" · {round(100 * mean / n)}%" if n is not None and n >= floor_normal else ""
        labels.append((i, max(p90, n or 0), f"{mean:.{digits}f} {unit}{share}" if wide else f"{mean:.{digits}f}"))
    if not any_:
        return False
    if nx:
        ax.plot(nx, ny, color=NORMAL, lw=1.3, ls=(0, (4, 2.2)), marker="D", ms=6, zorder=4)
    ax.set_ylim(0, top * 1.22 + 0.4)
    for i, y, text in labels:
        house.halo(
            ax.annotate(
                text,
                (i, y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.2,
                color=house.INK2,
                zorder=5,
            )
        )
    ax.set_xlim(-0.6, len(months) - 0.4)
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(
        [mname(mnum(m), year=(i == 0 or m[5:7] == "01")).replace(" ", "\n") for i, m in enumerate(months)]
    )
    ax.tick_params(axis="x", length=0, pad=5)
    return True


def grid(sh: Sheet, n: int, ncols: int, gap_x: float = 0.07, gap_y: float = 0.24):
    """n panels in rows of ncols over the sheet's body, the first at the top left."""
    nrows = -(-n // ncols)
    w, h = (1 - gap_x * (ncols - 1)) / ncols, (1 - gap_y * (nrows - 1)) / nrows
    return [
        sh.axes(c * (w + gap_x), (nrows - 1 - r) * (h + gap_y), w, h, bottom=0.55, top=0.3)
        for r in range(nrows)
        for c in range(ncols)
    ][:n]


def cities(out: Path) -> dict:
    files = {}
    # threshold days
    X = json.loads((DATA / "seas5_extremes.json").read_text())
    for rk, R in X["regions"].items():
        for sk, S in R["sets"].items():
            months = sorted(S["months"])
            if not months:
                continue
            thr = sorted({t for mo in months for t in S["months"][mo]}, key=float)
            for cname, c in (R.get("cities") or {}).items():
                cs = (c.get("sets") or {}).get(sk)
                if not cs:
                    continue
                ny = R.get("normal_years")
                sh = Sheet(
                    f"{cname}: {S['kind'].split(',')[0]} a month, ECMWF SEAS5 {issue_name(X['issue'])} issue",
                    "The 51 members at the city's 1° cell. Label: the members' mean"
                    + (" and its share of the normal." if len(months) <= 3 else ", in days."),
                    [*BOX_HANDLES, normal_handle(f"normal (CPC {ny[0]}–{ny[1]})" if ny else "normal (CPC)")],
                    body=2.75 * -(-len(thr) // 3),
                    right=0.3,
                )
                for ax, t in zip(grid(sh, len(thr), 3), thr, strict=True):
                    ok = month_boxes(
                        ax,
                        months,
                        lambda mo, t=t, cs=cs: pair((cs.get(mo) or {}).get(t)),
                        "d",
                        wide=len(months) <= 3,
                    )
                    ax.set_title(f"{S['kind'].split(', ')[-1]} {num(t)} °C", fontsize=11)
                    if not ok:
                        ax.set_axis_off()
                for ax in sh.fig.axes[::3]:
                    ax.set_ylabel("days a month")
                f = f"city_xd_{rk}_{sk}_{slug(cname)}.webp"
                sh.save(out / f)
                files[f"xd/{rk}/{sk}/{cname}"] = f

    # runs of extreme days over the season
    X = json.loads((DATA / "seas5_runs.json").read_text())
    bins = [(0, 0, "none"), (3, 5, "3–5"), (6, 9, "6–9"), (10, 14, "10–14"), (15, 10**9, "15+")]
    for rk, R in X["regions"].items():
        sign = "−" if R["kind"] == "cold" else "+"
        for cname, c in (R.get("cities") or {}).items():
            sig = sorted(c.get("sigmas") or {}, key=float)
            if not sig:
                continue
            sh = Sheet(
                f"{cname}: days inside runs of {X['run_days']}+ {R['kind']} days, {R['season']} · ECMWF SEAS5 {issue_name(X['issue'])} issue",
                f"Share of the 51 members, and of the CPC record's {R.get('normal_seasons', '')} seasons, by how many days of the season fall inside such runs.",
                [
                    Patch(facecolor=SEAS5, lw=0, label="SEAS5 members"),
                    Patch(facecolor=NORMAL, alpha=0.55, lw=0, label="CPC seasons 1991–2020"),
                ],
                body=3.4,
                right=0.3,
            )
            for ax, s in zip(grid(sh, len(sig), len(sig)), sig, strict=True):
                d = c["sigmas"][s]
                fr, ob = np.asarray(d["rundays"], float), np.asarray(d["obs_rundays"], float)
                hf = [100 * np.mean((fr >= a) & (fr <= b)) for a, b, _ in bins]
                ho = [100 * np.mean((ob >= a) & (ob <= b)) for a, b, _ in bins]
                xs = np.arange(len(bins))
                ax.bar(xs - 0.2, hf, 0.38, color=SEAS5, zorder=3)
                ax.bar(xs + 0.2, ho, 0.38, color=NORMAL, alpha=0.55, zorder=3)
                ax.set_xticks(xs)
                ax.set_xticklabels([b[2] for b in bins])
                ax.tick_params(axis="x", length=0)
                ax.set_ylim(0, max(*hf, *ho) * 1.15 + 2)
                pf, po = 100 * np.mean(np.asarray(d["nruns"]) >= 1), 100 * np.mean(np.asarray(d["obs_nruns"]) >= 1)
                ax.set_title(f"beyond {sign}{num(s)} σ", fontsize=11)
                ax.text(
                    0.98,
                    0.96,
                    f"at least one run:\n{pf:.0f}% of members\n{po:.0f}% of seasons",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9.6,
                    color=house.INK2,
                    linespacing=1.4,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2.5},
                    zorder=5,
                )
                ax.set_xlabel("days inside runs", fontsize=10, fontweight="normal", color=house.INK2)
            sh.fig.axes[0].set_ylabel("% of members / seasons")
            f = f"city_rn_{rk}_{slug(cname)}.webp"
            sh.save(out / f)
            files[f"rn/{rk}/{cname}"] = f

    # wind days
    X = json.loads((DATA / "seas5_wind.json").read_text())
    months = sorted(X["months"])
    kinds = [("south", "southerly daily mean ≥", X["thr_south"]), ("speed", "daily maximum ≥", X["thr_speed"])]
    for cname, c in (X.get("cities") or {}).items():
        sh = Sheet(
            f"{cname}: wind days a month, ECMWF SEAS5 {issue_name(X['issue'])} issue",
            "10 m wind at the city's 1° cell, 51 members. Top row: days with a southerly daily-mean wind; bottom row: days by their strongest wind. Label: the members' mean"
            + (" and its share of the normal." if len(months) <= 3 else ", in days."),
            [*BOX_HANDLES, normal_handle("normal (SEAS5 hindcast 1993–2016)")],
            body=5.6,
            right=0.3,
        )
        axs = grid(sh, 6, 3)
        for r, (k, lab, thr) in enumerate(kinds):
            for ax, t in zip(axs[3 * r : 3 * r + 3], thr, strict=True):
                ok = month_boxes(
                    ax,
                    months,
                    lambda mo, k=k, t=t, c=c: pair(((c["months"].get(mo) or {}).get(k) or {}).get(str(t))),
                    "d",
                    wide=len(months) <= 3,
                )
                ax.set_title(f"{lab} {t} m/s", fontsize=11)
                if not ok:
                    ax.set_axis_off()
        for ax in axs[::3]:
            ax.set_ylabel("days a month")
        f = f"city_wd_{slug(cname)}.webp"
        sh.save(out / f)
        files[f"wd/{cname}"] = f

    # snowfall
    X = json.loads((DATA / "seas5_snow.json").read_text())
    months = sorted(X["months"])
    for cname, c in (X.get("cities") or {}).items():
        if not any((c["months"].get(mo) or {}).get("tot") for mo in months):
            continue
        thr = X["thr1d"]
        sh = Sheet(
            f"{cname}: snowfall a month, ECMWF SEAS5 {issue_name(X['issue'])} issue",
            "Monthly snowfall at the city's 1° cell, 51 members; label: the members' mean and its share of the normal. Below: the share of members with at least one day that large, and the hindcast's share in brackets.",
            [*BOX_HANDLES, normal_handle("normal (SEAS5 hindcast 1993–2016)")],
            body=4.4 + 0.3 * len(thr),
            left=1.3,
            right=0.3,
        )
        frac = 0.3 * len(thr) / (4.4 + 0.3 * len(thr) - 0.5)
        ax = sh.axes(0, frac + 0.13, 1, 1 - frac - 0.13, bottom=0.2)
        month_boxes(
            ax,
            months,
            lambda mo, c=c: pair(c["months"].get(mo), "tot", "normal"),
            "cm",
            floor_normal=1.0,
        )
        ax.set_ylabel("cm of snow")
        tb = sh.axes(0, 0, 1, frac, bottom=0.3)
        tb.set_axis_off()
        tb.set_xlim(ax.get_xlim())
        tb.set_ylim(-0.5, len(thr) - 0.5)
        for j, t in enumerate(thr):
            y = len(thr) - 1 - j
            tb.text(-0.58, y, f"a day ≥ {t} cm", ha="right", va="center", fontsize=9.6, color=house.INK2, clip_on=False)
            for i, mo in enumerate(months):
                d = c["months"].get(mo)
                if not d or not d.get("max1d"):
                    continue
                p = round(100 * float(np.mean(np.asarray(d["max1d"], float) >= t)))
                h = (d.get("h1d") or {}).get(str(t))
                tb.text(i, y, f"{p}%", ha="right", va="center", fontsize=10.2, fontweight="semibold", color=house.INK)
                if h is not None:
                    tb.text(
                        i + 0.04, y, f"({round(100 * h)}%)", ha="left", va="center", fontsize=9.6, color=house.MUTED
                    )
        f = f"city_sn_{slug(cname)}.webp"
        sh.save(out / f)
        files[f"sn/{cname}"] = f
    return files


# ── the sets and the manifest ────────────────────────────────────────────────────────────────────────────────────────
SETS = {
    "seas5": (seas5, ["seas5_outlook.json"]),
    "tele": (tele, ["seas5_tele.json"]),
    "strat": (strat, ["seas5_tele.json", "seas5_outlook.json"]),
    "c3s": (c3s, ["c3s_indices.json", "c3s_popt.json", "c3s_popt_daily.json"]),
    "cansips": (cansips, ["cansips_dd.json", "enso_forecast.json", "nino_history.json"]),
    "cities": (cities, ["seas5_extremes.json", "seas5_runs.json", "seas5_wind.json", "seas5_snow.json"]),
}


def version(inputs: list[str]) -> str:
    """The hash of a set's inputs and of the code that draws them; a file's build stamp alone is not a change."""
    h = hashlib.sha1(Path(__file__).read_bytes())
    h.update(Path(house.__file__).read_bytes())
    for n in inputs:
        p = DATA / n
        if not p.exists():
            h.update(b"-")
            continue
        d = json.loads(p.read_text())
        d.pop("generated", None)
        h.update(json.dumps(d, sort_keys=True).encode())
    return h.hexdigest()[:10]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", choices=sorted(SETS), action="append")
    ap.add_argument("--force", action="store_true", help="redraw a set whose inputs have not changed")
    ap.add_argument("--out", type=Path, default=ROOT / "assets" / "sst" / "charts")
    a = ap.parse_args()
    house.apply()
    warnings.filterwarnings("ignore", "Mean of empty slice|All-NaN slice", RuntimeWarning)  # leads with no value yet
    a.out.mkdir(parents=True, exist_ok=True)
    local = (
        a.out.resolve() != (ROOT / "assets" / "sst" / "charts").resolve()
    )  # a trial directory: the manifest is left alone
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"sets": {}}
    for name in a.only or SETS:
        fn, inputs = SETS[name]
        if not (DATA / inputs[0]).exists():
            print(f"{name}: no {inputs[0]}, skipped")
            continue
        v, was = version(inputs), man["sets"].get(name) or {}
        if was.get("v") == v and not a.force and not local:
            print(f"{name}: unchanged")
            continue
        files = fn(a.out)
        print(f"{name}: {len(files)} figures")
        if local:
            continue
        for old in set((was.get("files") or {}).values()) - set(files.values()):
            (a.out / old).unlink(missing_ok=True)
        man["sets"][name] = {"v": v, "files": files}
    if not local:
        MANIFEST.write_text(json.dumps(man, separators=(",", ":"), ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
