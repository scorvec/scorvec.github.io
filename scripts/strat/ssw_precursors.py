#!/usr/bin/env python3
"""Render the warming-study items of the "History and studies" group on strat-record.html from the committed reference
scripts/strat/reference/ssw_precursors.json (built offline by build_ssw_precursors.py). Runs in Actions
(ssw-precursors.yml): the static figures when the reference or this script change, the seasonal-odds card also on a
light schedule, because its inputs change monthly.

Outputs (assets/sst/):
  ssw_timing.webp     who moves first around a sudden warming: heat flux, vortex, polar cap, tropical upwelling/cooling
  ssw_qbo.webp        the QBO and the vortex (observed) and the QBO and sudden warmings (CMIP6 QBO models)
  ssw_enso.webp       El Nino and sudden warmings in CMIP6: frequency by Nino-3.4 and the month of the event
  ssw_odds.webp       seasonal-odds card: this winter's QBO and ENSO on the tested relations (model-based)
  ssw_mbudget_<lev>_<set>.webp  momentum budget of past warmings, 55-65N at 50/10/1 hPa, all events or the deepest third
                      (reference/mbudget_history.json from build_mbudget_history.py, the live momentum_budget.py operator)
  data/ssw_odds.json  the card's inputs and numbers

Card inputs: QBO = KIT/FU Berlin monthly equatorial wind (https://www.atmohub.kit.edu/data/qbo.dat), falling back to the
site's IGRA Singapore series (qbo/qbo.json); ENSO = CPC's official ONI and RONI (assets/sst/data/cpc_official.json) and the
site's daily OISST Nino-3.4 (assets/sst/data/enso_daily.json).

    python scripts/strat/ssw_precursors.py [--out-root .] [--card-only]
"""

from __future__ import annotations
import sys

import argparse
import json
import re
import textwrap
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import house

house.apply(1.6)  # several panels a row, shown well under their drawn width

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
REF = HERE / "reference" / "ssw_precursors.json"
INK, MUTED, GRID, NS = "#1c2430", "#6f6b64", "#d9dde2", "#c4c7cc"
C = {
    "hf": "#eb6834",
    "u": "#2a78d6",
    "cap": "#e34948",
    "cool": "#4a3aa7",
    "tt": "#1baf7a",
    "e": "#eb6834",
    "w": "#2a78d6",
    "all": "#4a3aa7",
    "strong": "#b0402a",
    "en": "#eb6834",
    "neutral": "#9a978f",
    "ln": "#2a78d6",
}
QBO_URL = "https://www.atmohub.kit.edu/data/qbo.dat"


def fig_header(fig, title, sub="", x=0.045, y=None):
    W, H = fig.get_figwidth(), fig.get_figheight()
    y = 1 - 0.28 / H if y is None else y
    fig.text(x, y, title, ha="left", va="top", fontsize=15, fontweight="bold", color=INK)
    lines = textwrap.wrap(sub, width=int((1 - 2 * x) * W * 12.6))
    fig.text(x, y - 0.36 / H, "\n".join(lines), ha="left", va="top", fontsize=10, color=MUTED, linespacing=1.35)
    return y - (0.36 + 0.19 * len(lines)) / H


def style(ax):
    ax.tick_params(colors=INK, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9aa3ad")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    house.clear(fig)
    fig.savefig(out, format="webp", pil_kwargs={"quality": 88})
    plt.close(fig)
    print(f"  {out.name}  {out.stat().st_size / 1e3:.0f} KB")


def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p {p:.3f}" if p < 0.01 else f"p {p:.2f}"


# ---------------------------------------------------------------- 1. who moves first
def fig_timing(R, out):
    T = R["timing"]
    lags = np.array(T["lags"])
    order = ["vT100", "u10", "Tcap10", "dTtr_e5", "Ttr_e5"]
    cols = [C["hf"], C["u"], C["cap"], C["cool"], C["tt"]]
    fig = plt.figure(figsize=(13.4, 10.2), dpi=125)
    top = fig_header(
        fig,
        "Who moves first around a sudden warming",
        f"Mean of {T['n_events']} major warmings, in standard deviations. Colour: significant.",
    )
    gs = fig.add_gridspec(len(order), 1, left=0.075, right=0.975, top=top - 0.045, bottom=0.085, hspace=0.55)
    axs = []
    for i, (k, col) in enumerate(zip(order, cols)):
        s = T["series"][k]
        c = np.array(s["comp"], float)
        p = np.array(s["p"], float)
        ax = fig.add_subplot(gs[i], sharex=axs[0] if axs else None)
        axs.append(ax)
        ax.axhline(0, color="#9aa3ad", lw=0.8)
        ax.axvline(0, color="#9aa3ad", lw=0.9, ls=":")
        ax.plot(lags, c, color=NS, lw=1.6)
        sig = np.array(s["sig"], bool) if "sig" in s else (p < 0.05)  # FDR mask since 2026-09-30
        ax.plot(lags, np.where(sig, c, np.nan), color=col, lw=2.6)
        if s["onset"] is not None and s["onset"] >= lags[0]:
            ax.axvline(s["onset"], color=col, lw=1.1, ls="--")
            ax.annotate(
                f"onset day {s['onset']:+d}".replace("-", "−"),
                (s["onset"], 0),
                xytext=(-5, -3),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=9,
                color=INK,
            )
        ax.set_title(f"{s['label']} ({s['source']})", loc="left", fontsize=10, color=INK, pad=3)
        ax.set_ylabel("sd", fontsize=9, color=MUTED)
        style(ax)
        if i < len(order) - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
    axs[-1].set_xlabel("days from the central date", fontsize=9.5, color=INK)
    axs[-1].set_xlim(lags[0], lags[-1])
    fig.align_ylabels(axs)
    save(fig, out)


# ---------------------------------------------------------------- 2. the QBO
def fig_qbo(R, out):
    from matplotlib.patches import Patch

    Q = R["qbo"]
    fig = plt.figure(figsize=(13.4, 7.0), dpi=125)
    top = fig_header(fig, "The QBO and the polar vortex")
    gs = fig.add_gridspec(
        1, 3, left=0.085, right=0.985, top=top - 0.1, bottom=0.2, wspace=0.42, width_ratios=[1, 1.05, 1.15]
    )
    ax = fig.add_subplot(gs[0])
    lv = Q["levels"]
    y = np.arange(len(lv))
    for off, key, col in ((-0.19, "nd", C["u"]), (0.19, "jf", C["all"])):
        v = [r[f"r_{key}"] for r in lv]
        sig = [r[f"sig_{key}"] for r in lv]
        ax.barh(y + off, v, height=0.36, color=[col if s else NS for s in sig])
        for yy, vv, s in zip(y + off, v, sig):
            ax.text(
                vv + (0.015 if vv >= 0 else -0.015),
                yy,
                f"{vv:+.2f}".replace("-", "−"),
                va="center",
                ha="left" if vv >= 0 else "right",
                fontsize=8.5,
                color=INK if s else MUTED,
            )
    ax.set_yticks(y, [f"{r['lev']} hPa" for r in lv])
    ax.invert_yaxis()
    ax.set_xlim(-0.5, 0.78)
    ax.axvline(0, color="#9aa3ad", lw=0.8)
    ax.set_xlabel("correlation, Oct–Nov equatorial zonal wind\nand the zonal-mean zonal wind, 60°N 10 hPa", fontsize=9)
    ax.set_title(f"Observed, {len(Q['winters'])} winters", loc="left", fontsize=10.5, color=INK)
    ax.legend(
        handles=[
            Patch(color=C["u"], label="Nov–Dec vortex"),
            Patch(color=C["all"], label="Jan–Feb vortex"),
            Patch(color=NS, label="not significant"),
        ],
        frameon=False,
        fontsize=8.5,
        loc="lower right",
        handlelength=1.2,
        borderaxespad=0.1,
    )
    style(ax)
    ax = fig.add_subplot(gs[1])
    pts = Q["winters"]
    x = np.array([p["q50"] for p in pts])
    yv = np.array([p["u_nd"] for p in pts])
    ss = np.array([p["ssw"] for p in pts])
    ax.scatter(x[ss == 0], yv[ss == 0], s=22, color="#9aa3ad", label="no warming", zorder=3)
    ax.scatter(x[ss == 1], yv[ss == 1], s=26, color=C["cap"], label="a warming", zorder=3)
    rg = Q["regression_q50"]["u_nd"]
    xx = np.linspace(-35, 20, 50)
    ax.plot(xx, rg["a"] + rg["b"] * xx, color=INK, lw=1.6)
    ax.axvline(0, color="#9aa3ad", lw=0.8)
    ax.set_xlabel("Oct–Nov equatorial zonal wind, m/s\n← easterly   westerly →", fontsize=9)
    ax.set_ylabel("Nov–Dec zonal-mean zonal wind,\n60°N 10 hPa, m/s", fontsize=9)
    ax.set_title(f"QBO at 50 hPa: r = {rg['r']:+.2f}", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=True, framealpha=1, edgecolor="#d8d4cc", fontsize=8.5, loc="best")  # (a key, not dots)
    style(ax)
    ax = fig.add_subplot(gs[2])
    ht = Q["cmip6"]
    y = np.arange(len(ht))
    for off, key, lab, col in ((0.19, "e", "easterly QBO", C["e"]), (-0.19, "w", "westerly", C["w"])):
        ax.barh(y + off, [h[key] for h in ht], height=0.36, color=[col if h["sig"] else NS for h in ht], label=lab)
    for i, h in enumerate(ht):
        note = ax.text(
            0.99,
            i,
            f"{h['or']:.2f}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.5,
            color=INK if h["sig"] else MUTED,
            zorder=4,
        )
        house.halo(note)  # (the gridlines stop short of it)
    ax.text(0.99, -0.78, "odds\nratio", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5,
            color=MUTED, linespacing=1.0)  # fmt: skip
    ax.set_yticks(y, [f"{h['lev']} hPa" for h in ht])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.9)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
    ax.set_xlabel("winters with a sudden warming", fontsize=9)
    ax.set_title("Five CMIP6 models", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2, handlelength=1.2, columnspacing=1.0,
              borderaxespad=0.1)  # fmt: skip
    style(ax)
    ax.set_ylim(len(ht) - 0.4, -1.35)
    save(fig, out)


# ---------------------------------------------------------------- 3. ENSO
def fig_enso(R, out):
    N = R["enso"]
    bins = N["bins"]
    x = np.arange(len(bins))
    fig = plt.figure(figsize=(13.4, 6.6), dpi=125)
    top = fig_header(fig, "El Niño and sudden warmings in climate models")
    gs = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=top - 0.1, bottom=0.2, wspace=0.26, width_ratios=[1.5, 1])
    ax = fig.add_subplot(gs[0])
    for name, lab, col, off in (
        ("all", "all nine models", C["all"], -0.15),
        ("qbo_w", "westerly QBO (five models)", C["w"], 0.0),
        ("qbo_e", "easterly QBO (five models)", C["e"], 0.15),
    ):
        rows = N["dose"][name]
        v = np.array([r["share"] if r["share"] is not None else np.nan for r in rows], float)
        lo = np.array([r["ci"][0] if r["ci"] else np.nan for r in rows], float)
        hi = np.array([r["ci"][1] if r["ci"] else np.nan for r in rows], float)
        ax.errorbar(x + off, v, yerr=[v - lo, hi - v], fmt="o-", color=col, ms=4.5, lw=1.5, capsize=0, label=lab)
    ax.set_xticks(x, [b.replace(" to ", "\nto ") for b in bins], fontsize=8.5)
    ax.set_ylim(0, 0.95)
    ax.set_xlabel("December–February Niño-3.4, K", fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
    ax.set_title("Winters with a warming", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax)
    ax = fig.add_subplot(gs[1])
    for i, (cls, lab) in enumerate(
        (("ln", "La Niña"), ("neutral", "neutral"), ("en", "El Niño"), ("strong", "strong El Niño"))
    ):
        v = [N["months"][cls][m] for m in ("12", "1", "2", "3")]
        ax.bar(np.arange(4) + (i - 1.5) * 0.2, v, width=0.19, color=C[cls], label=lab)
    ax.set_xticks(range(4), ["Dec", "Jan", "Feb", "Mar"])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
    ax.set_title("Month of the warming, share of each class", loc="left", fontsize=10.5, color=INK)
    ax.set_ylim(0, 0.52)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2, handlelength=1.2, columnspacing=1.0)
    style(ax)
    save(fig, out)


# ---------------------------------------------------------------- 4. seasonal-odds card
def qbo_current(repo: Path):
    """(value m/s at 50 hPa, label, source). Oct-Nov mean of the current winter if both months exist, else the latest month."""
    rows = {}
    try:
        txt = urllib.request.urlopen(QBO_URL, timeout=40).read().decode("latin-1")
        for ln in txt.splitlines():
            m = re.match(r"^\s*(\d{5})\s+(\d{2})(\d{2})\s+(.*)$", ln)
            if not m:
                continue
            yy, mm = int(m.group(2)), int(m.group(3))
            year = 1900 + yy if yy >= 53 else 2000 + yy
            toks = [t for t in m.group(4).split() if not re.fullmatch(r"\d", t)]
            if len(toks) >= 2:
                rows[pd.Timestamp(year, mm, 1)] = float(toks[1]) / 10.0  # 70, 50, ... -> 50 hPa
        src = "KIT/FU Berlin"
    except Exception as e:  # noqa: BLE001
        print("KIT QBO unavailable:", str(e)[:80])
    if not rows:
        j = json.loads((repo / "qbo" / "qbo.json").read_text())
        k = j["levels"].index(50)
        st = list(j["stations"]).index("48698") if isinstance(j["u"][0][0], list) else None
        for i, mth in enumerate(j["months"]):
            try:
                v = j["u"][k][i] if st is None else j["u"][st][k][i]
            except Exception:  # noqa: BLE001
                v = None
            if v is not None:
                rows[pd.Timestamp(mth + "-01")] = float(v)
        src = "IGRA Singapore (site QBO tracker)"
    s = pd.Series(rows).sort_index()
    last = s.index[-1]
    wy = last.year if last.month >= 7 else last.year - 1
    on = s[(s.index >= f"{wy}-10-01") & (s.index <= f"{wy}-11-30")]
    if len(on) == 2:
        return float(np.average(on.values, weights=on.index.days_in_month)), f"Oct–Nov {wy} mean", src, wy
    return float(s.iloc[-1]), f"{last:%B %Y}", src, (last.year if last.month >= 7 else last.year - 1)


def enso_current(repo: Path):
    j = json.loads((repo / "assets" / "sst" / "data" / "cpc_official.json").read_text())
    oni = {k: v for k, v in j["oni"].items() if v is not None}
    roni = {k: v for k, v in j["roni"].items() if v is not None}
    km = max(oni)
    kr = max(roni)
    seas = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]

    def lab(k):
        return f"{seas[int(k[5:7]) - 1]} {k[:4]}"

    d = {}
    try:
        e = json.loads((repo / "assets" / "sst" / "data" / "enso_daily.json").read_text())["latest"]
        d = {"nino34": e.get("nino34"), "date": e.get("date")}
    except Exception:  # noqa: BLE001
        pass
    return {"oni": float(oni[km]), "oni_season": lab(km), "roni": float(roni[kr]), "roni_season": lab(kr), **d}


def card(R, out, out_json, repo):
    O = R["odds"]
    Q = R["qbo"]
    q, qlab, qsrc, wy = qbo_current(repo)
    en = enso_current(repo)
    ph = "W" if q >= 0 else "E"
    edges = O["edges"]
    k = int(np.searchsorted(edges, en["oni"], side="right") - 1)
    k = min(max(k, 0), len(O["bins"]) - 1)
    cell = O["lookup"][ph][k]
    base = O["base"]
    rows = [("All winters (models)", base["share"], None, base["p_decjan"], base["p_febmar"], C["neutral"])]
    rows.append(
        (
            f"QBO {'westerly' if ph == 'W' else 'easterly'}, Niño-3.4 {O['bins'][k]} K",
            cell["share"],
            cell["ci"],
            cell["p_decjan"],
            cell["p_febmar"],
            C["strong"],
        )
    )
    if k + 1 < len(O["bins"]):
        c2 = O["lookup"][ph][k + 1]
        rows.append(
            (
                f"… if El Niño peaks one class stronger ({O['bins'][k + 1]} K)"
                if en["oni"] > 0.5
                else f"… one class warmer ({O['bins'][k + 1]} K)",
                c2["share"],
                c2["ci"],
                c2["p_decjan"],
                c2["p_febmar"],
                "#d98a7c",
            )
        )
    rg = Q["regression_q50"]
    pred = {}
    for key in ("u_nd", "u_jf"):
        g = rg[key]
        yhat = g["a"] + g["b"] * q
        se = g["resid_sd"] * np.sqrt(1 + 1 / g["n"] + (q - g["x_mean"]) ** 2 / g["sxx"])
        pred[key] = {
            "pred": round(yhat, 1),
            "lo": round(yhat - 1.67 * se, 1),
            "hi": round(yhat + 1.67 * se, 1),
            "clim": g["clim"],
            "r": g["r"],
            "p": g["p"],
        }
    fig = plt.figure(figsize=(13.4, 7.0), dpi=125)
    top = fig_header(
        fig,
        f"Seasonal odds for winter {wy}/{str(wy + 1)[2:]}: what the QBO and ENSO say",
        f"QBO at 50 hPa {q:+.1f} m/s ({qlab}) · ONI {en['oni']:+.1f} °C ({en['oni_season']})".replace("-", "−"),
    )
    gs = fig.add_gridspec(
        1, 2, left=0.03, right=0.985, top=top - 0.1, bottom=0.21, wspace=0.2, width_ratios=[1.25, 0.85]
    )
    ax = fig.add_subplot(gs[0])
    for i, (lab, v, ci, dj, fm, col) in enumerate(rows):
        yb = i * 1.5
        ax.text(0.0, yb - 0.5, lab, fontsize=9.5, color=INK, va="center", fontweight="bold" if i == 1 else "normal")
        ax.barh(yb, v, color=col, height=0.5)
        if ci:
            ax.plot(ci, [yb, yb], color=INK, lw=1.3)
        share = ax.text(
            (ci[1] if ci else v) + 0.015,
            yb,
            f"{100 * v:.0f} %",
            va="center",
            fontsize=10,
            color=INK,
            fontweight="bold",
            zorder=4,
        )
        house.halo(share)  # (the observed share's line can run through it)
        ax.text(
            0.0,
            yb + 0.48,
            f"in Dec–Jan {100 * dj:.0f} %, in Feb–Mar {100 * fm:.0f} %",
            fontsize=8.5,
            color=MUTED,
            va="center",
        )
    ax.axvline(O["obs_base"], color=INK, ls=":", lw=1.1)
    ax.text(
        O["obs_base"] + 0.01,
        -0.82,
        f"observed, all winters {100 * O['obs_base']:.0f} %",
        fontsize=8.5,
        color=INK,
        va="center",
    )
    ax.set_yticks([])
    ax.set_ylim((len(rows) - 1) * 1.5 + 1.2, -1.0)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0, symbol=" %"))
    ax.set_xlabel("winters with a sudden warming (95 % interval)", fontsize=9)
    ax.set_title("Five CMIP6 models", loc="left", fontsize=10.5, color=INK)
    style(ax)
    ax.spines["left"].set_visible(False)
    ax = fig.add_subplot(gs[1])
    labs = ["Nov–Dec", "Jan–Feb"]
    for i, key in enumerate(("u_nd", "u_jf")):
        p = pred[key]
        ax.plot([p["lo"], p["hi"]], [i, i], color=C["u"], lw=7, alpha=0.35, solid_capstyle="butt")
        ax.plot(p["pred"], i, "o", color=C["u"], ms=8)
        ax.plot(p["clim"], i, "|", color=INK, ms=20, mew=2)
        ax.text(
            p["pred"],
            i - 0.3,
            f"{p['pred']:.0f} m/s (normal {p['clim']:.0f})",
            ha="center",
            fontsize=8.5,
            color=INK,
        )
    ax.set_yticks([0, 1], labs)
    ax.set_ylim(1.6, -0.7)
    ax.set_xlim(0, 60)
    ax.set_xlabel(
        "zonal-mean zonal wind, 60°N 10 hPa, from the QBO alone, m/s\nbar: 90 % range · tick: normal", fontsize=9
    )
    ax.set_title("Observed QBO → vortex", loc="left", fontsize=10.5, color=INK)
    style(ax)
    save(fig, out)
    d = {
        "winter": f"{wy}/{str(wy + 1)[2:]}",
        "qbo50": round(q, 1),
        "qbo_label": qlab,
        "qbo_source": qsrc,
        "enso": en,
        "enso_bin": O["bins"][k],
        "qbo_phase": ph,
        "cmip6_share": cell["share"],
        "cmip6_ci": cell["ci"],
        "cmip6_n": cell["n"],
        "cmip6_decjan": cell["p_decjan"],
        "cmip6_febmar": cell["p_febmar"],
        "cmip6_base": base["share"],
        "obs_base": O["obs_base"],
        "vortex_from_qbo": pred,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(d, indent=1))
    print("  ssw_odds.json", d["cmip6_share"], d["enso_bin"], d["qbo_phase"])


# ---------------------------------------------------------------- 5. momentum budget of past warmings
MB_REF = HERE / "reference" / "mbudget_history.json"
MB_TERMS = (
    ("dudt", "wind change", INK),
    ("epd", "resolved waves", "#eb6834"),
    ("cor", "Coriolis force", "#2a78d6"),
    ("vad", "vertical advection", "#eda100"),
    ("gwd", "gravity-wave drag", "#1baf7a"),
    ("resid", "residual", "#8a8f96"),
)
MB_WAVES = (
    ("epd_k1", "wave 1", "#4a3aa7"),
    ("epd_k2", "wave 2", "#e87ba4"),
    ("epd_k3p", "waves 3+", "#eda100"),
    ("oro", "orographic drag", "#1baf7a"),
    ("nog", "other gravity-wave drag", "#008300"),
)


def _arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def fig_mbudget(M, L, st, out):
    from matplotlib.lines import Line2D

    S = M["sets"][st][str(L)]
    lags = np.array(M["lags"])
    n = M["sets"][st]["n"]
    fig = plt.figure(figsize=(13.4, 11.0), dpi=125)
    lab = f"{n}" if st == "all" else f"the {n} deepest of {M['sets']['all']['n']}"
    top = fig_header(
        fig,
        f"Momentum budget of past warmings, 55–65°N, {L} hPa" + ("" if st == "all" else ", deepest events"),
        f"Mean of {lab} major warmings, 1980–2019. Thick: significant. A negative term slows the vortex.",
    )
    gs = fig.add_gridspec(
        3, 1, left=0.085, right=0.7, top=top - 0.045, bottom=0.08, hspace=0.32, height_ratios=[0.8, 1.7, 1]
    )
    ax = fig.add_subplot(gs[0])
    u = S["u"]
    c = _arr(u["comp"])
    nl = _arr(u["null"])
    p = _arr(u["p"])
    ax.plot(lags, nl, color=MUTED, lw=1.2, ls="--")
    ax.plot(lags, c, color=NS, lw=1.6)
    ax.plot(lags, np.where(p < 0.05, c, np.nan), color=C["u"], lw=2.6)
    ax.axhline(0, color="#9aa3ad", lw=0.8)
    ax.axvline(0, color="#9aa3ad", lw=0.9, ls=":")
    ax.set_ylabel("m/s", fontsize=9)
    ax.set_title("Zonal-mean zonal wind", loc="left", fontsize=10.5, color=INK)
    ax.legend(
        handles=[
            Line2D([], [], color=C["u"], lw=2.4, label="the warmings"),
            Line2D([], [], color=MUTED, lw=1.2, ls="--", label="normal"),
        ],
        frameon=False,
        fontsize=8.5,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    style(ax)
    plt.setp(ax.get_xticklabels(), visible=False)
    win = {key: S[key]["windows"]["-20..-1"] for key, _, _ in MB_TERMS}
    for gi, terms, title in (
        (1, MB_TERMS, "Budget terms, departure from normal"),
        (2, MB_WAVES, "Waves by wavenumber, drag by kind"),
    ):
        ax2 = fig.add_subplot(gs[gi], sharex=ax)
        hs = []
        for key, name, col in terms:
            if key not in S:
                continue
            a = _arr(S[key]["comp"]) - _arr(S[key]["null"])
            pp = _arr(S[key]["p"])
            ax2.plot(lags, a, color=col, lw=1.0, alpha=0.45)
            ax2.plot(lags, np.where(pp < 0.05, a, np.nan), color=col, lw=2.6)
            mean = ""
            if gi == 1:  # the key carries each term's mean over the 20 days before the central date
                w = win[key]
                mean = f"  {w['comp'] - w['null']:+.2f}".replace("-", "−") + ("" if w["p"] < 0.05 else " n.s.")
            hs.append(Line2D([], [], color=col, lw=2.4, label=name + mean))
        ax2.axhline(0, color="#9aa3ad", lw=0.8)
        ax2.axvline(0, color="#9aa3ad", lw=0.9, ls=":")
        ax2.set_ylabel("m/s per day", fontsize=9)
        ax2.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax2.legend(
            handles=hs,
            title="mean, days −20 to −1" if gi == 1 else None,
            title_fontsize=8.5,
            alignment="left",
            frameon=False,
            fontsize=8.5,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            labelspacing=0.35,
        )
        style(ax2)
        if gi == 1:
            plt.setp(ax2.get_xticklabels(), visible=False)
            off = S["offset"]
            ax2.text(
                1.03,
                0.0,
                f"Coriolis offsets {100 * off['fraction']:.0f} %\nof the extra wave drag\n({100 * off['ci90'][0]:.0f} to {100 * off['ci90'][1]:.0f} %)",
                transform=ax2.transAxes,
                fontsize=8.5,
                color=INK,
                va="bottom",
                linespacing=1.25,
            )
    ax2.set_xlabel("days from the central date", fontsize=9.5)
    ax2.set_xlim(lags[0], lags[-1])
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(REPO))
    ap.add_argument("--card-only", action="store_true")
    a = ap.parse_args()
    root = Path(a.out_root)
    R = json.loads(REF.read_text())
    A = root / "assets" / "sst"
    if not a.card_only:
        fig_timing(R, A / "ssw_timing.webp")
        fig_qbo(R, A / "ssw_qbo.webp")
        fig_enso(R, A / "ssw_enso.webp")
        if MB_REF.exists():
            Mb = json.loads(MB_REF.read_text())
            for L in Mb["levels"]:
                for st in ("all", "strong"):
                    fig_mbudget(Mb, L, st, A / f"ssw_mbudget_{L}_{st}.webp")
    card(R, A / "ssw_odds.webp", A / "data" / "ssw_odds.json", REPO)


if __name__ == "__main__":
    main()
