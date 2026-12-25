#!/usr/bin/env python3
"""The weather-regime forecast figure - one renderer for the single-model views (GEPS, GEFS) and the multi-model view.

Layout (2026-09-28 revamp, user review of the North America figure):
  top      stacked daily probabilities by regime family, "no regime" at the bottom in grey; the last 14 observed days
           run straight into the forecast as full-height columns of the observed regime; the season boundary, where the other set takes over, is a
           labelled line (every day is classified with its own season's set - regime_core)
  below it each regime's change since the previous run by week, filled for a gain and outlined for a loss
  middle   (multi-model only) model agreement: each model's most likely regime per day, shaded by its probability
  bottom   left, the weekly heat-grid (regimes x weeks, full names, % in the cells; weeks whose hindcast skill is not
           significantly above the better of persistence and climatology are hatched and say so); right, the hindcast
           hit rate by lead with its 95% year-block bootstrap interval, persistence and climatology
Every panel is daily-resolution (step columns), nothing is interpolated between days.
"""

from __future__ import annotations
import sys

import datetime as dt
from pathlib import Path

import numpy as np

import regime_core as RC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

TAIL = 14
SKILL_COLORS = {"geps": "#16335c", "gefs": "#0f7c7a"}
FONT = 10.5
ROW = 0.32  # inches: a regime's row of changes since the previous run


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()

    plt.rcParams.update({"font.size": FONT, "font.family": "DejaVu Sans"})
    return plt


def _blend(hexcol, alpha):
    """A colour blended over white at `alpha`, as RGB in 0-1."""
    c = np.array([int(hexcol[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return alpha * c + (1 - alpha) * 1.0


def _ink_on(hexcol, alpha):
    """Dark or white text on a colour blended over white at `alpha`."""
    c = _blend(hexcol, alpha)
    lin = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if 1.05 / (lum + 0.05) > (lum + 0.05) / 0.075 else RC.INK  # whichever contrasts more


def _stack(ax, x, P, order, cols, gap):
    """Daily shares P (families, days) as stacked columns centred on the consecutive days x, bottom up in `order`, a
    white line of width `gap` between the families."""
    edges = np.r_[x - 0.5, x[-1] + 0.5]
    tops = np.cumsum(np.nan_to_num(P[order]) * 100, axis=0)
    for f, lo, hi in zip(order, np.vstack([np.zeros(len(x)), tops[:-1]]), tops):
        ax.fill_between(
            edges,
            np.r_[lo, lo[-1]],
            np.r_[hi, hi[-1]],
            step="post",
            color=cols[f],
            lw=0.0,
            alpha=0.95 if f != order[0] else 1.0,
        )
    for hi in tops[:-1]:
        ax.step(edges, np.r_[hi, hi[-1]], where="post", color="white", lw=gap)


def render(
    out: Path,
    ref: RC.Ref,
    sk: str,
    init,
    P,
    *,
    title: str,
    subtitle: str,
    obs=None,
    obs_label="observed",
    prev=None,
    prev_label=None,
    models=None,
    skills=None,
    footer: str = "",
    n_label: str = "% of members",
    dpi: int = 120,
    vs_clim=None,
    weeks=RC.WEEKS,
):
    """P (F+1, N) family probabilities for forecast days 1..N (day d valid init + d - 1), NaN where missing.
    obs: (dates, family slots) observed tail; prev: (dates, P') previous run; models: [(label, Pm (F+1, N'))] for the
    agreement strip; skills: [hindcast_skill() dicts] (their sector entry is used); vs_clim: [{w0, clim, dev, sig}] per
    week (regimes_combined.weekly_vs_clim) adds the forecast minus the normal to each weekly cell. weeks: the spans of
    the weekly grid (regime_core.LONG_WEEKS for a 46-day run). Without skills the grid takes the hindcast panel's room."""
    plt = _mpl()
    import house
    from matplotlib.patches import Rectangle

    init = RC.parse_date(init)
    F = len(RC.FAMILIES[sk])
    cols = ref.family_colors(sk)
    N = P.shape[1]
    days = [init + dt.timedelta(days=i) for i in range(N)]
    seasons_present = []
    for d in days:
        s = RC.season_of_date(d)
        if s not in seasons_present:
            seasons_present.append(s)
    boundary = RC.boundary_in(days)
    # names: the set that covers most forecast days; the other set's names are listed under the legend
    n_s = {s: sum(RC.season_of_date(d) == s for d in days) for s in seasons_present}
    main_s = max(n_s, key=n_s.get)
    minor_s = [s for s in seasons_present if s != main_s]
    names = [
        ref.family_name(sk, f, (main_s,))
        if RC.FAMILIES[sk][f][main_s] is not None
        else ref.family_name(sk, f, seasons_present)
        for f in range(F)
    ] + ["no regime"]
    minor_note = ""
    if minor_s:
        ms = minor_s[0]
        md = [d for d in days if RC.season_of_date(d) == ms]
        span = f"{md[0]:%b %-d}" + (
            f"–{md[-1]:%-d}"
            if len(md) > 1 and md[0].month == md[-1].month
            else (f"–{md[-1]:%b %-d}" if len(md) > 1 else "")
        )
        pairs = []
        for f in range(F):
            k = RC.FAMILIES[sk][f][ms]
            if k is None:
                continue
            n_minor = ref.name(sk, ms, k)
            if n_minor != names[f]:
                pairs.append(f"{names[f]} = {n_minor}" if RC.FAMILIES[sk][f][main_s] is not None else n_minor)
        if pairs:
            minor_note = f"{span}: {ms}-season set, where " + "; ".join(pairs)
    # a family absent from every set in play (e.g. the warm-only Hudson Bay ridge in a cold-season forecast) is left
    # out of the legend and the grid
    present = [f for f in range(F) if any(RC.FAMILIES[sk][f][s] is not None for s in seasons_present)] + [F]

    n_mod = len(models) if models else 0
    W = 12.0
    items = [f for f in present if f != F] + [F]
    # the observed tail can sit in the other season (late-September analyses before an October forecast) and use a
    # family the forecast's sets do not have; it was drawn in a colour the legend never named (2026-10-08). Legend only:
    # the weekly grid stays the forecast's families.
    if obs is not None:
        tail_fams = sorted(
            {
                int(fam)
                for d, fam in zip(*obs)
                if fam >= 0 and fam < F and fam not in present and -TAIL <= (RC.parse_date(d) - init).days < 0
            }
        )
        for f in tail_fams:
            tail_s = (
                [s for s in ("cold", "warm") if RC.FAMILIES[sk][f].get(s) is not None]
                if isinstance(RC.FAMILIES[sk][f], dict)
                else []
            )
            names[f] = ref.family_name(sk, f, tail_s or seasons_present) + " (observed tail)"
        items = [f for f in present if f != F] + tail_fams + [F]
    per_row = 4 if max(len(names[f]) for f in items) <= 24 else 3
    n_leg_rows = int(np.ceil(len(items) / per_row))
    import textwrap

    k = house.type_scale()  # the type is k times larger on the same figure: fewer characters to a line, taller lines
    subtitle = textwrap.fill(subtitle, int(128 / k))
    body = "\n".join(textwrap.fill(par, int(178 / k)) for par in footer.replace("\n", " ").split("  "))
    h_title, h_leg, h_main = (
        0.8 + 0.2 * k * subtitle.count("\n") + 0.15,
        0.3 * n_leg_rows + (0.3 if minor_note else 0.0) + 0.3,
        3.35,
    )
    if prev is not None:  # the days both runs cover
        at = np.array([(RC.parse_date(d) - init).days for d in prev[0]])
        both = (at >= 0) & (at < N)
        prev = (at[both], prev[1][:, both]) if both.any() else None
    h_prev = ROW * len(present) + (0.5 if n_mod else 0.8) if prev is not None else 0.0  # heading, a row a regime, gap
    h_agree = (0.34 + 0.27 * n_mod) if n_mod else 0.0
    h_bottom = 0.62 + (0.8 if vs_clim and n_mod else 0.56 if vs_clim else 0.42) * len(present) + (0.2 if n_mod else 0.0)
    h_foot = (0.25 + 0.155 * k * (body.count("\n") + 1)) if footer else 0.15
    H = h_title + h_leg + h_main + h_prev + h_agree + (0.3 if n_mod else 0) + 0.5 + h_bottom + h_foot
    fig = plt.figure(figsize=(W, H))
    L_, R_ = 1.95 / W, 1 - 0.3 / W

    def yfrac(top_in, h_in):  # axes rect from inches below the top
        return 1 - (top_in + h_in) / H, h_in / H

    title_size = min(15.0, 15.0 * 66 / len(title))  # a longer title on one line still: wrapped, it met the subtitle
    fig.text(0.5 / W, 1 - 0.18 / H, title, fontsize=title_size, fontweight="bold", va="top", ha="left", color=RC.INK)
    fig.text(0.5 / W, 1 - 0.58 / H, subtitle, fontsize=FONT, va="top", ha="left", color=RC.MUTED)

    # ── main panel ────────────────────────────────────────────────────────────────────────────────────────────────
    y0, hh = yfrac(h_title + h_leg, h_main)
    ax = fig.add_axes([L_, y0, R_ - L_, hh])
    x0 = -TAIL - 0.5 if obs is not None else -0.5
    ax.set_xlim(x0, N - 0.5)
    ax.set_ylim(0, 100)
    order = [F, *range(F)]  # 'no regime' at the bottom
    _stack(ax, np.arange(N), P, order, cols, 0.9)
    if obs is not None:
        od, ofam = obs
        for d, fam in zip(od, ofam):
            i = (RC.parse_date(d) - init).days
            if -TAIL <= i < 0 and fam >= 0:
                ax.add_patch(Rectangle((i - 0.5, 0), 1, 100, facecolor=cols[fam], edgecolor="white", lw=0.6))
        ax.text(
            -TAIL / 2 - 0.5,
            102,
            obs_label,
            ha="center",
            va="bottom",
            fontsize=FONT - 0.5,
            color=RC.INK,
            fontweight="bold",
        )
        ax.axvline(-0.5, color=RC.INK, lw=1.4)
    bi = (boundary - init).days - 0.5 if boundary is not None else None
    near = bi is not None and bi < 9
    ax.text(
        -0.2,
        102,
        "forecast →" + (f"   {RC.season_of_date(boundary)}-season regimes from {boundary:%b %-d}" if near else ""),
        ha="left",
        va="bottom",
        fontsize=FONT - 0.5,
        color=RC.INK,
        fontweight="bold",
    )
    for w0, _ in weeks[1:]:
        if w0 - 1 < N:
            ax.axvline(w0 - 1.5, color="white", lw=2.2, zorder=3)
    for i, (w0, w1) in enumerate(weeks):
        if w0 - 1 < N:
            ax.text(
                (w0 - 1 + min(w1, N) - 1) / 2,
                1.5,
                f"wk {i + 1}" if w1 - w0 == 6 else f"to {w1}",
                ha="center",
                va="bottom",
                fontsize=FONT - 1.5,
                color="#222",
                zorder=4,
                bbox=dict(facecolor="white", alpha=0.7, lw=0, pad=1.2),
            )
    if boundary is not None:
        bi = (boundary - init).days - 0.5
        ax.axvline(bi, color="#111", lw=1.3, ls=(0, (4, 2)), zorder=5)
        s_after = RC.season_of_date(boundary)
        if not near:
            ax.plot([bi, bi], [100, 106], color="#111", lw=1.3, ls=(0, (4, 2)), clip_on=False)
            ax.text(
                bi + 0.25,
                102,
                f"{s_after}-season regimes from {boundary:%b %-d} →",
                ha="left",
                va="bottom",
                fontsize=FONT - 0.5,
                color="#111",
                zorder=6,
                bbox=dict(facecolor="white", lw=0, pad=1.0),
            )
    ticks = [i for i in range(int(np.ceil(x0)), N) if (init + dt.timedelta(days=i)).weekday() == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{init + dt.timedelta(days=i):%b %-d}" for i in ticks], fontsize=FONT - 0.5)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(n_label, fontsize=FONT)
    ax.tick_params(length=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # legend of the families, above the panel
    lx = L_
    ly = 1 - (h_title + 0.05) / H
    colw = (R_ - L_ - 0.02) / per_row
    for j, f in enumerate(items):
        r, c = divmod(j, per_row)
        xx, yy = lx + c * colw, ly - r * 0.3 / H
        fig.patches.append(
            Rectangle(
                (xx, yy - 0.13 / H), 0.22 / W, 0.16 / H, transform=fig.transFigure, facecolor=cols[f], edgecolor="none"
            )
        )
        fig.text(xx + 0.3 / W, yy - 0.05 / H, names[f], fontsize=FONT, va="center", color=RC.INK)
    if minor_note:
        fig.text(lx, ly - n_leg_rows * 0.3 / H - 0.03 / H, minor_note, fontsize=FONT - 1, va="center", color=RC.MUTED)

    # ── the change since the previous run ────────────────────────────────────────────────────────────────────────
    top = h_title + h_leg + h_main + 0.42
    if prev is not None:
        moved = np.full(P.shape, np.nan)
        moved[:, prev[0]] = (P[:, prev[0]] - prev[1]) * 100  # percentage points, on the days both runs cover
        y0, hh = yfrac(top + 0.3, ROW * len(present))
        axp = fig.add_axes([L_, y0, R_ - L_, hh])
        axp.set_xlim(x0, N - 0.5)
        axp.set_ylim(len(present), 0)
        axp.axis("off")
        for r, f in enumerate(present):
            axp.text(-0.8, r + 0.5, names[f], ha="right", va="center", fontsize=FONT - 0.5, color=RC.INK)
            for w0, w1 in weeks:
                v = moved[f, w0 - 1 : w1]
                if 2 * np.isfinite(v).sum() < w1 - w0 + 1:  # less than half the week in common
                    continue
                c = int(np.rint(np.nanmean(v)))
                a = 0.12 + 0.88 * min(abs(c) / 25, 1.0)
                box = (w0 - 1.5 + 0.09, r + 0.07), min(w1, N) - w0 + 1 - 0.18, 0.86
                fill = dict(facecolor=cols[f], alpha=a, lw=0) if c > 0 else dict(facecolor="white", lw=0)
                axp.add_patch(Rectangle(*box, **fill))
                if c < 0:
                    axp.add_patch(Rectangle(*box, facecolor="none", edgecolor=cols[f], lw=0.8 + 1.6 * a))
                axp.text(
                    box[0][0] + box[1] / 2,
                    r + 0.5,
                    f"▲ +{c}" if c > 0 else f"▼ −{-c}" if c < 0 else "0",
                    ha="center",
                    va="center",
                    fontsize=FONT,
                    fontweight="bold" if c else "normal",
                    color=_ink_on(cols[f], a) if c > 0 else RC.INK if c else RC.MUTED,
                )
        fig.text(
            L_,
            1 - (top + 0.14) / H,
            f"Change since the {prev_label}, weekly mean in percentage points",
            fontsize=FONT - 0.5,
            va="center",
            ha="left",
            color=RC.INK,
            fontweight="bold",
        )
        top += h_prev

    # ── model agreement ───────────────────────────────────────────────────────────────────────────────────────────
    if n_mod:
        y0, hh = yfrac(top, h_agree)
        axa = fig.add_axes([L_, y0, R_ - L_, hh])
        axa.set_xlim(x0, N - 0.5)
        axa.set_ylim(n_mod, -0.9)
        axa.text(
            x0,
            -0.55,
            "Model agreement: each model's most likely regime, shaded by its probability",
            fontsize=FONT - 0.5,
            va="center",
            ha="left",
            color=RC.INK,
            fontweight="bold",
        )
        for r, (lab, Pm) in enumerate(models):
            for i in range(min(N, Pm.shape[1])):
                col = Pm[:, i]
                if not np.isfinite(col).all():
                    continue
                f = int(np.argmax(col))
                a = float(np.clip(0.15 + 0.85 * (col[f] - 0.2) / 0.6, 0.15, 1.0))
                axa.add_patch(Rectangle((i - 0.5, r + 0.08), 1, 0.84, facecolor=cols[f], alpha=a, lw=0))
            axa.text(x0 - 0.3, r + 0.5, lab, ha="right", va="center", fontsize=FONT - 0.5, color=RC.INK)
        for w0, _ in weeks[1:]:
            axa.axvline(w0 - 1.5, color="white", lw=2.2)
        if boundary is not None:
            axa.axvline((boundary - init).days - 0.5, color="#111", lw=1.1, ls=(0, (4, 2)))
        axa.axis("off")
        top += h_agree + 0.3

    # ── weekly heat-grid ──────────────────────────────────────────────────────────────────────────────────────────
    top += 0.1
    y0, hh = yfrac(top, h_bottom)
    axg = fig.add_axes([L_ + 0.35 / W, y0, (0.5 if skills else R_) - L_ - 0.25 / W, hh])
    wk = RC.weekly(P, weeks)
    wk_models = [RC.weekly(Pm, weeks) for _, Pm in (models or [])]
    rows = [f for f in present if f != F] + [F]
    nW = len(wk)
    axg.set_xlim(0, nW)
    axg.set_ylim(len(rows) + (1.75 if wk_models else 1.25), 0)
    axg.axis("off")
    sig = {}
    for s in skills or []:
        for w in s["sectors"][sk]["weeks"]:
            sig.setdefault(w["w0"], []).append(w["skilful"])
    for c, w in enumerate(wk):
        d0 = init + dt.timedelta(days=w["w0"] - 1)
        d1 = init + dt.timedelta(days=w["w0"] - 2 + w["ndays"])
        axg.text(
            c + 0.5,
            0.14,
            f"Week {c + 1}" if w["w1"] - w["w0"] == 6 else f"Days {w['w0']}–{w['w1']}",
            ha="center",
            va="bottom",
            fontsize=FONT - 1.5,
            fontweight="bold",
            color=RC.INK,
        )
        # a week's dates take two lines: on one, neighbouring weeks ran together ("Oct 22–28Oct 29–Nov 4")
        axg.text(
            c + 0.5,
            0.18,
            f"{d0:%b %-d}–\n{d1:%b %-d}",
            ha="center",
            va="top",
            fontsize=FONT - 1.5,
            color=RC.MUTED,
            linespacing=1.0,
        )
        ok = sig.get(w["w0"])
        skilful = ok is not None and any(ok)
        hatched = ok is not None and not skilful
        best = int(np.argmax(w["p"]))
        for r, f in enumerate(rows):
            p = w["p"][f]
            a = 0.06 + 0.9 * min(p / 0.6, 1.0)
            axg.add_patch(Rectangle((c + 0.03, r + 1.03), 0.94, 0.94, facecolor=cols[f], alpha=a, lw=0))
            if f == best:
                axg.add_patch(Rectangle((c + 0.03, r + 1.03), 0.94, 0.94, facecolor="none", edgecolor="#111", lw=1.6))
            if hatched:
                axg.add_patch(
                    Rectangle(
                        (c + 0.03, r + 1.03), 0.94, 0.94, facecolor="none", edgecolor="#8a8680", hatch="////", lw=0
                    )
                )
            ink = _ink_on(cols[f], a)
            n0 = len(axg.texts)
            rng = ""
            if wk_models:
                vals = [m[c]["p"][f] for m in wk_models if c < len(m) and m[c]["w0"] == w["w0"]]
                if len(vals) > 1:
                    rng = f"{min(vals) * 100:.0f}–{max(vals) * 100:.0f}"
            vw = next((v for v in (vs_clim or []) if v["w0"] == w["w0"]), None)
            if vw is None:
                axg.text(
                    c + 0.5,
                    r + 1.5 - (0.12 if rng else 0),
                    f"{p * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=FONT + 1,
                    fontweight="bold",
                    color=ink,
                )
                if rng:
                    axg.text(c + 0.5, r + 1.78, rng, ha="center", va="center", fontsize=FONT - 2.5, color=ink)
            else:  # percent / model range / forecast minus normal (2026-10-12)
                axg.text(
                    c + 0.5,
                    r + (1.33 if rng else 1.4),
                    f"{p * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=FONT + 1,
                    fontweight="bold",
                    color=ink,
                )
                if rng:
                    axg.text(c + 0.5, r + 1.6, rng, ha="center", va="center", fontsize=FONT - 2.5, color=ink)
                dv, cv = vw["dev"][f] * 100, vw["clim"][f] * 100
                normal = "" if rng else f" vs {cv:.0f}"  # beside the skill panel the cells are too narrow for both
                txt = (
                    f"{'+' if dv > 0 else '−'}{abs(dv):.0f}{normal}"
                    if vw["sig"][f] and round(abs(dv)) >= 1
                    else "n.s." + ("" if rng else f" · {cv:.0f}")
                )
                axg.text(
                    c + 0.5,
                    r + (1.82 if rng else 1.72),
                    txt,
                    ha="center",
                    va="center",
                    fontsize=FONT - 2.3,
                    color=ink,
                    fontweight="bold" if vw["sig"][f] else "normal",
                )
            if hatched:  # the hatching stops short of the cell's figures
                house.halo(*axg.texts[n0:], colour=tuple(_blend(cols[f], a)), width=2.0)
        foot = ("skill ✓" if skilful else "n.s.") if ok is not None else ""
        if wk_models:
            tops = [int(np.argmax(m[c]["p"])) for m in wk_models if c < len(m) and m[c]["w0"] == w["w0"]]
            foot += f"\n{sum(t == best for t in tops)}/{len(tops)} agree"
        axg.text(
            c + 0.5,
            len(rows) + 1.08,
            foot,
            ha="center",
            va="top",
            fontsize=FONT - 2,
            color=RC.INK if skilful else RC.MUTED,
            linespacing=1.15,
        )
    for r, f in enumerate(rows):
        axg.text(-0.08, r + 1.5, names[f], ha="right", va="center", fontsize=FONT - 0.5, color=RC.INK, wrap=True)
    hdr = "Weekly regime\nprobability" + (
        "\n(small: model range;\nminus the normal)"
        if wk_models and vs_clim
        else "\n(small: model range)"
        if wk_models
        else "\n(small: vs 1991–2020\nnormal)"
        if vs_clim
        else ""
    )
    axg.text(-0.08, 0.95, hdr, ha="right", va="bottom", fontsize=FONT - 0.5, color=RC.INK, fontweight="bold")

    # ── hindcast skill strip ──────────────────────────────────────────────────────────────────────────────────────
    if skills:
        axs = fig.add_axes([0.605, y0 + 0.32 / H, R_ - 0.605, hh - 0.62 / H])
        base = None
        for s in skills:
            e = s["sectors"][sk]
            d_ = np.array(e["day"])
            col = SKILL_COLORS.get(s["model"], "#16335c")
            axs.fill_between(d_, np.array(e["hit_lo"]) * 100, np.array(e["hit_hi"]) * 100, color=col, alpha=0.16, lw=0)
            axs.plot(
                d_,
                np.array(e["hit"]) * 100,
                color=col,
                lw=2.0,
                label=f"{s['label'].split(' ')[0]} (n = {s['n_starts']} starts)",
            )
            if base is None:
                base = e
        d_ = np.array(base["day"])
        axs.plot(d_, np.array(base["persistence"]) * 100, color="#6f6b64", lw=1.4, ls="--", label="persistence")
        axs.plot(d_, np.array(base["clim"]) * 100, color="#b4453c", lw=1.3, ls=":", label="climatology (most common)")
        axs.set_xlim(1, max(len(base["day"]), 15))
        axs.set_ylim(0, 100)
        axs.set_xlabel("forecast day", fontsize=FONT - 0.5)
        axs.set_ylabel("regime correct (%)", fontsize=FONT - 0.5)
        axs.grid(alpha=0.25, lw=0.5)
        axs.legend(fontsize=FONT - 2.5, loc="upper right", frameon=True, framealpha=0.9)
        axs.set_title(
            "Hindcast skill, starts within ±45 days of this date\nshaded: 95% interval (bootstrap by year)",
            fontsize=FONT - 1,
            loc="left",
            color=RC.INK,
        )
        for sp in ("top", "right"):
            axs.spines[sp].set_visible(False)
        axs.tick_params(labelsize=FONT - 1.5)
    if footer:
        fig.text(0.5 / W, 0.08 / H, body, fontsize=FONT - 2.5, color=RC.MUTED, va="bottom", ha="left")
    fig.savefig(out, dpi=dpi, facecolor="white", pil_kwargs={"quality": 90, "method": 6})
    plt.close(fig)
    return out
