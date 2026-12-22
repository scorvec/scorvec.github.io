"""The teleconnection board of the extended-range page: every index on one chart, a row an index and a column a day - the
observed days, then the forecast's ensemble mean - in seasonal standard deviations.

A forecast day is drawn at full strength only where the members agree on the sign of the index (a two-sided sign test
at 5 %); elsewhere it is faded, so that a colour which is only the mean of members pulling both ways does not read as a
signal. The plume of one index, with every percentile band, is that index's own figure.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

import house

LIMIT = 2.5  # the colour scale's end, seasonal sd
NEUTRAL = 0.5  # |index| below this is the neutral band of the plumes
FADE = 0.3  # opacity of a forecast day whose members do not agree on the sign


def short(sid: str) -> str:
    """An index's label on the board."""
    return {"epnp": "EP/NP", "eawr": "EA/WR", "nam100": "NAM 100"}.get(sid, sid.upper())


def _day(x) -> dt.date:
    return x.date() if hasattr(x, "date") else x


def agree(M) -> np.ndarray:
    """(days, members) -> True on the days when the members' signs differ from a coin toss at 5 % (two-sided sign
    test, normal approximation with continuity correction; the members that are exactly zero or missing left out)."""
    M = np.asarray(M, float)
    pos, neg = (M > 0).sum(1), (M < 0).sum(1)
    n = pos + neg
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (np.abs(pos - neg) - 1.0) / np.sqrt(n)
    return (n >= 6) & (z >= 1.96)


def figure(title: str, rows: list, base, note: str, tail_days: int = 30):
    """``rows``: one (short label, name, observed (dates, values) or None, forecast (dates, members by day)) per index.
    ``base``: the run's first valid day. Returns the figure."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    base = _day(base)
    days = [base + dt.timedelta(days=i) for i in range(-tail_days, max(len(r[3][0]) for r in rows))]
    col = {d: i for i, d in enumerate(days)}
    n, nd = len(rows), len(days)
    V = np.full((n, nd), np.nan)
    solid = np.ones((n, nd), bool)
    for i, (_short, _name, obs, (ft, members)) in enumerate(rows):
        if obs is not None:
            for d, v in zip(obs[0], obs[1]):
                if _day(d) in col and _day(d) < base:
                    V[i, col[_day(d)]] = v
        M = np.asarray(members, float)
        ok = agree(M)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(M, 1)
        for k, d in enumerate(ft):
            if _day(d) in col:
                V[i, col[_day(d)]] = mean[k]
                solid[i, col[_day(d)]] = ok[k]

    cmap, norm = plt.get_cmap("RdBu_r"), Normalize(-LIMIT, LIMIT)
    rgba = cmap(norm(np.clip(V, -LIMIT, LIMIT)))
    rgba[..., 3] = np.where(solid, 1.0, FADE)
    rgba[~np.isfinite(V)] = (0.93, 0.92, 0.9, 1.0)  # no value: the panel's own grey

    fig = plt.figure(figsize=(13.0, 0.4 * n + 1.95))
    top, bottom = 1 - 0.8 / fig.get_figheight(), 1.05 / fig.get_figheight()
    ax = fig.add_axes([0.2, bottom, 0.775, top - bottom])
    ax.imshow(rgba, aspect="auto", interpolation="nearest", extent=(-0.5, nd - 0.5, n - 0.5, -0.5))
    for i in range(1, n):
        ax.axhline(i - 0.5, color="white", lw=1.6)
    x0 = tail_days - 0.5
    ax.axvline(x0, color=house.INK, lw=1.6)
    ahead = nd - tail_days  # forecast days
    for w in range(1, (ahead - 1) // 7 + 1):
        ax.axvline(x0 + 7 * w, color="white", lw=1.2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows], fontweight="bold", color=house.INK)
    ax.tick_params(axis="y", length=0, pad=6)
    for i, (_short, name, *_rest) in enumerate(rows):
        ax.text(
            -0.075, i, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9, color=house.MUTED
        )
    ticks = [i for i, d in enumerate(days) if (d - base).days % 7 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{days[i]:%b %-d}" for i in ticks])
    ax.tick_params(axis="x", length=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(x0 - 0.6, -0.72, "observed", ha="right", va="bottom", fontsize=9.5, color=house.INK2)
    for w in range((ahead - 1) // 7 + 1):
        width = min(7, ahead - 7 * w)
        if width > 3:
            ax.text(
                x0 + 7 * w + width / 2,
                -0.72,
                f"week {w + 1}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color=house.INK2,
            )

    cax = fig.add_axes([0.2, 0.52 / fig.get_figheight(), 0.3, 0.13 / fig.get_figheight()])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-2, -1, -NEUTRAL, NEUTRAL, 1, 2])
    cb.ax.tick_params(labelsize=9, length=2)
    cb.outline.set_visible(False)
    fig.text(0.51, 0.585 / fig.get_figheight(), "seasonal sd", ha="left", va="center", fontsize=9.5, color=house.INK2)
    fig.text(
        0.975,
        0.585 / fig.get_figheight(),
        "faded: the members do not agree on the sign (sign test, 5 %)",
        ha="right",
        va="center",
        fontsize=9.5,
        color=house.INK2,
    )
    fig.text(0.2, 0.1 / fig.get_figheight(), note, ha="left", va="bottom", fontsize=8.6, color=house.MUTED)
    fig.text(0.012, 1 - 0.16 / fig.get_figheight(), title, ha="left", va="top", fontsize=14, fontweight="bold")
    return fig
