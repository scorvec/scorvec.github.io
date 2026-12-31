"""The extended-range page's teleconnections run to run: how each index's forecast for the same days has moved.

  <prefix>_telecon_runs.webp        every main index: the change of each week's mean since the run before and since the
                                    run about a week earlier, over the days that both runs hold
  <prefix>_telecon_runs_<id>.webp   one index: the last SHOW runs' ensemble means by valid date, and each run's mean over
                                    the newest run's weeks
  ..._tall.webp                     the same for phones

A change is drawn at full strength only where the two runs' members differ by more than chance (Welch's test on the
members' weekly means, the false-discovery rate held at FDR over every index, week and earlier run), so an index's own
figure and the board agree.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import NamedTuple

import numpy as np

import house

SHOW = 8  # runs drawn
WEEK = 7  # days back to the run of the second comparison
FEWEST = 4  # days of a week that a run must hold
FDR = 0.10
FADE = 0.25  # opacity of a change within chance
LIMIT = {"change": 1.0, "level": 2.0}  # the colour scales' ends, seasonal sd
NEUTRAL = 0.5


class Run(NamedTuple):
    init: dt.date
    days: np.ndarray  # datetime64[D], the valid days
    members: np.ndarray  # (day, member), seasonal sd


def run(init: dt.date, days, members) -> Run:
    return Run(init, np.array([np.datetime64(d, "D") for d in days]), np.asarray(members, float))


def history(folder: Path, prefix: str, newest: dict, lead0: int = 0) -> dict:
    """{id: [Run, oldest first]}: `newest` {id: Run} after the earlier runs of <folder>/<prefix>_telecon_<YYYYMMDD>.npz
    ({id: (day, member)}, the first day `lead0` days after the start)."""
    out, stem = {k: [] for k in newest}, f"{prefix}_telecon_"
    start = max(r.init for r in newest.values())
    for p in sorted(folder.glob(f"{stem}{'[0-9]' * 8}.npz")):
        init = dt.datetime.strptime(p.stem.removeprefix(stem), "%Y%m%d").date()
        if init >= start:
            continue
        with np.load(p, allow_pickle=False) as z:
            for k in out.keys() & set(z.files):
                out[k].append(run(init, [init + dt.timedelta(days=lead0 + i) for i in range(len(z[k]))], z[k]))
    return {k: [*runs, newest[k]][-SHOW:] for k, runs in out.items()}


def dates(history: dict) -> list[str]:
    """The starts of the runs drawn, oldest first."""
    return sorted({f"{r.init:%Y%m%d}" for runs in history.values() for r in runs})


def held(r: Run, week: tuple) -> np.ndarray:
    """The days of a week (first, last) on which every member of the run has the index."""
    ok = np.isfinite(r.members).all(1) & (r.days >= np.datetime64(week[0])) & (r.days <= np.datetime64(week[1]))
    return r.days[ok]


def mean(r: Run, days: np.ndarray) -> np.ndarray | None:
    """Each member's mean over the days, None with fewer than FEWEST of them."""
    return r.members[np.isin(r.days, days)].mean(0) if len(days) >= FEWEST else None


def change(new: Run, old: Run, week: tuple) -> tuple[float, float]:
    """(the change of the week's mean over the days both runs hold, its p value), NaN where they share too few."""
    from scipy.stats import ttest_ind

    both = np.intersect1d(held(new, week), held(old, week))
    a, b = mean(new, both), mean(old, both)
    if a is None or b is None:
        return np.nan, np.nan
    return float(a.mean() - b.mean()), float(ttest_ind(a, b, equal_var=False).pvalue)


def passed(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg at FDR over the finite p values."""
    out, ok = np.zeros(p.shape, bool), np.isfinite(p)
    q = np.sort(p[ok])
    below = np.flatnonzero(q <= FDR * np.arange(1, len(q) + 1) / max(len(q), 1))
    if len(below):
        out[ok] = p[ok] <= q[below[-1]]
    return out


def earlier(runs: list[Run]) -> list[Run]:
    """The runs the newest is compared with: the one before it and, where there is another, the one nearest WEEK days
    back."""
    new, old = runs[-1], runs[:-1]
    if not old:
        return []
    back = min(old, key=lambda r: abs((new.init - r.init).days - WEEK))
    return [old[-1]] if back is old[-1] else [old[-1], back]


def changes(history: dict, weeks: list[tuple]) -> dict:
    """{id: (earlier runs, change (run, week), more than chance (run, week))}."""
    old = {k: earlier(runs) for k, runs in history.items()}
    x = {k: np.array([[change(history[k][-1], r, w) for w in weeks] for r in o]).reshape(-1, len(weeks), 2) for k, o in old.items()}  # fmt: skip
    ends = np.cumsum([v[..., 1].size for v in x.values()])[:-1]
    sure = np.split(passed(np.concatenate([v[..., 1].ravel() for v in x.values()])), ends)
    return {k: (old[k], x[k][..., 0], s.reshape(-1, len(weeks))) for k, s in zip(x, sure)}


def _name(r: Run) -> str:
    return f"{r.init:%-d %b}"


def _weeks(weeks: list[tuple]) -> list[str]:
    return [f"week {k + 1}\n{a:%-d %b}" for k, (a, _) in enumerate(weeks)]


def _cells(ax, x: np.ndarray, solid: np.ndarray, limit: float, text, size: float) -> None:
    """A table of coloured cells: `text(i, j)` in each, faded where not `solid`."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    rgba = plt.get_cmap("RdBu_r")(Normalize(-limit, limit)(np.clip(np.nan_to_num(x), -limit, limit)))
    rgba[..., 3] = np.where(solid, 0.9, FADE)
    rgba[~np.isfinite(x)] = (0.93, 0.92, 0.9, 1.0)
    n, m = x.shape
    ax.imshow(rgba, aspect="auto", interpolation="nearest", extent=(-0.5, m - 0.5, n - 0.5, -0.5))
    ax.set_xticks(np.arange(m + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(False, which="major")
    ax.grid(True, which="minor", color=house.PAPER, lw=1.8)
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    for i, j in zip(*np.nonzero(np.isfinite(x))):
        dark = solid[i, j] and abs(x[i, j]) > 0.62 * limit
        colour = "white" if dark else house.INK if solid[i, j] else house.MUTED
        ax.text(j, i, text(i, j), ha="center", va="center", fontsize=size, color=colour, fontweight="bold" if solid[i, j] else "normal")  # fmt: skip


def signed(x: float) -> str:
    return f"{round(x, 1) + 0.0:+.1f}".replace("-", "−")


def one(name: str, model: str, colour: str, runs: list[Run], moved: tuple, observed, weeks: list[tuple], tall: bool = False):  # fmt: skip
    """The figure of one index: the runs by valid date over their weekly means."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    new = runs[-1]
    pale = [np.array(to_rgb(colour)) * (1 - w) + w for w in np.linspace(0.75, 0, len(runs))]
    fig = plt.figure(figsize=(6.4, 10.6) if tall else (12.4, 9.4), dpi=112, facecolor=house.PAPER)
    left, width = (0.15, 0.82) if tall else (0.1, 0.875)
    ax = fig.add_axes([left, 0.585, width, 0.285])
    ax.axhspan(-NEUTRAL, NEUTRAL, color="#000", alpha=0.045, lw=0)
    ax.axhline(0, color=house.MUTED, lw=1)
    ax.fill_between(new.days, *np.nanpercentile(new.members, (10, 90), axis=1), color=colour, alpha=0.15, lw=0)
    for r, c in zip(runs, pale):
        ax.plot(r.days, np.nanmean(r.members, 1), color=c, lw=3.4 if r is new else 1.7, label=_name(r))
    since = np.datetime64(runs[0].init - dt.timedelta(days=10))
    if observed is not None and len(observed[0]):
        t = np.array([np.datetime64(d, "D") for d in observed[0]])
        ax.plot(t[t >= since], np.asarray(observed[1], float)[t >= since], color=house.INK, lw=2.4, label="observed")
    ax.set_xlim(since, new.days[-1])
    top = 1.05 * max(1.5, *(np.abs(ax.get_ylim())))
    ax.set_ylim(-top, top)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=14 if tall else 7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.set_ylabel("seasonal sd")
    ax.set_title("Each run's ensemble mean, by the day it is for", loc="left", fontweight="bold", fontsize=12)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(left + width / 2, 0.552), ncols=3 if tall else 9,
               frameon=False, fontsize=10.5, handlelength=1.6, columnspacing=1.3)  # fmt: skip

    level = np.full((len(runs), len(weeks)), np.nan)
    for i, r in enumerate(runs[::-1]):
        for j, w in enumerate(weeks):
            m = mean(r, held(r, w))
            level[i, j] = np.nan if m is None else m.mean()
    old, diff, sure = moved
    size = 10.5 if tall else 12
    low, gap = 0.075 if tall else 0.07, 0.035
    each = (0.385 - 0.035 * tall - gap) / (len(runs) + len(old))
    table = fig.add_axes([left, low + gap + each * len(old), width, each * len(runs)])
    _cells(table, level, np.ones_like(level, bool), LIMIT["level"], lambda i, j: signed(level[i, j]), size)
    table.set_xticks(range(len(weeks)), _weeks(weeks), fontsize=9 if tall else 10.5)
    table.set_yticks(range(len(runs)), [_name(r) for r in runs[::-1]], fontsize=size - 0.5)
    if old:
        rows = fig.add_axes([left, low, width, each * len(old)])
        _cells(rows, diff, sure, LIMIT["change"], lambda i, j: signed(diff[i, j]), size)
        rows.set_xticks([])
        rows.set_yticks(range(len(old)), [f"vs {_name(r)}" for r in old], fontsize=size - 0.5)
    fig.text(left, 0.018 if tall else 0.03, "Rows: runs, the newest on top, then the newest against two earlier ones." + ("\n" if tall else " ") + "Faded: within chance.", fontsize=10, color=house.INK2)  # fmt: skip
    _head(fig, f"{name}, run to run", f"{model}, {len(runs)} runs to {new.init:%-d %b %Y}. Band: the newest run's members, 10–90\u00a0%.", tall)  # fmt: skip
    return fig


def board(rows: list[tuple], moved: list[tuple], model: str, weeks: list[tuple], tall: bool = False):
    """Every index (label, runs), with its entry of `changes`: each week's change since the earlier runs, and where the newest has it. None with one
    run only."""
    import matplotlib.pyplot as plt

    new, old = rows[0][1][-1], moved[0][0]
    if not old:
        return None
    n, m = len(rows), len(weeks)
    x, sure = np.full((len(old), n, m), np.nan), np.zeros((len(old), n, m), bool)
    now = np.full((n, m), np.nan)
    for i, (_, runs) in enumerate(rows):
        for j, w in enumerate(weeks):
            v = mean(runs[-1], held(runs[-1], w))
            now[i, j] = np.nan if v is None else v.mean()
        at = {r.init: a for a, r in enumerate(moved[i][0])}
        for k, r in enumerate(old):
            if r.init in at:
                x[k, i], sure[k, i] = moved[i][1][at[r.init]], moved[i][2][at[r.init]]
    fig = plt.figure(figsize=(6.6, 2.2 + 0.86 * n) if tall else (15.0, 2.3 + 0.5 * n), dpi=112, facecolor=house.PAPER)
    high = fig.get_figheight()
    head, foot, gap = 1.75 / high, 0.45 / high, 1.0 / high
    for k, r in enumerate(old):
        if tall:
            h = (1 - head - foot - gap * (len(old) - 1)) / len(old)
            box = [0.16, 1 - head - h - k * (h + gap), 0.82, h]
        else:
            box = [0.065 + k * 0.47, foot, 0.445 if len(old) > 1 else 0.915, 1 - head - foot]
        ax = fig.add_axes(box)
        d = x[k]
        _cells(ax, d, sure[k], LIMIT["change"], lambda i, j, d=d: f"{signed(d[i, j])}\n({signed(now[i, j])})", 8.6 if tall else 9.6)  # fmt: skip
        ax.set_xticks(range(m), _weeks(weeks), fontsize=9 if tall else 10)
        ax.set_yticks(range(n), [label for label, _ in rows] if tall or not k else [""] * n, fontweight="bold")
        ax.set_title(f"Change since the {_name(r)} run", loc="left", fontweight="bold", fontsize=12.5, pad=8)
    _head(
        fig, "Teleconnections, run to run",
        f"{model}, run of {new.init:%-d %b %Y}. Change of each week's mean, seasonal sd (in brackets: its value now). Faded: within chance.",
        tall,
    )  # fmt: skip
    return fig


def _head(fig, title: str, sub: str, tall: bool) -> None:
    import textwrap

    high = fig.get_figheight()
    fig.text(0.02, 1 - 0.14 / high, textwrap.fill(title, 38) if tall else title, fontsize=15 if tall else 17, fontweight="bold", va="top")  # fmt: skip
    down = 0.14 + (0.3 if tall else 0.36) * (1 + (tall and len(title) > 38))
    fig.text(0.02, 1 - down / high, textwrap.fill(sub, 66) if tall else sub, fontsize=10.5 if tall else 12, color=house.INK2, va="top", linespacing=1.35)  # fmt: skip


def draw(prefix: str, model: str, colour: str, names: dict, main: list[str], labels, history: dict, observed: dict, weeks: list[tuple], out: Path) -> None:  # fmt: skip
    """Every figure. `names` {id: its name}, `main` the ids on the board, `labels(id)` their labels there, `history`
    {id: [Run, oldest first]}, `observed` {id: (days, values)}, `weeks` [(first day, last day)] of the newest run."""
    import matplotlib.pyplot as plt

    house.apply()
    moved = changes(history, weeks)

    on = [k for k in main if k in history]

    def save(fig, name: str) -> None:
        fig.savefig(out / f"{prefix}_telecon_{name}.webp", dpi=112, facecolor=house.PAPER, pil_kwargs={"quality": 88, "method": 6})  # fmt: skip
        plt.close(fig)

    for tall in (False, True):
        end = "_tall" if tall else ""
        for k, runs in history.items():
            save(one(names[k], model, colour, runs, moved[k], observed.get(k), weeks, tall), f"runs_{k}{end}")
        fig = board([(labels(k), history[k]) for k in on], [moved[k] for k in on], model, weeks, tall)
        if fig is not None:
            save(fig, f"runs{end}")
    print(f"  {prefix}_telecon_runs*.webp: {len(history)} indices, {max(map(len, history.values()))} runs", flush=True)
