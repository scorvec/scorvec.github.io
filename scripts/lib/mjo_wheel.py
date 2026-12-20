"""The MJO phase figure every ensemble's page shares: the Wheeler-Hendon wheel beside the same forecast unrolled in
time.

Left, the wheel: each octant tinted its phase's colour, its region named on the frame, the observed track in ink and
each ensemble's mean track in its model colour with a numbered bead on the days of ``beads``; around a bead, the
members' positions that day and the ellipse that holds half of them. Right, against the date: the members' amplitude
(median, half and four fifths of them) and, per ensemble, the share of members in each phase, in the wheel's colours,
grey below amplitude 1. The observed days fill their column with the one phase they were in.

    mjo_wheel.figure("GEFS", obs=(dates, r1, r2), tracks=[{"key": "gefs", "label": "GEFS", "t": valid, "m1": m1,
                     "m2": m2}], out=path)
"""

import numpy as np
import pandas as pd

import house
from palette import MODEL, ROLE

# a hue per region, the lighter shade for the phase the MJO enters it by
PHASE = {
    8: "#b9a3d8",
    1: "#7d5fb0",
    2: "#86b8e2",
    3: "#2f76b8",
    4: "#86c9a6",
    5: "#2e8f62",
    6: "#f1ba68",
    7: "#d9822b",
}
QUIET = "#d9d6cf"  # amplitude below 1: no MJO
FRAME = {1: "#6a4f9c", 3: "#2a6aa6", 5: "#2a7f58", 7: "#bf6f1f"}  # a region's side of the frame, by its second phase
REGIONS = [  # name, its two phases, the frame's side
    ("Western Hemisphere and Africa", (8, 1), "left"),
    ("Indian Ocean", (2, 3), "bottom"),
    ("Maritime Continent", (4, 5), "right"),
    ("Western Pacific", (6, 7), "top"),
]
SIDE = 21  # observed days on the right-hand panels
HALF = 1.1774  # Mahalanobis radius holding half of a bivariate normal: sqrt(2 ln 2)


def phase(r1, r2):
    """The phase (1-8) of each point, 0 where its amplitude is below 1."""
    p = np.floor(((np.degrees(np.arctan2(r2, r1)) + 180.0) % 360.0) / 45.0).astype(int) % 8 + 1
    return np.where(np.hypot(r1, r2) >= 1.0, p, 0)


def beads(last: float) -> list[int]:
    """The lead days that carry a bead: every fifth to day 15, every seventh on a longer run."""
    return [d for d in ((5, 10, 15) if last <= 16 else (7, 14, 21, 28, 35)) if d <= last + 0.01]


def _mean(tr) -> tuple[np.ndarray, np.ndarray]:
    """A track's ensemble mean, its first point replaced by ``first`` where given (the analysis itself)."""
    a, b = np.nanmean(tr["m1"], 0), np.nanmean(tr["m2"], 0)
    if tr.get("first") is not None:
        a[0], b[0] = tr["first"]
    return a, b


def _lead(tr) -> np.ndarray:
    """A track's lead days: ``lead`` where given, else 1, 2, ..."""
    return np.asarray(tr["lead"], float) if "lead" in tr else np.arange(1.0, tr["m1"].shape[1] + 1)


def _marks(tr) -> list[int]:
    """The positions along a track of its beads' days."""
    L = _lead(tr)
    return [int(np.argmin(np.abs(L - d))) for d in beads(L[-1])]


def _wheel(ax, lim: float) -> None:
    from matplotlib.patches import Circle, Polygon

    band = 0.085 * lim
    ax.set_aspect("equal")
    ax.set_xlim(-lim - band, lim + band)
    ax.set_ylim(-lim - band, lim + band)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    for p, colour in PHASE.items():  # octant p spans 45 degrees from 180 + 45 (p - 1)
        a0 = np.radians(180 + 45 * (p - 1))
        a1 = a0 + np.pi / 4
        k0, k1 = (lim / max(abs(np.cos(a)), abs(np.sin(a))) for a in (a0, a1))
        ax.add_patch(
            Polygon(
                [(0, 0), (k0 * np.cos(a0), k0 * np.sin(a0)), (k1 * np.cos(a1), k1 * np.sin(a1))],
                fc=colour,
                ec="none",
                alpha=0.17,
                zorder=0,
            )
        )
        mid = (a0 + a1) / 2
        ax.text(
            0.87 * lim * np.cos(mid),
            0.87 * lim * np.sin(mid),
            str(p),
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="white" if p in (1, 3, 5, 7) else house.INK,
            bbox=dict(boxstyle="circle,pad=0.28", fc=colour, ec="none"),
            zorder=2,
        )
    for a in range(0, 360, 45):
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        k = lim / max(abs(c), abs(s))
        ax.plot([c, k * c], [s, k * s], color="white", lw=1.6, zorder=1)
    ax.add_patch(Circle((0, 0), 1, fc="white", ec=house.MUTED, lw=1.1, zorder=1))
    th = np.linspace(0, 2 * np.pi, 361)
    for r in range(2, int(np.ceil(lim * 1.42))):
        ax.plot(r * np.cos(th), r * np.sin(th), color="white", lw=1.1, zorder=1, clip_on=True)
        if r <= lim:
            ax.text(r + 0.04, 0.04, str(r), fontsize=8.5, color=house.MUTED, ha="left", va="bottom", zorder=2)
    ax.text(1.04, 0.04, "1", fontsize=8.5, color=house.MUTED, ha="left", va="bottom", zorder=2)
    out = lim + band
    for name, (_, p), side in REGIONS:  # the frame: one side per region, the corners cut on the diagonals
        q = {
            "left": [(-lim, -lim), (-out, -out), (-out, out), (-lim, lim)],
            "bottom": [(-lim, -lim), (-out, -out), (out, -out), (lim, -lim)],
            "right": [(lim, -lim), (out, -out), (out, out), (lim, lim)],
            "top": [(-lim, lim), (-out, out), (out, out), (lim, lim)],
        }[side]
        ax.add_patch(Polygon(q, fc=FRAME[p], ec="none", zorder=3, clip_on=False))
        m = lim + band / 2
        xy, rot = {"left": ((-m, 0), 90), "bottom": ((0, -m), 0), "right": ((m, 0), -90), "top": ((0, m), 0)}[side]
        ax.text(
            *xy, name, ha="center", va="center", rotation=rot, fontsize=10.5, fontweight="bold", color="white", zorder=4
        )
    ax.text(lim - 0.06, -0.05, "RMM1", ha="right", va="top", fontsize=8.5, color=house.MUTED, zorder=2)
    ax.text(-0.05, lim - 0.06, "RMM2", ha="right", va="top", fontsize=8.5, color=house.MUTED, rotation=90, zorder=2)


def _ellipse(ax, a, b, colour) -> None:
    """The ellipse holding half of the members (a bivariate normal's, from their covariance)."""
    from matplotlib.patches import Ellipse

    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return
    w, v = np.linalg.eigh(np.cov(a[ok], b[ok]))
    for kw in (dict(fc=colour, ec="none", alpha=0.10), dict(fc="none", ec=colour, alpha=0.55, lw=1.0)):
        ax.add_patch(
            Ellipse(
                (a[ok].mean(), b[ok].mean()),
                2 * HALF * np.sqrt(max(w[1], 0)),
                2 * HALF * np.sqrt(max(w[0], 0)),
                angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])),
                zorder=5,
                **kw,
            )
        )


def figure(title: str, obs, tracks: list[dict], out, footer=(), warn: str = "", dpi: int = 110, days: int = 40):
    """Draw the figure to ``out``. ``obs``: (dates, r1, r2), one point a day. ``tracks``: one dict per ensemble with
    ``key`` (palette.MODEL), ``label``, ``t`` (valid dates), ``m1``/``m2`` (member x lead), and optionally ``lead``
    (days, else 1, 2, ...), ``first`` (the mean track's first point, where it is the analysis) and ``join`` (False for a
    track that starts on the analysis day and so is not drawn from the observed track's end). ``footer``: lines under
    the panels; ``warn``: a caution under those."""
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    ot = pd.DatetimeIndex(obs[0])[-days:]
    o1, o2 = np.asarray(obs[1], float)[-days:], np.asarray(obs[2], float)[-days:]
    means = [_mean(tr) for tr in tracks]
    reach = max([np.nanmax(np.hypot(o1, o2)) if len(o1) else 0.0] + [np.nanmax(np.hypot(a, b)) for a, b in means])
    lim = float(np.clip(np.ceil(2 * (reach + 0.35)) / 2, 2.5, 4.0))

    n = len(tracks)
    foot = [*footer, *([warn] if warn else [])]
    fh = 0.19 * sum(s.count("\n") + 1 for s in foot) + (0.12 if foot else 0)
    W, wheel, top = 14.6, 8.0, 0.62
    H = wheel + top + fh + 0.12
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.1 / W, (fh + 0.1) / H, wheel / W, wheel / H])
    _wheel(ax, lim)
    fig.text(0.1 / W, 1 - 0.14 / H, title, ha="left", va="top", fontsize=15, fontweight="bold", color=house.INK)

    # the observed track: ink, older days fainter, a date every ten days back from the newest
    avoid_pts = []
    if len(ot) > 1:
        seg = np.stack([np.column_stack([o1[:-1], o2[:-1]]), np.column_stack([o1[1:], o2[1:]])], axis=1)
        fade = np.linspace(0.18, 1.0, len(seg))
        rgb = np.array(plt.matplotlib.colors.to_rgb(ROLE["observed"]))
        ax.add_collection(
            LineCollection(
                seg, colors=[(*rgb, f) for f in fade], linewidths=1.0 + 1.1 * fade, zorder=6, capstyle="round"
            )
        )
        ax.scatter(
            o1[:-1], o2[:-1], s=9, color=[(*rgb, f) for f in np.linspace(0.25, 1.0, len(o1) - 1)], zorder=6, lw=0
        )
    if len(ot):
        ax.scatter(o1[-1], o2[-1], s=150, color=ROLE["observed"], ec="white", lw=1.6, zorder=11)

    for tr, (a, b) in zip(tracks, means):
        colour, L = MODEL[tr["key"]], _lead(tr)
        m1, m2 = np.asarray(tr["m1"], float), np.asarray(tr["m2"], float)
        x, y = a, b
        if tr.get("join", True) and len(ot):
            x, y = np.r_[o1[-1], a], np.r_[o2[-1], b]
        marks = _marks(tr)
        for k in marks:
            _ellipse(ax, m1[:, k], m2[:, k], colour)
            if len(marks) <= 3:  # a short run's few beads: every member that day as well
                ax.scatter(m1[:, k], m2[:, k], s=7, color=colour, alpha=0.4, lw=0, zorder=5)
        ax.plot(
            x,
            y,
            color=colour,
            lw=2.8,
            zorder=8,
            solid_capstyle="round",
            solid_joinstyle="round",
            path_effects=[pe.Stroke(linewidth=4.6, foreground="white"), pe.Normal()],
        )
        ax.scatter(a[marks], b[marks], s=285, color=colour, ec="white", lw=1.3, zorder=9)
        for d, k in zip(beads(L[-1]), marks):
            ax.text(
                a[k],
                b[k],
                str(d),
                ha="center",
                va="center_baseline",
                fontsize=8.5,
                fontweight="bold",
                color="white",
                zorder=10,
            )
        avoid_pts.append((x, y, a[marks], b[marks]))

    # the right-hand column: amplitude, then one row of phase shares per ensemble, over the last SIDE observed days
    import matplotlib.dates as mdates

    left, right = (wheel + 0.95) / W, 1 - 0.2 / W
    bottom, ceil_ = (fh + 0.62) / H, 1 - (top + 0.3) / H
    gap = 0.5 / H
    hs = (ceil_ - bottom - n * gap) / (1.25 + n)
    axa = fig.add_axes([left, ceil_ - 1.25 * hs, right - left, 1.25 * hs])
    st, s1, s2 = ot[-SIDE:], o1[-SIDE:], o2[-SIDE:]
    half = pd.Timedelta(hours=12)
    start = min(pd.DatetimeIndex(tr["t"])[0] for tr in tracks)
    keep = st < start - half / 2  # the observed days before the first forecast day
    st, s1, s2 = st[keep], s1[keep], s2[keep]
    t0 = st[0] if len(st) else start
    t1 = max(pd.DatetimeIndex(tr["t"])[-1] for tr in tracks)
    top_a = 2.4
    axa.axhspan(0, 1, color=QUIET, alpha=0.45, lw=0, zorder=0)
    if len(st):
        axa.plot(st, np.hypot(s1, s2), color=ROLE["observed"], lw=2.0, zorder=5)
        top_a = max(top_a, float(np.hypot(s1, s2).max()) + 0.25)
    for tr in tracks:
        colour, tt = MODEL[tr["key"]], pd.DatetimeIndex(tr["t"])
        amp = np.hypot(np.asarray(tr["m1"], float), np.asarray(tr["m2"], float))
        q = np.nanpercentile(amp, [10, 25, 50, 75, 90], axis=0)
        axa.fill_between(tt, q[0], q[4], color=colour, alpha=0.14, lw=0, zorder=2)
        axa.fill_between(tt, q[1], q[3], color=colour, alpha=0.26, lw=0, zorder=3)
        top_a = max(top_a, float(np.nanmax(q[3])) + 0.25)
        axa.plot(tt, q[2], color=colour, lw=2.2, zorder=4, label=tr["label"])
        axa.scatter(
            tt[_marks(tr)], q[2][_marks(tr)], s=34, color=colour, ec="white", lw=1.0, zorder=5
        )  # the beads' days
    axa.set_ylim(0, min(top_a, 4.5))
    axa.set_xlim(t0 - half, t1 + half)
    axa.set_title(
        "Amplitude: median, half and four fifths of the members",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        color=house.INK,
    )
    axa.text(
        0.006,
        0.5 / axa.get_ylim()[1],
        "below 1: no MJO",
        transform=axa.transAxes,
        ha="left",
        va="center",
        fontsize=9,
        color=house.MUTED,
    )
    axa.tick_params(labelbottom=False, length=0)
    if n > 1:
        axa.legend(loc="upper right", ncol=n, fontsize=10, handlelength=1.4, framealpha=0.85, edgecolor="none")
    axa.grid(axis="y", color="#e6e3dc", lw=0.7)
    axa.set_axisbelow(True)
    for sp in ("top", "right"):
        axa.spines[sp].set_visible(False)

    def number(axs, x, y, p):
        axs.text(
            x,
            y,
            str(p),
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white" if p in (1, 3, 5, 7) else house.INK,
            zorder=3,
        )

    for i, tr in enumerate(tracks):
        axs = fig.add_axes([left, ceil_ - 1.25 * hs - (i + 1) * (hs + gap), right - left, hs], sharex=axa)
        tt = pd.DatetimeIndex(tr["t"])
        ph = phase(np.asarray(tr["m1"], float), np.asarray(tr["m2"], float))
        base = np.zeros(len(tt))
        for p in range(9):
            sh = 100.0 * (ph == p).mean(0)
            axs.bar(tt, sh, 1.0, bottom=base, color=PHASE.get(p, QUIET), ec="white", lw=0.4, zorder=2)
            k = int(np.argmax(sh))
            if p and sh[k] >= 18:  # each phase numbered once, on the day most members are in it
                number(axs, tt[k], base[k] + sh[k] / 2, p)
            base += sh
        if len(st):  # the observed days: the phase each was in, numbered once per spell
            op = phase(s1, s2)
            axs.bar(st, 100.0, 1.0, color=[PHASE.get(p, QUIET) for p in op], ec="white", lw=0.4, zorder=2)
            edges = np.flatnonzero(np.diff(op)) + 1
            for a, b in zip(np.r_[0, edges], np.r_[edges, len(op)]):
                if op[a]:
                    number(axs, st[a] + (st[b - 1] - st[a]) / 2, 50, op[a])
            for x in (axs, axa):
                x.axvline(tt[0] - half, color=house.INK, lw=1.1, zorder=4)
        axs.set_ylim(0, 100)
        axs.set_yticks([0, 50, 100])
        axs.set_yticklabels(["0", "50", "100 %"])
        axs.set_title(
            f"{tr['label']}: share of its {np.asarray(tr['m1']).shape[0]} members in each phase (grey: no MJO)",
            loc="left",
            fontsize=10.5,
            fontweight="bold",
            color=house.INK,
        )
        for sp in ("top", "right", "left"):
            axs.spines[sp].set_visible(False)
        axs.tick_params(axis="y", length=0)
        axs.tick_params(labelbottom=i == n - 1)
        if i == n - 1:
            axs.xaxis.set_major_locator(mdates.DayLocator(interval=7 if (t1 - t0).days > 40 else 5))
            axs.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    if len(st):
        for word, ha in (("observed ", "right"), (" forecast", "left")):
            axa.text(start - half, 0.06, word, ha=ha, va="bottom", fontsize=9, color=house.MUTED, zorder=6)

    # the wheel's dates, on the finished layout: clear of the tracks, the beads and one another
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    avoid = [t.get_window_extent(rend) for t in ax.texts]
    for x, y, bx, by in avoid_pts:
        fine = np.linspace(0, len(x) - 1, 6 * len(x))
        avoid += house.boxes(ax, np.interp(fine, np.arange(len(x)), x), np.interp(fine, np.arange(len(y)), y), 3)
        avoid += house.boxes(ax, bx, by, 9)
    if len(ot):
        avoid += house.boxes(ax, o1, o2, 3) + house.boxes(ax, o1[-1], o2[-1], 7)
        kw = dict(fontsize=9.5, color=ROLE["observed"], zorder=12)
        house.halo(
            house.place(
                ax, f"{ot[-1]:%-d %b}", (o1[-1], o2[-1]), house.ring(-90, half=(19, 9)), avoid, fontweight="bold", **kw
            )
        )
        for k in range(len(ot) - 11, -1, -10):
            house.halo(house.place(ax, f"{ot[k]:%-d %b}", (o1[k], o2[k]), house.ring(90, half=(17, 8)), avoid, **kw))
            ax.scatter(o1[k], o2[k], s=26, color=ROLE["observed"], ec="white", lw=0.8, zorder=7)

    y = (fh - 0.02) / H
    for s in footer:
        fig.text(0.1 / W, y, s, ha="left", va="top", fontsize=9, color=house.MUTED, linespacing=1.3)
        y -= 0.19 * (s.count("\n") + 1) / H
    if warn:
        fig.text(0.1 / W, y, warn, ha="left", va="top", fontsize=9, color="#9c3d2a", linespacing=1.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    kw = {"pil_kwargs": {"quality": 90, "method": 6}} if out.suffix == ".webp" else {}
    fig.savefig(out, dpi=dpi, facecolor="white", **kw)
    plt.close(fig)
    return out
