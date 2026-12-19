"""Every member of a 10 hPa u(60) ensemble forecast, the members that turn easterly drawn apart.

Shared by the days 1-35 vortex figures (scripts/strat/strat_series.py for GEPS, scripts/gefs/gefs_live.py for GEFS).

A reversal is a daily u(60) below zero on a northern-winter day (November to March), the WMO wind criterion; the
southern hemisphere and the other months count none (spring's final warming is not a sudden warming).
"""

from __future__ import annotations

import numpy as np

WINTER = (11, 12, 1, 2, 3)
EASTERLY = "#c0392b"
MEMBER = "#6f87a6"


def first_reversal(times, M, north: bool) -> np.ndarray:
    """Index of each member's first winter easterly day, -1 for none. times: valid times (lead,); M: (lead, member)."""
    M = np.asarray(M, float)
    if not north:
        return np.full(M.shape[1], -1)
    winter = np.array([t.month in WINTER for t in times])
    east = (M < 0) & winter[:, None]
    return np.where(east.any(0), east.argmax(0), -1)


def draw_members(ax, times, M, north: bool) -> None:
    """Every member as a thin line, the reversing ones in a warm colour over the rest, with legend handles."""
    M = np.asarray(M, float)
    rev = first_reversal(times, M, north) >= 0
    for k in np.argsort(rev, kind="stable"):  # reversing members last, on top
        ax.plot(
            times,
            M[:, k],
            color=EASTERLY if rev[k] else MEMBER,
            lw=1.1 if rev[k] else 0.7,
            alpha=0.9 if rev[k] else 0.55,
            zorder=2,
        )
    ax.plot([], [], color=MEMBER, lw=0.9, label=f"members ({M.shape[1]})")
    if rev.any():
        ax.plot([], [], color=EASTERLY, lw=1.2, label=f"members turning easterly ({int(rev.sum())})")
