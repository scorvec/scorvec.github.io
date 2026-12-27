"""A skill score and its moving-block bootstrap over run days, for the track records (ar_track, wcb_track).

    skill, replicates = skill_boot(days, score, ref, rng)

days: each case's run day as an integer; score and ref: each case's score (lower is better: a Brier or squared error)
and the reference forecast's. The skill is 1 - sum(score) / sum(ref) over the cases; a replicate draws blocks of
`block` consecutive run days (days without a case count as empty) until it has as many days as the record, so cases
of nearby runs, which share their weather, stay together.
"""

from __future__ import annotations

import numpy as np


def skill_boot(days, score, ref, rng, block=5, nboot=4000):
    days = np.asarray(days, int)
    d0 = days.min()
    nd = days.max() - d0 + 1
    s = np.bincount(days - d0, weights=score, minlength=nd)
    r = np.bincount(days - d0, weights=ref, minlength=nd)
    cs, cr = np.concatenate([[0], np.cumsum(s)]), np.concatenate([[0], np.cumsum(r)])
    n = min(block, nd)
    start = rng.integers(0, nd - n + 1, size=(nboot, int(np.ceil(nd / n))))
    ssum = (cs[start + n] - cs[start]).sum(1)
    rsum = (cr[start + n] - cr[start]).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rep = 1.0 - ssum / rsum
    return 1.0 - s.sum() / r.sum(), rep[np.isfinite(rep)]
