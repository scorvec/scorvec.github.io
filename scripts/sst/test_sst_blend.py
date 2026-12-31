#!/usr/bin/env python3
"""Checks of sst_blend.py that need no network."""

from __future__ import annotations

import numpy as np
import sst_blend as B


def test_weights():
    """the weights add to 1 with none below 0, favour the record of least error, share one weight between two records
    whose errors are one and the same, and beat every record alone"""
    rng = np.random.default_rng(1)
    shared = rng.normal(0, 0.3, 4000)
    errors = np.stack(
        [
            rng.normal(0, 0.2, 4000),
            rng.normal(0, 0.4, 4000),
            shared + rng.normal(0, 0.05, 4000),
            shared + rng.normal(0, 0.05, 4000),
        ]
    )
    w = B.weights(errors)
    assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all() and w[0] > w[2] + w[3] > w[1]
    assert B.rms(w @ errors) < min(B.rms(e) for e in errors) and B.rms(w @ errors) < B.rms(errors.mean(axis=0))


def test_blend():
    """the weights are shared among the records present, and a month without half of the weight has no blend"""
    assert abs(sum(B.WEIGHTS.values()) - 1) < 1e-9
    assert np.isclose(B.blend(dict.fromkeys(B.WEIGHTS, 1.5)), 1.5)
    got = B.blend({"cmc": 2.0, "mur": 1.0, "oisst": np.nan})
    assert np.isclose(got, (0.593 * 2 + 0.288 * 1) / 0.881)
    assert np.isnan(B.blend({"oisst": 1.0, "ersst6": 1.0, "cobe2": 1.0}))


def test_daily():
    """records that differ from OISST by a constant all year have the same departure, whatever the weights"""
    import pandas as pd
    import sst_records_figures as F

    months = [f"{y}-{m:02d}" for y in range(1991, 2021) for m in range(1, 13)]
    level = np.array([27.0 + int(m[5:]) / 10 for m in months])
    recs = {k: {"months": months, "n34": level + off} for k, off in (("oisst", 0.0), ("mur", 0.2), ("cmc", -0.1))}
    days = pd.date_range("2020-10-01", "2020-12-31")
    usual = pd.Series(27.0, days)
    daily = {k: usual + 1.5 + off for k, off in (("oisst", 0.0), ("mur", 0.2), ("cmc", -0.1))}
    assert np.allclose(F.daily_blend(recs, daily, usual), 28.5)
    daily["mur"] = daily["mur"][:-5]
    assert np.allclose(F.daily_blend(recs, daily, usual), 28.5)


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
