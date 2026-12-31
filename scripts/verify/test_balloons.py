#!/usr/bin/env python3
"""Checks of balloons.py and of upper_profile.py's radiosonde scores that need no network."""

from __future__ import annotations

import tempfile
from pathlib import Path

import balloons as R
import numpy as np
import pandas as pd
import upper_fields as U
import upper_profile as P
from latlon import G15


def test_ascent():
    """an ascent's values at the levels in the fields' units, and a height that breaks the hydrostatic balance left out"""
    p = np.array([1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10], float)
    z = 287.05 * 230.0 / 9.80665 * np.log(1000 / p)
    prof = pd.DataFrame({"p": p, "z": z, "t": -43.15, "td": -60.0, "wd": 270.0, "ws": 20.0})
    hour = pd.Timestamp("2026-12-01")
    x = R.ascent(prof, hour, 50.0, 10.0)
    assert np.isfinite(x).all()
    assert np.allclose(x[1], 230.0) and np.allclose(x[2], 20.0) and np.allclose(x[3], 0.0, atol=1e-9)
    assert np.allclose(x[0], [z[list(p).index(v)] for v in R.LEVELS])
    assert np.all(np.diff(x[5]) > 0) and x[5, -1] < 12  # drifting east
    prof.loc[list(p).index(500), "z"] += 900
    x = R.ascent(prof, hour, 50.0, 10.0)
    assert np.isnan(x[0, R.LEVELS.index(500)]) and np.isfinite(x[0]).sum() == len(R.LEVELS) - 1
    assert R.ascent(prof.iloc[:1].assign(z=np.nan, t=np.nan, wd=np.nan), hour, 50.0, 10.0) is None


def test_waiting():
    now = pd.Timestamp("2026-12-30 09:00")
    days = [f"{d:%Y%m%d}" for d in pd.date_range("2026-12-01", "2026-12-26")]
    have = {f"raob-upa_{d}.npz" for d in days}
    assert R.waiting("20261201", "20261230", have, now) == []
    assert R.waiting("20261201", "20261230", have - {f"raob-upa_{d}.npz" for d in days[-6:]}, now) == []
    assert len(R.waiting("20261201", "20261230", have - {f"raob-upa_{d}.npz" for d in days[-7:]}, now)) == 7
    assert len(R.waiting("20261201", "20261230", have - {f"raob-upa_{days[3]}.npz"}, now)) == 1


def test_scores():
    """planted errors come back: a warm bias at every level a model publishes, whatever the balloons' crowding"""
    rng = np.random.default_rng(0)
    lat = np.concatenate([rng.uniform(40, 60, 300), rng.uniform(-60, 80, 200)])
    lon = np.concatenate([rng.uniform(0, 30, 300), rng.uniform(-180, 180, 200)])
    grid = np.sin(np.deg2rad(G15.lat))[:, None] * 30 + 5 * np.cos(np.deg2rad(G15.lon))[None]  # smooth
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        runs = [f"{d:%Y%m%d}00" for d in pd.date_range("2026-11-01", periods=3)]
        for d in pd.date_range("2026-11-02", periods=12):
            x = np.full((6, len(R.LEVELS), lat.size), np.nan)
            here = P.read_at(np.repeat(grid[None], len(R.LEVELS), 0), np.tile(lat, (13, 1)), np.tile(lon, (13, 1)))
            for i, off in enumerate((0, 250, 0, 0)):
                x[i] = here + off
            x[0] += np.array([U.Z_STD[p] for p in R.LEVELS])[:, None]
            x[4], x[5] = lat, lon
            x[:4, :, 7] = np.nan  # an ascent without values
            np.savez_compressed(tmp / R.day_file(d), **R.pack(list(x.transpose(2, 0, 1))))
        for m in P.MODELS:
            for r in runs:
                for deck in U.DECKS:
                    levels, off, out = U.levels_of("t", deck), U.starts(deck), {}
                    for v in U.HIGH_VARS:
                        q = np.repeat(np.repeat(grid[None, None], len(U.LEADS), 0), len(levels), 1)
                        q = q + {"z": np.array([U.Z_STD[p] for p in levels])[:, None, None], "t": 251.0}.get(v, 0.0)
                        if deck == "ups":
                            q[:, [p not in U.HIGH_OF[m] for p in levels]] = np.nan
                        out[v] = U.pack(q, v, off[v])
                    np.savez(tmp / U.file_of(m, r, deck), **out, **{f"off_{v}": np.squeeze(off[v]) for v in out})
        assert P.runs_of({p.name for p in tmp.iterdir()}, "raob") == runs
        assert P.runs_of({p.name for p in tmp.iterdir()}, "era5") == []
        got = P.scores(tmp, runs, "raob")
    t, z, nh = list(P.VARS).index("t"), list(P.VARS).index("z"), list(P.REGIONS).index("nh")
    for m in P.MODELS:
        me = got[m]["me"][:, :, nh]
        for i, p in enumerate(P.LEVELS):
            known = p in R.LEVELS and (p in U.LEVELS or p in U.HIGH_OF[m])
            assert np.isfinite(me[:, t, i]).all() == known, (m, p)
            if known:
                assert np.allclose(me[:, t, i], 1.0, atol=0.05) and np.allclose(me[:, z, i], 0.0, atol=0.3), (m, p)


def test_weights():
    """a crowd in one box counts as one box"""
    lat = np.full((1, 40), 45.0)
    lon = np.r_[np.full(30, 5.0), np.arange(10) * 10 + 45.0][None]
    e = np.r_[np.full(30, 11.0), np.zeros(10)][None]
    assert np.isclose(P.sonde_means(e, lat, lon)[list(P.REGIONS).index("nh"), 0], 1.0)
    assert np.isnan(P.sonde_means(e[:, :14], lat[:, :14], lon[:, :14])).all()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
