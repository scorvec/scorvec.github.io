#!/usr/bin/env python3
"""Checks of era5_obs.py that need no network: planted differences come back, through the figures."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import aircraft as A
import balloons as R
import era5_obs as E
import numpy as np
import pandas as pd
import upper_fields as U
import upper_profile as P
from latlon import G15

GRID = np.sin(np.deg2rad(G15.lat))[:, None] * 20 + 5 * np.cos(np.deg2rad(G15.lon))[None]


def write_day(folder: Path, day: pd.Timestamp, rng) -> None:
    """ERA5 0.5 K warmer than the balloons and 0.3 K colder than the airliners, its wind 1 m/s lighter than both."""
    for deck in U.DECKS:
        levels, off, out = U.levels_of("t", deck), U.starts(deck), {}
        for v in U.HIGH_VARS:
            q = np.repeat(GRID[None], len(levels), 0)
            q = q + {"z": np.array([U.Z_STD[p] for p in levels])[:, None, None], "t": 251.0, "u": 40.0}.get(v, 0.0)
            out[v] = U.pack(q * (v != "v"), v, off[v])
        np.savez(folder / U.truth_file(day, deck), **out, **{f"off_{v}": np.squeeze(off[v]) for v in out})
    n = 600
    lat, lon = rng.uniform(-70, 80, n), rng.uniform(-180, 180, n)
    here = P.read_at(np.repeat(GRID[None], len(R.LEVELS), 0), np.tile(lat, (13, 1)), np.tile(lon, (13, 1)))
    noise = rng.normal(0, 0.2, here.shape)
    x = np.stack(
        [here + np.array([U.Z_STD[p] for p in R.LEVELS])[:, None], here + 250.5 + noise, here + 41.0, here * 0]
    )
    x = np.concatenate([x, np.broadcast_to(np.stack([lat, lon])[:, None], (2, *here.shape))])
    np.savez_compressed(folder / R.day_file(day), **R.pack(list(x.transpose(2, 0, 1))))
    n = 5000
    lat, lon, p = rng.uniform(-60, 75, n), rng.uniform(-180, 180, n), rng.uniform(20000, 92000, n)
    here = P.read_at(GRID[None], lat[None], lon[None])[0]
    x = dict(
        lat=lat,
        lon=lon,
        p=p,
        alt=p * 0,
        t=here + 251.3 + rng.normal(0, 0.2, n),
        u=here + 41.0,
        v=here * 0,
        nt=p * 0 + 1,
        nw=p * 0 + 1,
    )
    x["t"][:50] += 30  # faulty sensors
    np.savez_compressed(folder / f"acobs_{day:%Y%m%d}00.npz", **{c: x[c].astype(np.float32) for c in A.COLUMNS})


def test_planted():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        folder, out = Path(tmp) / "fields", Path(tmp) / "out"
        folder.mkdir()
        days = pd.date_range("2026-11-14", periods=E.MIN_DAYS + 1)
        for d in days:
            write_day(folder, d, rng)
        (folder / R.day_file(days[-1])).unlink()
        assert E.days_of({p.name for p in folder.iterdir()}) == list(days[:-1])
        sys.argv = ["era5_obs.py", "--derived", str(folder), "--out", str(out)]
        E.main()
        got = json.loads((out / "era5obs.json").read_text())
        for o, t in (("raob", 0.5), ("acft", -0.3)):
            for g, levels in got["values"][f"{o}_t"].items():
                assert levels and all(abs(v[0] - t) < 0.05 for v in levels.values()), (o, g, levels)
            for levels in got["values"][f"{o}_wind"].values():
                assert all(abs(v[0] + 1) < 0.1 and abs(v[2] - 1) < 0.1 for v in levels.values()), levels
        heights = got["values"]["raob_z"]  # the balloons' alone, so in no place that both observers share
        assert not any(got["values"]["acft_z"].values()) and [g for g in heights if not heights[g]] == ["both"]
        assert got["maps"]["t"] == list(E.MAP_LEVELS["t"])


def test_shared():
    d = {"lat": np.array([[5.0, 45.0]]), "lon": np.array([[5.0, 5.0]]), "t": np.ones((1, 2))}
    e = {"lat": np.array([[6.0, 45.0]]), "lon": np.array([[5.0, 5.0]]), "t": np.array([[1.0, np.nan]])}
    got = E.shared({"raob": d, "acft": e}, "t")
    assert got["raob"].tolist() == [[True, False]] and got["acft"].tolist() == [[True, False]]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok")
