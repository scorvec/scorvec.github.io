#!/usr/bin/env python3
"""edr_events.py: grouping into events and the joined months. python scripts/turbulence/test_edr_events.py"""

import tempfile
from pathlib import Path

import numpy as np

import edr_events as E


def test_events():
    """a chain is one event; the same place six hours later, and another height, are others"""
    a = dict(
        time=np.array([21600.0, 0, 600, 1200, 300]),
        lat=np.array([40.0, 40, 40, 40, 40]),
        lon=np.array([-100.0, -100, -98.8, -97.6, -100]),
        alt=np.array([1e4, 1e4, 1e4, 1e4, 7e3]),
    )
    e = E.events(a)
    assert e[1] == e[2] == e[3] and len({e[0], e[1], e[4]}) == 3


def test_jumpy():
    """Ten severe readings among twenty strong ones are a fault; two among forty are weather."""
    plane = np.repeat(["a", "b"], [20, 40])
    edr = np.concatenate([np.repeat([0.5, 0.25], 10), np.repeat([0.5, 0.25], [2, 38])])
    assert list(E.jumpy(plane, edr)) == ["a"]


def test_join():
    """an aircraft that is always rough is set apart, one rough reading from another is kept"""
    with tempfile.TemporaryDirectory() as d:
        n = 21
        col = {k: np.zeros(n) for k in E.NUMBERS} | {"plane": np.array(["bad"] * 20 + ["good"])}
        col |= dict(time=np.arange(n) * 1e5, edr=np.full(n, 0.5), alt=np.full(n, 1e4))
        np.savez(
            Path(d) / "202501.npz",
            **{f"{p}_{k}": v for p in ("kept", "some") for k, v in col.items()},
            boxes=np.ones((36, 72, 5), int),
            planes=np.array(["bad", "good"]),
            sent=np.array([[40, 20], [4000, 1]]),
            missing=np.array(["01 00 no file"]),
            hours=744,
        )
        E.join(Path(d))
        z = np.load(Path(d) / "events.npz")
        assert list(z["faulty"]) == ["bad"] and z["strong_edr"].size == 1


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
