#!/usr/bin/env python3
"""hrrr_maps.py: the whole grid's indices are those hrrr_cases.py finds for a single aircraft."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hrrr_cases as H
import hrrr_maps as M


def air(side=93):
    """Rough air over a ridge, on levels that follow it."""
    rng = np.random.default_rng(0)
    x = (np.arange(side) - side // 2) * H.DX
    zs = np.broadcast_to(800 + 900 * np.exp(-((x / 20e3) ** 2)), (side, side)).astype(np.float32)
    s = np.linspace(0, 1, H.LEVELS + 1)[1:, None, None] ** 1.5
    z = (zs + s * (16e3 - zs)).astype(np.float32)
    wave = M.uniform_filter(rng.normal(size=z.shape), (3, 5, 5)) * 5
    f = dict(z=z, zs=zs, t=(288 - 0.006 * np.minimum(z, 11e3)).astype(np.float32), u=0.003 * z + wave, v=2 * wave[::-1])
    f |= dict(
        o=wave * 3,
        tke=np.abs(wave),
        ps=1e5 * np.exp(-zs / 8000),
        gust=zs * 0 + 9,
        hpbl=zs * 0 + 800,
        **dict.fromkeys(H.STORM, zs * 0),
    )
    return {k: v.astype(np.float32) for k, v in f.items()}


def test_same():
    raw = air()
    c = raw["zs"].shape[0] // 2 // M.THIN * M.THIN
    s = slice(c - H.HALF, c + H.HALF + 1)
    f = H.air({k: v[:, None, s, s] if v.ndim == 3 else v[None, s, s] for k, v in raw.items()}, 0)
    whole = {k: v for k, v in raw.items() if k != "o"} | dict(p=None)
    lp = H.air({k: v[:, None] if v.ndim == 3 else v[None] for k, v in raw.items()}, 0)
    whole |= {k: lp[k].astype(np.float32) for k in ("p", "theta", "w")}
    with ThreadPoolExecutor(2) as pool:
        got = M.everywhere(whole, pool)[..., c // M.THIN, c // M.THIN]
    for q in (6, 11, 15, 19):
        fl = M.FLS[q]
        h = H.above_sea(f, dict(kind=2 if fl >= M.SEA else 0, alt=fl * 30.48))
        want = dict(zip(H.NAMES, H.measures(f, h)))
        for i, n in enumerate(H.NAMES):
            rtol = 0.2 if n in ("sf", "tke_box", "vws_box", "ri_box", "over", "wri", "edrw", *H.PROFILE) else 0.06
            atol = 0.1 if n == "satedr" else 1e-9  # a cube root, of tens where a wave breaks
            assert np.isclose(got[i, q], want[n], rtol=rtol, atol=atol), (fl, n, got[i, q], want[n])


def test_stack():
    """A wind that grows with height is found again at the height asked for, and nothing under the ground."""
    f = air() | dict(w=air()["o"], theta=air()["z"])
    f["p"] = 1e5 * np.exp(-f["z"] / 8000)
    got = M.stack(f)
    low = M.STACK < M.SEA
    want = M.STACK[low, None, None] * 30.48
    ok = np.isfinite(got["theta"][low])
    assert np.allclose(got["theta"][low][ok], np.broadcast_to(want, ok.shape)[ok], atol=2)
    assert not ok[0].any() and ok[-1].all()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
