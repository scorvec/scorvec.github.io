#!/usr/bin/env python3
"""Checks of upper_fields.py that need no network."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import upper_fields as U


def test_decks():
    """each deck's names, and what a model has of the levels above 50 hPa"""
    assert U.file_of("GFS", "2026122900") == "upa-gfs_2026122900.npz"
    assert U.file_of("IFS", "2026122900", "ups") == "ups-ifs_2026122900.npz"
    assert U.wanted("ups", "AIFS") == [(v, 10) for v in "ztuv"]
    assert len(U.wanted("ups", "GFS")) == 4 * len(U.HIGH) and ("q", 300) in U.wanted("upa", "GFS")
    assert all(p in U.Z_STD for p in (*U.LEVELS, *U.HIGH))


def test_high_heights():
    """a height above 50 hPa is packed from below its own level's standard height, read back to the step, a level a
    model lacks stays missing, and a file without offsets of its own reads as before"""
    shape = (len(U.LEADS), len(U.HIGH), 3, 4)
    z = np.full(shape, np.nan, np.float32)
    for i, p in enumerate(U.HIGH):
        z[:, i] = U.Z_STD[p] + np.linspace(-6000, 6000, 12).reshape(3, 4)  # a deep vortex to a summer high
    z[:, U.HIGH.index(2)] = np.nan
    off = U.starts("ups")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ups.npz"
        np.savez_compressed(path, z=U.pack(z, "z", off["z"]), off_z=np.squeeze(off["z"]))
        got = U.load(path)
        assert set(got) == {"z"} and np.isnan(got["z"][:, U.HIGH.index(2)]).all()
        ok = np.isfinite(z)
        assert np.abs(got["z"][ok] - z[ok]).max() <= 0.26
        low = np.full((2, 3, 4), 5574.0, np.float32)
        np.savez_compressed(path, z=U.pack(low, "z"), off_z=np.float64(U.PACK["z"][1]))
        assert np.allclose(U.load(path)["z"], low)
    try:
        U.pack(np.array([40000.0]), "z")
    except ValueError:
        pass
    else:
        raise AssertionError("a height the lower deck cannot hold was packed")


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
