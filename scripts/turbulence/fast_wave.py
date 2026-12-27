"""breaking_wave.Slice with its time steps in C (breaking_wave.c), many times faster and the same to rounding.

The library is built with the machine's own compiler at first use, into a folder of this run.
"""

from __future__ import annotations

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import breaking_wave as B
import numpy as np

STILL = ("jac", "jac_u", "tilt_w", "tilt_u", "hold", "hold_w", "th0", "thw0", "u0", "v0", "rtw", "rtu", "stiff")
AIR = ("u", "v", "w", "th", "pi", "edr")


@lru_cache
def library(kind):
    """(the library, its description of a slice) for float32 or float64."""
    name = {"float32": "float", "float64": "double"}[kind]
    real, at = getattr(ct, f"c_{name}"), ct.c_void_p

    class Air(ct.Structure):
        _fields_ = [
            *((n, ct.c_int) for n in ("nz", "nx", "n_short")),
            *((n, real) for n in ("dx", "dz", "dt", "g", "cp", "mix", "prandtl", "off", "damp")),
            *((n, at) for n in STILL),
            *((n, at * 3) for n in ("low", "gam", "inv")),
            *((n, at) for n in AIR),
        ]

    out = Path(tempfile.mkdtemp(prefix="wave")) / f"{name}.so"
    source = Path(__file__).with_name("breaking_wave.c")
    subprocess.run(["cc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC", f"-DREAL={name}", "-o", out, source, "-lm"], check=True)  # fmt: skip
    lib = ct.CDLL(str(out))
    lib.steps.argtypes, lib.steps.restype = (ct.POINTER(Air), ct.c_int), ct.c_int
    return lib, Air


class Slice(B.Slice):
    """The same slice; `kind` is the precision of its steps."""

    def __init__(self, dx, ground, sounding, p0, setup=None, kind="float32"):
        super().__init__(dx, ground, sounding, p0, setup)
        assert not self.s.drag, "the steps in C have no drag"
        self.lib, air = library(kind)
        nz, nx = self.th.shape
        self.held = {n: np.ascontiguousarray(getattr(self, n).reshape(-1, nx), kind) for n in STILL}
        for n in AIR:
            setattr(self, n, np.ascontiguousarray(getattr(self, n), kind).copy())
        s, stages = self.s, []
        for share, n in ((3, 1), (2, s.short // 2), (1, s.short)):
            stages.append([np.ascontiguousarray(a, kind) for a in self._solver(s.dt / share / n)])
        self.held["stages"] = stages
        self.air = air(nz, nx, s.short, dx, self.dz, s.dt, B.G, B.CP, B.MIX, B.PRANDTL, B.OFF, B.DAMP)
        for n in STILL:
            setattr(self.air, n, self.held[n].ctypes.data)
        for j, n in enumerate(("low", "gam", "inv")):
            setattr(self.air, n, (ct.c_void_p * 3)(*(stage[j].ctypes.data for stage in stages)))
        for n in AIR:
            setattr(self.air, n, getattr(self, n).ctypes.data)

    def run(self, seconds, each=0.0, look=None):
        todo, bunch = (
            round(seconds / self.s.dt),
            max(round(each / self.s.dt), 1) if look else round(seconds / self.s.dt),
        )
        while todo > 0:
            n = min(bunch, todo)
            if self.lib.steps(ct.byref(self.air), n):
                raise FloatingPointError(f"the slice blew up before {self.time + n * self.s.dt:.0f} s")
            self.time += n * self.s.dt
            todo -= n
            if look and n == bunch:
                look(self)
        return self
