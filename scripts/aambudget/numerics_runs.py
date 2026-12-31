"""The hill experiments of the momentum budget study (momentum-budget.html): slice_model.py over single hills, each case
beside its linear theory (numerics.py).

    python scripts/aambudget/numerics_runs.py waves short        # some sets
    python scripts/aambudget/numerics_runs.py --all              # every set -> studies/momentum-budget/numerics.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numerics import N0, U0, long_drag, ridge, wave
from slice_model import run

OUT = Path(__file__).resolve().parents[2] / "studies" / "momentum-budget"
SCHEMES = [(t, e) for t in ("path", "grid") for e in (0.0, 0.2)]
CROSSED = 0.65  # grid lengths the air crosses in a step, in the smoothing runs
SHORT, BROAD, F0 = 0.002, 2 * np.pi / 1000e3, 1e-4  # wavenumbers of the short and broad hills, 1/m; rotation, 1/s


def bell(h0, a, dx, nx=256):
    return h0 / (1 + ((np.arange(nx) - nx // 2) * dx / a) ** 2)


def cases() -> list:
    out = []
    for terrain, eps in SCHEMES:
        how = dict(terrain=terrain, eps=eps)
        # never a whole Courant number: every departure point would fall on the grid
        out += [dict(set="waves", courant=c, h0=10.0, dx=2e3, **how) for c in (0.35, 0.65, 1.3, 1.7, 2.4)]
        out += [dict(set="wide", courant=c, h0=400.0, dx=1e3, **how) for c in (0.65, 1.3)]
        out += [dict(set="short", angle=angle, h0=10.0, **how) for angle in (0.5, 1.0, 2.0)]
    out += [dict(set="steep", courant=0.35, terrain="path", eps=0.0, h0=h0, dx=1e3) for h0 in (400.0, 600.0)]
    out += [dict(set="levels", angle=1.0, terrain="path", eps=0.2, h0=10.0, decay=p) for p in (3.0, 6.0)]
    out += [dict(set="broad", dt=3600.0, terrain=terrain, eps=0.2, h0=100.0) for terrain in ("path", "grid")]
    out += [dict(set="picture", angle=1.0, terrain="grid", eps=eps, h0=10.0) for eps in (0.0, 0.2)]
    out += [dict(set="tall", angle=1.0, terrain="grid", eps=eps, h0=100.0) for eps in (0.0, 0.2)]
    out += [dict(set="coarse", angle=a, terrain="grid", eps=0.0, h0=10.0, points=8) for a in (0.5, 1.0, 2.0)]
    smoothing = [(0.0, 0), (0.2, 0), (0.0, 2), (0.0, 4)]  # (eps, order of the explicit diffusion)
    out += [
        dict(set="smoothing", points=n, angle=2 * np.pi * CROSSED / n, terrain="grid", eps=eps, h0=10.0, order=order)
        for n in (4, 6, 8, 12, 16, 24)
        for eps, order in smoothing
    ]
    return [{**c, "a": 4e3} for c in out]


def one(c: dict) -> dict:
    scheme = dict(terrain=c["terrain"], eps=c["eps"])
    if "courant" in c:
        dx, a, h0 = c["dx"], c["a"], c["h0"]
        dt = c["courant"] * dx / U0
        until, over = (40, 12) if c["set"] == "waves" else (30, 8)
        r = run(
            until * a / U0, over * a / U0, np.pi / 4 * N0 * U0 * h0**2, hill=bell(h0, a, dx), dx=dx, dt=dt, **scheme
        )
        theory, exact = ridge(a, dx, 256, dt=dt, **scheme), ridge(a, dx, 256)
        if c["set"] in ("steep", "wide"):
            c["long"] = long_drag(h0, a, 512e3)
    else:
        broad = c["set"] == "broad"
        k, f, top, nx = (BROAD, F0, 30e3, 32) if broad else (SHORT, 0.0, 20e3, 32)
        points = c.get("points", 16)  # across one hill
        nx = points * -(-nx // points)  # whole hills
        dx = 2 * np.pi / k / points
        dt = c["dt"] if broad else c["angle"] / (k * U0)
        hill, unit = c["h0"] * np.cos(k * np.arange(nx) * dx), 0.5 * N0 * U0 * k
        sponge = dict(sponge=18e3, sponge_time=5000.0) if broad else dict(sponge=8e3, sponge_time=100.0)
        until, over = (60 * 86400.0, 10 * 86400.0) if broad else (100e3 / U0, 40e3 / U0)
        decay = c.get("decay", 1.0)
        steady = () if broad else (k, c["h0"])
        smoother = {}
        if c["set"] == "smoothing":  # the two-grid wave decays in six steps, as in the IFS on a linear grid
            smoother = dict(mesh=dx, damp=(2 / points) ** c["order"] / (6 * dt) if c["order"] else 0.0)
        diffusion = (c["order"], 6 * dt) if c.get("order") else ()
        r = run(until, over, unit * c["h0"] ** 2 * nx * dx, hill=hill, dx=dx, dt=dt, f=f, top=top, nz=80, decay=decay, steady=steady, diffusion=diffusion,
                **sponge, **scheme)  # fmt: skip
        at = dict(f=f, top=top, decay=decay, z=3e3, n=8001)
        theory, exact = (
            np.array(wave(k, 1.0, dt=dt, **smoother, **scheme, **at)) / unit,
            np.array(wave(k, 1.0, **at)) / unit,
        )
        c["dx"] = dx
    if c["set"] != "picture":
        del r["ps"], r["hill"]
    return {**c, "dt": dt, **r, "theory": float(theory[0]), "theory_flux": float(theory[1]), "exact": float(exact[0])}


def show(r: dict) -> str:
    at3 = float(np.interp(3e3, r["z"], r["flux"]))
    step = f"C {r['courant']}" if "courant" in r else f"kUdt {r['angle']:.2f}" if "angle" in r else f"dt {r['dt']:.0f}"
    return (
        f"{r['set']:8s} h {r['h0']:.0f} {r['terrain']} eps {r['eps']} {step:9s} | drag {r['drag']:+.3f} (theory "
        f"{r['theory']:+.3f}, exact {r['exact']:+.3f}) flux at 3 km {at3:+.3f} ({r['theory_flux']:+.3f}) numerics "
        f"{r['numerics']:+.3f} swing {r['swing']:.3f} low wind {r['low_wind']:.3f}"
        + (f" Long {r['long']:.3f}" if "long" in r else "")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    todo = [c for c in cases() if a.all or c["set"] in a.sets]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, todo))
    for r in rows:
        print(show(r))
    if a.all:
        OUT.mkdir(parents=True, exist_ok=True)
        rounded = [{k: np.round(v, 5).tolist() if isinstance(v, list) else v for k, v in r.items()} for r in rows]
        (OUT / "numerics.json").write_text(json.dumps(rounded, separators=(",", ":")))


if __name__ == "__main__":
    main()
