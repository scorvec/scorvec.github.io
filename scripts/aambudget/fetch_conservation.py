"""The mass, water and energy side of the same forecasts (fetch_forecasts.py's cycles and runs), from the Google Cloud
mirror only. Every field is reduced to a global area-weighted mean at once; nothing gridded is kept.

One file a cycle, <out>/<date>.npz:
  every run, steps 0..360 h every 24 h: sp (Pa), tcw (kg m-2), tp (m, accumulated), and tcwv where it is published
  the three controls (aifs-ens:0, ifs-ens:0, aifs-single), the same steps: ssrd, strd (J m-2, accumulated), and for
      IFS ssr, str and ttr
  the three controls at 0, 72, ..., 360 h (the leads another cycle's start verifies): t, q and the geopotential on
      the 13 levels -> column integrals clipped at p_s with the top extended to 0 hPa: cp T, L q, Phi (J m-2), q (kg m-2)

    python fetch_conservation.py --out /tmp/cons 20261101 [20261104 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_core as bc
from fetch_forecasts import GROUPS, STATS, by_run, fetch_step, run_of

STEPS = list(range(0, 361, 24))
PL_STEPS = (0, 72, 144, 216, 288, 360)
CTRL = {"aifs-ens:0", "ifs-ens:0", "aifs-single"}
CP, LV = 1004.7, 2.501e6
SFC_ALL = {"sp", "tcw", "tp", "tcwv"}
SFC_CTRL = {"ssrd", "strd", "ssr", "str", "ttr"}


def wanted(group: str, step: int, e: dict) -> bool:
    run = run_of(group, e)
    if run is None:
        return False
    p, lt = e["param"], e.get("levtype")
    if lt == "sfc":
        return p in SFC_ALL or (p in SFC_CTRL and run in CTRL)
    return (
        lt == "pl"
        and step in PL_STEPS
        and run in CTRL
        and p in ("t", "q", "z", "gh")
        and int(e["levelist"]) in bc.LEVELS
    )


def wmean(v: np.ndarray, lat: np.ndarray) -> float:
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(v.shape[1])[None]
    return float((v * w).sum() / w.sum())


def column(fd: dict, sp: np.ndarray) -> dict:
    """Column integrals (per m2) of cp T, L q, the geopotential and q over the 13 levels."""
    wts = bc.vert_weights(np.array(bc.LEVELS, float) * 100.0, sp, top0=True) / bc.G  # kg m-2 a layer
    t, q = (np.stack([fd[name][lev] for lev in bc.LEVELS]) for name in ("t", "q"))
    phi = (
        np.stack([fd["z"][lev] for lev in bc.LEVELS])
        if len(fd.get("z", {})) == len(bc.LEVELS)
        else np.stack([fd["gh"][lev] for lev in bc.LEVELS]) * bc.G
    )
    return {
        "cpT": (CP * t * wts).sum(0),
        "Lq": (LV * q * wts).sum(0),
        "Phi": (phi * wts).sum(0),
        "qcol": (q * wts).sum(0),
    }


def process(date: str, out: Path) -> None:
    dest = out / f"{date}.npz"
    if dest.exists():
        print(f"{date}: exists, skipped")
        return
    t0 = time.time()
    res, missing = {}, []

    def work(job):
        g, s = job
        try:
            return g, s, fetch_step(date, g, s, wanted), None
        except Exception as ex:  # noqa: BLE001  a step that cannot be read is recorded, and the cycle goes on
            return g, s, None, str(ex)[:160]

    with ThreadPoolExecutor(max_workers=4) as ex:
        for g, s, msgs, err in ex.map(work, [(g, s) for s in STEPS for g in GROUPS]):
            if msgs is None:
                missing.append([g, s, err])
                continue
            for run, fd in by_run(g, msgs).items():
                lat = fd["_grid"][0]
                r = {nm: wmean(fd[nm], lat) for nm in sorted(SFC_ALL | SFC_CTRL) if nm in fd}
                n = len(bc.LEVELS)
                if len(fd.get("t", {})) == n == len(fd.get("q", {})) and n in (
                    len(fd.get("z", {})),
                    len(fd.get("gh", {})),
                ):
                    r |= {"col_" + c: wmean(f, lat) for c, f in column(fd, fd["sp"]).items()}
                res[run, s] = r
    runs = sorted({r for r, _ in res})
    keys = sorted({k for v in res.values() for k in v})
    pack = {f"{run}|{k}": np.array([res.get((run, s), {}).get(k, np.nan) for s in STEPS]) for run in runs for k in keys}
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(date=date, missing=missing, bytes=STATS["bytes"], seconds=time.time() - t0)
    np.savez_compressed(dest, steps=np.array(STEPS), meta=json.dumps(meta), **pack)
    print(
        f"{date}: {len(runs)} runs, {len(missing)} step-groups missing, {meta['seconds']:.0f} s; fields {keys}",
        flush=True,
    )
    for g, s, err in missing[:6]:
        print(f"    missing {g} +{s} h: {err}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="+", help="00 UTC cycles, YYYYMMDD")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for d in a.dates:
        process(d, Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
