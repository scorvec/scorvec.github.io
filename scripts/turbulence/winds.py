#!/usr/bin/env python3
"""The HRRR's wind over the mountains at the hours of a run of "Turbulence cases".

At the levels LEVEL, some 5 and 7.5 km high over the ranges, as the mean of 17 x 17 cells (51 km), in m/s. The fit of
the mountain waves in scripts/aviation/hybrid.py takes the first.

    python scripts/turbulence/winds.py CASES OUT.npz      hours; u and v (hour, level, y, x)
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cases as C
import hrrr_cases as H
import numpy as np
from scipy.ndimage import uniform_filter

LEVEL, THIN = (14, 20), 17


def hour(valid):
    try:
        url, _, parts = H.listed(valid, 3)
        spans = dict(parts)
        return np.array(
            [
                [uniform_filter(H.decode(C.get(url, spans[n, k])), THIN)[8::THIN, 8::THIN] for k in LEVEL]
                for n in ("u", "v")
            ]
        )
    except (RuntimeError, OSError) as err:
        print(f"  {valid}: {err}", flush=True)
        return None


def main():
    got = [np.load(f) for f in sorted(Path(sys.argv[1]).glob("**/part*.npz"))]
    k = list(map(str, got[0]["columns"])).index("valid")
    hours = np.unique(np.concatenate([g["table"][:, k] for g in got])).astype(int)
    with ThreadPoolExecutor(6) as pool:
        winds = list(pool.map(hour, map(int, hours)))
    held = [i for i, w in enumerate(winds) if w is not None]
    print(f"{len(held)} of {hours.size} hours")
    u, v = np.moveaxis(np.stack([winds[i] for i in held]), 1, 0).round().astype(np.int8)
    np.savez_compressed(sys.argv[2], hours=hours[held], u=u, v=v)


if __name__ == "__main__":
    main()
