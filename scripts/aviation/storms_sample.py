#!/usr/bin/env python3
"""The storms' reach (expected.py stormy) and the world's clear-air shades of the newest IFS run at some hours ahead.

python scripts/aviation/storms_sample.py OUT 12 24 48        OUT/{world,storm}/<hour>.png, as hybrid.py ahead has them, and
                                                        OUT/fields<hour>.npz: rain, CAPE and cloud top as they are
"""

import datetime as dt
import sys
from pathlib import Path

import expected as E  # first: it puts scripts/turbulence on the path
import cases as C  # isort: skip
import numpy as np
import reports as R
from PIL import Image

out, leads = Path(sys.argv[1]), [int(x) for x in sys.argv[2:]]
now = int(dt.datetime.now(dt.UTC).timestamp())
for run in range(now // 43200 * 43200, now - 3 * 86400, -43200):
    try:
        C.ifs(dt.datetime.fromtimestamp(run, dt.UTC), max(leads), "0p25")
        break
    except RuntimeError:
        pass
print("run", R.hour_of(run))
blend = E.held()
for n in ("world", "storm"):
    (out / n).mkdir(parents=True, exist_ok=True)
for lead in leads:
    f, _, _, _, v = E.air(run + 3600 * lead, blend, lead, E.WORLD, storms=True)
    name = R.hour_of(run + 3600 * lead)
    E.painted(np.stack([E.share_of_sky(a, k, blend) for k, a in enumerate(v)])).save(out / "world" / f"{name}.png", optimize=True)  # fmt: skip
    got = E.stormy(f)
    Image.fromarray(np.concatenate(127 * got[:, ::-1] + (got[:, ::-1] == 2)).astype(np.uint8)).save(out / "storm" / f"{name}.png", optimize=True)  # fmt: skip
    np.savez_compressed(out / f"fields{name}.npz", run=run, lead=lead, **{n: f[n].astype(np.float16 if n == "conv_rain" else np.float32) for n in ("conv_rain", "cape", "conv_top")})  # fmt: skip
    print(name, "share of the globe's columns in a storm's reach", [round(float(np.average((g > 0).mean(axis=1), weights=np.cos(np.deg2rad(np.linspace(-90, 90, g.shape[0]))))), 3) for g in got], flush=True)  # fmt: skip
