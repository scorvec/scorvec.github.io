#!/usr/bin/env python3
"""AIFS-SUBS for the weeks 3-5 AR outlook: every member's weekly count of times inside an atmospheric river.

    python ar_subs.py counts --runs DIR --out aifssubs_ar_20261226.npz     the members of one start (run.py's files)
    python ar_subs.py join a.npz b.npz ... --out arsubs_1222.npz           the hindcast's starts of one start date

As ar_ext.py: ardetect objects in IVT* = K_EXT * W * V850, counted on the same 1-degree cells, W here the model's total
column water. The model gives one state a day, 00 UTC, so a week has 7 samples (a cell's count is 0..28). The weeks hold the
same dates as the GEFS outlook's: week 3 is the states 14-20 days after the start, week 4 21-27, week 5 28-34. The
climatology is the model's own hindcast (scripts/aifssubs/hindcast.py: twenty years, two members, starts of 22 December to
23 February), run again for this by ar-clim-subs.yml (release ar-clim-subs-v1), as the hindcast kept no moisture.
"""

from __future__ import annotations

import argparse
import functools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "aifssubs")]
import ar_ext as X
import ardetect as ARD

FIRST = {"w3": 14, "w4": 21, "w5": 28}  # the week's first state, days after the start
PER_CELL = 28  # 7 days x the 4 half-degree points of a cell


@functools.cache
def domain():
    """The O96 to 0.5-degree weights of the domain's points alone."""
    import reduce

    w, shape = reduce.to_half_weights()
    ni = shape[1]
    i = np.round((90.0 - X.LAT5) / 0.5).astype(int)
    j = np.round(X.LON5 / 0.5).astype(int) % ni
    return w.tocsr()[(i[:, None] * ni + j[None]).ravel()]


def member(path: Path) -> np.ndarray:
    """(3 weeks, lat1, lon1) counts of the days inside a river, uint8."""
    with np.load(path) as q:
        day = {int(d): k for k, d in enumerate(q["days"])}
        w, u, v = (q[k] for k in ("tcw", "u_850", "v_850"))
    out = np.zeros((3, len(X.LAT1), len(X.LON1)), "uint8")
    shape = (len(X.LAT5), len(X.LON5))
    for wi, first in enumerate(FIRST.values()):
        for d in range(first, first + 7):
            W, U, V = ((domain() @ x[day[d]].astype("float64")).reshape(shape) for x in (w, u, v))
            k = X.k_ext() * W
            hit = ARD.objects(k * np.hypot(U, V), k * U, k * V, X.LAT5, X.LON5)
            out[wi] += hit.reshape(len(X.LAT1), 2, len(X.LON1), 2).sum((1, 3)).astype("uint8")
    return out


def counts(a) -> None:
    files = sorted(Path(a.runs).glob("*_m???.npz"))
    if len(files) < a.members:
        raise SystemExit(f"{len(files)} of {a.members} members")
    with ProcessPoolExecutor(a.procs) as ex:
        c = np.stack(list(ex.map(member, files)))
    start = f"{files[0].name[:4]}-{files[0].name[4:6]}-{files[0].name[6:8]}"
    np.savez_compressed(
        a.out, counts=c[None], starts=np.array([start]), k=np.array(X.k_ext()), method=np.array(X.METHOD), per=PER_CELL
    )
    print(f"{start}: {len(files)} members, in a river {100 * c.mean() / PER_CELL:.2f} % of the time over the domain")


def join(a) -> None:
    z = [np.load(f) for f in a.parts]
    if len({(float(q["k"]), str(q["method"]), int(q["per"])) for q in z}) != 1:
        raise SystemExit("the starts do not count the same thing")
    order = np.argsort([str(q["starts"][0]) for q in z])
    np.savez_compressed(
        a.out,
        counts=np.concatenate([z[i]["counts"] for i in order]),
        starts=np.concatenate([z[i]["starts"] for i in order]),
        **{k: z[0][k] for k in ("k", "method", "per")},
    )
    print(f"{a.out}: {len(z)} starts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("counts")
    p.add_argument("--runs", required=True)
    p.add_argument("--members", type=int, default=2, help="the least number of members")
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--out", required=True)
    p.set_defaults(run=counts)
    p = sub.add_parser("join")
    p.add_argument("parts", nargs="+")
    p.add_argument("--out", required=True)
    p.set_defaults(run=join)
    a = ap.parse_args()
    a.run(a)
