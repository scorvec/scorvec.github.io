#!/usr/bin/env python3
"""The AIFS-SUBS hindcast: the model run from past ERA5 states, for its normals by lead time.

    python hindcast.py plan --held HELD.txt                    the starts still to run, as a job matrix
    python hindcast.py pack part.npz --out hc_1222_1991.npz    a start's members (reduce.py --runs) packed to keep
    python hindcast.py daily part.npz --held hc_1222_1991.npz --out hcd_1222_1991.npz    each member's daily fields
    python hindcast.py normals 1222 --held DIR --ref era5_00z_1991-2020.npz --out OUT    one start date's normals

Ten weekly starts, 22 December to 23 February, in each of YEARS, two members a start. The years are 20 of the 30 of the
1991-2020 normal, placed evenly about its middle, so that the hindcast's mean and the ERA5 normal stand at the same point
of the warming trend and differ by the model's drift. 2007-2011, the model's validation years, are all among them; the
model has seen most of the others in training, so skill measured on those flatters it.

A packed file (release aifs-subs-hindcast-v1) holds, for days 1-46 as reduce.py defines them:
  d_<tag>        the members' mean daily field at 1.5 deg
  w_<tag>        every member's weekly means at 1.5 deg
  m_<tag>        every member's daily 500 and 100 hPa height and sea-level pressure at 2.5 deg
  n_zg10         every member's daily 10 hPa height north of 19.5 N
  s, band, sacz, s_*   every member's vortex scalars, equatorial band, convergence-zone ingredients and heat fluxes
  p_*            the members' summed E-P flux quadratics (ep_n members)
The fields are int16, gefs_daily.unpack(tag, q) giving the value.

A file of single members' days (release aifs-subs-hindcast-daily-v1) holds m0_<tag>, the first member's daily field at
1.5 deg. The first member run again from its seed is the one held, which its weekly means show, and the second is then
twice the held mean less the first: member_days(). Where the run did not repeat, both are run again and both kept (m1_).

A start date's normals (aifssubs_hcnormal_<MMDD>.npz, release aifs-subs-ref-v1) are the means over its twenty years by
lead day, under the same names, with the spread of the yearly means of the scalars (s_sd) and of the weekly fields
(sd_<tag>). `normals` also prints the drift: the weekly hindcast mean less the ERA5 normal of the same days, beside the
size that twenty years' sampling alone would give it. What the site takes off its forecasts is the drift of drift_test.py
and mjo_drift.py, measured start by start against ERA5; `drift_at` reads it for a run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
STARTS = ("1222", "1229", "0105", "0112", "0119", "0126", "0202", "0209", "0216", "0223")
SAME = 1.0  # packing steps: weekly means closer than this are the same member's (rounding alone gives 0.3)
REACH = 21  # days: a hindcast start date this far from a run's no longer counts for it
YEARS = (1991, 1993, 1995, 1997, *range(1999, 2005), *range(2007, 2013), 2014, 2016, 2018, 2020)


def start_weights(init, starts):
    """The weight of each hindcast start date (MMDD) for a run started on init: nearer ones weigh more, none past REACH
    days; None where the nearest is more than a week away. The weights sum to one."""
    import pandas as pd

    gap = [
        min(abs((pd.Timestamp(f"{y}-{s[:2]}-{s[2:]}") - init).days) for y in (init.year - 1, init.year, init.year + 1))
        for s in map(str, starts)
    ]
    if min(gap) > 7:
        return None
    w = np.clip(1 - np.array(gap) / REACH, 0, None)
    return w / w.sum()


def drift_at(init, table, name):
    """The drift of a run started on init, (lead day, ...), from a table of drifts by start date (drift_test.py,
    mjo_drift.py): its array `name`, weighed by start_weights; None where the run is too far outside the season."""
    w = start_weights(init, table["starts"])
    return None if w is None else np.tensordot(w, table[name].astype("float64"), 1)


def plan(a):
    """Every start not among the held files, one start date after another."""
    held = set(Path(a.held).read_text().split()) if a.held else set()
    starts = a.starts.split(",") if a.starts else STARTS
    years = [int(y) for y in a.years.split(",")] if a.years else YEARS
    todo = [
        {"id": f"{md}_{y}", "date": f"{y}-{md[:2]}-{md[2:]}", "year": y}
        for md in starts
        for y in years
        if f"{a.prefix}_{md}_{y}.npz" not in held
    ]
    print(json.dumps(todo))


def pack(a):
    import gefs_daily as GD

    part = np.load(a.part)
    n = len(part["members"])
    if n < a.members:
        sys.exit(f"{n} of {a.members} members")
    out = {}
    for k in part.files:
        x = part[k]
        if x.dtype.kind == "f" and not np.isfinite(x).all():
            sys.exit(f"{k}: missing values")
        head, _, tag = k.partition("_")
        if head == "e":
            out[f"d_{tag}"] = GD.pack(tag, x / n)
        elif head in ("w", "m"):
            out[k] = GD.pack(tag, x)
        elif k == "n_zg10":
            out[k] = GD.pack("zg10", x)
        else:
            out[k] = x.astype("float32") if x.dtype == np.float64 else x
    np.savez_compressed(a.out, scalars=np.array([s[0] for s in GD.SCALARS]), **out)
    print(f"{a.out}: {n} members, {Path(a.out).stat().st_size / 1e6:.0f} MB")


def daily(a):
    """The first member's days from its part, if it repeats the held one, else exit 3; both members' from their two parts."""
    import reduce

    GD, _ = reduce.modules()
    parts = [np.load(p) for p in a.parts]
    if len(parts) == 1:
        part, held, apart = parts[0], np.load(a.held), {}
        for t in ("t2m", "zg500"):
            was = GD.unpack(t, held[f"w_{t}"][0])
            apart[t] = float(np.sqrt(np.mean((part[f"w_{t}"][0] - was) ** 2)) * GD.SCALE[t][1])
        print("weekly means against the held member's, RMS in packing steps:", apart)
        if max(apart.values()) > SAME:
            print("the run did not repeat")
            sys.exit(3)
    out = {f"m{i}_{t}": GD.pack(t, z[f"e_{t}"]) for i, z in enumerate(parts) for t in GD.TABLE}
    np.savez_compressed(a.out, **out)
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.0f} MB")


def member_days(days, held, tag):
    """(2, lead day, lat, lon): both members' daily field, from a file of single members' days and the start's own."""
    import gefs_daily as GD

    first = GD.unpack(tag, days[f"m0_{tag}"])
    second = days[f"m1_{tag}"] if f"m1_{tag}" in days.files else None
    return np.stack([first, 2 * GD.unpack(tag, held[f"d_{tag}"]) - first if second is None else GD.unpack(tag, second)])


def normals(a):
    import pandas as pd
    import reduce

    GD, R = reduce.modules()
    files = [Path(a.held) / f"hc_{a.start}_{y}.npz" for y in YEARS]
    if missing := [f.name for f in files if not f.exists()]:
        sys.exit(f"{a.start}: not held: {', '.join(missing)}")
    fields = {f"d_{t}": t for t in GD.TABLE} | {f"m_{t}": t for t in GD.MEMBER25} | {"n_zg10": "zg10"}
    total, weeks, scalars, plain = {}, {t: [] for t in GD.TABLE}, [], {}
    for f in files:
        z = np.load(f)
        for k, t in fields.items():
            x = GD.unpack(t, z[k])
            x = x if k[0] == "d" else x.mean(0)
            total[k] = total.get(k, 0) + x / len(files)
            if k[0] == "d":
                weeks[t].append(GD.weekly(x))
        scalars.append(z["s"].mean(0))
        for k in z.files:
            if k == "band" or k == "sacz" or k.startswith("s_"):
                plain[k] = plain.get(k, 0) + z[k].mean(0) / len(files)
            elif k.startswith("p_") and k[2:] not in reduce.EP_AXES:
                plain[k] = plain.get(k, 0) + z[k] / (int(z["ep_n"]) * len(files))
    sd = {t: np.std(w, axis=0, ddof=1) for t, w in weeks.items()}
    np.savez_compressed(
        a.out,
        years=np.array(YEARS),
        scalars=z["scalars"],
        lev=z["lev"],
        **{k: z[k] for k in z.files if k[2:] in reduce.EP_AXES},
        s=np.mean(scalars, 0),
        s_sd=np.std(scalars, axis=0, ddof=1),
        **{k: GD.pack(fields[k], v) for k, v in total.items()},
        **{f"sd_{t}": v.astype("float32") for t, v in sd.items()},
        **{k: v.astype("float32") for k, v in plain.items()},
    )
    # a leap start year and a common one place the same start on one common-year day: any of them dates the normal
    era5 = reduce.normals(pd.Timestamp(f"2001-{a.start[:2]}-{a.start[2:]}"), GD, R, a.ref)
    w = np.cos(np.deg2rad(R.LAT))[:, None]
    print(f"{a.start}: hindcast mean less the ERA5 1991-2020 normal: global mean / RMS (RMS from sampling alone)")
    for t in GD.TABLE:
        if f"d_{t}" not in era5 or not np.isfinite(era5[f"d_{t}"]).all():
            print(f"  {t:6s} no ERA5 normal")
            continue
        diff = GD.weekly(total[f"d_{t}"]) - GD.weekly(era5[f"d_{t}"])
        rows = []
        for d, s in zip(diff, sd[t]):
            mean, rms, noise = ((x * w).sum() / (w.sum() * d.shape[1]) for x in (d, d**2, s**2 / len(files)))
            rows.append(f"{mean:+.2f}/{rms**0.5:.2f} ({noise**0.5:.2f})")
        print(f"  {t:6s} " + "  ".join(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--held", help="a file naming the packed files already held")
    q.add_argument("--starts", default="", help="only these start dates, MMDD,MMDD (default: all ten)")
    q.add_argument("--years", default="", help="only these years (default: all twenty)")
    q.add_argument("--prefix", default="hc", help="hc: the packed starts; hcd: the files of single members' days")
    q.set_defaults(run=plan)
    q = sub.add_parser("pack")
    q.add_argument("part")
    q.add_argument("--members", type=int, default=2, help="members the start must hold")
    q.add_argument("--out", required=True)
    q.set_defaults(run=pack)
    q = sub.add_parser("daily")
    q.add_argument("parts", nargs="+", help="the first member's part file, or one of each member")
    q.add_argument("--held", required=True, help="the start's packed file")
    q.add_argument("--out", required=True)
    q.set_defaults(run=daily)
    q = sub.add_parser("normals")
    q.add_argument("start", help="MMDD")
    q.add_argument("--held", required=True, help="the directory of packed files")
    q.add_argument("--ref", required=True, help="the ERA5 00 UTC normals the drift is measured against")
    q.add_argument("--out", required=True)
    q.set_defaults(run=normals)
    a = p.parse_args()
    a.run(a)
