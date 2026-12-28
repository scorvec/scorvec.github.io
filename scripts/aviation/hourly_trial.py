#!/usr/bin/env python3
"""Whether the two-model maps do better on aircraft reports made every hour than every third: the shares at the reports
of the hours between, from the HRRR's own hour with the IFS's nearest hour and with the IFS between its two.

    python scripts/aviation/hourly_trial.py OUT --part 0 8
"""

import argparse
import datetime as dt
import json
import urllib.request
from pathlib import Path

import expected as E  # first: it puts scripts/turbulence on the path
import hybrid as Y
import numpy as np

STORE = "https://scorvec-store.b-cdn.net/assets/aviation/"


def held(name):
    ask = urllib.request.Request(STORE + name, headers={"User-Agent": "weather-research"})
    with urllib.request.urlopen(ask, timeout=60) as r:
        return json.load(r)


def shares(us, area, blend):
    got = np.stack([1 - np.interp(a, s, E.QUANTILES, left=0.0) for a, s in zip(us, blend["sky_us"])])
    return np.where(area, np.maximum(got, 1e-4), 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1))
    a = ap.parse_args()
    blend, tops, rows = Y.held(), E.edges(), []
    for tag in held("hours.json")["layers"]["expected"][a.part[0] :: a.part[1]]:
        valid = int(dt.datetime.strptime(tag, "%Y%m%d%H").replace(tzinfo=dt.UTC).timestamp())
        day = [r for r in held(f"expected/{tag}.json")["rows"] if len(r) > 14]
        for off in (-1, 1):
            these = [r for r in day if 60 * off - 30 <= r[0] < 60 * off + 30]
            if not these:
                continue
            try:
                got, area = Y.both(valid + 3600 * off, blend)
                near = got["us"] - Y.between(valid + 3600 * off)[0] + Y.coarse(valid)[0]
            except (RuntimeError, AssertionError, OSError) as err:
                print(f"{tag} {off}: {err}", flush=True)
                continue
            two = [shares(near, area, blend), shares(got["us"], area, blend)], [area, area], Y.LAT, Y.LON
            for r in these:
                b = E.beside(two, tops, r[4], dict(lat=r[1], lon=r[2], fl=r[3]))
                rows.append([tag, *r[:5], r[6], r[7], r[8], r[11], r[12], *b])
            print(tag, off, len(these), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"part{a.part[0]}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
