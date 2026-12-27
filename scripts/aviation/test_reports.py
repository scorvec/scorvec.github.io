#!/usr/bin/env python3
"""reports.py: what is kept, what is thinned and what is never written. python scripts/aviation/test_reports.py"""

import datetime as dt
import json

import numpy as np
import reports as R

T0 = dt.datetime(2026, 1, 1, 6, tzinfo=dt.UTC).timestamp()


def test_pilot():
    base = dict(
        obsTime=T0 + 600, lat=40.0, lon=-100.0, fltLvl=350, pirepType="PIREP", acType="B738", rawOb="UA /TB NEG"
    )
    got = R.pilot([
        base | dict(tbInt1="NEG"), base | dict(tbInt1="NEG"), base | dict(tbInt1=""),
        base | dict(pirepType="AIREP", acType="ABC123", rawOb="ARP ABC123", tbInt1="MOD"),
        base | dict(rawOb="UA /RM LLWS +15", lat=41.0),
    ])  # fmt: skip
    rows = got["2026010106"]
    assert len(rows) == 3 and "ABC1" not in json.dumps(rows)
    assert sum(r[8] for r in rows) == 1 and {r[6] for r in rows} == {"NEG", "MOD", ""}


def air(n, **more):
    a = {k: np.zeros(n) for k in ("edr", "lat", "lon", "ft", "t", "ws", "wd")}
    return a | dict(time=np.full(n, T0 + 120), plane=np.array([str(i) for i in range(n)])) | more


def test_edr():
    """strong readings all stay, a calm box keeps its strongest, a stuck sensor goes"""
    a = air(6, edr=np.array([0.3, 0.12, 0.02, 0.05, 0.01, 0.03]), lat=np.array([0.1, 0.2, 5.1, 5.2, 0.3, 9.0]))
    assert sorted(r[4] for r in R.edr_rows("2026010106", a)) == [0.03, 0.05, 0.12, 0.3]
    stuck = air(6, edr=np.full(6, 0.4), plane=np.array(["x"] * 6))
    assert R.edr_rows("2026010106", stuck) == []


def test_air():
    """one of a box, a report with a wind before one without; no names"""
    a = air(3, ws=np.array([np.nan, 10.0, 20.0]), lat=np.array([0.1, 0.2, 40.0]))
    rows = R.air_rows("2026010106", a, "m")
    assert [r[6] for r in rows] == [19, 39] and rows[0][0] == 2


def test_due():
    now = dt.datetime(2026, 1, 5, 6, 30, tzinfo=dt.UTC)
    got = R.due({"2026010305"}, now, 3)
    assert [f"{h:%Y%m%d%H}" for h in got] == ["2026010304", "2026010303", "2026010302"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
