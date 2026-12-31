#!/usr/bin/env python3
"""pireps.py: full answers asked again, repeats dropped. python scripts/turbulence/test_pireps.py"""

import datetime as dt

import pireps as P

END = dt.datetime(2026, 1, 1, 12)


def test_window():
    """every report of a crowded window comes back once the answers are capped"""
    all_ = [
        dict(obsTime=(END - dt.timedelta(minutes=i % 239 + 1)).timestamp(), rawOb=str(i), lon=-179 + i % 350)
        for i in range(3000)
    ]

    def ask(end, hours, west, east):
        lo, hi = (end - dt.timedelta(hours=hours)).timestamp(), end.timestamp()
        return [x for x in all_ if lo <= x["obsTime"] <= hi and west <= x["lon"] <= east][: P.CAP]

    assert len(P.merge([], P.window(END, 4, ask=ask))) == 3000


def test_merge():
    a = dict(obsTime=2, rawOb="a", tbInt1="SEV", temp=None)
    b = dict(obsTime=1, rawOb="b", tbInt1="")
    assert P.merge([a], [a, b]) == [dict(obsTime=1, rawOb="b"), a]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
