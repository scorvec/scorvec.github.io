#!/usr/bin/env python3
"""Checks of mirror_aircraft.py on made-up profiles; nothing is fetched.

python scripts/skewt/test_aircraft.py
"""

import json
import tempfile
from collections import Counter
from datetime import datetime, timedelta, UTC
from itertools import pairwise
from pathlib import Path

import mirror_aircraft as A
import mirror_soundings as M

PLACE = {"id": "KAAA", "n": "Test", "la": 40.0, "lo": -90.0, "e": 200}
WHEN = M.NOW - timedelta(hours=60)


def climb(n=20, top=9000.0, start=230.0, spread=None, lapse=6.5):
    """`spread`: temperature less dewpoint, None without humidity."""
    step = (top - start) / (n - 1)
    temps = [15 - lapse * k * step / 1000 for k in range(n)]
    return [
        {
            "alt": start + k * step,
            "t": t,
            "td": None if spread is None else t - spread,
            "wd": 270.0,
            "ws": 10.0 + k,
            "la": 40.0,
            "lo": -90.1,
        }
        for k, t in enumerate(temps)
    ]


def profile(levels, when=WHEN, src="MADIS"):
    return PLACE | {"time": when, "src": src, "way": "up", "levels": levels}


def test_checks():
    ok = Counter()
    assert A.checked(climb(), 200, ok) and not ok
    for levels, why in (
        (climb(n=8), "few levels"),
        (climb(top=2000.0), "shallow"),
        (climb(start=1500.0), "starts high"),
        (climb(lapse=14.0), "impossible lapse"),
    ):
        stats = Counter()
        assert A.checked(levels, 200, stats) is None and stats == {why: 1}, (why, stats)


def test_repeated_levels_and_spikes():
    twice = [L for L in climb() for _ in range(2)]
    twice[20] = twice[21] = dict(twice[20], t=twice[20]["t"] + 25)
    out = A.checked(twice, 200, Counter())
    assert len(out) == 19 and all(b["p"] < a["p"] for a, b in pairwise(out))


def test_ends_below_a_gap():
    levels = climb(n=40)
    out = A.checked(levels[:25] + levels[36:], 200, Counter())
    assert len(out) == 25


def test_humidity_is_all_or_nothing():
    some = climb(spread=5.0)
    for L in some[5:]:
        L["td"] = None
    assert all(L["td"] is None for L in A.checked(some, 200, Counter()))
    assert A.checked(climb(spread=5.0), 200, Counter())[0]["td"] == 10.0


def test_best_of_the_hour():
    dry, moist = profile(climb(n=40)), profile(climb(spread=5.0))
    best = A.best_of([dry, moist], Counter())
    assert len(best) == 1 and next(iter(best.values()))["levels"][0]["td"] is not None


def test_nearest_airport():
    other = PLACE | {"id": "KBBB", "lo": -90.2}
    assert A.nearest([PLACE, other], 40.0, -90.17)["id"] == "KBBB"
    assert A.nearest([PLACE, other], 41.0, -90.0) is None


def test_reports_joined():
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rows = [("x", "up", t0 + timedelta(minutes=k), 40.0, -90.0, L) for k, L in enumerate(climb())]
    assert len(A.joined(rows + rows, [PLACE], Counter())) == 1
    later = [("x", "up", t + timedelta(hours=3), la, lo, L) for _, _, t, la, lo, L in rows]
    assert len(A.joined(rows + later, [PLACE], Counter())) == 2


def test_only_public_hours_are_asked_for():
    hours = A.due({"madis": {}})
    assert max(hours) + timedelta(hours=1 + A.CLOSED_H) <= M.NOW
    assert max(hours) not in A.due({"madis": {M._tag(max(hours)): "read"}})


def test_files_kept_and_dropped():
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        first, second = Path(a), Path(b)
        (first / "aircraft").mkdir()
        (second / "aircraft").mkdir()
        have = A.carried(None, first)
        old = M.NOW - timedelta(hours=A.KEEP_H["WIS2"] + 1)
        A.added(first, have, A.best_of([profile(climb())], Counter()))
        A.added(first, have, A.best_of([profile(climb(), old, "WIS2")], Counter()))
        A.written(first, have)
        assert len(json.loads((first / "aircraft.json").read_text())["entries"]["KAAA"]["hours"]) == 2
        again = A.carried(first, second)
        assert [h[1] for h in again["entries"]["KAAA"]["hours"]] == ["MADIS"]
        files = [f.name for f in (second / "aircraft").iterdir()]
        assert files == [f"KAAA_{M._tag(WHEN)}.csv"]
        head, row = (second / "aircraft" / files[0]).read_text().splitlines()[:2]
        assert head == M.HEADER.strip() and row.split(",")[6] == "nan"
        assert row.split(",")[1:3] == ["-90.1000", "40.0000"]  # where the aircraft was, not the airport
        assert A.added(second, again, A.best_of([profile(climb(n=12))], Counter())) == 0  # fewer levels: not replaced


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
