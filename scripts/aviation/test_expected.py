#!/usr/bin/env python3
"""expected.py: the frozen blend, the causes and which reports count. python scripts/aviation/test_expected.py"""

import json
import tempfile
from pathlib import Path

import expected as E
import numpy as np

BLEND = {k: v if k == "index" else np.array(v) for k, v in json.loads(E.BLEND.read_text()).items()}


def test_share():
    """the winters' own air fills the sky evenly, rough air is rare"""
    table = BLEND["table"]
    assert table.shape == (len(BLEND["index"]), 5, E.QUANTILES.size)
    for k in range(5):
        ordinary, rough = table[:, k, 15], table[:, k, 80]
        a, b = (float(E.share_of_sky(v, k, BLEND)) for v in (ordinary, rough))
        assert b < 0.02 < 0.2 < a, (k, a, b)


def test_behind():
    air = dict(far=9999.0, wave=0)
    calm, strong = dict(waveri=0.1, ti1=0.1), dict(waveri=0.95, ti1=0.95)
    assert E.behind(air | dict(far=20.0, wave=1), strong, 900) == "storm"
    assert E.behind(air | dict(wave=1), calm, 0) == "said"
    assert E.behind(air, strong, 900) == "hills" and E.behind(air, strong, 20) == "shear"
    assert E.behind(air, calm, 900) == ""


def test_told():
    """only graded reports of the three hours, from flight level 200 up"""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "pilot").mkdir()
        row = [10, 40.0, -100.0, 350, None, None, "MOD", "", 0, "B738", 1]
        rows = [row, [*row[:3], 90, *row[4:]], [*row[:6], "", *row[7:]], [45, *row[1:]]]
        (Path(d) / "pilot" / "2026010107.json").write_text(json.dumps(dict(rows=rows)))
        got = E.told(Path(d), 1767247200)  # 2026-01-01 06 UTC
        assert [(r["value"], r["wave"], r["type"]) for r in got] == [(3, 1, "B738")]


def test_stormy():
    """rain without CAPE is no storm, a low cloud top stops short of the upper layers, large CAPE is told apart"""
    f = dict(conv_rain=np.zeros((60, 100)), cape=np.full((60, 100), 800.0), conv_top=np.full((60, 100), 15000.0))
    for x, rain in ((10, 3.0), (40, 3.0), (60, 3.0), (80, 3.0)):
        f["conv_rain"][30, x] = rain
    f["cape"][:, 30:50], f["cape"][:, 50:70], f["conv_top"][:, 72:90] = 1200.0, 0.0, 45000.0
    got = E.stormy(f)
    assert list(got[:, 30, 10]) == [1] * 5 and list(got[:, 30, 40]) == [2] * 5 and not got[:, 30, 60].any()
    assert got[0, 30, 80] == 1 and not got[2:, 30, 80].any() and got[0, 30, 14] == 1 and not got[0, 30, 15:20].any()


def test_height():
    assert abs(E.height(50000) / 30.48 - 183) < 2 and abs(E.height(20000) / 30.48 - 387) < 2


def test_nearby():
    """the roughest air within reach, across the date line and into the next layer"""
    lat, edges = np.arange(20, 62.1, 0.25), [180, 240, 300]
    share = np.full((2, lat.size, 1440), 0.5)
    y = 80  # 40N, where a cell is 21 km wide
    share[0, y, 1438] = 0.01

    def reach(x, fl, k=0):
        return E.nearby(share, edges, k, y, x, fl, lat)

    assert reach(0, 200) == 0.01 and reach(4, 200) == 0.5
    assert reach(1438, 250, k=1) == 0.01 and reach(1438, 270, k=1) == 0.5


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
