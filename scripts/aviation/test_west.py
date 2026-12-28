#!/usr/bin/env python3
"""west.py: where its models are, and how their maps are joined. python scripts/aviation/test_west.py"""

import datetime as dt
import json
import tempfile
from pathlib import Path

import expected as E  # first: it puts scripts/turbulence on the path
import hybrid as Y
import numpy as np
import reports as R
import west as W
from PIL import Image

LAT, LON = W.ALASKA.lat, W.ALASKA.lon


def at(a, lat, lon):
    return a[..., np.abs(LAT - lat).argmin(), np.abs(LON - lon).argmin()]


def test_within():
    """St Elias in the HRRR of Alaska, Jasper in the RRFS alone, Banff in the HRRR of the 48 States alone"""
    alaska, us, rrfs = (W.within(a) for a in (W.ALASKA, Y.Area(Y.US.grid, *W.SPAN, Y.US.edge), W.NORTH))
    for lat, lon, want in ((60.3, -140.9, (1, 0, 1)), (52.9, -118.1, (0, 0, 1)), (51.2, -115.6, (0, 1, 0)), (53.5, -113.5, (0, 0, 0))):  # fmt: skip
        assert tuple(int(at(a, lat, lon) > 0) for a in (alaska, us, rrfs)) == want, (lat, lon)
    for area, far in ((W.ALASKA, alaska), (W.NORTH, rrfs)):
        assert ((far > 0) == Y.cells(area)[2]).all()


def test_half():
    """without its turbulent energy the HRRR's part is what the other fields give"""
    blend = Y.held()
    mean, sd, w = Y.halves(blend)[1]
    x = np.random.default_rng(0).random((20, len(Y.FINE)))
    k = Y.FINE.index("tke")
    x[:, k] = mean[k]
    a, b, c = W.half(blend)
    whole = ((x - mean) / sd) @ w[1:]
    assert np.allclose(whole, c[0] + ((np.delete(x, k, axis=1) - a) / b) @ c[1:])


def test_told():
    """the RRFS's totals become the HRRR's at the same rank, and go on beyond the last"""
    match = np.array([[0.0, 2.0, 5.0], [0.0, 1.0, 3.0]])
    assert np.allclose(W.told(np.array([-1.0, 0.5, 2.0, 4.0]), match), [-1.0, 1.0, 3.5, 6.0])


def test_eased():
    """the first map well inside it, half and half midway through its edge, the second beyond"""
    far = np.array([[250.0, 50.0, -10.0, -10.0]])
    one = np.where(far > 0, 1.0, np.nan)[None]
    two = np.array([[[3.0, 3.0, 3.0, np.nan]]])
    got = W.eased([(one, far), (two, np.array([[200.0, 200.0, 200.0, -10.0]]))])
    assert np.allclose(got[0, 0, :3], [1.0, 2.0, 3.0]) and np.isnan(got[0, 0, 3])
    alone = W.eased([(one, far)])
    assert np.allclose(alone[0, 0, :2], 1.0)


def test_carried():
    """a gap takes the nearest value, and how far off that is"""
    a = np.full((1, LAT.size, LON.size), np.nan)
    a[0, :100] = 2.0
    got, far = W.carried(a)
    assert (got == 2.0).all() and far[50, 0] == 0 and np.isclose(far[104, 0], 5 * 11.12)


def test_cut():
    """a place of the map of the United States is at the same place of this one; none where that map has none"""
    us = np.zeros((2, Y.US.lat.size, Y.US.lon.size))
    y, x = np.abs(Y.US.lat - 50.0).argmin(), np.abs(Y.US.lon + 120.0).argmin()
    us[1, y, x], us[1, y, x + 1] = 2 * E.STEPS, 1
    got = W.cut(us.reshape(-1, Y.US.lon.size))
    assert at(got, 50.0, -120.0)[1] == 2.0 and at(got, 50.0, -119.9)[1] == 0 and np.isfinite(got).sum() == 2


def test_storms():
    """each part of the map from its own source: the HRRR of Alaska, that of the 48 States, and the world's nearest hour"""
    valid = 1798761600 + 3600  # an hour after one of the world's
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        world, us = np.zeros((5, 721, 1440), np.uint8), np.zeros((5, Y.US.lat.size, Y.US.lon.size), np.uint8)
        world[2], us[3] = 128, 255
        for kind, t, a in (("storm_world", valid - 3600, world), ("storm_world", valid + 7200, 0 * world), ("storm", valid, us)):  # fmt: skip
            (out / kind).mkdir(exist_ok=True)
            Image.fromarray(np.concatenate(a)).save(out / kind / f"{R.hour_of(t)}.png")
        real, Y.storms = (
            Y.storms,
            lambda valid, lead, area: np.arange(5)[:, None, None] == np.ones((1, LAT.size, LON.size)),
        )
        try:
            got = W.storms(out, valid, 10)
        finally:
            Y.storms = real
    for lat, lon, layer in ((60.3, -140.9, 1), (51.2, -115.6, 3), (54.5, -118.0, 2), (69.0, -114.0, 2)):
        assert np.flatnonzero(at(got, lat, lon)).tolist() == [layer], (lat, lon)


def test_ready():
    """a run is the page's once nearly all its hours to come are made; until then what is owed is shared out"""
    now = int(dt.datetime.now(dt.UTC).timestamp()) // 3600 * 3600
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        run = out / "ahead" / R.hour_of(now - 5 * 3600)
        for n in ("us", *W.MAPS):
            (run / n).mkdir(parents=True)
        for h in range(-3, 40):
            (run / "us" / f"{R.hour_of(now + 3600 * h)}.png").touch()
        _, every, ahead, owed = W.hours(out)
        assert len(every) == 43 and every[0][1] == 2 and ahead == owed and 39 <= len(owed) <= 40
        for t, _ in owed[:-6]:
            for n in W.MAPS:
                (run / n / f"{R.hour_of(t)}.png").touch()
        W.ready(out)
        assert not (out / "west.json").exists() and len(W.hours(out)[3]) == 6
        for t, _ in owed[-6:-2]:
            for n in W.MAPS:
                (run / n / f"{R.hour_of(t)}.png").touch()
        W.ready(out)
        got = json.loads((out / "west.json").read_text())
        assert got["run"] == run.name and len(got["hours"]) == len(owed) - 2 and len(got["levels"]) == 5


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
