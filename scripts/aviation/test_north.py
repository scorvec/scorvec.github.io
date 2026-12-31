#!/usr/bin/env python3
"""north.py: where its models are, how their maps are joined, and what is still to be made. python scripts/aviation/test_north.py"""

import datetime as dt
import json
import tempfile
from pathlib import Path

import expected as E  # first: it puts scripts/turbulence on the path
import hybrid as Y
import north as N
import numpy as np
import reports as R
from PIL import Image, PngImagePlugin

LAT, LON = N.LAT, N.LON


def at(a, lat, lon):
    return a[..., np.abs(LAT - lat).argmin(), np.abs(LON - lon).argmin()]


def test_within():
    """St Elias in the HRRR of Alaska, Jasper in the RRFS alone, Banff and Montreal in the HRRR of the 48 States alone; Edmonton,
    Goose Bay and Mexico City in none"""
    alaska, us, rrfs = (N.within(a) for a in (N.ALASKA, N.STATES, N.NORTH))
    for lat, lon, want in ((60.3, -140.9, (1, 0, 1)), (52.9, -118.1, (0, 0, 1)), (51.2, -115.6, (0, 1, 0)), (53.5, -113.5, (0, 0, 0)), (45.5, -73.6, (0, 1, 0)), (53.3, -60.4, (0, 0, 0)), (19.4, -99.1, (0, 0, 0))):  # fmt: skip
        assert tuple(int(at(a, lat, lon) > 0) for a in (alaska, us, rrfs)) == want, (lat, lon)
    for area, far in ((N.ALASKA, alaska), (N.STATES, us), (N.NORTH, rrfs)):
        assert ((far > 0) == Y.cells(area)[2]).all()


def test_half():
    """without its turbulent energy the HRRR's part is what the other fields give"""
    blend = Y.held()
    mean, sd, w = Y.halves(blend)[1]
    x = np.random.default_rng(0).random((20, len(Y.FINE)))
    k = Y.FINE.index("tke")
    x[:, k] = mean[k]
    a, b, c = N.half(blend)
    whole = ((x - mean) / sd) @ w[1:]
    assert np.allclose(whole, c[0] + ((np.delete(x, k, axis=1) - a) / b) @ c[1:])


def test_told():
    """the RRFS's totals become the HRRR's at the same rank, and go on beyond the last"""
    match = np.array([[0.0, 2.0, 5.0], [0.0, 1.0, 3.0]])
    assert np.allclose(N.told(np.array([-1.0, 0.5, 2.0, 4.0]), match), [-1.0, 1.0, 3.5, 6.0])


def test_eased():
    """the first map well inside it, half and half midway through its edge, the second beyond"""
    far = np.array([[250.0, 50.0, -10.0, -10.0]])
    one = np.where(far > 0, 1.0, np.nan)[None]
    two = np.array([[[3.0, 3.0, 3.0, np.nan]]])
    got = N.eased([(one, far), (two, np.array([[200.0, 200.0, 200.0, -10.0]]))])
    assert np.allclose(got[0, 0, :3], [1.0, 2.0, 3.0]) and np.isnan(got[0, 0, 3])
    alone = N.eased([(one, far)])
    assert np.allclose(alone[0, 0, :2], 1.0)


def test_carried():
    """a gap takes the nearest value, and how far off that is, by the degree of longitude of its own latitude"""
    a = np.full((1, LAT.size, LON.size), np.nan)
    a[0, :, :100] = 2.0
    a[0, :, 700:] = 3.0
    got, far = N.carried(a)
    assert (got[0, :, :300] == 2.0).all() and (got[0, :, 500:] == 3.0).all() and far[50, 0] == 0
    north, south = (11.12 * np.cos(np.deg2rad(m)) for m in N.MIDDLES)
    assert np.isclose(at(far, 60.0, LON[109]), 10 * north) and np.isclose(at(far, 40.0, LON[109]), 10 * south)


def test_painted():
    """rough air as it is, air below the floor alike, 1 where there are no waves, 0 out of reach"""
    a = np.array([[[2.0, 0.3, 0.0, np.nan]]])
    assert N.painted(a).tolist() == [[160, 24, 1, 0]] and N.painted(a, 40).tolist() == [[160, 40, 1, 0]]


def test_storms():
    """each part of the map from its own source: the HRRR of Alaska, that of the 48 States, and the world's nearest hour,
    which has no echo tops"""
    valid = 1798761600 + 3600  # an hour after one of the world's
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        world = np.zeros((5, 721, 1440), np.uint8)
        world[2] = 128
        (out / "storm_world").mkdir()
        for t, a in ((valid - 3600, world), (valid + 7200, 0 * world)):
            Image.fromarray(np.concatenate(a)).save(out / "storm_world" / f"{R.hour_of(t)}.png")
        layer = {N.ALASKA: 1, N.STATES: 3}
        size = LAT.size, LON.size
        real, Y.storms = Y.storms, lambda valid, lead, area: (np.arange(5)[:, None, None] == np.full((1, *size), layer[area]), np.full(size, 3000.0 * layer[area]))  # fmt: skip
        try:
            got, tops = N.storms(out, valid, 10)
        finally:
            Y.storms = real
    for lat, lon, want, top in (
        (60.3, -140.9, 1, 3000),
        (51.2, -115.6, 3, 9000),
        (54.5, -118.0, 2, 0),
        (19.4, -99.1, 2, 0),
    ):
        assert np.flatnonzero(at(got, lat, lon)).tolist() == [want] and at(tops, lat, lon) == top, (lat, lon)


def test_made():
    """an hour ahead leaves the storms' reach and, in steps of 500 ft, their echo tops, the low sky's two pictures and
    the icing's; named with /low or /ice, those alone"""
    reach, tops = np.zeros((5, LAT.size, LON.size), bool), np.zeros((LAT.size, LON.size))
    reach[:2, 100, 200], tops[100, 200] = True, 7620.0
    low = np.full((LAT.size, LON.size), 3, np.uint8), np.full((LAT.size, LON.size), 25, np.uint8)
    calls = []
    kept, N.hour, N.storms = (
        (N.hour, N.storms, N.L.pictures, N.I.pictures),
        lambda *a: calls.append(a[1]),
        lambda run, valid, lead: (reach, tops),
    )
    N.L.pictures = lambda valid, lead, areas, pool: low
    N.I.pictures = lambda valid, lead, areas, pool: low
    try:
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "ahead" / "2026010100"
            run.mkdir(parents=True)
            N.make(Path(d), ["2026010112+12", "2026010113+13/low", "2026010114+14/ice"], None)
            a, b = (np.asarray(Image.open(run / n / "2026010112.png")) for n in N.STORMS)
            for tag in ("2026010112", "2026010113"):
                c, e = (np.asarray(Image.open(run / n / f"{tag}.png")) for n in N.L.MAPS)
                assert c.shape == e.shape == (LAT.size, LON.size) and (c == 3).all() and (e == 25).all()
            for tag in ("2026010112", "2026010114"):
                assert (np.asarray(Image.open(run / N.I.MAPS[0] / f"{tag}.png")) == 3).all()
            assert (
                not (run / N.I.MAPS[0] / "2026010113.png").exists()
                and not (run / "cat_north" / "2026010114.png").exists()
            )
            assert len(calls) == 1 and not (run / "storm_north" / "2026010113.png").exists()
    finally:
        N.hour, N.storms, N.L.pictures, N.I.pictures = kept
    assert a.shape == (5 * LAT.size, LON.size) and a[100, 200] == a[LAT.size + 100, 200] == 255 and a.sum() == 510
    assert b.shape == (LAT.size, LON.size) and b[100, 200] == 50 and np.count_nonzero(b) == 1


def test_owed():
    """what is still to be made is shared out, and the page goes over to a run once nearly all its hours to come are there"""
    now = int(dt.datetime.now(dt.UTC).timestamp()) // 3600 * 3600
    kept, N.due = N.due, lambda out: ["2026010100"]
    try:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            assert N.owed(out) == ["2026010100"]
            run = R.hour_of(now - 5 * 3600)
            N.write(out, "ahead", run, [])
            ahead = N.to_come(run)
            shares = N.owed(out)
            names = " ".join(shares).split()
            assert len(shares) == N.PARTS and sorted(names) == sorted(
                [f"{h}+{v}" for h, v in ahead.items()] + ["2026010100"]
            )
            assert 43 <= len(ahead) <= 44 and ahead[R.hour_of(now + 3600)] == 6
            files = [f"assets/aviation/ahead/{run}/{n}/{h}.png" for h in list(ahead)[:-6] for n in (*N.MAPS, *N.STORMS)]
            N.ready(out, files)
            assert N.shown(out, "north") is None
            files += [
                f"assets/aviation/ahead/{run}/{n}/{h}.png" for h in list(ahead)[-6:-2] for n in (*N.MAPS, *N.STORMS)
            ]
            N.ready(out, files)
            got = json.loads((out / "north.json").read_text())
            assert got["run"] == run and len(got["hours"]) == len(ahead) - 2 and len(got["levels"]) == 5
            assert got["low"] == []
            files += [f"assets/aviation/ahead/{run}/{n}/{h}.png" for h in list(ahead)[:3] for n in N.L.MAPS]
            N.ready(out, files)
            got = json.loads((out / "north.json").read_text())
            assert got["low"] == list(ahead)[:3] and got["ice"] == [] and got["span"] == list(N.SPAN)
            files += [f"assets/aviation/ahead/{run}/{n}/{h}.png" for h in list(ahead)[:2] for n in N.I.MAPS]
            N.ready(out, files)
            assert json.loads((out / "north.json").read_text())["ice"] == list(ahead)[:2]
            for f in files:
                g = out / f.removeprefix("assets/aviation/")
                g.parent.mkdir(parents=True, exist_ok=True)
                g.touch()
            names = " ".join(N.owed(out)).split()
            low, ice = ([q for q in names if q.endswith(word)] for word in ("/low", "/ice"))
            assert (
                len(names) == 3 + len(low) + len(ice)
                and len(ice) == len(ahead) - 4
                and len(low) == len(ahead) - 5
                and not set(low) & {f"{h}+{v}/low" for h, v in list(ahead.items())[:3]}
            )
    finally:
        N.due = kept


def test_second():
    """the hours of a forecast hour whose two maps are both there"""
    with tempfile.TemporaryDirectory() as d:
        for n, tags in (("north", ("2026010105", "2026010106")), ("north_wave", ("2026010106", "2026010107"))):
            (Path(d) / n).mkdir()
            for t in tags:
                Image.fromarray(np.full((5 * LAT.size, LON.size), 80, np.uint8)).save(Path(d) / n / f"{t}.png")
        got = E.second(Path(d), 1767247200)  # 2026-01-01 06 UTC
        assert list(got) == [0] and np.allclose(got[0][0][0], 0.1)


def test_wanted():
    """a map is made once, and once more when it is early and its own run is out"""
    kept, out = E.is_out, set()
    E.is_out = out.__contains__
    try:
        with tempfile.TemporaryDirectory() as d:
            assert N.wanted(Path(d), 1767250800)  # 2026-01-01 07 UTC
            note = PngImagePlugin.PngInfo()
            note.add_text("early", "1")
            for n in N.MAPS:
                (Path(d) / n).mkdir()
                Image.new("L", (4, 4)).save(Path(d) / n / "2026010107.png", pnginfo=note)
            out.add(1767247200)
            assert E.maps(Path(d), 1767247200) == [[1, True]] and not N.wanted(Path(d), 1767250800)
            out.add(1767258000)
            assert N.wanted(Path(d), 1767250800)
    finally:
        E.is_out = kept


def test_beside():
    """a report reads the picture at its place; none outside the area"""
    picture = np.zeros((5 * LAT.size, LON.size))
    y, x = np.abs(LAT - 40).argmin(), np.abs(LON + 100).argmin()
    picture[:, x - 50 : x + 50] = 1
    picture[2 * LAT.size + y, x] = 2 * E.STEPS
    share, area = N.share(picture)
    two = [share, share], [area, area & (LON[x] - 2 < LON)], LAT, LON
    at = lambda lon, k=2: E.beside(two, E.edges(), k, dict(lat=40.0, lon=lon, fl=320))  # noqa: E731
    assert at(-100.0) == [0.01] * 4 and at(-100.4)[0] > 0.9 and at(-100.4)[1] == 0.01
    assert at(-103.0)[1] > 0.9 and at(-103.0)[2:] == [None, None] and at(-120.0) == [] and at(10.0) == []


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
