#!/usr/bin/env python3
"""low_check.py: reports' ceilings and the scores. python scripts/aviation/test_low_check.py"""

import gzip

import low_check as K
import numpy as np


def test_lowest():
    """The lowest broken or overcast layer; few and scattered are none; a layer without its height is not known"""
    cover = np.array([["FEW", "BKN", "OVC"], ["CLR", "", ""], ["", "", ""], ["VV", "", ""], ["SCT", "OVC", ""]])
    base = np.array([[100, 300, 900], [np.nan] * 3, [np.nan] * 3, [60, np.nan, np.nan], [200, np.nan, np.nan]])
    ceiling, known = K.lowest(cover, base)
    assert known.tolist() == [True, True, False, True, False]
    assert ceiling[known].tolist() == [300, np.inf, 60]


def test_rounded():
    """Bounds reported exactly stay on their own side after single precision"""
    ceiling, sight = K.rounded(np.float32([304.8, 152.4, np.inf]), np.float32([4828.032, 1609.344, 16093.44]))
    assert K.L.category(ceiling, sight).tolist() == [2, 3, 1]


def test_airports():
    """A file as the archive writes it: letters after a null are not read, the nearer report counts, and one with no
    word on the sky does not"""
    from netCDF4 import Dataset

    d = Dataset("made", "w", memory=4096)
    for name, size in (("rec", 3), ("layer", 2), ("word", 8), ("id", 5)):
        d.createDimension(name, size)
    name, cover = (
        d.createVariable(k, "S1", dims)
        for k, dims in (("stationName", ("rec", "id")), ("skyCover", ("rec", "layer", "word")))
    )
    name[:] = np.array([list("KAAA\0"), list("KAAA\0"), list("KBBB\0")], "S1")
    sky = np.full((3, 2, 8), b"\0", "S1")
    sky[0, 0, :3], sky[1, 0, :6], sky[1, 1, :3] = list("CLR"), list("BKN\0XX"), list("OVC")
    cover[:] = sky
    numbers = dict(latitude=[40, 40, 41], longitude=[-90, -90, -91], visibility=[16093.44, 4828.032, 100])
    for k, v in (numbers | dict(timeObs=[7200 - 900, 7200 - 60, 7200])).items():
        d.createVariable(k, "f8", ("rec",))[:] = v
    d.createVariable("skyLayerBase", "f4", ("rec", "layer"), fill_value=-9999.0)[:] = np.ma.masked_less(
        [[-1, -1], [243.84, 609.6], [-1, -1]], 0
    )
    body = d.close()
    K.C.get = lambda url: gzip.compress(bytes(body))
    got = K.airports(7200)
    assert list(got) == ["KAAA"], got
    assert np.allclose(got["KAAA"], (40, -90, 243.84, 4828.032)), got


def test_scores():
    """Counts by hand, a perfect forecast, and a gain over persistence that every resampling has"""
    seen = np.tile([True, True, False, False], 10)
    said = np.tile([True, False, True, False], 10)
    day = np.repeat(np.arange(10), 4)
    s = K.scores(seen, said, ~seen, day)
    assert (s["seen"], s["days"]) == (20, 10)
    assert [s["model"][k][0] for k in ("pod", "far", "csi", "bias")] == [0.5, 0.5, 0.333, 1.0]
    assert s["persistence"]["csi"][0] == 0 and s["csi_gain"] == [0.333, 0.333, 0.333]
    assert K.scores(seen, seen, said, day)["model"]["csi"] == [1.0, 1.0, 1.0]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: ok")
