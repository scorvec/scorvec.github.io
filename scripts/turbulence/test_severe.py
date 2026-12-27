#!/usr/bin/env python3
"""severe.py: sizes, grades and levels read from reports. python scripts/turbulence/test_severe.py"""

import severe as S


def test_size():
    for kind, want in dict(A321="large", A21N="large", B738="large", B39M="large", B77W="large", BCS3="large", CRJ9="regional", E75L="regional", PC12="other", B190="other", C172="other", A35K="large", B350="other", E55P="other").items():  # fmt: skip
        assert S.size(kind) == want, kind


def test_grade():
    for text, want in {"SEV": 5, "CONS SEV": 5, "MOD-SEV": 4, "MOD TO SEV": 4, "LGT-MOD CHOP": 2, "MDT CHOP": 3, "OCNL LGT": 1, "NEG": 0, "EXTRM": 6, "SEV-EXTM": 6, "": None, "350": None}.items():  # fmt: skip
        assert S.grade(text) == want, text


def test_table():
    """a stray quote costs its own row at most"""
    text = 'VALID,URGENT,LAT\n202501151800,F,1\n202501151801,F,"2\n202501151802,T,"3,\n4"\n202501151803,F,5'
    assert [x["LAT"] for x in S.table(text)] == ["1", "2", "3, 4", "5"]


def test_report():
    raw = "SDB UUA /OV PMD295025/TM 1800/FL 410/TP B738/TB SEV /RM MTW NO TS"
    r = S.report(0, 34.8, -118.5, None, "B738", "", raw, "x")
    assert r[3] == 410 and r[5] == "large" and r[6] == 5 and r[8] == 1
    assert S.report(0, 34.8, -118.5, 350, "B738", None, "A UA /OV X/TB LGT/RM SEV TURB RPTD BY OTHERS", "x")[6] == 1
    assert S.report(0, 34.8, -118.5, None, "B738", "SEV", "A UA /OV X/FLDURD/TB SEV", "x") is None


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
