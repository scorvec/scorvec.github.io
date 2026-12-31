"""overturn_subs: a planted drift is taken off, a forecast that knows the week scores, and one that knows nothing does not,
with its two members' scatter allowed for."""

import tempfile
from pathlib import Path

import build_hadley_clim as B
import numpy as np
import overturn_subs as S
import pandas as pd
from hindcast import STARTS, YEARS


def main():
    rng = np.random.default_rng(0)
    cell = np.exp(-(((B.LAT15 - 8) / 12) ** 2))[None] * np.linspace(-1, 1, S.P_HPA.size)[:, None]
    starts = pd.DatetimeIndex([f"{y}-{md[:2]}-{md[2:]}" for md in STARTS for y in YEARS])
    amp = rng.normal(0, 1.0, (len(starts), len(S.WEEKS)))
    base = -3.0 * cell
    obs = base + amp[..., None, None] * cell
    known = np.where(np.arange(len(S.WEEKS)) < 2, 1.0, 0.0)  # weeks 3 and 4 known, 5 and 6 not
    sd = np.where(known > 0, 0.5, 1.0)  # the members' scatter: as wide as the weeks themselves where nothing is known
    pair = known * amp + sd * rng.normal(0, 1.0, (2, *amp.shape)).mean(0)
    fc = base + pair[..., None, None] * cell + 2.0 * cell  # with a drift of 2
    run = base + (sd * rng.normal(0, 1.0, (101, len(S.WEEKS))))[..., None, None] * cell + 2.0 * cell
    S.hindcast = lambda held: (starts, fc)
    S.run_members = lambda path: (pd.Timestamp("2026-12-30"), run)
    S.truth = lambda s: obs
    S.mmsf.clim_psi = lambda c, mid: S.scores(base)[0]
    S.R.BOOT = 200
    with tempfile.TemporaryDirectory() as d:
        S.REF = Path(d) / "ref.npz"
        doc = S.verify(Path(d), Path(d) / "run.npz")
        psi = doc["targets"]["psi"]
        assert psi["show"] == 2, psi
        assert min(psi["msss"][:2]) > 0.9 and np.abs(psi["msss"][2:]).max() < 0.25, psi
        assert np.allclose(psi["excess"], [0.125, 0.125, 0.5, 0.5], rtol=0.35), psi  # sd^2 / 2 over the weeks' variance
        assert max(psi["msss_no_drift"]) < 0, psi
        with np.load(S.REF) as f:
            for start in ("2027-01-02", "2026-12-30"):
                drift = S.drift_at(pd.Timestamp(start), f, "drift")
                assert np.abs(drift[:2] - 2.0 * cell).max() < 0.25  # the scatter of 20 pairs: 0.08
            assert S.drift_at(pd.Timestamp("2026-11-20"), f, "drift") is None
    q = np.arange(1, 47, dtype=np.float32)[:, None, None] * np.ones((1, 13, 121), np.float32)
    assert np.allclose(S.weekly(q, 1.0)[:, 0, 0], [18, 25, 32, 39])


if __name__ == "__main__":
    main()
    print("overturn_subs: ok")
