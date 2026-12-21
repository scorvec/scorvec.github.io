#!/usr/bin/env python3
"""The MJO in every AIFS-SUBS member, days 1-46: the RMM phase diagram and the time-longitude chart of the extended page.

  index     the three-field RMM (15S-15N OLR, 850 and 200 hPa zonal wind on the Wheeler and Hendon patterns), the
            arithmetic of the GEFS chart (gefs_mjo)
  observed  GEFS's own analyses with their trailing 120-day filter, the track of the GEFS chart
  frame     the model has no hindcast to take its climate from, so its first day is tied to the analysis of that day:
                A(L) = [F(L) - mean F(1)] - [O(L) - O(1)] + [G(1) - O(1) - filter]
            F the members, G the analysis, O the observed climatology on the valid day. The model's offset on day 1 is
            gone; the drift it gathers after that is not, and the figure says so
  ENSO      removed as on the GEFS chart (gefs_mjo.enso_removal)
  chart     the ensemble mean of the same anomalies: departures from the 120 days before the start, so the El Nino's
            standing pattern is mostly gone from it

The model's day d holds the 24 h of OLR that end, and the winds, at 00Z d days after the start; day 1 is matched with
the calendar day of the start.

    python aifs_mjo.py --date 20261221 --work DIR --site SITE --cache DIR [--ref DIR]
    -> assets/aifssubs/aifssubs_mjo_{phase,hovmoller}.webp, assets/aifssubs/data/aifssubs_rmm.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before eccodes)
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import aifs_subs as S
import gefs_mjo as M

CAVEAT = (
    "This model has no hindcast: its first day is tied to the analysis, and the drift it gathers after that is not "
    "removed. Its skill for the MJO is not known."
)


def in_frame(band: np.ndarray, init: dt.date, ref: dict, start: np.ndarray, map_now: np.ndarray) -> np.ndarray:
    """(members, 3, days, 240) band means -> normalised channels (members, days, 3, 144). start: the analysis's
    anomaly on the day of the init (3, 144)."""
    f = M.to25(band)
    clim = np.stack(
        [M.obs_clim(ref, M.dkey(init + dt.timedelta(days=k))) for k in range(f.shape[2])], axis=1
    )  # (3, days, 144)
    a = (f - f[:, :, :1].mean(0)) - (clim - clim[:, :1]) + (start - map_now)[:, None]
    return np.moveaxis(a / ref["std"][None, :, None, None], 2, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--work", required=True, help="directory holding the run file of the release")
    ap.add_argument("--site", default=str(HERE.parents[1]))
    ap.add_argument("--cache", required=True, help="where the analyses' band means are kept between runs")
    ap.add_argument("--ref", help="directory holding gefs_mjo_ref.npz (else release gefs-ref-v1)")
    a = ap.parse_args()
    init = dt.datetime.strptime(a.date, "%Y%m%d").date()
    work, site, cache = Path(a.work), Path(a.site), Path(a.cache)
    out = site / "assets" / S.PREFIX
    (out / "data").mkdir(parents=True, exist_ok=True)
    ref = M.load_ref([*([a.ref] if a.ref else []), str(cache)])
    z = np.load(work / f"{S.PREFIX}2_{a.date}.npz")
    band = z["band"].astype("float64")
    n = len(band)

    odates, or1, or2, map_now, anom, _ = M.observed(init, ref, cache / "mjo_anl")
    _, today = M.analysis_days(init, init, cache / "mjo_anl")
    start = M.to25(today[0]) - M.obs_clim(ref, M.dkey(init))
    if not np.isfinite(start).all():  # its last cycle is not out yet: the day before stands in
        print("::warning::no full analysis of the start day: tied to the day before", flush=True)
        start = anom[-1]
    ch = in_frame(band, init, ref, start, map_now)
    m1, m2 = M.channels_rmm(ch, ref)
    M.write_track(
        m1, m2, init, out / "data" / f"{S.PREFIX}_rmm.json", "three-field RMM, ENSO not removed", label=S.NAME
    )
    _, so, sf, _, enso = M.enso_removal(ref, site, init, odates)
    model = (S.PREFIX, S.NAME)
    M.plot_phase(
        init, odates, or1 - so[:, 0], or2 - so[:, 1], m1 - sf[0], m2 - sf[1], n, out, enso, [CAVEAT], model=model
    )
    mean = (ch.mean(0) * ref["std"][None, :, None]).swapaxes(0, 1)  # (3, days, 144) in W/m2 and m/s
    M.plot_hovmoller(
        init, mean, np.zeros(mean.shape[1]), out, model=model, lon=M.LON25, against=", against the 120 days before it"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
