#!/usr/bin/env python3
"""The MJO in every AIFS-SUBS member, days 1-46: the RMM phase diagram and the time-longitude chart of the extended page.

  index     the three-field RMM (15S-15N OLR, 850 and 200 hPa zonal wind on the Wheeler and Hendon patterns), the
            arithmetic of the GEFS chart (gefs_mjo)
  observed  GEFS's own analyses with their trailing 120-day filter, the track of the GEFS chart
  frame     the ensemble's first day is tied to the analysis of that day:
                A(L) = [F(L) - mean F(1)] - [O(L) - O(1)] + [G(1) - O(1) - filter]
            F the members, G the analysis, O the observed climatology on the valid day. The model's offset on day 1 is gone
  drift     what the index gathers after that in the model's hindcast is taken off every member of the phase diagram
            (scripts/aifssubs/mjo_drift.py; hindcast start dates near the run's). A run more than a week outside the
            hindcast's season, 22 December to 23 February, keeps its drift, and the figure says which it is
  ENSO      removed as on the GEFS chart (gefs_mjo.enso_removal)
  chart     the ensemble mean less its own mean over the run, by longitude: what moves. The standing pattern (the El
            Nino's, the model's bias) is out of it, and so is any part of the drift that does not change with lead

The model's day d holds the 24 h of OLR that end, and the winds, at 00Z d days after the start; day 1 is matched with
the calendar day of the start, or the day before when that day's analyses are not complete.

    python aifs_mjo.py --date 20261221 --work DIR --site SITE --cache DIR [--ref DIR]
    -> assets/aifssubs/aifssubs_mjo_{phase,hovmoller}.webp, assets/aifssubs/data/aifssubs_rmm.json, aifssubs_rmm_wind.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import textwrap
from pathlib import Path

import pyproj  # noqa: F401  (load pyproj's libproj before eccodes)
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib"), str(HERE.parent / "aifssubs")]
import aifs_subs as S
import gefs_mjo as M
from hindcast import drift_at

DRIFT = "aifssubs_rmm_drift.npz"
CHI_DRIFT = "aifssubs_chi_drift.npz"  # scripts/aifssubs/chi_drift.py


def drift_of(init: dt.date, table) -> tuple[np.ndarray, str]:
    """(the index's drift for this run (days, 2), the figure's line on it and on the model's skill)."""
    day, _, _ = table["day"]
    held, lo, hi = table["day_held_out"]
    skill = (
        f"In its hindcast (20 winters, 2 members) the forecast index follows the observed one to about day {day:.0f} "
        f"(correlation 0.5), to about day {held:.0f} ({lo:.0f}–{hi:.0f}) in the five winters it was not trained on."
    )
    drift = drift_at(pd.Timestamp(init), table, "drift")
    if drift is None:
        return np.zeros(
            table["drift"].shape[1:]
        ), f"Drift not removed: the hindcast does not cover this start date. {skill}"
    return drift, f"The drift measured in its own hindcast is removed. {skill}"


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
    ap.add_argument("--work", required=True, help=f"directory holding the run file of the release and {DRIFT}")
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
    if not np.isfinite(start).all():  # drawn the same day, before its last cycle: the day before stands in
        print("  tied to the analysis of the day before the start", flush=True)
        start = anom[-1]
    ch = in_frame(band, init, ref, start, map_now)
    drift, note = drift_of(init, np.load(work / DRIFT))
    m1, m2 = (m - drift[:, i] for i, m in enumerate(M.channels_rmm(ch, ref)))
    print(f"  {note}\n  drift at days 10, 20, 30, 40: {drift[[9, 19, 29, 39]].round(2).tolist()}", flush=True)
    M.write_track(
        m1, m2, init, out / "data" / f"{S.PREFIX}_rmm.json", "three-field RMM, ENSO not removed", label=S.NAME
    )
    chi_drift = work / CHI_DRIFT
    if chi_drift.exists():  # the wind-only index, for the MJO page's diagram of every ensemble
        wind = drift_at(pd.Timestamp(init), np.load(chi_drift), "rmm_wind")
        std = json.loads((HERE / "data" / "mjo_wind_norm.json").read_text())["pc_wind_std"]
        w1, w2 = M.channels_rmm_wind(ch, ref, std)
        if wind is not None:
            w1, w2 = w1 - wind[:, 0], w2 - wind[:, 1]
        M.write_track(w1, w2, init, out / "data" / f"{S.PREFIX}_rmm_wind.json", "wind-only RMM (U850 + U200)", S.NAME)
    _, so, sf, _, enso = M.enso_removal(ref, site, init, odates)
    model = (S.PREFIX, S.NAME)
    M.plot_phase(
        init,
        odates,
        or1 - so[:, 0],
        or2 - so[:, 1],
        m1 - sf[0],
        m2 - sf[1],
        n,
        out,
        f"{enso}\n{textwrap.fill(note, 150)}",
        model=model,
    )
    mean = band.mean(0) - band.mean((0, 2))[:, None]  # (3, days, 240)
    M.plot_hovmoller(
        init, mean, np.zeros(mean.shape[1]), out, model=model, against=f", against its own {mean.shape[1]}-day mean"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
