"""How unusual the forecast wave driving is: each ensemble's 100 hPa eddy heat flux against every ERA5 value at the same
time of year.

The reference is reference/vt100_era5.nc (build_vt100_clim.py's ERA5 record, 1990-11 to 2026-10): the zonal-mean
[v'T'] at 100 hPa, 45-75 deg, all waves and waves 1 and 2, at 00 and 12 UTC. A member's peak
over days 1-15 is the highest of its values, so it is ranked among ERA5's own peaks: the highest value of every spell of
the same length and sampling hours ending within WINDOW days of the forecast's last calendar day (a 366-slot calendar),
in every year. Ranked among single values instead, an ordinary member's peak would pass the 99th percentile 8-19 % of the
time. The ensemble mean is not ranked: it is smoother than any single evolution, and ERA5 has nothing like it.
  daily   the single fields (the forecast's daily steps against ERA5's 00 and 12 UTC values)
  ten     the trailing TEN-day mean of the total flux, the SSW warning meter's measure (the members' paths through the
          analysed days, heatflux100.member_paths, against the ten-day means of ERA5's daily series)
For each: every member's peak, ERA5's peaks (10th, 50th, 90th and 99th percentiles and the highest, the record), the
median member's percentile, the share of members at or above the 99th and above the record, and the control's peak.
Descriptive ranks of a forecast against a 36-year record, not a test. The heat-flux scripts (heatflux100.py,
heatflux100_ext.py) add the block to their JSON ("records"); the stratosphere page draws the chart from the five.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from quantmet.degdays import doy366

REF = Path(__file__).resolve().parent / "reference" / "vt100_era5.nc"
WINDOW = 15  # days either side of the calendar date
TEN = 10  # the warning meter's window (heatflux100_warning.json window_days)
KEYS = ("tot", "k1", "k2")


class Era5:
    """The ERA5 samples: the 00/12 UTC values per hemisphere and key, and the ten-day means of the daily total."""

    def __init__(self, path: Path = REF):
        import xarray as xr

        with xr.open_dataset(path) as d:
            t = pd.DatetimeIndex(d.time.values)
            hours = pd.to_timedelta(np.tile(d.hour.values, len(t)), unit="h")
            self.inst, self.ten = {}, {}
            for hemi in ("nh", "sh"):
                for k in KEYS:
                    s = pd.Series(d[f"{hemi}_{k}"].values.ravel(), index=t.repeat(d.hour.size) + hours)
                    self.inst[hemi, k] = s.dropna()
                daily = d[f"{hemi}_tot"].to_pandas().mean(axis=1)  # NaN where both hours are missing
                self.ten[hemi] = daily.rolling(TEN, min_periods=TEN).mean().dropna()
        self.period = f"{t[0]:%Y-%m-%d}..{t[-1]:%Y-%m-%d}"

    def rank(self, s: pd.Series, value: float, when: pd.Timestamp) -> float:
        """The percentile of one day's `value` among the samples of s within WINDOW days of `when`'s calendar date."""
        d = np.abs(doy366(s.index) - doy366(pd.DatetimeIndex([when]))[0])
        w = s[np.minimum(d, 366 - d) <= WINDOW]
        return 100.0 * float((w.values < value).mean())

    @staticmethod
    def peaks(s: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
        """ERA5's peaks over windows like the forecast's: the maximum of s over every complete window as long as
        days[0]..days[-1], on the forecast's hours of the day, ending within WINDOW days of days[-1]'s calendar date
        (indexed by the window's end).
        ERA5 is sampled at a few hours only: a forecast hour it does not hold (a 06 or 18 UTC run's) takes the sampled
        hour before it, so a window still holds as many values as the forecast's."""
        have = np.array(sorted(set(s.index.hour)))
        hours = {int(have[have <= h].max()) if (have <= h).any() else int(have.max()) for h in set(days.hour)}
        sub = s[s.index.hour.isin(hours)]
        if sub.empty:
            return sub
        span = days[-1] - days[0]
        roll = sub.rolling(span, closed="both")
        top, n = roll.max(), roll.count()
        ok = (n >= len(days)) & (sub.index - span >= sub.index[0])
        top = top[ok]
        d = np.abs(doy366(top.index) - doy366(pd.DatetimeIndex([days[-1]]))[0])
        return top[np.minimum(d, 366 - d) <= WINDOW]


def _summary(ref: Era5, s: pd.Series, x: np.ndarray, days, ctrl: np.ndarray | None) -> dict:
    """The block of one measure: x (member, day) over the forecast days."""
    top = ref.peaks(s, days)
    peak = np.nanmax(x, axis=1)
    pct = 100.0 * (top.to_numpy()[None, :] < peak[:, None]).mean(1)
    end = top.idxmax()
    record = s[(s.index >= end - (days[-1] - days[0])) & (s.index <= end)].idxmax()
    out = {
        "era5": {
            **{f"p{q}": round(float(np.percentile(top, q)), 1) for q in (10, 50, 90, 99)},
            "record": round(float(top.max()), 1),
            "record_date": f"{record:%Y-%m-%d}",
        },
        "peaks": np.round(np.sort(peak), 1).tolist(),
        "median": round(float(np.median(peak)), 1),
        "median_pct": round(float(np.median(pct)), 1),
        "share_p99": round(float((pct >= 99.0).mean()), 3),
        "share_record": round(float((peak > top.max()).mean()), 3),
    }
    if ctrl is not None:
        c = float(np.nanmax(ctrl))
        out["control"] = {"peak": round(c, 1), "pct": round(100.0 * float((top < c).mean()), 1)}
    return out


def block(ref: Era5, hemi: str, valid, mem: dict, ctrl: dict | None, obs: pd.DataFrame | None, paths, init) -> dict:
    """The JSON block of one hemisphere: mem/ctrl {tot, k1, k2: (member, lead) / (lead,)} at the valid times (the
    model's error removed, as on the figure); obs the analysed daily series (heatflux100.history_frame); paths the
    members' daily total through the analysed days (member_paths) for the ten-day mean."""
    valid = pd.DatetimeIndex(valid)
    fc = (valid > pd.Timestamp(init)) & (valid <= pd.Timestamp(init) + pd.Timedelta(days=15))
    days = valid[fc]
    out = {"period": ref.period, "window_days": WINDOW, "measures": {}}
    if obs is not None and len(obs) >= TEN:
        day = obs.index[-1]
        ten = float(obs["tot"].iloc[-TEN:].mean())
        out["analysis"] = {"date": f"{day:%Y-%m-%d}", "tot": round(float(obs["tot"].iloc[-1]), 1),
                           "tot_pct": round(ref.rank(ref.inst[hemi, "tot"], obs["tot"].iloc[-1], day), 1),
                           "ten": round(ten, 1), "ten_pct": round(ref.rank(ref.ten[hemi], ten, day), 1)}  # fmt: skip
    for k in KEYS:
        c = None if ctrl is None else np.asarray(ctrl[k])[fc]
        out["measures"][k] = _summary(ref, ref.inst[hemi, k], np.asarray(mem[k])[:, fc], days, c)
    if paths is not None:
        roll = paths.rolling(TEN, min_periods=TEN).mean()
        roll = roll[(roll.index > pd.Timestamp(init)) & (roll.index <= pd.Timestamp(init) + pd.Timedelta(days=15))]
        if len(roll):
            out["measures"]["ten"] = _summary(ref, ref.ten[hemi], roll.to_numpy().T, roll.index, None)
    return out
