"""The ECMWF ensembles' MJO phase figure: one run's RMM (rmm.compute_rmm) drawn by the site's shared wheel
(scripts/lib/mjo_wheel.py), AIFS-ENS with IFS-ENS beside it once that has landed.

Usage:
    python src/plot.py --rmm data/aifs/rmm_20240601_00z.nc \
                       --obs-rmm data/era5/obs_rmm.nc \
                       --out plots/rmm_20240601_00z.webp
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import house

house.apply()
import mjo_wheel
import numpy as np
import pandas as pd
import xarray as xr


def _track(ds: xr.Dataset, key: str, label: str, init: pd.Timestamp) -> dict:
    """One ensemble's members in the wheel's terms. Day 0 is the analysis, so the mean track starts on the control's
    value there, the one run_rmm.append_truth archives as observed: the members are perturbed at the start, and their
    mean would sit a little off the observed track's newest point."""
    lead = ds["lead_day"].values.astype(float)
    m1, m2 = ds["rmm1"].values, ds["rmm2"].values
    members = [str(x) for x in ds["member"].values]
    cf = members.index("cf") if "cf" in members else 0
    return {
        "key": key,
        "label": label,
        "t": init + pd.to_timedelta(lead, unit="D"),
        "lead": lead,
        "m1": m1,
        "m2": m2,
        "first": (m1[cf, 0], m2[cf, 0]),
        "join": False,
    }


def plot_rmm(
    rmm: xr.Dataset,
    obs: xr.Dataset | None = None,
    out_path: Path | None = None,
    ifs: xr.Dataset | None = None,
    title: str | None = None,
    footer=(),
) -> None:
    date, hour = rmm.attrs.get("init_date", ""), rmm.attrs.get("init_time", "00")
    init = pd.Timestamp(f"{date[:4]}-{date[4:6]}-{date[6:8]} {hour}:00")
    name = rmm.attrs.get("model_label", "AIFS")
    ens = name if name.upper().endswith("ENS") else f"{name}-ENS"
    tracks = [_track(rmm, "aifs", ens, init)]
    if ifs is not None:
        tracks.append(_track(ifs, "ifs", "IFS-ENS", init))
    # the observed track: one point a day, at the run's own hour (the archive is 12-hourly, and the 12 UTC points sit
    # a little off the 00 UTC ones)
    o = (pd.DatetimeIndex([]), np.array([]), np.array([]))
    if obs is not None and obs.sizes.get("time", 0):
        ot = pd.to_datetime(obs["time"].values)
        keep = (ot.hour == init.hour) & (ot <= init)
        o = (ot[keep], obs["rmm1"].values[keep], obs["rmm2"].values[keep])
    mjo_wheel.figure(
        title or f"{' and '.join(t['label'] for t in tracks)} MJO forecast (RMM), run of {init:%-d %b %Y %H} UTC",
        o,
        tracks,
        out_path,
        footer=footer,
        dpi=110,
    )
    print(f"Figure saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rmm", required=True)
    parser.add_argument("--obs-rmm", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    plot_rmm(xr.open_dataset(args.rmm), xr.open_dataset(args.obs_rmm) if args.obs_rmm else None, Path(args.out))
    plt.close("all")


if __name__ == "__main__":
    main()
