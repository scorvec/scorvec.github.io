#!/usr/bin/env python3
"""Every 00, 06, 12 and 18Z run of the models that make them, for the cycle comparison, the run-to-run changes and the
skill dropouts of verification.html: 500 hPa height over the Northern Hemisphere and 2 m temperature over North America.

models   GFS, IFS control, AIFS single and the ensemble means of GEFS (NCEP's own), IFS-ENS (its 50 members averaged) and
         AIFS-ENS (ECMWF's own; before 12 May 2026 that had no 2 m temperature, whose 51 members are averaged), from the
         first month each archive holds (SINCE). IFS and IFS-ENS runs at 06 and 18Z end at day 6 (day 3.75 before
         November 2024)
leads    every 12 h to day 10 for the 00 and 12Z runs; for 06 and 18Z also 6 h either side (6, 18, 30 ...), so that runs
         of any two cycles share valid times at 00 and 12Z; of IFS-ENS and AIFS-ENS only the steps valid at 00 and 12Z,
         IFS-ENS to its last lead that a 06 or 18Z run can be set against
grid     the WMO 1.5° grid of z500_acc.py, conservative remapping; whole metres and tenths of a kelvin
truth    ERA5 (ARCO) at 00, 06, 12 and 18Z on the same grid
store    release verify-cycles-v1, a file per model and month: cyc-<model>_<YYYYMM>.npz (init, lead, z, t; NaN rows are
         runs or steps the source lacks) and era5_<YYYYMM>.npz

    python scripts/verify/cycles.py fetch --model GFS --months 202403 202405 --out DIR
    python scripts/verify/cycles.py truth --months 202403 202405 --out DIR
    python scripts/verify/cycles.py clim --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from itertools import repeat
from pathlib import Path

import mverify_scores as D
import numpy as np
import pandas as pd
import z500_acc as Z
from ens_verify import GEFS_URL, ecmwf_bytes, gefs_member

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from latlon import G15, remap

SINCE = {
    "GFS": "202403",
    "IFS": "202403",
    "GEFS": "202403",
    "AIFS": "202503",
    "IFS-ENS": "202403",
    "AIFS-ENS": "202507",
}
NAME = {"GFS": "gfs", "IFS": "ifs", "GEFS": "gefs", "AIFS": "aifs", "IFS-ENS": "ifsens", "AIFS-ENS": "aifsens"}
MEMBERS = {"IFS-ENS": (50,), "AIFS-ENS": (1, 51)}  # messages of a field that make its mean: a published mean is one
HOURS = (0, 6, 12, 18)
LEADS = np.arange(6, 241, 6)
NH = G15.lat >= 0
NA_ROWS, NA_COLS = (G15.lat >= 15) & (G15.lat <= 75), (G15.lon >= 190) & (G15.lon <= 310)
MISSING = np.iinfo(np.int16).min


def leads_of(model: str, hour: int) -> np.ndarray:
    if model in MEMBERS:
        return LEADS[((hour + LEADS) % 12 == 0) & ((156 if model == "IFS-ENS" else 240) >= LEADS)]
    return LEADS[LEADS % 12 == 0] if hour % 12 == 0 else LEADS


@lru_cache(maxsize=8)
def index(url: str) -> list[dict]:
    return [json.loads(line) for line in D.get(url + ".index").decode().splitlines()]


def ensemble_bytes(model: str, init: str, lead: int) -> bytes:
    """The messages of an ECMWF ensemble's step: its published means where there are any, else every member's."""
    day, hh = init[:8], init[8:]
    base = f"{D.GOOGLE}/{day}/{hh}z/{'ifs' if model == 'IFS-ENS' else 'aifs-ens'}/0p25/enfo/{day}{hh}0000"

    def spans(url: str, kinds: tuple, param: tuple) -> list:
        return [
            (url, d["_offset"], d["_offset"] + d["_length"] - 1)
            for d in index(url)
            if d["type"] in kinds
            and d["param"] in param
            and d.get("levelist", "500") == "500"
            and d["step"] == str(lead)
        ]

    take = []
    for param in (("gh", "z"), ("2t",)):
        if model == "IFS-ENS":
            take += spans(f"{base}-{lead}h-enfo-ef", ("pf",), param)
        else:
            take += spans(f"{base}-240h-enfo-ep", ("em",), param) or [
                x for k in ("cf", "pf") for x in spans(f"{base}-{lead}h-enfo-{k}", (k,), param)
            ]
    files = {u: D.merged([(a, b) for v, a, b in take if v == u]) for u, _, _ in take}
    with ThreadPoolExecutor(8) as pool:
        return b"".join(
            pool.map(
                lambda x: D.get(f"{x[0]}.grib2", x[1]), [(u, f"{a}-{b}") for u, ab in files.items() for a, b in ab]
            )
        )


def step_bytes(model: str, init: str, lead: int) -> bytes | None:
    """The two messages of one step, None where the source has no such step."""
    day, hh = init[:8], init[8:]
    try:
        if model == "GFS":
            url = f"{D.GFS}/gfs.{day}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p50.f{lead:03d}"
            return gefs_member(url, ["HGT:500 mb", "TMP:2 m above ground"])
        if model == "GEFS":
            url = GEFS_URL.format(d=day, h=hh, m="geavg", L=lead)
            return gefs_member(url, ["HGT:500 mb", "TMP:2 m above ground"])
        if model in MEMBERS:
            return ensemble_bytes(model, init, lead)
        short = model == "IFS" and hh in ("06", "18")
        if short and lead > 144:
            return None
        base = f"{D.GOOGLE}/{day}/{hh}z/{D.MODELS[model]}/0p25"
        last = None
        for stream in ("oper", "scda") if short else ("oper",):  # ECMWF's 06 and 18Z runs were a stream of their own
            for z in ("gh", "z"):
                want = {(z, "pl", "500"), ("2t", "sfc", None)}
                try:
                    return ecmwf_bytes(f"{base}/{stream}/{day}{hh}0000-{lead}h-{stream}-fc", want, ("fc",))
                except urllib.error.HTTPError as e:
                    last = e
                    break
                except RuntimeError as e:  # the other name of the 500 hPa field
                    if "in the index" not in str(e):
                        raise
                    last = e
        raise last
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise


def decoded(blob: bytes, members: tuple = (1,)) -> dict[str, np.ndarray] | None:
    """{z, t} of one step on the verification grid, metres and kelvin, the mean over its members; None where a field has
    another number of them or an ensemble lacks one."""
    import eccodes

    total, count, grid, i = {}, {}, {}, 0
    while (i := blob.find(b"GRIB", i)) >= 0:
        n = int.from_bytes(blob[i + 8 : i + 16], "big")
        gid = eccodes.codes_new_from_message(blob[i : i + n])
        i += n
        try:
            ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
            a, b = (
                eccodes.codes_get_double(gid, f"latitudeOf{e}GridPointInDegrees") for e in ("First", "Last")
            )  # fmt: skip
            lon = eccodes.codes_get_double(gid, "longitudeOfFirstGridPointInDegrees")
            lon = lon + eccodes.codes_get_double(gid, "iDirectionIncrementInDegrees") * np.arange(ni)
            name = eccodes.codes_get(gid, "shortName")
            v = eccodes.codes_get_values(gid).reshape(nj, ni)
        finally:
            eccodes.codes_release(gid)
        key = "t" if name == "2t" else "z" if name in ("gh", "z") else None
        if key is None:
            continue
        if key == "z" and np.median(v) > 20000:
            v = v / Z.G
        total[key] = total.get(key, 0.0) + v
        count[key] = count.get(key, 0) + 1
        grid[key] = np.linspace(a, b, nj), lon
    ensemble = members != (1,)
    if any(n not in members for n in count.values()) or (ensemble and len(count) < 2):
        return None
    out = {}
    for key, v in total.items():
        x = remap(v / count[key], *grid[key], G15)
        if not ((4500 < np.median(x) < 6200) if key == "z" else (240 < np.median(x) < 310)):
            raise RuntimeError(f"{key}: median {np.median(x):.1f}")
        out[key] = x
    if set(out) != {"z", "t"}:
        raise RuntimeError(f"a step with only {sorted(out)}")
    return out


def packed(d: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.round(d["z"][NH]).astype(np.int16), np.round(d["t"][NA_ROWS][:, NA_COLS] * 10).astype(np.int16)


def step(model: str, init: str, lead: int) -> tuple[np.ndarray, np.ndarray] | None:
    blob = step_bytes(model, init, lead)
    fields = decoded(blob, MEMBERS.get(model, (1,))) if blob else None
    return packed(fields) if fields else None


def month_runs(month: str) -> list[str]:
    first = pd.Timestamp(f"{month}01")
    end = min(first + pd.offsets.MonthBegin(1), pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(hours=12))
    return [f"{t:%Y%m%d%H}" for t in pd.date_range(first, end, freq="6h", inclusive="left")]


def fetch_month(model: str, month: str, out: Path) -> None:
    inits = month_runs(month)
    z = np.full((len(inits), LEADS.size, NH.sum(), G15.lon.size), MISSING, np.int16)
    t = np.full((len(inits), LEADS.size, NA_ROWS.sum(), NA_COLS.sum()), MISSING, np.int16)
    lost = []
    with ProcessPoolExecutor(8) as pool:
        for k, init in enumerate(inits):
            leads = leads_of(model, int(init[8:])).tolist()
            for lead, got in zip(leads, pool.map(step, repeat(model), repeat(init), leads), strict=True):
                if got is not None:
                    z[k, lead // 6 - 1], t[k, lead // 6 - 1] = got
            if (z[k] == MISSING).all():
                lost.append(init)
    np.savez_compressed(out / f"cyc-{NAME[model]}_{month}.npz", init=np.array(inits), lead_h=LEADS, z=z, t=t)
    print(
        f"{model} {month}: {len(inits) - len(lost)} of {len(inits)} runs" + (f", without {lost}" if lost else ""),
        flush=True,
    )


def truth_month(month: str, out: Path) -> None:
    import xarray as xr

    ds = xr.open_zarr(Z.ARCO, chunks=None, storage_options={"token": "anon"})
    stop = pd.Timestamp(ds.attrs["valid_time_stop_era5t"])
    times = [x for x in pd.to_datetime(month_runs(month), format="%Y%m%d%H") if x <= stop]
    lat, lon = ds["latitude"].values, ds["longitude"].values
    fields = ds["geopotential"].sel(level=500), ds["2m_temperature"]

    def read(x):
        return [f.sel(time=x).transpose("latitude", "longitude").values for f in fields]

    z, t, kept = [], [], []
    with ThreadPoolExecutor(6) as pool:
        for x, (g, k) in zip(times, pool.map(read, times), strict=True):
            if np.isfinite(g).all() and np.isfinite(k).all():
                a, b = packed({"z": remap(g / Z.G, lat, lon, G15), "t": remap(k, lat, lon, G15)})
                z.append(a)
                t.append(b)
                kept.append(f"{x:%Y%m%d%H}")
    if kept:
        np.savez_compressed(out / f"era5_{month}.npz", valid=np.array(kept), z=np.stack(z), t=np.stack(t))
    print(f"ERA5 {month}: {len(kept)} of {len(times)} hours", flush=True)


def clim(out: Path) -> None:
    """The normal of 500 hPa height at each of the four hours (z500_acc.py's, which has 00Z alone)."""
    normal, days = Z.wb2_normal("geopotential", 500, HOURS, 1.0 / Z.G)
    np.savez_compressed(
        out / "clim_z500_4h.npz", z=normal[:, :, NH].astype(np.float32), hours=np.array(HOURS), days=days
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("fetch", "truth", "clim"))
    ap.add_argument("--model", choices=SINCE)
    ap.add_argument("--months", nargs=2, metavar=("FIRST", "LAST"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "clim":
        clim(a.out)
        return
    for p in pd.period_range(pd.Period(a.months[0], "M"), pd.Period(a.months[1], "M"), freq="M"):
        month = f"{p:%Y%m}"
        if a.what == "truth":
            truth_month(month, a.out)
        elif month >= SINCE[a.model]:
            fetch_month(a.model, month, a.out)


if __name__ == "__main__":
    main()
