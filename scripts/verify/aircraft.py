#!/usr/bin/env python3
"""The single runs' wind and temperature against what airliners measure, by flight level, for verification.html.

The aircraft: NOAA's public MADIS archive (open once 48 hours old), every report within half an hour of 00Z. A report is
left out where MADIS fails its place, height, temperature or wind, and its wind also in a turn. Neither an aircraft nor
a flight is kept. Reports are averaged in boxes of 1.5 degrees and 1,000 ft, so that a busy airway counts no more than
a quiet one, and a box far from ERA5 (GROSS) is taken for a faulty sensor.

The forecasts: the verification database's fields (upper_fields.py; 1.5 degrees, so what is scored is the flow every
model resolves), at days 1 to 10, read at each box's place, linear in the log of pressure. ERA5 is read the same way: its
distance from the aircraft is the share that no forecast here could avoid.

    aircraft.py plan --have have.txt --files need.txt [--most 40]   the days to add, and the files they need
    aircraft.py day --day YYYYMMDD --fields DIR --archive-out DIR
    aircraft.py score --derived DIR --out FILE                   the windows' scores, as the page reads them

Files of the database (verifydb.sh, releases verify-upper-YYYY-MM): acobs_<day>.npz, the boxes; acstat_<day>.parquet, the
day's sums by model, lead, region and band of heights, that windows of days are scored from.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import upper_fields as U

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from latlon import G15

MADIS = "https://madis-data.ncep.noaa.gov/madisPublic1/data/archive"
AROUND = 1800  # s either side of 00Z
CELL, DEEP = 1.5, 304.8  # degrees; m of pressure altitude (1,000 ft)
GROSS = {"t": 8.0, "wind": 25.0}  # K, m/s from ERA5
BANDS_FT = (3000, 10000, 18000, 25000, 31000, 36000, 43000)
LEADS = tuple(h for h in U.LEADS if h)
REGIONS = {"na": "North America", "else": "Elsewhere"}
NA = (20, 65, -140, -55)
BAD = {"latitudeDD": "XQ", "longitudeDD": "XQ", "altitudeDD": "XQ"}
GIVE_UP = 45  # days: a file still missing then never comes
WINDOWS = (30, 90, 180, 365, None)  # newest days; None: all of them
SHARE = 0.95  # of a window's days a model needs to be in it
LEAST = 200  # boxes a band needs in a window
REF = "IFS"
FIRST = "20260811"  # day 10 of the database's first run
COLUMNS = ("lat", "lon", "p", "alt", "t", "u", "v", "nt", "nw")


def pressure(alt):
    """Pa at a pressure altitude (m) in the standard atmosphere."""
    alt = np.asarray(alt, float)
    low = 101325 * np.maximum(1 - 2.25577e-5 * alt, 1e-3) ** 5.25588
    return np.where(alt < 11000, low, 22632 * np.exp(-(alt - 11000) / 6341.62))


def fetch(hour: pd.Timestamp) -> bytes | None:
    """An hour's file; None if the archive has none."""
    url = f"{MADIS}/{hour:%Y/%m/%d}/point/acars/netcdf/{hour:%Y%m%d_%H}00.gz"
    for attempt in range(4):
        try:
            ask = urllib.request.Request(url, headers={"User-Agent": "weather-research"})
            with urllib.request.urlopen(ask, timeout=120) as r:
                return gzip.decompress(r.read())
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            why = f"HTTP {err.code}"
        except OSError as err:
            why = type(err).__name__
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{url}: {why}")


def read(body: bytes, day: pd.Timestamp) -> pd.DataFrame:
    """The reports within AROUND of the day's 00Z: lat, lon, alt, t, u, v, NaN where one fails its checks."""
    from netCDF4 import Dataset

    with Dataset("acars", memory=body) as d:
        d.set_auto_mask(True)

        def number(name):
            return np.ma.filled(d[name][:].astype(float), np.nan)

        def letter(name):
            return np.ma.filled(d[name][:], b" ").astype("U1")

        lat, lon, alt, t, speed, way = (number(n) for n in ("latitude", "longitude", "altitude", "temperature", "windSpeed", "windDir"))  # fmt: skip
        ok = np.abs(number("timeObs") - day.timestamp()) <= AROUND
        for name, bad in BAD.items():
            ok &= ~np.isin(letter(name), list(bad))
        ok &= number("dataDescriptor") != ord("X")
        good_t = ~np.isin(letter("temperatureDD"), ["X", "Q"]) & (t > 180) & (t < 325)
        good_w = ~np.isin(letter("windSpeedDD"), ["X", "Q"]) & ~np.isin(letter("windDirDD"), ["X", "Q"])
        good_w &= (number("rollFlag") != ord("B")) & (speed >= 0) & (speed < 130) & (way >= 0) & (way <= 360)
    ok &= np.isfinite(lat + lon + alt) & (alt >= BANDS_FT[0] * 0.3048) & (alt < BANDS_FT[-1] * 0.3048)
    a = np.deg2rad(way)
    x = dict(lat=lat, lon=(lon + 180) % 360 - 180, alt=alt, t=np.where(good_t, t, np.nan))
    x |= {k: np.where(good_w, -speed * f(a), np.nan) for k, f in (("u", np.sin), ("v", np.cos))}
    return pd.DataFrame({k: v[ok] for k, v in x.items()})


def boxed(r: pd.DataFrame) -> pd.DataFrame:
    """The reports averaged in boxes, and how many temperatures and winds are in each."""
    r = r[r[["t", "u"]].notna().any(axis=1)]
    key = [np.floor(r["lat"] / CELL), np.floor(r["lon"] / CELL), np.floor(r["alt"] / DEEP)]
    g = r.groupby([k.astype(int).to_numpy() for k in key])
    out = g[["lat", "lon", "alt", "t", "u", "v"]].mean()
    out["nt"], out["nw"] = g["t"].count(), g["u"].count()
    out["p"] = pressure(out["alt"])
    return out.reset_index(drop=True)[list(COLUMNS)]


def at(fields: np.ndarray, lat, lon, p) -> np.ndarray:
    """A field (level, lat, lon) of the grid at places, linear along the grid and in log pressure (Pa)."""
    j = (G15.lat[0] - lat) / CELL
    i = (lon - G15.lon[0]) % 360 / CELL
    j0, i0 = np.clip(np.floor(j).astype(int), 0, G15.shape[0] - 2), np.floor(i).astype(int) % G15.shape[1]
    fj, fi, i1 = j - j0, i - np.floor(i), (i0 + 1) % G15.shape[1]
    level = -np.log(np.array(U.LEVELS, float) * 100)  # rising
    k = np.clip(np.searchsorted(level, -np.log(p)) - 1, 0, len(level) - 2)
    fk = (-np.log(p) - level[k]) / (level[k + 1] - level[k])

    def flat(q):
        return (1 - fj) * ((1 - fi) * fields[q, j0, i0] + fi * fields[q, j0, i1]) + fj * (
            (1 - fi) * fields[q, j0 + 1, i0] + fi * fields[q, j0 + 1, i1]
        )

    got = (1 - fk) * flat(k) + fk * flat(k + 1)
    return np.where((fk < 0) | (fk > 1), np.nan, got)


def needed(day: pd.Timestamp) -> dict[tuple[str, int], str]:
    """{(model, lead): the database's file} of the forecasts valid on the day."""
    runs = {h: f"{day - pd.Timedelta(hours=h):%Y%m%d}00" for h in LEADS}
    return {(m, h): U.file_of(m, run) for m in U.MODELS for h, run in runs.items()}


def sums(b: pd.DataFrame, got: dict[tuple[str, int], dict[str, np.ndarray]]) -> pd.DataFrame:
    """The day's sums over the boxes every forecast and ERA5 (lead 0) can be read at: errors and squared errors."""
    place = (b["lat"].to_numpy(), b["lon"].to_numpy(), b["p"].to_numpy())
    read_at = {k: {v: at(f[v], *place) for v in "tuv"} for k, f in got.items()}
    era = read_at["ERA5", 0]
    t_ok = np.abs(b["t"] - era["t"]).to_numpy() < GROSS["t"]
    w_ok = np.hypot(b["u"] - era["u"], b["v"] - era["v"]).to_numpy() < GROSS["wind"]
    for f in read_at.values():
        t_ok &= np.isfinite(f["t"])
        w_ok &= np.isfinite(f["u"] + f["v"])
    na = (b["lat"].between(*NA[:2]) & b["lon"].between(*NA[2:])).to_numpy()
    band = np.digitize(b["alt"] / 0.3048, BANDS_FT) - 1
    rows = []
    for (m, h), f in read_at.items():
        dt = f["t"] - b["t"].to_numpy()
        du, dv = f["u"] - b["u"].to_numpy(), f["v"] - b["v"].to_numpy()
        ds = np.hypot(f["u"], f["v"]) - np.hypot(b["u"], b["v"]).to_numpy()
        for region, here in (("na", na), ("else", ~na)):
            for k in range(len(BANDS_FT) - 1):
                x, y = here & t_ok & (band == k), here & w_ok & (band == k)
                rows.append((m, h, region, k, x.sum(), dt[x].sum(), (dt[x] ** 2).sum(), y.sum(), ds[y].sum(), (du[y] ** 2 + dv[y] ** 2).sum()))  # fmt: skip
    return pd.DataFrame(rows, columns=["model", "lead", "region", "band", "nt", "t_e", "t_e2", "nw", "s_e", "w_e2"])


def plan(a) -> None:
    have = U._have(a.have)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    days = []
    for day in pd.date_range(FIRST, today - pd.Timedelta(days=3))[::-1]:
        if f"acstat_{day:%Y%m%d}00.parquet" in have or U.truth_file(day) not in have:
            continue
        files = needed(day).values()
        held = [f for f in files if f in have]
        if held and (len(held) == len(files) or today - day > pd.Timedelta(days=GIVE_UP)):
            days.append(day)
    days = days[: a.most]
    files = sorted({f for d in days for f in (U.truth_file(d), *needed(d).values()) if f in have})
    a.files.write_text("\n".join(files))
    print(" ".join(f"{d:%Y%m%d}" for d in days))


def one(a) -> None:
    day = pd.Timestamp(a.day)
    a.archive_out.mkdir(parents=True, exist_ok=True)
    stamp = f"{day:%Y%m%d}00"
    hours = [fetch(day - pd.Timedelta(hours=1)), fetch(day)]
    if None in hours:
        print(f"::warning::{day:%Y-%m-%d}: the archive lacks an hour, left out", flush=True)
        return
    r = pd.concat([read(h, day) for h in hours], ignore_index=True)
    b = boxed(r)
    paths = {k: a.fields / f for k, f in needed(day).items()}
    got = {("ERA5", 0): U.load(a.fields / U.truth_file(day))}
    for (m, h), p in paths.items():
        if p.exists():
            got[m, h] = {v: x[U.LEADS.index(h)] for v, x in U.load(p).items() if v in "tuv"}
    s = sums(b, got)
    s.insert(0, "valid", int(stamp))
    np.savez_compressed(a.archive_out / f"acobs_{stamp}.npz", **{c: b[c].to_numpy(np.float32) for c in COLUMNS})
    s.to_parquet(a.archive_out / f"acstat_{stamp}.parquet", index=False)
    e = s[(s["region"] == "na") & (s["band"] == 4)].set_index(["model", "lead"])
    line = ", ".join(f"{m}{h // 24} {np.sqrt(e.loc[(m, h), 'w_e2'] / max(e.loc[(m, h), 'nw'], 1)):.1f}" for m, h in got if h in (0, 24, 72))  # fmt: skip
    print(f"{day:%Y-%m-%d}: {len(r):,} reports, {len(b):,} boxes; wind error FL310-360 {line}", flush=True)


def scored(s: pd.DataFrame, models: list[str], num: str, den: str, bias: str) -> dict:
    """One quantity in one region at one lead: each model's scores by band, with intervals and tests over the days (see
    verify_figs): RMSE, its difference from REF's (%), and the bias."""
    import verify_figs as F

    bands = range(len(BANDS_FT) - 1)

    def table(m, column):
        return s[s["model"] == m].pivot(index="valid", columns="band", values=column).sort_index().to_numpy(float)

    ref, n = table(REF, num), table(REF, den)
    out = {}
    for m in models:
        e2, e1 = table(m, num), table(m, bias)
        got = {k: [] for k in ("rmse", "rlo", "rhi", "pct", "plo", "phi", "pp", "bias", "blo", "bhi", "bp")}
        rho = {k: F.pooled_rho([F.ratio_resid(a[:, b], d[:, b]) for b in bands]) for k, a, d in (("r", e2, n), ("p", e2, ref), ("b", e1, n))}  # fmt: skip
        for b in bands:
            if n[:, b].sum() < LEAST:
                for v in got.values():
                    v.append(None)
                continue
            r = np.sqrt(F.ratio_ci(e2[:, b], n[:, b], rho["r"], log=True))
            c = F.ratio_ci(e1[:, b], n[:, b], rho["b"])
            values = dict(zip(("rmse", "rlo", "rhi", "bias", "blo", "bhi"), (*r, *c)))
            values["bp"] = F.ratio_p(e1[:, b], n[:, b], rho["b"], 0.0)
            if m != REF:
                p = 100 * (np.sqrt(F.ratio_ci(e2[:, b], ref[:, b], rho["p"], log=True)) - 1)
                values |= dict(
                    zip(("pct", "plo", "phi"), p), pp=F.ratio_p(e2[:, b], ref[:, b], rho["p"], 1.0, log=True)
                )
            for k, v in got.items():
                v.append(F.num(values.get(k, float("nan"))))
        out[m] = got if m != REF else {k: v for k, v in got.items() if k[0] != "p"}
    return out


def score(a) -> None:
    every = pd.concat([pd.read_parquet(f) for f in sorted(a.derived.glob("acstat_*.parquet"))], ignore_index=True)
    leads = every[every["lead"] > 0].groupby(["valid", "model"])["lead"].nunique()
    held = leads.unstack().eq(len(LEADS))  # the days each model has every lead
    days = np.sort(held.index[held[REF]])
    windows = {}
    for w in WINDOWS:
        if w and len(days) < w:
            continue
        full = held.loc[days[-w:] if w else days]
        models = [m for m in U.MODELS if m in full and full[m].sum() >= SHARE * len(full)]
        s = every[every["valid"].isin(full.index[full[models].all(axis=1)])]
        kept = np.sort(s["valid"].unique())
        regions = {}
        for region in REGIONS:
            here = s[s["region"] == region]
            era = here[here["model"] == "ERA5"].groupby("band").sum()
            regions[region] = {}
            for q, cols in dict(wind=("w_e2", "nw", "s_e"), t=("t_e2", "nt", "t_e")).items():
                n = era[cols[1]].where(era[cols[1]] >= LEAST)
                near, lean = np.sqrt(era[cols[0]] / n), era[cols[2]] / n
                regions[region][q] = dict(
                    era5=[None if np.isnan(v) else round(float(v), 3) for v in near],
                    era5_bias=[None if np.isnan(v) else round(float(v), 3) for v in lean],
                    boxes=int(era[cols[1]].sum()),
                    days={str(h // 24): scored(here[here["lead"] == h], models, *cols) for h in LEADS},
                )
        windows[str(w or "all")] = dict(
            days=len(kept),
            first=str(kept[0]),
            last=str(kept[-1]),
            models=models,
            left_out=[m for m in U.MODELS if m in full and m not in models],
            regions=regions,
        )
        print(f"{w or 'all'}: {len(kept)} days, {', '.join(models)}", flush=True)
    out = dict(updated=f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M UTC}", bands_ft=BANDS_FT, regions=REGIONS, windows=windows)  # fmt: skip
    a.out.write_text(json.dumps(out, separators=(",", ":")) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--most", type=int, default=40)
    p.add_argument("--files", type=Path, required=True, help="where the names of the files the days need are written")
    d = sub.add_parser("day")
    d.add_argument("--day", required=True)
    d.add_argument("--fields", type=Path, required=True)
    d.add_argument("--archive-out", type=Path, required=True)
    p.add_argument("--have", type=Path, required=True)
    c = sub.add_parser("score")
    c.add_argument("--derived", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"plan": plan, "day": one, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
