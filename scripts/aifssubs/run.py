#!/usr/bin/env python3
"""Run AIFS-SUBS v0.1 (ECMWF's sub-seasonal ensemble: 46 days at a 24 h step on the O96 grid) on a CPU.

    python run.py 2026-12-21T00 --first 0 --members 17 --work WORK --save OUT

The model takes two input times, the cycle T and T - 24 h, both IFS analyses from the open-data mirror at 0.25 deg,
regridded to O96. The open data stops short of the model's 18 levels: 70, 30, 5 and 2 hPa (z, t, u, v) are missing.
30 and 5 hPa come from the Canadian GDPS analysis valid at the same time, 70 and 2 hPa, which it does not publish,
from the GFS analysis. Temperature and wind are taken as they are; geopotential is moved onto the IFS by the
IFS-minus-donor difference at the levels both hold, interpolated in ln p between the bracketing levels (100/50 for 70,
50/10 for 30) and the 10 hPa difference for 5 and 2 hPa. With --analysis era5 (the hindcasts) every level and field is
ERA5's instead, from Google's public ARCO-ERA5 store. With --stratosphere the northern polar stratosphere of the start is
another day's: what differs from the run without it is what the stratosphere did.

Every member starts from the one state; the model's noise alone spreads them (seed + member index), so a run can be
split over several jobs, each with its own --first and --members. A member writes <OUT>/<cycle>_m<NNN>.npz: the daily
00 UTC fields of KEEP on O96 (float32) and the zonal-mean eddy quadratics of the E-P flux on every level and latitude
ring (ep_*, as scripts/strat/qbo_duct.py defines them). Members already held are skipped.

The checkpoint (CC BY 4.0) is read from --checkpoint; its pickled references to two GPU-only kernels are pointed at
plain PyTorch equivalents before loading.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

MIRROR = "https://storage.googleapis.com/ecmwf-open-data"
NOAA = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
HPFX = "https://hpfx.collab.science.gc.ca"
ARCO = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
UA = {"User-Agent": "scorvec.com research (+https://scorvec.com)"}
G = 9.80665
D1 = pd.Timedelta(hours=24)
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 10, 5, 2]
Q_LEVELS = [lev for lev in LEVELS if lev >= 150]
CONST = ["lsm", "z", "slor", "sdor"]
SFC = ["10u", "10v", "2d", "2t", "msl", "skt", "sp", "tcw", *CONST]
FILL = {70: (100, 50), 30: (50, 10), 5: (10, 10), 2: (10, 10)}  # missing level: the IFS levels its z shift uses
DONOR = {70: "gfs", 30: "gdps", 5: "gdps", 2: "gfs"}
GFS_LEVELS = sorted({lev for lev, d in DONOR.items() if d == "gfs"} | {100, 50, 10})
GDPS_NAMES = {"z": "GeopotentialHeight", "t": "AirTemp", "u": "WindU", "v": "WindV"}
GFS_VARS = {"HGT": "z", "TMP": "t", "UGRD": "u", "VGRD": "v"}
ERA5_PL = {
    "z": "geopotential",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "q": "specific_humidity",
}
ERA5_SFC = {
    "10u": "10m_u_component_of_wind",
    "10v": "10m_v_component_of_wind",
    "2d": "2m_dewpoint_temperature",
    "2t": "2m_temperature",
    "msl": "mean_sea_level_pressure",
    "skt": "skin_temperature",
    "sp": "surface_pressure",
    "tcw": "total_column_water",
    "lsm": "land_sea_mask",
    "z": "geopotential_at_surface",
    "slor": "slope_of_sub_gridscale_orography",
    "sdor": "standard_deviation_of_orography",
}
WANT = len(SFC) + 4 * len(LEVELS) + len(Q_LEVELS)
OD_LAT, OD_LON = np.arange(90, -90.01, -0.25), np.arange(-180, 180, 0.25)  # the open-data grid
# What a member keeps, daily: enough for the vortex, the teleconnections, tropical convection and surface weather.
KEEP = (
    ["2t", "msl", "tp", "ttr", "10u", "10v", "tcw", "sf"]
    + [f"z_{lev}" for lev in (1000, 925, 850, 700, 500, 300, 250, 200, 100, 50, 10, 5, 2)]
    + [f"t_{lev}" for lev in (850, 100, 70, 50, 30, 10, 5, 2)]
    + [f"{p}_{lev}" for p in "uv" for lev in (850, 200, 100, 50, 10)]
    + ["q_850", "w_500"]
)
EP_KMAX, KAPPA = 3, 0.2854  # planetary waves 1-3, theta = T (1000/p)^kappa (qbo_duct.py)
BLOCK, HALF_BLOCK = 1024, 512  # attention query block, at 32 bits and in bfloat16


# ------------------------------------------------------------------------------------------------- fetching
def get(url: str, rng=None) -> bytes:
    """GET, or one byte range (start, length); length None reads to the end."""
    hdr = dict(UA)
    if rng:
        hdr["Range"] = f"bytes={rng[0]}-" + ("" if rng[1] is None else str(rng[0] + rng[1] - 1))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def write_spans(url: str, spans, out: Path) -> Path:
    """The (start, length) spans of a file, adjacent ones joined so each run of messages is one request."""
    joined = []
    for s, n in sorted(spans):
        if joined and joined[-1][1] is not None and joined[-1][0] + joined[-1][1] == s:
            joined[-1][1] = None if n is None else joined[-1][1] + n
        else:
            joined.append([s, n])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with open(tmp, "wb") as f:
        for rng in joined:
            f.write(get(url, rng))
    tmp.rename(out)
    return out


def ifs_file(work: Path, t) -> Path:
    """The IFS analysis (oper stream, step 0) at 0.25 deg: the model's levels, surface and constant fields."""
    out = work / f"ifs_{t:%Y%m%d%H}.grib2"
    if out.exists():
        return out
    base = f"{MIRROR}/{t:%Y%m%d}/{t:%H}z/ifs/0p25/oper/{t:%Y%m%d%H}0000-0h-oper-fc"

    def keep(r):
        if r.get("levtype") == "pl":
            return r["param"] in ("z", "gh", "t", "u", "v", "q") and int(r["levelist"]) in LEVELS
        return r.get("levtype") == "sfc" and r["param"] in SFC

    rows = [json.loads(line) for line in get(base + ".index").decode().splitlines() if line.strip()]
    return write_spans(base + ".grib2", [(r["_offset"], r["_length"]) for r in rows if keep(r)], out)


def gfs_strat(work: Path, t) -> dict:
    """GFS analysis z, t, u, v at the stratospheric levels, on the open-data grid (721 x 1440 from 180 W)."""
    import earthkit.data as ekd

    out = work / f"gfs_strat_{t:%Y%m%d%H}.grib2"
    if not out.exists():
        base = f"{NOAA}/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.0p25.f000"
        lines = [ln.split(":") for ln in get(base + ".idx").decode().splitlines() if ln.strip()]
        want = {f"{lev} mb" for lev in GFS_LEVELS}
        spans = []
        for i, ln in enumerate(lines):
            if ln[3] in GFS_VARS and ln[4] in want:
                end = int(lines[i + 1][1]) if i + 1 < len(lines) else None
                spans.append((int(ln[1]), None if end is None else end - int(ln[1])))
        write_spans(base, spans, out)
    fields = {}
    for f in ekd.from_source("file", str(out)):
        name = {"gh": "z", "t": "t", "u": "u", "v": "v"}.get(f.metadata("shortName"))
        if name and f.metadata("typeOfLevel") == "isobaricInhPa":
            x = np.roll(f.to_numpy().astype(np.float32), 720, axis=1)
            fields[f"{name}_{f.metadata('level')}"] = G * x if name == "z" else x
    return fields


def gdps_strat(work: Path, t) -> dict:
    """GDPS analysis z at 100-5 hPa and t, u, v at its donor levels, on the open-data grid (bilinear from 0.15 deg,
    1201 x 2400, 90 S to 90 N from 0 E)."""
    import earthkit.data as ekd
    from scipy.interpolate import RegularGridInterpolator

    la, lo = np.meshgrid(OD_LAT, OD_LON % 360, indexing="ij")
    at = np.column_stack([la.ravel(), lo.ravel()])
    fields = {}
    for p in "ztuv":
        for lev in [lev for lev, d in DONOR.items() if d == "gdps"] + ([100, 50, 10] if p == "z" else []):
            stem = f"{GDPS_NAMES[p]}_IsbL-{lev:04d}"
            out = work / "gdps" / f"{t:%Y%m%d%H}_{stem}.grib2"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                url = (
                    f"{HPFX}/{t:%Y%m%d}/WXO-DD/model_gdps/15km/{t:%H}/000/"
                    f"{t:%Y%m%dT%H}Z_MSC_GDPS_{stem}_LatLon0.15_PT000H.grib2"
                )
                out.write_bytes(get(url))
            x = ekd.from_source("file", str(out))[0].to_numpy().astype(np.float64)
            lat = np.linspace(-90, 90, x.shape[0])
            lon = np.append(np.arange(x.shape[1]) * 360 / x.shape[1], 360.0)
            x = RegularGridInterpolator((lat, lon), np.concatenate([x, x[:, :1]], 1))(at).reshape(la.shape)
            fields[f"{p}_{lev}"] = (G * x if p == "z" else x).astype(np.float32)
    return fields


def state(work: Path, t) -> dict:
    """The model's fields at one time on O96."""
    import earthkit.data as ekd
    import earthkit.regrid as ekr

    raw, gh = {}, {}
    for f in ekd.from_source("file", str(ifs_file(work, t))):
        p, lt, lev = f.metadata("param"), f.metadata("levtype"), f.metadata("level")
        if lt == "pl" and lev in LEVELS and (p in "tuv" or p == "z" or (p == "q" and lev in Q_LEVELS)):
            raw[f"{p}_{lev}"] = f.to_numpy().astype(np.float32)
        elif lt == "pl" and lev in LEVELS and p == "gh":
            gh[f"z_{lev}"] = G * f.to_numpy().astype(np.float32)
        elif lt == "sfc" and p in SFC:
            raw[p] = f.to_numpy().astype(np.float32)
    for k, x in gh.items():
        raw.setdefault(k, x)
    donors = {"gfs": gfs_strat(work, t), "gdps": gdps_strat(work, t)}
    for lev, (lo, hi) in FILL.items():
        g = donors[DONOR[lev]]
        a = 1.0 if lo == hi else (np.log(lev) - np.log(hi)) / (np.log(lo) - np.log(hi))  # weight of the lower level
        for p in "tuv":
            raw[f"{p}_{lev}"] = g[f"{p}_{lev}"]
        raw[f"z_{lev}"] = (
            g[f"z_{lev}"] + a * (raw[f"z_{lo}"] - g[f"z_{lo}"]) + (1 - a) * (raw[f"z_{hi}"] - g[f"z_{hi}"])
        )
    # the open-data fields start at 180 W; the regridder wants 0 E first
    return {
        k: ekr.interpolate(np.roll(x, -x.shape[1] // 2, axis=1), {"grid": (0.25, 0.25)}, {"grid": "O96"})
        for k, x in raw.items()
    }


def era5_chunk(path: str, dtype: str):
    """One chunk of the ARCO-ERA5 store, flat."""
    from numcodecs import Blosc

    return np.frombuffer(Blosc().decode(get(f"{ARCO}/{path}")), dtype)


def era5_state(_work: Path, t) -> dict:
    """The model's fields at one time from ERA5 at 0.25 deg (90 N to 90 S from 0 E), on O96."""
    import earthkit.regrid as ekr

    hour = int((t - pd.Timestamp("1900-01-01")) / pd.Timedelta(hours=1))  # the store's time axis is hourly from 1900
    levels = era5_chunk("level/0", "<i8").tolist()
    raw = {p: era5_chunk(f"{name}/{hour}.0.0", "<f4").reshape(721, 1440) for p, name in ERA5_SFC.items()}
    for p, name in ERA5_PL.items():
        x = era5_chunk(f"{name}/{hour}.0.0.0", "<f4").reshape(len(levels), 721, 1440)
        for lev in Q_LEVELS if p == "q" else LEVELS:
            raw[f"{p}_{lev}"] = x[levels.index(lev)].copy()
    if bad := [k for k, x in raw.items() if not np.isfinite(x).all()]:
        sys.exit(f"ERA5 at {t}: missing values in {bad}")
    return {k: ekr.interpolate(x, {"grid": (0.25, 0.25)}, {"grid": "O96"}) for k, x in raw.items()}


def initial_fields(work: Path, t, analysis: str) -> dict:
    at = {"open": state, "era5": era5_state}[analysis]
    early, late = at(work, t - D1), at(work, t)
    short = sorted(set(early) ^ set(late))
    if len(late) != WANT or short:
        sys.exit(f"inputs incomplete: {len(early)} / {len(late)} of {WANT} fields; not at both times: {short}")
    return {k: np.stack([early[k], late[k]]) for k in late}


def o96_latitudes() -> np.ndarray:
    """The latitude of every point of the O96 grid, north to south: 20 + 4 i points on ring i from either pole."""
    north = 20 + 4 * np.arange(96)
    return np.repeat(-np.degrees(np.arcsin(np.polynomial.legendre.leggauss(192)[0])), np.r_[north, north[::-1]])


def with_stratosphere(fields: dict, donor: dict) -> dict:
    """The fields with the donor's z, t, u and v in the northern polar stratosphere: whole from 100 hPa up and half at
    150 hPa, poleward of 30 N, less and less of it down to 15 N."""
    polar = np.clip((o96_latitudes() - 15) / 15, 0, 1)
    out = dict(fields)
    for lev in LEVELS:
        if share := 1.0 if lev <= 100 else 0.5 if lev == 150 else 0.0:
            for k in (f"{p}_{lev}" for p in "ztuv"):
                out[k] = (fields[k] + share * polar * (donor[k] - fields[k])).astype(fields[k].dtype)
    return out


def native_half() -> bool:
    """Whether the processor has bfloat16 arithmetic, the precision the model was trained in."""
    try:
        flags = set(Path("/proc/cpuinfo").read_text().split())
    except OSError:
        return False
    return bool(flags & {"avx512_bf16", "amx_bf16", "bf16"})  # x86, x86, ARM


# ------------------------------------------------------------------------------- the checkpoint off its GPU kernels
def window_attention(q, k, v, causal=False, window_size=(-1, -1), dropout_p=0.0, softcap=None, alibi_slopes=None):
    """The contract of the attention kernel the checkpoint names, (batch, seq, heads, dim) in and out, as query blocks
    against their key window. In bfloat16 the products are matrix multiplications with the softmax at 32 bits: PyTorch's own
    routine has no fast bfloat16 version on ARM (146 s of a 159 s model day there, against about 5 s this way)."""
    assert not causal and not dropout_p and not softcap and alibi_slopes is None
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    n, w = q.shape[2], window_size[0]
    if q.dtype == torch.bfloat16:
        return half_attention(q, k, v, n if w < 0 else w).transpose(1, 2)
    if w < 0 or w >= n:
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
    pos = torch.arange(n, device=q.device)
    out = []
    for i0 in range(0, n, BLOCK):
        i1 = min(n, i0 + BLOCK)
        j0, j1 = max(0, i0 - w), min(n, i1 + w)
        mask = (pos[i0:i1, None] - pos[None, j0:j1]).abs() <= w
        out.append(F.scaled_dot_product_attention(q[:, :, i0:i1], k[:, :, j0:j1], v[:, :, j0:j1], attn_mask=mask))
    return torch.cat(out, dim=2).transpose(1, 2)


def half_attention(q, k, v, w):
    """Attention of (batch, heads, seq, dim) within w positions, in bfloat16 products and a 32-bit softmax."""
    n, pos, out = q.shape[2], torch.arange(q.shape[2], device=q.device), []
    q = q * q.shape[-1] ** -0.5
    with torch.autocast(q.device.type, enabled=False):
        for i0 in range(0, n, HALF_BLOCK):
            i1 = min(n, i0 + HALF_BLOCK)
            j0, j1 = max(0, i0 - w), min(n, i1 + w)
            score = (q[:, :, i0:i1] @ k[:, :, j0:j1].transpose(-1, -2)).float()
            if w < n:
                score.masked_fill_((pos[i0:i1, None] - pos[None, j0:j1]).abs() > w, float("-inf"))
            out.append(score.softmax(-1).to(v.dtype) @ v[:, :, j0:j1])
    return torch.cat(out, dim=2)


def stub_kernels() -> None:
    """The checkpoint pickles references to flash_attn's function and to a Triton graph-attention kernel: point the
    first at window_attention and load the second against a stub (to_pyg then replaces its blocks)."""
    fa, fi = types.ModuleType("flash_attn"), types.ModuleType("flash_attn.flash_attn_interface")
    fa.__version__ = "2.7.4"
    fa.flash_attn_func = fi.flash_attn_func = window_attention
    fa.flash_attn_interface = fi
    gt = types.ModuleType("anemoi.models.triton.gt")

    class GraphTransformerFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            raise RuntimeError("the block should be on the pyg backend")

    gt.GraphTransformerFunction = GraphTransformerFunction
    sys.modules |= {"flash_attn": fa, "flash_attn.flash_attn_interface": fi, "anemoi.models.triton.gt": gt}


def to_pyg(model) -> int:
    """Put every graph-transformer block on the plain PyTorch message passing (no weights of its own)."""
    from anemoi.models.layers.conv import GraphTransformerConv

    blocks = [m for m in model.modules() if getattr(m, "graph_attention_backend", None) == "triton"]
    for m in blocks:
        m.graph_attention_backend, m.conv = "pyg", GraphTransformerConv(out_channels=m.out_channels_conv)
    return len(blocks)


# ------------------------------------------------------------------------------------------------ reductions
def ep_rings(lat):
    """Start and end of each latitude ring of the reduced Gaussian grid (points are stored ring by ring)."""
    cut = np.flatnonzero(np.diff(lat) != 0) + 1
    return np.r_[0, cut], np.r_[cut, len(lat)]


def ep_quadratics(f, rings) -> dict:
    """One day's zonal-mean eddy quadratics on every model level and latitude ring, as qbo_duct._quadratics defines
    them (waves 1..EP_KMAX), with the zonal means beside them: {uv, vth, th, u, v, bg}: (level, ring); bg = the
    share of longitudes below ground."""
    out = {k: np.zeros((len(LEVELS), len(rings[0])), np.float32) for k in ("uv", "vth", "th", "u", "v", "bg")}
    sp = np.asarray(f["sp"], np.float64) / 100.0 if "sp" in f else None

    def waves(x):
        X = np.fft.rfft(x)
        X[0] = 0.0
        X[EP_KMAX + 1 :] = 0.0
        return np.fft.irfft(X, n=len(x))

    for i, lev in enumerate(LEVELS):
        u, v = np.asarray(f[f"u_{lev}"], np.float64), np.asarray(f[f"v_{lev}"], np.float64)
        th = np.asarray(f[f"t_{lev}"], np.float64) * (1000.0 / lev) ** KAPPA
        for j, (a, b) in enumerate(zip(*rings)):
            up, vp, thp = waves(u[a:b]), waves(v[a:b]), waves(th[a:b])
            out["uv"][i, j], out["vth"][i, j] = (up * vp).mean(), (vp * thp).mean()
            out["th"][i, j], out["u"][i, j], out["v"][i, j] = th[a:b].mean(), u[a:b].mean(), v[a:b].mean()
            if sp is not None:
                out["bg"][i, j] = (sp[a:b] < lev).mean()
    return out


# ------------------------------------------------------------------------------------------------------ the run
def main(a) -> int:
    stub_kernels()
    from anemoi.inference.runners.simple import SimpleRunner

    load = torch.load  # the checkpoint is pickled for CUDA: load it on the CPU
    torch.load = lambda *args, **kw: load(*args, **(kw | {"map_location": "cpu"}))
    torch.set_num_threads(a.threads or os.cpu_count())
    t = pd.Timestamp(a.cycle)
    work, save = Path(a.work), Path(a.save)
    members = [m for m in range(a.first, a.first + a.members) if not (save / f"{t:%Y%m%d%H}_m{m:03d}.npz").exists()]
    if not members:
        print(f"{t:%Y-%m-%d %HZ}: every member held")
        return 0
    t0 = time.time()
    fields = initial_fields(work, t, a.analysis)
    print(f"{t:%Y-%m-%d %HZ}: {len(fields)} fields x 2 times on O96 in {time.time() - t0:.0f} s", flush=True)
    precision = a.precision if a.precision != "auto" else "bf16" if native_half() else "32"
    print(f"precision: {precision}", flush=True)
    runner = SimpleRunner(a.checkpoint, device="cpu", precision=precision, allow_nans=True)
    print(f"graph blocks moved to the pyg backend: {to_pyg(runner.model)}", flush=True)
    save.mkdir(parents=True, exist_ok=True)
    whole, donors = fields, a.stratosphere.split(",") if a.stratosphere else []
    for m in members:
        if donors:
            day = pd.Timestamp(donors[m % len(donors)])
            fields = with_stratosphere(whole, initial_fields(work, day, a.analysis))
            print(f"member {m}: the polar stratosphere of {day:%Y-%m-%d}", flush=True)
        torch.manual_seed(a.seed + m)
        t1 = last = time.time()
        kept, days, coords, ep = {k: [] for k in KEEP}, [], None, []
        for st in runner.run(input_states={"date": t.to_pydatetime(), "fields": dict(fields)}, lead_time=24 * a.days):
            now, f = time.time(), st["fields"]
            d = int((pd.Timestamp(st["date"]) - t) / D1)
            if coords is None:
                coords = (np.asarray(st["latitudes"], np.float32), np.asarray(st["longitudes"], np.float32))
                lat = coords[0]
                band, rings = (lat > 57.5) & (lat < 62.5), ep_rings(lat)
            if d in (1, a.days) or d % 10 == 0:
                print(
                    f"member {m} day {d:2d}: {now - last:5.1f} s  2t {np.nanmean(f['2t']) - 273.15:+.2f} C, "
                    f"z500 {np.nanmean(f['z_500']) / G:.0f} m, u10 60N {np.nanmean(f['u_10'][band]):+.1f} m/s",
                    flush=True,
                )
            last = now
            days.append(d)
            for k in KEEP:
                kept[k].append(np.asarray(f[k], np.float32))
            ep.append(ep_quadratics(f, rings))
        out = save / f"{t:%Y%m%d%H}_m{m:03d}.npz"
        np.savez(
            out.with_suffix(".tmp.npz"),
            days=np.array(days),
            lat=coords[0],
            lon=coords[1],
            seed=a.seed + m,
            ep_lev=np.array(LEVELS, float),
            ep_lat=lat[rings[0]],
            **{f"ep_{k}": np.stack([e[k] for e in ep]) for k in ep[0]},
            **{k: np.stack(v) for k, v in kept.items()},
        )
        out.with_suffix(".tmp.npz").rename(out)
        print(f"member {m}: {a.days} days in {time.time() - t1:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cycle", help="YYYY-MM-DDTHH")
    p.add_argument("--checkpoint", required=True, help="aifs-subs-crps-0.1.ckpt")
    p.add_argument("--work", required=True, help="where the analyses are kept")
    p.add_argument("--save", required=True, help="directory for the per-member output")
    p.add_argument("--members", type=int, default=1)
    p.add_argument("--first", type=int, default=0, help="index of the first member (its seed is --seed + index)")
    p.add_argument("--days", type=int, default=46)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--threads", type=int, default=0, help="CPU threads (default: every processor)")
    # bfloat16, the checkpoint's own precision, is fast only on processors with that arithmetic; emulated, a model day
    # took 330 s on a runner that does one in about 60 s at 32 bits
    p.add_argument("--precision", default="auto", choices=("auto", "bf16", "32"), help="autocast precision on the CPU")
    p.add_argument("--analysis", default="open", choices=("open", "era5"), help="where the two input times come from")
    p.add_argument(
        "--stratosphere", help="YYYY-MM-DD,...: each member's polar stratosphere from the next of these days"
    )
    sys.exit(main(p.parse_args()))
