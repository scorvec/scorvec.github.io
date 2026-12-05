#!/usr/bin/env python3
"""Extract CMIP6 daily fields for the MJO impact composites (by RMM phase and calendar month).

Streams the public Pangeo CMIP6 zarr stores (anonymous GCS) and keeps only small reductions. The members of the
screened models run in Actions, one job each (.github/workflows/mjo-impacts-ref.yml).

Per (model, member, variable), 1979-2014 of the historical run, regridded bilinearly (cyclic in longitude) to:
  band   15S-15N x 144 at 2.5 deg      rlut, pr, u850, u250  (the W&H RMM grid; spectra and propagation)
  na     15-75N, 190-310E at 2 deg     tas, pr               (North America)
  sa     57S-15N, 270-330E at 2 deg    tas, pr               (South America)
  nh     0-90N x 144 at 2.5 deg        z500, psl             (flat NH map)
stored as float16 in cmip6_mjo/red/<model>_<member>_<var>.npz with the model's own dates (cftime
calendars kept: 360-day and noleap models carry their own month/day). Units: pr mm/day, tas K, rlut W m-2, ua m/s, zg m, psl hPa.

The daily `day` table carries ua and zg on plev8 (1000, 850, 700, 500, 250, 100, 50, 10 hPa) in chunks that hold all 8
levels, so one level costs the full 3-D read (~11-19 GB a member for 1979-2014); 250 hPa stands in for RMM's 200 hPa.

Members: every historical member of the screened models that has daily rlut, pr, tas and ua (z500 and psl too where it
has zg / psl),
with its store, in data/reference/cmip6_mjo_members.csv (written from the Pangeo catalogue). The reductions of the
first build (up to two members a model) are fingerprinted in data/reference/cmip6_mjo_red_digest.json, and a member
extracted again is checked against it.

    python cmip6_mjo_extract.py screen             # one member per candidate model: rlut + pr (Pangeo catalogue)
    python cmip6_mjo_extract.py members M1 M2 ...  # every member of the screened models -> cmip6_mjo_members.csv
    python cmip6_mjo_extract.py member MODEL MEM   # one listed member: rlut, pr, tas, ua (+ z500, psl), checked on its
                                                   # digest; VARS=psl,... extracts only those
    python cmip6_mjo_extract.py digest             # fingerprint the listed members' reductions in red/ -> the digest
    python cmip6_mjo_extract.py list
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
from localdirs import env_dir

OUT = env_dir("DATA_ARCHIVE", "cmip6_mjo", "red")
CAT = Path(__file__).resolve().parents[2] / "strat" / "data" / "cmip6" / "pangeo_cmip6.csv"
MEMBERS = Path(__file__).resolve().parents[1] / "data" / "reference" / "cmip6_mjo_members.csv"
# catalogue members whose stores do not cover Y0-Y1 (found by the extraction), left out of MEMBERS
SHORT = {("CESM2", "r9i1p1f1"): "its ua store ends in 1889"}
DIGEST = MEMBERS.with_name("cmip6_mjo_red_digest.json")
NEED = ["rlut", "pr", "ua", "tas"]  # daily variables a member must have to be used (zg and psl are optional)
OPTIONAL = ["zg", "psl"]
Y0, Y1 = 1979, 2014
GRIDS = {
    "band": (np.arange(-15.0, 15.01, 2.5), np.arange(0.0, 360.0, 2.5)),
    "na": (np.arange(15.0, 75.01, 2.0), np.arange(190.0, 310.01, 2.0)),
    "sa": (np.arange(-57.0, 15.01, 2.0), np.arange(270.0, 330.01, 2.0)),
    "nh": (np.arange(0.0, 90.01, 2.5), np.arange(0.0, 360.0, 2.5)),
}
# which grids each stored variable goes to
PLAN = {
    "rlut": ["band"],
    "pr": ["band", "na", "sa"],
    "tas": ["na", "sa"],
    "ua": ["band"],
    "z500": ["nh"],
    "psl": ["nh"],
}
# job variable -> (store variable, {output name: pressure level or None}); ua is read ONCE for both levels
SRC = {
    "rlut": ("rlut", {"rlut": None}),
    "pr": ("pr", {"pr": None}),
    "tas": ("tas", {"tas": None}),
    "ua": ("ua", {"u850": 85000.0, "u250": 25000.0}),
    "z500": ("zg", {"z500": 50000.0}),
    "psl": ("psl", {"psl": None}),
}


@functools.cache
def catalog():
    c = pd.read_csv(CAT)
    return c[(c.table_id == "day") & (c.experiment_id == "historical")]


def candidates():
    d = catalog()
    piv = (
        d[d.variable_id.isin(["rlut", "ua", "tas", "pr", "zg"])]
        .groupby(["source_id", "variable_id"])
        .member_id.nunique()
        .unstack(fill_value=0)
    )
    ok = piv[(piv.get("rlut", 0) > 0) & (piv.get("ua", 0) > 0) & (piv.get("tas", 0) > 0) & (piv.get("pr", 0) > 0)]
    return ok


def members(model, need):
    """Members that have every variable in `need`, r1 first."""
    d = catalog()
    s = d[(d.source_id == model) & d.variable_id.isin(need)]
    have = s.groupby("member_id").variable_id.nunique()
    m = sorted(
        have[have == len(set(need))].index, key=lambda x: (not x.startswith("r1i1p1"), int(x[1 : x.index("i")]), x)
    )
    return m


def zstore(model, member, var):
    """The catalogue's latest store of (model, member, variable), or None."""
    d = catalog()
    s = d[(d.source_id == model) & (d.member_id == member) & (d.variable_id == var)]
    if not len(s):
        return None
    return s.sort_values("version").zstore.iloc[-1]


def write_members(models):
    """Every member of `models` with all of NEED, and its stores (an OPTIONAL one empty where the member has none)
    -> MEMBERS."""
    rows = [
        {
            "model": m,
            "member": mem,
            **{v: zstore(m, mem, v) for v in NEED},
            **{v: zstore(m, mem, v) or "" for v in OPTIONAL},
        }
        for m in models
        for mem in members(m, NEED)
        if (m, mem) not in SHORT
    ]
    df = pd.DataFrame(rows)
    df.to_csv(MEMBERS, index=False)
    print(df.groupby("model").agg(members=("member", "size"), with_zg=("zg", lambda z: int((z != "").sum()))))
    print(f"{len(df)} members, {int((df.zg != '').sum())} with zg -> {MEMBERS.name}")


def listed(model, member):
    """The MEMBERS row of (model, member): its store per variable."""
    df = pd.read_csv(MEMBERS, keep_default_na=False)
    r = df[(df.model == model) & (df.member == member)]
    if not len(r):
        raise SystemExit(f"{model} {member} is not in {MEMBERS.name}")
    return r.iloc[0]


def fingerprint(path):
    """sha256 (16 hex digits) of every array of a reduction file, over its dtype, shape and bytes."""
    out = {}
    with np.load(path) as z:
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            out[k] = hashlib.sha256(f"{a.dtype}{a.shape}".encode() + a.tobytes()).hexdigest()[:16]
    return out


def write_digest():
    """Fingerprints of the listed members' reductions present in red/ -> DIGEST."""
    df = pd.read_csv(MEMBERS, keep_default_na=False)
    out = {
        f.name: fingerprint(f)
        for model, member in zip(df.model, df.member)
        for f in sorted(OUT.glob(f"{model}_{member}_*.npz"))
        if f.stem.rsplit("_", 1)[1] in SRC
    }
    DIGEST.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(out)} reductions fingerprinted -> {DIGEST.name}")


def check_digest(names):
    """Compare fresh reductions with the fingerprints of the same files from the first build (a warning per file
    that differs)."""
    ref = json.loads(DIGEST.read_text())
    for name in names:
        if name not in ref:
            print(f"{name}: not in the first build")
            continue
        got = fingerprint(OUT / name)
        diff = sorted(k for k in set(ref[name]) | set(got) if ref[name].get(k) != got.get(k))
        if diff:
            print(f"::warning::{name} differs from the first build's reduction in {diff}")
        else:
            print(f"{name}: identical to the first build's reduction")


def _interp(block, lat, lon, glat, glon):
    """(t, lat, lon) -> (t, glat, glon), bilinear, cyclic in longitude, latitude clamped at the edges."""
    order = np.argsort(lat)
    lat = lat[order]
    block = block[:, order, :]
    lonc = np.concatenate([lon[-1:] - 360.0, lon, lon[:1] + 360.0])
    blk = np.concatenate([block[:, :, -1:], block, block[:, :, :1]], axis=2)
    ix = np.interp(glon % 360.0, lonc, np.arange(len(lonc)))
    iy = np.interp(glat, lat, np.arange(len(lat)))
    x0 = np.floor(ix).astype(int)
    x1 = np.minimum(x0 + 1, len(lonc) - 1)
    fx = (ix - x0)[None, None, :]
    y0 = np.floor(iy).astype(int)
    y1 = np.minimum(y0 + 1, len(lat) - 1)
    fy = (iy - y0)[None, :, None]
    a = blk[:, y0][:, :, x0]
    b = blk[:, y0][:, :, x1]
    c = blk[:, y1][:, :, x0]
    d = blk[:, y1][:, :, x1]
    return (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy).astype(np.float32)


def extract(model, member, var, z):
    """Stream one (model, member, variable) from store `z` and write its reductions. Resumable: a finished file is
    skipped."""
    import xarray as xr

    dest = OUT / f"{model}_{member}_{var}.npz"
    if dest.exists():
        return f"{dest.name} exists"
    src, outv = SRC[var]
    if not z:
        return f"{model} {member} {var}: no store"
    t0 = time.time()
    ds = xr.open_zarr(
        z,
        storage_options={"token": "anon"},
        consolidated=True,
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    )
    da = ds[src]
    # bytes decoded per day: a plev8 chunk is decoded whole, whichever levels are kept
    per_day = np.prod([s for d_, s in zip(da.dims, da.shape) if d_ != "time"]) * 4
    latn = "lat" if "lat" in da.dims else "latitude"
    lonn = "lon" if "lon" in da.dims else "longitude"
    kidx = {}
    if "plev" in da.dims:
        p = da["plev"].values.astype(float)
        if p.max() < 2000:  # some stores label hPa
            p = p * 100.0
        for name, lev in outv.items():
            k = int(np.argmin(np.abs(p - lev)))
            if abs(p[k] - lev) > 1.0:
                return f"{model} {member} {var}: level {lev} missing (have {p})"
            kidx[name] = k
        da = da.isel(plev=sorted(set(kidx.values())))
        kpos = {name: sorted(set(kidx.values())).index(k) for name, k in kidx.items()}
    yrs = np.array([t.year for t in da.time.values])
    sel = (yrs >= Y0) & (yrs <= Y1)
    ii = np.flatnonzero(sel)
    da = da.isel(time=slice(int(ii[0]), int(ii[-1]) + 1))  # a slice keeps the zarr chunk layout
    lat = da[latn].values.astype(float)
    lon = da[lonn].values.astype(float) % 360.0
    so = np.argsort(lon)
    lon = lon[so]
    times = da.time.values
    dates = np.array([f"{t.year:04d}-{t.month:02d}-{t.day:02d}" for t in times])
    scale = {"pr": 86400.0, "psl": 0.01}.get(var, 1.0)  # kg m-2 s-1 -> mm/day, Pa -> hPa
    outs = {(n, g): [] for n in outv for g in PLAN[var]}
    nt = len(times)
    # Blocks ALIGNED to the zarr time chunks (a 180-day block over a 1,135-day chunk re-read the chunk six times),
    # several chunks per block so dask fetches them concurrently, capped near 1.5 GB of decoded chunks.
    csz = da.chunks[0] if da.chunks else (nt,)
    cap = max(1, int(1.5e9 // per_day))
    bounds, cur, start = [], 0, 0
    for c in csz:
        if cur and cur + c > cap:
            bounds.append((start, start + cur))
            start += cur
            cur = 0
        cur += c
    if cur:
        bounds.append((start, start + cur))
    nbytes = 0
    for i0, i1 in bounds:
        raw = da.isel(time=slice(i0, i1)).values.astype(np.float32)
        nbytes += raw.nbytes
        for n in outv:
            blk = (raw[:, kpos[n]] if kidx else raw)[..., so] * scale
            for g in PLAN[var]:
                glat, glon = GRIDS[g]
                outs[(n, g)].append(_interp(blk, lat, lon, glat, glon).astype(np.float16))
    arr = {f"{n}_{g}": np.concatenate(v, axis=0) for (n, g), v in outs.items()}
    cal = str(getattr(times[0], "calendar", "standard"))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        dates=dates,
        calendar=cal,
        **arr,
        **{f"lat_{g}": GRIDS[g][0] for g in PLAN[var]},
        **{f"lon_{g}": GRIDS[g][1] for g in PLAN[var]},
    )
    tmp.rename(dest)
    dt = time.time() - t0
    return f"{model} {member} {var}: {nt} days, {nbytes / 1e9:.1f} GB decoded in {dt:.0f} s ({cal})"


def run(jobs, workers=2):
    """jobs: (model, member, variable, store)."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import dask

    dask.config.set(scheduler="threads", num_workers=6)
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_safe, *j): j for j in jobs}
        for f in futs:
            print(f.result(), flush=True)


def _safe(model, member, var, z):
    import dask

    dask.config.set(scheduler="threads", num_workers=8)
    for attempt in range(3):
        try:
            return extract(model, member, var, z)
        except Exception as e:  # noqa: BLE001
            err = f"{model} {member} {var}: FAILED ({type(e).__name__}: {str(e)[:160]})"
            time.sleep(20 * (attempt + 1))
    return err


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    workers = int(os.environ.get("W", "2"))
    if cmd == "list":
        print(candidates().to_string())
        return 0
    if cmd == "screen":
        jobs = []
        for m in candidates().index:
            mem = members(m, NEED)
            if not mem:
                print(m, "no member with rlut/pr/ua/tas")
                continue
            jobs += [(m, mem[0], v, zstore(m, mem[0], v)) for v in ("rlut", "pr")]
        run(jobs, workers=workers)
        return 0
    if cmd == "members" and len(sys.argv) > 2:
        write_members(sys.argv[2:])
        return 0
    if cmd == "member" and len(sys.argv) == 4:
        model, member = sys.argv[2:]
        r = listed(model, member)
        # the two plev8 reads (ua, z500) at the ends of the queue, so they overlap as little as possible
        only = [v for v in os.environ.get("VARS", "").split(",") if v]
        jobs = [
            (model, member, v, r[SRC[v][0]])
            for v in ("ua", "rlut", "pr", "tas", "psl", "z500")
            if r[SRC[v][0]] and (not only or v in only)
        ]
        run(jobs, workers=workers)
        names = [f"{model}_{member}_{j[2]}.npz" for j in jobs]
        missing = [n for n in names if not (OUT / n).exists()]
        if missing:
            print(f"{model} {member}: not written: {missing}")
            return 1
        check_digest(names)
        return 0
    if cmd == "digest":
        write_digest()
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())


def n34(model, member):
    """Monthly Nino-3.4 box mean (5S-5N, 170-120W) of the run's own Amon ts, 1979-2014 -> <model>_<member>_n34.npz.
    Used to remove the linear ENSO signal from the run's RMM, as Wheeler & Hendon (2004) did with an SST index."""
    import xarray as xr

    dest = OUT / f"{model}_{member}_n34.npz"
    if dest.exists():
        return f"{dest.name} exists"
    c = pd.read_csv(CAT)
    s = c[
        (c.table_id == "Amon")
        & (c.experiment_id == "historical")
        & (c.variable_id == "ts")
        & (c.source_id == model)
        & (c.member_id == member)
    ]
    if not len(s):
        return f"{model} {member}: no Amon ts"
    ds = xr.open_zarr(
        s.sort_values("version").zstore.iloc[-1], storage_options={"token": "anon"}, consolidated=True, use_cftime=True
    )
    da = ds["ts"]
    latn = "lat" if "lat" in da.dims else "latitude"
    lonn = "lon" if "lon" in da.dims else "longitude"
    lat = da[latn].values
    lon = da[lonn].values % 360
    box = da.isel({latn: np.flatnonzero((lat >= -5) & (lat <= 5)), lonn: np.flatnonzero((lon >= 190) & (lon <= 240))})
    w = np.cos(np.deg2rad(box[latn].values))
    v = box.values  # (t, lat, lon)
    ts_ = (v * w[None, :, None]).sum(1).mean(1) / w.sum()
    months = np.array([f"{t.year:04d}-{t.month:02d}" for t in da.time.values])
    keep = (months >= f"{Y0}-01") & (months <= f"{Y1}-12")
    np.savez_compressed(dest, months=months[keep], n34=ts_[keep].astype(np.float32))
    return f"{model} {member} n34: {keep.sum()} months"
