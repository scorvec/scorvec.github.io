#!/usr/bin/env python3
"""An AIFS-SUBS run (run.py's members) reduced to the files the site's figures are drawn from.

    python reduce.py 2026-12-21 --runs RUNS --out part_000.npz          one job's members -> a part
    python reduce.py 2026-12-21 --parts PARTS --ref era5_00z_1991-2020.npz --out OUT

Every field goes on the 0.5 deg grid and through gefs_daily.Acc, the reduction the GEFS page's own run file comes
from, run here over the model's 46 days and the weeks of WEEKS (six, then days 43-46). The member files are too big
to gather in one job (about 170 MB each), so each job that runs members reduces its own, and the parts are joined:
  aifssubs2_full_<date>.npz  per-member weekly maps (w_), 2.5 deg dailies (m_), 10 hPa height north of 19.5 N (n_zg10),
                             vortex scalars (s), the equatorial band of the MJO, and the ensemble-mean dailies (e_)
  aifssubs2_<date>.npz       its small part: members, scalars, s, band and e_
  aifssubs_clim_<date>.npz   d_<tag>: the ERA5 1991-2020 normal of the 00 UTC state on each valid day
  aifssubs_strat_<date>.npz  every member's 100 hPa eddy heat flux by latitude (total, wave 1, wave 2), the two regional
                             fluxes, the 65-90 N cap height by level, the zonal-mean 10 hPa temperature north of 60 N
                             (t10, on t10_lat), the angular momentum (aam: globe, NH, SH), and the members' mean E-P
                             flux quadratics
  aifssubs_z500_<date>.npz   every member's 500 hPa height on the 2.5 deg grid, packed
  aifssubs_z10_<date>.npz    every member's 10 hPa height north of 19.5 N, packed
  aifssubs_low_<date>.npz    every member's 100 hPa height and 2 m temperature (90-20 N) and sea-level pressure on the
                             2.5 deg grid, packed
  aifssubs_t2m_<date>.npz    every member's 2 m temperature over the contiguous US (US_BOX of the 1.5 deg grid), packed:
                             what the degree days are computed from (scripts/gefs/aifs_degdays.py)
  aifssubs_chi_<date>.npz    every member's 200 hPa velocity potential in the tropics (scripts/lib/chi_strip.py), packed:
                             the MJO page's index, maps and time-longitude chart (scripts/mjo/src/vpm_forecast.py)
  aifssubs_upper_<date>.npz  the upper stratosphere, in the form scripts/strat/upperstrat.py reads: every member's 60 deg
                             wind and polar-cap temperature from 100 to 2 hPa, and the members' mean 5 and 2 hPa
                             height and temperature poleward of 20 deg, 1 deg, with the temperature's standard deviation,
                             and the mean temperature by level along 90E-90W across the pole and in the zonal mean
  aifssubs_jet_<date>.npz    every member's weekly 200 hPa zonal wind, packed: the North Pacific jet's indices
                             (scripts/mjo/src/pacjet_subs.py)
  aifssubs_sacz_<date>.npz   every member's ingredients of the South Atlantic Convergence Zone (scripts/lib/sacz.py)
  aifssubs_hadley_<date>.npz every member's daily zonal-mean meridional wind on the levels and rows the Hadley cells'
                             streamfunction is summed over (scripts/mjo/src/mmsf.py), packed
The runs start at 00 UTC. Day d is the model's state d days later (rain and outgoing longwave radiation are summed over
the 24 h step), so the normals are of that hour.
"""

from __future__ import annotations

import argparse
import functools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
G = 9.80665
# tag of gefs_daily.TABLE -> (member field, scale)
SRC = {
    "t2m": ("2t", 1.0), "mslp": ("msl", 1.0), "zg500": ("z_500", 1 / G), "u850": ("u_850", 1.0), "v850": ("v_850", 1.0),
    "u200": ("u_200", 1.0), "v200": ("v_200", 1.0), "pr": ("tp", 1000.0), "olr": ("ttr", -1 / 86400.0),
    "zg100": ("z_100", 1 / G), "zg10": ("z_10", 1 / G), "t100": ("t_100", 1.0), "t10": ("t_10", 1.0),
    "u100": ("u_100", 1.0), "u10": ("u_10", 1.0), "t850": ("t_850", 1.0), "v100": ("v_100", 1.0), "v10": ("v_10", 1.0),
}  # fmt: skip


DAYS = 46
CHI_PACK = 500.0  # per 1e6 m2 s-1
HADLEY_LEV = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]  # hPa, mmsf.LEVELS
HADLEY_LAT = np.linspace(90.0, -90.0, 121)  # build_hadley_clim.LAT15
HADLEY_PACK = 2000.0  # per m s-1
WEEKS = [(1, 7), (8, 14), (15, 21), (22, 28), (29, 35), (36, 42), (43, 46)]
US_BOX = (slice(24, 48), slice(154, 198))  # 54-19.5 N, 129-64.5 W of the 1.5 deg grid
# the small file's keys, with the ensemble-mean dailies: what the maps, the vortex panels and the lead-lag figure read
SLIM = ("members", "scalars", "s", "band")


@functools.cache
def to_half_weights():
    """The O96 to 0.5 deg interpolation as a sparse matrix, read once: the library reads its file on every call."""
    from earthkit.regrid.db import find

    weights, shape = find({"grid": "O96"}, {"grid": (0.5, 0.5)}, "linear")
    return weights, shape


def to_half(x):
    """(days, O96 points) -> (days, 361, 720) on the 0.5 deg grid, 90 -> -90, from 0E."""
    weights, shape = to_half_weights()
    return (weights @ x.T).T.reshape(len(x), *shape)


def member(path, GD):
    d = np.load(path)
    acc = GD.Acc(tuple(GD.TABLE))
    for tag, (name, scale) in SRC.items():
        h = to_half(d[name][: GD.DAYS].astype("float64") * scale)
        for i in range(GD.DAYS):
            acc.add(tag, i + 1, h[i])
    return acc.finish()


# the stratosphere page's reductions, as scripts/strat/heatflux100.py (fluxes, regional) and forecast_drip.py (cap_of)
# define them on the 0.5 deg grid: the site's workflow draws from these, the member fields being too big to upload
K_MAX = 72
REGIONS = {"sib": (45.0, 75.0, 140.0, 200.0), "can": (45.0, 75.0, 230.0, 280.0)}
DRIP = [1000, 925, 850, 700, 500, 300, 250, 200, 100, 50, 10, 5, 2]
LAT_H, LON_H = np.arange(90.0, -90.0 - 1e-6, -0.5), np.arange(0.0, 360.0 - 1e-6, 0.5)
G0 = 9.80665
EP_AXES = ("ep_lev", "ep_lat")
T10_ROWS = LAT_H >= 60.0


def t10_zonal(d, days):
    """(day, latitude of T10_ROWS): a member's zonal-mean 10 hPa temperature, what nh_vortex.polar_t reads."""
    return to_half(d["t_10"][:days].astype("float64"))[:, T10_ROWS].mean(-1)


def strat_member(path, days):
    d = np.load(path)
    v, t = to_half(d["v_100"][:days].astype("float64")), to_half(d["t_100"][:days].astype("float64"))
    n = v.shape[-1]
    V, T = np.fft.rfft(v, axis=-1)[..., : K_MAX + 1], np.fft.rfft(t, axis=-1)[..., : K_MAX + 1]
    per_k = 2.0 * np.real(V * np.conj(T)) / n**2
    out = {"hf_tot": per_k[..., 1:].sum(-1), "hf_k1": per_k[..., 1], "hf_k2": per_k[..., 2]}
    prod = (v - v.mean(-1, keepdims=True)) * (t - t.mean(-1, keepdims=True))
    for k, (la0, la1, lo0, lo1) in REGIONS.items():
        mla, mlo = (la0 <= LAT_H) & (la1 >= LAT_H), (lo0 <= LON_H) & (lo1 >= LON_H)
        w = np.cos(np.deg2rad(LAT_H[mla]))
        out[f"hfr_{k}"] = (prod[..., mla, :][..., mlo].mean(-1) * w).sum(-1) / w.sum()
    cap = LAT_H >= 65.0
    w = np.cos(np.deg2rad(LAT_H[cap]))
    levs = [L for L in DRIP if f"z_{L}" in d.files]
    caps = [(to_half(d[f"z_{L}"][:days].astype("float64") / G0)[:, cap].mean(-1) * w).sum(-1) / w.sum() for L in levs]
    out["C"] = np.stack(caps, axis=-1)  # (day, level) polar-cap height, m
    out["t10"] = t10_zonal(d, days)
    # the run's own zonal-mean eddy quadratics (subs.ep_quadratics), for the members' mean E-P flux
    ep = {
        k: d[k].astype("float64") if k in EP_AXES else d[k][:days].astype("float64")
        for k in d.files
        if k.startswith("ep_")
    }
    return out, levs, ep


UPPER = [100.0, 70.0, 50.0, 30.0, 10.0, 5.0, 2.0]
UPPER_MAPS = [5.0, 2.0]
KAPPA = 0.2854  # run.py's potential temperature


def member_psi(ep, days):
    """A member's residual circulation in every trailing week, (week, level from 5 to 100 hPa, latitude 90S -> 90N)."""
    from residual_circ import daily_psi, trailing_weeks

    fields = (ep[f"ep_{k}"] for k in ("u", "uv", "vth", "th"))
    return daily_psi(ep["ep_lat"], ep["ep_lev"], *fields, [d - 1 for d in trailing_weeks(days)])[1]


def upper_member(path, days):
    """A member's (u at 60 deg, polar-cap temperature), each (hemisphere, day, level of UPPER), and its maps (hemisphere,
    day, height or temperature, level of UPPER_MAPS, latitude 20 -> 90 deg, longitude), 1 deg; and its temperature by level (hemisphere, day,
    level of UPPER, place) from 20 deg on 90E over the pole to 20 deg on 90W, and in the zonal mean from 20 to 90 deg."""
    d = np.load(path)
    lat, lev = d["ep_lat"].astype("float64"), d["ep_lev"].tolist()
    at = [lev.index(L) for L in UPPER]
    u = d["ep_u"][:days, at].astype("float64")  # (day, level, ring)
    t = d["ep_th"][:days, at].astype("float64") * (np.array(UPPER)[:, None] / 1000.0) ** KAPPA
    o = np.argsort(lat)
    u60, cap = [], []
    for s in (1.0, -1.0):
        u60.append(np.apply_along_axis(lambda x: np.interp(60.0 * s, lat[o], x[o]), -1, u))  # noqa: B023
        m = lat * s >= 60.0
        w = np.cos(np.deg2rad(lat[m]))
        cap.append((t[..., m] * w).sum(-1) / w.sum())
    f = np.stack(
        [
            np.stack([to_half(d[f"{p}_{L:g}"][:days].astype("float64") / g)[:, ::2, ::2] for L in UPPER_MAPS], axis=1)
            for p, g in (("z", G0), ("t", 1.0))
        ],
        axis=1,
    )  # (day, height or temperature, level, latitude 90 -> -90, longitude)
    # level by level, only what the sections need: 90E, 90W and the zonal mean
    line = []
    for L in UPPER:
        x = to_half(d[f"t_{L:g}"][:days].astype("float64"))[:, ::2]
        line.append(np.stack([x[..., 180], x[..., 540], x.mean(-1)]))
    line = np.stack(line, axis=2)  # (90E 90W mean, day, level, latitude 90 -> -90)
    cut, zonal = [], []
    for rows in (slice(70, None, -1), slice(110, None)):
        east, west, mean = line[..., rows]
        cut.append(np.concatenate([east, west[..., -2::-1]], axis=-1))
        zonal.append(mean)
    return np.stack(u60), np.stack(cap), np.stack([f[..., 70::-1, :], f[..., 110:, :]]), np.stack(cut), np.stack(zonal)


def z10(m, members, path):
    """Every member's 10 hPa height north of 19.5 N, packed to 1 m: the stratosphere page's member sheets."""
    np.savez_compressed(path, q=np.round(m - 30000.0).astype("int16"), offset=30000.0, members=members)


def low(z100, mslp, t2m, path):
    """Every member's 100 hPa height and 2 m temperature (90-20 N) and sea-level pressure (the globe) on the 2.5 deg grid,
    packed to 1 m, 0.1 K and 0.1 hPa: the stratosphere page's one-member view and the teleconnection indices (scripts/gefs/aifs_telecon.py)."""
    np.savez_compressed(
        path,
        q100=np.round(z100[:, :, :29] - 16000.0).astype("int16"),
        qmsl=np.round((mslp - 100000.0) / 10.0).astype("int16"),
        qt2m=np.round((t2m[:, :, :29] - 273.15) * 10.0).astype("int16"),
    )


def z500(m, path):
    """Every member's 500 hPa height on the 2.5 deg grid, packed to 0.2 m: the site's regime labels read it."""
    np.savez_compressed(path, q=np.round((m - 5500.0) * 5.0).astype("int16"), offset=5500.0, scale=5.0)


def normals(base, GD, R, path):
    """d_<tag> on the valid days, linear between the 5-day centres (common-year calendar)."""
    ref = np.load(path)
    centres = np.arange(1, 366, 5)
    days = [base + pd.Timedelta(days=k) for k in range(1, GD.DAYS + 1)]
    doy = R.noleap_doy(np.array(days, dtype="datetime64[D]")).astype(float)
    out = {}
    for key in ref.files:
        n = ref[key].astype("float64")
        k = np.floor((doy - 1) / 5).astype(int) % 73
        w = ((doy - centres[k]) / 5.0)[:, None, None]
        out["d_" + key[2:]] = ((1 - w) * n[k] + w * n[(k + 1) % 73]).astype("float32")
    return out


def modules():
    """The GEFS reduction on the model's whole range, not the 35 days of GEFS."""
    sys.path[:0] = [str(HERE.parent / "gefs"), str(HERE.parent / "lib")]
    import gefs_daily as GD
    import gefs_reforecast as R

    GD.DAYS, GD.WEEKS = DAYS, WEEKS
    return GD, R


def hadley_v(ep):
    """(day, HADLEY_LEV, HADLEY_LAT): a member's zonal-mean meridional wind, read off the run's rings."""
    lat, at = ep["ep_lat"], [ep["ep_lev"].tolist().index(lev) for lev in HADLEY_LEV]
    up = np.argsort(lat)
    return np.apply_along_axis(lambda v: np.interp(HADLEY_LAT, lat[up], v[up]), -1, ep.pop("ep_v")[:, at])


def reduced(path):
    """One member: (the keys stacked over members, the 1.5 deg dailies to sum, the cap heights' levels, the E-P
    quadratics to sum); None when it is incomplete."""
    GD, _ = modules()
    import chi_strip
    import sacz
    from momentum import momentum

    r = member(path, GD)
    if r is None:
        return None
    one = {f"w_{t}": GD.weekly(r[f"d_{t}"]) for t in GD.MAPS}
    one |= {f"m_{t}": r[f"m_{t}"] for t in GD.MEMBER_VIEW}
    one |= {"n_zg10": r["d_zg10"][:, :48], "s": r["s"], "band": np.stack([GD.band(r[f"d_{t}"]) for t in GD.BANDF])}
    one["us_t2m"] = r["d_t2m"][:, *US_BOX]
    one["sacz"] = sacz.ingredients(r["d_u850"], r["d_v850"], r["d_u200"])
    one["chi"] = chi_strip.strip(r["d_u200"], r["d_v200"])
    st, levs, ep = strat_member(path, GD.DAYS)
    one |= {f"s_{k}": v for k, v in st.items()}
    one["s_aam"] = momentum(ep["ep_u"], ep["ep_bg"], ep["ep_lev"], ep["ep_lat"])
    one["s_psi"] = member_psi(ep, GD.DAYS)
    if "ep_v" in ep:  # member files written before the run kept it go without
        one["hadley"] = hadley_v(ep)
    one["x_u60"], one["x_capT"], up, cut, zonal = upper_member(path, GD.DAYS)
    ep |= {"up": up.astype("float32"), "up_t2": up[:, :, 1] ** 2, "up_cut": cut, "up_zonal": zonal}
    return {k: v.astype("float32") for k, v in one.items()}, {t: r[f"d_{t}"] for t in GD.TABLE}, levs, ep


def part(files, path, workers):
    """One job's members reduced to a file: every member's maps, dailies, scalars and stratosphere reductions stacked,
    the 1.5 deg dailies and the E-P quadratics summed over the members. `combine` joins the parts."""
    keep, esum, eps, ms, levs, t0 = {}, {}, {}, [], [], time.time()
    with ProcessPoolExecutor(workers) as pool:
        for p, got in zip(files, pool.map(reduced, files)):
            if got is None:
                print(f"  {p.name}: incomplete, skipped")
                continue
            one, daily, levs, ep = got
            ms.append(p.stem[-4:])
            for k, v in one.items():
                keep.setdefault(k, []).append(v)
            for t, v in daily.items():
                esum[f"e_{t}"] = esum.get(f"e_{t}", 0) + v
            for k, v in ep.items():
                eps[f"p_{k}"] = v if k in EP_AXES else eps.get(f"p_{k}", 0) + v
            if len(ms) % 10 == 0 or len(ms) == len(files):
                print(f"  {len(ms)} members ({time.time() - t0:.0f} s)", flush=True)
    stacked = {k: np.stack(v) for k, v in keep.items()}
    np.savez_compressed(
        path, members=np.array(ms), lev=np.array(levs, float), ep_n=len(ms) if eps else 0, **stacked, **esum, **eps
    )


def combine(paths, GD, R, base, ref, out):
    """The run's files from its parts."""
    date = f"{base:%Y%m%d}"
    parts = [np.load(p) for p in paths]
    n = sum(len(z["members"]) for z in parts)
    names = parts[0].files

    def stack(k):
        return np.concatenate([z[k] for z in parts])

    def total(k):
        return sum(z[k].astype("float64") for z in parts)

    full = dict(
        members=stack("members"),
        scalars=np.array([x[0] for x in GD.SCALARS]),
        **{k: stack(k) for k in names if k[:2] in ("w_", "m_") or k in ("n_zg10", "s", "band")},
        **{k: (total(k) / n).astype("float32") for k in names if k.startswith("e_")},
    )
    np.savez_compressed(out / f"aifssubs2_full_{date}.npz", **full)
    np.savez_compressed(
        out / f"aifssubs2_{date}.npz", **{k: v for k, v in full.items() if k in SLIM or k.startswith("e_")}
    )
    z500(full["m_zg500"], out / f"aifssubs_z500_{date}.npz")
    z10(full["n_zg10"], full["members"], out / f"aifssubs_z10_{date}.npz")
    low(full["m_zg100"], full["m_mslp"], full["m_t2m"], out / f"aifssubs_low_{date}.npz")
    n_ep = int(sum(z["ep_n"] for z in parts))
    eps = [k for k in names if k.startswith("p_ep_")]
    np.savez_compressed(
        out / f"aifssubs_strat_{date}.npz",
        members=full["members"],
        hf_lat=LAT_H,
        t10_lat=LAT_H[T10_ROWS],
        lev=parts[0]["lev"],
        leads=np.arange(1, GD.DAYS + 1) * 24,
        **{k[2:]: stack(k) for k in names if k.startswith("s_")},
        ep_n=n_ep,
        **{k[2:]: parts[0][k] if k[2:] in EP_AXES else (total(k) / n_ep).astype("float32") for k in eps},
    )
    np.savez_compressed(out / f"aifssubs_t2m_{date}.npz", q=GD.pack("t2m", stack("us_t2m")), members=full["members"])
    np.savez_compressed(
        out / f"aifssubs_sacz_{date}.npz", model="aifssubs", init=f"{base:%Y-%m-%dT%H}", first=1, x=stack("sacz")
    )
    np.savez_compressed(out / f"aifssubs_jet_{date}.npz", w_u200=GD.pack("u200", full["w_u200"]))
    if "hadley" in names:
        np.savez_compressed(
            out / f"aifssubs_hadley_{date}.npz",
            members=full["members"],
            lev=np.array(HADLEY_LEV, float),
            lat=HADLEY_LAT,
            q=np.clip(np.round(stack("hadley") * HADLEY_PACK), -32767, 32767).astype("int16"),
            scale=HADLEY_PACK,
        )
    chi = {"q": np.round(stack("chi") * CHI_PACK).astype("int16"), "scale": CHI_PACK}
    np.savez_compressed(out / f"aifssubs_chi_{date}.npz", members=full["members"], **chi)
    mean = total("p_up") / n_ep
    sd = np.sqrt(np.maximum(total("p_up_t2") / n_ep - mean[:, :, 1] ** 2, 0.0) * n_ep / max(n_ep - 1, 1))
    np.savez_compressed(
        out / f"aifssubs_upper_{date}.npz",
        init=f"{base:%Y-%m-%dT%H}:00",
        members=full["members"],
        levels=np.array(UPPER),
        leads_h=np.arange(1, GD.DAYS + 1) * 24,
        u60=stack("x_u60").swapaxes(0, 1),
        capT=stack("x_capT").swapaxes(0, 1),
        maps=mean.astype("float32"),
        sd_t=sd.astype("float32"),
        map_levels=np.array(UPPER_MAPS),
        cut=(total("p_up_cut") / n_ep).astype("float32"),
        zonal=(total("p_up_zonal") / n_ep).astype("float32"),
        note="",
    )
    np.savez_compressed(out / f"aifssubs_clim_{date}.npz", **normals(base, GD, R, ref))
    print(f"{date}: {n} members -> {out}", flush=True)


def main(a):
    base = pd.Timestamp(a.cycle)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.runs:
        files = sorted(Path(a.runs).glob(f"{base:%Y%m%d%H}_m???.npz"))
        if not files:
            sys.exit(f"no members of {a.cycle} in {a.runs}")
        part(files, out, a.workers)
        return
    paths = sorted(Path(a.parts).glob("part_*.npz"))
    if not paths:
        sys.exit(f"no parts in {a.parts}")
    out.mkdir(exist_ok=True)
    GD, R = modules()
    combine(paths, GD, R, base, a.ref, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cycle", help="YYYY-MM-DD")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--runs", help="a directory of member files: reduce them to the part file --out")
    g.add_argument("--parts", help="a directory of part files: join them into the run's files in the directory --out")
    p.add_argument("--workers", type=int, default=2, help="with --runs: members reduced at once (about 1.5 GB each)")
    p.add_argument("--ref", help="with --parts: the ERA5 normals of 00 UTC (build_normals.py)")
    p.add_argument("--out", required=True)
    main(p.parse_args())
