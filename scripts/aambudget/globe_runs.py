"""The global model (globe_model.py) from an observed state, with equal weights, with 0.6 / 0.4, and with equal weights
and a nudge of 0.001 K that shows how fast small differences grow by themselves. The first six hours, with 0.6 / 0.4,
let the start settle and are the same in every run.

    python scripts/aambudget/globe_runs.py run NAME --start ANALYSIS.grib2 --out DIR      # NAME: equal, offset, nudged
    python scripts/aambudget/globe_runs.py summary --start ANALYSIS.grib2 --check LATER.grib2 --out DIR
                                                       # the three runs -> studies/momentum-budget/globe.json
    python scripts/aambudget/globe_runs.py zonal --out DIR     # DIR/<start date>/{equal,offset}, made with `run --zonal`
                                                       # -> studies/momentum-budget/zonal.json, by latitude

The analyses are IFS open data: wind, temperature and height on pressure levels at the start, and the 500 hPa height a
day later. A run is about 40 minutes on four threads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import eccodes
import numpy as np
from globe_model import G, RD, SHT, Globe
from momentum_terms import OUT
from netCDF4 import Dataset
from scipy.stats import ttest_1samp

RUNS = {"equal": (0.0, 0.0), "offset": (0.2, 0.0), "nudged": (0.0, 1e-3)}  # eps, nudge in K
SIZE, STEP, SETTLE, HOURS = dict(truncation=213, n_lat=320, n_lev=30), 1200.0, 6, 126
SHOWN = (1.0, 0.85, 0.7, 0.5, 0.25)  # sigma of the levels kept every hour
BELT = 4  # degrees of latitude
TOP = 50  # hPa, the highest level taken from an analysis
OROGRAPHY = Path(__file__).resolve().parents[1] / "mjo" / "data" / "reference" / "era5_orography.nc"


def read(path: Path) -> dict:
    """Fields on pressure levels, by name and level, north to south and east from Greenwich."""
    out = {}
    with open(path, "rb") as f:
        while (h := eccodes.codes_grib_new_from_file(f)) is not None:
            if eccodes.codes_get(h, "typeOfLevel") == "isobaricInhPa":
                a = eccodes.codes_get_values(h).reshape(eccodes.codes_get(h, "Nj"), eccodes.codes_get(h, "Ni"))
                west = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
                key = eccodes.codes_get(h, "shortName"), eccodes.codes_get(h, "level")
                out[key] = np.roll(a, round(west / 360 * a.shape[1]), 1)
            eccodes.codes_release(h)
    return out | {("gh", p): a / G for (name, p), a in out.items() if name == "z"}


def spectral(g: Globe, a: np.ndarray) -> np.ndarray:
    return SHT.analysis_2d(map=a[None].astype(float), spin=0, geometry="CC", **g.shape)[0]


def between(a: np.ndarray, k: np.ndarray, w: np.ndarray) -> np.ndarray:
    """A column field between its levels k and k + 1."""
    return np.take_along_axis(a, k, 0) * (1 - w) + np.take_along_axis(a, k + 1, 0) * w


def observed(g: Globe, path: Path) -> dict:
    """The analysis on the model's levels, over the model's terrain."""
    f = read(path)
    levels = sorted(p for name, p in f if name == "u" and p >= TOP)
    with Dataset(OROGRAPHY) as d:
        height = np.asarray(d["geopotential_at_surface"][:], float)[:: -1 if d["latitude"][0] < 0 else 1]  # metres
    g.terrain(g.to_grid((spectral(g, height) * np.exp(-1.5 * (g.degree / g.L) ** 4))[None])[0])
    z, T = (g.to_grid(np.array([spectral(g, f[name, p]) for p in levels])) for name in ("gh", "t"))
    u, v = (np.array([f[name, p] for p in levels], float) for name in ("u", "v"))
    u, v = g.wind(*g.turning(u, v, "CC"))
    logp, last = np.log(np.array(levels) * 100.0), len(levels) - 2
    k = np.clip((z > g.height).sum(0) - 1, 0, last)[None]
    top, bottom = (np.take_along_axis(z, k + i, 0)[0] for i in (0, 1))
    k = k[0]
    q = logp[k] + (top - g.height) / (top - bottom) * (logp[k + 1] - logp[k])
    q = np.where(g.height < z[-1], logp[-1] + G * (z[-1] - g.height) / (RD * T[-1]), q)  # ground below the last level
    at = np.log(g.sigma)[:, None, None] + q
    k = np.clip(np.searchsorted(logp, at.ravel()).reshape(at.shape) - 1, 0, last)
    w = np.clip((at - logp[k]) / (logp[k + 1] - logp[k]), 0, 1)
    za, Da = g.turning(between(u, k, w), between(v, k, w))
    return g.state(za, Da, g.to_waves(between(T, k, w)), g.to_waves(q[None])[0])


def run(name: str, start: Path, out: Path, zonal: bool = False) -> None:
    """`zonal`: keep the budget and its latitudes only, not the fields."""
    (out / name).mkdir(parents=True, exist_ok=True)
    eps, nudge = RUNS[name]
    settling, model = Globe(**SIZE, dt=STEP, eps=0.2), Globe(**SIZE, dt=STEP, eps=eps)
    s = observed(settling, start)
    model.terrain(settling.height)
    kept = [int(np.argmin(abs(model.sigma - x))) for x in SHOWN]
    budget, rows, per_hour = [], [], round(3600 / STEP)
    for hour in range(HOURS + 1):
        if hour:
            for _ in range(per_hour):
                s, b = (settling if hour <= SETTLE else model).step(s)
                budget.append([b[k] for k in ("M", "mountain", "core", "diffusion", "friction")])
                rows.append(b["rows"])
            np.save(out / name / "budget.npy", np.array(budget))
        if hour == HOURS:
            np.save(out / name / "rows.npy", np.array(rows))  # (step, momentum and mountain torque, latitude)
        if not zonal:
            np.savez(
                out / name / f"h{hour:03d}.npz", u=s["u"][kept].astype("f2"), v=s["v"][kept].astype("f2"),
                lev=model.sigma[kept], mu=model.mu, hs=model.height.astype("f4"),
            )  # fmt: skip
        if hour % 6 == 0 and not zonal:
            np.savez(out / name / f"spec{hour:03d}.npz", **{k: s[k].astype("c8") for k in ("za", "Da", "Ta", "qa")})
        if hour == SETTLE and nudge:
            noise = np.random.default_rng(1).normal(size=s["Ta"].shape) * np.exp(-((model.degree / 40) ** 2))
            s = model.state(s["za"], s["Da"], s["Ta"] + nudge * noise * (model.degree > 0), s["qa"])


def height_500(g: Globe, file: Path) -> np.ndarray:
    with np.load(file) as d:
        s = g.state(*(d[k].astype(complex) for k in ("za", "Da", "Ta", "qa")))
    z = np.tensordot(g.hydrostatic, s["T"], 1) / G + g.height
    logp = np.log(g.sigma)[:, None, None] + s["q"]
    k = np.clip((logp < np.log(5e4)).sum(0) - 1, 0, g.K - 2)[None]
    low, high = (np.take_along_axis(logp, k + i, 0) for i in (0, 1))
    return between(z, k, (np.log(5e4) - low) / (high - low))[0]


def summary(start: Path, check: Path, out: Path) -> None:
    g = Globe(**SIZE, dt=STEP, eps=0.0)
    with np.load(out / "equal" / "h000.npz") as d:
        g.height = d["hs"].astype(float)
    before, after = (g.to_grid(spectral(g, read(p)["gh", 500])[None])[0] for p in (start, check))
    weight = g.area / (g.area.sum() * g.I)

    def spread(a):
        return float(np.sqrt((a**2 * weight).sum()))

    def match(a, b):
        a, b = (x - (x * weight).sum() for x in (a, b))
        return float((a * b * weight).sum() / spread(a) / spread(b))

    res = {"day_one": {"no_change": round(spread(after - before), 1)}, "torques": {}, "behind": {}}
    budget = {n: np.load(out / n / "budget.npy") for n in RUNS}
    first = SETTLE * round(3600 / STEP)
    for n, b in budget.items():
        z0, z1 = (height_500(g, out / n / f"spec{h:03d}.npz") for h in (0, 24))
        res["day_one"][n] = {"error": round(spread(z1 - after), 1), "r": round(match(z1 - z0, after - before), 3)}
        names = ("mountain", "core", "diffusion", "friction")
        res["torques"][n] = dict(zip(names, b[first:, 1:].mean(0).round(3).tolist()))
        gap = (b[:, 0] - budget["equal"][:, 0]) / 86400  # Hadley days
        res["behind"][n] = [0.0, *gap[first + 2 :: 3].round(3).tolist()]  # every hour from the switch
    (OUT / "globe.json").write_text(json.dumps(res) + "\n")
    print({k: res[k] for k in ("day_one", "torques")})


def belts(rows: np.ndarray) -> np.ndarray:
    """Sums over the BELT-degree belts from the South Pole, of amounts along the model's latitudes (last axis)."""
    x = np.polynomial.legendre.leggauss(rows.shape[-1])[0][::-1]
    belt = ((np.degrees(np.arcsin(x)) + 90) // BELT).astype(int)
    return np.stack([rows[..., belt == b].sum(-1) for b in range(180 // BELT)], -1)


def paired(x: np.ndarray) -> dict:
    """The mean over the start dates of a difference between the runs, its 95 % interval and p value (paired t test)."""
    test = ttest_1samp(x, 0.0)
    lo, hi = test.confidence_interval()
    return {k: np.round(v, 3).tolist() for k, v in dict(mean=x.mean(0), lo=lo, hi=hi, p=test.pvalue).items()}


def zonal(out: Path) -> None:
    """Every start date's two runs by latitude: the mountain torque, and the momentum the uneven weights cost."""
    first, per_day = SETTLE * round(3600 / STEP), round(86400 / STEP)
    dates = sorted(p.name for p in out.iterdir() if all((p / n / "rows.npy").exists() for n in ("equal", "offset")))
    rows = {n: np.array([np.load(out / d / n / "rows.npy") for d in dates]) for n in ("equal", "offset")}
    budget = {n: np.array([np.load(out / d / n / "budget.npy") for d in dates])[:, first:] for n in rows}
    torque = {n: r[:, first:, 1] for n, r in rows.items()}  # (date, step, latitude)
    gap = (rows["offset"] - rows["equal"])[:, first:, 0] / 86400  # Hadley days
    parts = (budget["offset"] - budget["equal"]).cumsum(1) * STEP / 86400  # what each torque adds to the gap
    hourly = slice(round(3600 / STEP) - 1, None, round(3600 / STEP))
    last = belts(gap[:, -per_day:].mean(1))
    res = {
        "dates": dates,
        "belt": BELT,
        "torque": {n: belts(t.mean(1)).round(3).tolist() for n, t in torque.items()},
        "gap": last.round(3).tolist(),
        "gap_test": paired(last),
        "behind": gap.sum(-1)[:, hourly].round(3).tolist(),
        "parts": {
            k: {"runs": parts[:, hourly, i].round(3).tolist(), "last_day": paired(parts[:, -per_day:, i].mean(1))}
            for i, k in ((1, "mountain"), (2, "core"), (4, "friction"))
        },
        "terms": {
            k: {n: b[..., i].mean(1).round(3).tolist() for n, b in budget.items()}
            | {"difference": paired((budget["offset"] - budget["equal"])[..., i].mean(1))}
            for i, k in enumerate(("mountain", "core", "diffusion", "friction"), 1)
        },
        "behind_last_day": paired(gap[:, -per_day:].sum(-1).mean(1)),
        "likeness": [round(float(np.corrcoef(*belts(np.array([t[i].mean(0) for t in torque.values()])))[0, 1]), 5) for i in range(len(dates))],
    }  # fmt: skip
    (OUT / "zonal.json").write_text(json.dumps(res) + "\n")
    print({k: res[k] for k in ("dates", "terms", "behind_last_day", "likeness")})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("run", "summary", "zonal"))
    p.add_argument("name", nargs="?", choices=tuple(RUNS))
    p.add_argument("--start", type=Path)
    p.add_argument("--check", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--zonal", action="store_true", help="run: keep the budget by latitude only")
    a = p.parse_args()
    if a.what == "run":
        run(a.name, a.start, a.out, a.zonal)
    elif a.what == "zonal":
        zonal(a.out)
    else:
        summary(a.start, a.check, a.out)


if __name__ == "__main__":
    main()
