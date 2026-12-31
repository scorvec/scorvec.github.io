#!/usr/bin/env python3
"""Which ensemble forecasts the Hadley and Walker circulations best: the archived runs against ERA5.

    python src/overturn_verify.py --out assets/verification      # -> tropics.json, tropics.webp

The archive of overturn.py holds, for every fifth day's 00 UTC run of AIFS-ENS, IFS-ENS and GEFS, the mean of four
members' zonal-mean v and 5S-5N divergent zonal wind at days 5, 10 and 15, with ERA5 on the same days. Each run's
streamfunctions (mmsf.streamfunction, walker.streamfunction) are corrected as the site's forecasts are, by the model's
drift in the season's window (overturn.WINDOW), here measured without the run and those within EXCL days of it, and
scored on the runs all three models hold:

    skill = 1 - MSE(forecast) / MSE(the ERA5 1991-2020 normal of the day)

The squared error is weighted by mass over 150-925 hPa, and by area over 35S-35N for the Hadley cells; the Walker
circulation is scored round the whole equator. Intervals come from resampling blocks of BLOCK consecutive runs. A
model's skill is kept where its 95 % interval lies above zero, and one model is called better than another where the
interval of the ratio of their errors leaves out one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import build_hadley_clim as B
import mmsf
import overturn as O
import walker
from doycal import noleap_doy

P_HPA = np.asarray(mmsf.LEVELS, float)
P_PA = P_HPA * 100.0
LEADS = O.DRIFT_LEADS[1:]  # days
EXCL = 7  # days: a run this close to the scored one is left out of its drift
BLOCK, NBOOT = 4, 4000  # runs in a resampled block (20 days), resamples
LEV = (P_HPA >= 150) & (P_HPA <= 925)
TROPICS = np.abs(B.LAT15) <= 35.0
CELLS = {"hadley": "Hadley cells", "walker": "Walker circulation"}


def psi_of(vbar: np.ndarray, ud: np.ndarray) -> dict:
    """The two streamfunctions of (..., lev, 721) zonal-mean v and (..., lev, 173) divergent zonal wind."""
    v = B.band_v(vbar.astype(float), O.LAT)
    h = np.stack([mmsf.streamfunction(x, P_PA, B.LAT15) for x in v.reshape(-1, *v.shape[-2:])])
    w = np.stack([walker.streamfunction(x, P_PA) for x in ud.astype(float).reshape(-1, *ud.shape[-2:])])
    return {"hadley": h.reshape(v.shape), "walker": w.reshape(ud.shape)}


def weights() -> dict:
    """Mass (and, for the Hadley cells, area) weights of the scored part of each section, summing to one."""
    dp = np.gradient(P_PA)[LEV]
    h = np.zeros((P_PA.size, B.LAT15.size))
    h[np.ix_(LEV, TROPICS)] = dp[:, None] * np.cos(np.deg2rad(B.LAT15[TROPICS]))[None, :]
    w = np.zeros((P_PA.size, O.NLON_UD))
    w[LEV, :-1] = dp[:, None]  # the last longitude repeats the first
    return {"hadley": h / h.sum(), "walker": w / w.sum()}


def scores(ref: dict) -> tuple:
    """(the scored runs, {cell: {model or "normal": (run, lead) weighted mean squared error}})."""
    era = pd.DatetimeIndex(ref["era5_time"])
    at = {t: i for i, t in enumerate(era)}
    truth = psi_of(ref["era5_vbar"], ref["era5_ud"])
    doy = noleap_doy(era)
    ch, cw = xr.open_dataarray(mmsf.CLIM), xr.open_dataset(walker.CLIM)["psi_coeffs"]
    normal = {
        "hadley": np.stack([mmsf.clim_psi(ch, d) for d in doy]),
        "walker": np.stack([walker.clim_psi(cw, d) for d in doy]),
    }
    starts = {m: pd.DatetimeIndex(ref[f"{m}_start"]) for m in O.MODELS}
    runs = starts["aifs"].intersection(starts["ifs"]).intersection(starts["gefs"])
    runs = runs[[all(s + pd.Timedelta(days=d) in at for d in LEADS) for s in runs]]
    wt, out = weights(), {c: {} for c in CELLS}
    valid = np.array([[at[s + pd.Timedelta(days=d)] for d in LEADS] for s in runs])  # (run, lead) -> ERA5 day
    for c in CELLS:
        out[c]["normal"] = (((normal[c] - truth[c])[valid]) ** 2 * wt[c]).sum((-2, -1))
    for m in O.MODELS:
        fc, st = psi_of(ref[f"{m}_vbar"][:, 1:], ref[f"{m}_ud"][:, 1:]), starts[m]
        day = noleap_doy(st)
        gap = np.abs(day[:, None] - day[None, :])
        w = np.clip(1.0 - np.minimum(gap, 365.0 - gap) / O.WINDOW, 0.0, None)
        date = st.values.astype("datetime64[D]").astype(int)
        w[np.abs(date[:, None] - date[None, :]) < EXCL] = 0.0
        w = w[st.get_indexer(runs)]  # (scored run, every run of the model)
        for c in CELLS:
            err = np.full(fc[c].shape, np.nan)
            for j, d in enumerate(LEADS):
                got = np.array([s + pd.Timedelta(days=d) in at for s in st])
                err[got, j] = fc[c][got, j] - truth[c][[at[s + pd.Timedelta(days=d)] for s in st[got]]]
            held = np.isfinite(err).all((-2, -1))  # (run, lead)
            drift = np.einsum("sr,rl...->sl...", w, np.where(held[..., None, None], err, 0.0))
            drift /= (w @ held)[..., None, None]
            out[c][m] = ((err[st.get_indexer(runs)] - drift) ** 2 * wt[c]).sum((-2, -1))
    return runs, out


def resampled(n: int, rng) -> np.ndarray:
    """(NBOOT, n) run indices: blocks of BLOCK consecutive runs drawn with replacement, wrapping at the end."""
    first = rng.integers(0, n, size=(NBOOT, int(np.ceil(n / BLOCK))))
    return ((first[:, :, None] + np.arange(BLOCK)) % n).reshape(NBOOT, -1)[:, :n]


def table(runs, mse: dict) -> dict:
    rng = np.random.default_rng(20250704)
    ix = resampled(len(runs), rng)
    doc = {
        "first": f"{runs[0]:%Y-%m-%d}",
        "last": f"{runs[-1]:%Y-%m-%d}",
        "runs": len(runs),
        "leads": list(LEADS),
        "cells": {},
    }
    for c, name in CELLS.items():
        models, best = {}, []
        for m in O.MODELS:
            boot = 1.0 - mse[c][m][ix].mean(1) / mse[c]["normal"][ix].mean(1)  # (NBOOT, lead)
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            models[m] = {
                "label": O.MODELS[m]["label"],
                "skill": np.round(1.0 - mse[c][m].mean(0) / mse[c]["normal"].mean(0), 3).tolist(),
                "lo": np.round(lo, 3).tolist(),
                "hi": np.round(hi, 3).tolist(),
                "shown": (lo > 0).tolist(),
            }
        for j in range(len(LEADS)):
            rmse = {m: np.sqrt(mse[c][m][:, j].mean()) for m in O.MODELS}
            lead = min(rmse, key=rmse.get)
            ratio = [
                np.percentile(np.sqrt(mse[c][lead][ix, j].mean(1) / mse[c][m][ix, j].mean(1)), 97.5)
                for m in O.MODELS
                if m != lead
            ]
            best.append(lead if models[lead]["shown"][j] and max(ratio) < 1.0 else None)
        doc["cells"][c] = {"name": name, "models": models, "best": best}
    return doc


def figure(doc: dict, path: Path) -> None:
    import house
    import matplotlib.pyplot as plt

    house.apply(1.55)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), sharey=True, layout="constrained")
    for ax, cell in zip(axes, doc["cells"].values(), strict=True):
        for k, (m, v) in enumerate(cell["models"].items()):
            for j, y in enumerate(v["skill"]):
                if not v["shown"][j]:
                    continue
                x = j + 0.27 * (k - 1)
                ax.bar(x, y, 0.25, color=house.MODEL[m], label=v["label"] if j == 0 else None)
                ax.errorbar(x, y, [[y - v["lo"][j]], [v["hi"][j] - y]], fmt="none", ecolor=house.INK, capsize=3, lw=1.2)
                if cell["best"][j] == m:
                    ax.plot(x, v["hi"][j] + 0.035, marker="*", ms=15, color=house.INK, ls="none")
        for j in range(len(doc["leads"])):
            if not any(v["shown"][j] for v in cell["models"].values()):
                ax.text(j, 0.02, "no skill\nbeyond chance", ha="center", va="bottom", color=house.MUTED)
        ax.axhline(0, color=house.ROLE["zero"], lw=1.2)
        ax.set_xlim(-0.5, len(doc["leads"]) - 0.5)
        ax.set_xticks(range(len(doc["leads"])), [f"day {d}" for d in doc["leads"]])
        ax.set_title(cell["name"])
    axes[0].set_ylabel("skill against the normal (1 = perfect)")
    handles, names = axes[0].get_legend_handles_labels()
    star = plt.Line2D([], [], marker="*", ms=15, color=house.INK, ls="none")
    axes[0].legend([*handles, star], [*names, "better than both others"], loc="upper right")
    fig.savefig(path, dpi=150, format="webp", pil_kwargs={"quality": 92, "method": 4})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", type=Path, default=O.REF, help="the archive (release overturn-ref-v1)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    doc = table(*scores(O.load_ref(a.ref)))
    (a.out / "tropics.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    figure(doc, a.out / "tropics.webp")
    for c in doc["cells"].values():
        print(
            c["name"],
            {v["label"]: list(zip(v["skill"], v["shown"], strict=True)) for v in c["models"].values()},
            "best",
            c["best"],
        )


if __name__ == "__main__":
    main()
