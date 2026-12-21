#!/usr/bin/env python3
"""What leads what in one AIFS-SUBS run: the members' Greenland blocking, polar vortex and MJO against each other at
every lag, one figure.

    python aifs_links.py --date 20261221 --npz aifssubs2_20261221.npz --z500 aifssubs_z500_20261221.npz \
        --ref gefs_mjo_ref.npz --out assets/aifssubs

  series   per member and day, as departures from the members' mean (what the members differ in, the run's shared
           signal and the model's drift both gone):
             vortex    zonal-mean zonal wind at 10 hPa, 60 N (the run file's scalar)
             block     500 hPa height over Greenland, 60-80 N, 80-20 W (the Greenland blocking index's box)
             MJO       the two RMM components: the members' 15 S-15 N OLR and 850/200 hPa zonal wind on the Wheeler and
                       Hendon patterns of the site's reference file
           all as 5-day running means, from the window starting on day FIRST (before it the members barely differ)
  curve    for a lag L, the mean over every pair of windows L days apart of the correlation across members; for the
           MJO, whose state is two numbers, the mean of the variance of the other series its two components explain
  test     the same curve with the members of one series dealt at random (PERMS deals, the whole curve each time, so
           the overlap of the windows is in the null), two-sided for a correlation, one-sided for a variance explained;
           Benjamini-Hochberg at Q over every lag of every pair. A point is drawn solid only where it is kept.

One run is one start date: the figure says what this run's members do, not what the atmosphere does in general.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib")]
import palette

WINDOW, FIRST, MAXLAG, PERMS, Q = 5, 8, 15, 2000, 0.1
BOX = (60.0, 80.0, 280.0, 340.0)  # Greenland: lat, lat, lon, lon
LON15, LON25 = np.arange(0.0, 360.0, 1.5), np.arange(0.0, 360.0, 2.5)
PAIRS = (  # (first, second, label): a positive lag = the second follows the first
    ("block", "vortex", "Greenland blocking and the 10 hPa wind at 60°N"),
    ("mjo", "block", "MJO and Greenland blocking"),
    ("mjo", "vortex", "MJO and the 10 hPa wind at 60°N"),
)


def running(x: np.ndarray) -> np.ndarray:
    """(member, day, ...) -> the WINDOW-day running means from the window starting on day FIRST, standardised across
    the members: (window, member, ...)."""
    c = np.cumsum(np.concatenate([np.zeros_like(x[:, :1]), x], axis=1), axis=1)
    m = ((c[:, WINDOW:] - c[:, :-WINDOW]) / WINDOW)[:, FIRST - 1 :]
    m = m - m.mean(0)
    return np.moveaxis(m / m.std(0), 1, 0)


def series(run: Path, z500: Path, ref: Path) -> dict:
    f, r = np.load(run), np.load(ref)
    names = [str(x) for x in f["scalars"]]
    u = f["s"][:, names.index("u6010N")].astype(float)
    z = np.load(z500)
    lat, lon = np.linspace(90.0, -90.0, 73), LON25
    la, lo = (lat >= BOX[0]) & (lat <= BOX[1]), (lon >= BOX[2]) & (lon <= BOX[3])
    w = np.cos(np.deg2rad(lat[la]))[:, None] * np.ones(lo.sum())
    box = z["q"][:, :, la][:, :, :, lo].astype(float) / float(z["scale"]) + float(z["offset"])
    g = (box * w).sum((2, 3)) / w.sum()
    # the band holds [olr, u200, u850] on 1.5 deg; the patterns are on 2.5 deg
    b = f["band"].astype(float)
    b = b - b.mean(0)
    wrap = np.concatenate([b, b[..., :1]], axis=-1).reshape(-1, len(LON15) + 1)
    b25 = np.stack([np.interp(LON25, np.r_[LON15, 360.0], row) for row in wrap]).reshape(*b.shape[:-1], len(LON25))
    x = np.concatenate([b25[:, k] / float(r["std"][k]) for k in range(3)], axis=-1)  # (member, day, 3 x 144)
    rmm = [
        x @ np.concatenate([r["eof_olr"][k], r["eof_u200"][k], r["eof_u850"][k]]) / float(r["pc_std"][k])
        for k in (0, 1)
    ]
    n = min(u.shape[1], g.shape[1], rmm[0].shape[1])
    return {
        "vortex": running(u[:, :n])[..., None],
        "block": running(g[:, :n])[..., None],
        "mjo": running(np.stack([rmm[0][:, :n], rmm[1][:, :n]], axis=-1)),
    }  # each (window, member, components)


def curve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (window, member, 1 or 2), b (window, member, 1) -> by lag -MAXLAG..MAXLAG, the mean over the window pairs of
    the correlation (one component) or of the variance of b the two components explain."""
    m = a.shape[1]
    r = np.einsum("imk,jm->kij", a, b[..., 0]) / m  # (components, window of a, window of b)
    if len(r) == 1:
        stat = r[0]
    else:
        r12 = (a[..., 0] * a[..., 1]).mean(1)[:, None]
        stat = (r[0] ** 2 + r[1] ** 2 - 2 * r[0] * r[1] * r12) / (1 - r12**2)
    return np.array([np.diagonal(stat, lag).mean() for lag in range(-MAXLAG, MAXLAG + 1)])


def tested(a: np.ndarray, b: np.ndarray, rng) -> tuple:
    """-> (curve, p by lag): the members of b dealt at random, the whole curve each time."""
    seen = curve(a, b)
    one_sided = a.shape[-1] > 1
    beyond = np.zeros_like(seen)
    for _ in range(PERMS):
        null = curve(a, b[:, rng.permutation(b.shape[1])])
        beyond += (null >= seen) if one_sided else (np.abs(null) >= np.abs(seen))
    return seen, (beyond + 1) / (PERMS + 1)


def kept_at(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg over every value of p: true where it is kept."""
    flat = np.sort(p.ravel())
    passing = flat[flat <= q * np.arange(1, flat.size + 1) / flat.size]
    return p <= (passing.max() if passing.size else -1.0)


def figure(res: dict, keep: dict, base: dt.date, members: int, days: int, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import house

    house.apply()
    lags = np.arange(-MAXLAG, MAXLAG + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(left=0.07, right=0.985, top=0.78, bottom=0.2, wspace=0.2)
    colours = {"block-vortex": house.INK, "mjo-block": "#b5552b", "mjo-vortex": "#2b6ca3"}
    for ax, keys, ylabel in (
        (axes[0], ["block-vortex"], "correlation across members"),
        (axes[1], ["mjo-block", "mjo-vortex"], "share of variance explained by the MJO (%)"),
    ):
        for k in keys:
            y = res[k] * (100 if k.startswith("mjo") else 1)
            ax.plot(lags, y, color=colours[k], lw=2.2, alpha=0.45)
            ax.plot(lags[keep[k]], y[keep[k]], "o", color=colours[k], ms=7, label=LABEL[k])
            ax.plot(lags[~keep[k]], y[~keep[k]], "o", mfc="white", mec=colours[k], ms=6, mew=1.4)
        ax.axvline(0, color=palette.ROLE["zero"], lw=1.2)
        ax.axhline(0, color=palette.ROLE["zero"], lw=1.2)
        ax.set_xticks(range(-MAXLAG, MAXLAG + 1, 5))
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.17), frameon=False, fontsize=10, ncol=1, handletextpad=0.3)
    axes[0].set_xlabel("← the wind leads          days the wind follows the blocking →")
    axes[1].set_xlabel("← the MJO follows          days the MJO leads →")
    fig.text(
        0.02,
        0.955,
        f"What leads what among the members — AIFS-SUBS, init {base:%Y-%m-%d} 00Z",
        fontsize=14,
        fontweight="semibold",
    )
    fig.text(
        0.02,
        0.9,
        f"{members} members, {WINDOW}-day means over days {FIRST}–{days}, each member as its departure from the "
        "members' mean. Filled points pass a test against the members dealt at random; open points do not.",
        fontsize=10,
        color=house.INK2,
    )
    fig.text(
        0.02,
        0.03,
        "A negative correlation on the left: members with more Greenland blocking have a weaker vortex. One run is one "
        "start date: this is what its members do.",
        fontsize=9.5,
        color=house.MUTED,
    )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "aifssubs_links.webp", dpi=130, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)


LABEL = {
    "block-vortex": "Greenland blocking with the 10 hPa wind at 60°N",
    "mjo-block": "MJO with Greenland blocking",
    "mjo-vortex": "MJO with the 10 hPa wind at 60°N",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--npz", required=True, help="the run file: scalars, s and the members' equatorial band")
    ap.add_argument("--z500", required=True, help="the members' packed 500 hPa heights")
    ap.add_argument("--ref", required=True, help="gefs_mjo_ref.npz: the RMM patterns and their normalisation")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if "band" not in np.load(a.npz).files:
        print("  this run carries no equatorial band: no figure")
        return 0
    S = series(Path(a.npz), Path(a.z500), Path(a.ref))
    rng = np.random.default_rng(int(a.date))
    res, p = {}, {}
    for first, second, _ in PAIRS:
        res[f"{first}-{second}"], p[f"{first}-{second}"] = tested(S[first], S[second], rng)
    flags = kept_at(np.concatenate(list(p.values())), Q)
    keep = {k: flags[i * (2 * MAXLAG + 1) : (i + 1) * (2 * MAXLAG + 1)] for i, k in enumerate(p)}
    base = dt.date(int(a.date[:4]), int(a.date[4:6]), int(a.date[6:]))
    members, days = S["vortex"].shape[1], S["vortex"].shape[0] + FIRST + WINDOW - 2
    figure(res, keep, base, members, days, Path(a.out))
    (Path(a.out) / "data").mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "data" / "aifssubs_links.json").write_text(
        json.dumps(
            {
                "init": base.isoformat(),
                "members": members,
                "lags": list(range(-MAXLAG, MAXLAG + 1)),
                "pairs": {k: {"value": np.round(res[k], 3).tolist(), "kept": keep[k].tolist()} for k in res},
            }
        )
    )
    for k in res:
        best = int(np.abs(res[k]).argmax())
        print(
            f"  {k}: strongest {res[k][best]:+.2f} at lag {best - MAXLAG:+d}, {int(keep[k].sum())} lags kept",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
