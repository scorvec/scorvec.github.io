#!/usr/bin/env python3
"""PROTOTYPE, not published: does a warm conveyor belt's outflow change the 500 hPa flow LAG_H later, with the flow
at the time held fixed? Across the members of one IFS-ENS run (wcb_fc.run's npz, which keeps each member's 500 hPa
height every 2 degrees over 20-80N), for each lead at least LAG_H before the last and each of wcb_fc.SECTORS:

  BELT     the strongest connected outflow region drawn on the outflow map (at least BELT_SHARE of the members, above
           the usual frequency) between 20 and 75N, by its share summed over the area;
  AMOUNT   each member's outflow area (km2) in that region widened by GROW degrees;
  RESPONSE the regression, across the members, of every member's height LAG_H later on its outflow area: alone, and
           with the leading CONTROL principal components of the members' height at the time over the sector (the flow
           the belt sat in) held fixed. Slopes are metres per standard deviation of the area; each cell's two-sided t
           test is kept at the false discovery rate wcb_fc.FDR over the sector.

-> one figure per lead (both sectors, alone and controlled) and downstream.json (per lead and sector: the belt, the
members, the share of cells kept and the largest kept response, alone and controlled).

    python scripts/wcb/wcb_downstream.py --fc wcb_fc.npz --archive <ELIAS root> --out-dir out
"""

from __future__ import annotations

import pyproj  # noqa: F401  before eccodes (wcb_fc): eckit's bundled libproj otherwise clashes

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elias as E
import wcb_fc as W

LAG_H = 48
BELT_SHARE = 0.2
GROW = 3  # degrees
CONTROL = 3  # principal components of the height at the time
BELT_LAT = (20.0, 75.0)
HALF = 90.0  # degrees of longitude either side of a sector's centre, as the outflow maps
CELL_KM2 = (W.METRE / 1e3) ** 2  # a 1 degree cell at the equator
BELT_COL = "#0b6e4f"  # green: the outflow maps' red would sit on the red shading
RESP_LEV = np.array([-40, -30, -20, -15, -10, -5, 5, 10, 15, 20, 30, 40])  # m per standard deviation


def east_of(lon, centre):
    """Degrees east of `centre`, -180 to 180."""
    return (np.asarray(lon) - centre + 180.0) % 360.0 - 180.0


def sector_cols(lon, centre, half=HALF):
    """The columns of `lon` within `half` degrees of `centre`, west to east."""
    d = east_of(lon, centre)
    idx = np.flatnonzero(np.abs(d) <= half)
    return idx[np.argsort(d[idx])]


def strongest_belt(share, shown, centre):
    """The outflow map at one lead (E.LAT x E.LON) -> (the strongest region, that region widened by GROW degrees) as
    masks on E.LAT x E.LON, or None without a region in the sector."""
    from scipy import ndimage

    cols = sector_cols(E.LON, centre)
    lat = E.LAT[:, None]
    m = (shown & (share >= BELT_SHARE) & (lat >= BELT_LAT[0]) & (lat <= BELT_LAT[1]))[:, cols]
    lab, k = ndimage.label(m)
    if not k:
        return None
    strength = ndimage.sum((share * np.cos(np.deg2rad(lat)))[:, cols], lab, index=np.arange(1, k + 1))
    best = lab == 1 + int(np.argmax(strength))
    belt, grown = np.zeros(share.shape, bool), np.zeros(share.shape, bool)
    belt[:, cols] = best
    grown[:, cols] = ndimage.binary_dilation(best, iterations=GROW)
    return belt, grown


def regress(y, x, controls=None):
    """y (member, cell) on x (member) with optional controls (member, c) and an intercept -> (the slope per standard
    deviation of x, its two-sided p) per cell."""
    from scipy.stats import t as student

    xs = (x - x.mean()) / x.std(ddof=1)
    cols = [np.ones_like(xs), xs] + ([] if controls is None else list(np.atleast_2d(controls.T)))
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(xs) - X.shape[1]
    s2 = ((y - X @ beta) ** 2).sum(axis=0) / dof
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 2.0 * student.sf(np.abs(beta[1] / se), dof)
    return beta[1], np.where(se > 0, p, np.nan)


def leading_pcs(z, k=CONTROL):
    """z (member, Z_LAT, cols) -> the scores (member, k) of the k leading principal components of the members' height
    about their mean, each cell weighted by the square root of the cosine of its latitude."""
    a = (z - z.mean(axis=0)) * np.sqrt(np.cos(np.deg2rad(W.Z_LAT)))[None, :, None]
    u, s, _ = np.linalg.svd(a.reshape(a.shape[0], -1), full_matrices=False)
    return u[:, :k] * s[:k]


def downstream(run, pr):
    """Per lead with a lead LAG_H later and per sector -> the belt and both regressions (see the module's notes)."""
    k_out, steps, z = W.STAGE.index("outflow"), list(run["steps"]), run["z500"]
    area = CELL_KM2 * np.repeat(np.cos(np.deg2rad(E.LAT))[:, None], E.LON.size, axis=1)  # km2 a cell
    out = []
    for i, step in enumerate(steps):
        if step + LAG_H not in steps:
            continue
        j = steps.index(step + LAG_H)
        for name, centre in W.SECTORS:
            got = strongest_belt(pr["share"][i, k_out], pr["shown"][i, k_out], centre)
            row = dict(lead=i, step=int(step), sector=name, centre=centre)
            if got is None:
                out.append(row)
                continue
            belt, grown = got
            ok = run["have"][i, k_out] & np.isfinite(z[i]).all(axis=(1, 2)) & np.isfinite(z[j]).all(axis=(1, 2))
            x = (run["foot"][i, k_out][:, grown] * area[grown]).sum(axis=1)[ok]
            cols = sector_cols(W.Z_LON, centre)
            now, later = z[i][ok][:, :, cols], z[j][ok][:, :, cols]
            w = pr["share"][i, k_out] * belt
            row.update(
                belt=belt,
                members=int(ok.sum()),
                belt_lat=float((w * E.LAT[:, None]).sum() / w.sum()),
                belt_lon=float(E.LON[np.argmax(w.sum(axis=0))]),
                area_mean_km2=float(x.mean()),
                area_sd_km2=float(x.std(ddof=1)),
                cols=cols,
                later_mean=later.mean(axis=0),
            )
            if row["area_sd_km2"] == 0.0:
                out.append(row)
                continue
            y = later.reshape(later.shape[0], -1)
            for key, controls in (("alone", None), ("controlled", leading_pcs(now))):
                slope, p = regress(y, x, controls)
                slope, p = slope.reshape(later.shape[1:]), p.reshape(later.shape[1:])
                kept = W.fdr(p, np.isfinite(p))
                big = np.abs(np.where(kept, slope, 0.0))
                at = np.unravel_index(np.argmax(big), big.shape)
                row[key] = dict(
                    slope=slope,
                    kept=kept,
                    share_kept=round(float(kept.mean()), 3),
                    largest_m=round(float(slope[at]), 1) if kept.any() else None,
                    largest_at=[float(W.Z_LAT[at[0]]), float(W.Z_LON[cols][at[1]])] if kept.any() else None,
                )
            out.append(row)
    return out


def figure(pr, rows, i, path, dpi=80):
    """Lead i: the response in each sector, alone and controlled, over the members' mean height LAG_H later."""
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm

    plt = W.mpl()
    mine = [r for r in rows if r["lead"] == i]
    map_w, left, gap_x, right, top, gap, bot = 6.4, 0.5, 0.35, 0.9, 1.05, 0.55, 0.3
    mh = map_w * (W.MAP_LAT[1] - W.MAP_LAT[0]) / 180.0
    Wd, H = left + 2 * map_w + gap_x + right, top + len(mine) * mh + (len(mine) - 1) * gap + bot
    fig = plt.figure(figsize=(Wd, H))
    cmap = plt.get_cmap("RdBu_r", RESP_LEV.size + 1)
    norm = BoundaryNorm(np.concatenate([[-1e3], RESP_LEV, [1e3]]), cmap.N)
    data = dict(transform=ccrs.PlateCarree())
    cf = None
    for r_i, r in enumerate(mine):
        for c_i, key in enumerate(("alone", "controlled")):
            rect = [
                (left + c_i * (map_w + gap_x)) / Wd,
                (bot + (len(mine) - 1 - r_i) * (mh + gap)) / H,
                map_w / Wd,
                mh / H,
            ]
            res = r.get(key)
            what = "outflow alone" if key == "alone" else "earlier flow held fixed"
            note = (
                "no belt outflow"
                if "belt" not in r
                else "no spread in the outflow"
                if res is None
                else f"{100 * res['share_kept']:.0f} % of cells kept"
            )
            ax = W.nh_map(fig, rect, f"{r['sector'].split(' and ')[0]} · {what} · {note}", r["centre"], HALF)
            if "belt" not in r:
                continue
            lon = r["centre"] + east_of(W.Z_LON[r["cols"]], r["centre"])  # continuous across the date line
            ax.contour(
                lon, W.Z_LAT, r["later_mean"], levels=np.arange(4800, 6000, 60), colors="#777", linewidths=0.6, **data
            )
            belt, blon = W.cyclic(r["belt"].astype(float))
            ax.contour(blon, E.LAT, belt, levels=[0.5], colors=BELT_COL, linewidths=1.6, zorder=6, **data)
            if res is not None:
                f = np.where(res["kept"], res["slope"], np.nan)
                cf = ax.contourf(lon, W.Z_LAT, f, levels=RESP_LEV, cmap=cmap, norm=norm, extend="both", **data)
    if cf is not None:
        cax = fig.add_axes([1 - (right - 0.2) / Wd, bot / H, 0.15 / Wd, (H - top - bot) / H])
        cb = fig.colorbar(cf, cax=cax, ticks=RESP_LEV)
        cb.set_label("m per standard deviation of the outflow", fontsize=8.5)
        cb.ax.tick_params(labelsize=8)
    v, v2 = pr["valid"][i], pr["valid"][i] + np.timedelta64(LAG_H, "h")
    fig.text(
        left / Wd,
        1 - 0.12 / H,
        f"PROTOTYPE — belt outflow on day {pr['steps'][i] / 24:g} (valid {v:%-d %b %HZ}) and the 500 hPa height "
        f"{LAG_H} h later ({v2:%-d %b %HZ}); IFS-ENS init {pr['init']:%Y-%m-%d %HZ}; {CONTROL} patterns held",
        fontsize=12,
        fontweight="bold",
        va="top",
        color=W.INK,
    )
    sub = (
        "Shading: change of each member's 500 hPa height with its outflow area in and around the green region (the "
        f"strongest belt outflow, {100 * BELT_SHARE:g} % of members or more), regressed across the members; kept at a "
        f"{100 * W.FDR:g} % false discovery rate. Grey: the members' mean height then, every 60 m."
    )
    fig.text(left / Wd, 1 - 0.45 / H, textwrap.fill(sub, int(Wd * 13)), fontsize=8.8, va="top", color=W.MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", pil_kwargs={"quality": 82, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc", required=True, help="wcb_fc.run's npz")
    ap.add_argument("--archive", required=True, help="the unzipped ELIAS 2.0 archive (the usual frequencies)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    run = W.load_run(a.fc)
    if "z500" not in run:
        raise SystemExit("the run file keeps no 500 hPa height (a run from before the prototype)")
    pr = W.products(run, a.archive)
    rows = downstream(run, pr)
    out = Path(a.out_dir)
    for i in sorted({r["lead"] for r in rows}):
        figure(pr, rows, i, out / f"downstream_F{i:02d}.webp")
    keep = ("lead", "step", "sector", "members", "belt_lat", "belt_lon", "area_mean_km2", "area_sd_km2")
    doc = dict(
        init=f"{pr['init']:%Y-%m-%dT%HZ}",
        lag_h=LAG_H,
        control=CONTROL,
        fdr=W.FDR,
        rows=[
            {k: (round(r[k], 1) if isinstance(r[k], float) else r[k]) for k in keep if k in r}
            | {
                key: {k: v for k, v in r[key].items() if k not in ("slope", "kept")}
                for key in ("alone", "controlled")
                if key in r
            }
            for r in rows
        ],
    )
    (out / "downstream.json").write_text(json.dumps(doc, indent=1) + "\n")
    for r in doc["rows"]:
        al, co = r.get("alone", {}), r.get("controlled", {})
        print(
            f"  day {r['step'] / 24:g} {r['sector'][:13]:13s}: "
            + (
                f"belt {r['belt_lat']:.0f}N {r['belt_lon']:.0f}E, kept alone {al.get('share_kept')} "
                f"(largest {al.get('largest_m')} m), controlled {co.get('share_kept')} (largest {co.get('largest_m')} m)"
                if "belt_lat" in r
                else "no belt outflow"
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
