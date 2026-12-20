#!/usr/bin/env python3
"""PROTOTYPE, not published: does a warm conveyor belt's outflow change the 500 hPa flow LAG_H later, with the flow
at the time held fixed? Across the members of one IFS-ENS run (wcb_fc.run's npz, which keeps each member's 500 hPa
height every 2 degrees over 20-80N), for each lead at least LAG_H before the last:

  BELTS    the TOP strongest connected outflow regions drawn on the outflow map (at least BELT_SHARE of the members,
           above the usual frequency) between 20 and 75N, joined across the date line, by their share summed over the
           area; each is followed in its own WINDOW, from UPSTREAM degrees west of it to DOWNSTREAM degrees east;
  AMOUNT   each member's outflow area (km2) in the belt's region widened by GROW degrees;
  RESPONSE the regression, across the members, of every member's height LAG_H later on its outflow area: alone, and
           with the leading CONTROL principal components of the members' height at the time over the window (the flow
           the belt sat in) held fixed. Slopes are metres per standard deviation of the area; each cell's two-sided t
           test is kept at the false discovery rate wcb_fc.FDR over the window;
  MAP      each map's own test: how often PERM reshuffles of the members keep at least as large a share of cells
           (Freedman and Lane: the residuals from the intercept and controls alone are reshuffled, the same way in
           every cell, so the cells' correlation is kept), and those p held at the false discovery rate over the run's
           maps (alone and controlled apart). Only a map that passes is shaded.

-> one figure per lead (each belt, alone and controlled) and downstream.json (per lead and belt: where it is, the
members, the share of cells kept, the map's p and whether it passes, the largest kept response; alone and
controlled).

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
TOP = 2  # belts followed per lead
BELT_SHARE = 0.2
GROW = 3  # degrees
CONTROL = 3  # principal components of the height at the time
PERM = 499  # reshuffles in a map's own test
BELT_LAT = (20.0, 75.0)
UPSTREAM, DOWNSTREAM = 30.0, 150.0  # degrees of longitude west and east of a belt in its window
CELL_KM2 = (W.METRE / 1e3) ** 2  # a 1 degree cell at the equator
BELT_COL = "#0b6e4f"  # green: the outflow maps' red would sit on the red shading
RESP_LEV = np.array([-40, -30, -20, -15, -10, -5, 5, 10, 15, 20, 30, 40])  # m per standard deviation


def east_of(lon, centre):
    """Degrees east of `centre`, -180 to 180."""
    return (np.asarray(lon) - centre + 180.0) % 360.0 - 180.0


def window_cols(lon, belt_lon):
    """The columns of `lon` in a belt's window (UPSTREAM west to DOWNSTREAM east of belt_lon), west to east."""
    centre = belt_lon + (DOWNSTREAM - UPSTREAM) / 2.0
    d = east_of(lon, centre)
    idx = np.flatnonzero(np.abs(d) <= (DOWNSTREAM + UPSTREAM) / 2.0)
    return idx[np.argsort(d[idx])]


def belts(share, shown, top=TOP):
    """The outflow map at one lead (E.LAT x E.LON) -> up to `top` belts, strongest first: {belt, grown (masks on
    E.LAT x E.LON: the region and the region widened by GROW degrees), lat, lon (its share-weighted centre)}."""
    from scipy import ndimage

    lat = E.LAT[:, None]
    m = shown & (share >= BELT_SHARE) & (lat >= BELT_LAT[0]) & (lat <= BELT_LAT[1])
    lab = ndimage.label(m)[0]
    for a, b in zip(lab[:, 0], lab[:, -1]):  # one region across the date line
        if a and b and a != b:
            lab[lab == b] = a
    ids = np.unique(lab[lab > 0])
    if not ids.size:
        return []
    w = share * np.cos(np.deg2rad(lat))
    strength = ndimage.sum(w, lab, index=ids)
    out = []
    for label in ids[np.argsort(strength)[::-1][:top]]:
        belt = lab == label
        ww = np.where(belt, w, 0.0)
        rad = np.deg2rad(E.LON)
        lon = float(np.rad2deg(np.arctan2((ww * np.sin(rad)).sum(), (ww * np.cos(rad)).sum())))
        shift = E.LON.size // 2 - int(np.argmin(np.abs(east_of(E.LON, lon))))  # the belt to the middle, widened, back
        grown = np.roll(ndimage.binary_dilation(np.roll(belt, shift, axis=1), iterations=GROW), -shift, axis=1)
        out.append(dict(belt=belt, grown=grown, lat=float((ww * lat).sum() / ww.sum()), lon=lon))
    return out


def design(x, controls=None):
    """The regression's columns: an intercept, x in standard deviations, the controls (member, c) if any."""
    xs = (x - x.mean()) / x.std(ddof=1)
    return np.column_stack([np.ones_like(xs), xs] + ([] if controls is None else list(np.atleast_2d(controls.T))))


def _fit(X):
    """The design's fixed parts: x's row of the least-squares solution, the residual maker, x's variance factor and
    the residual degrees of freedom."""
    inv = np.linalg.inv(X.T @ X)
    return (inv @ X.T)[1], np.eye(len(X)) - X @ inv @ X.T, inv[1, 1], len(X) - X.shape[1]


def _test(y, row, resid, v, dof):
    """-> (x's slope, its two-sided p) per cell of y (member, cell)."""
    from scipy.stats import t as student

    b = row @ y
    se = np.sqrt(((resid @ y) ** 2).sum(axis=0) / dof * v)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 2.0 * student.sf(np.abs(b / se), dof)
    return b, np.where(se > 0, p, np.nan)


def regress(y, x, controls=None):
    """y (member, cell) on x (member) with optional controls (member, c) and an intercept -> (the slope per standard
    deviation of x, its two-sided p) per cell."""
    return _test(y, *_fit(design(x, controls)))


def kept_share(p):
    """The share of cells kept at the false discovery rate."""
    return float(W.fdr(p, np.isfinite(p)).mean())


def map_p(y, x, controls=None, perm=PERM, rng=None):
    """The map's own test (see the module's notes) -> (the share of cells kept, its p; 1 when none is kept)."""
    X = design(x, controls)
    fit = _fit(X)
    share = kept_share(_test(y, *fit)[1])
    if share == 0.0:
        return share, 1.0
    rng = np.random.default_rng(0) if rng is None else rng
    reduced = np.delete(X, 1, axis=1)
    fitted = reduced @ np.linalg.lstsq(reduced, y, rcond=None)[0]
    left = y - fitted
    hits = sum(kept_share(_test(fitted + left[rng.permutation(len(y))], *fit)[1]) >= share for _ in range(perm))
    return share, (1 + hits) / (1 + perm)


def leading_pcs(z, k=CONTROL):
    """z (member, Z_LAT, cols) -> the scores (member, k) of the k leading principal components of the members' height
    about their mean, each cell weighted by the square root of the cosine of its latitude."""
    a = (z - z.mean(axis=0)) * np.sqrt(np.cos(np.deg2rad(W.Z_LAT)))[None, :, None]
    u, s, _ = np.linalg.svd(a.reshape(a.shape[0], -1), full_matrices=False)
    return u[:, :k] * s[:k]


def downstream(run, pr):
    """Per lead with a lead LAG_H later and per belt -> the belt and both regressions (see the module's notes)."""
    k_out, steps, z = W.STAGE.index("outflow"), list(run["steps"]), run["z500"]
    rng = np.random.default_rng(0)
    area = CELL_KM2 * np.repeat(np.cos(np.deg2rad(E.LAT))[:, None], E.LON.size, axis=1)  # km2 a cell
    out = []
    for i, step in enumerate(steps):
        if step + LAG_H not in steps:
            continue
        j = steps.index(step + LAG_H)
        ok = run["have"][i, k_out] & np.isfinite(z[i]).all(axis=(1, 2)) & np.isfinite(z[j]).all(axis=(1, 2))
        for rank, b in enumerate(belts(pr["share"][i, k_out], pr["shown"][i, k_out]), 1):
            x = (run["foot"][i, k_out][:, b["grown"]] * area[b["grown"]]).sum(axis=1)[ok]
            cols = window_cols(W.Z_LON, b["lon"])
            now, later = z[i][ok][:, :, cols], z[j][ok][:, :, cols]
            row = dict(
                lead=i,
                step=int(step),
                rank=rank,
                belt=b["belt"],
                belt_lat=b["lat"],
                belt_lon=b["lon"],
                members=int(ok.sum()),
                area_mean_km2=float(x.mean()),
                area_sd_km2=float(x.std(ddof=1)),
                cols=cols,
                later_mean=later.mean(axis=0),
            )
            out.append(row)
            if row["area_sd_km2"] == 0.0:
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
                    map_p=round(map_p(y, x, controls, rng=rng)[1], 4),
                    largest_m=round(float(slope[at]), 1) if kept.any() else None,
                    largest_at=[float(W.Z_LAT[at[0]]), float(W.Z_LON[cols][at[1]])] if kept.any() else None,
                )
    for key in ("alone", "controlled"):  # the maps' own tests at the false discovery rate over the run
        got = [r[key] for r in out if key in r]
        if got:
            ok = W.fdr(np.array([g["map_p"] for g in got]), np.ones(len(got), bool))
            for g, keep in zip(got, ok):
                g["map_kept"] = bool(keep)
    return out


def where(lat, lon):
    """'41N 168E', '47N 176W'."""
    lon = east_of(lon, 0.0)
    return f"{abs(lat):.0f}{'N' if lat >= 0 else 'S'} {abs(lon):.0f}{'E' if lon >= 0 else 'W'}"


def figure(pr, rows, i, path, dpi=80):
    """Lead i: each belt's response, alone and controlled, over the members' mean height LAG_H later."""
    import cartopy.crs as ccrs
    from matplotlib.colors import BoundaryNorm

    plt = W.mpl()
    mine = [r for r in rows if r["lead"] == i]
    half = (DOWNSTREAM + UPSTREAM) / 2.0
    map_w, left, gap_x, right, top, gap, bot = 6.4, 0.5, 0.35, 0.9, 1.05, 0.55, 0.3
    mh = map_w * (W.MAP_LAT[1] - W.MAP_LAT[0]) / (2.0 * half)
    Wd, H = left + 2 * map_w + gap_x + right, top + max(1, len(mine)) * (mh + gap) - gap + bot
    fig = plt.figure(figsize=(Wd, H))
    cmap = plt.get_cmap("RdBu_r", RESP_LEV.size + 1)
    norm = BoundaryNorm(np.concatenate([[-1e3], RESP_LEV, [1e3]]), cmap.N)
    data = dict(transform=ccrs.PlateCarree())
    cf = None
    for r_i, r in enumerate(mine):
        centre = r["belt_lon"] + (DOWNSTREAM - UPSTREAM) / 2.0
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
                "no spread in the outflow"
                if res is None
                else f"{100 * res['share_kept']:.0f} % of cells, map p {res['map_p']:.3f}"
                if res["map_kept"]
                else "nothing kept"
                if not res["share_kept"]
                else f"map not kept (p {res['map_p']:.2f})"
            )
            ax = W.nh_map(fig, rect, f"Belt at {where(r['belt_lat'], r['belt_lon'])} · {what} · {note}", centre, half)
            lon = centre + east_of(W.Z_LON[r["cols"]], centre)  # continuous across the date line
            ax.contour(
                lon, W.Z_LAT, r["later_mean"], levels=np.arange(4800, 6000, 60), colors="#777", linewidths=0.6, **data
            )
            belt, blon = W.cyclic(r["belt"].astype(float))
            ax.contour(blon, E.LAT, belt, levels=[0.5], colors=BELT_COL, linewidths=1.6, zorder=6, **data)
            if res is not None and res["map_kept"]:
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
        "Shading: change of each member's 500 hPa height with its outflow area in and around the green region (one of "
        f"the {TOP} strongest belt outflows), regressed across the members; kept at a {100 * W.FDR:g} % false discovery "
        f"rate on maps that pass their own test ({PERM} reshuffles). Grey: the members' mean height then, every 60 m."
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
    keep = ("lead", "step", "rank", "members", "belt_lat", "belt_lon", "area_mean_km2", "area_sd_km2")
    doc = dict(
        init=f"{pr['init']:%Y-%m-%dT%HZ}",
        lag_h=LAG_H,
        control=CONTROL,
        fdr=W.FDR,
        rows=[
            {k: (round(r[k], 1) if isinstance(r[k], float) else r[k]) for k in keep}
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
            f"  day {r['step'] / 24:g} belt {r['rank']} at {where(r['belt_lat'], r['belt_lon'])}: kept alone "
            f"{al.get('share_kept')} (map p {al.get('map_p')}{', passes' if al.get('map_kept') else ''}; largest "
            f"{al.get('largest_m')} m), controlled {co.get('share_kept')} (map p {co.get('map_p')}"
            f"{', passes' if co.get('map_kept') else ''}; largest {co.get('largest_m')} m)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
