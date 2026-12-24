#!/usr/bin/env python3
"""Every member's 10 hPa height on one sheet a day: a polar stamp per member, the members' mean first.

Shaded, each member's height anomaly from the ERA5 1991-2020 normal of the day, less its own mean over the sheet's
latitudes (strat_maps.demean_height: the whole surface rises and falls with the QBO, the trend and a model's drift, and
that is not the vortex). Black, the height itself every STEP m. A stamp's ring and name take the colour of the member's
vortex shape that day where the caller has one (vortex_shape.py: split, displaced).

One Axes holds the sheet: the stamps are drawn in a polar stereographic plane of their own making, each offset to its
place, so a sheet of fifty maps costs fifty filled contours and no map projection.

    frames = sheets("z10m_aifs", "AIFS-ENS", init, hours, z, anomaly, lat, lon, credit, out_dir, names, states)

Days 1-15 are drawn by polarcap.py from the fields it holds. Days 1-35, the extended runs, are drawn here:

    python member_sheets.py --model gefs --date 20261217 --npz WORK/gefs2_20261217.npz --out-dir assets/gefs/anim
    python member_sheets.py --model geps --date 20261217 --out-dir assets/geps/anim
    python member_sheets.py --model aifssubs --date 20261221 --npz aifssubs_z10_20261221.npz --out-dir assets/aifssubs/anim

GEFS from the daily means gefs_live.py keeps of each member (n_zg10), GEPS from the 00 UTC fields of the files the
vortex loops, the dripping paint and the maps already hold (strat_maps.fetch), AIFS-SUBS from the packed 00 UTC states of its run
(q, offset, members); -> z10m35_<model>/ and its manifest. Raw model
output: no drift with lead is removed.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = np.arange(-1000, 1001, 100)  # m
STEP = 480.0  # m: the height contours
HEAD, FOOT = 0.82, 0.74  # inches: the title lines; the colour bar and the credit
PITCH_X, PITCH_Y = 2.14, 2.42  # a stamp has radius 1; its name sits in the gap above
WIDTH = 13.0  # inches
INK, MUTED = "#1f1f1f", "#6f6b64"
TAG = {"displaced": "displaced", "split": "split", "none": "no vortex"}  # the vortex shapes a stamp is marked for


def columns(n: int) -> int:
    """How many stamps across for n of them: a sheet wider than it is tall, to fit a screen."""
    return 11 if n > 40 else min(max(n, 1), 8)


MERIDIAN = -100.0  # the meridian at the foot of a sheet's maps: North America upright, as in assets/member_view.js


def plane(lat: np.ndarray, lon: np.ndarray, south: float, foot: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Polar stereographic x, y of (lat, lon) in degrees, the circle of latitude `south` at radius 1, the meridian
    `foot` downwards."""
    r = np.tan(np.deg2rad(90.0 - lat) / 2.0) / np.tan(np.deg2rad(90.0 - south) / 2.0)
    a = np.deg2rad(lon - foot)
    return r * np.sin(a), -r * np.cos(a)


@cache
def coast(south: float, foot: float = 0.0) -> tuple:
    """The 110 m coastline north of `south` as line segments in the stamp's plane."""
    import cartopy.feature as cfeature

    segs = []
    for g in cfeature.COASTLINE.with_scale("110m").geometries():
        for line in getattr(g, "geoms", [g]):
            xy = np.asarray(line.coords)
            keep = xy[:, 1] >= south
            runs = np.split(np.arange(len(xy)), np.flatnonzero(np.diff(keep.astype(int))) + 1)
            segs.extend(
                np.column_stack(plane(xy[r, 1], xy[r, 0], south, foot)) for r in runs if keep[r[0]] and len(r) > 1
            )
    return tuple(segs)


def cells(n: int) -> dict:
    """Where the stamps of a sheet of n sit, in fractions of its picture: columns, the first cell's left and top edge,
    and a cell's width and height."""
    cols = columns(n)
    scale = WIDTH * 0.97 / (cols * PITCH_X)
    H = HEAD + FOOT + -(-n // cols) * PITCH_Y * scale
    return {"cols": cols, "x": 0.015, "y": HEAD / H, "w": 0.97 / cols, "h": PITCH_Y * scale / H}


def demean(a: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """a (..., lat, lon) less its own area mean."""
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(a.shape[-1])
    return a - ((a * w).sum((-2, -1)) / w.sum())[..., None, None]


def _stamps(ax, stamps, lat, lon, cols: int):
    """The members' maps on ax, `cols` a row from the top left; the filled contours, for a colour bar."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle

    south = float(lat[0])
    lonc = np.append(lon, lon[0] + 360.0)
    X, Y = plane(*np.meshgrid(lat, lonc, indexing="ij"), south, MERIDIAN)
    shore = coast(south, MERIDIAN)
    cf = None
    for i, (name, z, a, colour) in enumerate(stamps):
        cx, cy = (i % cols + 0.5) * PITCH_X, -(i // cols) * PITCH_Y - PITCH_Y + 1.06
        ring = Circle((cx, cy), 1.0, transform=ax.transData, fc="none", ec=colour or "#8a8a8a",
                      lw=2.0 if colour else 0.7, zorder=6)  # fmt: skip
        ax.add_patch(ring)
        for field, draw in ((a, "fill"), (z, "line")):
            f = field.astype(np.float64)
            f[-1] = f[-1].mean()  # the pole is one point
            f = np.concatenate([f, f[:, :1]], axis=1)
            if draw == "fill":
                cs = cf = ax.contourf(X + cx, Y + cy, f, levels=LEVELS, cmap="RdBu_r", extend="both", zorder=1)
            else:
                lv = np.arange(np.floor(np.nanmin(f) / STEP) * STEP, np.nanmax(f) + STEP, STEP)
                cs = ax.contour(X + cx, Y + cy, f, levels=lv, colors=INK, linewidths=0.45, zorder=3)
            cs.set_clip_path(ring)
        lc = LineCollection([np.add(s, (cx, cy)) for s in shore], colors="#3a3a3a", linewidths=0.3, zorder=4)
        lc.set_clip_path(ring)
        ax.add_collection(lc)
        ax.text(cx, cy + 1.07, name, ha="center", va="bottom", fontsize=8.5, color=colour or INK,
                fontweight="bold" if colour or i == 0 else "normal")  # fmt: skip
    return cf


def _sheet(title, sub, credit, stamps, lat, lon, out: Path) -> None:
    """One sheet: stamps = [(name, height, anomaly, colour or None), ...] on (lat, lon), lat rising to the pole."""
    import matplotlib

    matplotlib.use("Agg")
    import house
    import matplotlib.pyplot as plt

    house.apply()
    cols = columns(len(stamps))
    rows = -(-len(stamps) // cols)
    w, h = cols * PITCH_X, rows * PITCH_Y
    head, foot = HEAD, FOOT
    scale = WIDTH * 0.97 / w  # inches per unit of the plane
    H = head + foot + h * scale
    with house.scaled(house.FRAME_TYPE):
        fig = plt.figure(figsize=(WIDTH, H), dpi=130)
    ax = fig.add_axes([0.015, foot / H, 0.97, h * scale / H])
    ax.set_xlim(0, w)
    ax.set_ylim(-h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    cf = _stamps(ax, stamps, lat, lon, cols)
    fig.text(0.015, 1 - 0.14 / H, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.015, 1 - 0.50 / H, sub, fontsize=9.5, color="#333", va="top")
    cax = fig.add_axes([0.30, 0.40 / H, 0.40, 0.13 / H])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=LEVELS[::4])
    cb.ax.tick_params(labelsize=8)
    cax.text(1.07, 0.5, "m", transform=cax.transAxes, va="center", fontsize=8.5)
    fig.text(0.015, 0.06 / H, credit, fontsize=8, color=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white", pil_kwargs={"quality": 78, "method": 6})
    plt.close(fig)


def sheets(
    rid: str,
    label: str,
    init: pd.Timestamp,
    hours,
    z: np.ndarray,
    anomaly: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    credit: str,
    out_dir: Path,
    names: list[str],
    states: np.ndarray | None = None,
    note: str = "",
    daily: bool = False,
    lower: dict | None = None,
    indices: dict | None = None,
) -> list:
    """A sheet per lead of z and anomaly (member, lead, lat, lon; m; lat rising to the pole) into out_dir/rid/, the
    members named `names`; states (member, lead) are vortex_shape's. daily: the fields are means of the day ending at
    each lead, not the lead's own hour. The one-member view's files go beside the sheets (member_detail.py), with
    lower, the 100 and 500 hPa heights, the sea-level pressure and the 2 m temperature (MD.write's fields), and indices, the
    AO and NAO ({name: (member, lead)}), where there are any. -> the loop's
    frames, for its manifest."""
    import member_detail as MD
    import vortex_shape as VS

    d = out_dir / rid
    d.mkdir(parents=True, exist_ok=True)
    for old in (f for ext in ("webp", "bin", "json") for f in d.glob(f"*.{ext}")):
        old.unlink()
    a = demean(anomaly, lat)
    n = z.shape[0]
    tag = {i: (VS.STATE_COLOUR[k], TAG[k]) for i, k in enumerate(VS.STATES) if k in TAG}
    sub = f"Run {init:%Y-%m-%d %HZ} · {n} members and their mean · shaded: anomaly, m · black every {STEP / 10:.0f} dam"
    if states is not None:
        sub += " · ringed: " + ", ".join(lab for _, lab in tag.values())
    frames, times = [], []
    for k, hr in enumerate(hours):
        valid = init + pd.Timedelta(hours=int(hr))
        stamps = [("Mean", z[:, k].mean(0), a[:, k].mean(0), None)]
        for i in range(n):
            colour, what = tag.get(int(states[i, k]), (None, "")) if states is not None else (None, "")
            stamps.append((f"{names[i]} · {what}" if what else names[i], z[i, k], a[i, k], colour))
        day = int(hr) // 24
        if daily:
            valid -= pd.Timedelta(days=1)  # the day the mean covers
        when = f"{valid:%a %-d %b}" if daily else f"{valid:%a %-d %b %HZ}"
        _sheet(f"{label} · every member's 10 hPa height: {when} (day {day})", sub + note, credit,
               stamps, lat, lon, d / f"D{day:02d}.webp")  # fmt: skip
        frames.append({"file": f"D{day:02d}.webp", "date": f"{valid:%Y-%m-%d}", "label": f"Day {day} · {when}"})
        times.append(valid)
    shapes = [[tag.get(int(s), (None, None))[1] for s in row] for row in states] if states is not None else [None] * n
    fields = {10: (z, (z - anomaly).mean(0), lat, lon)} | (lower or {})
    MD.write(d, f"{init:%Y%m%d%H}", times, names, shapes, fields, cells(n + 1), coast(MD.south_of(fields)), indices)
    print(f"  {len(frames)} member sheets -> {d}", flush=True)
    return frames


# ------------------------------------------------------------------------------------------- the extended runs
GEPS_MEMBERS = 21
SURFACE = ("msl", "t2m")  # the one-member view's fields near the ground, with a normal for each hour
CREDIT = {
    "gefs": "NOAA GEFS (AWS Open Data)",
    "geps": "ECCC GEPS (MSC Datamart)",
    "aifssubs": "AIFS-SUBS v0.1 (ECMWF, CC BY 4.0), run for this site from ECMWF open data",
}
LABEL = {"gefs": "GEFS", "geps": "GEPS", "aifssubs": "AIFS-SUBS"}


def gefs_members(npz: Path):
    """-> (names, hours, z (member, day, lat, lon)) on the cells from the run file's daily means, or None."""
    import member_detail as MD
    import polarcap as PC

    with np.load(npz) as f:
        if "n_zg10" in f.files:
            z = f["n_zg10"]
        elif "q" in f.files:  # packed: metres above an offset
            z = f["q"] + float(f["offset"])
        else:
            return None
        z, ms = z[:, :, ::-1].astype(np.float64), [str(m) for m in f["members"]]  # rows 90..19.5 N
    if z.shape[2:] != (len(PC.CLAT), len(PC.CLON)):
        raise SystemExit(f"n_zg10 is not on the cells: {z.shape}")
    return MD.names_of(ms), [24 * d for d in range(1, z.shape[1] + 1)], z


def subs_drift(init: pd.Timestamp, table: Path) -> np.ndarray | None:
    """AIFS-SUBS's 2 m temperature drift for a start on init, (lead, CLAT, CLON), or None outside the hindcast's season
    (scripts/aifssubs/drift_test.py)."""
    import polarcap as PC

    sys.path.append(str(PC.REPO / "scripts" / "aifssubs"))
    from hindcast import drift_at

    with np.load(table) as f:
        d = drift_at(init, f, "t2m")
    return None if d is None else d[:, len(PC.CLAT) - 1 :: -1]  # its rows run from the pole


def lower(npz: Path, z500: Path | None, at: list, daily: bool, drift: np.ndarray | None = None) -> tuple[dict, dict]:
    """The one-member view's lower levels ({level: MD.write's fields}) of a run held on the 2.5 degree grid, and the
    members' AO and NAO ({name: (member, lead)}): GEFS from its run file (its indices are gefs_telecon.py's), AIFS-SUBS from its own
    files (q100, the height less 16000 m; qmsl, the sea-level pressure less 1000 hPa in tenths; qt2m, the 2 m temperature
    in tenths of a degree C; z500, its packed 500 hPa heights). drift: the model's own at 2 m (lead, CLAT, CLON), put into
    the normal, so that the anomaly is without it. `at` = the normals' times, the middle of the day where `daily`."""
    import polarcap as PC

    N = PC.Normals()
    north = PC.rows25()
    indices, raw = {}, {}
    with np.load(npz) as f:
        packed = "q100" in f.files
        if not packed:
            raw = {
                100: f["m_zg100"][:, :, north],
                500: f["m_zg500"][:, :, north],
                "msl": f["m_mslp"][:, :, north] / 100.0,
                "t2m": f["m_t2m"][:, :, north] - 273.15,
            }
        else:
            raw = {100: f["q100"] + 16000.0, "msl": 1000.0 + f["qmsl"][:, :, north] / 10.0}
            if "qt2m" in f.files:
                raw["t2m"] = f["qt2m"] / 10.0
    if z500 is not None:
        with np.load(z500) as f:
            raw[500] = f["offset"] + f["q"][:, :, north] / f["scale"]
    lat, lon = PC.grid25()
    out = {}
    for lev, x in raw.items():
        # these have a daily cycle: a GEFS day is the mean of its 12 and 24 UTC fields, so its normal is too
        hours = (0, 12) if daily and lev in SURFACE else (0,)
        name = lev if lev in SURFACE else f"z{lev}"
        normal = [np.mean([N.at(name, t + pd.Timedelta(hours=h)) for h in hours], 0) for t in at]
        if lev == "t2m" and drift is not None:
            normal = normal + drift[: len(at)]
        normal = np.stack([PC.on25(x) for x in normal])
        out[lev] = (x[:, :, ::-1].astype(np.float64), normal[:, ::-1], lat[::-1], lon)
        if lev == "msl":
            out[lev] += (PC.on25(N.orog)[::-1] > PC.MAP_HIGH,)
        if packed and (sid := {"msl": "ao", 500: "nao"}.get(lev)):
            indices[sid] = PC.index25(sid, x - normal, pd.DatetimeIndex(at))
    return out, indices


def geps_members(date: str, level: int | str = 10):
    """-> (names, hours, z) on the cells from the 00 UTC height fields at `level` hPa (m), or the sea-level pressure
    ("msl", hPa) or 2 m temperature ("t2m", deg C), the leads every member has."""
    import polarcap as PC
    import strat_maps as sm

    hours, z = [], []
    var, lev, scale, base = {"msl": ("PRMSL", "msl", 0.01, 0.0), "t2m": ("TMP", "2m", 1.0, 273.15)}.get(
        level, ("HGT", level, 1.0, 0.0)
    )
    for L in range(0, 841, 24):
        f = sm.fetch(date, "00", var, lev, L)
        if f is None:
            continue
        try:
            m = sm.datamart.members(Path(f).read_bytes())
        except Exception as e:  # noqa: BLE001  a broken file: the lead is left out, as a missing one
            print(f"    unreadable {Path(f).name}: {str(e)[:60]}", flush=True)
            continue
        if m.sizes["number"] != GEPS_MEMBERS:
            continue
        v = np.roll(
            m.values.astype(np.float64), 1, axis=0
        )  # the file's order is the perturbed members, then the control
        z.append(scale * PC.coarse(v, m.latitude.values, m.longitude.values) - base)
        hours.append(L)
    if not hours:
        return None
    return ["Control", *(str(i) for i in range(1, GEPS_MEMBERS))], hours, np.stack(z, axis=1)


def card(z, anomaly, lat, lon, out: Path) -> None:
    """The homepage card's picture: nine members' maps on one day, without words."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(4.8, 4.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 3 * PITCH_X)
    ax.set_ylim(-3 * PITCH_Y, 0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    _stamps(ax, [("", z[m], anomaly[m], None) for m in range(1, 10)], lat, lon, 3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor="white", pil_kwargs={"quality": 82, "method": 6})
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(LABEL), required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--npz", help="GEFS: the run file gefs_live.py --stage fetch wrote; AIFS-SUBS: its packed heights")
    ap.add_argument(
        "--low", help="AIFS-SUBS: the members' 100 hPa heights and sea-level pressure, for the one-member view"
    )
    ap.add_argument("--drift", help="AIFS-SUBS: the table of its 2 m temperature's drift, taken off that map")
    ap.add_argument("--z500", help="AIFS-SUBS: the members' packed 500 hPa heights, for the one-member view")
    ap.add_argument("--out-dir", required=True, help="the model's loop folder (assets/<model>/anim)")
    ap.add_argument("--card", type=Path, help="also draw the homepage card's picture, to this file")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import polarcap as PC
    import vortex_shape as VS

    init = pd.Timestamp(f"{a.date[:4]}-{a.date[4:6]}-{a.date[6:8]}")
    daily = a.model == "gefs"
    got = geps_members(a.date) if a.model == "geps" else gefs_members(Path(a.npz))
    if got is None:
        print(f"::warning::{LABEL[a.model]}: no member fields at 10 hPa for {a.date}: no member sheets", flush=True)
        return 0
    names, hours, z = got
    N = PC.Normals()
    # the normal at the lead's hour, or at the middle of the day a daily mean covers
    at = [init + pd.Timedelta(hours=h - (12 if daily else 0)) for h in hours]
    anomaly = z - np.stack([N.at("z10", t) for t in at])[None]
    low, indices = {}, {}
    try:  # the sheets stand whatever becomes of the lower levels
        if a.model == "geps":
            for lev in (100, 500, *SURFACE):
                _, h, x = geps_members(a.date, lev) or (None, [], None)
                if h == hours:
                    normal = np.stack([N.at(lev if lev in SURFACE else f"z{lev}", t) for t in at])
                    low[lev] = (x, normal, PC.CLAT, PC.CLON, *([N.orog > PC.MAP_HIGH] if lev == "msl" else []))
                else:
                    print(f"::warning::GEPS: no {lev} map in the one-member view, leads missing", flush=True)
        elif a.model == "gefs" or a.low:
            drift = subs_drift(init, Path(a.drift)) if a.drift else None
            low, indices = lower(Path(a.low or a.npz), Path(a.z500) if a.z500 else None, at, daily, drift)
    except Exception as e:  # noqa: BLE001
        print(f"::warning::{LABEL[a.model]}: lower levels missing from the one-member view ({e!r})", flush=True)
    rid = f"z10m35_{a.model}"
    out = Path(a.out_dir)
    state = VS.shape(z, PC.CLAT, PC.CLON)["state"]
    frames = sheets(rid, LABEL[a.model], init, hours, z, anomaly, PC.CLAT, PC.CLON, CREDIT[a.model], out, names,
                    state, " · daily means" if daily else "", daily, low, indices)  # fmt: skip
    if a.card:
        k = min(20, len(hours) - 1)  # three weeks in, where the members have parted
        card(z[:, k], anomaly[:, k], PC.CLAT, PC.CLON, a.card)
    if set(np.diff(hours)) == {24}:  # a column a day: the members' vortex shape over the whole run
        VS.members(a.model, init, {"state": state}, None, CREDIT[a.model], out.parent / f"{a.model}_vshape.webp",
                   label=LABEL[a.model], day0=hours[0] // 24)  # fmt: skip
    man = {"ver": f"{init:%Y%m%d%H}", "days": len(frames), "selectorLabel": "Model", "default": rid,
           "regions": {rid: {"label": f"Every member's 10 hPa height, {LABEL[a.model]}", "n_frames": len(frames),
                             "frames": [dict(f, idx=i) for i, f in enumerate(frames)]}}}  # fmt: skip
    (out / f"{rid}_manifest.json").write_text(json.dumps(man))
    return 0


if __name__ == "__main__":
    sys.exit(main())
