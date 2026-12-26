#!/usr/bin/env python3
"""cloud-albedo.html, the months NASA's EBAF record has not reached: preliminary maps and global means from CERES
FLASHFlux.

    python flashflux.py fetch --ref REFDIR [--since 202401]   # adds the days not yet in REFDIR/flash_monthly.npz
    python flashflux.py score --ref REFDIR                    # how well adjusted FLASHFlux months match EBAF
    python flashflux.py maps --ref REFDIR                     # the preliminary maps, and the global charts carried on

FLASHFlux (FLASH_TISA_NOAA20) is a daily 1-degree file, about four days behind. It is a quick-look product and sits at
a different level from EBAF, so each preliminary month is adjusted at each place by the mean difference between the two
over the months both hold (within WINDOW calendar months of the one wanted), and gives way to EBAF once that arrives.
The global charts take its global means, each adjusted by the same calendar month's mean difference.

REFDIR holds the assets of the release radiation-ref-v1: ebaf_ref.npz (ceres_ebaf.py) and flash_monthly.npz, the sums
and counts of each month's days with the production number of every day, so a day NASA replaces is noticed and its month
read again. Maps go to assets/radiation/anim/fast (published to the frames branch).
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import ceres_ebaf as C
import numpy as np

SHORT_NAME = "FLASH_TISA_NOAA20"
MAPS = C.OUT / "anim" / "fast"
MANIFEST = C.OUT / "anim" / "flash_manifest.json"
FIRST = "202401"  # the first whole month of the archive
WINDOW = 1  # calendar months either side whose differences from EBAF make a month's adjustment
MIN_DAYS = 10  # days before a month under way is drawn
MAX_GAPS = 3  # days a finished month may lack
CLOUD = [
    f"/Clouds/{a}/cld_frac_{b}"
    for a, b in (
        ("Low_Clouds", "low"),
        ("Low_Mid_Clouds", "lowmid"),
        ("Up_Mid_Clouds", "upmid"),
        ("High_Clouds", "high"),
    )
]
QUANTITIES = ("sw", "solar", "lw", "cloud")


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def read_day(path: Path) -> np.ndarray:
    """A day's reflected sunlight, incoming sunlight, outgoing infrared and cloud cover on EBAF's grid (south to north, from 0 E)."""
    import netCDF4

    with netCDF4.Dataset(path) as d:

        def get(k):
            return np.ma.filled(d[k][:].astype("f4"), np.nan)

        layers = np.stack([get(k) for k in CLOUD])  # as seen from above, so they add up
        cloud = np.where(np.isfinite(layers).any(0), np.nansum(layers, 0), np.nan)
        x = np.stack(
            [
                get("/Fluxes/TOA/All_Sky/toa_sw_all"),
                get("/Fluxes/TOA/All_Sky/insol_all"),
                get("/Fluxes/TOA/All_Sky/toa_lw_all"),
                cloud,
            ]
        )
        return x[:, np.argsort(d["lat"][:])][:, :, np.argsort(np.asarray(d["lon"][:]) % 360)]


def posted(since: str) -> dict:
    """{YYYYMMDD: (production number, granule)} of every day posted since a month; the highest number wins."""
    import earthaccess

    start = f"{since[:4]}-{since[4:]}-01"
    best = {}
    for g in earthaccess.search_data(short_name=SHORT_NAME, temporal=(start, dt.date.today().isoformat()), count=-1):
        m = re.search(r"_(\d{6})\.(\d{8})\.nc$", g["umm"]["GranuleUR"])
        if m and m[2][:6] >= since and (m[2] not in best or m[1] > best[m[2]][0]):
            best[m[2]] = (m[1], g)
    return best


def fetch(ref: Path, since: str) -> int:
    import earthaccess

    path = ref / "flash_monthly.npz"
    have = load(path)
    if list(have.get("quantities", [])) != list(QUANTITIES):
        have = {"quantities": np.array(QUANTITIES)}  # an archive of other quantities starts again
    days = json.loads(str(have["days"])) if "days" in have else {}
    best = posted(since)
    wanted = {}
    for day, (number, _) in best.items():
        if days.get(day) != number:
            wanted.setdefault(day[:6], []).append(day)
    if not wanted:
        return 0
    earthaccess.login(strategy="environment" if os.environ.get("EARTHDATA_USERNAME") else "netrc")
    session = earthaccess.get_requests_https_session()
    new = 0
    for month, fresh in sorted(wanted.items()):
        todo = fresh
        if any(d in days for d in todo):  # a day was replaced: the month starts again
            for d in [d for d in days if d[:6] == month]:
                del days[d]
            have.pop(f"{month}_sum", None)
            todo = [d for d in best if d[:6] == month]
        total = have.get(f"{month}_sum", np.zeros((len(QUANTITIES), 180, 360), "f4"))
        count = (
            have.get(f"{month}_n", np.zeros((len(QUANTITIES), 180, 360), "u1"))
            if f"{month}_sum" in have
            else np.zeros((len(QUANTITIES), 180, 360), "u1")
        )

        def one(day, folder):
            url = next(u for u in best[day][1].data_links() if u.endswith(".nc"))
            for attempt in range(3):
                try:
                    r = session.get(url, timeout=90)
                    r.raise_for_status()
                    f = Path(folder) / f"{day}.nc"
                    f.write_bytes(r.content)
                    return f
                except OSError:
                    if attempt == 2:
                        print(f"::warning::FLASHFlux {day} did not download", flush=True)
            return None

        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(6) as pool:
            for day, f in zip(todo, pool.map(lambda d: one(d, folder), todo)):
                if f is None:
                    continue
                x = read_day(f)
                f.unlink()
                ok = np.isfinite(x)
                total = total + np.where(ok, x, 0)
                count = count + ok.astype("u1")
                days[day] = best[day][0]
                new += 1
        have[f"{month}_sum"], have[f"{month}_n"] = total.astype("f4"), count
        have["days"] = np.array(json.dumps(days))
        np.savez_compressed(path, **have)
        print(f"{month}: {sum(d[:6] == month for d in days)} days", flush=True)
    return new


def bridge(x: np.ndarray) -> np.ndarray:
    """Gaps one cell wide filled from the cells either side (FLASHFlux has no fluxes along the date line)."""
    for axis in (1, 0):
        before, after = np.roll(x, 1, axis), np.roll(x, -1, axis)
        x = np.where(np.isfinite(x), x, (before + after) / 2)  # stays empty where either side is
    return x


class Record:
    """Both records by month: EBAF's from January 2024 and its normals, and FLASHFlux's monthly means."""

    def __init__(self, ref: Path):
        e, f = load(ref / "ebaf_ref.npz"), load(ref / "flash_monthly.npz")
        if not e or not f:
            raise SystemExit("ebaf_ref.npz and flash_monthly.npz are both needed")
        scale = float(e["scale"])
        self.months = [str(m) for m in e["months"]]
        self.ebaf = {m: {q: e[q][i] / scale for q in QUANTITIES} for i, m in enumerate(self.months)}
        self.normal = {q: e[f"normal_{q}"] for q in ("share", "cloud", "solar", "year")}
        self.time = e["time"]
        self.world = {k: e[k] for k in C.GLOBAL}
        self.days = json.loads(str(f["days"]))
        self.flash = {}
        for k in f:
            if k.endswith("_sum"):
                with np.errstate(invalid="ignore", divide="ignore"):
                    mean = f[k] / np.where(f[k[:-4] + "_n"] > 0, f[k[:-4] + "_n"], np.nan)
                self.flash[k[:-4]] = dict(zip(QUANTITIES, map(bridge, mean)))
        for x in (*self.ebaf.values(), *self.flash.values()):
            with np.errstate(invalid="ignore", divide="ignore"):
                x["share"] = np.where(x["solar"] > 5, 100 * x["sw"] / x["solar"], np.nan)

    def held(self, month: str) -> list:
        return sorted(d for d in self.days if d[:6] == month)

    def whole(self, month: str) -> bool:
        size = calendar.monthrange(int(month[:4]), int(month[4:]))[1]
        ended = max(self.days) >= f"{month}{size:02d}"
        return ended and len(self.held(month)) >= size - MAX_GAPS

    def adjusted(self, month: str, window: int = WINDOW, leave_out: str = "") -> dict:
        """A FLASHFlux month brought to EBAF's level at each place."""

        def near(m):
            apart = (int(m[4:]) - int(month[4:])) % 12
            return min(apart, 12 - apart) <= window

        pairs = [m for m in self.months if m != leave_out and near(m) and m in self.flash and self.whole(m)]
        if len(pairs) < 2:
            raise SystemExit(f"{month}: only {len(pairs)} month(s) hold both records")
        import warnings

        out = {}
        for q in (*QUANTITIES, "share"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # a cell with no sunlight in any of the pairs
                out[q] = self.flash[month][q] - np.nanmean([self.flash[m][q] - self.ebaf[m][q] for m in pairs], 0)
        return out

    def departure(self, x: dict, month: str) -> dict:
        i = int(month[4:]) - 1
        lit = self.normal["solar"][i] > C.SUN_MIN
        return {
            "cloud": x["cloud"] - self.normal["cloud"][i],
            "albedo": np.where(lit, x["share"] - self.normal["share"][i], np.nan),
        }

    def gap(self, month: str) -> np.ndarray:
        """FLASHFlux less EBAF in a month's four global means (C.GLOBAL)."""
        return world(self.flash[month]) - world(self.ebaf[month])

    def world_adjusted(self, month: str, leave_out: str = "") -> np.ndarray:
        """A FLASHFlux month's four global means at EBAF's level, from the same calendar month of other years."""
        pairs = [m for m in self.months if m != leave_out and m[4:] == month[4:] and m in self.flash and self.whole(m)]
        if not pairs:
            raise SystemExit(f"{month}: no other year holds both records")
        return world(self.flash[month]) - np.mean([self.gap(m) for m in pairs], 0)


def world(x: dict) -> np.ndarray:
    """The global means of a month's fields, in C.GLOBAL's order, over the cells with every quantity."""
    ok = np.all([np.isfinite(x[q]) for q in QUANTITIES], 0)
    w = np.cos(np.deg2rad(np.arange(-89.5, 90)))[:, None] * ok
    sw, solar, lw, cloud = (float((np.nan_to_num(x[q]) * w).sum() / w.sum()) for q in QUANTITIES)
    return np.array([sw, solar, solar - sw - lw, cloud])


def score(ref: Path) -> None:
    """Every month both records hold, adjusted without itself, against EBAF: departures over 60S-60N, area-weighted."""
    r = Record(ref)
    lat = np.arange(-89.5, 90)
    w = np.cos(np.deg2rad(lat))[:, None] * (np.abs(lat) < 60)[:, None] * np.ones(360)
    months = [m for m in r.months if m in r.flash and r.whole(m)]
    print(f"{len(months)} months, {months[0]} to {months[-1]}")
    got = np.array([r.world_adjusted(m, leave_out=m) for m in months])
    true = np.array([world(r.ebaf[m]) for m in months])
    for name, f in {
        "albedo": lambda v: 100 * v[:, 0] / v[:, 1],
        "absorbed sunlight": lambda v: v[:, 1] - v[:, 0],
        "energy imbalance": lambda v: v[:, 2],
        "cloud cover": lambda v: v[:, 3],
    }.items():
        e = f(got) - f(true)
        k = int(np.abs(e).argmax())
        print(f"global {name}: error sd {e.std(ddof=1):.3f}, worst {e[k]:+.3f} ({months[k]})")
    for q in ("cloud", "albedo"):
        for window in (0, 1, 2, 6):
            rows = []
            for m in months:
                try:
                    x = r.departure(r.adjusted(m, window, leave_out=m), m)[q]
                except SystemExit:
                    continue
                y = r.departure(r.ebaf[m], m)[q]
                k = np.where(np.isfinite(x) & np.isfinite(y), w, 0)
                x, y = np.nan_to_num(x), np.nan_to_num(y)
                a, b = x - np.average(x, weights=k), y - np.average(y, weights=k)
                ab, aa, bb, dd = (float(np.average(v, weights=k)) for v in (a * b, a * a, b * b, (x - y) ** 2))
                rows.append((ab / np.sqrt(aa * bb), np.sqrt(dd), np.sqrt(bb), float(np.average(x - y, weights=k))))
            if rows:
                t = np.array(rows)
                print(
                    f"{q:6s} window {window}: n={len(t)} pattern r {t[:, 0].mean():.3f} (lowest {t[:, 0].min():.3f}), rms error {t[:, 1].mean():.2f} against departures of {t[:, 2].mean():.2f}, mean error sd {t[:, 3].std(ddof=1):.2f}"
                )


def draw_world(r: Record, months: list) -> None:
    """The global charts carried on through the preliminary months."""
    import matplotlib
    import xarray as xr

    matplotlib.use("Agg")
    import house

    house.apply()
    ahead = np.array([r.world_adjusted(m) for m in months]).reshape(len(months), len(C.GLOBAL))
    time = np.concatenate(
        [r.time.astype("datetime64[ns]"), np.array([f"{m[:4]}-{m[4:]}-01" for m in months], "datetime64[ns]")]
    )
    g = xr.Dataset(
        {k: ("time", np.concatenate([r.world[k], ahead[:, i]])) for i, k in enumerate(C.GLOBAL)}, {"time": time}
    )
    print("12-month means:", {k: round(v, 2) for k, v in C.draw_charts(g, len(r.time)).items()})


def maps(ref: Path) -> None:
    r = Record(ref)
    wanted = [
        m
        for m in sorted(r.flash)
        if m > r.months[-1] and (r.whole(m) or (m == max(r.flash) and len(r.held(m)) >= MIN_DAYS))
    ]
    out = {"dir": MAPS.as_posix(), "months": wanted}
    jobs, filled, departures = [], dict(r.ebaf), {m: r.departure(x, m) for m, x in r.ebaf.items()}
    for m in wanted:
        filled[m] = r.adjusted(m)
        departures[m] = r.departure(filled[m], m)
        name = dt.date(int(m[:4]), int(m[4:]), 1).strftime("%B %Y")
        spans = {"m": (departures[m], name)}
        if r.whole(m):
            last = sorted(filled)[-12:]
            year = 100 * sum(filled[k]["sw"] for k in last) / sum(filled[k]["solar"] for k in last) - r.normal["year"]
            spans["y"] = (
                {"cloud": np.mean([departures[k]["cloud"] for k in last], 0), "albedo": year},
                f"12 months to {name}",
            )
        else:
            held = r.held(m)
            out["partial"], out["through"] = m, held[-1]
            spans["m"] = (departures[m], f"{int(held[0][6:])}\u2013{int(held[-1][6:])} {name}")
        for span, (field, when) in spans.items():
            for q in ("cloud", "albedo"):
                label = f"Percentage points from normal; {C.KEY[q]}"
                jobs.append(
                    (
                        str(MAPS / f"{q}_{span}_{m}.webp"),
                        f"{C.NAME[q]}, {when} (preliminary)",
                        label,
                        q,
                        C.LIMITS[f"{q}_{span}"],
                        field[q],
                    )
                )
    whole = [m for m in wanted if r.whole(m)]
    draw_world(r, whole)
    for old in MAPS.glob("*.webp"):
        old.unlink()
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        for f in pool.map(C.draw_map, jobs):
            print(f)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(out, separators=(",", ":")) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=("fetch", "score", "maps"))
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--since", default="", help="fetch: the first month to look at (default: the last three)")
    a = ap.parse_args()
    if a.task == "fetch":
        since = a.since or (dt.date.today().replace(day=1) - dt.timedelta(days=62)).strftime("%Y%m")
        print(f"new={fetch(a.ref, max(since, FIRST))}")
    elif a.task == "score":
        score(a.ref)
    else:
        maps(a.ref)


if __name__ == "__main__":
    main()
