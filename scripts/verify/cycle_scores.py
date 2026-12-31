#!/usr/bin/env python3
"""The 00, 06, 12 and 18Z runs of each model against each other, and what one run's change says of the next one's, for
verification.html, from the archive of cycles.py (release verify-cycles-v1) and ERA5: the single runs and the ensemble
means, a figure of each kind for either (GROUPS).

Cycles    the mean squared error of 500 hPa height over the Northern Hemisphere and of 2 m temperature over North
          America, of all four cycles at the same valid times (00 and 12Z of every day) and the same lead. A cycle
          reaches a given valid hour at leads 24 h apart, so its error at the lead asked for is interpolated through the
          four nearest (a cubic; on one curve for every cycle that makes differences below 0.1 %). Drawn as the RMSE
          against the four cycles' mean, with 95 % intervals from the daily differences, their autocorrelation taken in
          (Newey-West, 20 days). ``worth`` is a difference over the hourly growth of the error.
Changes   means over boxes of North America for one valid time in three runs 6 h apart (00, 06, 12Z or 12, 18, 00Z):
          how often the change over 12 h has the sign of the change over its first 6 h (all pairs, and the quarter with
          the largest first change), and the share of that first change still there after 12 h (least squares through
          zero), with 95 % intervals from a bootstrap of 10-day blocks. ``lean`` is the largest mean change from any
          cycle to the next.

    python scripts/verify/cycle_scores.py --out assets/verification
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from latlon import G15

RELEASE = "https://github.com/scorvec/scorvec.github.io/releases/download/verify-cycles-v1"
FIRST = "2024-03"
GROUPS = {  # the names the figures give, and the archive's
    "single": {"GFS": "gfs", "IFS control": "ifs", "AIFS": "aifs"},
    "ens": {"GEFS mean": "gefs", "IFS-ENS mean": "ifsens", "AIFS-ENS mean": "aifsens"},
}
MODELS = {name: key for group in GROUPS.values() for name, key in group.items()}
COLOUR = {"gfs": "gfs", "ifs": "ifs", "aifs": "aifs", "gefs": "gefs", "ifsens": "ifs", "aifsens": "aifs"}
CYCLES = (0, 6, 12, 18)
CYCLE_COLOUR = {0: "#14365c", 12: "#4a90c4", 6: "#e08a1e", 18: "#b03a2e"}
LEADS = np.arange(6, 241, 6)
LONGEST = {
    ("ifs", 6): 144,
    ("ifs", 18): 144,
    ("ifsens", 0): 156,
    ("ifsens", 6): 144,
    ("ifsens", 12): 156,
    ("ifsens", 18): 144,
}
MISSING = np.iinfo(np.int16).min
NH = G15.lat >= 0
NA_ROWS, NA_COLS = (G15.lat >= 15) & (G15.lat <= 75), (G15.lon >= 190) & (G15.lon <= 310)
BOXES = {  # south, north, west, east
    "na": ("North America", (30, 60, 235, 300)),
    "east": ("the eastern US", (30, 45, 270, 290)),
    "central": ("the central US", (33, 49, 255, 270)),
    "west": ("the western US", (32, 49, 236, 250)),
    "canada": ("southern and central Canada", (50, 65, 235, 285)),
}
DAYS = tuple(range(2, 10))
SCORES = {"z500": "500 hPa height, Northern Hemisphere", "t2m": "2 m temperature, North America"}
ENOUGH = 200  # days or pairs before a lead is drawn
LAGS, BLOCK, DRAWS = 20, 10, 1000


def read(name: str, folder: Path | None) -> dict | None:
    """A file of the archive, None where it has none."""
    if folder:
        return dict(np.load(folder / name)) if (folder / name).exists() else None
    for wait in (5, 20, 60, 0):
        try:
            with urllib.request.urlopen(f"{RELEASE}/{name}", timeout=300) as r:
                return dict(np.load(io.BytesIO(r.read())))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            error = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            error = e
        time.sleep(wait)
    raise RuntimeError(f"{name}: {error}") from error


def weights(lat: np.ndarray, lon: np.ndarray, box: tuple) -> np.ndarray:
    south, north, west, east = box
    w = (((lat >= south) & (lat <= north))[:, None] & (lon >= west) & (lon <= east)) * np.cos(np.radians(lat))[:, None]
    return (w / w.sum()).ravel().astype(np.float32)


def flat(x: np.ndarray, per: float = 1.0) -> np.ndarray:
    y = x.reshape(*x.shape[:-2], -1).astype(np.float32) / per
    y[x.reshape(y.shape) == MISSING] = np.nan
    return y


def hours(stamps: np.ndarray) -> pd.DatetimeIndex:
    return pd.to_datetime(stamps.tolist(), format="%Y%m%d%H")


def month(job: tuple[str, Path | None]) -> dict:
    """Every run of a month: its squared errors (z500, t2m) and its box means of both, by lead."""
    name, folder = job
    after = (pd.Period(f"{name[:4]}-{name[4:]}") + 1).strftime("%Y%m")
    truth = [t for t in (read(f"era5_{m}.npz", folder) for m in (name, after)) if t]
    if not truth:
        return {}
    at = pd.Series(range(sum(len(t["valid"]) for t in truth)), hours(np.concatenate([t["valid"] for t in truth])))
    era = {"z": flat(np.concatenate([t["z"] for t in truth])), "t": flat(np.concatenate([t["t"] for t in truth]), 10)}
    zgrid, tgrid = (G15.lat[NH], G15.lon), (G15.lat[NA_ROWS], G15.lon[NA_COLS])
    boxes = {v: np.stack([weights(*g, b) for _, b in BOXES.values()], 1) for v, g in (("z", zgrid), ("t", tgrid))}
    area = {"z": weights(*zgrid, (20, 80, 0, 360)), "t": boxes["t"][:, 0]}
    out = {}
    for key in MODELS.values():
        if not (f := read(f"cyc-{key}_{name}.npz", folder)):
            continue
        init = hours(f["init"])
        x = {"z": flat(f["z"]), "t": flat(f["t"], 10)}
        mse = np.full((len(init), LEADS.size, 2), np.nan, np.float32)
        for k, lead in enumerate(LEADS):
            j = at.reindex(init + pd.Timedelta(hours=int(lead))).to_numpy()
            ok = np.isfinite(j)
            for n, v in enumerate("zt"):
                mse[ok, k, n] = (x[v][ok, k] - era[v][j[ok].astype(int)]) ** 2 @ area[v]
        out[key] = (init, mse, np.stack([x[v] @ boxes[v] for v in "zt"], -1))
    return out


class Runs:
    """A model's runs by start and lead."""

    def __init__(self, key: str, parts: list) -> None:
        self.key = key
        self.init = parts[0][0].append([p[0] for p in parts[1:]])
        self.mse, self.box = (np.concatenate([p[k] for p in parts]) for k in (1, 2))
        self.at = pd.Series(range(len(self.init)), self.init)

    def take(self, x: np.ndarray, start: pd.DatetimeIndex, lead: int) -> np.ndarray:
        j = self.at.reindex(start).to_numpy()
        y = x[np.nan_to_num(j).astype(int), lead // 6 - 1].copy()
        y[~np.isfinite(j)] = np.nan
        return y


def nodes(lead: int, cycle: int, hour: int, longest: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The four leads nearest to `lead` at which a cycle reaches a valid hour, and their weights at `lead`."""
    has = LEADS[((hour - LEADS) % 24 == cycle) & (longest >= LEADS)]
    if lead in has:
        return np.array([lead]), np.ones(1)
    near = np.sort(has[np.argsort(abs(has - lead), kind="stable")[:4]])
    if not near.min() < lead < near.max():
        return None
    return near, np.array([np.prod([(lead - b) / (a - b) for b in near if b != a]) for a in near])


def daily(runs: Runs, v: int, lead: int) -> pd.DataFrame:
    """The mean squared error of each cycle at a lead, by valid day, on the days that have all of them."""
    valid = pd.date_range(runs.init[0].normalize(), runs.init[-1].normalize() + pd.Timedelta(days=10), freq="12h")
    out = pd.DataFrame(np.nan, valid, CYCLES)
    for cycle in CYCLES:
        for hour in (0, 12):
            if found := nodes(lead, cycle, hour, LONGEST.get((runs.key, cycle), 240)):
                at = valid[valid.hour == hour]
                out.loc[at, cycle] = sum(
                    w * runs.take(runs.mse[..., v], at - pd.Timedelta(hours=int(k)), int(k))
                    for k, w in zip(*found, strict=True)
                )
    out = out.dropna()
    days = out.groupby(out.index.normalize())
    return days.mean()[days.size() == 2]


def error_of_mean(d: np.ndarray) -> np.ndarray:
    """Newey-West standard errors of the columns' means."""
    d = d - d.mean(axis=0)
    n = len(d)
    var = (d**2).sum(axis=0) / n
    total = var + 2 * sum((1 - k / (LAGS + 1)) * (d[k:] * d[:-k]).sum(axis=0) / n for k in range(1, LAGS + 1))
    return np.sqrt(np.maximum(total, var) / n)


def cycles(runs: Runs, v: int) -> dict:
    """RMSE of each cycle against the mean of the four, in per cent, by day; what the off-hour cycles' deficit is worth."""
    out = {"days": [], "n": [], "rmse": [], "pct": [], "half": []}
    for day in DAYS:
        d = daily(runs, v, day * 24)
        if len(d) < ENOUGH:
            continue
        x = d.to_numpy(float)
        every = x.mean()
        out["days"].append(day)
        out["n"].append(len(x))
        out["rmse"].append(round(float(np.sqrt(every)), 3))
        out["pct"].append((100 * (np.sqrt(x.mean(axis=0) / every) - 1)).round(3).tolist())
        out["half"].append((1.96 * 50 * error_of_mean(x - x.mean(axis=1, keepdims=True)) / every).round(3).tolist())
    return out


def worth(table: dict) -> float | None:
    """The 06 and 18Z runs' extra error at day 5 in hours of lead."""
    if 5 not in table["days"] or 4 not in table["days"]:
        return None
    k = table["days"].index(5)
    p = np.array(table["pct"][k])
    growth = 100 * np.log(table["rmse"][k] / table["rmse"][k - 1]) / 24
    return round(float((p[[1, 3]].mean() - p[[0, 2]].mean()) / growth), 2)


def changes(runs: Runs, v: int, rng) -> dict:
    """What the first 6 h of a change say of the whole 12 h, over each box and day."""
    out = {b: {"days": [], "n": [], "same": [], "large": [], "kept": [], "typical": []} for b in BOXES}
    lean = 0.0
    for day in DAYS:
        lead = day * 24
        starts = runs.init[runs.init.hour.isin((0, 12))]
        a, b, c = (runs.take(runs.box[..., v], starts + pd.Timedelta(hours=k), lead - k) for k in (0, 6, 12))
        ok = np.isfinite(a + b + c).all(axis=1)
        if ok.sum() < ENOUGH:
            continue
        first, whole, when = (b - a)[ok], (c - a)[ok], starts[ok]
        for h in (0, 12):
            for step in (first, whole - first):
                lean = max(lean, abs(step[when.hour == h].mean(axis=0)).max())
        block = (when - when[0]).days // BLOCK
        m = block.max() + 1
        draw = rng.integers(0, m, (DRAWS, m))
        for k, box in enumerate(BOXES):
            f, w = first[:, k], whole[:, k]
            big = abs(f) >= np.quantile(abs(f), 0.75)
            same = (f * w > 0).astype(float)
            row = out[box]
            row["days"].append(day)
            row["n"].append(int(ok.sum()))
            row["typical"].append(round(float(f.std()), 3))
            for name, num, den, scale in (
                ("same", same, np.ones_like(f), 100),
                ("large", same * big, big.astype(float), 100),
                ("kept", f * w, f * f, 1),
            ):
                top, foot = (np.bincount(block, q, m) for q in (num, den))
                spread = np.percentile(top[draw].sum(axis=1) / foot[draw].sum(axis=1), (2.5, 97.5))
                row[name].append([round(float(scale * q), 3) for q in (num.sum() / den.sum(), *spread)])
    return {"boxes": out, "lean": round(float(lean), 3)}


def cycles_figure(table: dict, path: Path) -> None:
    import house

    house.apply()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(table), figsize=(12.5, 7.6), sharex=True, sharey="row", layout="constrained")
    for row, (v, title) in zip(axes, SCORES.items(), strict=True):
        for ax, name in zip(row, table, strict=True):
            t = table[name][v]
            days, pct, half = (np.array(t[k], float) for k in ("days", "pct", "half"))
            for k, cycle in enumerate(CYCLES):
                colour = CYCLE_COLOUR[cycle]
                ax.fill_between(days, pct[:, k] - half[:, k], pct[:, k] + half[:, k], color=colour, alpha=0.16, lw=0)
                ax.plot(days, pct[:, k], color=colour, lw=2.4, label=f"{cycle:02d}Z")
            ax.axhline(0, color="#8a857c", lw=1, zorder=1)
            ax.set_xticks((2, 4, 6, 8))
            if v == "z500":
                ax.set_title(name, loc="left", fontweight="bold")
            else:
                ax.set_xlabel("forecast day")
        row[0].set_ylabel(f"{title.replace(', ', chr(10))}\nerror against the 4 cycles (%)")
    axes[0, 0].legend(ncol=2, loc="upper right", frameon=False)
    fig.savefig(path, dpi=150, format="webp", pil_kwargs={"quality": 92, "method": 4})
    plt.close(fig)


def changes_figure(table: dict, v: str, box: str, path: Path, tall: bool = False) -> None:
    """The three panels side by side, or one over the other for a narrow screen."""
    import house

    house.apply()
    import matplotlib.pyplot as plt

    shape, size = ((3, 1), (6.2, 12.4)) if tall else ((1, 3), (12.5, 4.6))
    fig, axes = plt.subplots(*shape, figsize=size, sharex=True, layout="constrained")
    panels = (
        ("same", "Same direction, all changes", "12 h change the same way (%)"),
        ("large", "Same direction, largest quarter", "12 h change the same way (%)"),
        ("kept", "Share of the first 6 h kept", "share still there after 12 h (%)"),
    )
    for ax, (key, title, label) in zip(axes, panels, strict=True):
        for name in table:
            t = table[name][v]["boxes"][box]
            q = np.array(t[key], float) * (100 if key == "kept" else 1)
            colour = house.MODEL[COLOUR[MODELS[name]]]
            ax.fill_between(t["days"], q[:, 1], q[:, 2], color=colour, alpha=0.14, lw=0)
            ax.plot(t["days"], q[:, 0], color=colour, lw=2.4, label=name)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set(ylabel=label, ylim=(50, 100) if key != "kept" else (40, 120))
        if not tall or ax is axes[-1]:
            ax.set_xlabel("forecast day")
        ax.axhline(50 if key != "kept" else 100, color="#8a857c", lw=1, ls="-" if key == "kept" else "None", zorder=1)
        ax.set_xticks((2, 4, 6, 8))
    axes[0 if tall else 1].legend(loc="lower left", frameon=False)
    fig.savefig(path, dpi=150, format="webp", pil_kwargs={"quality": 92, "method": 4})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--archive", type=Path, help="a folder that holds the release's files")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    months = [m.strftime("%Y%m") for m in pd.period_range(FIRST, pd.Timestamp.now("UTC").tz_localize(None), freq="M")]
    with ProcessPoolExecutor(a.jobs) as pool:
        parts = list(pool.map(month, [(m, a.archive) for m in months]))
    rng = np.random.default_rng(0)
    scored, moved, since, last = {}, {}, {}, None
    for name, key in MODELS.items():
        runs = Runs(key, [p[key] for p in parts if key in p])
        scored[name] = {v: cycles(runs, k) for k, v in enumerate(SCORES)}
        moved[name] = {v: changes(runs, k, rng) for k, v in enumerate(SCORES)}
        since[name] = f"{runs.init[0]:%Y-%m-%d}"
        last = max(last or runs.init[-1], runs.init[-1])
        print(name, len(runs.init), "runs;", {v: worth(t) for v, t in scored[name].items()}, flush=True)
    for group, names in GROUPS.items():
        cycles_figure({n: scored[n] for n in names}, a.out / f"cycles_scores_{group}.webp")
        for v in SCORES:
            for box in BOXES:
                for tall in (False, True):
                    name = f"cycles_change_{group}_{v}_{box}{'_tall' if tall else ''}.webp"
                    changes_figure({n: moved[n] for n in names}, v, box, a.out / name, tall)
    doc = {
        "groups": {g: list(names) for g, names in GROUPS.items()},
        "since": since,
        "last": f"{last:%Y-%m-%d}",
        "cycles": CYCLES,
        "boxes": {k: b[0] for k, b in BOXES.items()},
        "scores": {n: {v: {**t, "worth": worth(t)} for v, t in s.items()} for n, s in scored.items()},
        "changes": moved,
    }
    (a.out / "cycles.json").write_text(json.dumps(doc, separators=(",", ":")))


if __name__ == "__main__":
    main()
