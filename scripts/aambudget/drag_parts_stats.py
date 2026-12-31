"""The drag parts in numbers for the momentum budget study: means, day-to-day swings and likeness to one another.

Input: the combined files of drag_parts.py, one sampling 1991-2020 (every 29th day) and one for February 2014, the month
Sandu et al. (2016, their figure 2) show the IFS's own stresses for.

The scheme's stress is archived whole. Its two halves are a fit: in each belt the daily stress is set against the blocked
and the wave stress a reduced scheme gives, and the fitted halves are scaled to add up to it.
The resolved waves are given as a range. The low end counts what is still there in the mean of the day's four hours and
stands above the same latitude away from mountains; the high end counts every wave near mountains.

    python scripts/aambudget/drag_parts_stats.py CLIM.npz FEB2014.npz      # -> studies/momentum-budget/drag_parts.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from momentum_terms import OUT, interval, series

LAT = np.arange(89, -90, -2.0)  # the middles of the belts
COS = np.clip(np.cos(np.deg2rad(np.linspace(90, -90, 721))), 0, None)
AREAS = {"glob": (-90, 90), "b3060n": (30, 60), "b6030s": (-60, -30)}
CUT = 1  # waves under 1000 km
CLEAR = 500  # hPa, the first level above nearly all terrain
PROFILE = 100  # hPa, the highest level shown
BLOCK = 3  # samples 29 days apart in a block of the bootstrap


def belts(x: np.ndarray) -> np.ndarray:
    return np.stack([x[..., i + 1 : i + 8].sum(-1) + 0.5 * (x[..., i] + x[..., i + 8]) for i in range(0, 720, 8)], -1)


def daily(x: np.ndarray) -> np.ndarray:
    return x.reshape(-1, 4, *x.shape[1:]).mean(1)


def over(share: np.ndarray, near: np.ndarray, everywhere: np.ndarray) -> np.ndarray:
    """The flux near mountains less what the same area carries at the same latitude away from them."""
    return near - (everywhere - near) * share / np.maximum(1 - share, 0.05)


class Parts:
    """The daily torques by belt of one combined file, day first."""

    def __init__(self, path: str):
        f = np.load(path)
        self.days, self.levels = pd.DatetimeIndex(f["days"]), f["levels"].tolist()
        self.turbulent, self.form, self.scheme, self.blocked, self.wave = np.moveaxis(daily(f["stress"]), 1, 0)
        self.mountain = daily(f["mountain"])  # day, band, belt
        share = belts(f["share"] * COS) / belts(COS)
        self.near = daily(f["near"])[:, CUT]  # day, level, belt
        self.still = over(share, f["still_near"][:, CUT], f["still_bands"][:, : CUT + 3].sum(1))
        assert f["edges"][CUT + 3] == f["cuts"][CUT], "the bands and the cut do not match"
        self.size = f["size"].mean(0) / np.maximum(belts(f["land"]), 1e-9)

    def split(self, m: np.ndarray, i=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """The scheme's blocking and waves in the belts m, scaled to add up to the scheme's own torque there."""
        X = np.stack([self.blocked[i][:, m].ravel(), self.wave[i][:, m].ravel()], 1)
        a = np.linalg.lstsq(X, self.scheme[i][:, m].ravel(), rcond=None)[0]
        b, w = a[0] * self.blocked[i][:, m].sum(1), a[1] * self.wave[i][:, m].sum(1)
        return a, np.stack([b, w])


def departures(y: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    angle = 2 * np.pi * np.asarray(days.dayofyear) / 365.25
    X = np.column_stack([np.ones(len(days)), *(f(k * angle) for k in (1, 2) for f in (np.cos, np.sin))])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def summary(y: np.ndarray, days: pd.DatetimeIndex) -> dict:
    lo, hi = interval(lambda i: y[i].mean(), len(y), BLOCK)
    return {
        "mean": round(float(y.mean()), 2),
        "interval": [lo, hi],
        "swing": round(float(departures(y, days).std()), 2),
    }


def likeness(x: np.ndarray, y: np.ndarray) -> list:
    r = lambda i: np.corrcoef(x[i], y[i])[0, 1]  # noqa: E731
    return [round(float(r(slice(None))), 2), *np.round(interval(r, len(x), BLOCK), 2).tolist()]


def main() -> None:
    p, feb = Parts(sys.argv[1]), Parts(sys.argv[2])
    clear = p.levels.index(CLEAR)
    wind = series().reindex(p.days)
    out = {"days": len(p.days), "first": str(p.days[0].date()), "last": str(p.days[-1].date()), "areas": {}}
    for name, (south, north) in AREAS.items():
        m = (south < LAT) & (north > LAT)
        rows = {
            "friction": p.turbulent[:, m].sum(1),
            "form": p.form[:, m].sum(1),
            "scheme": p.scheme[:, m].sum(1),
            "mountain": p.mountain[..., m].sum((1, 2)),
            "short": p.mountain[:, :3][..., m].sum((1, 2)),
            "waves_high": p.near[:, clear][:, m].sum(1),
            "waves_low": p.still[:, clear][:, m].sum(1),
        }
        rows["roughness"] = rows["friction"] - rows["form"]
        if name == "glob":  # the halves are fitted belt by belt, thirty degrees at a time
            sixths = [(south < LAT) & (south + 30 > LAT) for south in range(-90, 90, 30)]
            halves = sum(p.split(s)[1] for s in sixths)
        else:
            strength, halves = p.split(m)
        scale = rows["scheme"].mean() / halves.sum(0).mean()
        rows["blocking"], rows["waves_under"] = halves * scale
        area = {k: summary(v, p.days) for k, v in rows.items()}
        del area["short"]["mean"], area["short"]["interval"]  # the terrain's own imprint is in them (resolved_drag.py)
        if name != "glob":
            area["strength"] = strength.round(2).tolist()

            def share(i, m=m):
                b, w = p.split(m, i)[1].mean(1)
                return w / (b + w)

            area["wave_share"] = [
                round(float(share(slice(None))), 2),
                *np.round(interval(share, len(p.days), BLOCK), 2),
            ]
            free = {k: departures(v, p.days) for k, v in rows.items()}
            free |= {k: departures(getattr(p, k)[:, m].sum(1), p.days) for k in ("blocked", "wave")}
            belt = departures(wind[f"aam_{name}"].to_numpy(), p.days)
            area["with_wind"] = {k: likeness(free[k], belt) for k in ("roughness", "form", "scheme", "waves_high")}
            area["aloft_with"] = {k: likeness(free["waves_high"], free[k]) for k in ("blocked", "wave")}
        out["areas"][name] = area
    south = (LAT > 30) & (LAT < 60)
    keep = [i for i, level in enumerate(p.levels) if level >= PROFILE]
    out["profile"] = {
        "levels": [p.levels[i] for i in keep],
        "high": [summary(p.near[:, i][:, south].sum(1), p.days) for i in keep],
        "low": [summary(p.still[:, i][:, south].sum(1), p.days) for i in keep],
    }
    out["by_latitude"] = {
        "lat": LAT.tolist(),
        **{
            k: (x.mean(0) / 2).round(3).tolist()  # Hadley for each degree
            for k, x in (
                ("roughness", p.turbulent - p.form),
                ("form", p.form),
                ("scheme", p.scheme),
                ("waves", p.near[:, clear]),
            )
        },
    }
    out["february"] = {
        str(int(LAT[j])): feb.size[:, j].round(3).tolist() for j in range(len(LAT)) if feb.size[:, j].any()
    }
    (OUT / "drag_parts.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_latitude", "february")}, indent=1))


if __name__ == "__main__":
    main()
