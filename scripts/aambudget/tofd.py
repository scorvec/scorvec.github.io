"""The turbulent orographic form drag of an IFS forecast, which the IFS counts in its turbulent stress and does not
publish apart. It is worked out again from ERA5's form of the scheme (drag_parts.form_drag) and the forecast's own winds.

The scheme sees the terrain through one field, the standard deviation of what is under about 5 km across. That is under
every global model's grid, so ERA5's field serves another model. The surface roughness, which the open data do not have,
is ERA5's too: the month makes no difference to the drag (under 0.5%). The heights of the pressure levels follow from
the surface pressure and the 2 m temperature. Between the few levels the wind is linear in the square root of the
height, which gives ERA5's drag from all its levels to 3% (check); linear in the logarithm it is 14% too strong.

The strength of the scheme is a tuned number: 35 in ERA5 and in the documentation of IFS Cy50r1, 24 in ECMWF's own later
tuning (Kanehama et al., 2022), WEAKEST of the drag given here.

    python tofd.py build --out ../mjo/data/reference/tofd_fields.npz     # the two fields, from ARCO-ERA5
    python tofd.py check --fields tofd_fields.npz --dates 20261215        # beside ERA5's drag from all its fields
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from drag_parts import CUBES, FILTERED, G0, RD, SIZES, STORE, SURFACE, WEIGHT, Ground, form_drag, stresses
from resolved_models import FIXED, fields

FIELDS = Path(__file__).resolve().parents[1] / "mjo" / "data" / "reference" / "tofd_fields.npz"
SOURCE = "ifs-0p25"  # on ERA5's grid
LEVELS = (1000, 925, 850, 700, 600, 500, 400)  # hPa
WANTED = [(p, None) for p in ("sp", "2t", "100u", "100v")] + [(p, n) for p in "uv" for n in LEVELS]
LAPSE = 0.0065  # K per m
WEAKEST = 24 / 35
YEAR = 2025  # the roughness is the geometric mean of the middle of its months


class FormDrag:
    """The scheme with its terrain and the roughness of the surface."""

    def __init__(self, path: Path = FIELDS):
        with np.load(path) as f:
            sd = f["sd"].astype(float)
            self.where = sd > 0
            self.sd = sd[self.where]
            self.roughness = f["roughness"].astype(float)

    def push(self, f: dict) -> np.ndarray:
        """The form drag's eastward force on the air, N per m2, from the fields of WANTED."""
        sp, t, *at100 = (f[p, None][self.where].astype(float) for p in ("sp", "2t", "100u", "100v"))
        wind = tuple(np.stack([f[p, n][self.where] for n in LEVELS]).astype(float) for p in "uv")
        high = t / LAPSE * (1 - (np.array(LEVELS)[:, None] * 100 / sp) ** (RD * LAPSE / G0))
        out = np.zeros(self.where.shape)
        out[self.where] = -form_drag(self.sd, high, wind, tuple(at100), self.roughness, sp, t, np.sqrt)[0]
        return out


def build(a: argparse.Namespace) -> None:
    ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})
    sd = np.nan_to_num(ds[FILTERED].isel(time=FIXED).values.astype(float))
    sd[sd <= SIZES[0]] = 0  # as in drag_parts.Ground
    when = [ds.indexes["time"].get_loc(pd.Timestamp(YEAR, m, 15, 12)) for m in range(1, 13)]
    with ThreadPoolExecutor(4) as pool:
        z0 = list(pool.map(lambda i: ds[SURFACE["z0"]].isel(time=i).values[sd > 0], when))
    z0 = np.exp(np.log(np.clip(np.stack(z0), 1e-4, 5.0)).mean(0))
    np.savez_compressed(a.out, sd=sd.astype(np.float16), roughness=z0.astype(np.float16))
    print(f"{(sd > 0).sum()} points with form drag, {Path(a.out).stat().st_size / 1e6:.1f} MB")


def check(a: argparse.Namespace) -> None:
    """Day 1 of the IFS and ERA5's same hours: the form drag from all of ERA5's fields, from what a forecast has of them,
    and from the forecast; and the turbulent stress of both. Hadley."""
    ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})
    levels, times, ground = ds.level.values.astype(int), ds.indexes["time"], Ground(ds)
    lat = np.linspace(90, -90, 721)
    names = {k: v for k, v in CUBES.items() if k != "w"} | SURFACE | {"t2": "2m_temperature"}
    at = [int(np.where(levels == p)[0][0]) for p in LEVELS]

    def torques(push: np.ndarray) -> np.ndarray:
        line = push.sum(-1) * WEIGHT
        return np.array([line[(lat >= low) & (lat <= high)].sum() for low, high in ((30, 60), (-60, -30), (-90, 90))])

    scheme = FormDrag(a.fields)
    for date in a.dates:
        start, rows = pd.Timestamp(date), {}
        for hour in (6, 12, 18, 24):
            i = times.get_loc(start + pd.Timedelta(hours=hour))
            with ThreadPoolExecutor(6) as pool:
                read = pool.map(lambda v, i=i: np.asarray(ds[v].isel(time=i).values, np.float32), names.values())
                x = dict(zip(names, read, strict=True))
            flat = {k: np.nan_to_num(x[k].astype(float)) for k in SURFACE}
            maps = stresses({k: x[k] for k in ("u", "v", "t", "phi")}, flat, levels, ground)[0]
            some = {("sp", None): x["sp"], ("2t", None): x["t2"], ("100u", None): x["u100"], ("100v", None): x["v100"]}
            some |= {(p, n): x[p][k] for p in "uv" for n, k in zip(LEVELS, at, strict=True)}
            for name, push in (
                ("ERA5, all its fields", -maps["form"]),
                ("ERA5, a forecast's fields", scheme.push(some)),
                ("IFS day 1", scheme.push(fields(date, SOURCE, hour, WANTED))),
                ("ERA5 turbulent stress", -maps["turbulent"]),
            ):
                rows.setdefault(name, []).append(torques(push))
        rows["IFS turbulent stress"] = [torques(-fields(date, SOURCE, 24, [("ewss", None)])["ewss", None] / 86400)]
        for name, x in rows.items():
            print(f"{date} {name:34s}" + " ".join(f"{v:+7.2f}" for v in np.mean(x, axis=0)), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, default=FIELDS)
    b.set_defaults(do=build)
    c = sub.add_parser("check")
    c.add_argument("--fields", type=Path, default=FIELDS)
    c.add_argument("--dates", nargs="+", required=True)
    c.set_defaults(do=check)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
