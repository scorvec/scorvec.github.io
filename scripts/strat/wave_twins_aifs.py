#!/usr/bin/env python3
"""Twin runs of AIFS-SUBS with and without waves above about 30 hPa: does the stratosphere send back what changes the weather?

    python wave_twins_aifs.py --dates 1979-01-05,1985-01-20 --checkpoint aifs-subs-crps-0.1.ckpt --out out/

The model (18 levels to 2 hPa, four of them at 30 hPa and above, a 24 h step) starts from ERA5 as in the hindcasts. In "a30"
what departs from the zonal mean in z, t, u and v is weakened after every step, before the model reads the state again: by the
factor a relaxation of up to 2 a day leaves of it (0.77 at 50 hPa, 0.37 at 30, 0.14 from 10 up), the profile of
wave_twins.py. The zonal mean stays free. Both twins of a member draw the same noise, so day 1 is the same in both.
A file per date and member: daily fields of days 0-14 of the Northern Hemisphere at 1.5 degrees, "free" whole and "a30" as
free less absorbed.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "aifssubs"))
import run as R

DAYS, TOP = 14, 30.0
KEEP = {"z_500": R.G, "z_100": R.G, "z_10": R.G, "t_850": 1.0, "2t": 1.0}
NAMES = {"z_500": "z500", "z_100": "z100", "z_10": "z10", "t_850": "t850", "2t": "t2m"}


def left(hpa: float) -> float:
    """What a day's absorbing leaves of the waves at a level: half the full rate at TOP, all of it at half of TOP."""
    return float(np.exp(-2.0 * np.clip(np.log(2 * TOP / hpa) / np.log(4), 0, 1)))


class Absorber:
    """Weakens the waves of the state a runner hands to its next step, when `on`; counts the times it did."""

    def __init__(self, runner):
        self.on, self.calls, self.rings = False, 0, None
        ((_, handler),) = runner.tensor_handlers.items()
        index, hand_over = (
            handler.metadata.variable_to_input_tensor_index,
            handler.copy_prognostic_fields_to_input_tensor,
        )
        if handler.metadata.multi_step_output != 1:
            sys.exit("the model gives more than one time a step")
        fields = [(index[f"{p}_{lev}"], left(lev)) for lev in R.LEVELS if left(lev) < 1 for p in "ztuv"]

        def absorbed(*args, **kw):
            x = hand_over(*args, **kw)
            if self.on:
                self.calls += 1
                for i, factor in fields:
                    field = x[0, -1, :, i].clone()
                    for a, b in self.rings:
                        mean = field[a:b].mean()
                        field[a:b] = mean + factor * (field[a:b] - mean)
                    x[0, -1, :, i] = field
            return x

        handler.copy_prognostic_fields_to_input_tensor = absorbed


@functools.cache
def weights():
    """The O96 to 0.5 degree interpolation, read once."""
    from earthkit.regrid.db import find

    return find({"grid": "O96"}, {"grid": (0.5, 0.5)}, "linear")


def on_grid(x) -> np.ndarray:
    """O96 -> every third point of the 0.5 degree grid, 0 to 90 N."""
    w, shape = weights()
    return (w @ np.asarray(x, "float64")).reshape(shape)[180::-3, ::3].astype("float32")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dates", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    a = ap.parse_args()
    R.stub_kernels()
    from anemoi.inference.runners.simple import SimpleRunner

    load = torch.load  # the checkpoint is pickled for CUDA: load it on the CPU
    torch.load = lambda *args, **kw: load(*args, **(kw | {"map_location": "cpu"}))
    torch.set_num_threads(os.cpu_count())
    precision = "bf16" if R.native_half() else "32"
    runner = SimpleRunner(a.checkpoint, device="cpu", precision=precision, allow_nans=True)
    R.to_pyg(runner.model)
    absorber = Absorber(runner)
    a.out.mkdir(parents=True, exist_ok=True)
    print("left of the waves:", {lev: round(left(lev), 2) for lev in R.LEVELS if left(lev) < 1}, precision, flush=True)
    for date in a.dates.split(","):
        t = pd.Timestamp(date)
        fields = R.initial_fields(a.work, t, "era5")
        first = {k: on_grid(fields[k][-1] / unit) for k, unit in KEEP.items()}
        for m in range(a.members):
            t0, runs = time.time(), {}
            for twin in ("free", "a30"):
                torch.manual_seed(1000 * t.year + m)
                absorber.on, absorber.calls = twin == "a30", 0
                kept = {k: [x] for k, x in first.items()}
                for st in runner.run(
                    input_states={"date": t.to_pydatetime(), "fields": dict(fields)}, lead_time=24 * DAYS
                ):
                    if absorber.rings is None:
                        absorber.rings = list(zip(*R.ep_rings(np.asarray(st["latitudes"]))))
                    for k, unit in KEEP.items():
                        kept[k].append(on_grid(st["fields"][k] / unit))
                runs[twin] = {k: np.stack(v) for k, v in kept.items()}
            if absorber.calls != DAYS - 1:
                sys.exit(f"waves were absorbed {absorber.calls} times, not {DAYS - 1}")
            out = {"lat": np.arange(0, 90.1, 1.5), "lon": np.arange(0, 360, 1.5)}
            for k, name in NAMES.items():
                out[f"free_{name}"] = runs["free"][k]
                out[f"a30_{name}"] = (runs["free"][k] - runs["a30"][k]).astype("float16")
                if not np.isfinite(runs["a30"][k]).all():
                    sys.exit(f"{date}: missing values in {name}")
            np.savez_compressed(a.out / f"{date}_m{m}.npz", **out)
            size = {
                n: np.sqrt((out[f"a30_{n}"].astype(float)[:, 20:] ** 2).mean((1, 2))).round(1).tolist()
                for n in ("z500", "z10")
            }
            print(
                f"{date} member {m}: {time.time() - t0:.0f} s; RMS effect north of 30 N by day, m: {size}", flush=True
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
