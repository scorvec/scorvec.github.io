"""Postage stamps of every member (ensmaps.py, with ensmaps_ptype): each member's sea-level pressure and its 6-hour
precipitation by type at every 6-hourly step of the run, north of SOUTH on a 1-degree grid, all the members of a step
in one sprite.

Inside each model's ensmaps job, from the fields it already holds (no extra download):
  pressure       each member's sea-level pressure on the 0.5-deg grid (put), every other point.
  precipitation  each member's 6-hour precipitation by type (ensmaps_ptype, put_parts: on the 0.5-deg grid), smoothed
                 1-2-1 each way and taken at every other point; the type that brought the most, its amount binned
                 (ensmaps_scenes.pt_code: BINS_MM, liquid equivalent).
  frames         msl/ps/<step, 3 digits>.webp: the members in order (member index 0 first), COLS to a row, each tile W x H
                 with a blank (0) column and row after it, so lines traced across the sprite stop at its edges. R: the
                 pressure (ensmaps_scenes.p_code: 0 none, else P0 + DP * (code - 1) hPa); G: the precipitation (0 none,
                 else 1 + 16 * type + bin); B: 255 where the 6 hours to the step are in for the member.
The manifest entry carries a "stamps" block: the directory, steps, tile size and layout, grid, the members' first
number and the encodings.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from ensmaps_scenes import BINS_MM, DP, P0, p_code, pt_code

RES = 1.0
SOUTH = 10.0  # deg N
H = round((90.0 - SOUTH) / RES) + 1
W = 360
COLS = 6
DIR = "msl/ps"
VERSION = 1


def thin(a: np.ndarray) -> np.ndarray:
    """A 0.5-deg global field (361, 720), 90 N first -> every other point north of SOUTH (H, W)."""
    return a[: 2 * (H - 1) + 1 : 2, ::2]


def smooth(a: np.ndarray) -> np.ndarray:
    """A 1-2-1 filter each way (columns wrapping, the edge rows repeated): the 0.5-deg cells around each 1-deg point."""
    a = (np.roll(a, 1, -1) + 2.0 * a + np.roll(a, -1, -1)) / 4.0
    up, dn = np.concatenate([a[:1], a[:-1]]), np.concatenate([a[1:], a[-1:]])
    return (up + 2.0 * a + dn) / 4.0


class Stamps:
    """Every member's stamp fields at every step, put as the run is read (put, put_parts) and written as one sprite per
    step at the end (write). The fields wait in memory-mapped files in a temporary directory."""

    def __init__(self, n: int, first: int, steps: list[int], types: tuple, log):
        self.n, self.first, self.types, self.log = n, first, types, log
        self.steps = sorted(set(steps))
        self.si = {s: k for k, s in enumerate(self.steps)}
        self.tmp = tempfile.TemporaryDirectory(prefix="ensmaps-stamps-")
        shape = (n, len(self.steps), H, W)
        self.msl = np.lib.format.open_memmap(Path(self.tmp.name) / "msl.npy", "w+", np.uint8, shape)
        self.pt = np.lib.format.open_memmap(Path(self.tmp.name) / "pt.npy", "w+", np.uint8, shape)
        self.has_msl = np.zeros(shape[:2], bool)
        self.has_pt = np.zeros(shape[:2], bool)
        self.error: str | None = None

    def _fail(self, e: Exception) -> None:
        self.error = f"{type(e).__name__}: {e}"
        self.log(f"::warning::member stamps: {self.error}; none for this run")

    def put(self, i: int, step: int, p50: np.ndarray) -> None:
        """A member's sea-level pressure (hPa, the 0.5-deg grid) at a step."""
        k = self.si.get(step)
        if self.error or k is None or not 0 <= i < self.n:
            return
        self.msl[i, k] = p_code(thin(p50))
        self.has_msl[i, k] = True

    def put_parts(self, i: int, step: int, parts: dict[str, np.ndarray]) -> None:
        """A member's precipitation by type over (step - 6, step] (mm, the 0.5-deg grid)."""
        k = self.si.get(step)
        if self.error or k is None or not 0 <= i < self.n:
            return
        try:
            mm = {t: thin(smooth(parts[t])) for t in self.types}
            self.pt[i, k] = pt_code(mm)
            self.has_pt[i, k] = True
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def write(self, put_frame) -> dict | None:
        """The sprites of the steps most members have; the manifest's "stamps" block, or None."""
        if self.error:
            return None
        try:
            return self._write(put_frame)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return None
        finally:
            self.close()

    def _write(self, put_frame) -> dict | None:
        rows = math.ceil(self.n / COLS)
        done = []
        for k, s in enumerate(self.steps):
            if self.has_msl[:, k].sum() * 2 < self.n:
                continue
            img = np.zeros((rows * (H + 1), COLS * (W + 1), 3), np.uint8)
            for i in range(self.n):
                y, x = (i // COLS) * (H + 1), (i % COLS) * (W + 1)
                if self.has_msl[i, k]:
                    img[y : y + H, x : x + W, 0] = self.msl[i, k]
                if self.has_pt[i, k]:
                    img[y : y + H, x : x + W, 1] = self.pt[i, k]
                    img[y : y + H, x : x + W, 2] = 255
            put_frame(f"{DIR}/{s:03d}", img)
            done.append(s)
        if not done:
            return None
        return {"dir": DIR, "steps": done, "w": W, "h": H, "cols": COLS, "res": RES, "north": 90.0, "west": -180.0,
                "n": self.n, "first": self.first, "types": list(self.types), "p0": P0, "dp": DP,
                "bins_mm": list(BINS_MM), "v": VERSION}  # fmt: skip

    def close(self) -> None:
        if self.msl is None:
            return
        self.msl = self.pt = None
        self.tmp.cleanup()
