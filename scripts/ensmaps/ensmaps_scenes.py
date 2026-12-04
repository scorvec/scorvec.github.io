"""Each storm member's own weather along its track (ensmaps.py, with ensmaps_cyclones and ensmaps_ptype): for every
member track of a listed storm, the member's sea-level pressure and 12-hour precipitation by type in a box that
follows the storm's centre, at each 00 and 12 UTC the track holds.

Inside each model's ensmaps job, from the fields it already holds (no extra download):
  fields    each member's sea-level pressure (0.5 deg, put) at each 00/12 UTC step, and its precipitation split by type
            (ensmaps_ptype, put_parts: the 6-hourly parts averaged onto the 0.5-deg grid) summed over the 12 hours to
            that step; north of SOUTH only, held on disk until the tracks are known.
  boxes     for each 00/12 UTC point of a storm's member track: BOX_H rows (0.5 deg) by BOX_W columns centred on the
            track's centre at that time (kept inside the rows held), the columns RES / cos(the box's middle latitude)
            apart (at most DLON_MAX, wrapping), so a box spans about the same distance east-west at every latitude
            and drawn with square cells it keeps the weather's shape: pressure interpolated, precipitation nearest.
  frames    one sprite per storm, msl/sc/<storm id>.webp: its tracks' boxes in the storm's track order, then time, COLS
            to a row. R: sea-level pressure, 0 none, else P0 + DP * (code - 1) hPa; G: the precipitation, 0 none, else
            1 + 16 * type (ensmaps_ptype.ALL_TYPES order) + amount bin (BINS_MM, the 12-h liquid equivalent); B: 255
            where the 12 hours' precipitation is complete for the member, 0 where it is not (the run's first step).
cyclones.json then carries, for each storm, "sc": {file, w, h, cols, v: VERSION} and, for each of its tracks, "sc":
[[step, row, col], ...]: each box's step, its top row (from 90 N) and its middle column's grid point (from 180 W).
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from ensmaps_ptype import ALL_TYPES

RES = 0.5
SOUTH = 5.0  # deg N: the rows held (90 N to here), a box centred at 20 N reaches 10 N
NR = round((90.0 - SOUTH) / RES) + 1
NX = 720
BOX_H, BOX_W = 41, 65  # rows (20 deg) x columns (32 deg of longitude at the equator, about 3,600 km)
DLON_MAX = 120.0 / (BOX_W - 1)  # deg: no box wider than 120 deg of longitude (north of ~74 N)
VERSION = 2  # the box layout above (1: 0.5-deg columns from a top-left corner)
COLS = 16
P0, DP = 900.0, 0.75  # hPa: R code 1 is P0, 255 is P0 + 254 DP (1090.5)
BINS_MM = (0.1, 0.5, 1.0, 2.0, 4.0, 7.0, 10.0, 15.0, 25.0, 40.0)  # 12-h amount: bin k from BINS_MM[k]
FRAME_H = 12


def box_dlon(r0: int) -> float:
    """Degrees of longitude between a box's columns, from its top row."""
    return min(RES / math.cos(math.radians(90.0 - (r0 + BOX_H // 2) * RES)), DLON_MAX)


def box_cols(cc: int, dl: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A box's columns about grid column cc, dl deg apart: the grid columns either side, the weight of the
    eastern one, and the nearest."""
    ci = cc + (np.arange(BOX_W) - BOX_W // 2) * (dl / RES)
    i0 = np.floor(ci).astype(int)
    return i0 % NX, (i0 + 1) % NX, ci - i0, np.rint(ci).astype(int) % NX


def frame_steps(init_hour: int, steps: list[int]) -> list[int]:
    """The steps valid at 00 or 12 UTC."""
    return [s for s in steps if (init_hour + s) % FRAME_H == 0]


def p_code(p: np.ndarray) -> np.ndarray:
    """Sea-level pressure (hPa) -> R codes; NaN -> 0."""
    c = np.clip(np.rint((p - P0) / DP) + 1, 1, 255)
    return np.where(np.isfinite(p), c, 0).astype(np.uint8)


def pt_code(parts: dict[str, np.ndarray]) -> np.ndarray:
    """12-h amounts by type (mm) -> G codes: the type with the most, its bin by the total."""
    names = [t for t in ALL_TYPES if t in parts]
    a = np.stack([parts[t] for t in names]).astype(np.float32)
    tot = a.sum(0)
    kind = np.array([ALL_TYPES.index(t) for t in names])[a.argmax(0)]
    b = np.searchsorted(np.array(BINS_MM), tot, side="right") - 1
    return np.where(b >= 0, 1 + 16 * kind + np.maximum(b, 0), 0).astype(np.uint8)


class Scenes:
    """Every member's fields at the 00/12 UTC steps, put as the run is read (put, put_parts), boxes cut along the
    storms' tracks at the end (sprites). The fields wait in memory-mapped files in a temporary directory."""

    def __init__(self, n: int, init_hour: int, steps: list[int], types: tuple, log):
        self.n, self.log = n, log
        self.frames = frame_steps(init_hour, steps)
        self.fi = {s: k for k, s in enumerate(self.frames)}
        self.types = types
        self.tmp = tempfile.TemporaryDirectory(prefix="ensmaps-scenes-")
        shape = (n, len(self.frames), NR, NX)
        self.msl = np.lib.format.open_memmap(Path(self.tmp.name) / "msl.npy", "w+", np.uint8, shape)
        self.pt = np.lib.format.open_memmap(Path(self.tmp.name) / "pt.npy", "w+", np.uint8, shape)
        self.has_msl = np.zeros(shape[:2], bool)
        self.has_pt = np.zeros(shape[:2], bool)
        self.acc = {t: np.zeros((n, NR, NX), np.float32) for t in types}  # the 12 hours so far, mm
        self.got = np.zeros(n, int)  # 6-h parts in acc
        self.last = np.full(n, -99)  # the step of the last part added
        self.error: str | None = None

    def _fail(self, e: Exception) -> None:
        self.error = f"{type(e).__name__}: {e}"
        self.log(f"::warning::storm scenes: {self.error}; none for this run")

    def put(self, i: int, step: int, p50: np.ndarray) -> None:
        """A member's sea-level pressure (hPa, the 0.5-deg grid) at a step."""
        k = self.fi.get(step)
        if self.error or k is None or not 0 <= i < self.n:
            return
        self.msl[i, k] = p_code(p50[:NR])
        self.has_msl[i, k] = True

    def put_parts(self, i: int, step: int, parts: dict[str, np.ndarray]) -> None:
        """A member's precipitation by type over (step - 6, step] (mm, the 0.5-deg grid)."""
        if self.error or not 0 <= i < self.n:
            return
        try:
            if step - self.last[i] != 6:  # an interval missed: the sum starts again
                for t in self.types:
                    self.acc[t][i] = 0.0
                self.got[i] = 0
            for t in self.types:
                self.acc[t][i] += parts[t][:NR]
            self.got[i] += 1
            self.last[i] = step
            k = self.fi.get(step)
            if k is not None:
                if self.got[i] >= FRAME_H // 6:
                    self.pt[i, k] = pt_code({t: self.acc[t][i] for t in self.types})
                    self.has_pt[i, k] = True
                for t in self.types:
                    self.acc[t][i] = 0.0
                self.got[i] = 0
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def sprites(self, tracks: list[dict], storms: list[dict], put_frame) -> int:
        """Cut the boxes of each storm's tracks into its sprite; the storms and tracks get their "sc" entries. Returns
        the boxes cut."""
        if self.error:
            return 0
        try:
            return self._sprites(tracks, storms, put_frame)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return 0
        finally:
            self.close()

    def _sprites(self, tracks: list[dict], storms: list[dict], put_frame) -> int:
        cut = 0
        for S in storms:
            boxes = []
            for j in S["tracks"]:
                t, keys = tracks[j], []
                for s, x in zip(t["t"], t["x"]):
                    k = self.fi.get(int(s))
                    if k is None or not self.has_msl[t["m"], k]:
                        continue
                    r0 = int(np.clip(round((90.0 - float(x[0])) / RES) - BOX_H // 2, 0, NR - BOX_H))
                    cc = round((float(x[1]) + 180.0) / RES) % NX
                    keys.append([int(s), r0, cc])
                    boxes.append((t["m"], k, r0, cc))
                t["sc"] = keys
            if not boxes:
                continue
            cols = min(COLS, len(boxes))
            img = np.zeros((math.ceil(len(boxes) / cols) * BOX_H, cols * BOX_W, 3), np.uint8)
            for b, (m, k, r0, cc) in enumerate(boxes):
                y, x = (b // cols) * BOX_H, (b % cols) * BOX_W
                a, e, w, near = box_cols(cc, box_dlon(r0))
                p = self.msl[m, k, r0 : r0 + BOX_H]
                pa, pe = p[:, a].astype(np.float32), p[:, e].astype(np.float32)
                img[y : y + BOX_H, x : x + BOX_W, 0] = np.where(
                    (pa > 0) & (pe > 0), np.rint(pa + (pe - pa) * w), p[:, near]
                )
                if self.has_pt[m, k]:
                    img[y : y + BOX_H, x : x + BOX_W, 1] = self.pt[m, k, r0 : r0 + BOX_H][:, near]
                    img[y : y + BOX_H, x : x + BOX_W, 2] = 255
            put_frame(f"msl/sc/{S['id']}", img)
            S["sc"] = {"file": f"msl/sc/{S['id']}.webp", "w": BOX_W, "h": BOX_H, "cols": cols, "v": VERSION}
            cut += len(boxes)
        return cut

    def close(self) -> None:
        if self.msl is None:
            return
        self.msl = self.pt = None
        self.acc = {}
        self.tmp.cleanup()
