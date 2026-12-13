"""Precipitation by type in each ensemble run (ensmaps.py): every member's precipitation in each 6-hour interval split
into snow, freezing rain, ice pellets and rain, summed over each day and 5-day window, and the chance of at least a
threshold amount of each type.

Inside each model's ensmaps job, from messages fetched with its fields at the same 6-hourly steps (and, for a run that
does not start at 00Z, the step 6 h before its first day, where the first interval starts):
  ifs   tp, sf (accumulated from the start) and ptype (the type at the step): snow is the interval's snowfall, the rest
        is liquid: freezing rain where the type at the interval's end is freezing rain or drizzle (codes 3, 12), rain
        elsewhere; where it is ice pellets (8) the whole interval's precipitation is ice pellets. A step with no
        precipitation falling (code 0) takes the type at the interval's start.
  aifs  tp and sf: snow and rain only (the model writes no precipitation type).
  gefs  APCP (the interval's amount) and the categorical CSNOW, CFRZR, CICEP, CRAIN (each the share of the interval
        with that type): the amount split in proportion to them; an amount with no type flagged is left unclassified.
  geps  ASNOW, AFRAIN, AICEP, ARAIN, the model's own amount of each type accumulated from the start.
Accumulations are read by each message's own step range (from the start, or the interval only) and units (m or
kg m-2), amounts below zero (packing) taken as none. A day is the four intervals ending at 06, 12, 18 and 24 UTC (the
intervals of the maps' daily means); a window its days. A member counts in a span when every interval of it is in.

Frames ptype/<type>/<span>.webp on the model's sea-level pressure grid: R, G and B the percent of the members complete
over the span with at least THRESHOLDS_MM[type][0], [1] and [2] mm (liquid equivalent) of it, as 1 + percent; the
manifest entry carries a `ptype` block (the types, thresholds, grid and the members behind each span).
"""

from __future__ import annotations

import numpy as np

# mm per type: freezing rain does harm in amounts far below what counts for snow or rain
THRESHOLDS_MM = {"snow": (1.0, 5.0, 10.0), "frzr": (0.1, 1.0, 5.0), "sleet": (1.0, 5.0, 10.0), "rain": (1.0, 5.0, 10.0)}
STEP_H = 6
MIN_SHARE = 0.8  # of the members complete over a span for it to be drawn (as ensmaps.MIN_SHARE)
ALL_TYPES = ("snow", "frzr", "sleet", "rain")
# the messages each model's fetch adds ("pt:<name>"), and the types it gives
VARS = {
    "ifs": ("tp", "sf", "ptype"),
    "aifs": ("tp", "sf"),
    "gefs": ("apcp", "csnow", "cfrzr", "cicep", "crain"),
    "geps": ("asnow", "afrain", "aicep", "arain"),
}
TYPES = {"ifs": ALL_TYPES, "aifs": ("snow", "rain"), "gefs": ALL_TYPES, "geps": ALL_TYPES}
INSTANT = {"ptype", "csnow", "cfrzr", "cicep", "crain"}  # values at the step, not accumulations
GEFS_FLAG = {"csnow": "snow", "cfrzr": "frzr", "cicep": "sleet", "crain": "rain"}
GEPS_ACC = {"asnow": "snow", "afrain": "frzr", "aicep": "sleet", "arain": "rain"}
IFS_FRZR, IFS_SLEET = (3, 12), 8  # ECMWF ptype codes: freezing rain, freezing drizzle; ice pellets


def grib_keys(msg: bytes) -> tuple[int, int, str]:
    """(startStep, endStep, units) from a message's header (its values are not decoded)."""
    import eccodes

    gid = eccodes.codes_new_from_message(msg)
    try:
        start = int(eccodes.codes_get(gid, "startStep"))
        end = int(eccodes.codes_get(gid, "endStep"))
        units = str(eccodes.codes_get(gid, "units"))
    finally:
        eccodes.codes_release(gid)
    return start, end, units


def to_mm(units: str) -> float:
    """The factor from an accumulated precipitation message's units to mm (kg m-2)."""
    u = units.replace("**", "").replace(" ", "")
    if u in ("m", "mofwaterequivalent"):  # ECMWF snowfall: metres of water equivalent
        return 1000.0
    if u in ("kgm-2", "mm"):
        return 1.0
    if u == "kgm-2s-1":  # GEPS: amounts by type under the rate parameters (WMO 0-1-65...), in mm and packed as its APCP
        return 1.0
    raise ValueError(f"precipitation in {units!r}")


def split(model: str, a: dict, prev_code: np.ndarray | None) -> tuple[dict, np.ndarray]:
    """{type: mm} of one member's interval and the amount left unclassified, from a: {var: the interval's amount in mm
    (accumulations) or the value at its end (types)}; prev_code: IFS ptype at the interval's start (None: unknown)."""
    if model == "ifs":
        tp = a["tp"]
        sn = np.minimum(a["sf"], tp)
        code = np.rint(a["ptype"]).astype(np.int16)
        if prev_code is not None:
            code = np.where(code == 0, prev_code, code)
        pel = code == IFS_SLEET
        liq = tp - sn
        fz = np.isin(code, IFS_FRZR)
        out = {
            "snow": np.where(pel, 0.0, sn),
            "frzr": np.where(fz, liq, 0.0),
            "sleet": np.where(pel, tp, 0.0),
            "rain": np.where(pel | fz, 0.0, liq),
        }
        return out, np.zeros_like(tp)
    if model == "aifs":
        sn = np.minimum(a["sf"], a["tp"])
        return {"snow": sn, "rain": a["tp"] - sn}, np.zeros_like(sn)
    if model == "gefs":
        w = {t: np.clip(a[v], 0.0, 1.0) for v, t in GEFS_FLAG.items()}
        tot = sum(w.values())
        has = tot > 0
        amt = np.where(has, a["apcp"], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = {t: np.where(has, amt * x / tot, 0.0) for t, x in w.items()}
        return out, np.where(has, 0.0, a["apcp"])
    if model == "geps":
        return {t: a[v] for v, t in GEPS_ACC.items()}, np.zeros_like(a["arain"])
    raise ValueError(model)


def codes(pct: np.ndarray) -> np.ndarray:
    """1 + percent, uint8 (1..101)."""
    return (1 + np.clip(np.rint(pct), 0, 100)).astype(np.uint8)


class Capture:
    """Every member's precipitation by type through a run: messages put as they are decoded (put), each step closed
    once all its messages are in (step), each day drawn when its last step is closed (day), the windows with their
    last day. A failure is logged and ends the capture, never the maps."""

    def __init__(self, model: str, n: int, shape: tuple, days: list, windows: list, put_frame, log):
        self.model, self.n, self.shape, self.log = model, n, shape, log
        self.vars, self.types = VARS[model], TYPES[model]
        self.put_frame = put_frame
        self.day_of = {s: k for k, (_, st) in enumerate(days) for s in st}
        self.windows = {k1: (i, k0) for i, (k0, k1) in enumerate(windows)}
        self.ndays = len(days)
        self.min_n = int(np.ceil(MIN_SHARE * n))
        self.cur: dict = {}  # var -> {member: (values, start step)} at the step being read
        self.prev: dict = {v: {} for v in self.vars if v not in INSTANT or v == "ptype"}  # member -> value at s - 6
        self.prev_step: int | None = None
        self.acc = {t: np.zeros((n, *shape), np.float16) for t in self.types}  # the day so far, mm
        self.cnt = np.zeros(n, int)
        self.win = {t: np.zeros((n, *shape), np.float16) for t in self.types}
        self.win_ok = np.ones(n, bool)
        self.scale: dict = {}  # var -> mm factor (read once from a message's units)
        self.n_of: dict = {}  # span -> members complete over it
        self.total = self.unclassified = 0.0
        self.error: str | None = None
        self.on_parts = None  # on_parts(member, step, {type: mm}): each member's split interval (ensmaps_scenes)

    def _fail(self, e: Exception) -> None:
        self.error = f"{type(e).__name__}: {e}"
        self.log(f"::warning::precipitation type: {self.error}; none for this run")
        self.acc = self.win = self.cur = self.prev = {}

    def put(self, i: int, step: int, var: str, v: np.ndarray, msg: bytes) -> None:
        if self.error or var not in self.vars or not 0 <= i < self.n:
            return
        try:
            start = step
            if var not in INSTANT:
                start, end, units = grib_keys(msg)
                if end != step:
                    raise ValueError(f"{var} member {i} at +{step} h: its step range ends at {end}")
                if var not in self.scale:
                    self.scale[var] = to_mm(units)
                v = v * self.scale[var]
            if v.shape != self.shape:
                raise ValueError(f"{var} member {i} +{step} h: grid {v.shape}, not {self.shape}")
            self.cur.setdefault(var, {})[i] = (v.astype(np.float32), start)
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def step(self, s: int) -> None:
        """Close step s: each member's interval (s - 6, s] split by type and added to its day."""
        if self.error:
            return
        try:
            self._step(s)
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def _step(self, s: int) -> None:
        k = self.day_of.get(s)
        cur, self.cur = self.cur, {}
        contiguous = self.prev_step == s - STEP_H
        for i in range(self.n):
            if not all(i in cur.get(v, {}) for v in self.vars):
                for v in self.prev:
                    self.prev[v].pop(i, None)
                continue
            a, ok = {}, True
            for v in self.vars:
                x, start = cur[v][i]
                if v in INSTANT:
                    a[v] = x
                elif start == s - STEP_H:  # the interval's own amount
                    a[v] = np.maximum(x, 0.0)
                elif start == 0:  # accumulated from the start: less the value 6 h earlier
                    p = 0.0 if s == STEP_H else self.prev[v].get(i) if contiguous else None
                    ok = ok and p is not None
                    a[v] = np.maximum(x - p, 0.0) if p is not None else None
                else:
                    raise ValueError(f"{v} at +{s} h: a step range from {start} h")
            prev_code = self.prev.get("ptype", {}).get(i) if contiguous else None
            for v in self.prev:
                x = cur[v][i][0]
                self.prev[v][i] = np.rint(x).astype(np.int8) if v == "ptype" else x
            if k is None or not ok:
                continue
            parts, left = split(self.model, a, prev_code)
            if self.on_parts is not None:
                self.on_parts(i, s, parts)
            for t in self.types:
                self.acc[t][i] += parts[t]
            self.cnt[i] += 1
            if self.model == "gefs":
                self.total += float(sum(p.sum() for p in parts.values()) + left.sum())
                self.unclassified += float(left.sum())
        self.prev_step = s

    def day(self, k: int) -> None:
        """Draw day k (its steps all closed) and the window it ends (spans D<k + 1>, P<window + 1>, as ensmaps.spans)."""
        if self.error:
            return
        try:
            ok = self.cnt == 4
            if k in [k0 for _, k0 in self.windows.values()]:
                for t in self.types:
                    self.win[t][:] = 0
                self.win_ok[:] = True
            self.win_ok &= ok
            for t in self.types:
                self.acc[t][~ok] = 0
                self.win[t] += self.acc[t]
            self._draw(f"D{k + 1:02d}", self.acc, ok)
            if k in self.windows:
                self._draw(f"P{self.windows[k][0] + 1}", self.win, self.win_ok)
            for t in self.types:
                self.acc[t][:] = 0
            self.cnt[:] = 0
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def _draw(self, name: str, tot: dict, ok: np.ndarray) -> None:
        mem = np.flatnonzero(ok)
        if mem.size < self.min_n:
            self.log(f"  precipitation type {name}: only {mem.size} complete members - not drawn")
            return
        for t in self.types:
            img = np.zeros((*self.shape, 3), np.uint8)
            for c, thr in enumerate(THRESHOLDS_MM[t]):
                hits = np.zeros(self.shape, np.int32)
                for i in mem:
                    hits += tot[t][i] >= thr
                img[..., c] = codes(100.0 * hits / mem.size)
            self.put_frame(f"ptype/{t}/{name}", img)
        self.n_of[name] = int(mem.size)

    def block(self, grid: dict) -> dict | None:
        """The manifest's `ptype` block (None after a failure or with nothing drawn)."""
        if self.error or not self.n_of:
            return None
        share = self.unclassified / self.total if self.total else 0.0
        if self.model == "gefs":
            self.log(f"  precipitation type: {100 * share:.1f} % of the precipitation had no type flagged")
        return {
            "types": list(self.types),
            "thresholds_mm": {t: list(THRESHOLDS_MM[t]) for t in self.types},
            "grid": grid,
            "n": dict(self.n_of),
            "unclassified": round(share, 4),
        }
