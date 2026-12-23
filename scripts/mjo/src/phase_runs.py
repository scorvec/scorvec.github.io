"""The MJO page's phase diagram, run by run: every ensemble's last KEEP_DAYS days of runs in one file per index
(assets/mjo/runs_rmm.json, the wind-only RMM, and runs_vpm.json, the velocity-potential VPM), which assets/mjo_phase.js
draws.

Each ensemble's own job writes its newest run's track with every member (SOURCES; the layout of rmm_export.track). This
adds those runs to the archive as what the diagram needs of them, so that sixty runs of five ensembles load at once and
stepping through them fetches nothing: the mean, the members' covariance (the ellipse holding half of them), the
percentiles of their amplitude and the share of them in each phase, the last two also with the ENSO and IOD terms out.
Numbers are kept as whole hundredths, shares as whole per cents.

    python scripts/mjo/src/phase_runs.py            # from the repository root, after the tracks are written
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

KEEP_DAYS = 30
OBS_DAYS = 45  # observed days kept before the oldest run
Q = (10, 25, 50, 75, 90)
OUT = {ix: Path(f"assets/mjo/runs_{ix}.json") for ix in ("rmm", "vpm")}
EXTENDED = {
    "gefs": "assets/gefs/data/gefs_{}.json",
    "geps": "assets/geps/data/geps_{}.json",
    "aifssubs": "assets/aifssubs/data/aifssubs_{}.json",
}
SOURCES = {
    ix: [f"assets/mjo/{ix}_models.json", *(p.format({"rmm": "rmm_wind"}.get(ix, ix)) for p in EXTENDED.values())]
    for ix in OUT
}


def _init(s: str) -> pd.Timestamp:
    """'2026-12-23 12Z' -> its time."""
    return pd.Timestamp(s.replace("Z", ":00"))


def _hundredths(a) -> list[int]:
    return np.round(100 * np.asarray(a, float)).astype(int).tolist()


def _spread(m1, m2) -> dict:
    """The members' amplitude percentiles and their share in phases 1 to 8 (what is left has an amplitude below 1)."""
    amp = np.hypot(m1, m2)
    ph = np.where(amp >= 1, (np.floor((np.degrees(np.arctan2(m2, m1)) + 180) / 45).astype(int) % 8) + 1, 0)
    return {
        "q": [_hundredths(v) for v in np.percentile(amp, Q, axis=0)],
        "s": [np.round(100 * (ph == p).mean(0)).astype(int).tolist() for p in range(1, 9)],
    }


def summary(tr: dict, terms: dict, c, d) -> dict:
    """One run as the archive keeps it. `terms`: its changes of Niño-3.4 and of the DMI (dn, dd)."""
    m1, m2 = np.array(tr["m1"], float), np.array(tr["m2"], float)
    s1, s2 = m1 - m1.mean(0), m2 - m2.mean(0)
    out = {
        "init": f"{_init(tr['init']):%Y-%m-%dT%H}",
        "n": tr["n"],
        "t": tr["t"],
        **terms,
        "r1": _hundredths(tr["r1"]),
        "r2": _hundredths(tr["r2"]),
        "cov": [_hundredths((a * b).mean(0)) for a, b in ((s1, s1), (s2, s2), (s1, s2))],
        "raw": _spread(m1, m2),
    }
    if c and terms["dn"] is not None:
        shift = terms["dn"] * np.array(c) + (terms["dd"] or 0) * np.array(d or [0, 0])
        out["clean"] = _spread(m1 - shift[0], m2 - shift[1])
    return out


def add(arc: dict, j: dict, key: str | None = None) -> None:
    """Put one track file into the archive: the ECMWF pair's, which brings the observed track and the corrections, or
    an extended ensemble's (`key`), whose corrections are those of the ECMWF run it goes beside."""
    if key is None:
        if j["c"]:  # a run without the correction keeps the last one
            arc.update(c=j["c"], d=j.get("d"))
        o = j["obs"] or {"t": []}
        for i, t in enumerate(o["t"]):
            arc["obs"][t] = [o[k][i] if o.get(k) else None for k in ("r1", "r2", "dn", "dd")]
        terms = {"dn": j["dn34"], "dd": j.get("ddmi")}
        tracks = j["models"].items()
    else:
        base = [r for r in arc["runs"].get("aifs", {}).values() if r["init"] <= f"{_init(j['init']):%Y-%m-%dT%H}"]
        base = max(base, key=lambda r: r["init"], default={"dn": None, "dd": None})
        terms = {"dn": base["dn"], "dd": base["dd"]}
        tracks = [(key, j)]
    for k, tr in tracks:
        if np.isfinite(np.array(tr["m1"], float)).all():
            r = summary(tr, terms, arc["c"], arc["d"])
            arc["runs"].setdefault(k, {})[r["init"]] = r


def load(path: Path) -> dict:
    if not path.exists():
        return {"c": None, "d": None, "obs": {}, "runs": {}}
    a = json.loads(path.read_text())
    a["obs"] = {t: v for t, *v in a["obs"]}
    a["runs"] = {k: {r["init"]: r for r in v} for k, v in a["runs"].items()}
    return a


def save(arc: dict, path: Path) -> None:
    newest = max(i for v in arc["runs"].values() for i in v)
    first = f"{pd.Timestamp(newest) - pd.Timedelta(days=KEEP_DAYS):%Y-%m-%dT%H}"
    runs = {k: [v[i] for i in sorted(v) if i > first] for k, v in arc["runs"].items()}
    oldest = min(v[0]["init"] for v in runs.values() if v)
    since = f"{pd.Timestamp(oldest) - pd.Timedelta(days=OBS_DAYS):%Y-%m-%dT%H}"
    obs = [[t, *arc["obs"][t]] for t in sorted(arc["obs"]) if t >= since]
    out = {"c": arc["c"], "d": arc["d"], "obs": obs, "runs": runs}
    if path.exists() and {k: v for k, v in json.loads(path.read_text()).items() if k != "ver"} == out:
        print(f"{path}: nothing new")
        return
    out = {"ver": int(time.time())} | out
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{path}: {', '.join(f'{k} {len(v)}' for k, v in runs.items())} runs, {path.stat().st_size / 1e3:.0f} kB")


def main() -> None:
    for ix, path in OUT.items():
        arc = load(path)
        for key, src in zip((None, *EXTENDED), SOURCES[ix]):
            if not Path(src).exists():
                print(f"{src} is not here: its run stays as archived")
                continue
            add(arc, json.loads(Path(src).read_text()), key)
        if arc["runs"]:
            save(arc, path)


if __name__ == "__main__":
    main()
