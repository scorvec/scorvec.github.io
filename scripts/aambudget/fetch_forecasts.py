"""Fetch (Google Cloud mirror only, byte ranges) and reduce the fields each forecast needs for its own angular-momentum
budget; the GRIB is not kept. One file a cycle: <out>/<date>.npz.

Runs of a 00 UTC cycle:
  aifs-ens:0..3   AIFS-ENS, its control and perturbed members 1-3
  ifs-ens:0..3    IFS-ENS: the control (stream oper, whose fields the ensemble control repeats bit for bit) and
                  perturbed members 1-3
  aifs-single     the deterministic AIFS
Steps 0..360 h every 6 h: sp, 10u, 10v, and ewss for IFS. Every 24 h: u, v on the 13 levels, z at 500 hPa.
Orography: each model's own surface geopotential at step 0 (AIFS in its own files, IFS in the control's).

    python fetch_forecasts.py --out /tmp/fc 20261101 [20261104 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eccodes as ec
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecmwf"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_core as bc
import rangefetch as rf  # the Google Cloud mirror only, by construction

STEPS = list(range(0, 361, 6))
GAP = 512 * 1024
# file group -> (model, stream, file kind, {member: run}, IFS?); a group listed earlier gives the orography of a later one
GROUPS = {
    "aifs-ens-cf": ("aifs-ens", "enfo", "cf", {None: "aifs-ens:0"}, False),
    "aifs-ens-pf": ("aifs-ens", "enfo", "pf", {"1": "aifs-ens:1", "2": "aifs-ens:2", "3": "aifs-ens:3"}, False),
    "ifs-oper": ("ifs", "oper", "fc", {None: "ifs-ens:0"}, True),
    "ifs-ens": ("ifs", "enfo", "ef", {"1": "ifs-ens:1", "2": "ifs-ens:2", "3": "ifs-ens:3"}, True),
    "aifs-single": ("aifs-single", "oper", "fc", {None: "aifs-single"}, False),
}
STATIC = {"aifs-ens-cf", "ifs-oper", "aifs-single"}  # the groups whose step-0 file is read for the orography
STATS = {"bytes": 0, "t": 0.0}


def run_of(group: str, e: dict) -> str | None:
    """The run an index entry (or a decoded message's type and number) belongs to, None if it is not wanted."""
    members = GROUPS[group][3]
    if None in members:
        return members[None]
    return None if e.get("type") == "cf" else members.get(str(e.get("number")))


def wanted(group: str, step: int, e: dict) -> bool:
    if run_of(group, e) is None:
        return False
    p, lt = e["param"], e.get("levtype")
    if lt == "sfc":
        return (
            p in ("sp", "10u", "10v")
            or (p == "ewss" and GROUPS[group][4])
            or (p == "z" and step == 0 and group in STATIC)
        )
    if lt == "pl" and step % 24 == 0:
        return (p in ("u", "v") and int(e["levelist"]) in bc.LEVELS) or (p in ("z", "gh") and int(e["levelist"]) == 500)
    return False


def decode(blob: bytes, lengths: list[int]) -> list[tuple[dict, np.ndarray]]:
    """[(keys, values (lat, lon) float32)] of the messages in `blob`, whose sizes are `lengths` in order."""
    out, pos = [], 0
    for n in lengths:
        h = ec.codes_new_from_message(blob[pos : pos + n])
        try:
            k = {key: ec.codes_get(h, key) for key in ("shortName", "typeOfLevel", "level", "Ni", "Nj", "dataType")}
            k["number"] = ec.codes_get(h, "number") if ec.codes_is_defined(h, "number") else 0
            for name, key in (
                ("lat0", "latitudeOfFirstGridPointInDegrees"),
                ("lat1", "latitudeOfLastGridPointInDegrees"),
            ):
                k[name] = ec.codes_get(h, key)
            k["lon0"] = ec.codes_get(h, "longitudeOfFirstGridPointInDegrees")
            out.append((k, ec.codes_get_values(h).reshape(k["Nj"], k["Ni"]).astype(np.float32)))
        finally:
            ec.codes_release(h)
        pos += n
    return out


def grid_of(k: dict) -> tuple[np.ndarray, np.ndarray]:
    return np.linspace(k["lat0"], k["lat1"], k["Nj"]), k["lon0"] + np.arange(k["Ni"]) * 0.25


def fetch_step(date: str, group: str, step: int, want_fn=wanted) -> list[tuple[dict, np.ndarray]]:
    model, stream, kind, _, _ = GROUPS[group]
    idx = rf.fetch_index(date, "00", model, step, kind, stream=stream)
    want = sorted((e for e in idx if want_fn(group, step, e)), key=lambda e: e["_offset"])
    rng = rf.coalesce(want, max_gap=GAP)
    t0 = time.time()
    blob = rf.fetch_ranges(rf.path_for(date, "00", model, step, kind, stream=stream) + ".grib2", rng, workers=24)
    STATS["bytes"] += sum(r[1] - r[0] for r in rng)
    STATS["t"] += time.time() - t0
    return decode(blob, [e["_length"] for e in want])


def by_run(group: str, msgs: list) -> dict:
    """{run: {field: values, or {level: values} for a pressure-level field}} of one step's messages; the surface
    geopotential is "zsfc", apart from the geopotential on levels."""
    fields = {}
    for k, v in msgs:
        run = run_of(group, {"type": "cf" if k["dataType"] == "cf" else "pf", "number": str(k["number"])})
        if run is None:
            continue
        fd = fields.setdefault(run, {"_grid": grid_of(k)})
        if k["typeOfLevel"] == "isobaricInhPa":
            fd.setdefault(k["shortName"], {})[int(k["level"])] = v
        else:
            fd["zsfc" if k["shortName"] == "z" else k["shortName"]] = v
    return fields


def reduce_run(gr: bc.Grid, fd: dict, h: np.ndarray | None, step: int, month: int, ifs: bool, statics: dict) -> dict:
    sp = fd["sp"]
    r = {"MO": gr.mass_aam(sp), "mass": gr.mass(sp)}
    if h is not None:
        r["Tm"] = gr.mountain(sp, h)
    key = ("cd", ifs, month)
    if key not in statics:
        statics[key] = bc.cd_field(gr.lat, gr.lon, month)
    if ("lsm", ifs) not in statics:
        statics["lsm", ifs] = bc.lsm_for(gr.lat, gr.lon)
    tb = gr.bulk_stress(fd["10u"], fd["10v"], sp, statics[key])
    r["Tfb"] = gr.friction_from_stress(tb)
    r["Tfb_lo"] = gr.friction_parts(tb, statics["lsm", ifs])
    if "ewss" in fd:
        r["ewss"] = gr.friction_from_stress(fd["ewss"])  # accumulated from the start: N m s
    if step % 24 == 0 and len(fd.get("u", {})) == len(bc.LEVELS) == len(fd.get("v", {})):
        p = np.array(bc.LEVELS) * 100.0
        u, v = (np.stack([fd[name][lev] for lev in bc.LEVELS]) for name in ("u", "v"))
        r["Mr"] = gr.rel_aam(u, p, sp)
        r["Fuv"] = gr.eq_uv_flux(u, v, p, sp)
        z, gh = fd.get("z", {}).get(500), fd.get("gh", {}).get(500)
        if z is not None or gh is not None:
            r["z500"] = gr.coarse15(gh if gh is not None else z / bc.G).astype(np.float32)
    return r


def process_cycle(date: str, out: Path) -> None:
    out_path = out / f"{date}.npz"
    if out_path.exists():
        print(f"{date}: exists, skipped")
        return
    start = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:]}")
    res, oro, grids, statics, missing = {}, {}, {}, {}, []
    t0 = time.time()

    def work(group, step):
        try:
            return group, step, fetch_step(date, group, step), None
        except Exception as ex:  # noqa: BLE001  a step that cannot be read is recorded, and the cycle goes on
            return group, step, None, str(ex)[:200]

    def results():
        with ThreadPoolExecutor(max_workers=len(GROUPS)) as ex:
            nxt = [ex.submit(work, g, STEPS[0]) for g in GROUPS]
            for i in range(len(STEPS)):
                cur = nxt
                if i + 1 < len(STEPS):  # the next step is fetched while this one is reduced
                    nxt = [ex.submit(work, g, STEPS[i + 1]) for g in GROUPS]
                for f in cur:
                    yield f.result()

    for group, step, msgs, err in results():
        if msgs is None:
            missing.append([group, step, err])
            continue
        model, ifs = GROUPS[group][0], GROUPS[group][4]
        month = int((start + np.timedelta64(step, "h")).astype("datetime64[M]").astype(int) % 12 + 1)
        for run, fd in by_run(group, msgs).items():
            if model not in grids:
                grids[model] = bc.Grid(*fd["_grid"])
            if step == 0 and group in STATIC and "zsfc" in fd:
                oro[model] = fd["zsfc"] / bc.G
            res[run, step] = reduce_run(grids[model], fd, oro.get(model), step, month, ifs, statics)
        if step % 60 == 0 and group == "aifs-single":
            print(f"  {date} step {step}: {time.time() - t0:.0f} s, {STATS['bytes'] / 1e9:.1f} GB so far", flush=True)
    runs = sorted({r for r, _ in res})
    pack = {}
    for run in runs:
        for var, n in (
            ("MO", 3),
            ("mass", 3),
            ("Tm", 3),
            ("Tfb", 3),
            ("Tfb_lo", 6),
            ("ewss", 3),
            ("Mr", 3),
            ("Fuv", 1),
        ):
            arr = np.full((len(STEPS), n), np.nan)
            for i, s in enumerate(STEPS):
                x = res.get((run, s), {}).get(var)
                if x is not None:
                    arr[i] = x
            pack[f"{run}|{var}"] = arr
        zz = np.full((16, 121, 240), np.nan, np.float32)
        for i, s in enumerate(range(0, 361, 24)):
            x = res.get((run, s), {}).get("z500")
            if x is not None:
                zz[i] = x
        pack[f"{run}|z500"] = zz
    meta = dict(
        date=date,
        missing=missing,
        runs=runs,
        oro_mean={k: float(np.mean(v)) for k, v in oro.items()},
        seconds=time.time() - t0,
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, steps=np.array(STEPS), meta=json.dumps(meta), **pack)
    print(
        f"{date}: {len(runs)} runs, orography of {sorted(oro)}, {len(missing)} step-groups missing, "
        f"{meta['seconds']:.0f} s, {STATS['bytes'] / 1e9:.1f} GB in all",
        flush=True,
    )
    for g, s, err in missing[:6]:
        print(f"    missing {g} +{s} h: {err}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="+", help="00 UTC cycles, YYYYMMDD")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for d in a.dates:
        process_cycle(d, Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
