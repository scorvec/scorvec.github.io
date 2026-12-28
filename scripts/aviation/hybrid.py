#!/usr/bin/env python3
"""The turbulence forecast over the United States from two models: the IFS of expected.py and the HRRR on its own levels.

THE BLEND. Every index of the IFS (0.25 degrees) and FINE of the HRRR (3 km, levels that follow the ground), as ranks in
one logistic fit to what airliners measured in two winters, 3 to 12 hours ahead. The HRRR's are the largest within 15 km
and 300 m, as in scripts/turbulence/hrrr_cases.py; a layer has the roughest of the flight levels FLS in it. The blend
counts as the share of the sky over the HRRR's own area, at that height, that looks at least as rough.

    python scripts/aviation/hybrid.py fit --ifs DIR --hrrr DIR          blend_us.json, beside this file
    python scripts/aviation/hybrid.py sample OUT --part 0 8             the blend at random places of winter hours
    python scripts/aviation/hybrid.py sky OUT                           and from those, how much of the sky is as rough
    python scripts/aviation/hybrid.py hours OUT                         OUT/us/<hour>.png, those not there yet

The picture holds the layers of expected.py one under another, north up, on the grid LAT, LON: -log10(share) x STEPS,
at least 1, and 0 outside the HRRR's area.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import expected as E  # first: it puts scripts/turbulence on the path
import cases as C  # isort: skip
import hrrr_cases as H
import hrrr_maps as M
import numpy as np
import reports as R
from gdps_turb import logistic, pressure
from indices import KAPPA, RD, G
from scipy.ndimage import map_coordinates, maximum_filter

BLEND = E.HERE / "blend_us.json"
FINE = ("tke", "ri", "ti1", "vws", "def")
FLS = np.arange(190, 440, 20)
LAT, LON = np.linspace(53.5, 20.5, 331), np.linspace(-136, -59, 771)
WINTERS = [t for y in (2024, 2025) for t in range(E.stamp(y, 11, 15), E.stamp(y + 1, 4, 15), C.STEP)]
MANY = 64  # hours of them the sky is taken from


def matched(ifs, hrrr):
    """The reports both models have, clear of storms: their kind, weight and the ranks of the indices, the IFS's first."""
    import score as S

    one, two = (S.load(d, (E.LOWEST, 600)) for d in (ifs, hrrr))
    keys = [
        list(map(tuple, np.column_stack([np.round(d[n], 3) for n in ("kind", "time", "lat", "lon", "alt", "value")])))
        for d in (one[0], two[0])
    ]
    where = {t: i for i, t in enumerate(keys[1])}
    a, b = np.array([(i, where[t]) for i, t in enumerate(keys[0]) if t in where]).T
    fair = S.clear(one[0])[1][a] & S.clear(two[0])[1][b]
    a, b = a[fair], b[fair]
    pick = [two[1].index(f"{n}_max") for n in FINE]
    return one[0]["kind"][a], one[0]["weight"][a], one[1], np.hstack([one[2][a], two[2][b][:, pick]])


def table(folder, names):
    """The quantiles of the winters' air (index, layer, QUANTILES) for the ranks; not a number where a layer has none."""
    got = [np.load(f) for f in sorted(folder.glob("**/part*.npz"))]
    index = [str(c)[2:] for c in got[0]["columns"] if str(c).startswith("i_")]
    points = np.concatenate([g["points"] for g in got], axis=-1)[[index.index(n) for n in names]]
    return np.moveaxis(np.nanquantile(np.where(np.isfinite(points), points, np.nan), E.QUANTILES, axis=-1), 0, -1)


def fit(ifs, hrrr):
    kind, weight, index, x = matched(ifs, hrrr)
    rng = np.random.default_rng(0)
    rough, flights = np.flatnonzero(kind == 2), np.flatnonzero(kind == 3)
    rough = rng.choice(rough, min(4000, rough.size), replace=False)
    flights = rng.choice(flights, 4 * rough.size, p=weight[flights] / weight[flights].sum())
    q = np.concatenate([rough, flights])
    b = logistic(x[q], np.repeat([1.0, 0.0], [rough.size, flights.size]))[1]
    fine = table(hrrr, [f"{n}_max" for n in FINE])
    E.written(
        dict(index=index, mean=x[q].mean(0), sd=x[q].std(0) + 1e-9, weights=b, table=table(ifs, index), fine=fine),
        BLEND,
    )


def held():
    return {k: v if k == "index" else np.array(v) for k, v in json.loads(BLEND.read_text()).items()}


def halves(blend):
    """The blend's two parts, (mean, sd, weights with the constant first), whose totals add up."""
    n = len(blend["index"])
    w = blend["weights"]
    return (
        (blend["mean"][:n], blend["sd"][:n], w[: n + 1]),
        (blend["mean"][n:], blend["sd"][n:], np.concatenate([[0.0], w[n + 1 :]])),
    )


def read(valid, pool):
    """The HRRR's hour on its levels round the flight levels: u, v, z, t, tke, p, theta (level, y, x)."""
    url, _, parts = H.listed(valid, E.AHEAD)
    spans = dict(parts)

    def field(at):
        return H.decode(C.get(url, spans[at]))

    ps, zs = pool.map(field, [("ps", None), ("zs", None)])
    z, t = (np.stack(list(pool.map(field, [(n, k) for k in range(H.LEVELS)]))) for n in "zt")
    p, lp, below, tb = np.empty_like(z), np.log(ps), zs, t[0]
    for k in range(H.LEVELS):
        lp = lp - G * (z[k] - below) / (RD * 0.5 * (t[k] + tb))
        below, tb = z[k], t[k]
        p[k] = np.exp(lp)
    low = max(int(np.flatnonzero((p > pressure(30.48 * FLS[0] - 2 * H.REACH)).all(axis=(1, 2)))[-1]) - 1, 0)
    f = {n: np.stack(list(pool.map(field, [(n, k) for k in range(low, H.LEVELS)]))) for n in ("u", "v", "tke")}
    z, t, p = z[low:], t[low:], p[low:]
    return f | dict(z=z, p=p, theta=t * (1e5 / p) ** KAPPA)


def fine_part(f, half, tables, pool):
    """The HRRR's part of the total in every layer of expected.py on the thinned grid -> (layer, y, x)."""
    n, near = len(f["z"]), 2 * H.NEAR + 1

    def level(k):
        s = slice(k - 1, k + 2)
        got = H.local(f["u"][s], f["v"][s], np.zeros_like(f["u"][s]), f["z"][s], f["theta"][s], f["tke"][s])
        return np.stack([M.thin(maximum_filter(got[q][0], near, mode="nearest")) for q in FINE], axis=-1)

    top = np.stack(list(pool.map(level, range(1, n - 1))))
    z, lp = M.thin(f["z"]), -np.log(M.thin(f["p"]))
    edges = E.edges()
    out = np.full((len(edges) - 1, *z.shape[1:]), -np.inf, np.float32)
    for fl in FLS:
        h = M.across(z, lp, -np.log(pressure(30.48 * fl)))
        away = np.abs(z[1:-1] - h)
        on = (away <= H.REACH) | (away == away.min(axis=0))
        v = np.where(on[..., None], top, -np.inf).max(axis=0)
        band = np.minimum(h // H.BAND, H.BANDS - 1).astype(int)
        k = int(np.searchsorted(edges, fl, side="right")) - 1
        for b in np.unique(band):
            m = band == b
            out[k][m] = np.maximum(out[k][m], E.total(v[m], tables[:, b], half))
    return out


def cells():
    """The HRRR's thinned cell nearest each place of the grid, and whether its boxes lie wholly inside."""
    lat, lon = np.meshgrid(LAT, LON, indexing="ij")
    j, i = H.cell(lat, lon)
    j, i = (np.clip(np.round(a / M.THIN).astype(int), 0, -(-n // M.THIN) - 1) for a, n in ((j, H.NY), (i, H.NX)))
    return j, i, H.inside(lat, lon)


def both(valid, blend):
    """The blend's total over the grid (layer, lat, lon), the same of the IFS's own blend, and the area."""
    coarse, fine = halves(blend)
    own = E.held()
    _, lat, lon, _, v = E.air(valid, blend)
    at = np.meshgrid((LAT - lat[0]) / (lat[1] - lat[0]), (LON - lon[0]) % 360 / (lon[1] - lon[0]), indexing="ij")

    def spread(tables, part):
        return np.stack(
            [map_coordinates(E.total(a, tables[:, k], part), at, order=1, mode="grid-wrap") for k, a in enumerate(v)]
        )

    j, i, area = cells()
    with ThreadPoolExecutor(12) as pool:
        f = read(valid, pool)
    with ThreadPoolExecutor(2) as pool:
        part = fine_part(f, fine, blend["fine"], pool)
    return spread(blend["table"], coarse) + part[:, j, i], spread(own["table"], (own["mean"], own["sd"], own["weights"])), area  # fmt: skip


def sample(out, part, blend):
    """Both blends at random places of this part's hours -> OUT/sample<part>.npz (blend, layer, place, hour)."""
    pick = np.random.default_rng(3).choice(WINTERS, MANY, replace=False)[part[0] :: part[1]]
    got = []
    for valid in map(int, pick):
        try:
            us, ifs, area = both(valid, blend)
        except (RuntimeError, AssertionError, OSError) as err:
            print(f"  {valid}: {err}", flush=True)
            continue
        chance = (area * np.cos(np.deg2rad(LAT))[:, None]).ravel()
        q = np.random.default_rng(valid).choice(chance.size, E.PLACES, p=chance / chance.sum())
        got.append(np.stack([a.reshape(len(a), -1)[:, q] for a in (us, ifs)]))
        print(f"{valid} read", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"sample{part[0]}.npz", got=np.stack(got, axis=-1).astype(np.float32))


def sky(out, blend):
    got = np.concatenate([np.load(f)["got"] for f in sorted(out.glob("**/sample*.npz"))], axis=-1)
    print(f"{got.shape[-1]} of {MANY} hours")
    if got.shape[-1] < 0.8 * MANY:
        raise SystemExit("too few hours")
    blend["sky"], blend["sky_ifs"] = (np.quantile(a.reshape(len(a), -1), E.QUANTILES, axis=1).T for a in got)
    E.written(blend, BLEND)
    each = [np.mean([np.interp(got[0, k, :, h], s, E.QUANTILES) >= 1 - E.FLAG for k, s in enumerate(blend["sky"])]) for h in range(got.shape[-1])]  # fmt: skip
    print("share flagged by hour, 5th and 95th of 100:", np.percentile(each, [5, 95]).round(3))


def share(picture):
    """A picture's share of the sky as rough (layer, lat, lon), 1 outside the area, and the area."""
    a = picture.reshape(-1, LAT.size, LON.size)
    return 10 ** (-a / E.STEPS), a[0] > 0


def hour(out, valid, blend):
    from PIL import Image

    us, _, area = both(valid, blend)
    got = np.stack([1 - np.interp(a, s, E.QUANTILES, left=0.0) for a, s in zip(us, blend["sky"])])
    picture = np.where(area, np.clip(-np.log10(np.maximum(got, 1e-4)) * E.STEPS, 1, 255), 0)
    f = out / "us" / f"{R.hour_of(valid)}.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(picture).round().astype(np.uint8)).save(f, optimize=True)
    print(f"{f.stem}: {np.mean(got[:, area] <= E.FLAG):.3f} of the sky flagged", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("fit", "sample", "sky", "hours"))
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--ifs", type=Path)
    ap.add_argument("--hrrr", type=Path)
    ap.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    a = ap.parse_args()
    if a.what == "fit":
        fit(a.ifs, a.hrrr)
        return 0
    if a.what == "sample":
        sample(a.out, a.part, held())
        return 0
    if a.what == "sky":
        sky(a.out, held())
        return 0
    last = int(dt.datetime.now(dt.UTC).timestamp() + C.WITHIN) // C.STEP * C.STEP
    for valid in range(last, last - 3600 * R.KEEP_H, -C.STEP):
        if not (a.out / "us" / f"{R.hour_of(valid)}.png").exists():
            try:
                hour(a.out, valid, held())
            except (RuntimeError, AssertionError, OSError) as err:
                print(f"::warning::two-model turbulence, {valid}: {err}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
