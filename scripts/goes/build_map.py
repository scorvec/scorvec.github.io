#!/usr/bin/env python3
"""The map over the GOES-East disc for goes.html: coastlines, lakes, borders, states and place names, already projected.

Natural Earth 10m (public domain) is put on the satellite's fixed grid here, so the page projects nothing. Two files of
lines: map0.bin, simplified for the whole disc and drawn first, and map1.bin, at the image's full resolution, asked for
only once the view is zoomed in. Lines are cut into an 8 x 8 grid of cells, so the page draws the cells in view.

Lines file: uint32 length of a JSON header, the header {cells: [[layer, cell, byte offset, points, lines], ...]}, then for
each entry its lines, each a point count followed by the points as steps from the one before, all as LEB128 varints, the
steps zigzag-coded, in half pixels (0.25 km).
places.json: [name, x, y, rank, kind, big], the most important first; rank is the web-map zoom it is named from, kind 0
country, 1 capital, 2 city; big: a million people or more.
basins.bin, basins.json: the hydropower basins of Central and South America, a layer of their own (hydro_basins.json:
each the HydroBASINS units that drain to its dam). Lines as above; names as [name, x, y, rank].

    python scripts/goes/build_map.py --out assets/goes/map
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from build_geo import NE, get, simplify

from grid import N, project

CELLS = 8
LAYERS = (("coast", "ne_10m_coastline"), ("coast", "ne_10m_lakes"), ("border", "ne_10m_admin_0_boundary_lines_land"),
          ("state", "ne_10m_admin_1_states_provinces_lines"))  # fmt: skip
NAMES = ("coast", "border", "state", "basin")
SIZES = (5e6, 2e6, 1e6, 5e5, 2e5, 1e5, 5e4)  # people for a city to be named from web-map zoom 2, 3, 4 ...
STATES = {"USA", "CAN", "MEX", "BRA", "ARG"}


def rings(g):
    t, c = g["type"], g["coordinates"]
    if t == "LineString":
        return [c]
    if t in ("MultiLineString", "Polygon"):
        return c
    return [r for p in c for r in p]


def lines_on_disc(name: str, source: str) -> list[np.ndarray]:
    out = []
    for f in get(NE.format(source))["features"]:
        p = f["properties"]
        if source.endswith("lakes") and p.get("scalerank", 9) > 5:
            continue
        if name == "state" and p.get("ADM0_A3", p.get("adm0_a3")) not in STATES:
            continue
        for r in rings(f["geometry"]):
            a = np.radians(np.array(r, float)[:, :2])
            x, y, seen = project(a[:, 0], a[:, 1])
            cut = np.flatnonzero(np.diff(seen.astype(int))) + 1
            for part, ok in zip(np.split(np.stack([x, y], 1), cut), np.split(seen, cut), strict=True):
                if ok[0] and len(part) > 1:
                    out.append(part)
    return out


def varint(n: int, buf: bytearray) -> None:
    while n > 127:
        buf.append(n & 127 | 128)
        n >>= 7
    buf.append(n)


def pack(layers: dict[str, list[np.ndarray]], tol: float, least: float, dst: Path) -> None:
    cells: dict[tuple[int, int], list] = {}
    size = N / CELLS
    for name, lines in layers.items():
        for ln in lines:
            if np.ptp(ln, axis=0).max() < least:
                continue
            pts = [(round(x * 2), round(y * 2)) for x, y in simplify([tuple(p) for p in ln.tolist()], tol)]
            pts = [p for p, _ in itertools.groupby(pts)]
            run, at = [], None
            for a, b in itertools.pairwise(pts):  # a segment belongs to the cell of its middle
                c = int(min((a[1] + b[1]) / 4 // size, CELLS - 1) * CELLS + min((a[0] + b[0]) / 4 // size, CELLS - 1))
                if c != at:
                    if run:
                        cells.setdefault((NAMES.index(name), at), []).append(run)
                    run, at = [a], c
                run.append(b)
            if run:
                cells.setdefault((NAMES.index(name), at), []).append(run)
    head, body = [], bytearray()
    for (layer, c), runs in sorted(cells.items()):
        head.append([layer, c, len(body), sum(map(len, runs)), len(runs)])
        for run in runs:
            varint(len(run), body)
            px = py = 0
            for x, y in run:
                for d in (x - px, y - py):
                    varint(d * 2 if d >= 0 else -d * 2 - 1, body)
                px, py = x, y
    h = json.dumps(dict(cells=head), separators=(",", ":")).encode()
    dst.write_bytes(struct.pack("<I", len(h)) + h + body)
    print(f"{dst.name}: {sum(c[3] for c in head)} points, {dst.stat().st_size / 1e3:.0f} kB")


def basins() -> tuple[list[np.ndarray], list]:
    """Every basin's outline on the disc, and its name at the middle of it, the largest basins named first."""
    lines, names = [], []
    for b in json.loads((Path(__file__).parent / "hydro_basins.json").read_text())["basins"]:
        rings = []
        for r in b["rings"]:
            a = np.radians(np.array(r, float))
            rings.append(np.stack(project(a[:, 0], a[:, 1])[:2], 1))
        lines += rings
        x, y = middle(max(rings, key=len))
        names.append([b["name"], round(x), round(y), round(9 - math.log2(b["km2"] / 1000) / 2, 2)])
    return lines, sorted(names, key=lambda n: n[3])


def middle(ring: np.ndarray) -> np.ndarray:
    """The centre of a polygon's area."""
    x, y = ring.T
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    return np.array([((x + np.roll(x, -1)) * cross).sum(), ((y + np.roll(y, -1)) * cross).sum()]) / (3 * cross.sum())


def places() -> list:
    out = []
    for f in get(NE.format("ne_10m_admin_0_countries"))["features"]:
        p = f["properties"]
        if p["TYPE"] in ("Sovereign country", "Country", "Sovereignty", "Dependency", "Disputed"):
            out.append(
                [
                    {"United States of America": "United States"}.get(p["NAME"], p["NAME"]),
                    p["LABEL_X"],
                    p["LABEL_Y"],
                    p["MIN_LABEL"],
                    0,
                ]
            )
    for f in get(NE.format("ne_10m_populated_places"))["features"]:
        p = f["properties"]
        if p["NAME"] == "Vila Velha" and p["LATITUDE"] > 0:  # a hamlet in Amapa given its namesake's population
            continue
        kind = 1 if p["FEATURECLA"] == "Admin-0 capital" else 2
        by_size = next((z for z, least in enumerate(SIZES, 2) if p["POP_MAX"] >= least), 9)
        # a place in empty country shows sooner than its size alone would let it (Natural Earth's own rank)
        rank = min(by_size, p["MIN_ZOOM"] + 1.7, 3.5 if kind == 1 else 99) - min(p["POP_MAX"], 3e7) / 3.1e7
        out.append(
            [" ".join(p["NAME"].split()), *f["geometry"]["coordinates"][:2], rank, kind, int(p["POP_MAX"] >= 1e6)]
        )
    a = np.radians(np.array([[r[1], r[2]] for r in out], float))
    x, y, seen = project(a[:, 0], a[:, 1])
    rows = [
        [r[0], round(float(i)), round(float(j)), round(r[3], 2), *r[4:]]
        for r, i, j, s in zip(out, x, y, seen, strict=True)
        if s
    ]
    return sorted(rows, key=lambda r: r[3] - (3 if r[4] == 0 else 0))  # a country before the cities in it


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("assets/goes/map"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    layers: dict[str, list[np.ndarray]] = {}
    for name, source in LAYERS:
        layers.setdefault(name, []).extend(lines_on_disc(name, source))
    pack(layers, 5.0, 24, a.out / "map0.bin")
    pack(layers, 0.6, 2, a.out / "map1.bin")
    lines, names = basins()
    pack({"basin": lines}, 1.2, 2, a.out / "basins.bin")
    (a.out / "basins.json").write_text(json.dumps(names, separators=(",", ":"), ensure_ascii=False))
    rows = places()
    (a.out / "places.json").write_text(json.dumps(rows, separators=(",", ":"), ensure_ascii=False))
    print(f"places.json: {len(rows)} names, {(a.out / 'places.json').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
