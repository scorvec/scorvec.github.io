#!/usr/bin/env python3
"""GOES-East full-disc true colour and lightning for goes.html, as a tile pyramid on the satellite's own fixed grid.

One scan (10 min) of the ABI Level 1b radiances from NOAA's open data on AWS (noaa-goes19): band 2 (0.64 um, 0.5 km), bands
1 and 3 (0.47 and 0.86 um, 1 km) and band 13 (10.3 um, 2 km) for the night side.

THE GRID. The 0.5 km disc is 21,696 pixels across = 32 x 678, and 678 = 3 x 226, the files' own HDF5 chunk. So the pyramid is
six levels of 678-pixel tiles, 32 x 32 down to one tile holding the whole disc, with no resampling and no partial tiles.

WHAT KEEPS THE TILES SMALL
  - AVIF with 4:2:0 chroma: only band 2 is 0.5 km, so the colour planes at half the resolution lose nothing measured.
  - Tiles off the Earth are never written, and tiles wholly in the night (infrared, 2 km) stop at the 2 km level. The
    manifest carries one bit per tile, so the page asks for no file that does not exist.
The tiles are named .bin: the store's pull zone lets other sites read that extension, and not .avif.

THE COLOUR. Reflectance over the cosine of the solar zenith angle; a single-scattering Rayleigh term removed (less of it
over bright cloud, which has little air above); ABI has no green band, so green = 0.45 red + 0.10 near-infrared + 0.45
blue (Bah et al. 2018, doi:10.1029/2018EA000379); the 1 km bands sharpened by band 2 over its own 2 x 2 mean.

LIGHTNING. GLM Level 2 flashes of the ten minutes up to the scan's end. GLM reports positions on an ellipsoid at about
cloud-top height; they are projected back from it, which puts a flash on the cloud the image shows. Record: x, y
(uint16, 0.5 km pixels), age (uint8, 1/255 of ten minutes), size (uint8, square root of the area, km).

    python scripts/goes/disc.py --at 2026-12-23T16:40 --out assets/goes
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, UTC
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from grid import LTG_A, LTG_B, N, TILE, STEP, X0, project, unproject

S3 = "https://noaa-goes19.s3.amazonaws.com/"
BANDS = (1, 2, 3, 13)
Z = 5  # the 0.5 km level: 2**Z tiles across
Z_IR = 3  # the 2 km level, where the infrared's own detail ends
BLOCK = 4 * TILE  # one worker's square: 4 x 4 tiles of level 5, one of level 3
TAU = {1: 0.184, 2: 0.0526, 3: 0.0155}  # Rayleigh optical depth at the band centres (Bodhaine et al. 1999)
SPAN = 600  # s of lightning


def fetch(url: str, dst: Path | None = None) -> bytes | None:
    for k in range(4):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "goes-viewer/1.0"}), timeout=120
            ) as r:
                body = r.read()
            if dst is None:
                return body
            dst.write_bytes(body)
            return None
        except OSError as e:
            if k == 3:
                raise
            print(f"  retry {url.rsplit('/', 1)[-1]}: {e}", flush=True)
            time.sleep(3 * (k + 1))
    return None


def keys(prefix: str) -> list[str]:
    return re.findall(r"<Key>([^<]+)</Key>", fetch(f"{S3}?list-type=2&prefix={prefix}").decode())


def stamp(key: str, which: str = "s") -> datetime:
    return datetime.strptime(re.search(rf"_{which}(\d{{13}})", key)[1], "%Y%j%H%M%S").replace(tzinfo=UTC)


def newest_scan(at: datetime) -> dict[int, str]:
    """band -> key of the newest scan starting no later than `at` that has every band."""
    have: dict[datetime, dict[int, str]] = {}
    for h in (at, at - timedelta(hours=1)):
        for b in BANDS:
            for k in keys(f"ABI-L1b-RadF/{h:%Y/%j/%H}/OR_ABI-L1b-RadF-M6C{b:02d}"):
                have.setdefault(stamp(k).replace(second=0), {})[b] = k
    whole = [t for t, v in have.items() if len(v) == len(BANDS) and t <= at]
    if not whole:
        raise SystemExit(f"no complete scan in the two hours to {at:%Y-%m-%d %H:%M}Z")
    return have[max(whole)]


def sun(t: datetime) -> tuple[float, float]:
    """Declination and Greenwich hour angle of the sun in radians (Astronomical Almanac, 0.01 deg)."""
    d = (t - datetime(2000, 1, 1, 12, tzinfo=UTC)).total_seconds() / 86400
    g = math.radians(357.529 + 0.98560028 * d)
    lam = math.radians(280.459 + 0.98564736 * d + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 3.6e-7 * d)
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    return math.asin(math.sin(eps) * math.sin(lam)), math.radians(280.46061837 + 360.98564736629 * d) - ra


def geometry(t: datetime) -> dict[str, np.ndarray]:
    """On a lattice of every 32nd pixel: the cosine of the solar zenith angle, and each band's Rayleigh reflectance."""
    i = np.arange(0, N + 1, 32)
    lon, lat, muv = unproject(*np.meshgrid(i, i))
    dec, gha = sun(t)
    ha = gha + lon
    mu0 = np.sin(lat) * math.sin(dec) + np.cos(lat) * math.cos(dec) * np.cos(ha)
    sat = np.stack(
        [np.cos(lat) * np.cos(lon - math.radians(-75)), np.cos(lat) * np.sin(lon - math.radians(-75)), np.sin(lat)]
    )
    view = np.stack([np.full_like(lon, 42164160.0), np.zeros_like(lon), np.zeros_like(lon)]) - 6371000 * sat
    view /= np.linalg.norm(view, axis=0)
    h = -(gha + math.radians(-75))
    s = np.array([math.cos(dec) * math.cos(h), math.cos(dec) * math.sin(h), math.sin(dec)])
    phase = 0.75 * (1 + np.einsum("i,ijk->jk", s, view) ** 2)  # the scattering angle's cosine enters squared
    a, b = np.clip(mu0, 0.06, 1), np.clip(muv, 0.06, 1)
    out = {"mu0": mu0.astype("f4")}
    for band, tau in TAU.items():
        out[f"r{band}"] = (phase / (4 * (a + b)) * (1 - np.exp(-tau * (1 / a + 1 / b)))).astype("f4")
    return out


def on_block(a: np.ndarray, y: int, x: int, step: int) -> np.ndarray:
    """The lattice, bilinear, at the centres of the `step`-pixel cells of the block at (y, x)."""
    c = np.arange(BLOCK // step) * step + (step - 1) / 2
    j, i = (y + c) / 32, (x + c) / 32
    j0, i0 = j.astype(int), i.astype(int)
    fj, fi = (j - j0).astype("f4")[:, None], (i - i0).astype("f4")
    top = a[j0][:, i0] * (1 - fi) + a[j0][:, i0 + 1] * fi
    bot = a[j0 + 1][:, i0] * (1 - fi) + a[j0 + 1][:, i0 + 1] * fi
    return top * (1 - fj) + bot * fj


def halve(a: np.ndarray) -> np.ndarray:
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def twice(a: np.ndarray) -> np.ndarray:
    return a.repeat(2, 0).repeat(2, 1)


def radiance(path: str, y: int, x: int, km: int, pad: int = 0) -> tuple[np.ndarray, dict[str, float]]:
    """Radiance of the block from the file whose pixels are `km` 0.5 km pixels wide; NaN where there is none."""
    with h5py.File(path) as f:
        d = f["Rad"]
        n, m = BLOCK // km, N // km
        j0, i0 = y // km - pad, x // km - pad
        rows = np.clip(np.arange(j0, j0 + n + 2 * pad), 0, m - 1)
        cols = np.clip(np.arange(i0, i0 + n + 2 * pad), 0, m - 1)
        raw = d[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1][rows - rows[0]][:, cols - cols[0]].astype("u2")
        a = raw * np.float32(d.attrs["scale_factor"][0]) + np.float32(d.attrs["add_offset"][0])
        a[raw == np.uint16(d.attrs["_FillValue"][0])] = np.nan
        names = (
            ("planck_fk1", "planck_fk2", "planck_bc1", "planck_bc2") if km == 4 else ("kappa0",)
        )  # every file has both, unused ones as fill
        return a, {k: float(f[k][()]) for k in names}


def infrared(path: str, y: int, x: int) -> np.ndarray:
    """The night side's picture at 1 km: colder is brighter, over a dark blue ground."""
    rad, c = radiance(path, y, x, 4, pad=1)
    rad = np.where(np.isfinite(rad), np.maximum(rad, 0.01), 0.01)
    bt = (c["planck_fk2"] / np.log(c["planck_fk1"] / rad + 1) - c["planck_bc1"]) / c["planck_bc2"]
    g = np.clip((298 - bt) / 95, 0, 1).astype("f4")
    k = np.arange(BLOCK // 2) / 2 + 0.75  # bilinear, 2 km -> 1 km, with the one-pixel margin
    j0 = k.astype(int)
    f = (k - j0).astype("f4")
    g = g[j0] * (1 - f[:, None]) + g[j0 + 1] * f[:, None]
    g = g[:, j0] * (1 - f) + g[:, j0 + 1] * f
    return np.stack([0.035 + 0.87 * g, 0.055 + 0.87 * g, 0.115 + 0.83 * g], -1)


def tone(v: np.ndarray) -> np.ndarray:
    """Reflectance to display: a gamma curve that keeps the land's contrast and rolls off over bright cloud."""
    v = np.clip(v, 0, 1.25)
    return np.clip(1.035 * (v * (1 + v / 1.5625) / (1 + v)) ** (1 / 2.1) * 1.08, 0, 1)


def encode(a: np.ndarray, quality: int) -> bytes:
    o = io.BytesIO()
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype("u1"))
    im.save(o, "AVIF", quality=quality, subsampling="4:2:0", speed=7, max_threads=1)
    return o.getvalue()


def write_tiles(a: np.ndarray, z: int, y: int, x: int, out: Path, quality: int, want: np.ndarray | None) -> list:
    """Write the square `a`, whose corner is tile (y, x) of level z; `want` says which of its tiles hold any Earth."""
    done = []
    for j in range(a.shape[0] // TILE):
        for i in range(a.shape[1] // TILE):
            if want is not None and not want[j, i]:
                continue
            body = encode(a[j * TILE : (j + 1) * TILE, i * TILE : (i + 1) * TILE], quality)
            (out / f"{z}-{y + j}-{x + i}.bin").write_bytes(body)
            done.append((z, y + j, x + i, len(body)))
    return done


def any_in(mask: np.ndarray, n: int) -> np.ndarray:
    k = mask.shape[0] // n
    return mask.reshape(n, k, n, k).any((1, 3))


def block(job) -> tuple[int, int, np.ndarray | None, list]:
    """One 4 x 4-tile square: its tiles at levels 5, 4 and 3, and its level 3 picture for the levels above."""
    files, geo, y, x, out, quality = job
    c = np.arange(BLOCK // 2) * 2 + 0.5
    xs, ys = X0 + STEP * (x + c), -X0 - STEP * (y + c)
    earth = np.isfinite(project_mask(xs[None, :], ys[:, None]))
    if not earth.any():
        return y, x, None, []
    mu0 = on_block(geo["mu0"], y, x, 2)
    w = np.clip((mu0 + 0.01) / 0.16, 0, 1)  # day's share of the picture: none below the horizon, all from 81 deg up
    w = w * w * (3 - 2 * w)
    night = infrared(files[13], y, x)
    lit = (w > 0) & earth
    ty, tx = y // TILE, x // TILE
    done = []
    if not lit.any():
        one = np.where(earth[..., None], night, 0)
        z3 = halve(one)
        done += write_tiles(z3, Z_IR, ty // 4, tx // 4, out, quality, None)
        return y, x, z3.astype("f4"), done
    norm = 1 / np.clip(mu0, 0.08, 1)
    red, c2 = radiance(files[2], y, x, 1)
    blue, c1 = radiance(files[1], y, x, 2)
    nir, c3 = radiance(files[3], y, x, 2)
    red = np.nan_to_num(red * np.float32(c2["kappa0"]))
    r1 = halve(red)
    keep = 1 - 0.75 * np.clip((r1 * norm - 0.25) / 0.5, 0, 1)  # the air's share, less over bright cloud
    clean = {b: np.maximum(v * norm - geo_r * keep, 0.002) for b, v, geo_r in (
        (1, np.nan_to_num(blue * np.float32(c1["kappa0"])), on_block(geo["r1"], y, x, 2)),
        (2, r1, on_block(geo["r2"], y, x, 2)),
        (3, np.nan_to_num(nir * np.float32(c3["kappa0"])), on_block(geo["r3"], y, x, 2)),
    )}  # fmt: skip
    green = 0.45 * clean[2] + 0.10 * clean[3] + 0.45 * clean[1]
    ratio = np.clip((red + 0.004) / (twice(r1) + 0.004), 0.5, 2)
    w2, e2 = twice(w)[..., None], twice(earth)
    pic = np.empty((BLOCK, BLOCK, 3), "f4")
    for k, v in enumerate((clean[2], green, clean[1])):
        pic[..., k] = tone(twice(v) * ratio)
    pic = np.where(e2[..., None], pic * w2 + twice(night) * (1 - w2), 0)
    done += write_tiles(pic, Z, ty, tx, out, quality, any_in(lit, 4))
    pic = halve(pic)
    done += write_tiles(pic, Z - 1, ty // 2, tx // 2, out, quality, any_in(lit, 2))
    pic = halve(pic)
    done += write_tiles(pic, Z_IR, ty // 4, tx // 4, out, quality, None)
    return y, x, pic, done


def project_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Finite where the line of sight meets the Earth."""
    from grid import A, B, H

    cx, cy, sx, sy = np.cos(x), np.cos(y), np.sin(x), np.sin(y)
    a = sx**2 + cx**2 * (cy**2 + (A / B) ** 2 * sy**2)
    disc = (H * cx * cy) ** 2 - a * (H * H - A * A)
    return np.where(disc >= 0, 0.0, np.nan)


def lightning(end: datetime, out: Path) -> int:
    start = end - timedelta(seconds=SPAN)
    names = [k for h in sorted({f"{t:%Y/%j/%H}" for t in (start, end)}) for k in keys(f"GLM-L2-LCFA/{h}/")]
    names = [k for k in names if start - timedelta(seconds=20) < stamp(k) < end]
    parts = []
    with ThreadPoolExecutor(8) as ex:
        bodies = list(ex.map(lambda k: fetch(S3 + k), names))
    for key, body in zip(names, bodies, strict=True):
        with h5py.File(io.BytesIO(body)) as f:
            if not f["flash_lat"].shape or not f["flash_lat"].shape[0]:
                continue
            area = f["flash_area"]
            km2 = (area[:].astype("u2") * area.attrs["scale_factor"][0] + area.attrs["add_offset"][0]) / 1e6
            age = (end - stamp(key)).total_seconds() - 10  # the file's middle: 20 s of flashes in each
            good = f["flash_quality_flag"][:] == 0
            parts.append(np.stack([f["flash_lon"][:], f["flash_lat"][:], np.full(km2.shape, age), km2])[:, good])
    lon, lat, age, km2 = np.concatenate(parts, 1) if parts else np.empty((4, 0))
    i, j, seen = project(np.radians(lon), np.radians(lat), LTG_A, LTG_B)
    keep = seen & (age >= -10) & (age <= SPAN)
    rec = np.zeros(int(keep.sum()), [("x", "<u2"), ("y", "<u2"), ("age", "u1"), ("size", "u1")])
    rec["x"], rec["y"] = np.rint(i[keep]), np.rint(j[keep])
    rec["age"] = np.clip(age[keep] / SPAN * 255, 0, 255)
    rec["size"] = np.clip(np.sqrt(km2[keep]), 0, 255)
    rec = rec[np.argsort(-rec["age"].astype(int), kind="stable")]  # the newest drawn last
    (out / "glm.bin").write_bytes(rec.tobytes())
    print(f"lightning: {len(names)} files, {len(rec)} flashes, {rec.nbytes / 1e3:.0f} kB", flush=True)
    return len(rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--at", default="", help="newest scan starting by this UTC time (default: now)")
    ap.add_argument("--out", type=Path, default=Path("assets/goes"))
    ap.add_argument("--raw", type=Path, default=Path("goes_raw"))
    ap.add_argument("--quality", type=int, default=58)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    at = datetime.fromisoformat(a.at).replace(tzinfo=UTC) if a.at else datetime.now(UTC)
    t0 = time.time()
    scan = newest_scan(at)
    a.raw.mkdir(parents=True, exist_ok=True)
    files = {b: str(a.raw / f"C{b:02d}.nc") for b in BANDS}
    with ThreadPoolExecutor(len(BANDS)) as ex:
        list(ex.map(lambda b: fetch(S3 + scan[b], Path(files[b])), BANDS))
    start, end = stamp(scan[2]), stamp(scan[2], "e")
    print(f"scan {start:%Y-%m-%d %H:%M:%S}Z: fetched in {time.time() - t0:.0f} s", flush=True)
    name = f"{start:%Y%m%d%H%M}"
    out = a.out / name
    out.mkdir(parents=True, exist_ok=True)
    geo = geometry(start + (end - start) / 2)
    tiles, disc = [], np.zeros((8 * TILE, 8 * TILE, 3), "f4")
    jobs = [(files, geo, y, x, out, a.quality) for y in range(0, N, BLOCK) for x in range(0, N, BLOCK)]
    with ProcessPoolExecutor(a.workers) as ex:
        for y, x, z3, done in ex.map(block, jobs):
            tiles += done
            if z3 is not None:
                disc[y // 4 : y // 4 + TILE, x // 4 : x // 4 + TILE] = z3
    for z in (2, 1, 0):
        disc = halve(disc)
        n = 2**z
        want = any_in(disc.any(-1), n) if n > 1 else None
        tiles += write_tiles(disc, z, 0, 0, out, a.quality, want)
    small = io.BytesIO()
    Image.fromarray((disc * 255).astype("u1")).resize((113, 113), Image.LANCZOS).save(small, "WEBP", quality=50)
    levels = []
    for z in range(Z + 1):
        bits = np.zeros(4**z, "u1")
        mine = [t for t in tiles if t[0] == z]
        bits[[j * 2**z + i for _, j, i, _ in mine]] = 1
        levels.append(base64.b64encode(np.packbits(bits).tobytes()).decode())
        size = sum(t[3] for t in mine)
        print(
            f"level {z}: {len(mine)} tiles, {size / 1e6:.2f} MB, {size / max(len(mine), 1) / 1e3:.0f} kB each",
            flush=True,
        )
    flashes = lightning(end, out)
    frame = dict(
        id=name, start=f"{start:%Y-%m-%dT%H:%M:%SZ}", end=f"{end:%Y-%m-%dT%H:%M:%SZ}", tiles=levels, flashes=flashes
    )
    frame["preview"] = "data:image/webp;base64," + base64.b64encode(small.getvalue()).decode()
    (a.out / "latest.json").write_text(json.dumps(dict(frames=[frame]), separators=(",", ":")))
    print(f"{len(tiles)} tiles, {sum(t[3] for t in tiles) / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
