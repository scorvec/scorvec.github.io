"""Shared pieces of the snow monitor (snow.html): the grids, the readers and the regions.

IMS  NOAA/USNIC Interactive Multisensor Snow and Ice Mapping System, the 4 km Northern Hemisphere analysis valid at
     00 UTC of the date in the file name (NSIDC G02156). Each 6 x 6 block of 4 km cells becomes one 24 km cell holding
     the share of its land that is snow-covered; a block that is less than half land is not land.
ERA5 the reanalysis' snow depth (water equivalent) and snow density at 00 UTC from the ARCO-ERA5 store on Google
     Cloud (anonymous; ERA5T for the latest months), as depth in cm on a 0.5-degree grid (2 x 2 blocks of the
     0.25-degree points). Land is the store's land-sea mask >= 0.5; glaciers (ERA5 holds their snow at a fixed 10 m
     of water) are left out.
SNODAS NOAA/NWS NOHRSC's Snow Data Assimilation System over the contiguous US, 1 km (30"), the daily 06 UTC
     analysis (NSIDC G02158, masked), as 0.1-degree blocks (12 x 12 cells) holding the mean depth and the share of
     their cells with snow. Only the snow-depth file is read out of each day's tar, by HTTP range requests.
CMC  Environment and Climate Change Canada's Canadian Land Data Assimilation System (CaLDAS-NSRPS), the 00 UTC snow
     depth analysis on its 2.5 km rotated latitude-longitude grid (MSC open data, from ECCC's HPFX server, which keeps
     about 50 days), as 4 x 4 block means (about 10 km). It has no record yet to give a normal: it is shown as depth
     and as the change since the day before, and the blocks are kept in a monthly archive from the first day on.

A cell is snow-covered when at least half of it is: for IMS half of the block's land, for ERA5 a depth of 5 cm, where
ERA5's own snow-cover fraction (depth / 10 cm, capped at 1) reaches one half, for SNODAS half of the block's 1 km
cells with at least 2.5 cm (an inch, the US climatological snow-cover threshold).
"""

from __future__ import annotations

import functools
import gzip
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mjo" / "src"))
from doycal import doy366  # noqa: F401  (snowlib.doy366: 0..365 on a 366-slot calendar)

UA = "scorvec-snow/1.0 (+https://scorvec.com)"
IMS_URL = "https://noaadata.apps.nsidc.org/NOAA/G02156/4km/{y}/ims{y}{doy:03d}_00UTC_4km_v{v}.asc.gz"
IMS_VERSIONS = ("1.3", "1.2", "1.1")
IMS_N, IMS_BLOCK = 6144, 6
IMS_M = IMS_N // IMS_BLOCK  # 1024 cells of 24 km
IMS_HALF = 12288000.0  # m: the grid runs from -HALF to +HALF in x and y
IMS_PROJ = "+proj=stere +lat_0=90 +lat_ts=60 +lon_0=-80 +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m"
NOT_LAND = 255  # in the uint8 snow-share arrays

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ERA5_COVER_CM = 5.0  # depth at which ERA5's snow-cover fraction (depth / 10 cm) is one half
GLACIER_SWE = 9.0  # m of water: ERA5 glacier points hold 10 m
ERA5_MIN_ABS_LAT = 20.0  # the tropics' few snowy summits are left out

SNODAS_URL = "https://noaadata.apps.nsidc.org/NOAA/G02158/masked/{d:%Y}/{d:%m_%b}/SNODAS_{d:%Y%m%d}.tar"
SNODAS_NX, SNODAS_NY = 6935, 3351  # the masked grid, 30" cells from 124.7333W, 52.875N
SNODAS_X0, SNODAS_Y1, SNODAS_RES = -124.733333333333, 52.875, 1.0 / 120.0
SNODAS_BLOCK = 12
SNODAS_MX, SNODAS_MY = SNODAS_NX // SNODAS_BLOCK, SNODAS_NY // SNODAS_BLOCK  # 577 x 279 blocks of 0.1 degrees
SNODAS_SNOW_MM = 25  # a 1 km cell has snow from an inch
SNODAS_GLACIER_MM = 15000  # deeper cells are glaciers, where the model's snow builds up for years (to 32767): no data

CMC_URL = (
    "https://hpfx.collab.science.gc.ca/{d:%Y%m%d}/WXO-DD/model_nsrps-caldas/2.5km/00/"
    "{d:%Y%m%d}T00Z_MSC_NSRPS-CaLDAS_SnowDepth_Sfc_RLatLon0.0225_PT0H.nc"
)
CMC_BLOCK = 4  # 4 x 4 cells of 2.5 km
CMC_COVER_CM = 2.5  # snow-covered from an inch, as SNODAS
CMC_UNITS = {"m": 100.0, "cm": 1.0, "mm": 0.1}
CMC_MAX_CM = 3000.0  # deeper is a misread field (or a glacier the analysis carries)

WINDOW = 7  # days either side of the date in the day-of-year climatologies
REGIONS = ("nh", "na", "us", "eu", "sh")
REGION_NAME = {
    "nh": "Northern Hemisphere",
    "na": "North America",
    "us": "Contiguous US",
    "eu": "Eurasia",
    "sh": "Southern Hemisphere",
}

# Greenland, left out of every region: its ice sheet is snow-covered in every dataset and every day
_GREENLAND = np.array(
    [
        (-73, 78.5),
        (-66, 80.5),
        (-60, 82.2),
        (-30, 83.7),
        (-10, 82),
        (-10, 70),
        (-20, 64),
        (-40, 59),
        (-50, 60),
        (-56, 67),
        (-60, 75.5),
        (-73, 78.5),
    ],
    float,
)


def region_masks(lat, lon, us_valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Boolean masks of the regions for points at (lat, lon), lon in -180..180 or 0..360. The contiguous US is the
    land SNODAS covers: points whose SNODAS block is in us_valid (a (SNODAS_MY, SNODAS_MX) mask), when given."""
    from matplotlib.path import Path as MPath

    lat = np.asarray(lat, float)
    lon = (np.asarray(lon, float) + 180.0) % 360.0 - 180.0
    green = MPath(_GREENLAND).contains_points(np.c_[lon.ravel(), lat.ravel()]).reshape(lat.shape)
    nh = (lat >= ERA5_MIN_ABS_LAT) & ~green
    na = nh & (lon >= -170) & (lon <= -50)
    eu = nh & ((lon >= -25) | ((lon <= -168) & (lat >= 60)))
    out = {"nh": nh, "na": na, "eu": eu, "sh": (lat <= -ERA5_MIN_ABS_LAT) & (lat >= -60)}
    if us_valid is not None:
        step = SNODAS_BLOCK * SNODAS_RES
        i = np.floor((SNODAS_Y1 - lat) / step).astype(int)
        j = np.floor((lon - SNODAS_X0) / step).astype(int)
        inside = (i >= 0) & (i < SNODAS_MY) & (j >= 0) & (j < SNODAS_MX)
        us = np.zeros(lat.shape, bool)
        us[inside] = us_valid[i[inside], j[inside]]
        out["us"] = us
    return out


def window_mask(slots: np.ndarray, s: int, half: int = WINDOW) -> np.ndarray:
    """Which of the 366-calendar slots lie within `half` days of slot s (the calendar wraps at the year's end)."""
    d = np.abs(slots - s)
    return np.minimum(d, 366 - d) <= half


def extent_bands(ext: dict[str, np.ndarray], slots: np.ndarray, half: int, min_n: int = 10) -> dict:
    """Per region, the 10th, 50th and 90th percentiles of the extent (km2) for each of the 366 slots, from the values
    whose slots lie within `half` days of it; null where fewer than min_n."""
    out = {}
    for r, v in ext.items():
        q = []
        for s in range(366):
            x = v[window_mask(slots, s, half)]
            x = x[np.isfinite(x)]
            q.append(np.round(np.percentile(x, [10, 50, 90])).astype(int).tolist() if x.size >= min_n else None)
        out[r] = q
    return out


def fetch(url: str, tries: int = 5, timeout: int = 60) -> bytes | None:
    """The body at url, or None when the server says it is not there (404); other failures are retried."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
        time.sleep(5 * (k + 1))
    return None


# ── IMS ──────────────────────────────────────────────────────────────────────────────────────────────────────────


def ims_grid():
    """The 24 km cells' centres (x, y in m, rows from the top) and their lat, lon, and true area in km2."""
    from pyproj import Proj

    c = -IMS_HALF + IMS_BLOCK * 4000.0 * (np.arange(IMS_M) + 0.5)
    x, y = np.meshgrid(c, c[::-1])
    p = Proj(IMS_PROJ)
    lon, lat = p(x, y, inverse=True)
    area = (IMS_BLOCK * 4.0) ** 2 / p.get_factors(lon, lat).areal_scale
    return c, lat, lon, area


def ims_parse(raw: bytes) -> np.ndarray:
    """A 4 km ASCII file (gzip) as a 6144 x 6144 uint8 array with the north-up row order: the files hold one character
    per cell after a header whose length changed over the years, the first data row at the bottom of the grid."""
    lines = gzip.decompress(raw).splitlines()
    rows = [ln.rstrip()[:IMS_N] for ln in lines if len(ln.rstrip()) >= IMS_N][-IMS_N:]
    if len(rows) != IMS_N:
        raise ValueError(f"{len(rows)} data rows, expected {IMS_N}")
    a = np.frombuffer(b"".join(rows), np.uint8).reshape(IMS_N, IMS_N) - ord("0")
    if a.max() > 4:
        raise ValueError(f"unexpected value {a.max()}")
    return a[::-1]


def ims_share(a: np.ndarray) -> np.ndarray:
    """Snow share (0..100) of each 24 km block's land, NOT_LAND where the block is under half land."""
    b = a.reshape(IMS_M, IMS_BLOCK, IMS_M, IMS_BLOCK)
    snow = (b == 4).sum(axis=(1, 3))
    land = snow + (b == 2).sum(axis=(1, 3))
    out = np.full((IMS_M, IMS_M), NOT_LAND, np.uint8)
    ok = land * 2 >= IMS_BLOCK * IMS_BLOCK
    out[ok] = np.rint(100.0 * snow[ok] / land[ok]).astype(np.uint8)
    return out


@functools.cache
def _check_cells() -> tuple:
    """(row, column, is land, point) of the 24 km cells over Kansas, Siberia, the mid-Atlantic and the North
    Pacific."""
    from pyproj import Proj

    p = Proj(IMS_PROJ)
    out = []
    for (la, lo), land in {
        (39.0, -99.0): True,
        (60.0, 100.0): True,
        (35.0, -40.0): False,
        (40.0, -160.0): False,
    }.items():
        x, y = p(lo, la)
        out.append(
            (int((IMS_HALF - y) // (IMS_BLOCK * 4000)), int((x + IMS_HALF) // (IMS_BLOCK * 4000)), land, (la, lo))
        )
    return tuple(out)


def ims_check(share: np.ndarray) -> None:
    """Land and sea where they belong: a file read upside down or mirrored fails at once."""
    for i, j, land, pt in _check_cells():
        if (share[i, j] != NOT_LAND) != land:
            raise ValueError(f"IMS grid orientation check failed at {pt}")


def ims_day(day) -> np.ndarray | None:
    """One day's 24 km snow share, or None when NSIDC has no file for it."""
    import pandas as pd

    d = pd.Timestamp(day)
    for v in IMS_VERSIONS:
        raw = fetch(IMS_URL.format(y=d.year, doy=d.dayofyear, v=v))
        if raw is not None:
            s = ims_share(ims_parse(raw))
            ims_check(s)
            return s
    return None


# ── ERA5 ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def era5_open():
    """The store's snow depth (m of water) and snow density (kg m-3) and its land-sea mask."""
    import xarray as xr

    ds = xr.open_zarr(ARCO, storage_options={"token": "anon"}, chunks=None)
    need = ("snow_depth", "snow_density", "land_sea_mask")
    miss = [v for v in need if v not in ds]
    if miss:
        raise SystemExit(f"{miss} not in the store; snow variables: {[v for v in ds.data_vars if 'snow' in v]}")
    return ds


def _coarsen(a: np.ndarray) -> np.ndarray:
    """2 x 2 block means of a (721, 1440) 0.25-degree field, the south pole row dropped -> (360, 720)."""
    return a[:720].reshape(360, 2, 720, 2).mean(axis=(1, 3))


def era5_grid(ds):
    """The 0.5-degree cells kept (land, |lat| >= 20, no glacier, south of 60S out) as flat indices into (360, 720),
    with their lat, lon and area in km2."""
    lat = _coarsen(np.repeat(ds.latitude.values[:, None], 1440, 1))
    lon = _coarsen(np.repeat(ds.longitude.values[None, :], 721, 0))
    t = "2000-08-01T00"  # the store's time axis starts in 1900, its fields in 1940
    lsm = ds.land_sea_mask
    land = _coarsen((lsm.sel(time=t) if "time" in lsm.dims else lsm).values.astype(float)) >= 0.5
    sd = ds.snow_depth.sel(time=t).values
    glacier = _coarsen((sd >= GLACIER_SWE).astype(float)) > 0
    m = region_masks(lat, lon)
    keep = land & ~glacier & (m["nh"] | m["sh"])
    idx = np.flatnonzero(keep)
    area = (111.195 * 0.5) ** 2 * np.cos(np.deg2rad(lat.ravel()[idx]))
    return idx, lat.ravel()[idx], lon.ravel()[idx], area


def era5_day(ds, idx: np.ndarray, day) -> np.ndarray:
    """Snow depth (cm) at 00 UTC on `day` in the kept cells."""
    import pandas as pd

    t = pd.Timestamp(day).strftime("%Y-%m-%dT00")
    for attempt in range(4):
        try:
            sd = ds.snow_depth.sel(time=t).values.astype(np.float64)
            rho = ds.snow_density.sel(time=t).values.astype(np.float64)
            break
        except Exception:  # noqa: BLE001  (transient storage errors)
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    if not (np.isfinite(sd).all() and np.isfinite(rho).all()):
        raise ValueError(f"{t}: missing values")
    depth = np.where(sd > 0, sd * 1000.0 / np.maximum(rho, 50.0), 0.0) * 100.0
    return _coarsen(depth).ravel()[idx].astype(np.float32)


# ── SNODAS ───────────────────────────────────────────────────────────────────────────────────────────────────────


def snodas_grid():
    """The 0.1-degree blocks' centre lat, lon and area (km2), (SNODAS_MY, SNODAS_MX)."""
    step = SNODAS_BLOCK * SNODAS_RES
    lat = SNODAS_Y1 - step * (np.arange(SNODAS_MY) + 0.5)
    lon = SNODAS_X0 + step * (np.arange(SNODAS_MX) + 0.5)
    lon, lat = np.meshgrid(lon, lat)
    return lat, lon, (111.195 * step) ** 2 * np.cos(np.deg2rad(lat))


def _ranged(url: str, a: int, b: int, tries: int = 8) -> bytes | None:
    """Bytes a..b of url (a range request), or None when the file is not there."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={a}-{b}"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise ValueError(f"{url}: no range support (HTTP {r.status})")
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
        time.sleep(min(60, 10 * (k + 1)))  # NSIDC drops connections for minutes at a time
    return None


def snodas_depth_raw(day) -> np.ndarray | None:
    """One day's 1 km snow depth (mm, int16, -9999 = no data), (SNODAS_NY, SNODAS_NX), or None when NSIDC has no
    file. Walks the tar's member headers by range requests and reads only the depth product (code 1036)."""
    import pandas as pd

    url = SNODAS_URL.format(d=pd.Timestamp(day))
    off = 0
    while True:
        h = _ranged(url, off, off + 511)
        if h is None:
            return None
        if len(h) < 512 or not h.strip(b"\0"):
            raise ValueError(f"{url}: no snow-depth file in the tar")
        name = h[:100].rstrip(b"\0").decode()
        size = int(h[124:136].strip(b"\0 ") or b"0", 8)
        if "ssmv11036" in name and ".dat" in name:
            raw = _ranged(url, off + 512, off + 511 + size)
            raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
            if len(raw) != SNODAS_NX * SNODAS_NY * 2:
                raise ValueError(f"{url}: {len(raw)} bytes of depth, expected the {SNODAS_NX} x {SNODAS_NY} grid")
            return np.frombuffer(raw, ">i2").reshape(SNODAS_NY, SNODAS_NX)
        off += 512 + -(-size // 512) * 512


def snodas_day(day) -> tuple[np.ndarray, np.ndarray] | None:
    """One day's blocks: mean depth (cm, NaN where under half the block has data) and the share (0..100, NOT_LAND
    there) of the block's cells with snow; None when NSIDC has no file for the day. Glacier cells (over
    SNODAS_GLACIER_MM) count as no data."""
    raw = snodas_depth_raw(day)
    if raw is None:
        return None
    b = raw[: SNODAS_MY * SNODAS_BLOCK, : SNODAS_MX * SNODAS_BLOCK].reshape(
        SNODAS_MY, SNODAS_BLOCK, SNODAS_MX, SNODAS_BLOCK
    )
    have = b != -9999
    deep = have & (b > SNODAS_GLACIER_MM)
    if deep.sum() > 1e-4 * have.sum():  # a misread grid puts most cells there
        raise ValueError(f"{day}: {deep.sum()} SNODAS cells deeper than 15 m, the grid looks misread")
    ok = have & ~deep
    n = ok.sum(axis=(1, 3))
    good = n * 2 >= SNODAS_BLOCK * SNODAS_BLOCK
    mm = np.where(ok, b, 0).astype(np.float64)
    depth = np.full((SNODAS_MY, SNODAS_MX), np.nan, np.float32)
    depth[good] = (mm.sum(axis=(1, 3))[good] / n[good] / 10.0).astype(np.float32)
    share = np.full((SNODAS_MY, SNODAS_MX), NOT_LAND, np.uint8)
    snow = (ok & (b >= SNODAS_SNOW_MM)).sum(axis=(1, 3))
    share[good] = np.rint(100.0 * snow[good] / n[good]).astype(np.uint8)
    return depth, share


# ── CMC (CaLDAS-NSRPS) ───────────────────────────────────────────────────────────────────────────────────────────


def _blocks(a: np.ndarray, k: int) -> np.ndarray:
    """(ny, nx) -> (ny // k, nx // k) means of k x k blocks, NaN where under half the block is finite."""
    ny, nx = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    b = a[:ny, :nx].reshape(ny // k, k, nx // k, k)
    ok = np.isfinite(b)
    n = ok.sum(axis=(1, 3))
    out = np.where(ok, b, 0.0).sum(axis=(1, 3)) / np.maximum(n, 1)
    return np.where(n * 2 >= k * k, out, np.nan).astype(np.float32)


def cmc_day(day, probe: bool = False) -> dict | None:
    """The CaLDAS-NSRPS 00 UTC snow depth analysis of `day` as block means: {'depth' (cm, NaN off the analysed land),
    'rlat', 'rlon' (block centres, rotated degrees, south to north and west to east), 'pole' (grid north pole latitude,
    longitude and the north pole's grid longitude), 'area' (km2 per block)}; None when HPFX has no file for the day.
    probe prints the file's structure."""
    import tempfile

    import pandas as pd
    import xarray as xr

    raw = fetch(CMC_URL.format(d=pd.Timestamp(day)), timeout=180)
    if raw is None:
        return None
    with tempfile.NamedTemporaryFile(suffix=".nc") as f:
        f.write(raw)
        f.flush()
        with xr.open_dataset(f.name, decode_times=False) as opened:
            ds = opened.load()
    if probe:
        print(ds)
        for v in ds.variables:
            print(v, dict(ds[v].attrs))
    fields = [v for v in ds.data_vars if ds[v].ndim >= 2]
    if not fields:
        raise ValueError(f"{day}: no 2-d field in the CaLDAS file: {list(ds.variables)}")
    name = max(fields, key=lambda v: ("snow" in v.lower() or "sd" in v.lower(), ds[v].size))
    da = ds[name].squeeze()
    if da.ndim != 2:
        raise ValueError(f"{day}: CaLDAS {name} has dims {da.dims}")
    units = str(da.attrs.get("units", "")).strip()
    if units not in CMC_UNITS:
        raise ValueError(f"{day}: CaLDAS {name} in unknown units {units!r}")
    gm = ds[da.attrs["grid_mapping"]].attrs if "grid_mapping" in da.attrs else {}
    if "grid_north_pole_latitude" not in gm:
        raise ValueError(f"{day}: CaLDAS {name} has no rotated-pole grid mapping: {da.attrs}")
    ydim, xdim = da.dims
    rlat, rlon = ds[ydim].values.astype(np.float64), ds[xdim].values.astype(np.float64)
    depth = da.values.astype(np.float64) * CMC_UNITS[units]
    if rlat[0] > rlat[-1]:
        rlat, depth = rlat[::-1], depth[::-1]
    if rlon[0] > rlon[-1]:
        rlon, depth = rlon[::-1], depth[:, ::-1]
    have = np.isfinite(depth)
    lo, hi = np.nanmin(depth), np.nanmax(depth)
    if have.mean() < 0.05 or hi > CMC_MAX_CM or lo < -1.0:
        raise ValueError(f"{day}: CaLDAS depth looks misread: {have.mean():.1%} finite, {lo:.1f}..{hi:.1f} cm")
    k = CMC_BLOCK
    out = _blocks(np.clip(depth, 0.0, None), k)
    clat = rlat[: (rlat.size // k) * k].reshape(-1, k).mean(axis=1)
    clon = rlon[: (rlon.size // k) * k].reshape(-1, k).mean(axis=1)
    d_lat, d_lon = np.deg2rad(np.diff(clat).mean()), np.deg2rad(np.diff(clon).mean())
    area = (6371.0**2 * d_lat * d_lon * np.cos(np.deg2rad(clat)))[:, None] * np.ones(clon.size)
    pole = (
        float(gm["grid_north_pole_latitude"]),
        float(gm["grid_north_pole_longitude"]),
        float(gm.get("north_pole_grid_longitude", 0.0)),
    )
    return {"depth": out, "rlat": clat, "rlon": clon, "pole": pole, "area": area.astype(np.float32)}
