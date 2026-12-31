#!/usr/bin/env python3
"""How much the Sun's light changes over its cycle, wavelength by wavelength: the figures of the solar study page's
introduction (solar_strat_page.py). It explains the Sun; none of the study's tests uses it.

Yearly solar spectral and total irradiance from the NASA NOAA LASP record (LASP's LISIRD server; Coddington et al.
2016), a model that turns the dark sunspots and bright faculae seen each day into a spectrum, fitted to satellite
measurements; sunspot numbers from WDC-SILSO (CC BY-NC 4.0) through GFZ Potsdam's index file. A cycle's swing is the highest year
between two minima against the mean of the two minima, averaged over the last three complete cycles.

Four pictures of the Sun by NASA's Solar Dynamics Observatory go with it, in visible light and in ultraviolet near
solar maximum and near minimum, cut to the disc (courtesy of NASA/SDO and the AIA, EVE, and HMI science teams).

    python scripts/strat/solar_sun.py --dest studies/solar-strat
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LISIRD = "https://lasp.colorado.edu/lisird/latis/dap/"
GFZ_URL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
FIRST = 1948  # the first full year of the 10.7 cm flux the study uses
MINIMA = (1986, 1996, 2008, 2019)  # the years of lowest activity
BANDS = dict(lyman=(121, 122), uvc=(175, 200), make=(200, 242), heat=(242, 300), uva=(300, 400), visible=(400, 700))
EDGES = (*range(120, 200, 4), *range(200, 400, 10), *range(400, 1001, 50))  # the bins of the drawn spectrum, nm
SDO = "https://sdo.gsfc.nasa.gov/assets/img/browse/"
PICTURES = dict(  # the picture, and the radius of the Sun's disc in it (pixels of 1024, centred)
    active_visible=("2024/05/09/20240509_110000_1024_HMIIF.jpg", 471),
    active_uv=("2024/05/09/20240509_110127_1024_1600.jpg", 398),
    quiet_visible=("2019/12/15/20191215_110000_1024_HMIIF.jpg", 483),
    quiet_uv=("2019/12/15/20191215_110239_1024_1600.jpg", 408),
)
SIDE = 800  # pixels of a cut picture


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "weather-research"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def get(url: str) -> str:
    return fetch(url).decode()


def pictures(dest: Path) -> None:
    for name, (path, radius) in PICTURES.items():
        im = Image.open(io.BytesIO(fetch(SDO + path))).convert("RGB")
        half = 1.05 * radius
        box = tuple(im.width / 2 + s * half for s in (-1, -1, 1, 1))
        im.resize((SIDE, SIDE), Image.Resampling.LANCZOS, box=box).save(dest / f"sun_{name}.webp", quality=86)


def lisird(name: str, query: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(get(f"{LISIRD}{name}.csv?{query}&time>={FIRST}-01-01")))
    df.columns = [c.split(" ")[0] for c in df.columns]
    day = np.datetime64("1610-01-01") + df["time"].to_numpy().astype("timedelta64[D]")
    df["year"] = day.astype("datetime64[Y]").astype(int) + 1970
    return df


def sunspots() -> pd.Series:
    """Yearly mean sunspot number, of years with at least 350 days."""
    lines = get(GFZ_URL).splitlines()
    names = next(ln for ln in lines if ln.startswith("#YYY"))[1:].split()
    a = np.array([ln.split() for ln in lines if ln.strip() and not ln.startswith("#")], dtype=float)
    s = pd.Series(a[:, names.index("SN")], index=a[:, 0].astype(int))
    g = s[s >= 0].groupby(level=0)
    return g.mean()[g.count() >= 350]


def swing(s: pd.Series) -> float:
    """The mean rise from minimum to maximum over the last complete cycles, percent."""
    rises = []
    for a, b in itertools.pairwise(MINIMA):
        low = (s.loc[a] + s.loc[b]) / 2
        rises.append(100 * (s.loc[a:b].max() / low - 1))
    return float(np.mean(rises))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", required=True, help="the folder of solar_sun.json and the pictures")
    a = ap.parse_args()
    pictures(Path(a.dest))
    spec = lisird("nnl_ssi_P1Y", f"time,wavelength,irradiance&wavelength>={EDGES[0]}&wavelength<={EDGES[-1]}")
    table = spec.pivot(index="year", columns="wavelength", values="irradiance")
    if table.isna().any().any():
        raise SystemExit("the spectral record has gaps")
    total = lisird("nnl_tsi_P1Y", "time,irradiance").set_index("year")["irradiance"]
    nm = table.columns.to_numpy()
    width = np.gradient(nm)

    def band(lo: float, hi: float) -> pd.Series:
        k = (nm >= lo) & (nm < hi)
        return (table.loc[:, k] * width[k]).sum(axis=1)

    bands = {name: band(*lim) for name, lim in BANDS.items()}
    quiet = int(bands["make"].idxmin())
    spots = sunspots()
    years = [int(y) for y in table.index if y in spots.index]
    out = dict(
        years=years,
        spots=[round(float(spots[y]), 1) for y in years],
        quiet=quiet,
        bands_nm=BANDS,
        change={k: [round(float(100 * (s[y] / s[quiet] - 1)), 3) for y in years] for k, s in bands.items()},
        swing={k: round(swing(s), 3) for k, s in bands.items()},
        swing_total=round(swing(total), 3),
        share_uv=round(float(100 * band(EDGES[0], 400).mean() / total.mean()), 1),
        cycles=[MINIMA[0], MINIMA[-1]],
        edges=EDGES,
        spectrum=[round(swing(band(lo, hi)), 4) for lo, hi in itertools.pairwise(EDGES)],
    )
    dest = Path(a.dest) / "solar_sun.json"
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{dest}: {years[0]}-{years[-1]}, quietest {quiet}, swing {out['swing']}, total {out['swing_total']}")


if __name__ == "__main__":
    main()
