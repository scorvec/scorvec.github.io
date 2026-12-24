"""Brazil's automatic stations beside records_ref.py's: the national weather service (INMET) opened them from 2000 on, too late
for the 30 years asked of the rest, so they are held in a file of their own, in the same form, and marked on the page.

    python inmet_ref.py --base inmet-base.npz --out inmet.npz [--full] [--zips folder]

From INMET's yearly archive of hourly reports. A day is the station's own calendar day, as in records_day.py; it counts for a
high or a low only with the hours reported that could have brought one. A station is kept when its history spans SPAN years
and counts on the dates it has in MIN_YEARS of them. The archive's newest months are added late, so the
base stops two years back and the last two years are read again each time. `through` is the archive's last day,
`wmo` and `old` the numbers a station reports under."""

import argparse
import io
import json
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import records_ref as R

ARCHIVE = "https://portal.inmet.gov.br/uploads/dadoshistoricos/{}.zip"
STATIONS = "https://apitempo.inmet.gov.br/estacoes/T"
FIRST, SPAN, MIN_YEARS = 2000, 20, 15
HIGHEST, LOWEST = 48.0, -15.0
META = (*R.META, "old")
DOUBTED = {"A606"}  # Arraial do Cabo: about 6 degrees above the airport 8 km away on its hottest days
AWAY, STEP = 8.0, 6.0  # how far an hour's extreme may lie from that hour's reading and from the hours beside it


def stations() -> dict[str, np.ndarray]:
    """INMET's stations with the numbers each may report under on the WMO's exchange, the present one and the older one."""
    rows = []
    for s in json.loads(R.get(STATIONS)):
        now, old = (
            (s[k] or "").replace("0-2000-0", "0-20000-0").removeprefix("0-20000-0-") for k in ("CD_WSI", "CD_OSCAR")
        )
        if s["CD_ESTACAO"] not in DOUBTED and (now or old) and s["VL_LATITUDE"] and s["VL_LONGITUDE"]:
            name = re.sub(r"\b(D[aeo]s?|E)\b", lambda m: m[0].lower(), s["DC_NOME"].title())
            place = f"{name}, {s['SG_ESTADO']}"
            here = float(s["VL_LATITUDE"]), float(s["VL_LONGITUDE"]), float(s["VL_ALTITUDE"] or "nan")
            rows.append((s["CD_ESTACAO"], place, "Brazil", now or old, *here, old))
    return {k: np.array(v) for k, v in zip(META, zip(*sorted(rows), strict=True), strict=True)}


def archive(year: int, folder: Path) -> Path:
    """The year's file; the server drops long transfers, so each try carries on from where the last one stopped."""
    path = folder / f"{year}.zip"
    if path.exists():
        return path
    ask = lambda **h: urllib.request.Request(ARCHIVE.format(year), headers=R.AGENT | h)  # noqa: E731
    part = path.with_suffix(".part")
    part.touch()
    size = None
    for attempt in range(15):
        time.sleep(5 * bool(attempt))
        try:
            with urllib.request.urlopen(ask(Range=f"bytes={part.stat().st_size}-"), timeout=120) as r:
                size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                with part.open("ab") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
        except OSError as e:
            print(f"{year}: {e!r}", flush=True)
        if size and part.stat().st_size >= size:
            return part.rename(path)
    raise OSError(f"{year}: {part.stat().st_size} bytes of {size}")


def hourly(raw: bytes) -> tuple[str, pd.DataFrame]:
    """A station's code and its hours: the reading, and the highest and lowest of the hour before it."""
    text = raw.decode("latin1")
    lines = text.split("\n", 9)
    names = [c.upper() for c in lines[8].split(";")]
    at = [
        next(i for i, c in enumerate(names) if re.search(p, c))
        for p in ("BULBO SECO", r"^TEMPERATURA M.XIMA NA HORA", r"^TEMPERATURA M.NIMA NA HORA")
    ]
    f = pd.read_csv(io.StringIO(lines[9]), sep=";", header=None, usecols=[0, 1, *at], dtype=str)[[0, 1, *at]]
    when = f[0].str.replace("/", "-") + " " + f[1].str.replace(":", "").str[:2]
    d = pd.DataFrame({"when": pd.to_datetime(when, format="%Y-%m-%d %H", errors="coerce")})
    for name, i in zip(("t", "x", "n"), at, strict=True):
        v = pd.to_numeric(f[i].str.replace(",", "."), errors="coerce")
        d[name] = v.where(v.between(LOWEST, HIGHEST))
    d = d.dropna(subset=["when"]).drop_duplicates("when", keep="last").set_index("when").sort_index()
    return lines[3].split(";", 1)[1].strip(), d.asfreq("h")


def days(d: pd.DataFrame, offset: int) -> pd.DataFrame:
    """The hours as days: hi, lo, and whether the hours a warm and a cold extreme of each can come in were all reported."""
    for name, sign in (("x", 1), ("n", -1)):
        v = sign * d[name]
        beside = pd.concat([v.shift(1), v.shift(-1)], axis=1).max(axis=1)
        bad = ((d[name] - d["t"]).abs() > AWAY) | (v - beside > STEP)
        d[name] = d[name].mask(bad)
    local = d.index + pd.Timedelta(hours=offset - 1)  # a report covers the hour before it
    day, hour = local.normalize(), local.hour
    g = d.groupby(day)
    share = lambda col, a, z: d[col].notna().where((hour >= a) & (hour < z)).groupby(day).mean()  # noqa: E731
    return pd.DataFrame(
        {
            "hi": g["x"].max().where(share("x", 11, 18) >= 0.7),
            "lo": g["n"].min().where(share("n", 0, 8) >= 0.7),
            "hx": g["x"].max().where(share("x", 8, 20) == 1),
            "lx": g["n"].min().where((share("n", 0, 8) == 1) & (share("n", 0, 24) >= 0.8)),
        }
    )


def year_days(path: Path, year: int, meta: dict) -> tuple[dict[str, np.ndarray], str]:
    index = {c: i for i, c in enumerate(meta["ids"])}
    length = len(R.slots(year)[0])
    out = {k: np.full((len(index), length), R.NONE, "int16") for k in R.KINDS}
    last = ""
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.upper().endswith(".CSV"):
                continue
            try:
                code, d = hourly(z.read(name))
            except (StopIteration, ValueError, IndexError) as e:
                print(f"{year} {name}: {e!r}", flush=True)
                continue
            if not re.fullmatch(r"[A-Z]\d{3}", code):
                code = name.rsplit("/", 1)[-1].split("_")[3]
            if code not in index or d["x"].notna().sum() == 0:
                continue
            i = index[code]
            by_day = days(d, round(meta["lon"][i] / 15))
            by_day = by_day[by_day.index.year == year]
            for k, (_, sign) in R.KINDS.items():
                v = by_day[k].dropna()
                out[k][i, v.index.dayofyear - 1] = (sign * v * 10).round()
            if by_day["hi"].notna().any():
                last = max(last, f"{by_day['hi'].last_valid_index():%Y-%m-%d}")
    return out, last


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--full", action="store_true")
    p.add_argument("--zips", type=Path, default=Path("inmet-zips"))
    a = p.parse_args()
    a.zips.mkdir(parents=True, exist_ok=True)
    this = datetime.now(UTC).year
    if a.full:
        meta = stations()
        s, start = R.blank(len(meta["ids"])), FIRST
    else:
        z = np.load(a.base)
        meta, s = {k: z[k] for k in META}, {k: z[k] for k in z.files if k not in (*META, "through")}
        start = int(z["through"]) + 1
    last = ""
    years = range(start, this + 1)
    paths = [archive(y, a.zips) for y in years]
    with ProcessPoolExecutor(4) as pool:
        for y, (x, end) in zip(years, pool.map(year_days, paths, years, [meta] * len(years)), strict=True):
            R.add_year(s, y, x)
            last = max(last, end)
            print(
                f"{y}: {(x['hi'] > R.NONE).sum()} highs, {(x['lx'] > R.NONE).sum()} whole nights, to {end}", flush=True
            )
            if y == this - 2:
                np.savez_compressed(a.base, through=y, **meta, **s)
    R.normals(s)
    keep = (this - s["first"].astype(int) + 1 >= SPAN) & (np.maximum(s["hi_n"], s["lo_n"]).max(1) >= MIN_YEARS)
    held = {k: v[keep] for k, v in (meta | s).items() if not k.endswith(("_sum", "_cnt"))}
    np.savez_compressed(a.out, through=last, need=MIN_YEARS, **held)
    print(f"{a.out}: {keep.sum()} stations with {SPAN} years, archive to {last}")


if __name__ == "__main__":
    main()
