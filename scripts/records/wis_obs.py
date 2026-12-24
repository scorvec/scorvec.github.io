"""Surface reports from the WMO's open exchange (WIS2 global cache on AWS, kept about 72 h): every station's temperature
and its reported highs and lows, with the period each covers.

National centres file one BUFR message a station and hour; the bulletins that Offenbach relays from the older network hold
many stations each, and carry the countries that file nothing themselves. Only the three-hourly reports are read: highs and
lows come with those."""

import re
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import eccodes as ec

BASE = "https://wis2globalcache.s3.amazonaws.com/"
AGENT = {"User-Agent": "station-records/1.0"}
RELAY = "data/de-dwd-gts-to-wis2/data/core/I/S/"
SYNOP = "data/core/weather/surface-based-observations/synop/"
HIGH, LOW = "maximumTemperatureAtHeightAndOverPeriodSpecified", "minimumTemperatureAtHeightAndOverPeriodSpecified"
STAMP = re.compile(r"_(\d{8})T?(\d{2})")
WIGOS = re.compile(r"(\d-\d+-\d+-\w+)_\d{4}")
BULLETIN = re.compile(r"/(?:A_)?I[SN]\w{4}\w{4}(\d{2})(\d{2})\d{2}|/I[SN]\w{4}_\w{4}_(\d{2})(\d{2})\d{2}")


def get(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
    raise AssertionError


def listing(prefix: str) -> list[str]:
    keys, token = [], ""
    while True:
        q = {"list-type": "2", "prefix": prefix} | ({"continuation-token": token} if token else {})
        text = get(BASE + "?" + urllib.parse.urlencode(q)).decode()
        keys += re.findall(r"<Key>(.*?)</Key>", text)
        if not (m := re.search(r"<NextContinuationToken>(.*?)</Next", text)):
            return keys
        token = m[1]


def centres() -> list[str]:
    text = get(BASE + "?list-type=2&delimiter=/&max-keys=1000&prefix=data/").decode()
    return [p for p in re.findall(r"<Prefix>(data/[^<]+)</Prefix>", text) if "gts-to-wis2" not in p]


def when(key: str) -> str | None:
    """The report's day of the month and hour, DDHH, from its file name."""
    if m := BULLETIN.search(key):
        return "".join(x for x in m.groups() if x)
    m = STAMP.search(key.rsplit("/", 1)[-1])
    return m[1][6:] + m[2] if m else None


def wanted(key: str, hours: set[str], numbers: set[str]) -> bool:
    if when(key) not in hours:
        return False
    m = WIGOS.search(key.rsplit("/", 1)[-1])
    return not m or (m[1].startswith("0-20000-0-") and m[1][10:] in numbers)


def rows(b) -> list[tuple]:
    """(station number, lat, lon, time, temperature, [(kind, value, first hour, last hour)]) of an unpacked message."""
    n = ec.codes_get(b, "numberOfSubsets")
    names = {
        "blockNumber": "block", "stationNumber": "number", "latitude": "lat", "longitude": "lon", "year": "y", "month": "mo",
        "day": "d", "hour": "h", "airTemperature": "t",
    }  # fmt: skip
    got, periods, out = {}, [], []
    it = ec.codes_bufr_keys_iterator_new(b)
    try:
        while ec.codes_bufr_keys_iterator_next(it):
            key = ec.codes_bufr_keys_iterator_get_name(it)
            if "->" in key:
                continue
            name = key.rsplit("#", 1)[-1]
            if (name in names and names[name] not in got) or name in ("timePeriod", HIGH, LOW):
                try:
                    v = ec.codes_get_array(b, key)
                except ec.CodesInternalError:
                    continue
                v = [v[0]] * n if len(v) == 1 else list(v)
                if name == "timePeriod":
                    periods = [*periods[-1:], v]
                elif name in (HIGH, LOW):
                    if periods:
                        out.append((name == HIGH, v, periods[0], periods[1] if len(periods) > 1 else [0] * n))
                else:
                    got[names[name]] = v
    finally:
        ec.codes_bufr_keys_iterator_delete(it)
    if not {"block", "number", "lat", "lon", "y", "mo", "d", "h"} <= got.keys():
        return []
    ok = lambda v: 180 < v < 335  # noqa: E731
    res = []
    for i in range(n):
        g = {k: v[i] for k, v in got.items() if i < len(v)}
        if not (0 <= g["block"] < 100 and 0 <= g["number"] < 1000 and abs(g["lat"]) <= 90 and abs(g["lon"]) <= 180):
            continue
        ext = [
            ("x" if hi else "n", round(v[i] - 273.15, 1), int(a[i]), int(z[i]))
            for hi, v, a, z in out
            if ok(v[i]) and -24 <= a[i] < z[i] <= 0
        ]
        t = round(g["t"] - 273.15, 1) if ok(g.get("t", 0)) else None
        time = f"{g['y']:04d}{g['mo']:02d}{g['d']:02d}{g['h']:02d}"
        if t is not None or ext:
            res.append((f"{g['block']:02d}{g['number']:03d}", round(g["lat"], 4), round(g["lon"], 4), time, t, ext))
    return res


def decode(raw: bytes) -> list[tuple]:
    res, at = [], 0
    while (at := raw.find(b"BUFR", at)) >= 0:
        size = int.from_bytes(raw[at + 4 : at + 7], "big")
        try:
            b = ec.codes_new_from_message(raw[at : at + size])
        except ec.CodesInternalError:
            return res
        try:
            n = ec.codes_get(b, "numberOfSubsets")
            ec.codes_set(b, "skipExtraKeyAttributes", 1)
            ec.codes_set(b, "unpack", 1)
            if n == 1 or ec.codes_get(b, "compressedData"):
                res += rows(b)
            else:
                for i in range(1, n + 1):
                    ec.codes_set(b, "extractSubset", i)
                    ec.codes_set(b, "doExtractSubsets", 1)
                    c = ec.codes_clone(b)
                    try:
                        ec.codes_set(c, "unpack", 1)
                        res += rows(c)
                    finally:
                        ec.codes_release(c)
        except ec.CodesInternalError:
            pass
        finally:
            ec.codes_release(b)
        at += max(size, 4)
    return res


def fetch(keys: list[str], threads: int = 48, procs: int = 4) -> list[tuple]:
    with ThreadPoolExecutor(threads) as pool:
        raw = list(pool.map(lambda k: get(BASE + urllib.parse.quote(k)), keys))
    with ProcessPoolExecutor(procs) as pool:
        return [r for part in pool.map(decode, raw, chunksize=50) for r in part]
