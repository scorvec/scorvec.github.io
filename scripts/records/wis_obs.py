"""Surface reports from the WMO's open exchange (WIS2 global cache on AWS, kept about 72 h): every station's temperature
and its reported highs and lows, with the period each covers.

National centres file one BUFR message a station and hour; the bulletins that Offenbach relays from the older network hold
many stations each, and carry the countries that file nothing themselves. The six-hourly reports are the ones read: highs
and lows come with those."""

import http.client
import re
import threading
import urllib.parse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import eccodes as ec

HOST = "wis2globalcache.s3.amazonaws.com"
LOCAL = threading.local()
AGENT = {"User-Agent": "station-records/1.0"}
RELAY = "data/de-dwd-gts-to-wis2/data/core/I/S/"
SYNOP = "data/core/weather/surface-based-observations/synop/"
HIGH, LOW = "maximumTemperatureAtHeightAndOverPeriodSpecified", "minimumTemperatureAtHeightAndOverPeriodSpecified"
STAMP = re.compile(r"_(\d{8})T?(\d{2})")
WIGOS = re.compile(r"(\d-\d+-\d+-\w+)_\d{4}")
BULLETIN = re.compile(r"/(?:A_)?[IS][SMN]\w{4}\w{4}(\d{2})(\d{2})\d{2}|/I[SN]\w{4}_\w{4}_(\d{2})(\d{2})\d{2}")


def get(path: str) -> bytes:
    """A path of the cache over this thread's own open connection: a day is tens of thousands of small files."""
    for attempt in range(4):
        try:
            if not hasattr(LOCAL, "link"):
                LOCAL.link = http.client.HTTPSConnection(HOST, timeout=60)
            LOCAL.link.request("GET", "/" + path, headers=AGENT)
            r = LOCAL.link.getresponse()
            data = r.read()
            if r.status == 200:
                return data
            if r.status == 404:  # aged out of the cache since it was listed
                return b""
            raise OSError(f"{r.status} for {path}")
        except (OSError, http.client.HTTPException):
            if hasattr(LOCAL, "link"):
                LOCAL.link.close()
                del LOCAL.link
            if attempt == 3:
                raise
    raise AssertionError


def listing(prefix: str) -> list[str]:
    keys, token = [], ""
    while True:
        q = {"list-type": "2", "prefix": prefix} | ({"continuation-token": token} if token else {})
        text = get("?" + urllib.parse.urlencode(q)).decode()
        keys += re.findall(r"<Key>(.*?)</Key>", text)
        if not (m := re.search(r"<NextContinuationToken>(.*?)</Next", text)):
            return keys
        token = m[1]


def centres() -> list[str]:
    text = get("?list-type=2&delimiter=/&max-keys=1000&prefix=data/").decode()
    return [p for p in re.findall(r"<Prefix>(data/[^<]+)</Prefix>", text) if "gts-to-wis2" not in p]


def when(key: str) -> str | None:
    """The report's day of the month and hour, DDHH, from its file name."""
    if m := BULLETIN.search(key):
        return "".join(x for x in m.groups() if x)
    m = STAMP.search(key.rsplit("/", 1)[-1])
    return m[1][6:] + m[2] if m else None


def station(key: str) -> str | None:
    """The WIGOS identifier in a single station's file name."""
    m = WIGOS.search(key.rsplit("/", 1)[-1])
    return m[1] if m else None


def wanted(key: str, hours: set[str], numbers: set[str]) -> bool:
    if when(key) not in hours:
        return False
    sid = station(key)
    return not sid or sid.removeprefix("0-20000-0-") in numbers


def rows(b, own: str | None = None) -> list[tuple]:
    """(station number, or `own` where the message has none, lat, lon, time, temperature, [(kind, value, first hour, last hour)]) of an unpacked message."""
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
                if name == "timePeriod" and min(v) < -24:  # in minutes: one period, up to the report
                    periods = [[q / 60 for q in v]]
                elif name == "timePeriod":
                    periods = [*periods[-1:], v]
                elif name in (HIGH, LOW):
                    if periods:
                        out.append((name == HIGH, v, periods[0], periods[1] if len(periods) > 1 else [0] * n))
                else:
                    got[names[name]] = v
    finally:
        ec.codes_bufr_keys_iterator_delete(it)
    if own:
        got |= {"block": [0] * n, "number": [0] * n}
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
            if ok(v[i]) and -24 <= a[i] <= z[i] - 1 and z[i] <= 0
        ]
        t = round(g["t"] - 273.15, 1) if ok(g.get("t", 0)) else None
        # some file a longer period's extreme as the last hour's as well: only the longer one is true
        ext = [e for e in ext if not any(e[:2] == q[:2] and e[3] - e[2] < q[3] - q[2] for q in ext)]
        time = f"{g['y']:04d}{g['mo']:02d}{g['d']:02d}{g['h']:02d}"
        if t is not None or ext:
            res.append(
                (own or f"{g['block']:02d}{g['number']:03d}", round(g["lat"], 4), round(g["lon"], 4), time, t, ext)
            )
    return res


def decode(raw: bytes, own: str | None = None) -> list[tuple]:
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
                res += rows(b, own)
            else:
                for i in range(1, n + 1):
                    ec.codes_set(b, "extractSubset", i)
                    ec.codes_set(b, "doExtractSubsets", 1)
                    c = ec.codes_clone(b)
                    try:
                        ec.codes_set(c, "unpack", 1)
                        res += rows(c, own)
                    finally:
                        ec.codes_release(c)
        except ec.CodesInternalError:
            pass
        finally:
            ec.codes_release(b)
        at += max(size, 4)
    return res


def fetch(keys: list[str], threads: int = 48, procs: int = 4) -> dict[str, list[tuple]]:
    """Each file's reports; a station outside the WMO's own numbering is known by the identifier in its file's name."""
    own = [sid if (sid := station(k)) and not sid.startswith("0-20000-0-") else None for k in keys]
    with ThreadPoolExecutor(threads) as pool:
        raw = list(pool.map(lambda k: get(urllib.parse.quote(k)), keys))
    with ProcessPoolExecutor(procs) as pool:
        return dict(zip(keys, pool.map(decode, raw, own, chunksize=50), strict=True))
