"""Yesterday's temperature records: every long-running station's high and low set against its own record for the date, the
month and all time (ref.npz of records_ref.py), written for records.html.

    python records_day.py --ref ref.npz --obs obs.json.gz --out assets/records [--date YYYY-MM-DD]

US stations come from the Applied Climate Information System of NOAA's Regional Climate Centers, already by day; all others
from the WMO's open exchange (wis_obs.py), where a day is the station's own calendar day by its longitude. --obs carries the
reports already read from one run to the next. A record has to beat the old one by MARGIN; a tie is not a record. HOLD's
tests set aside a reading that its own hourly temperatures or its neighbours contradict."""

import argparse
import collections
import gzip
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import wis_obs as W

ACIS = "https://data.rcc-acis.org/MultiStnData"
STATES = [
    "AL",
    "AK",
    "AZ",
    "AR",
    "CA",
    "CO",
    "CT",
    "DE",
    "FL",
    "GA",
    "HI",
    "ID",
    "IL",
    "IN",
    "IA",
    "KS",
    "KY",
    "LA",
    "ME",
    "MD",
    "MA",
    "MI",
    "MN",
    "MS",
    "MO",
    "MT",
    "NE",
    "NV",
    "NH",
    "NJ",
    "NM",
    "NY",
    "NC",
    "ND",
    "OH",
    "OK",
    "OR",
    "PA",
    "RI",
    "SC",
    "SD",
    "TN",
    "TX",
    "UT",
    "VT",
    "VA",
    "WA",
    "WV",
    "WI",
    "WY",
    "PR",
    "VI",
    "GU",
    "AS",
    "MP",
]
RELAY = [W.RELAY + x + "/" for x in "MIN"]
TEXT = "data/de-dwd-gts-to-wis2/data/core/S/M/"
CANADA = "data/ca-eccc-msc/" + W.SYNOP
NONE, MIN_YEARS, MARGIN, KEEP_DAYS = -32768, 30, 2, 14  # MARGIN in tenths of a degree
# neighbours: how far (km), how many, and how far apart departures from normal may lie (tenths of a degree)
FAR_KM, NEAR, APART, AGREE = 400, 8, 90, 60
MOST = {
    "d": 80,
    "m": 50,
    "a": 40,
}  # tenths beyond the old record that neighbours can vouch for; a lone station gets half


def acis(state: str, day: str) -> list[tuple[str, int, int]]:
    body = {"state": state, "date": day, "elems": [{"name": "maxt"}, {"name": "mint"}], "meta": ["sids"]}
    req = urllib.request.Request(ACIS, json.dumps(body).encode(), {**W.AGENT, "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                text = r.read().decode()
            break
        except OSError:
            if attempt == 2:
                print(f"::warning::no US reports for {state}")
                return []
    out = []
    # read station by station, not as one document: the service leaves out a comma now and then
    for m in re.finditer(r'\{"meta"', text):
        x = json.JSONDecoder().raw_decode(text, m.start())[0]
        sid = next((s[:11] for s in x["meta"]["sids"] if s.endswith(" 6")), None)
        if sid:
            v = [round((int(q) - 32) * 50 / 9) if re.fullmatch(r"-?\d+", q) else NONE for q in x["data"]]
            out.append((sid, v[0], v[1]))
    return out


def text_reports(raw: bytes, year_month: dict[str, str]) -> list[tuple]:
    """The older text reports (FM-12), for the countries that send no BUFR: temperature, and section 3's 12-hour high and low."""
    out, stamp = [], None
    for part in raw.decode("latin1").split("="):
        if m := re.search(r"AAXX\s+(\d{2})(\d{2})\d", part):
            stamp = year_month[m[1]] + m[1] + m[2] if m[1] in year_month else None
        x = part[m.end() if m else 0 :].split()
        if not stamp or len(x) < 4 or not re.fullmatch(r"\d{5}", x[0]):
            continue
        cut = x.index("333") if "333" in x else len(x)
        t = next((g for g in x[3:cut] if re.fullmatch(r"1[01]\d{3}", g)), None)
        ext = []
        for g in x[cut + 1 :]:
            if g in ("444", "555"):
                break
            if re.fullmatch(r"[12][01]\d{3}", g):
                ext.append(("x" if g[0] == "1" else "n", (-1 if g[1] == "1" else 1) * int(g[2:]) / 10, -12, 0))
        out.append((x[0], None, None, stamp, (-1 if t[1] == "1" else 1) * int(t[2:]) / 10 if t else None, ext))
    return out


def reports(day: datetime, numbers: set[str], held: dict) -> list[tuple]:
    """Every report that can bear on `day` somewhere on Earth, the ones in `held` not fetched again."""
    hours = [day + timedelta(hours=h) for h in range(-12, 40)]
    every, main = {f"{h:%d%H}" for h in hours}, {f"{h:%d%H}" for h in hours if h.hour % 6 == 0}
    national = [c + W.SYNOP for c in W.centres()]
    with ThreadPoolExecutor(24) as pool:
        lists = dict(zip([*RELAY, *national, TEXT], pool.map(W.listing, [*RELAY, *national, TEXT]), strict=True))
    text = [k for k in lists.pop(TEXT) if W.when(k) in main and k not in held]
    # a station's report filed several times over counts once, its last filing
    last = {
        (p, W.station(k) or k, W.when(k)): k
        for p, ks in lists.items()
        for k in ks
        if W.wanted(k, every if p in (CANADA, *RELAY) else main, numbers)
    }
    bufr = [k for k in last.values() if k not in held]
    print(f"{len(bufr)} BUFR and {len(text)} text files to read, {len(held)} held", flush=True)
    held |= W.fetch(bufr)
    ym = {f"{h:%d}": f"{h:%Y%m}" for h in hours}
    with ThreadPoolExecutor(32) as pool:
        for k, raw in zip(text, pool.map(lambda k: W.get(urllib.request.quote(k)), text), strict=True):
            held[k] = text_reports(raw, ym)
    return [r for rs in held.values() for r in rs]


def by_day(rows: list[tuple], day: datetime, ref: dict, index: dict[str, int]) -> dict[int, tuple[int, int, str]]:
    """Station -> (high, low, doubt) of its own calendar day, in tenths. A reported high counts for the day its period's middle falls
    on, if that is in daytime; a low likewise, the night before the day included, as national services count it."""
    temp, high, low = (collections.defaultdict(dict) for _ in range(3))
    for number, lat, lon, time, t, ext in rows:
        i = index.get(number)
        if i is None:
            continue
        if lat is not None and (
            abs(lat - ref["lat"][i]) > 0.1
            or abs((lon - ref["lon"][i] + 180) % 360 - 180) * np.cos(np.radians(lat)) > 0.1
        ):
            continue  # the number has moved to another site
        at = (datetime.strptime(time, "%Y%m%d%H") - day).total_seconds() / 3600 + round(ref["lon"][i] / 15)
        if t is not None and 0 <= at <= 24:
            temp[i][at] = t
        for kind, v, a, z in ext:
            mid = at + (a + z) / 2
            if kind == "x" and (9 <= mid <= 18 or (z - a <= 3 and 0 <= mid <= 24)):
                high[i][time, a] = v
            elif kind == "n" and (-2 <= mid < 22 if z - a > 3 else 0 <= mid <= 24):
                low[i][time, a] = v
    out = {}
    for i in {*temp, *high, *low}:
        t, x, n = list(temp[i].values()), list(high[i].values()), list(low[i].values())
        doubt = ""
        if x and len(t) >= 3 and max(x) > max(t) + 6:
            doubt += "h"
        if n and len(t) >= 3 and min(n) < min(t) - 6:
            doubt += "l"
        hi = max(x + t) if x or len(t) >= 6 else None  # a day with no reported high needs its hours well covered
        lo = min(n + t) if n or len(t) >= 6 else None
        out[i] = (NONE if hi is None else round(hi * 10), NONE if lo is None else round(lo * 10), doubt)
    return out


def score(day: datetime, seen: dict[int, tuple[int, int, str]], ref: dict) -> dict:
    slot = (datetime(2000, day.month, day.day) - datetime(2000, 1, 1)).days
    month = day.month - 1
    lat, lon = np.radians(ref["lat"]), np.radians(ref["lon"])
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1) * 6371
    # US airports are judged by other airports: many volunteers there read their thermometers in the morning
    airport = np.array([str(s).startswith("USW") for s in ref["ids"]])
    found, held, counts = [], [], {}
    for k, col, letter in (("hi", 0, "h"), ("lo", 1, "l")):
        sign = 1 if k == "hi" else -1
        who = np.array([i for i, v in seen.items() if v[col] != NONE and ref[f"{k}_n"][i, slot] >= MIN_YEARS], int)
        v = np.array([sign * seen[i][col] for i in who], int)
        old, years = ref[f"{k}_v"][who, slot].astype(int), ref[f"{k}_n"][who, slot].astype(int)
        counts[k] = {"stations": len(who), "expected": round(float((1 / (years + 1)).sum()), 1)}
        norm = ref[f"{k}_norm"][who, slot].astype(int)
        apart = np.where(norm > NONE, v - norm, 9999)
        for j in np.nonzero(v >= old + MARGIN)[0]:
            i = who[j]
            tier, was, when = "d", old[j], int(ref[f"{k}_y"][i, slot])
            if v[j] >= ref[f"{k}_mv"][i, month] + MARGIN:
                tier, was, when = "m", int(ref[f"{k}_mv"][i, month]), int(ref[f"{k}_md"][i, month])
            if v[j] >= ref[f"{k}_av"][i] + MARGIN:
                tier, was, when = "a", int(ref[f"{k}_av"][i]), int(ref[f"{k}_ad"][i])
            km = np.linalg.norm(xyz[who] - xyz[i], axis=1)
            alike = airport[who] if airport[i] else np.ones(len(who), bool)
            near = [q for q in np.argsort(km) if q != j and alike[q] and km[q] < FAR_KM and apart[q] < 9999][:NEAR]
            gap = abs(apart[j] - np.median(apart[near])) if len(near) >= 3 and apart[j] < 9999 else None
            most = MOST[tier] if gap is not None and gap <= AGREE else MOST[tier] / 2
            bad = letter in seen[i][2] or (gap is not None and gap > APART) or v[j] - was > most
            row = {
                "id": str(ref["ids"][i]), "n": title(str(ref["name"][i])), "c": str(ref["country"][i]), "y": round(float(ref["lat"][i]), 3),
                "x": round(float(ref["lon"][i]), 3), "k": letter, "t": tier, "v": sign * int(v[j]), "w": sign * int(was), "o": when,
                "yrs": int(ref[f"{k}_yrs"][i]), "f": int(ref["first"][i]),
            }  # fmt: skip
            if tier != "d":
                row |= {"dw": sign * int(old[j]), "do": int(ref[f"{k}_y"][i, slot])}
            (held if bad else found).append(row)
    who = sorted(
        i
        for i, v in seen.items()
        if any(v[c] != NONE and ref[f"{k}_n"][i, slot] >= MIN_YEARS for c, k in ((0, "hi"), (1, "lo")))
    )
    countries = len({str(ref["ids"][i])[:2] for i in who})
    return {
        "date": f"{day:%Y-%m-%d}", "made": f"{datetime.now(UTC):%Y-%m-%dT%H:%MZ}", "hi": counts["hi"], "lo": counts["lo"], "stations": len(who),
        "countries": countries, "held": len(held), "records": found,
        "seen": [round(float(q) * 50) for i in who for q in (ref["lon"][i], ref["lat"][i])],
    }, held  # fmt: skip


def title(name: str) -> str:
    small = {"AP": "Airport", "INTL": "International", "AIRPORT": "Airport", "ARPT": "Airport", "CNTRL": "Central"}
    keep = "AWS AFB NAS RAF II III NW NE SW SE NNW NNE SSW SSE ENE ESE WNW WSW N S E W COOP"
    return " ".join(
        small.get(w, w if f" {w} " in f" {keep} " or any(q.isdigit() for q in w) else w.title()) for w in name.split()
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--obs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--date")
    a = p.parse_args()
    day = (
        datetime.strptime(a.date, "%Y-%m-%d")
        if a.date
        else datetime.now(UTC).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    )
    z = np.load(a.ref)
    ref = {k: z[k] for k in z.files}
    abroad = [i for i, s in enumerate(ref["ids"]) if ref["wmo"][i] and not s.startswith("US")]
    index = {str(ref["wmo"][i]): i for i in abroad}
    ids = {str(s): i for i, s in enumerate(ref["ids"])}
    obs, held = Path(a.obs), {}
    if obs.exists():
        held = json.loads(gzip.decompress(obs.read_bytes()))
    rows = reports(day, set(index), held)
    oldest = f"{day - timedelta(days=1):%Y%m%d%H}"
    held = {k: [r for r in rs if r[0] in index] for k, rs in held.items() if not rs or max(r[3] for r in rs) >= oldest}
    obs.write_bytes(gzip.compress(json.dumps(held, separators=(",", ":")).encode()))
    seen = by_day(rows, day, ref, index)
    with ThreadPoolExecutor(4) as pool:
        for sid, hi, lo in (x for part in pool.map(lambda s: acis(s, f"{day:%Y-%m-%d}"), STATES) for x in part):
            if sid in ids:
                seen[ids[sid]] = (hi, lo, "")
    out, doubted = score(day, seen, ref)
    folder = Path(a.out) / "days"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{out['date']}.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    days = sorted(f.stem for f in folder.glob("*.json"))
    for d in days[:-KEEP_DAYS]:
        (folder / f"{d}.json").unlink()
    (Path(a.out) / "days.json").write_text(json.dumps({"made": out["made"], "days": days[-KEEP_DAYS:]}))
    n = collections.Counter((r["k"], r["t"]) for r in out["records"])
    print(
        f"{out['date']}: {out['stations']} stations in {out['countries']} countries; {dict(n)}; expected by chance {out['hi']['expected']} and {out['lo']['expected']}"
    )
    for r in doubted:
        print("held back:", r)


if __name__ == "__main__":
    main()
