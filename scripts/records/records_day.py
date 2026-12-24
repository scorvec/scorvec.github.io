"""Yesterday's temperature records, and today's so far: every long-running station's high and low set against its own warmest and coldest for the
date, the month and all time (ref.npz of records_ref.py), written for records.html.

    python records_day.py --ref ref.npz [--brazil inmet.npz] --obs obs.json.gz --out assets/records [--date YYYY-MM-DD]

US stations come from the Applied Climate Information System of NOAA's Regional Climate Centers, already by day, and US
airports from their own hourly reports until it has them (metar.py); all others from the WMO's open exchange (wis_obs.py),
where a day is the station's own calendar day by its longitude. A day is `open`, and its records provisional, until
OPEN_HOURS after it began in UTC: a high or a low already beaten stands, while a cold high or a warm low waits for the
station's day to end. --obs carries the
reports already read from one run to the next. A record has to beat the old one by MARGIN; a tie is not a record. HOLD's
tests set aside a reading that its own hourly temperatures or its neighbours contradict. A cold high or a warm low also
needs the day covered: hours without a report would make one of any day.

Brazil's automatic stations (inmet_ref.py) began in 2000: they need fewer years, their records are marked `b`, and the
page's counts leave them out."""

import argparse
import collections
import gzip
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import metar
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
HOURLY = (
    "data/ca-eccc-msc/",
    "data/br-inmet/",
    W.RELAY,
)  # whose reports between the six-hourly ones hold true extremes
NONE, MIN_YEARS, MARGIN, KEEP_DAYS = -32768, 30, 2, 15  # MARGIN in tenths of a degree
OPEN_HOURS, ACIS_HOURS = 36, 3  # when a day has ended everywhere; how old the US daily values may be
# the reference's kinds: the reading (0 the high, 1 the low), the page's letter and the sign that makes a record the largest
KINDS = {"hi": (0, "h", 1), "lo": (1, "l", -1), "hx": (0, "c", -1), "lx": (1, "w", 1)}
# the hours (local) a cold high and a warm low need covered, every one of them, and how many of the day's 24 in all
NEEDS = {"H": (range(8, 20), 18), "L": (range(8), 16)}
ODD_TEMP, ODD_EXTREME = 30, 15  # degrees from the day's median temperature, and beyond its hourly range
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


def reports(days: list[datetime], numbers: set[str], held: dict) -> list[tuple]:
    """Every report that can bear on `days` somewhere on Earth, the ones in `held` not fetched again."""
    hours = [days[0] + timedelta(hours=h) for h in range(-12, 40 + 24 * (len(days) - 1))]
    every, main = {f"{h:%d%H}" for h in hours}, {f"{h:%d%H}" for h in hours if h.hour % 6 == 0}
    national = [c + W.SYNOP for c in W.centres()]
    with ThreadPoolExecutor(24) as pool:
        lists = dict(zip([*RELAY, *national, TEXT], pool.map(W.listing, [*RELAY, *national, TEXT]), strict=True))
    text = [k for k in lists.pop(TEXT) if W.when(k) in main and k not in held]
    # a station's report filed several times over counts once, its last filing
    last = {(p, W.station(k) or k, W.when(k)): k for p, ks in lists.items() for k in ks if W.wanted(k, every, numbers)}
    bufr = [k for k in last.values() if k not in held]
    print(f"{len(bufr)} BUFR and {len(text)} text files to read, {len(held)} held", flush=True)
    for k, rs in W.fetch(bufr).items():
        # some centres repeat a high and low without its true period, or a wrong one, in every hour's report
        held[k] = rs if k.startswith(HOURLY) or W.when(k) in main else [(*r[:5], []) for r in rs]
    ym = {f"{h:%d}": f"{h:%Y%m}" for h in hours}
    with ThreadPoolExecutor(32) as pool:
        for k, raw in zip(text, pool.map(lambda k: W.get(urllib.request.quote(k)), text), strict=True):
            held[k] = text_reports(raw, ym)
    return [r for rs in held.values() for r in rs]


def by_day(
    rows: list[tuple], airports: list[tuple], day: datetime, now: datetime, ref: dict, index: dict[str, int]
) -> dict[int, tuple[int, int, str]]:
    """Station -> (high, low, doubt) of its own calendar day, in tenths; doubt holds h or l where the hourly temperatures
    contradict the reading and H or L where the day is not covered well enough for a cold high or a warm low, or has not ended there. A reported high counts for the day its period's middle falls
    on, if that is in daytime; a low likewise, the night before the day included, as national services count it. `airports`
    are metar.py's, by station: there a day runs from midnight to midnight, as NOAA counts it."""
    temp, high, low = (collections.defaultdict(dict) for _ in range(3))
    span = {"H": collections.defaultdict(list), "L": collections.defaultdict(list)}  # the reported periods
    latest = f"{now + timedelta(hours=1):%Y%m%d%H}"
    ended = {}  # the hour the station's own day has reached
    for number, lat, lon, time, t, ext in rows:
        i = index.get(number)
        if i is None or time > latest:
            continue
        if lat is not None and (
            abs(lat - ref["lat"][i]) > 0.1
            or abs((lon - ref["lon"][i] + 180) % 360 - 180) * np.cos(np.radians(lat)) > 0.1
        ):
            continue  # the number has moved to another site
        zone = round(ref["lon"][i] / 15)
        at = (datetime.strptime(time, "%Y%m%d%H") - day).total_seconds() / 3600 + zone
        ended[i] = (now - day).total_seconds() / 3600 + zone
        if t is not None and 0 <= at <= 24:
            temp[i][at] = t
        for kind, v, a, z in ext:
            mid = at + (a + z) / 2
            if kind == "x" and (9 <= mid <= 18 or (z - a <= 3 and 0 <= mid <= 24)):
                high[i][time, a] = v
                span["H"][i].append((at + a, at + z))
            elif kind == "n" and (-2 <= mid < 22 if z - a > 3 else 0 <= mid <= 24):
                low[i][time, a] = v
                span["L"][i].append((at + a, at + z))
    for i, zone, time, t, x, n in airports:
        at = (datetime.strptime(time, "%Y%m%d%H%M") - day).total_seconds() / 3600 + zone
        ended[i] = (now - day).total_seconds() / 3600 + zone
        if 0 <= at < 24:
            temp[i][at] = t
        end = np.ceil(at)
        for v, kind, letter in ((x, high, "H"), (n, low, "L")):
            if v is not None and end >= 6 and end <= 24:
                kind[i][time, -6] = v
                span[letter][i].append((end - 6, end))
    out = {}
    for i in {*temp, *high, *low}:
        t, x, n = list(temp[i].values()), list(high[i].values()), list(low[i].values())
        if len(t) >= 3:  # faults no weather could make, which would hide the true high or low
            mid = np.median(t)
            t = [v for v in t if abs(v - mid) <= ODD_TEMP]
            x = [v for v in x if min(t) - 1 <= v <= max(t) + ODD_EXTREME]
            n = [v for v in n if min(t) - ODD_EXTREME <= v <= max(t) + 1]
        doubt = ""
        if x and len(t) >= 3 and max(x) > max(t) + 6:
            doubt += "h"
        if n and len(t) >= 3 and min(n) < min(t) - 6:
            doubt += "l"
        for letter, (must, most) in NEEDS.items():
            known = {
                h for h in range(24)
                if any(a <= h + 0.5 <= z for a, z in span[letter][i]) or any(abs(h + 0.5 - q) <= 1.5 for q in temp[i])
            }  # fmt: skip
            if len(known) < most or not known.issuperset(must) or ended[i] < 25:
                doubt += letter
        # a day whose extremes were reported for single hours at most needs those hours well covered
        whole = {q: len(t) >= 6 or any(z - a > 3 for a, z in span[q][i]) for q in "HL"}
        hi = max(x + t) if x + t and whole["H"] else None
        lo = min(n + t) if n + t and whole["L"] else None
        out[i] = (NONE if hi is None else round(hi * 10), NONE if lo is None else round(lo * 10), doubt)
    return out


def score(day: datetime, seen: dict[int, tuple[int, int, str]], ref: dict) -> dict:
    slot = (datetime(2000, day.month, day.day) - datetime(2000, 1, 1)).days
    month = day.month - 1
    lat, lon = np.radians(ref["lat"]), np.radians(ref["lon"])
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1) * 6371
    # US airports are judged by other airports: many volunteers there read their thermometers in the morning
    airport = np.array([str(s).startswith("USW") for s in ref["ids"]])
    young = ref["need"] < MIN_YEARS
    found, held, counts = [], [], {}
    for k, (col, letter, sign) in KINDS.items():
        gap_in_day = {"c": "H", "w": "L"}.get(letter, "-")
        who = np.array(
            [
                i
                for i, v in seen.items()
                if v[col] != NONE and gap_in_day not in v[2] and ref[f"{k}_n"][i, slot] >= ref["need"][i]
            ],
            int,
        )
        v = np.array([sign * seen[i][col] for i in who], int)
        old, years = ref[f"{k}_v"][who, slot].astype(int), ref[f"{k}_n"][who, slot].astype(int)
        old_enough = ~young[who]
        counts[k] = {
            "stations": int(old_enough.sum()),
            "expected": round(float((1 / (years + 1))[old_enough].sum()), 1),
        }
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
            if young[i]:
                row["b"] = 1
            (held if bad else found).append(row)
    every = sorted(
        i
        for i, v in seen.items()
        if any(v[c] != NONE and ref[f"{k}_n"][i, slot] >= ref["need"][i] for c, k in ((0, "hi"), (1, "lo")))
    )
    who, brazil = [i for i in every if not young[i]], [i for i in every if young[i]]
    countries = len({str(ref["ids"][i])[:2] for i in who})
    return {
        "date": f"{day:%Y-%m-%d}", "made": f"{datetime.now(UTC):%Y-%m-%dT%H:%MZ}", **counts, "stations": len(who),
        "countries": countries, "held": len(held), "records": found,
        "brazil": {"stations": len(brazil), "through": ref["through"]},
        "seen": [round(float(q) * 50) for i in every for q in (ref["lon"][i], ref["lat"][i])],
    }, held  # fmt: skip


def title(name: str) -> str:
    if not name.isupper():
        return name
    small = {"AP": "Airport", "INTL": "International", "AIRPORT": "Airport", "ARPT": "Airport", "CNTRL": "Central"}
    keep = "AWS AFB NAS RAF II III NW NE SW SE NNW NNE SSW SSE ENE ESE WNW WSW N S E W COOP"
    return " ".join(
        small.get(w, w if f" {w} " in f" {keep} " or any(q.isdigit() for q in w) else w.title()) for w in name.split()
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--brazil")
    p.add_argument("--obs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--date")
    a = p.parse_args()
    z = np.load(a.ref)
    ref = {k: z[k] for k in z.files} | {"need": np.full(len(z["ids"]), MIN_YEARS), "through": ""}
    if a.brazil:
        b = np.load(a.brazil)
        ref |= {k: np.concatenate([z[k], b[k]]) for k in z.files if k in b.files}
        ref["need"] = np.concatenate([ref["need"], np.full(len(b["ids"]), int(b["need"]))])
        ref["through"] = str(b["through"])
    abroad = [i for i, s in enumerate(ref["ids"]) if ref["wmo"][i] and not s.startswith("US")]
    index = {str(ref["wmo"][i]): i for i in abroad}
    if a.brazil:
        index |= {str(w): len(z["ids"]) + i for i, w in enumerate(b["old"]) if w}
    ids = {str(s): i for i, s in enumerate(ref["ids"])}
    now = datetime.now(UTC).replace(tzinfo=None)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    days = [datetime.strptime(a.date, "%Y-%m-%d")] if a.date else [today - timedelta(days=1), today]
    obs = Path(a.obs)
    kept = json.loads(gzip.decompress(obs.read_bytes())) if obs.exists() else {"reports": {}, "airports": {}, "us": {}}
    if "reports" not in kept:  # the cache as it was before airports were read
        kept = {"reports": kept, "airports": {}, "us": {}}
    rows = reports(days, set(index), kept["reports"])
    fields = [str(s) for s in ref["ids"] if s.startswith("USW")]
    airports = [(ids[r[0]], *r[1:]) for r in metar.reports(fields, now, kept["airports"])]
    oldest = f"{days[0] - timedelta(days=1):%Y%m%d%H}"
    kept["reports"] = {
        k: [r for r in rs if r[0] in index]
        for k, rs in kept["reports"].items()
        if not rs or max(r[3] for r in rs) >= oldest
    }
    kept["us"] = {d: v for d, v in kept["us"].items() if d >= f"{days[0]:%Y-%m-%d}"}
    folder = Path(a.out) / "days"
    folder.mkdir(parents=True, exist_ok=True)
    for day in days:
        seen = by_day(rows, airports, day, now, ref, index)
        if day < today:
            us_day(day, now, ids, kept["us"], seen)
        write(folder, day, now, seen, ref)
    obs.write_bytes(gzip.compress(json.dumps(kept, separators=(",", ":")).encode()))
    names = sorted(f.stem for f in folder.glob("*.json"))
    for d in names[:-KEEP_DAYS]:
        (folder / f"{d}.json").unlink()
    names = names[-KEEP_DAYS:]
    (Path(a.out) / "days.json").write_text(
        json.dumps({"made": f"{now:%Y-%m-%dT%H:%MZ}", "days": names, "open": [d for d in names if is_open(d, now)]})
    )


def is_open(day: str, now: datetime) -> bool:
    return now - datetime.strptime(day, "%Y-%m-%d") < timedelta(hours=OPEN_HOURS)


def us_day(day: datetime, now: datetime, ids: dict[str, int], kept: dict, seen: dict) -> None:
    """The US daily values of `day` into `seen`: in place of an airport's own reports, or beside them while the day is open."""
    date = f"{day:%Y-%m-%d}"
    made = datetime.fromisoformat(kept[date]["made"]) if date in kept else day
    if now - made > timedelta(hours=ACIS_HOURS - 0.5) or (is_open(date, made) and not is_open(date, now)):
        with ThreadPoolExecutor(4) as pool:
            values = [x for part in pool.map(lambda s: acis(s, date), STATES) for x in part if x[0] in ids]
        kept[date] = {"made": f"{now:%Y-%m-%dT%H:%M}", "values": values}
    for sid, hi, lo in kept[date]["values"]:
        i = ids[sid]
        if not is_open(date, now):
            if max(hi, lo) > NONE or i not in seen:
                seen[i] = (hi, lo, "")
            continue
        # an evening's preliminary value can miss the day's last hours: nothing here says a day is complete
        was = seen.get(i, (NONE, NONE, "HL"))
        lows = [v for v in (lo, was[1]) if v != NONE]
        seen[i] = (max(hi, was[0]), min(lows) if lows else NONE, was[2])


def write(folder: Path, day: datetime, now: datetime, seen: dict, ref: dict) -> None:
    out, doubted = score(day, seen, ref)
    if is_open(out["date"], now):
        out["open"] = True
    (folder / f"{out['date']}.json").write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    n = collections.Counter((r["k"], r["t"]) for r in out["records"])
    print(
        f"{out['date']}: {out['stations']} stations in {out['countries']} countries; {dict(n)}; expected by chance {[out[k]['expected'] for k in KINDS]}"
    )
    for r in doubted:
        print("held back:", r)


if __name__ == "__main__":
    main()
