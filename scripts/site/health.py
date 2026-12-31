#!/usr/bin/env python3
"""A daily look at the live site: every page of the sitemap answers, every link and asset a page names on the site
answers, a few of the files the homepage reads are recent, and no workflow's newest finished run is a failure.

It prints one `::error::` line per finding and exits 1 when there is any; a clean day prints a one-line count.

  python scripts/site/health.py                 # the pages and the data
  python scripts/site/health.py --runs FILE     # also the workflows, from `gh run list --json workflowName,status,conclusion,createdAt`
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SITE = "https://scorvec.com/"
AGENT = {"User-Agent": "site-check"}
LINK = re.compile(r"""(?:href|src)=["']([^"'#?\s]+)""")
WRITTEN = re.compile(r"[${}'+]|/$|_$")  # an address a script puts together, or the stem of one
# (file, where its date is, hours it may be old): the homepage's numbers
FRESH = (
    ("assets/sst/data/enso_daily.json", ("latest", "date"), 96),
    ("assets/sst/data/sst_blend.json", ("latest", "date"), 120),
    ("assets/sst/data/ssw_summary.json", ("newest_init",), 36),
)
OWN = "Site health check"  # its own last failure is not news: it would never pass again
BAD = ("failure", "timed_out", "startup_failure")


def fetch(url: str, head: bool = False) -> tuple:
    """(status, body) of an address; the error's name for one that does not answer."""
    req = urllib.request.Request(url, headers=AGENT, method="HEAD" if head else "GET")
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, b"" if head else r.read()
        except urllib.error.HTTPError as e:
            return e.code, b""
        except OSError as e:
            why = type(e).__name__
    return why, b""


def pages() -> list:
    found = []
    status, body = fetch(SITE + "sitemap.xml")
    urls = re.findall(r"<loc>([^<]+)</loc>", body.decode())
    if status != 200 or not urls:
        return [f"sitemap.xml: {status}, {len(urls)} pages"]
    named = collections.defaultdict(set)

    def read(url: str) -> None:
        status, body = fetch(url)
        if status != 200:
            found.append(f"{url}: {status}")
            return
        for x in LINK.findall(body.decode("utf8", "replace")):
            full = urllib.parse.urljoin(url, x)
            if urllib.parse.urlparse(full).netloc == "scorvec.com" and not WRITTEN.search(x):
                named[full].add(url)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(read, urls))
        answers = list(pool.map(lambda u: (u, fetch(u, head=True)[0]), sorted(named)))
    found += [f"{u}: {s}, named by {sorted(named[u])[0]}" for u, s in answers if s != 200]
    print(f"{len(urls)} pages, {len(named)} links and assets", flush=True)
    return found


def fresh(now: dt.datetime) -> list:
    found = []
    for name, keys, hours in FRESH:
        status, body = fetch(SITE + name)
        try:
            v = json.loads(body)
            for k in keys:
                v = v[k]
            when = dt.datetime.fromisoformat(v[:10]).replace(tzinfo=dt.UTC)
        except (ValueError, KeyError, TypeError):
            found.append(f"{name}: {status}, no date read")
            continue
        age = (now - when).total_seconds() / 3600
        if age > hours + 24:  # a date names a day: its end is what counts
            found.append(f"{name}: newest {v}, {age / 24:.1f} days old")
    return found


def workflows(runs: Path, now: dt.datetime) -> list:
    """The workflows whose newest finished run failed, unless a later one has been at work for an hour: a worker that runs
    for hours (the GOES viewer's) is back long before it finishes."""
    newest, hour_ago = {}, f"{now - dt.timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}"
    for r in sorted(json.loads(runs.read_text()), key=lambda r: r["createdAt"]):
        working = r["status"] == "in_progress" and r["createdAt"] < hour_ago
        if r["workflowName"] != OWN and (working or r["conclusion"] in (*BAD, "success")):
            newest[r["workflowName"]] = r
    return [
        f"{w}: newest finished run failed ({r['createdAt'][:16]}Z)"
        for w, r in sorted(newest.items())
        if r["conclusion"] in BAD
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path)
    a = ap.parse_args()
    now = dt.datetime.now(dt.UTC)
    found = pages() + fresh(now) + (workflows(a.runs, now) if a.runs else [])
    for line in found:
        print(f"::error::{line}", flush=True)
    if found:
        raise SystemExit(1)
    print("nothing found", flush=True)


if __name__ == "__main__":
    main()
