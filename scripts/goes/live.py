#!/usr/bin/env python3
"""Keeps the last 48 hours of GOES-East scans in the frames store for goes.html, every ten minutes.

One worker runs for hours at a time (goes.yml): it renders each scan as NOAA posts it, newest first, and between new ones
works backwards through whatever the 48 hours still lack, so a gap left by a late or failed run fills itself. A scan is
complete once its frame.json is in the store, written after its tiles; the worker lists every complete scan, whoever made
it, which lets --shard runs fill a long gap side by side.

In the store, under assets/goes/:
    <YYYYmmddHHMM>/     the scan's tiles, glm.bin and frame.json (disc.py)
    latest.json         the newest scan and a preview of it: all the page needs for its first picture
    frames.json         {earth: the tiles of levels 0-3, the same for every scan, frames: [[id, end, level 4, level 5], ...]}

    python scripts/goes/live.py --minutes 330
    python scripts/goes/live.py --shard 0/8        # one eighth of what is missing, then stop
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, UTC
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import frames_store as store

import disc

ROOT = "assets/goes"
KEEP_H = 48
GRACE_H = 1  # a scan's files outlive its place in the list, for pages opened earlier
POLL_S = 20


class Window:
    """The scans NOAA has in the last KEEP_H hours; past hours are listed once."""

    def __init__(self):
        self.done: dict[datetime, dict] = {}

    def scans(self) -> dict[str, dict[int, str]]:
        now = datetime.now(UTC)
        hours = [(now - timedelta(hours=h)).replace(minute=0, second=0, microsecond=0) for h in range(KEEP_H + 1)]
        new = [h for h in hours if h not in self.done]
        found = disc.scans(new)
        for h in new:
            if now - h > timedelta(minutes=90):  # its last scan is long posted
                self.done[h] = {t: v for t, v in found.items() if t.startswith(f"{h:%Y%m%d%H}")}
        for h in hours:
            found.update(self.done.get(h, {}))
        return {t: v for t, v in found.items() if t >= floor(KEEP_H)}


def floor(hours: float) -> str:
    return f"{datetime.now(UTC) - timedelta(hours=hours):%Y%m%d%H%M}"


def complete(s3, known: dict[str, dict]) -> None:
    """Add to `known` every complete scan in the store."""
    for name in store.child_dirs(s3, ROOT):
        if name.isdigit() and name not in known and name >= floor(KEEP_H):
            body = store.read(s3, f"{ROOT}/{name}/frame.json")
            if body:
                known[name] = json.loads(body)


def attempt(name: str, scan: dict[int, str], pool: ProcessPoolExecutor) -> dict | None:
    """make(), but a scan NOAA posted broken costs a warning, not the run."""
    try:
        return make(name, scan, pool)
    except (OSError, KeyError, ValueError) as e:
        print(f"::warning::scan {name} not rendered: {e!r}", flush=True)
        return None


def make(name: str, scan: dict[int, str], pool: ProcessPoolExecutor) -> dict:
    frame = disc.render(name, scan, Path(ROOT), Path("goes_raw"), pool)
    here = Path(ROOT) / name
    store.cmd_sync([f"{ROOT}/{name}"], Path(), no_replace=False, dry_run=False)
    (here / "frame.json").write_text(json.dumps(frame, separators=(",", ":")))
    store.cmd_sync([f"+{ROOT}/{name}/frame.json"], Path(), no_replace=False, dry_run=False)
    shutil.rmtree(here)
    return frame


def publish(known: dict[str, dict]) -> None:
    for name in [n for n in known if n < floor(KEEP_H)]:
        del known[name]
    if not known:
        return
    frames = [known[n] for n in sorted(known)]
    lists = dict(earth=frames[-1]["tiles"][:4], frames=[[f["id"], f["end"], *f["tiles"][4:]] for f in frames])
    for name, body in (("frames", lists), ("latest", dict(frames=[frames[-1]]))):
        (Path(ROOT) / f"{name}.json").write_text(json.dumps(body, separators=(",", ":")))
        store.cmd_sync([f"{ROOT}/{name}.json"], Path(), no_replace=False, dry_run=False)


def prune(s3) -> None:
    old = [n for n in store.child_dirs(s3, ROOT) if n.isdigit() and n < floor(KEEP_H + GRACE_H)]
    if old:
        store.cmd_prune([f"{ROOT}/{n}" for n in old], dry_run=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=330)
    ap.add_argument("--shard", default="", help="i/n: render every n-th missing scan from the i-th, then stop")
    a = ap.parse_args()
    until = time.time() + a.minutes * 60
    Path(ROOT).mkdir(parents=True, exist_ok=True)
    s3, window, known, tries = store.client(), Window(), {}, {}
    with ProcessPoolExecutor(4) as pool:
        if a.shard:
            i, n = map(int, a.shard.split("/"))
            complete(s3, known)
            missing = window.scans()
            for name in sorted(set(missing) - set(known), reverse=True)[i::n]:
                if time.time() < until:
                    attempt(name, missing[name], pool)
            return
        listed: set[str] = set()
        while time.time() < until:
            try:
                complete(s3, known)
                have = window.scans()
                missing = [t for t in sorted(have, reverse=True) if t not in known and tries.get(t, 0) < 2]
                if missing:
                    name = missing[0]
                    tries[name] = tries.get(name, 0) + 1
                    frame = attempt(name, have[name], pool)
                    if frame:
                        known[name] = frame
                if set(known) != listed:
                    publish(known)
                    listed = set(known)
                    prune(s3)
            except (
                BotoCoreError,
                ClientError,
                OSError,
            ) as e:  # the store or NOAA's bucket away: the next round retries
                print(f"::warning::round not finished: {e!r}", flush=True)
                tries.clear()
                missing = []
            if not missing:
                time.sleep(POLL_S)


if __name__ == "__main__":
    main()
