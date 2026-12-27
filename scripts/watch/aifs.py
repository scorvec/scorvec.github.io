#!/usr/bin/env python3
"""Watch for new AIFS releases by ECMWF on Hugging Face; aifs-watch.yml runs it daily and opens an issue for each change.

  models   a model named aifs-* under the ecmwf account
  subs     the AIFS-SUBS model this site runs: its checkpoint file (by checksum) and the package versions ECMWF pins for it,
           which the aifs-subs workflows install

The options, the baseline file and the issues work as in gfs_v17.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import gfs_v17 as watch

HUB = "https://huggingface.co"
SUBS = "ecmwf/aifs-subs-0.1"


def models() -> list[dict]:
    names = [m["id"] for m in json.loads(watch.get(f"{HUB}/api/models?author=ecmwf&limit=500"))]
    found = [n for n in names if n.lower().startswith("ecmwf/aifs")]
    if not found:
        raise RuntimeError("no AIFS model listed")
    return [watch.signal(f"model:{n}", f"ECMWF model {n}", f"{HUB}/{n}") for n in found]


def subs() -> list[dict]:
    files = json.loads(watch.get(f"{HUB}/api/models/{SUBS}/tree/main"))
    out = [
        watch.signal(
            f"subs:{f['path']}:{f['lfs']['oid'][:16]}", f"AIFS-SUBS checkpoint {f['path']} replaced", f"{HUB}/{SUBS}"
        )
        for f in files
        if f["path"].endswith(".ckpt")
    ]
    pins = re.findall(
        r'"((?:anemoi-\w+|torch|torch-geometric)==[^"]+)"', watch.get(f"{HUB}/{SUBS}/raw/main/pyproject.toml")
    )
    if not out or not pins:
        raise RuntimeError("the AIFS-SUBS checkpoint or its package versions were not found")
    return out + [
        watch.signal(f"subs:{p}", f"AIFS-SUBS now asks for {p}", f"{HUB}/{SUBS}/blob/main/pyproject.toml") for p in pins
    ]


if __name__ == "__main__":
    watch.LABEL, watch.SUBJECT, watch.SCRIPT = "aifs", "AIFS", "aifs.py"
    watch.BASELINE = Path(__file__).resolve().parent / "aifs_baseline.json"
    watch.SOURCES = (models, subs)
    raise SystemExit(watch.main())
