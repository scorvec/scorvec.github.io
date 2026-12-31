#!/usr/bin/env python3
"""The homepage card of skewt/gaps.html: the lower 48's balloon stations, coloured by the launches they made on time
in the last 60 days.

python scripts/skewt/gaps_card.py assets/site/cards/skewt_gaps.webp
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from sounding_gaps import DIGITS

SKEWT = Path(__file__).resolve().parents[2] / "skewt"
W, H, OVER = 720, 480, 3  # drawn three times larger, then reduced
SEA, LAND, EDGE, GRID = "#dfe7ef", "#f6f5ef", "#a9a59b", "#c3ccd6"
SHADES = [(0.95, "#2b7bbf"), (0.8, "#4fa597"), (0.5, "#d9a514"), (0.2, "#dd7426"), (-1, "#c8382e")]  # gaps.html CLASSES
LAT0, LON0, N, C = 38.0, -96.0, 0.6028, 1.3512  # Albers, true at 29.5 and 45.5 N


def place(lon: float, lat: float) -> tuple[float, float]:
    def rho(la: float) -> float:
        return math.sqrt(C - 2 * N * math.sin(math.radians(la))) / N

    turn, r, scale = N * math.radians(lon - LON0), rho(lat), W * OVER * 1.28
    x, y = r * math.sin(turn), r * math.cos(turn) - rho(LAT0)
    return W * OVER * 0.5 + scale * x, H * OVER * 0.5 + scale * y


def main() -> int:
    img = Image.new("RGB", (W * OVER, H * OVER), SEA)
    pen = ImageDraw.Draw(img)
    for ring in json.loads((SKEWT / "us-states.json").read_text()):
        points = list(zip(ring[::2], ring[1::2], strict=True))
        if all(-130 < lon < -60 and lat > 23 for lon, lat in points):
            pen.polygon([place(*p) for p in points], fill=LAND, outline=EDGE, width=OVER)
    for lat in range(20, 60, 10):
        pen.line([place(lon, lat) for lon in range(-140, -49)], fill=GRID, width=OVER)
    for lon in range(-140, -49, 10):
        pen.line([place(lon, lat) for lat in range(15, 61)], fill=GRID, width=OVER)
    for s in json.loads((SKEWT / "gaps-history.json").read_text())["stations"].values():
        due = s.get("days", "")[-120:].replace(".", "")
        if not due or not (-126 < s["lo"] < -66 and 24 < s["la"] < 50) or not routine(s):
            continue
        x, y = place(s["lo"], s["la"])
        colour = next(c for least, c in SHADES if due.count("1") / len(due) >= least)
        r = 8 * OVER
        pen.ellipse([x - r, y - r, x + r, y + r], fill=colour, outline="white", width=OVER)
    img.resize((W, H), Image.LANCZOS).save(sys.argv[1], quality=82, method=6)
    return 0


def routine(s: dict) -> bool:
    """Whether the station kept the routine schedule: 40% of its slots on time over its record, as on the page."""
    on, off, miss = (sum(map(DIGITS.index, s[k])) for k in ("on", "off", "miss"))
    return on >= 0.4 * (on + off + miss)


if __name__ == "__main__":
    sys.exit(main())
