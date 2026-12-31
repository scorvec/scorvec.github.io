"""The homepage card's picture of goes.html: the Americas in the newest midday scan of the frames store.

python scripts/goes/card.py assets/site/cards/goes.webp
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request

from PIL import Image

ROOT = "https://scorvec-store.b-cdn.net/assets/goes"
MIDDAY = ("16", "17", "18")  # UTC hours with the whole of the Americas in daylight
TILE, LEVEL = 678, 1  # pixels of a tile; the pyramid's level, 2 x 2 tiles over the disc
BOX = (330, 60, 1050, 780)  # of that level: the United States to the Amazon
SIDE = 480


def read(name: str) -> bytes:
    ask = urllib.request.Request(f"{ROOT}/{name}", headers={"Referer": "https://scorvec.com/"})
    with urllib.request.urlopen(ask, timeout=60) as r:
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    a = ap.parse_args()
    scan = max(f[0] for f in json.loads(read("frames.json"))["frames"] if f[0][8:10] in MIDDAY)
    n = 2**LEVEL
    disc = Image.new("RGB", (n * TILE, n * TILE))
    for y in range(n):
        for x in range(n):
            disc.paste(Image.open(io.BytesIO(read(f"{scan}/{LEVEL}-{y}-{x}.bin"))), (x * TILE, y * TILE))
    disc.crop(BOX).resize((SIDE, SIDE), Image.LANCZOS).save(a.out, quality=80, method=6)
    print(f"{a.out}: scan {scan}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
