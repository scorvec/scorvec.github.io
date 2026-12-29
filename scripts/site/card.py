"""A homepage card's picture from a figure of the site: one panel's square, without its title or axes' text.

python scripts/site/card.py studies/aifs-aam-budget/closure_tracking.webp assets/site/cards/aifs_aam_budget.webp \
    --box 86 70 478 462
"""

from __future__ import annotations

import argparse

from PIL import Image

SIDE = 480  # pixels, as every card's picture


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure")
    ap.add_argument("out")
    ap.add_argument("--box", type=int, nargs=4, required=True, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    a = ap.parse_args()
    left, top, right, bottom = a.box
    with Image.open(a.figure) as figure:
        if not (0 <= left < right <= figure.width and 0 <= top < bottom <= figure.height):
            raise SystemExit(f"the box {a.box} is not inside the figure, {figure.width} x {figure.height}")
        if right - left != bottom - top:
            raise SystemExit(f"the box {a.box} is not a square")
        figure.convert("RGB").crop(a.box).resize((SIDE, SIDE), Image.LANCZOS).save(a.out, quality=80, method=6)
    print(f"{a.out}: {right - left} px of {a.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
