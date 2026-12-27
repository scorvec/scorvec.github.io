"""Cartoons for the El Niño torque study page (torque_enso_page.py), as inline SVG: how a mountain and the surface wind
pass angular momentum between the solid Earth and the air, and how a reanalysis hides a model's loss of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
from svgdraw import INK, badge, head, pill, svg, text

BLUE, ORANGE, SEA, LAND, ROCK = "#2f6fb0", "#c8611f", "#5f8fa8", "#7fa86b", "#8b8478"


def _arrow(x0: float, y0: float, x1: float, y1: float, colour: str, width: float = 6) -> str:
    """A straight horizontal or vertical arrow from (x0, y0) to (x1, y1)."""
    ang = 0 if x1 > x0 else 180 if x1 < x0 else 90 if y1 > y0 else 270
    return (
        f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{colour}" stroke-width="{width}" stroke-linecap="round"/>'
        + head(
            x1 + (width * 1.6 if ang == 0 else -width * 1.6 if ang == 180 else 0),
            y1 + (width * 1.6 if ang == 90 else -width * 1.6 if ang == 270 else 0),
            ang,
            width * 3,
            colour,
        )
    )


def _sky(pid: str, w: float, h: float, ground: float) -> str:
    return (
        f'<defs><linearGradient id="{pid}-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#a9c4de"/>'
        f'<stop offset="1" stop-color="#eaf2f9"/></linearGradient><clipPath id="{pid}-clip"><rect width="{w}" height="{h}" rx="14"/>'
        f'</clipPath></defs><g clip-path="url(#{pid}-clip)"><rect width="{w}" height="{ground}" fill="url(#{pid}-sky)"/>'
    )


def _waves(x0: float, x1: float, y: float) -> str:
    """A row of small wave crests on a sea strip."""
    return "".join(
        f'<path d="M{x:.0f} {y} q9 -7 18 0" fill="none" stroke="#fff" stroke-opacity="0.45" stroke-width="2" '
        'stroke-linecap="round"/>'
        for x in range(int(x0), int(x1) - 18, 44)
    )


def _centre(x: float, y: float, letter: str, colour: str, r: float = 30) -> str:
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{colour}" stroke="#fff" stroke-width="3"/>' + text(
        x, y + r * 0.36, letter, r * 1.05, "middle", "#fff", 700
    )


def torques() -> str:
    """Left: a mountain torque, drawn for the Andes in El Niño. Right: the friction torque under trades and westerlies."""
    W, H, G = 960, 470, 380
    b = [_sky("tq", W, H, G)]
    # ── the mountain, seen looking north: west on the left; the range rises straight from the coast
    px, py, wx, ex = 258, 140, 150, 400  # the peak and the range's feet
    b.append(
        f'<rect y="{G}" width="{wx}" height="{H - G}" fill="{SEA}"/><rect x="{wx}" y="{G}" width="{480 - wx}" height="{H - G}" fill="{LAND}"/>'
        + _waves(14, wx, G + 14)
    )

    def slope(x_foot: float, y: float) -> float:  # x on the face from the peak to x_foot at height y
        return px + (x_foot - px) * (y - py) / (G - py)

    b.append(  # the range: a lit west face and a shaded east face, snow on top
        f'<path d="M{wx} {G} L{px} {py} L{px} {G} Z" fill="#a19a8e"/><path d="M{px} {py} L{ex} {G} L{px} {G} Z" fill="{ROCK}"/>'
        f'<path d="M{slope(wx, 196):.1f} 196 L{px} {py} L{px} 204 L{px - 14} 190 Z" fill="#fff"/>'
        f'<path d="M{px} {py} L{slope(ex, 200):.1f} 200 L{px + 18} 192 L{px} 204 Z" fill="#e6ecf2"/>'
    )
    b.append(
        text(64, G + 52, "Pacific", 19, "middle", "#fff", 600)
        + text(400, G + 52, "South America", 19, "middle", "#fff", 600)
    )
    b.append(text(26, 40, "west", 18, "start", INK, 600) + text(454, 40, "east", 18, "end", INK, 600))
    b.append(_centre(86, 206, "L", BLUE) + _centre(424, 206, "H", ORANGE))
    b.append(pill(96, 156, "lower pressure", 18) + pill(398, 156, "higher pressure", 18))
    for y in (262, 312):  # the air leans on both flanks, harder on the east one
        xe, xw = slope(ex, y), slope(wx, y)
        b.append(_arrow(xe + 62, y, xe + 14, y, ORANGE, 7) + _arrow(xw - 44, y, xw - 14, y, BLUE, 4))
    b.append(pill(282, 362, "the air pushes the range west", 18))
    b.append(_arrow(192, 96, 318, 96, INK, 6))
    b.append(pill(262, 66, "the range pushes the air east", 18))
    b.append(badge(30, 86, 1))
    # ── friction: the same slice of sea surface under two winds
    b.append(f'<rect x="480" y="{G}" width="480" height="{H - G}" fill="{SEA}"/>' + _waves(500, 940, G + 14))
    b.append(f'<line x1="480" y1="0" x2="480" y2="{H}" stroke="#fff" stroke-width="6"/>')
    b.append(text(506, 40, "west", 18, "start", INK, 600) + text(934, 40, "east", 18, "end", INK, 600))
    for y, x0, x1, lab, gain in (
        (150, 900, 560, "trade winds blow west", True),
        (292, 560, 900, "westerlies blow east", False),
    ):
        b.append(_arrow(x0, y, x1, y, BLUE, 8))
        b.append(pill(730, y - 24, lab, 18))
        b.append(_arrow(660 if gain else 800, y + 34, 800 if gain else 660, y + 34, ORANGE, 5))
        b.append(
            text(
                730,
                y + 66,
                "the surface drags them east: the air gains" if gain else "the surface drags them west: the air loses",
                18,
                "middle",
                INK,
                600,
            )
        )
    b.append(text(720, G + 52, "any ocean or land surface", 19, "middle", "#fff", 600))
    b.append(badge(510, 86, 2))
    b.append("</g>")
    return svg(
        W,
        H,
        "".join(b),
        "Two cartoons. Left: higher pressure east of the Andes than west of it pushes the range westward, and the range pushes the air eastward. Right: the surface drags easterly trade winds eastward, so the air gains angular momentum, and drags westerlies westward, so it loses it.",
        "art",
    )


def windows() -> str:
    """ERA5's twelve-hour assimilation windows: the model drifts down inside each, the analysis lifts it back."""
    W, H = 960, 380
    x0, x1, top, base = 70, 900, 116, 300
    n = 4
    dx = (x1 - x0) / n
    b = [f'<rect width="{W}" height="{H}" rx="14" fill="#f6f4ee"/>']
    b.append(f'<line x1="{x0}" y1="{base + 30}" x2="{x1}" y2="{base + 30}" stroke="{INK}" stroke-width="1.5"/>')
    for k in range(n + 1):
        x = x0 + k * dx
        b.append(
            f'<line x1="{x}" y1="{top - 30}" x2="{x}" y2="{base + 30}" stroke="#c9c5bb" stroke-width="1.5" stroke-dasharray="4 6"/>'
        )
        b.append(text(x, base + 56, "09 UTC" if k % 2 == 0 else "21 UTC", 18, "middle", INK, 600))
    b.append(
        f'<line x1="{x0}" y1="{top}" x2="{x1}" y2="{top}" stroke="{INK}" stroke-width="2.5" stroke-dasharray="2 7" stroke-linecap="round"/>'
    )
    b.append(pill(x1 - 118, top - 14, "what the observations say", 18))
    drop = 140
    for k in range(n):
        xa, xb = x0 + k * dx, x0 + (k + 1) * dx
        b.append(
            f'<line x1="{xa}" y1="{top}" x2="{xb}" y2="{top + drop}" stroke="{BLUE}" stroke-width="5" stroke-linecap="round"/>'
        )
        b.append(_arrow(xb, top + drop - 6, xb, top + 22, ORANGE, 5))
    b.append(
        f'<line x1="{x0}" y1="34" x2="{x0 + 44}" y2="34" stroke="{BLUE}" stroke-width="5" stroke-linecap="round"/>'
    )
    b.append(text(x0 + 56, 40, "the model's forecast loses momentum", 18, "start", INK, 600))
    b.append(_arrow(x0 + 450, 46, x0 + 450, 32, ORANGE, 5))
    b.append(text(x0 + 468, 40, "the analysis puts it back", 18, "start", INK, 600))
    b.append(
        text(26, 0.5 * (top + base), "angular momentum", 18, "middle", INK, 600).replace(
            "<text ", f'<text transform="rotate(-90 26 {0.5 * (top + base)})" ', 1
        )
    )
    return svg(
        W,
        H,
        "".join(b),
        "A sawtooth: inside each twelve-hour window the model's angular momentum falls away from what the observations say, and at each window start, 09 and 21 UTC, the analysis lifts it back.",
        "art",
    )
