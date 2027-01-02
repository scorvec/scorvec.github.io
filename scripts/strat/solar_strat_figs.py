"""Inline SVG for the solar study page (solar_strat_page.py): the cartoons of each proposed route and the charts drawn
from the results. Every function returns one <svg> string that scales with its container; text sizes are in the
drawing's own units, chosen so a 480-unit panel reads at body size in a half-width column.
"""

from __future__ import annotations

import html
import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from svgdraw import GRID, INK, MUTED, badge, esc, head, lin, pill, svg, text, wave

BLUE, ORANGE = "#2f6fb0", "#c8611f"  # the two series colours
NIGHT, SKY, AMBER, NOX, OZONE = "#16284a", "#dfeaf5", "#f2a93b", "#8a5fb5", "#2f9c8f"
TS, LS, HS = 16, 16.5, 17  # text in a 480-unit panel: ticks, labels, titles


def num(x: float, d: int = 1) -> str:
    return ("−" if x < 0 else "+") + f"{abs(x):.{d}f}"


def molecule(x: float, y: float, n: int, r: float = 8, fill: str = OZONE) -> str:
    """Oxygen as joined circles: one atom, an O2 pair or a bent O3."""
    at = {1: [(0, 0)], 2: [(-0.8, 0), (0.8, 0)], 3: [(-1.45, 0.45), (0, -0.45), (1.45, 0.45)]}[n]
    return "".join(
        f'<circle cx="{x + ax * r:.1f}" cy="{y + ay * r:.1f}" r="{r}" fill="{fill}" stroke="#fff" stroke-width="1.5"/>'
        f'<circle cx="{x + (ax - 0.32) * r:.1f}" cy="{y + (ay - 0.32) * r:.1f}" r="{0.28 * r:.1f}" fill="#fff" '
        'fill-opacity="0.45"/>'
        for ax, ay in at
    )


def swirl(
    x: float,
    y: float,
    r: float,
    colour: str = "#fff",
    width: float = 4,
    stretch: float = 1.0,
    tilt: float = 0.0,
    dash: str = "",
) -> str:
    """The vortex seen from above: three arcs about one centre, turning anticlockwise (the northern vortex), each
    ending in an arrowhead. stretch > 1 pulls it into an ellipse tilted by `tilt` degrees: a disturbed vortex."""
    t = math.radians(tilt)
    out = []
    for k in range(3):
        rr, a0 = r * (1 - 0.27 * k), math.radians(120 * k + 30)
        pts = []
        for i in range(41):
            a = a0 - math.radians(230) * i / 40  # anticlockwise on the screen: the angle falls
            px, py = rr * stretch * math.cos(a), rr / stretch * math.sin(a)
            pts.append((x + px * math.cos(t) - py * math.sin(t), y + px * math.sin(t) + py * math.cos(t)))
        (xa, ya), (xb, yb) = pts[-4], pts[-1]
        d = "M" + " L".join(f"{px:.1f} {py:.1f}" for px, py in pts[:-2])
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linecap="round"{da}/>'
            + head(xb, yb, math.degrees(math.atan2(yb - ya, xb - xa)), width * 3.4, colour)
        )
    return "".join(out)


def aurora(x0: float, x1: float, top: float, bottom: float, gid: str) -> str:
    """An aurora curtain between x0 and x1: a gently folded band, bright along its lower edge and fading upward, with
    fine rays. gid: the id of a vertical gradient defined in the drawing (aurora_gradient)."""
    n, w = 4, (x1 - x0) / 4

    def edge(y: float, amp: float, xs: list) -> str:  # smooth half-waves through the points
        return " ".join(
            f"Q{(xa + xb) / 2:.1f} {y + (amp if k % 2 else -amp):.1f} {xb:.1f} {y:.1f}"
            for k, (xa, xb) in enumerate(itertools.pairwise(xs))
        )

    xs = [x0 + w * i for i in range(n + 1)]
    d = f"M{x0:.1f} {top:.1f} {edge(top, 5, xs)} L{x1:.1f} {bottom:.1f} {edge(bottom, 8, xs[::-1])} Z"
    rays = "".join(
        f'<line x1="{xx:.1f}" y1="{top + 8:.1f}" x2="{xx:.1f}" y2="{bottom - 6:.1f}" stroke="#d6ffe6" '
        'stroke-opacity="0.3" stroke-width="1.5" stroke-linecap="round"/>'
        for xx in (x0 + (x1 - x0) * (i + 0.5) / 9 for i in range(9))
    )
    return f'<path d="{d}" fill="url(#{gid})"/>{rays}'


def aurora_gradient(gid: str) -> str:
    return (
        f'<linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7be0a4" stop-opacity="0"/>'
        '<stop offset="0.75" stop-color="#7be0a4" stop-opacity="0.55"/><stop offset="1" stop-color="#b8f5cf" '
        'stop-opacity="0.9"/></linearGradient>'
    )


def sun(x: float, y: float, r: float, rays: int = 12, spots: bool = False) -> str:
    out = []
    for k in range(rays):
        a = 2 * math.pi * k / rays
        out.append(
            f'<line x1="{x + 1.25 * r * math.cos(a):.1f}" y1="{y + 1.25 * r * math.sin(a):.1f}" '
            f'x2="{x + 1.6 * r * math.cos(a):.1f}" y2="{y + 1.6 * r * math.sin(a):.1f}" stroke="{AMBER}" '
            f'stroke-width="{max(2.5, r / 9):.1f}" stroke-linecap="round"/>'
        )
    out.append(
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="#f7c948" stroke="{AMBER}" stroke-width="{max(2, r / 14):.1f}"/>'
    )
    if spots:
        for dx, dy, s in ((-0.35, -0.2, 0.16), (0.3, 0.25, 0.12), (0.15, -0.4, 0.09)):
            out.append(f'<circle cx="{x + dx * r:.1f}" cy="{y + dy * r:.1f}" r="{s * r:.1f}" fill="#b0701a"/>')
    return "".join(out)


# ── cartoons ─────────────────────────────────────────────────────────────────
def cartoon_routes(part: int | None = None) -> str:
    """The three proposed routes on one slice of the winter atmosphere, equator to North Pole. part 0 / 1 is the
    phone form's tropical / polar half: a whole drawing of its own (its own corners, layer labels and gradients), with
    route 1's arrow leaving the first half's right edge and entering the second's left one."""
    W, H, G = 960, 470, 400  # G: the ground's top
    x0, w = {None: (0, W), 0: (0, 500), 1: (440, 520)}[part]
    tro, pol = part in (None, 0), part in (None, 1)  # which routes' pieces this drawing carries
    k = "sr" if part is None else f"sr{part}"  # gradient / clip ids, unique per drawing on the page
    b = [
        "<defs>"
        f'<linearGradient id="{k}-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{NIGHT}"/>'
        '<stop offset="0.36" stop-color="#3b5f8f"/><stop offset="0.68" stop-color="#a9c4de"/>'
        '<stop offset="1" stop-color="#eaf2f9"/></linearGradient>'
        f'<linearGradient id="{k}-night" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{NIGHT}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{NIGHT}" stop-opacity="0.72"/></linearGradient>'
        f'<radialGradient id="{k}-warm"><stop offset="0" stop-color="#f08a3c" stop-opacity="0.75"/>'
        '<stop offset="1" stop-color="#f08a3c" stop-opacity="0"/></radialGradient>'
        + aurora_gradient(f"{k}-aur")
        + f'<clipPath id="{k}-clip"><rect x="{x0}" width="{w}" height="{H}" rx="14"/></clipPath></defs>'
        f'<g clip-path="url(#{k}-clip)"><rect width="{W}" height="{G}" fill="url(#{k}-sky)"/>'
        f'<rect x="560" width="{W - 560}" height="{G}" fill="url(#{k}-night)"/>'
    ]
    for sx, sy in ((700, 40), (760, 95), (612, 118), (790, 172), (948, 200), (742, 140), (944, 346), (808, 60)):
        b.append(f'<circle cx="{sx}" cy="{sy}" r="1.8" fill="#fff" fill-opacity="0.85"/>')
    b.append(  # the ground: ocean, then the ice cap
        f'<rect y="{G}" width="{W}" height="{H - G}" fill="#5f8fa8"/><rect x="770" y="{G}" width="190" height="{H - G}" fill="#f4f7fa"/>'
        f'<path d="M0 {G} Q140 {G - 16} 250 {G} Z" fill="#7fa86b"/>'
    )
    b.extend(  # stratopause, tropopause
        f'<line x1="0" y1="{y}" x2="{W}" y2="{y}" stroke="#fff" stroke-opacity="0.55" stroke-width="1.5" stroke-dasharray="3 7"/>'
        for y in (150, 325)
    )
    lx, la = (452, "start") if part == 1 else (496, "end")  # the polar half has them on its left edge
    for y, s, f in ((140, "mesosphere", "#fff"), (316, "stratosphere", INK), (391, "troposphere", INK)):
        b.append(text(lx, y, s, 15, la, f, 600))
    for x, s, a in (
        (16, "Equator", "start"),
        (330, "30°N", "middle"),
        (640, "60°N", "middle"),
        (944, "North Pole", "end"),
    ):
        if x0 <= x <= x0 + w:
            b.append(text(x, G + 45, s, 17, a, "#fff" if x < 770 else INK, 600))
    b.extend(f'<line x1="{x}" y1="{G}" x2="{x}" y2="{G + 10}" stroke="#fff" stroke-width="2"/>' for x in (330, 640))
    # route 1 on its way to the vortex: across the whole drawing, or out of the tropical half / into the polar one
    arrow = {
        None: ("M440 232 C500 214 540 212 590 216", (600, 217, 4)),
        0: ("M440 232 C454 227 466 223 476 221", (486, 219, -12)),
        1: ("M452 228 C500 214 540 212 590 216", (600, 217, 4)),
    }[part]
    b.append(
        f'<path d="{arrow[0]}" fill="none" stroke="#fff" stroke-width="4" stroke-dasharray="2 9" stroke-linecap="round"/>'
        + head(*arrow[1], 14, "#fff")
    )
    b.append(  # the particles' path from the Sun to the aurora
        '<path d="M124 28 C400 2 760 2 866 36" fill="none" stroke="#ffe9a8" stroke-width="2.5" stroke-dasharray="1 10" stroke-linecap="round"/>'
    )
    if tro:
        b.append(sun(66, 64, 40, 14))
        # 1: ultraviolet into the tropical upper stratosphere, ozone, warmth, then the question for the vortex
        for (u0, v0), (u1, v1) in (((105, 120), (248, 198)), ((122, 103), (296, 186)), ((132, 82), (356, 204))):
            b.append(
                f'<path d="{wave(u0, v0, u1, v1, 7, 6)}" fill="none" stroke="{AMBER}" stroke-width="3" stroke-linecap="round"/>'
            )
            b.append(head(u1 + 5, v1 + 3, math.degrees(math.atan2(v1 - v0, u1 - u0)), 12, AMBER))
        b.append(f'<ellipse cx="310" cy="238" rx="120" ry="52" fill="url(#{k}-warm)"/>')
        for mx, my in ((258, 232), (312, 246), (366, 230)):
            b.append(molecule(mx, my, 3, 7))
        b.append(pill(310, 298, "more ozone, warmer air"))
        b.append(badge(214, 222, 1))
        # 3: the QBO over the equator
        b.append(
            f'<line x1="60" y1="262" x2="150" y2="262" stroke="{BLUE}" stroke-width="6" stroke-linecap="round"/>'
            + head(164, 262, 0, 16, BLUE)
        )
        b.append(
            f'<line x1="74" y1="288" x2="164" y2="288" stroke="{ORANGE}" stroke-width="6" stroke-linecap="round"/>'
            + head(60, 288, 180, 16, ORANGE)
        )
        b.append(pill(112, 234, "QBO winds"))
        b.append(badge(30, 275, 3))
    if pol:
        # the vortex
        b.append(f'<circle cx="672" cy="216" r="62" fill="{BLUE}" fill-opacity="0.35"/>' + swirl(672, 216, 50))
        b.append(pill(672, 312, "polar vortex"))
        # 2: particles to the pole, nitrogen oxides, descent
        b.append(aurora(830, 930, 36, 90, f"{k}-aur"))
        for nx, ny in ((858, 112), (880, 124), (902, 110)):
            b.append(f'<circle cx="{nx}" cy="{ny}" r="7.5" fill="{NOX}" stroke="#fff" stroke-width="1.5"/>')
        b.append(
            '<line x1="880" y1="142" x2="880" y2="226" stroke="#fff" stroke-width="4" stroke-linecap="round"/>'
            + head(880, 238, 90, 14, "#fff")
        )
        b.append(
            '<path d="M858 250 C820 252 780 240 748 228" fill="none" stroke="#fff" stroke-width="4" stroke-dasharray="2 9" stroke-linecap="round"/>'
            + head(740, 224, 205, 14, "#fff")
        )
        b.append(pill(852, 290, "ozone destroyed"))
        b.append(pill(832, 124, "nitrogen oxides", 17, "end"))
        b.append(badge(932, 118, 2))
    b.append("</g>")
    out = svg(
        W,
        H,
        "".join(b),
        "Cartoon: a slice of the winter atmosphere from the equator to the North Pole, with the three proposed routes from the Sun to the polar vortex.",
        "cartoon",
    )
    if part is not None:
        out = out.replace(f'viewBox="0 0 {W} {H}"', f'viewBox="{x0} 0 {w} {H}"', 1)
    if part == 1:  # the first half carries the drawing's label for a screen reader
        out = re.sub(r' role="img" aria-label="[^"]*"', ' aria-hidden="true"', out, count=1)
    return out


def cartoon_ozone() -> str:
    """Ultraviolet splits O2; each atom joins another O2 to make ozone."""
    W, H = 480, 236
    red = "#d0603a"
    b = [f'<rect width="{W}" height="{H}" rx="12" fill="{SKY}"/>']
    b.append(sun(40, 40, 18, 10))
    b.append(
        f'<path d="{wave(61, 64, 86, 90, 3, 5)}" fill="none" stroke="{AMBER}" stroke-width="3" stroke-linecap="round"/>'
        + head(90, 94, 47, 11, AMBER)
    )
    b.append(molecule(108, 112, 2, 14, red))
    b.append(f'<line x1="150" y1="112" x2="178" y2="112" stroke="{INK}" stroke-width="2.5"/>' + head(188, 112, 0, 11))
    b.extend(  # each freed atom beside an oxygen molecule
        molecule(226, y, 1, 14, red) + text(254, y + 7, "+", 22, "middle", INK, 600) + molecule(294, y, 2, 14, red)
        for y in (82, 142)
    )
    b.append(f'<line x1="338" y1="112" x2="366" y2="112" stroke="{INK}" stroke-width="2.5"/>' + head(376, 112, 0, 11))
    b.extend(molecule(426, y, 3, 12, OZONE) for y in (82, 142))
    for x, s1, s2 in (
        (100, "ultraviolet splits", "an oxygen molecule"),
        (268, "each atom joins", "another molecule"),
        (426, "two ozone", "molecules"),
    ):
        b.append(text(x, 196, s1, 15.5, "middle", INK, 600) + text(x, 217, s2, 15.5, "middle", INK, 600))
    return svg(
        W,
        H,
        "".join(b),
        "Cartoon: ultraviolet light splits an oxygen molecule into two atoms; each joins another oxygen molecule to make ozone.",
        "cartoon",
    )


def cartoon_two_ozones() -> str:
    """Where ozone is made and where it ends up: sunlight makes it in the tropical upper stratosphere, the slow
    overturning carries it poleward and down, and nothing is made in the polar night."""
    W, H, G = 480, 344, 302
    b = [
        "<defs>"
        f'<linearGradient id="so-night" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{NIGHT}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{NIGHT}" stop-opacity="0.8"/></linearGradient>'
        '<radialGradient id="so-warm"><stop offset="0" stop-color="#f08a3c" stop-opacity="0.7"/>'
        '<stop offset="1" stop-color="#f08a3c" stop-opacity="0"/></radialGradient>'
        f'<clipPath id="so-clip"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>'
        f'<g clip-path="url(#so-clip)"><rect width="{W}" height="{H}" fill="{SKY}"/>'
        f'<rect x="300" width="180" height="{G}" fill="url(#so-night)"/>'
        f'<rect y="{G}" width="{W}" height="{H - G}" fill="#5f8fa8"/><rect x="392" y="{G}" width="88" height="{H - G}" fill="#f4f7fa"/>'
        f'<path d="M0 232 C160 232 320 262 {W} 270" fill="none" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="3 7"/>'
    ]
    b.append(text(12, G + 28, "Equator", 16, "start", "#fff", 600) + text(W - 12, G + 28, "Pole", 16, "end", INK, 600))
    b.append(text(84, 258, "bottom of the stratosphere", 14, "start", MUTED))
    b.append('<path d="M436 22 a17 17 0 1 0 14 26 a13 13 0 1 1 -14 -26 Z" fill="#f4ecc8"/>')  # the moon
    b.append(sun(40, 40, 17, 10))
    for (x0, y0), (x1, y1) in (((54, 66), (96, 88)), ((67, 52), (136, 76))):
        b.append(
            f'<path d="{wave(x0, y0, x1, y1, 4, 5)}" fill="none" stroke="{AMBER}" stroke-width="3" stroke-linecap="round"/>'
        )
        b.append(head(x1 + 5, y1 + 3, math.degrees(math.atan2(y1 - y0, x1 - x0)), 11, AMBER))
    b.append('<ellipse cx="124" cy="116" rx="76" ry="36" fill="url(#so-warm)"/>')
    b.extend(molecule(mx, my, 3, 6.5) for mx, my in ((92, 112), (126, 124), (158, 110)))
    for d, hx, hy in (  # the overturning: up in the tropics, poleward aloft, down over the pole
        ("M34 250 C34 118 150 48 300 60 S440 120 442 196", 442, 208),
        ("M54 250 C58 200 170 186 270 184 S350 196 352 212", 352, 224),
    ):
        b.append(
            f'<path d="{d}" fill="none" stroke="{BLUE}" stroke-width="3.5" stroke-linecap="round"/>'
            + head(hx, hy, 90, 13, BLUE)
        )
    b.extend(
        molecule(mx, my, 3, 6.5) for mx, my in ((330, 252), (368, 258), (406, 250), (444, 258), (388, 228), (456, 234))
    )
    b.append(pill(124, 170, "made here", 16) + pill(286, 112, "carried poleward and down", 16))
    b.append(pill(392, 291, "ends up here", 16) + pill(370, 152, "polar night", 16))
    b.append("</g>")
    return svg(
        W,
        H,
        "".join(b),
        "Cartoon: ozone is made by sunlight in the tropical upper stratosphere, carried poleward and downward by the slow overturning, and ends up in the lower stratosphere at high latitudes; none is made in the polar night.",
        "cartoon",
    )


def cartoon_particles() -> str:
    """The winter pole: particles make nitrogen oxides high up, the vortex's air sinks, ozone is destroyed."""
    W, H, G = 480, 400, 356
    b = [
        "<defs>"
        '<linearGradient id="sp-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0d1b36"/>'
        '<stop offset="1" stop-color="#34507e"/></linearGradient>'
        + aurora_gradient("sp-aur")
        + f'<clipPath id="sp-clip"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>'
        f'<g clip-path="url(#sp-clip)"><rect width="{W}" height="{H}" fill="url(#sp-sky)"/>'
    ]
    for sx, sy in ((40, 36), (150, 140), (120, 236), (440, 142), (452, 196), (410, 250), (70, 336), (140, 40)):
        b.append(f'<circle cx="{sx}" cy="{sy}" r="1.8" fill="#fff" fill-opacity="0.85"/>')
    b.append('<path d="M420 36 a22 22 0 1 0 18 34 a17 17 0 1 1 -18 -34 Z" fill="#f4ecc8"/>')  # the moon
    b.append(
        f'<rect y="{G}" width="{W}" height="{H - G}" fill="#f4f7fa"/>'
        + text(W / 2, G + 29, "North Pole, in the dark all winter", 16, "middle", INK, 600)
    )
    # the vortex's walls
    for sgn in (-1, 1):
        x = 284 + sgn * 90
        b.append(
            f'<path d="M{x} 74 C{x + sgn * 22} 150 {x - sgn * 14} 250 {x + sgn * 10} {G}" fill="none" stroke="#9fc1ea" '
            'stroke-width="3" stroke-dasharray="7 7"/>'
        )
    b.extend(  # the particles coming in, then the aurora they light
        f'<line x1="{x - 14}" y1="-4" x2="{x}" y2="30" stroke="#ffe9a8" stroke-width="2.5" stroke-dasharray="1 8" stroke-linecap="round"/>'
        for x in (226, 255, 284, 313, 342)
    )
    b.append(aurora(210, 358, 26, 72, "sp-aur"))
    for nx, ny in ((256, 94), (284, 106), (312, 92)):
        b.append(f'<circle cx="{nx}" cy="{ny}" r="9" fill="{NOX}" stroke="#fff" stroke-width="1.5"/>')
    b.extend(
        f'<line x1="{x}" y1="128" x2="{x}" y2="232" stroke="#fff" stroke-width="4" stroke-linecap="round"/>'
        + head(x, 244, 90, 14, "#fff")
        for x in (256, 312)
    )
    for k, (mx, my) in enumerate(((240, 292), (284, 278), (328, 294))):  # ozone, two of the three struck out
        b.append(molecule(mx, my, 3, 7.5, OZONE if k == 1 else "#7fb8b0"))
        if k != 1:
            b.append(
                f'<path d="M{mx - 14} {my - 12} L{mx + 14} {my + 14} M{mx + 14} {my - 12} L{mx - 14} {my + 14}" stroke="#ff9d7a" stroke-width="3.5" stroke-linecap="round"/>'
            )
    for n, y, s1, s2 in (
        (1, 92, "particles make", "nitrogen oxides"),
        (2, 180, "the air sinks", "all winter"),
        (3, 286, "ozone is", "destroyed"),
    ):
        b.append(
            badge(24, y, n, 13)
            + text(46, y - 4, s1, 15.5, "start", "#fff", 600)
            + text(46, y + 16, s2, 15.5, "start", "#fff", 600)
        )
    for y, s in ((98, "80 km"), (290, "40 km")):
        b.append(text(W - 12, y + 5, s, 15, "end", "#cfe0f5", 600))
    b.append("</g>")
    return svg(
        W,
        H,
        "".join(b),
        "Cartoon: over the winter pole, particles make nitrogen oxides near 80 km, the air sinks inside the vortex all winter, and ozone is destroyed near 40 km.",
        "cartoon",
    )


def cartoon_qbo() -> str:
    """The claim of Labitzke and van Loon: the vortex's answer to the Sun depends on the QBO's phase."""
    W, H = 480, 380
    cx, cy = (215, 380), (150, 290)
    b = [f'<rect width="{W}" height="{H}" rx="12" fill="{SKY}"/>']
    for x, s, big in ((cx[0], "quiet Sun", False), (cx[1], "active Sun", True)):
        r = 17 if big else 13
        b.append(sun(x - 52, 38, r, 10, big) + text(x - 44 + 1.6 * r, 44, s, 16, "start", INK, 600))
    for y, s, col, ang in ((cy[0], "QBO westerly", BLUE, 0), (cy[1], "QBO easterly", ORANGE, 180)):
        x0, x1 = (30, 86) if ang == 0 else (100, 44)
        b.append(
            f'<line x1="{x0}" y1="{y - 22}" x2="{x1}" y2="{y - 22}" stroke="{col}" stroke-width="6" stroke-linecap="round"/>'
            + head(x1 + (14 if ang == 0 else -14), y - 22, ang, 16, col)
        )
        b.append(text(18, y + 12, s, 16, "start", INK, 600))
    for i, x in enumerate(cx):
        for j, y in enumerate(cy):
            strong = i == j  # west + quiet and east + active: strong; the other two weak
            b.append(f'<rect x="{x - 76}" y="{y - 64}" width="152" height="128" rx="10" fill="#fff"/>')
            if strong:
                b.append(
                    f'<circle cx="{x}" cy="{y - 10}" r="34" fill="{BLUE}" fill-opacity="0.2"/>'
                    + swirl(x, y - 10, 30, BLUE, 3.5)
                )
            else:
                b.append(  # stretched and pushed off the pole
                    f'<ellipse cx="{x}" cy="{y - 10}" rx="56" ry="24" transform="rotate(-18 {x} {y - 10})" '
                    f'fill="{ORANGE}" fill-opacity="0.16"/>'
                    + swirl(x, y - 10, 30, ORANGE, 3.5, stretch=1.7, tilt=-18, dash="7 6")
                )
            b.append(
                text(
                    x,
                    y + 52,
                    "strong vortex" if strong else "weak vortex",
                    16,
                    "middle",
                    BLUE if strong else ORANGE,
                    700,
                )
            )
    return svg(
        W,
        H,
        "".join(b),
        "Cartoon of the claim: with the QBO westerly the vortex is strong under a quiet Sun and weak under an active one; with the QBO easterly the reverse.",
        "cartoon",
    )


# ── charts ───────────────────────────────────────────────────────────────────
def _frame(x0, x1, y0, y1, xlim, xticks, xlabel, fmt="{:g}") -> str:
    """Vertical gridlines, x tick labels and the x-axis title of a panel (kept inside a 480-unit width)."""
    b = []
    for v in xticks:
        x = lin(v, *xlim, x0, x1)
        b.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y1}" stroke="{GRID}" stroke-width="1"/>')
        b.append(text(x, y1 + 22, fmt.format(v).replace("-", "−"), TS, "middle", MUTED))
    half = 0.235 * LS * len(html.unescape(xlabel))
    b.append(text(min(max((x0 + x1) / 2, half + 4), 476 - half), y1 + 48, xlabel, LS, "middle", MUTED))
    return "".join(b)


def _legend(items: list, x: float, y: float) -> str:
    b = []
    for name, colour in items:
        b.append(
            f'<circle cx="{x + 6}" cy="{y - 6}" r="6.5" fill="{colour}"/>' + text(x + 19, y, name, LS, "start", INK)
        )
        x += 36 + 0.47 * LS * len(html.unescape(name))
    return "".join(b)


def forest(
    rows: list,
    series: list,
    xlim: tuple,
    xticks: list,
    xlabel: str,
    label: str,
    left: float = 150,
    row_h: float = 46,
    fmt: str = "{:g}",
    unit: str = "",
    d: int = 1,
) -> str:
    """Estimates with their 95% intervals, a row per label. series: [(name, colour, [(beta, half) | None per row])],
    half being the interval's half-width."""
    W, top = 480, 46 if len(series) > 1 else 14
    x0, x1, y0 = left, W - 18, top
    y1 = y0 + row_h * len(rows)
    b = [_frame(x0, x1, y0, y1, xlim, xticks, xlabel, fmt)]
    if len(series) > 1:
        b.append(_legend([(n, c) for n, c, _ in series], min(x0, 150), 24))
    xz = lin(0, *xlim, x0, x1)
    b.append(f'<line x1="{xz:.1f}" y1="{y0}" x2="{xz:.1f}" y2="{y1}" stroke="{INK}" stroke-width="1.5"/>')
    for i, r in enumerate(rows):
        yc = y0 + row_h * (i + 0.5)
        lines = r.split("|")
        for k, s in enumerate(lines):
            b.append(text(x0 - 12, yc + 6 + 20 * (k - (len(lines) - 1) / 2), s, LS, "end", INK))
        for k, (name, colour, vals) in enumerate(series):
            if vals[i] is None:
                continue
            beta, half = vals[i]
            y = yc + (k - (len(series) - 1) / 2) * 15
            a, c = max(xlim[0], beta - half), min(xlim[1], beta + half)
            tip = f"{html.unescape(r).replace('|', ' ')}{', ' + name if len(series) > 1 else ''}: {num(beta, d)} ± {half:.{d}f}{unit}"
            b.append(
                f"<g><title>{esc(tip)}</title>"
                f'<line x1="{lin(a, *xlim, x0, x1):.1f}" y1="{y:.1f}" x2="{lin(c, *xlim, x0, x1):.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="2.5" stroke-linecap="round"/>'
                f'<circle cx="{lin(beta, *xlim, x0, x1):.1f}" cy="{y:.1f}" r="5.5" fill="{colour}" stroke="#fff" stroke-width="2"/></g>'
            )
    return svg(W, y1 + 60, "".join(b), label)


def scatter(
    xs,
    ys,
    tips: list,
    xlim: tuple,
    ylim: tuple,
    xticks: list,
    yticks: list,
    xlabel: str,
    ylabel: str,
    label: str,
    title: str = "",
    colour: str = BLUE,
    note: str = "",
    first=None,
    notes: tuple = (),
) -> str:
    """Points with their least-squares line; `note` is written in the top corner (the correlation). With `first` (a
    mask of the points in the first of two groups) that group is drawn filled with a solid line and the rest open with
    a dashed one, and `notes` holds a line of the key for each, drawn in a row above the frame."""
    drop = 28 if notes else 0  # room for that row
    W, H, x0, x1, y0, y1 = 480, 396 + drop, 56, 464, 66 + drop, 322 + drop
    xs, ys = np.array(xs, float), np.array(ys, float)
    b = [text(8, 22, title, HS, "start", INK, 600), text(8, 46, ylabel, LS, "start", MUTED)]
    b.append(_frame(x0, x1, y0, y1, xlim, xticks, xlabel))
    for v in yticks:
        y = lin(v, *ylim, y1, y0)
        b.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{INK if v == 0 else GRID}" stroke-width="{1.5 if v == 0 else 1}"/>'
        )
        b.append(text(x0 - 9, y + 6, f"{v:g}".replace("-", "−"), TS, "end", MUTED))
    ok = np.isfinite(xs) & np.isfinite(ys)
    solid = np.ones(len(xs), bool) if first is None else np.array(first, bool)
    for grp, dash in ((ok & solid, "7 5" if first is None else ""), (ok & ~solid, "7 5")):
        if grp.sum() < 3:
            continue
        c = np.polyfit(xs[grp], ys[grp], 1)
        xa, xb = xs[grp].min(), xs[grp].max()
        b.append(
            f'<line x1="{lin(xa, *xlim, x0, x1):.1f}" y1="{lin(np.polyval(c, xa), *ylim, y1, y0):.1f}" x2="{lin(xb, *xlim, x0, x1):.1f}" '
            f'y2="{lin(np.polyval(c, xb), *ylim, y1, y0):.1f}" stroke="{INK}" stroke-width="2"'
            + (f' stroke-dasharray="{dash}"' if dash else "")
            + "/>"
        )
    for x, y, tip, full in zip(xs, ys, tips, solid):
        if np.isfinite(x) and np.isfinite(y):
            look = (
                f'fill="{colour}" fill-opacity="0.85" stroke="#fff" stroke-width="1.5"'
                if full
                else f'fill="#fff" stroke="{colour}" stroke-width="2"'
            )
            b.append(
                f'<circle cx="{lin(x, *xlim, x0, x1):.1f}" cy="{lin(y, *ylim, y1, y0):.1f}" r="{5.5 if full else 4.8}" {look}>'
                f"<title>{esc(tip)}</title></circle>"
            )
    if note:
        b.append(text(x1 - 4, y0 + 22, note, HS, "end", INK, 600))
    x = 8.0
    for full, s in notes:  # a dot in the group's style, then its line of text
        look = f'fill="{colour}"' if full else f'fill="#fff" stroke="{colour}" stroke-width="2"'
        b.append(
            f'<circle cx="{x + 6:.1f}" cy="66" r="{5.5 if full else 4.8}" {look}/>'
            + text(x + 19, 72, s, LS, "start", INK, 600)
        )
        x += 40 + 0.5 * LS * len(html.unescape(s))
    return svg(W, H, "".join(b), label)


def bars(groups: list, ymax: float, yticks: list, ylabel: str, label: str, title: str = "") -> str:
    """Bars in groups: [(group label, [(name, colour, value, note)])]; each bar carries its note above it and the
    names make the legend."""
    W, H, x0, x1, y0, y1 = 480, 380, 56, 464, 96, 300
    b = [text(8, 22, title, HS, "start", INK, 600), text(8, 46, ylabel, LS, "start", MUTED)]
    names = list(dict.fromkeys((n, c) for _, rows in groups for n, c, _, _ in rows))
    b.append(_legend(names, 8, 74))
    for v in yticks:
        y = lin(v, 0, ymax, y1, y0)
        b.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{INK if v == 0 else GRID}" stroke-width="{1.5 if v == 0 else 1}"/>'
        )
        b.append(text(x0 - 9, y + 6, f"{v:g}", TS, "end", MUTED))
    gw = (x1 - x0) / len(groups)
    for i, (glabel, rows) in enumerate(groups):
        bw = min(70.0, (gw - 44) / len(rows))
        left = x0 + i * gw + (gw - bw * len(rows) - 2 * (len(rows) - 1)) / 2
        for k, (name, colour, value, note) in enumerate(rows):
            x, y = left + k * (bw + 2), lin(value, 0, ymax, y1, y0)
            b.append(
                f'<path d="M{x:.1f} {y1} V{y + 4:.1f} Q{x:.1f} {y:.1f} {x + 4:.1f} {y:.1f} H{x + bw - 4:.1f} Q{x + bw:.1f} {y:.1f} '
                f'{x + bw:.1f} {y + 4:.1f} V{y1} Z" fill="{colour}"><title>{esc(f"{glabel}, {name}: {value:.2f} ({note})")}</title></path>'
                if y1 - y > 4
                else f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(1.5, y1 - y):.1f}" fill="{colour}"/>'
            )
            b.append(text(x + bw / 2, y - 8, note, TS, "middle", INK, 600))
        b.append(text(x0 + (i + 0.5) * gw, y1 + 26, glabel, LS, "middle", INK))
    return svg(W, H, "".join(b), label)


def timeline(years: list, wind: list, flux: list, used: set, active: float, label: str, narrow: bool = False) -> str:
    """The vortex wind of every winter above the solar flux of the same winters; the winters with a flux above
    `active` shaded through both. narrow: drawn half as wide, with the same type, for a phone."""
    W, x0, x1 = (500, 44, 436) if narrow else (960, 56, 880)
    a0, a1, b0, b1 = 46, 256, 326, 440  # the two panels' tops and bottoms
    xlim = (years[0] - 1, years[-1] + 1)
    wl, fl = (0, 60), (50, 250)
    X = [lin(y, *xlim, x0, x1) for y in years]
    step = X[1] - X[0]
    b = []
    k = 0
    while k < len(years):  # runs of winters with the flux above `active`
        if flux[k] > active:
            j = k
            while j + 1 < len(years) and flux[j + 1] > active:
                j += 1
            b.append(
                f'<rect x="{X[k] - step / 2:.1f}" y="{a0}" width="{X[j] - X[k] + step:.1f}" height="{b1 - a0}" fill="{ORANGE}" fill-opacity="0.11"/>'
            )
            k = j
        k += 1
    top = (
        "Vortex wind, December–February (m/s)"
        if narrow
        else "Polar vortex: December–February zonal-mean zonal wind at 60°N, 10 hPa (m/s)"
    )
    b.append(text(x0, 22, top, 18, "start", INK, 600))
    b.append(text(x0, 304, "Solar cycle: 10.7 cm flux, the same winters", 18, "start", INK, 600))
    for v in (0, 20, 40, 60):
        y = lin(v, *wl, a1, a0)
        b.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{INK if v == 0 else GRID}" stroke-width="1"/>'
            + text(x0 - 9, y + 6, str(v), 16, "end", MUTED)
        )
    for v in (100, 150, 200, 250):
        y = lin(v, *fl, b1, b0)
        b.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
            + text(x0 - 9, y + 6, str(v), 16, "end", MUTED)
        )
    for v in range(1960, years[-1] + 1, 20 if narrow else 10):
        x = lin(v, *xlim, x0, x1)
        b.append(text(x, b1 + 25, f"{v}/{(v + 1) % 100:02d}", 16, "middle", MUTED))
        b.append(f'<line x1="{x:.1f}" y1="{b1}" x2="{x:.1f}" y2="{b1 + 6}" stroke="{MUTED}" stroke-width="1"/>')
    wy = [lin(v, *wl, a1, a0) for v in wind]
    fy = [lin(v, *fl, b1, b0) for v in flux]
    mean = lin(float(np.mean(wind)), *wl, a1, a0)
    b.append(
        f'<line x1="{x0}" y1="{mean:.1f}" x2="{x1}" y2="{mean:.1f}" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 5"/>'
    )
    b.append(text(x1 + 8, mean + 6, "average", 16, "start", MUTED))
    b.append(
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(X, wy))}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>'
    )
    b.append(
        f'<polygon points="{X[0]:.1f},{b1} {" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(X, fy))} {X[-1]:.1f},{b1}" fill="{ORANGE}" fill-opacity="0.22"/>'
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(X, fy))}" fill="none" stroke="{ORANGE}" stroke-width="2.5" stroke-linejoin="round"/>'
    )
    for yr, x, y, v, f in zip(years, X, wy, wind, flux):
        tip = f"{yr}/{(yr + 1) % 100:02d}: wind {v:.0f} m/s, flux {f:.0f}" + (
            "" if yr in used else " (after an eruption, left out)"
        )
        fill = BLUE if yr in used else "#fff"
        b.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3 if narrow else 4.5}" fill="{fill}" stroke="{BLUE if yr not in used else "#fff"}" stroke-width="{1 if narrow else 1.5}"><title>{esc(tip)}</title></circle>'
        )
    return svg(W, b1 + 38, "".join(b), label, "chart" if narrow else "chart wide")


# ── the Sun itself (the page's introduction) ─────────────────────────────────
VIOLET, GOLD = "#7a4fb0", "#b0701a"  # ultraviolet and visible light


def cartoon_layers() -> str:
    """Temperature against height at the Sun's surface, quiet and magnetic, with the level each light leaves from."""
    W, H = 480, 400
    top, foot = 40, 330  # the drawing's highest level and the visible surface's foot
    b = [
        '<defs><linearGradient id="sl-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2a1a40"/>'
        '<stop offset="0.55" stop-color="#8a3a3a"/><stop offset="0.72" stop-color="#f2a93b"/>'
        '<stop offset="1" stop-color="#fbe08a"/></linearGradient>'
        f'<clipPath id="sl-clip"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>'
        f'<g clip-path="url(#sl-clip)"><rect width="{W}" height="{H}" fill="url(#sl-sky)"/>'
    ]
    quiet = f"M262 {foot} C206 292 196 262 200 236 C206 176 226 120 246 {top}"
    active = f"M268 {foot} C226 296 222 268 240 238 C276 182 330 128 372 {top}"
    b.append(
        f'<path d="{quiet} L372 {top} C330 128 276 182 240 238 C222 268 226 296 268 {foot} Z" fill="#fff" fill-opacity="0.2"/>'
        f'<path d="{quiet}" fill="none" stroke="#fff" stroke-width="4" stroke-dasharray="9 7"/>'
        f'<path d="{active}" fill="none" stroke="#fff" stroke-width="5"/>'
    )
    for y, colour, name in ((112, "#d9c2f5", "Ultraviolet"), (306, "#fff6cf", "Visible light")):
        b.append(
            f'<path d="{wave(404, y, 456, y, 4, 7)}" fill="none" stroke="{colour if y < 200 else GOLD}" stroke-width="4"/>'
            + head(472, y, 0, 15, colour if y < 200 else GOLD)
        )
        b.append(pill(12, y + 6, f"{name} leaves here", 16, "start"))
    b.append(pill(250, 28, "quiet Sun", 15.5, "end") + pill(390, 28, "magnetic patch", 15.5))
    b.append(
        text(W / 2, H - 18, "temperature &rarr;", 16, "middle", INK, 600)
        + '<line x1="24" y1="354" x2="456" y2="354" stroke="#1c1c1a" stroke-opacity="0.35" stroke-width="1.5"/>'
    )
    b.append("</g>")
    return svg(
        W,
        H,
        "".join(b),
        "Cartoon: temperature against height above the Sun's surface. Quiet and magnetic patches differ little where visible light leaves, low down, and much more higher up, where ultraviolet leaves.",
        "cartoon",
    )


def spectrum(edges: list, change: list, total: float) -> str:
    """The rise from solar minimum to maximum in each bin of wavelength, both axes logarithmic."""
    W, x0, x1, y0, y1 = 480, 58, 466, 44, 330
    lx, ly = (math.log10(edges[0]), math.log10(edges[-1])), (-2, 2)

    def X(v: float) -> float:
        return lin(math.log10(v), *lx, x0, x1)

    def Y(v: float) -> float:
        return lin(math.log10(v), *ly, y1, y0)

    b = [text(x0 - 44, 22, "Rise from solar minimum to maximum (%)", HS, "start", INK, 600)]
    for lo, hi, colour in ((edges[0], 242, VIOLET), (400, 700, "#f2c94c")):
        b.append(
            f'<rect x="{X(lo):.1f}" y="{y0}" width="{X(hi) - X(lo):.1f}" height="{y1 - y0}" fill="{colour}" fill-opacity="0.16"/>'
        )
    b.append(text(X(171), y1 - 12, "makes ozone", TS, "middle", VIOLET, 600))
    b.append(text(X(529), y0 + 22, "visible", TS, "middle", GOLD, 600))
    for v in (0.01, 0.1, 1, 10, 100):
        y = Y(v)
        b.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
            + text(x0 - 8, y + 6, f"{v:g}", TS, "end", MUTED)
        )
    b.extend(text(min(X(v), x1 - 14), y1 + 22, str(v), TS, "middle", MUTED) for v in (150, 200, 300, 400, 700, 1000))
    pts = []
    for lo, hi, v in zip(edges[:-1], edges[1:], change):
        y = Y(max(v, 10 ** ly[0]))
        pts += [f"{X(lo):.1f},{y:.1f}", f"{X(hi):.1f},{y:.1f}"]
    b.append(
        f'<line x1="{x0}" y1="{Y(total):.1f}" x2="{x1}" y2="{Y(total):.1f}" stroke="{INK}" stroke-width="1.8" stroke-dasharray="7 5"/>'
    )
    b.append(text(x0 + 6, Y(total) + 20, "all sunlight together", TS, "start", INK))
    b.append(
        f'<polyline points="{" ".join(pts)}" fill="none" stroke="{VIOLET}" stroke-width="3" stroke-linejoin="round"/>'
    )
    b.append(text(X(130), Y(change[0]) - 12, "Lyman-alpha", TS, "start", INK))
    b.append(text((x0 + x1) / 2, y1 + 48, "wavelength (nm)", LS, "middle", MUTED))
    return svg(W, y1 + 60, "".join(b), "Rise in sunlight from solar minimum to maximum against wavelength.")


def cycles(years: list, spots: list, bands: list, label: str, narrow: bool = False) -> str:
    """Yearly sunspot number above the change of sunlight since its quietest year; bands: (name, colour, values)."""
    W, x0, x1 = (500, 44, 398) if narrow else (960, 56, 800)
    a0, a1, b0, b1 = 46, 176, 246, 446
    xlim = (years[0] - 0.5, years[-1] + 0.5)
    X = [lin(y, *xlim, x0, x1) for y in years]
    top = 2 * math.ceil(max(max(v) for *_, v in bands) / 2)
    b = [
        text(x0, 22, "Sunspot number, yearly mean", 18, "start", INK, 600),
        text(x0, 224, "Sunlight, change from the quietest year (%)", 18, "start", INK, 600),
    ]
    step = X[1] - X[0]
    for v in (0, 100, 200):
        y = lin(v, 0, 280, a1, a0)
        b.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        b.append(text(x0 - 9, y + 6, str(v), 16, "end", MUTED))
    for x, yr, v in zip(X, years, spots):
        y = lin(v, 0, 280, a1, a0)
        b.append(
            f'<rect x="{x - 0.38 * step:.1f}" y="{y:.1f}" width="{0.76 * step:.1f}" height="{a1 - y:.1f}" fill="{ORANGE}"><title>{yr}: {v:.0f}</title></rect>'
        )
    for v in range(0, top + 1, 4):
        y = lin(v, 0, top, b1, b0)
        b.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        b.append(text(x0 - 9, y + 6, str(v), 16, "end", MUTED))
    marks = range(1950, years[-1] + 1, 20 if narrow else 10)
    b.extend(text(lin(v, *xlim, x0, x1), b1 + 25, str(v), 16, "middle", MUTED) for v in marks)
    ends = []
    for name, colour, vals in bands:
        ys = [lin(v, 0, top, b1, b0) for v in vals]
        b.append(
            f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in zip(X, ys))}" fill="none" stroke="{colour}" stroke-width="3" stroke-linejoin="round"/>'
        )
        ends.append([ys[-1], name, colour])
    for k in range(1, len(ends)):  # the names at the right, kept a line apart from the top down
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 20)
    lift = max(0, ends[-1][0] - (b1 - 2))
    b.extend(text(x1 + 8, y - lift + 5, name, 16, "start", colour, 600) for y, name, colour in ends)
    return svg(W, b1 + 38, "".join(b), label, "chart" if narrow else "chart wide")


def cartoon_storms() -> str:
    """Left: what one eruption sends and how long each part takes. Right: how far down each part gets."""
    W, H = 960, 420
    lanes = (96, 218, 340)
    b = [
        f'<defs><clipPath id="cs-clip"><rect width="472" height="{H}" rx="12"/></clipPath>'
        '<linearGradient id="cs-air" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0d1b36"/>'
        '<stop offset="0.62" stop-color="#5b83b8"/><stop offset="1" stop-color="#cfe3f5"/></linearGradient></defs>'
        f'<g clip-path="url(#cs-clip)"><rect width="472" height="{H}" fill="#0d1b36"/>'
        f'<circle cx="-70" cy="218" r="150" fill="#f7c948" stroke="{AMBER}" stroke-width="5"/>'
        '<circle cx="52" cy="180" r="9" fill="#b0701a"/><circle cx="46" cy="246" r="6" fill="#b0701a"/>'
    ]
    b.extend(
        f'<circle cx="{x}" cy="{y}" r="1.7" fill="#fff" fill-opacity="0.8"/>'
        for x, y in ((130, 30), (250, 22), (330, 158), (180, 280), (300, 396), (128, 404), (360, 284))
    )
    b.append('<circle cx="428" cy="218" r="30" fill="#2f6fb0" stroke="#cfe3f5" stroke-width="3"/>')
    b.append(
        '<path d="M410 204 q12 -14 24 -4 q6 12 -8 16 q-14 4 -16 -12 Z M428 230 q12 -6 16 4 q-6 12 -14 8 Z" fill="#6fae7a"/>'
    )
    b.extend(  # the magnetic field's shield, on the side facing the Sun
        f'<path d="M428 {218 - r} A{r} {r} 0 0 0 428 {218 + r}" fill="none" stroke="#8fd0c6" stroke-width="2.5"/>'
        for r in (48, 64)
    )
    b.append(
        f'<path d="{wave(96, lanes[0] + 22, 356, lanes[0] + 60, 18, 7)}" fill="none" stroke="#f7d774" stroke-width="3.5"/>'
    )
    b.append(head(374, lanes[0] + 63, 9, 17, "#f7d774"))
    b.extend(
        f'<circle cx="{104 + 16 * k}" cy="{lanes[1] + 16 + (7 if k % 2 else -7)}" r="4.5" fill="#ff9d7a"/>'
        for k in range(15)
    )
    b.append(head(358, lanes[1] + 16, 0, 17, "#ff9d7a"))
    b.append(
        f'<path d="M232 {lanes[2] - 20} q58 10 58 34 q0 26 -62 32 q26 -32 4 -66 Z" fill="{NOX}" fill-opacity="0.85" stroke="#d9c2f5" stroke-width="2.5"/>'
        f'<line x1="100" y1="{lanes[2] + 4}" x2="216" y2="{lanes[2] + 4}" stroke="#d9c2f5" stroke-width="2.5" stroke-dasharray="3 8" stroke-linecap="round"/>'
        + head(326, lanes[2] - 8, -18, 17, "#d9c2f5")
    )
    for y, name, when in (
        (lanes[0] - 22, "Flare: light", "8 minutes"),
        (lanes[1] - 34, "Protons", "minutes to hours"),
        (lanes[2] - 58, "Cloud of plasma", "18 hours to days"),
    ):
        b.append(text(112, y, name, 17, "start", "#fff", 700) + text(112, y + 20, when, 16, "start", "#dfeaf5", 600))
    b.append("</g>")
    # right: heights of 0 to 130 km
    x0, x1, y0, y1 = 536, 950, 52, 376

    def Y(km: float) -> float:
        return lin(km, 0, 130, y1, y0)

    b.append(text(496, 26, "Where each is stopped (height, km)", 17.5, "start", INK, 600))
    b.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="8" fill="url(#cs-air)"/>')
    b.append(
        f'<rect x="{x0}" y="{Y(50):.1f}" width="{x1 - x0}" height="{Y(12) - Y(50):.1f}" fill="{OZONE}" fill-opacity="0.38"/>'
        + text(x0 + 12, Y(12) - 9, "stratosphere, where most ozone is", 16, "start", INK, 600)
    )
    b.extend(text(x0 - 8, Y(v) + 6, str(v), 16, "end", MUTED) for v in (0, 50, 100))
    for x, lo, hi, colour, name in (
        (606, 60, 90, "#f7d774", "X-rays"),
        (743, 30, 90, "#ff9d7a", "protons"),
        (880, 60, 80, "#c9a8ee", "electrons"),
    ):
        b.append(f'<rect x="{x - 26}" y="{Y(hi):.1f}" width="52" height="{Y(lo) - Y(hi):.1f}" rx="8" fill="{colour}"/>')
        b.append(
            f'<line x1="{x}" y1="{y0 + 4}" x2="{x}" y2="{Y(hi):.1f}" stroke="{colour}" stroke-width="3" stroke-dasharray="2 8" stroke-linecap="round"/>'
        )
        b.append(text(x, y1 + 26, name, 17, "middle", INK, 600))
    b.append(f'<rect x="854" y="{Y(126):.1f}" width="52" height="{Y(100) - Y(126):.1f}" rx="8" fill="#7be0a4"/>')
    b.append(text(846, Y(113) + 6, "aurora", 16, "end", "#fff", 600))
    return svg(
        W,
        H,
        "".join(b),
        "Cartoon: a flare's light reaches the Earth in 8 minutes and its X-rays stop at 60 to 90 km; energetic protons arrive in minutes to hours and reach the stratosphere; the cloud of plasma takes 18 hours to days and the electrons of its storm stop above 60 km.",
        "cartoon",
    )
