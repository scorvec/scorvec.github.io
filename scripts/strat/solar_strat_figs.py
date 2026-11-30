"""Inline SVG for the solar study page (solar_strat_page.py): the cartoons of each proposed route and the charts drawn
from the results. Every function returns one <svg> string that scales with its container; text sizes are in the
drawing's own units, chosen so a 480-unit panel reads at body size in a half-width column.
"""

from __future__ import annotations

import html
import math

import numpy as np

INK, MUTED, EDGE, GRID = "#1c1c1a", "#6f6b64", "#c9c5bb", "#e4e2dc"
BLUE, ORANGE = "#2f6fb0", "#c8611f"  # the two series colours
NEG, MID, POS = (47, 111, 176), (241, 239, 233), (196, 73, 31)  # the diverging scale: below zero, zero, above
NIGHT, SKY, AMBER, NOX, OZONE = "#16284a", "#dfeaf5", "#f2a93b", "#8a5fb5", "#2f9c8f"
TS, LS, HS = 16, 16.5, 17  # text in a 480-unit panel: ticks, labels, titles


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def num(x: float, d: int = 1) -> str:
    return ("−" if x < 0 else "+") + f"{abs(x):.{d}f}"


def text(
    x: float, y: float, s: str, size: float = 15, anchor: str = "start", fill: str = INK, weight: int = 400
) -> str:
    w = f' font-weight="{weight}"' if weight != 400 else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"{w}>{s}</text>'


def svg(w: float, h: float, body: str, label: str, cls: str = "chart") -> str:
    return f'<svg viewBox="0 0 {w:.0f} {h:.0f}" class="{cls}" role="img" aria-label="{esc(label)}">{body}</svg>'


def lin(v: float, a: float, b: float, p: float, q: float) -> float:
    return p + (v - a) / (b - a) * (q - p)


def diverging(v: float, lim: float) -> str:
    f = max(-1.0, min(1.0, v / lim))
    end = POS if f > 0 else NEG
    return "#" + "".join(f"{round(m + (e - m) * abs(f)):02x}" for m, e in zip(MID, end))


def pill(x: float, y: float, s: str, size: float = 17, anchor: str = "middle", weight: int = 600) -> str:
    """A label on a white rounded box, readable over any part of a cartoon; (x, y) is the text's anchor point."""
    w = 0.5 * size * len(html.unescape(s)) + 22
    x0 = x - w / 2 if anchor == "middle" else x - 11 if anchor == "start" else x - w + 11
    return (
        f'<rect x="{x0:.1f}" y="{y - size - 5:.1f}" width="{w:.1f}" height="{size + 13:.1f}" rx="{(size + 13) / 2:.1f}" '
        f'fill="#fff" fill-opacity="0.94"/>' + text(x, y, s, size, anchor, INK, weight)
    )


def badge(x: float, y: float, n: int, r: float = 15) -> str:
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{INK}" stroke="#fff" stroke-width="2.5"/>' + text(
        x, y + r * 0.36, str(n), r * 1.15, "middle", "#fff", 700
    )


def wave(x0: float, y0: float, x1: float, y1: float, n: int = 6, amp: float = 7) -> str:
    """A wavy line from (x0, y0) to (x1, y1): the path data of n half-waves."""
    d = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    out = [f"M{x0:.1f} {y0:.1f}"]
    for i in range(n):
        s = amp if i % 2 == 0 else -amp
        mx, my = x0 + ux * d * (i + 0.5) / n - uy * s, y0 + uy * d * (i + 0.5) / n + ux * s
        ex, ey = x0 + ux * d * (i + 1) / n, y0 + uy * d * (i + 1) / n
        out.append(f"Q{mx:.1f} {my:.1f} {ex:.1f} {ey:.1f}")
    return " ".join(out)


def head(x: float, y: float, ang: float, size: float = 11, fill: str = INK) -> str:
    """An arrowhead with its tip at (x, y), pointing along `ang` (degrees, 0 = right, 90 = down)."""
    a = math.radians(ang)
    pts = [
        (x, y),
        (x - size * math.cos(a - 0.45), y - size * math.sin(a - 0.45)),
        (x - size * math.cos(a + 0.45), y - size * math.sin(a + 0.45)),
    ]
    return f'<polygon points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in pts)}" fill="{fill}"/>'


def molecule(x: float, y: float, n: int, r: float = 8, fill: str = OZONE) -> str:
    """Oxygen as joined circles: one atom, an O2 pair or a bent O3."""
    at = {1: [(0, 0)], 2: [(-0.8, 0), (0.8, 0)], 3: [(-1.45, 0.45), (0, -0.45), (1.45, 0.45)]}[n]
    return "".join(
        f'<circle cx="{x + ax * r:.1f}" cy="{y + ay * r:.1f}" r="{r}" fill="{fill}" stroke="#fff" stroke-width="1.5"/>'
        for ax, ay in at
    )


def swirl(x: float, y: float, r: float, colour: str = "#fff", width: float = 4) -> str:
    """The vortex seen from above: three arcs turning the same way, each ending in an arrowhead."""
    out = []
    for k in range(3):
        a0 = math.radians(120 * k + 20)
        rr = r * (1 - 0.24 * k)
        a1 = a0 + math.radians(200)
        x0, y0, x1, y1 = x + rr * math.cos(a0), y + rr * math.sin(a0), x + rr * math.cos(a1), y + rr * math.sin(a1)
        out.append(
            f'<path d="M{x0:.1f} {y0:.1f} A{rr:.1f} {rr:.1f} 0 1 0 {x1:.1f} {y1:.1f}" fill="none" stroke="{colour}" '
            f'stroke-width="{width}" stroke-linecap="round"/>'
            + head(x1, y1, math.degrees(a1) - 90 - 12, width * 3.2, colour)
        )
    return "".join(out)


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
def cartoon_routes() -> str:
    """The three proposed routes on one slice of the winter atmosphere, equator to North Pole."""
    W, H, G = 960, 470, 400  # G: the ground's top
    b = [
        "<defs>"
        f'<linearGradient id="sr-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{NIGHT}"/>'
        '<stop offset="0.36" stop-color="#3b5f8f"/><stop offset="0.68" stop-color="#a9c4de"/>'
        '<stop offset="1" stop-color="#eaf2f9"/></linearGradient>'
        f'<linearGradient id="sr-night" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{NIGHT}" stop-opacity="0"/>'
        f'<stop offset="1" stop-color="{NIGHT}" stop-opacity="0.72"/></linearGradient>'
        '<radialGradient id="sr-warm"><stop offset="0" stop-color="#f08a3c" stop-opacity="0.75"/>'
        '<stop offset="1" stop-color="#f08a3c" stop-opacity="0"/></radialGradient>'
        f'<clipPath id="sr-clip"><rect width="{W}" height="{H}" rx="14"/></clipPath></defs>'
        f'<g clip-path="url(#sr-clip)"><rect width="{W}" height="{G}" fill="url(#sr-sky)"/>'
        f'<rect x="560" width="{W - 560}" height="{G}" fill="url(#sr-night)"/>'
    ]
    for sx, sy in ((700, 40), (760, 95), (835, 30), (905, 150), (935, 60), (790, 180), (880, 230), (930, 290)):
        b.append(f'<circle cx="{sx}" cy="{sy}" r="1.8" fill="#fff" fill-opacity="0.85"/>')
    b.append(  # the ground: ocean, then the ice cap
        f'<rect y="{G}" width="{W}" height="{H - G}" fill="#5f8fa8"/><rect x="770" y="{G}" width="190" height="{H - G}" fill="#f4f7fa"/>'
        f'<path d="M0 {G} Q140 {G - 16} 250 {G} Z" fill="#7fa86b"/>'
    )
    b.extend(  # stratopause, tropopause
        f'<line x1="0" y1="{y}" x2="{W}" y2="{y}" stroke="#fff" stroke-opacity="0.55" stroke-width="1.5" stroke-dasharray="3 7"/>'
        for y in (150, 325)
    )
    for y, s, f in ((140, "mesosphere", "#fff"), (316, "stratosphere", INK), (391, "troposphere", INK)):
        b.append(text(476, y, s, 15, "middle", f, 600))
    for x, s, a in (
        (16, "Equator", "start"),
        (330, "30°N", "middle"),
        (640, "60°N", "middle"),
        (944, "North Pole", "end"),
    ):
        b.append(text(x, G + 45, s, 17, a, "#fff" if x < 770 else INK, 600))
    b.extend(f'<line x1="{x}" y1="{G}" x2="{x}" y2="{G + 10}" stroke="#fff" stroke-width="2"/>' for x in (330, 640))
    b.append(sun(52, 48, 58, 14))
    # 1: ultraviolet into the tropical upper stratosphere, ozone, warmth, then the question for the vortex
    for x1, y1 in ((250, 190), (305, 170), (360, 196)):
        b.append(
            f'<path d="{wave(118, 92, x1, y1, 7, 6)}" fill="none" stroke="{AMBER}" stroke-width="3" stroke-linecap="round"/>'
        )
        b.append(head(x1 + 6, y1 + 4, 33, 12, AMBER))
    b.append('<ellipse cx="310" cy="238" rx="120" ry="52" fill="url(#sr-warm)"/>')
    for mx, my in ((258, 232), (312, 246), (366, 230)):
        b.append(molecule(mx, my, 3, 7))
    b.append(pill(310, 298, "more ozone, warmer air"))
    b.append(
        '<path d="M440 232 C500 214 540 212 590 216" fill="none" stroke="#fff" stroke-width="4" stroke-dasharray="2 9" stroke-linecap="round"/>'
        + head(600, 217, 4, 14, "#fff")
    )
    b.append(badge(214, 222, 1))
    # the vortex
    b.append(f'<circle cx="672" cy="216" r="62" fill="{BLUE}" fill-opacity="0.35"/>' + swirl(672, 216, 50))
    b.append(pill(672, 312, "polar vortex"))
    # 2: particles to the pole, nitrogen oxides, descent
    b.append(
        '<path d="M120 26 C420 -14 780 -6 880 52" fill="none" stroke="#ffe9a8" stroke-width="2.5" stroke-dasharray="1 10" stroke-linecap="round"/>'
    )
    for k, x in enumerate((845, 868, 891, 914)):
        b.append(
            f'<path d="M{x} 44 q{6 if k % 2 else -6} 22 0 44" fill="none" stroke="#7be0a4" stroke-opacity="0.75" stroke-width="7" stroke-linecap="round"/>'
        )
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
    b.append("</g>")
    return svg(
        W,
        H,
        "".join(b),
        "Cartoon: a slice of the winter atmosphere from the equator to the North Pole, with the three proposed routes from the Sun to the polar vortex.",
        "cartoon",
    )


def cartoon_ozone() -> str:
    """Ultraviolet splits O2; each atom joins another O2 to make ozone."""
    W, H = 480, 236
    red = "#d0603a"
    b = [f'<rect width="{W}" height="{H}" rx="12" fill="{SKY}"/>']
    b.append(sun(32, 32, 22, 10))
    b.append(
        f'<path d="{wave(56, 52, 84, 88, 4, 5)}" fill="none" stroke="{AMBER}" stroke-width="3" stroke-linecap="round"/>'
        + head(89, 94, 50, 11, AMBER)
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
    b.append(sun(30, 30, 20, 10))
    for x1, y1 in ((96, 88), (136, 76)):
        b.append(
            f'<path d="{wave(54, 50, x1, y1, 4, 5)}" fill="none" stroke="{AMBER}" stroke-width="3" stroke-linecap="round"/>'
        )
        b.append(head(x1 + 5, y1 + 4, 36, 11, AMBER))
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
        molecule(mx, my, 3, 6.5) for mx, my in ((330, 248), (364, 254), (398, 244), (430, 254), (456, 240), (412, 228))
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
        f'<linearGradient id="sp-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0d1b36"/>'
        '<stop offset="1" stop-color="#34507e"/></linearGradient>'
        f'<clipPath id="sp-clip"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>'
        f'<g clip-path="url(#sp-clip)"><rect width="{W}" height="{H}" fill="url(#sp-sky)"/>'
    ]
    for sx, sy in ((40, 36), (150, 140), (120, 236), (430, 78), (452, 190), (410, 250), (70, 336), (140, 40)):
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
    for k, x in enumerate((226, 255, 284, 313, 342)):  # particles and the aurora
        b.append(
            f'<line x1="{x - 14}" y1="-4" x2="{x}" y2="30" stroke="#ffe9a8" stroke-width="2.5" stroke-dasharray="1 8" stroke-linecap="round"/>'
        )
        b.append(
            f'<path d="M{x} 34 q{5 if k % 2 else -5} 16 0 32" fill="none" stroke="#7be0a4" stroke-opacity="0.8" stroke-width="7" stroke-linecap="round"/>'
        )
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
        b.append(sun(x - 52, 38, 13 if not big else 17, 10, big) + text(x - 22, 44, s, 16, "start", INK, 600))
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
                b.append(
                    f'<path d="M{x - 52} {y - 6} C{x - 46} {y - 44} {x - 8} {y - 22} {x + 14} {y - 40} C{x + 50} {y - 46} {x + 58} {y - 4} '
                    f'{x + 30} {y + 10} C{x + 6} {y + 26} {x - 40} {y + 28} {x - 52} {y - 6} Z" fill="{ORANGE}" fill-opacity="0.2" '
                    f'stroke="{ORANGE}" stroke-width="3.5" stroke-dasharray="9 6" stroke-linejoin="round"/>'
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
    """Estimates with their 95% intervals, a row per label. series: [(name, colour, [(beta, se) | None per row])]."""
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
            beta, se = vals[i]
            y = yc + (k - (len(series) - 1) / 2) * 15
            a, c = max(xlim[0], beta - 1.96 * se), min(xlim[1], beta + 1.96 * se)
            tip = f"{html.unescape(r).replace('|', ' ')}{', ' + name if len(series) > 1 else ''}: {num(beta, d)} ± {1.96 * se:.{d}f}{unit}"
            b.append(
                f"<g><title>{esc(tip)}</title>"
                f'<line x1="{lin(a, *xlim, x0, x1):.1f}" y1="{y:.1f}" x2="{lin(c, *xlim, x0, x1):.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="2.5" stroke-linecap="round"/>'
                f'<circle cx="{lin(beta, *xlim, x0, x1):.1f}" cy="{y:.1f}" r="5.5" fill="{colour}" stroke="#fff" stroke-width="2"/></g>'
            )
    return svg(W, y1 + 60, "".join(b), label)


def heat(
    M,
    xl: list,
    yl: list,
    lim: float,
    unit: str,
    label: str,
    title: str = "",
    dots=None,
    box=None,
    left: float = 64,
    cell_h: float = 0,
    xtitle: str = "",
    gap: float = 1,
) -> str:
    """A grid of cells on the diverging scale. M[row][col], rows from the top. xl: [(col, label)], yl: [(row, label)].
    dots: a mask of cells to mark; box: (row0, row1, col0, col1) outlined."""
    M = np.array(M, float)
    ny, nx = M.shape
    W, top = 480, 38 if title else 12
    x0, x1 = left, W - 16
    cw = (x1 - x0) / nx
    ch = cell_h or min(40.0, 250 / ny)
    y1 = top + ch * ny
    b = [text(x0, 22, title, HS, "start", INK, 600)] if title else []
    for i in range(ny):
        for j in range(nx):
            v = M[i, j]
            x, y = x0 + j * cw, top + i * ch
            if not np.isfinite(v):
                b.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw:.1f}" height="{ch:.1f}" fill="#fff" stroke="{GRID}" stroke-width="0.5"/>'
                )
                continue
            b.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw:.2f}" height="{ch:.2f}" fill="{diverging(v, lim)}" stroke="#fff" stroke-width="{gap}">'
                f"<title>{num(v)}{unit}</title></rect>"
            )
            if dots is not None and dots[i][j]:
                b.append(
                    f'<circle cx="{x + cw / 2:.1f}" cy="{y + ch / 2:.1f}" r="{min(2.6, cw / 4, ch / 4):.1f}" fill="{INK}"/>'
                )
    if box:
        r0, r1, c0, c1 = box
        b.append(
            f'<rect x="{x0 + c0 * cw:.1f}" y="{top + r0 * ch:.1f}" width="{(c1 - c0) * cw:.1f}" height="{(r1 - r0) * ch:.1f}" fill="none" stroke="{INK}" stroke-width="2"/>'
        )
    for j, s in xl:
        b.append(text(x0 + (j + 0.5) * cw, y1 + 22, s, TS, "middle", MUTED))
    for i, s in yl:
        b.append(text(x0 - 9, top + (i + 0.5) * ch + 6, s, TS, "end", MUTED))
    yk = y1 + (56 if xtitle else 40)
    if xtitle:
        b.append(text((x0 + x1) / 2, y1 + 44, xtitle, LS, "middle", MUTED))
    k0, kw, n = x0 + 30, x1 - x0 - 60, 40  # the colour key
    for k in range(n):
        v = lim * (2 * (k + 0.5) / n - 1)
        b.append(
            f'<rect x="{k0 + kw * k / n:.1f}" y="{yk}" width="{kw / n + 0.6:.1f}" height="12" fill="{diverging(v, lim)}"/>'
        )
    for v, a in ((-lim, "start"), (0, "middle"), (lim, "end")):
        b.append(
            text(
                lin(v, -lim, lim, k0, k0 + kw),
                yk + 31,
                ("0" if v == 0 else num(v, 0 if lim >= 2 else 1)) + (unit if v > 0 else ""),
                TS,
                a,
                MUTED,
            )
        )
    return svg(W, yk + 40, "".join(b), label)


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
    a dashed one, and `notes` holds a corner line for each."""
    W, H, x0, x1, y0, y1 = 480, 396, 56, 464, 66, 322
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
    for k, (full, s) in enumerate(notes):  # a dot in the group's style, then its line of text
        y = y0 + 20 + 23 * k
        cx = x1 - 4 - 0.47 * LS * max(len(html.unescape(t)) for _, t in notes) - 14  # the dots in one column
        look = f'fill="{colour}"' if full else f'fill="#fff" stroke="{colour}" stroke-width="2"'
        b.append(
            f'<circle cx="{cx:.1f}" cy="{y - 6}" r="{5.5 if full else 4.8}" {look}/>'
            + text(x1 - 4, y, s, LS, "end", INK, 600)
        )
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


def timeline(years: list, wind: list, flux: list, used: set, label: str) -> str:
    """The vortex wind of every winter above the solar flux of the same winters; solar maxima shaded through both."""
    W, x0, x1 = 960, 56, 880
    a0, a1, b0, b1 = 46, 256, 326, 440  # the two panels' tops and bottoms
    xlim = (years[0] - 1, years[-1] + 1)
    wl, fl = (0, 60), (50, 250)
    X = [lin(y, *xlim, x0, x1) for y in years]
    step = X[1] - X[0]
    b = []
    k = 0
    while k < len(years):  # solar maxima: runs of winters with the flux at 150 or more
        if flux[k] >= 150:
            j = k
            while j + 1 < len(years) and flux[j + 1] >= 150:
                j += 1
            b.append(
                f'<rect x="{X[k] - step / 2:.1f}" y="{a0}" width="{X[j] - X[k] + step:.1f}" height="{b1 - a0}" fill="{ORANGE}" fill-opacity="0.11"/>'
            )
            k = j
        k += 1
    b.append(text(x0, 22, "Polar vortex: December–February wind at 60°N, 10 hPa (m/s)", 18, "start", INK, 600))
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
    for v in range(1960, years[-1] + 1, 10):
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
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{fill}" stroke="{BLUE if yr not in used else "#fff"}" stroke-width="1.5"><title>{esc(tip)}</title></circle>'
        )
    return svg(W, b1 + 38, "".join(b), label, "chart wide")
