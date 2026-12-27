"""Inline SVG drawing helpers for the study pages' cartoons and charts: every piece is a string of SVG, and svg() wraps
a drawing so that it scales with its container.
"""

from __future__ import annotations

import html
import math
import re

INK, MUTED, EDGE, GRID = "#1c1c1a", "#6f6b64", "#c9c5bb", "#e4e2dc"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def text(
    x: float, y: float, s: str, size: float = 15, anchor: str = "start", fill: str = INK, weight: int = 400
) -> str:
    w = f' font-weight="{weight}"' if weight != 400 else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"{w}>{s}</text>'


def svg(w: float, h: float, body: str, label: str, cls: str = "chart") -> str:
    return f'<svg viewBox="0 0 {w:.0f} {h:.0f}" class="{cls}" role="img" aria-label="{esc(label)}">{body}</svg>'


def phone(drawing: str, crops: tuple = ((0, 480), (480, 480))) -> str:
    """A wide drawing for every screen: itself on a wide one and, on a phone, the same drawing cut into parts stacked one
    above the other, so its labels stay readable and nothing scrolls sideways. The page's style shows .art-wide or
    .art-narrow by the screen's width. crops: (left edge, width) of each part, in the drawing's own units."""
    box = re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', drawing)
    parts = []
    for k, (x, w) in enumerate(crops):
        part = drawing.replace(box.group(0), f'viewBox="{x} 0 {w} {box.group(1)}"', 1)
        part = re.sub(r'\bid="([^"]+)"', rf'id="\1-n{k}"', part)  # each copy keeps its own gradients and clips
        part = re.sub(r"url\(#([^)]+)\)", rf"url(#\1-n{k})", part)
        if k:  # the first part carries the drawing's label for a screen reader
            part = re.sub(r' role="img" aria-label="[^"]*"', ' aria-hidden="true"', part, count=1)
        parts.append(part)
    return f'<div class="art-wide">{drawing}</div><div class="art-narrow">{"".join(parts)}</div>'


def lin(v: float, a: float, b: float, p: float, q: float) -> float:
    return p + (v - a) / (b - a) * (q - p)


def pill(x: float, y: float, s: str, size: float = 17, anchor: str = "middle", weight: int = 600) -> str:
    """A label on a white rounded box, readable over any part of a cartoon; (x, y) is the text's anchor point."""
    w = 0.48 * size * len(html.unescape(s)) + 22  # Source Sans 3 semibold runs ~0.46 em a character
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
