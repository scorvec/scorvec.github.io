"""The site's matplotlib house style: the page's own type and colours on every figure.

    import house
    house.apply()                      # once, before the first figure (after matplotlib.use("Agg"))
    fig, ax = plt.subplots(figsize=house.size(13, 9 / 16))
    house.source(fig, "NOAA OISST v2.1 · anomaly vs 1991–2020")
    house.stipple(ax, lon, lat, skilful, transform=ccrs.PlateCarree())   # dots where a forecast map has skill
    house.legend_room(ax)              # once a panel is drawn: its lines pass clear of its legend
    house.spaced(cb.ax.xaxis)          # a colour bar's level labels thinned where they would run together
    house.half(ax, x, y, colour)       # the ellipse holding half of an ensemble's members at one lead
    house.halo(label)                  # a label that lines or hatching cross: they stop short of its letters
    house.place(ax, "day 10", xy, spots, avoid)   # a point's label at the first spot clear of markers and labels
    house.masthead(fig, "GEFS · RUN 26 DEC 00Z", "Title", "What is drawn", colour)   # a redrawn figure's heading
    house.ends(ax, [(x, y, "GEFS", colour), ...])     # lines named at their ends, clear of each other, for a legend
    house.land(ax)                     # a map's ground: tinted land and sea, fine coasts and borders
    house.clear(fig)                   # last, before saving: the figure's own text stays off its panels

The look, given to every figure when it is saved (dress()): the warm paper ground, the figure's title in the site's
heading face (Source Serif 4) and set left with the lines under it, charts open at the top and right, colour bars
without a frame.

Type: Source Sans 3 from scripts/lib/fonts when the files are there (the site's text face, OFL), else DejaVu Sans;
nothing below 8 pt at the canvas size. Colours: the site tokens (assets/site.css); titles set left, semibold; axis
labels semibold in ink at 11 pt or more, whatever size a figure wrote (labels(), run whenever a figure is saved);
legends without a frame line. Geometry, grids, spines, dpi and the colour maps stay each product's own (loop frames must keep
their size from frame to frame, and the maps keep their detailed palettes).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import os
import re
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib import patches as mpatches
from matplotlib import transforms as mtransforms
from matplotlib.layout_engine import PlaceHolderLayoutEngine
from palette import MODEL, ROLE  # noqa: F401  (the figures' model and role colours, read as house.MODEL / house.ROLE)

FONTS = Path(__file__).resolve().parent / "fonts"
FAMILY = "Source Sans 3"
SERIF = "Source Serif 4"  # the figures' titles, as the pages' headings

# the site tokens (assets/site.css html:root)
INK = "#1c1c1a"
INK2 = "#4a4744"
MUTED = "#6f6b64"
RULE = "#e4e2dc"
EDGE = "#c9c5bb"
ACCENT = "#274b7a"
WARM = "#b4541f"
COOL = "#3f6f8f"
GRID = "#dedacf"
PAPER = "#fbfaf6"  # the figures' ground (--paper on the pages)
LAND = "#e6e0d2"  # not under an anomaly in browns, which it would read as
LAND_PLAIN = "#efeeea"  # there
SEA = "#eef2f1"
COAST = "#5d574c"
BORDER = "#8b8475"

TYPE_SCALE = 1.25  # how much larger every figure's type is drawn against its panels (apply)
FRAME_TYPE = 1.3  # the same for a loop's frames, which the pages show narrower than a still figure (scaled)
LABEL_SIZE = 11  # an axis label (a colour bar's too): semibold, never smaller than this

RC = {
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.labelsize": LABEL_SIZE,
    "axes.labelweight": "semibold",
    "axes.labelcolor": INK,
    "axes.edgecolor": EDGE,
    "axes.linewidth": 0.8,
    "axes.facecolor": PAPER,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.color": EDGE,
    "ytick.color": EDGE,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "legend.fontsize": 9,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "none",
    "legend.fancybox": False,
    "figure.titlesize": 13.5,
    "figure.titleweight": "semibold",
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "text.color": INK,
}


@functools.cache
def fonts() -> str:
    """Register the bundled Source Sans 3 and Source Serif 4 files; the text family's name to use (DejaVu Sans when
    its files are absent)."""
    files = sorted(FONTS.glob("SourceSans3-*.ttf")) + sorted(FONTS.glob("SourceSans3-*.otf"))
    for f in files + sorted(FONTS.glob("SourceSerif4-*.ttf")):
        font_manager.fontManager.addfont(str(f))
    return FAMILY if files else "DejaVu Sans"


_SCALE = [1.0]  # the type scale of the figures made from here on (``apply``, ``scaled``)
_HELD = []  # the blocks of ``scaled`` now open: ``apply`` leaves their scale alone


def _hooks() -> None:
    """What every figure gets, however it is made and saved (set once, on matplotlib's Figure): its axis labels in the
    house weight and size when it is saved (``labels``); and, with a type scale ``k`` other than 1 when it is made,
    its text and lines ``k`` times larger against its panels at the same size in pixels - a figure asked for at W
    inches is made at W / k inches and k times the resolution, so a size in points covers k times as much of it. The
    pages show the figures narrower than they are drawn, and this is what brings their type back up."""
    from matplotlib.figure import Figure

    if getattr(Figure, "_house", None):
        return
    init, save = Figure.__init__, Figure.savefig

    def __init__(self, figsize=None, dpi=None, **kw):
        k = self._house_k = _SCALE[0]
        self._house_frame = bool(_HELD)
        w, h = figsize if figsize is not None else mpl.rcParams["figure.figsize"]
        init(self, figsize=(w / k, h / k), dpi=(dpi or mpl.rcParams["figure.dpi"]) * k, **kw)

    def savefig(self, *args, dpi=None, **kw):
        k = getattr(self, "_house_k", 1.0)
        dpi = dpi * k if isinstance(dpi, (int, float)) else dpi
        name = args[0] if args else kw.get("fname")
        if kw.get("facecolor") in ("white", "w", "#fff", "#ffffff"):
            kw["facecolor"] = PAPER
        dress(self, still=not (getattr(self, "_house_frame", False) or "/anim/" in str(name)))
        # a still drawn at a larger type keeps its title and footnote off its panels by growing (clear); a loop's
        # frames keep one size, and their text is checked instead (audit)
        if k != 1 and not getattr(self, "_house_frame", False) and "/anim/" not in str(name):
            clear(self, dpi if isinstance(dpi, (int, float)) else None)
        else:
            labels(self)
        # (a picture saved to memory, or under a number, is taken for a loop's frame)
        loop = name is None or hasattr(name, "write") or re.fullmatch(r"[A-Z]?\d[\d-]*", Path(str(name)).stem)
        sign(self, still=not (loop or getattr(self, "_house_frame", False) or "/anim/" in str(name)))
        graticules(self)
        where = str(Path(str(name)).parent) if name is not None and not hasattr(name, "write") else None
        frame = getattr(self, "_house_frame", False) or "/anim/" in str(name)
        given = kw.get("bbox_inches", mpl.rcParams["savefig.bbox"])
        if given is None and frame and where in _ROOM:  # a loop's later frames: the room its first one needed
            kw["bbox_inches"] = _taking_in(self, _ROOM[where])
        out = save(self, *args, dpi=dpi, **kw)
        found = audit(self, name, cropped=kw.get("bbox_inches", given) is not None)
        if given is None and where and "bbox_inches" not in kw and any(f.endswith(OFF) for f in found):
            # text past an edge: the picture is saved again with the room it needs, and every panel keeps its size
            room = _past_edges(self)
            if frame:
                _ROOM[where] = room
            out = save(self, *args, dpi=dpi, **{**kw, "bbox_inches": _taking_in(self, room)})
        return out

    Figure.__init__, Figure.savefig, Figure._house = __init__, savefig, True


@contextlib.contextmanager
def scaled(k: float):
    """The figures made inside the block at type scale ``k`` (``_hooks``), whatever the script's own: a loop's frames,
    shown narrower than a still figure, beside the same script's other figures."""
    _hooks()
    was, _SCALE[0] = _SCALE[0], k
    _HELD.append(k)
    try:
        yield
    finally:
        _HELD.pop()
        _SCALE[0] = was


def apply(scale: float | None = None) -> None:
    """Set the house style on matplotlib's rcParams (idempotent). ``scale`` (else HOUSE_TYPE_SCALE, else TYPE_SCALE)
    enlarges the figures' type against their panels (``_hooks``)."""
    if not _HELD:
        _SCALE[0] = scale or float(os.environ.get("HOUSE_TYPE_SCALE", TYPE_SCALE))
    _hooks()
    mpl.rcParams.update(RC)
    mpl.rcParams["font.family"] = [
        fonts(),
        "DejaVu Sans",
    ]  # (named outright: a character the first lacks is drawn from the second)
    mpl.rcParams["mathtext.fontset"] = "dejavusans"


def frame_lines(width: float, credit: str, sub: str) -> tuple:
    """The text of a loop's frames ``width`` inches wide, sized for the type scale in force so that every frame of the
    loop has one size: a 13.5 pt title 0.14 in from the top, a 9.4 pt subtitle under it, 11.5 pt panel titles and an
    8.2 pt credit 0.06 in from the bottom. Returns the subtitle and the credit wrapped to the frame, the inches of
    head and foot to leave around the panels, the subtitle's distance from the top and the room between two panels
    with tick labels."""
    k = _SCALE[0]
    sub, credit = textwrap.fill(sub, int(width * 12.4 / k)), textwrap.fill(credit, int(width * 15.5 / k))
    under = 0.14 + 0.3 * k
    top = under + k * (0.16 * (sub.count("\n") + 1) + 0.34)
    bot = 0.08 + k * (0.24 + 0.14 * (credit.count("\n") + 1))
    return sub, credit, top, bot, under, 0.5 * k


def type_scale() -> float:
    """The type scale of the figures made now (``apply``, ``scaled``): a line wrapped by its count of characters holds
    1 / scale as many of them."""
    return _SCALE[0]


def size(width: float, ratio: float) -> tuple[float, float]:
    """A figure size in inches from its width and height-to-width ratio (the data's own aspect: no letterboxing)."""
    return (width, width * ratio)


def source(fig, text: str, y: float = 0.004) -> None:
    """The small source and method line along a figure's bottom edge."""
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=8, color=MUTED, linespacing=1.5)


def stipple(ax, lon, lat, mask, transform=None, zorder: float = 3.5, color: str = INK2) -> None:
    """Dots over the cells of a map where ``mask`` is true (lat x lon, 1-D coordinates), with no fill: the house mark
    for significant skill on a forecast map, which shows its colours everywhere. A global grid's seam closes when its
    longitudes span the globe (the first column is repeated at +360)."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return
    lon = np.asarray(lon, float)
    step = lon[1] - lon[0]
    if abs(lon[-1] - lon[0] + step - 360) < step / 2:  # a global grid not yet closed: close the seam
        lon, mask = np.r_[lon, lon[0] + 360.0], np.concatenate([mask, mask[:, :1]], axis=1)
    kw = {} if transform is None else {"transform": transform}
    cs = ax.contourf(
        lon, lat, mask.astype(float), levels=[0.5, 1.5], colors="none", hatches=[".."], zorder=zorder, **kw
    )
    for c in getattr(cs, "collections", [cs]):  # the dots' colour, whatever the rcParams, and no outline
        c.set_edgecolor(color)
        c.set_linewidth(0.0)


_AUDITED = set()  # the places a finding has been printed for (a loop's frames print one)
_ROOM = {}  # per folder of loop frames: the inches (left, bottom, right, top) its text needs past the figure's edges


def audit(fig, name=None, cropped: bool = False) -> list:
    """The figure's own lines of text checked after it is drawn: its titles, axis labels, legends and the text set on
    the figure, for any that runs off the figure or over another. Each finding is printed once per output folder as
    a workflow warning (HOUSE_AUDIT=0: not at all) and returned; a larger type scale is rolled out against these.
    ``cropped``: the save takes the figure's contents, wherever they are, so nothing can run off it."""
    if os.environ.get("HOUSE_AUDIT") == "0":
        return []
    try:
        found = _findings(fig, fig.canvas.get_renderer())
        if found:  # a save at another resolution, or cropped, leaves its own positions behind: lay out again
            fig.draw_without_rendering()
            found = _findings(fig, fig.canvas.get_renderer())
    except AttributeError:
        return []
    if cropped:
        found = [f for f in found if not f.endswith(OFF)]
    where = str(Path(str(name)).parent) if name is not None and not hasattr(name, "write") else "?"
    over = [f for f in found if not f.endswith(OFF)]  # (text past an edge is given its room when the figure is saved)
    if over and where not in _AUDITED:
        _AUDITED.add(where)
        print(f"::warning::house audit, {name}: " + "; ".join(over[:6]), flush=True)
    return found


OFF = "runs off the figure"


def _lines(fig) -> list:
    """(artist, kind) for the figure's own lines of text: its titles, axis labels, legends and the text set on it."""
    parts = [(t, "text") for t in fig.texts] + [(leg, "legend") for leg in fig.legends]
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        parts += [(a, "panel title") for a in (ax.title, ax._left_title, ax._right_title)]
        parts += [(a, "axis label") for a in (ax.xaxis.label, ax.yaxis.label)]
        if ax.get_legend() is not None:
            parts.append((ax.get_legend(), "legend"))
    return parts


def _past_edges(fig, gap: float = 4.0) -> tuple:
    """The inches (left, bottom, right, top) by which the figure's text passes its edges, each with ``gap`` points
    more; 0 on a side nothing passes."""
    r = fig.canvas.get_renderer()
    boxes = []
    for a in [a for a, _ in _lines(fig)] + [
        t for ax in fig.axes if ax.get_visible() for t in ax.texts if not t.get_clip_on()
    ]:
        if a.get_visible() and (not hasattr(a, "get_text") or a.get_text().strip()):
            try:
                e = a.get_window_extent(r)
            except (RuntimeError, ValueError):
                continue
            if e.width > 0 and e.height > 0:
                boxes.append(e)
    w, h = fig.bbox.width, fig.bbox.height
    past = (
        max([-e.x0 for e in boxes] + [0.0]),
        max([-e.y0 for e in boxes] + [0.0]),
        max([e.x1 - w for e in boxes] + [0.0]),
        max([e.y1 - h for e in boxes] + [0.0]),
    )
    return tuple((p + gap * fig.dpi / 72) / fig.dpi if p > 2 else 0.0 for p in past)


def _taking_in(fig, room: tuple):
    """The figure's box in inches, wider by ``room`` on each side: what a save takes with ``bbox_inches``."""
    w, h = fig.get_size_inches()
    return mtransforms.Bbox([[-room[0], -room[1]], [w + room[2], h + room[3]]])


def _findings(fig, r) -> list:
    """The lines of text that run off the figure or over another, as the figure was last laid out."""
    parts = _lines(fig)
    found, seen = [], []
    for ax in fig.axes:  # a panel's own notes: only those drawn outside it can leave the figure
        for a in ax.texts if ax.get_visible() else ():
            if a.get_visible() and a.get_text().strip() and not a.get_clip_on():
                e = a.get_window_extent(r)
                if e.width > 0 and (e.x0 < -2 or e.y0 < -2 or e.x1 > fig.bbox.width + 2 or e.y1 > fig.bbox.height + 2):
                    found.append(f'note "{" ".join(a.get_text().split())[:40]}" {OFF}')
    for a, kind in parts:
        said = a.get_text().strip() if hasattr(a, "get_text") else kind
        if not a.get_visible() or not said:
            continue
        try:
            e = a.get_window_extent(r)
        except (RuntimeError, ValueError):
            continue
        if e.width <= 0 or e.height <= 0:
            continue
        said = " ".join(said.split())[:40]
        if e.x0 < -2 or e.y0 < -2 or e.x1 > fig.bbox.width + 2 or e.y1 > fig.bbox.height + 2:
            found.append(f'{kind} "{said}" {OFF}')
        for e2, kind2, said2 in seen:
            w, h = min(e.x1, e2.x1) - max(e.x0, e2.x0), min(e.y1, e2.y1) - max(e.y0, e2.y0)
            if w > 3 and h > -1 and "legend" not in (kind, kind2):  # (lines that touch read as one)
                found.append(f'{kind} "{said}" over {kind2} "{said2}"')
        seen.append((e, kind, said))
    return found


WHITE = (1.0, 1.0, 1.0, 1.0)


def _headline(fig):
    """The figure's title: its suptitle, else the largest bold line set on its upper half, else its only panel's title."""
    if fig._suptitle is not None and fig._suptitle.get_text().strip():
        return fig._suptitle
    bold = [
        t
        for t in fig.texts
        if t.get_text().strip()
        and t.get_window_extent().y0 > fig.bbox.height / 2
        and (t.get_fontweight() in ("bold", "semibold") or (isinstance(w := t.get_fontweight(), int) and w >= 600))
    ]
    if bold:
        return max(bold, key=lambda t: t.get_fontsize())
    panels = [ax for ax in fig.axes if ax.get_visible() and not hasattr(ax, "_colorbar")]
    titles = [t for ax in panels for t in (ax._left_title, ax.title) if t.get_text().strip()]
    return titles[0] if len(panels) == 1 and titles else None


def dress(fig, still: bool = True) -> None:
    """The house look on a finished figure, once: the paper ground, the title in the heading face, the centred lines over
    and under the panels set left with it, and colour bars without a frame. A still's title is also drawn larger where
    the figure has the width for it; a loop's keeps its size from frame to frame."""
    if getattr(fig, "_house_dressed", False):
        return
    fig._house_dressed = True
    if fig.get_facecolor() == WHITE:
        fig.set_facecolor(PAPER)
    axes = [ax for ax in fig.axes if ax.get_visible()]
    for ax in axes:
        if ax.get_facecolor() == WHITE:
            ax.set_facecolor(PAPER)
        for t in ax.texts:  # a label's own white box
            if t.get_bbox_patch() is not None and t.get_bbox_patch().get_facecolor()[:3] == WHITE[:3]:
                t.get_bbox_patch().set_facecolor((*mpl.colors.to_rgb(PAPER), t.get_bbox_patch().get_facecolor()[3]))
        if hasattr(ax, "_colorbar"):
            ax._colorbar.outline.set_visible(False)
    if getattr(fig, "_house_masthead", False):
        return
    head = _headline(fig)
    if axes:
        left = min(ax.bbox.x0 for ax in axes) / fig.bbox.width
        top, low = max(ax.bbox.y1 for ax in axes), min(ax.bbox.y0 for ax in axes)
        for t in fig.texts:
            e = t.get_window_extent()
            centred = t.get_ha() == "center" and abs(t.get_position()[0] - 0.5) < 0.03 and not t.get_rotation()
            if centred and t.get_transform() == fig.transFigure and (e.y0 > top - e.height or e.y1 < low + e.height):
                wide = e.width / fig.bbox.width
                if 0.94 < wide < 1.1:  # a full line stays one line: a little smaller, not wrapped for its last word
                    t.set_fontsize(t.get_fontsize() * 0.94 / wide)
                    wide = 0.94
                x = max(min(left, 0.97 - wide), 0.012)
                t.set(ha="left", multialignment="left", x=x)
    if head is None:
        return
    size = head.get_fontsize()
    head.set_family([SERIF, FAMILY, "DejaVu Sans"])
    head.set_color(INK)
    head.set_fontweight("semibold" if size < 13 else "normal")
    if still:
        e = head.get_window_extent()
        room = (0.985 * fig.bbox.width - e.x0) / max(e.width, 1.0)
        head.set_fontsize(size * float(np.clip(room, 0.88, 1.2)))


MARK = "scorvec.com"  # the credit every figure carries


def sign(fig, still: bool = True) -> None:
    """The site's name, small and half transparent, inside a panel of ``fig`` (once a figure). The place is chosen as
    the figure is drawn, when everything else is on the canvas: the emptiest place along the top and bottom of its
    large panels for a still (light on a dark one), the lower right of the largest for a loop's frame, so that it
    stays put from frame to frame."""
    from matplotlib.text import Text

    if getattr(fig, "_house_mark", None) is not None:
        return
    fonts()

    class Mark(Text):
        def draw(self, renderer):
            spot, dark = _mark_spot(fig, self, renderer, still)
            self.set(position=spot, color=PAPER if dark else INK2, alpha=0.8 if dark else 0.55)
            self.set_path_effects([] if dark else [patheffects.withStroke(linewidth=2, foreground=PAPER, alpha=0.7)])
            super().draw(renderer)

    m = fig._house_mark = Mark(0, 0, MARK, fontsize=9.5, fontfamily=SERIF, fontweight=600)
    m.set(zorder=1e4, ha="left", va="bottom", transform=None, in_layout=False)
    fig.add_artist(m)


def _mark_spot(fig, mark, renderer, still: bool) -> tuple:
    """Where ``sign``'s mark goes (its lower left corner, in pixels of the canvas), and whether it is dark there."""
    w, h = mark.get_window_extent(renderer).size
    pad = 0.07 * fig.dpi
    boxes = [a.get_window_extent(renderer) for a in fig.axes if a.get_visible()]
    boxes = [b for b in boxes if b.width > 1.5 * w and b.height > 3 * h] or [fig.bbox]
    most = max(b.width * b.height for b in boxes)
    if not still or not hasattr(renderer, "buffer_rgba"):
        b = next(b for b in boxes if b.width * b.height == most)
        return (b.x1 - w - pad, b.y0 + pad), False
    seen = np.asarray(renderer.buffer_rgba())[..., :3].astype(float)
    best, spot, dark = np.inf, None, False
    for b in (b for b in reversed(boxes) if b.width * b.height > 0.6 * most):
        for across, y in itertools.product((1, 0, 0.75, 0.5, 0.25), (b.y0 + pad, b.y1 - h - pad)):
            x = b.x0 + pad + across * (b.width - w - 2 * pad)
            rows = slice(max(int(seen.shape[0] - y - h), 0), max(int(seen.shape[0] - y), 0))
            under = seen[rows, max(int(x), 0) : max(int(x + w), 0)]
            busy = under.std(axis=(0, 1)).sum() if under.size else np.inf
            if spot is None or busy < best - 1:  # a tie keeps the lower right
                best, spot, dark = busy, (x, y), bool(under.size) and under.mean() < 120
    return spot, dark


def masthead(fig, kicker: str, title: str, sub: str, colour: str = ACCENT, left: float = 0.45) -> None:
    """The heading of a figure drawn in the house look, ``left`` inches from its left edge: a short rule and the
    ``kicker`` (what model and run) in ``colour``, the title under them, and one line on what is drawn. It takes the top
    MAST inches, which the figure leaves clear."""
    w, h = fig.get_size_inches()
    x = left / w
    fig.add_artist(
        mpatches.Rectangle((x, 1 - 0.27 / h), 0.44 / w, 0.045 / h, fc=colour, ec="none", transform=fig.transFigure)
    )
    fig.text(x + 0.54 / w, 1 - 0.248 / h, kicker, fontsize=9.6, color=colour, fontweight="semibold", va="center")
    fig.text(x, 1 - 0.42 / h, title, fontsize=17.5, family=[SERIF, FAMILY, "DejaVu Sans"], color=INK, va="top")
    fig.text(x, 1 - 0.82 / h, sub, fontsize=10.8, color=INK2, va="top")
    fig._house_masthead = True


MAST = 1.15  # the inches at the top of a figure that its masthead takes


def ends(ax, lines: list, size: float = 10.5, gap: float = 3.0) -> None:
    """Name lines where they end instead of in a legend: a dot on each (x, y, text, colour) and its text to the right,
    moved up or down until ``gap`` points clear of the others. Call it with the panel's limits and size set."""
    fig = ax.figure
    fig.canvas.draw()
    px = fig.dpi / 72
    labs = []
    for x, y, text, colour in lines:
        ax.plot([x], [y], "o", ms=7, color=colour, mec=PAPER, mew=1.5, zorder=9, clip_on=False)
        t = ax.annotate(
            text,
            (x, y),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=size,
            fontweight="semibold",
            color=INK,
            annotation_clip=False,
            zorder=10,
            linespacing=1.15,
        )
        halo(t, colour=PAPER, width=3.2)
        labs.append((t, t.get_window_extent()))
    for _ in range(200):  # push overlapping neighbours apart, a point at a time
        moved = False
        for (t, e), (u, f) in itertools.combinations(labs, 2):
            dy = [q.get_position()[1] * px for q in (t, u)]
            y = [(e.y0 + e.y1) / 2 + dy[0], (f.y0 + f.y1) / 2 + dy[1]]
            if e.x0 < f.x1 and f.x0 < e.x1 and abs(y[0] - y[1]) < (e.height + f.height) / 2 + gap * px:
                s = 1 if y[0] >= y[1] else -1
                t.set_position((9, t.get_position()[1] + s))
                u.set_position((9, u.get_position()[1] - s))
                moved = True
        if not moved:
            break


def land(ax, scale: str = "50m", states: bool = True, colour: str = LAND, sea: str = SEA) -> None:
    """A map's ground in the house look: tinted sea and land under the data, fine coasts and borders over it."""
    import cartopy.feature as cfeature

    ax.set_facecolor(sea)
    ax.add_feature(cfeature.LAND.with_scale(scale), fc=colour, ec="none", zorder=1)
    outlines(ax, scale, states)
    ax.spines["geo"].set_visible(False)


def outlines(ax, scale: str = "50m", states: bool = True, strong: bool = False) -> None:
    """Coasts, borders and state lines in the house look, over a map's data. ``strong``: near black on a pale edge,
    for a map whose colours are deep all over."""
    import cartopy.feature as cfeature

    if strong:
        edge = [patheffects.withStroke(linewidth=2.6, foreground=PAPER, alpha=0.55)]
        if states:
            ax.add_feature(cfeature.STATES.with_scale(scale), lw=0.45, ec=INK, alpha=0.6, zorder=6)
        ax.add_feature(cfeature.BORDERS.with_scale(scale), lw=0.7, ec=INK, alpha=0.8, zorder=6)
        ax.add_feature(
            cfeature.COASTLINE.with_scale(scale),
            lw=0.9 if scale == "110m" else 1.15,
            ec=INK,
            zorder=6.1,
            path_effects=edge,
        )
        return
    ax.add_feature(cfeature.COASTLINE.with_scale(scale), lw=0.75, ec=COAST, zorder=6)
    ax.add_feature(cfeature.BORDERS.with_scale(scale), lw=0.5, ec=BORDER, zorder=6)
    if states:
        ax.add_feature(cfeature.STATES.with_scale(scale), lw=0.3, ec=BORDER, zorder=6)


def coasts(ax, lw: float = 0.7, zorder: float = 4, scale: str = "110m") -> None:
    """The coastline alone in the house look, and a quiet edge round the map: hemispheres, globes, ocean basins."""
    import cartopy.feature as cfeature

    ax.add_feature(cfeature.COASTLINE.with_scale(scale), lw=lw, ec=COAST, zorder=zorder)
    ax.spines["geo"].set(edgecolor=EDGE, linewidth=1.0)


GRID_STEPS = (1, 2, 5, 10, 20, 30, 60)  # degrees between a graticule's lines


def _seen(ax) -> tuple:
    """The latitudes and longitudes a map shows, from points all over it; longitudes on from its middle's, to 360."""
    import cartopy.crs as ccrs

    x, y = np.meshgrid(np.linspace(*ax.get_xlim(), 61), np.linspace(*ax.get_ylim(), 61))
    at = np.stack([x.ravel(), y.ravel()], axis=1)
    at = at[ax.patch.contains_points(ax.transData.transform(at), radius=1.0)]
    ll = ccrs.PlateCarree().transform_points(ax.projection, at[:, 0], at[:, 1])[:, :2]
    ll = ll[np.isfinite(ll).all(axis=1)]
    return ll[:, 1], ll[:, 0]


def _step(span: float, most: int) -> int:
    return next((s for s in GRID_STEPS if span / s <= most), GRID_STEPS[-1])


def _fixed(locator):
    """The places a map's own grid lines were asked for at, or None where they were left to cartopy."""
    from matplotlib.ticker import FixedLocator

    return np.asarray(locator.locs, float) if isinstance(locator, FixedLocator) else None


def graticule(ax) -> None:
    """Lines of latitude and longitude over a map's shading, in one look on every map, named at its edge where the map
    is wide enough and does not name them itself. ``ax._house_grid = True`` keeps a map without."""
    import cartopy.crs as ccrs
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb

    if getattr(ax, "_house_grid", False):
        return
    ax._house_grid = True
    ax.apply_aspect()
    ax.patch._adjust_location()  # cartopy sets a map's outline when it draws it, and a loop's frame is not drawn yet
    lat, lon = _seen(ax)
    if lat.size < 10:
        raise ValueError(f"only {lat.size} places on the map")
    polar = abs(lat).max() > 88 and np.ptp(lon) > 300 and not _straight(ax)
    around = np.sort(lon % 360)
    span = 360 - max(
        np.diff(np.append(around, around[0] + 360)).max(), 0
    )  # the longitudes shown, less their widest gap
    apart = (20 if np.ptp(lat) > 50 else 10) if polar else _step(np.ptp(lat), 7)
    parallels = np.arange(-(89 // apart) * apart, 90, apart)
    meridians = np.arange(-180, 180, 30 if polar else max(apart, _step(span, 12)))
    colour, named = INK2, False
    for g in list(getattr(ax, "_gridliners", [])) or [a for a in ax.artists if type(a).__name__ == "Gridliner"]:
        ys, xs = _fixed(g.ylocator), _fixed(g.xlocator)
        if ys is not None and ys.size == 1:
            continue  # one latitude marked for its own sake
        if any(
            (g.left_labels, g.right_labels, g.top_labels, g.bottom_labels)
        ):  # it names its lines: they are drawn here
            named = True
            parallels = parallels if ys is None else ys
            meridians = meridians if xs is None else xs
            g.ylocator, g.xlocator = (mpl.ticker.FixedLocator(list(v)) for v in (parallels, meridians))
            g.xlines = g.ylines = False
            own = g.collection_kwargs.get("color")
            colour = own if own is not None and min(to_rgb(own)) > 0.9 else colour  # white, over a dark picture
        else:
            g.remove()
    top = 80.0 if polar else 90.0
    runs = [(np.arange(-180, 180.5, 1.0), np.full(361, v)) for v in parallels]
    ups = np.arange(-top, top + 0.5, 1.0)
    runs += [(np.full(ups.size, v), ups) for v in meridians]
    names = [_degrees(v, "NS") for v in parallels] + [_degrees(v, "EW") for v in meridians]
    far = 0.25 * np.ptp(ax.get_xlim())
    segments, places = [], []
    for k, (x, y) in enumerate(runs):
        xy = ax.projection.transform_points(ccrs.PlateCarree(), x, np.clip(y, -89.8, 89.8))[:, :2]
        xy[~np.isfinite(xy).all(axis=1)] = np.nan
        cut = np.flatnonzero(~(np.hypot(*np.diff(xy, axis=0).T) < far)) + 1  # at the projection's own edge
        segments += [part for part in np.split(xy, cut) if len(part) > 1]
        places.append((names[k], xy, y, k < len(names) - len(meridians)))
    fills = [c.get_zorder() for c in (*ax.collections, *ax.images) if _shading(c)]
    z = max([2.0, *fills]) + 0.02
    small = ax.get_window_extent().width / ax.figure.dpi < 4.0
    lines = LineCollection(
        segments, colors=[colour], linewidths=0.55 if small else 0.9, alpha=0.75, linestyles=[(0, (5, 3))], zorder=z
    )
    ax.set_autoscale_on(False)
    ax.add_collection(lines, autolim=False)
    if not named and colour == INK2:
        _grid_names(ax, places, polar, oval=span > 300 and not polar and not _straight(ax))


def _straight(ax) -> bool:
    """Whether a map's parallels and meridians are the sides of a rectangle."""
    return type(ax.projection).__name__ in ("PlateCarree", "Mercator", "Miller", "LambertCylindrical")


def _shading(c) -> bool:
    """Whether an artist colours an area of a map: an image, a mesh or filled contours."""
    from matplotlib.collections import QuadMesh
    from matplotlib.contour import ContourSet
    from matplotlib.image import AxesImage

    return isinstance(c, (QuadMesh, AxesImage)) or (isinstance(c, ContourSet) and c.filled)


def _degrees(v: float, sides: str) -> str:
    v = (v + 180) % 360 - 180 if sides == "EW" else v
    side = "" if v == 0 or abs(v) == 180 else sides[0 if v > 0 else 1]
    return f"{abs(v):g}°{side}"


def dots(ax, lat, lon, sig, size: float = 1.0) -> None:
    """A dot on the cells of `sig` over a map's shading, thinned where they would run into one another; a line in the
    map's corner where nothing passes the test."""
    import cartopy.crs as ccrs

    i, j = np.nonzero(sig)
    xy = ax.projection.transform_points(ccrs.PlateCarree(), np.asarray(lon)[j], np.asarray(lat)[i])[:, :2]
    box = ax.get_position()
    width = box.width * ax.figure.get_figwidth() * 72  # points
    west, east = ax.get_xlim()
    middle = ax.projection.transform_points(
        ccrs.PlateCarree(), np.mean(lon) + np.array([0, abs(lon[1] - lon[0])]), np.full(2, np.mean(lat))
    )
    pitch = width * np.hypot(*(middle[1] - middle[0])[:2]) / (east - west)
    skip = max(1, int(np.ceil(3.2 / pitch)))
    # where the meridians close in (towards the pole of a polar map) a row keeps every 2nd, 4th, ... of its dots
    row = [
        ax.projection.transform_points(ccrs.PlateCarree(), np.full(len(lat), np.mean(lon) + d), np.asarray(lat))[:, :2]
        for d in (0, abs(lon[1] - lon[0]))
    ]
    zonal = np.nan_to_num(width * np.hypot(*(row[1] - row[0]).T) / (east - west))  # no width at the pole itself
    closer = pitch / np.maximum(zonal, 1e-9)
    every = skip * 2 ** np.clip(np.round(np.log2(np.maximum(closer, 1))), 0, 30).astype(np.int64)
    keep = (i % skip == skip // 2) & ((j - skip // 2) % every[i] == 0)
    if keep.any():
        ax.scatter(*xy[keep].T, s=1.7 * size, c=INK, lw=0, zorder=3)
    if not i.size:
        ax.text(0.015, 0.02, "Nothing significant", transform=ax.transAxes, fontsize=8, color=INK2, va="bottom",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=9)  # fmt: skip


def _ticked(axis) -> bool:
    """Whether a map carries tick labels of its own along this axis."""
    return axis.get_visible() and any(t.get_visible() and t.get_text().strip() for t in axis.get_ticklabels())


def _map_below(ax) -> bool:
    """Whether the same longitudes run on in another map close under this one, a strip in a stack: the foot of the
    stack names them once."""
    box, near = ax.get_window_extent(), 0.8 * ax.figure.dpi
    for other in ax.figure.axes:
        if (
            other is ax
            or not other.get_visible()
            or type(getattr(other, "projection", None)) is not type(ax.projection)
        ):
            continue
        b = other.get_window_extent()
        aligned = abs(b.x0 - box.x0) < 2 and abs(b.x1 - box.x1) < 2 and np.allclose(ax.get_xlim(), other.get_xlim())
        if aligned and -2 < box.y0 - b.y1 < near:
            return True
    return False


def _grid_names(ax, places: list, polar: bool, oval: bool = False) -> None:
    """The graticule's values just inside the map's edge: latitudes at the left, longitudes along the foot (round the
    rim of a polar map, at 45°S on an oval world map); none on a small panel, none over other text, and none the map's
    own ticks or the foot of its stack already give."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    box = ax.get_window_extent(renderer)
    if box.width < 0.45 * fig.bbox.width or box.width / fig.dpi < 4.0:
        return
    taken = [
        t.get_window_extent(renderer)
        for t in (
            *fig.texts,
            *(t for a in fig.axes for t in a.texts),
            *(a.get_legend() for a in fig.axes),
            *fig.legends,
        )
        if t is not None and t.get_visible() and (not hasattr(t, "get_text") or t.get_text().strip())
    ]
    mark = 9 * fig.dpi / 72  # the site's name keeps the lower right corner (sign)
    taken.append(mtransforms.Bbox([[box.x1 - 8 * mark, box.y0], [box.x1, box.y0 + 2.2 * mark]]))
    given = {True: _ticked(ax.yaxis), False: _ticked(ax.xaxis) or (_straight(ax) and _map_below(ax))}
    middle, em = np.array([box.x0 + box.width / 2, box.y0 + box.height / 2]), 9 * fig.dpi / 72
    for name, xy, lat, parallel in places:
        if given[parallel]:
            continue
        px = ax.transData.transform(np.nan_to_num(xy, nan=-1e30))
        ok = np.isfinite(xy).all(axis=1)
        ok &= ax.patch.contains_points(px)
        if not ok.any():
            continue
        px = px[ok]
        if parallel:
            at, ha, va = px[np.argmin(px[:, 0])] + (0.4 * em, 0), "left", "bottom"
        elif polar:
            at = px[np.argmin(np.abs(lat[ok]))]
            inward = middle - at
            at, ha, va = at + 1.6 * em * inward / max(np.hypot(*inward), 1.0), "center", "center"
        elif oval:
            at, ha, va = px[np.argmin(np.abs(lat[ok] + 45))], "center", "center"
        else:
            at, ha, va = px[np.argmin(px[:, 1])] + (0.3 * em, 0.4 * em), "left", "bottom"
        if not (parallel or polar or oval) and px[:, 1].min() > box.y0 + 0.12 * box.height:
            continue  # it leaves by a side, where the latitudes are named
        text = ax.text(*ax.transAxes.inverted().transform(at), name, transform=ax.transAxes, fontsize=9, color=INK2,
                       ha=ha, va=va, zorder=8.5)  # fmt: skip
        halo(text)
        where = text.get_window_extent(renderer)
        inside = box.x0 <= where.x0 and where.x1 <= box.x1 and box.y0 <= where.y0 and where.y1 <= box.y1
        if not inside or any(where.overlaps(b) for b in taken):
            text.remove()
        else:
            taken.append(where)


def graticules(fig) -> None:
    """A graticule on every map of a figure about to be saved (``_hooks``). One that fails is reported and left out:
    the figure itself still goes out."""
    for ax in fig.axes:
        if not hasattr(ax, "projection"):
            continue
        try:
            graticule(ax)
        except Exception as e:
            print(f"::warning::house graticule left out: {type(e).__name__}: {e}")


def _extents(ax, renderer) -> list:
    """The boxes of one panel's frame, titles, axis labels and ticks, legend and texts, in pixels."""
    parts = [ax.title, ax._left_title, ax._right_title, ax.get_legend(), *(t for t in ax.texts if not t.get_clip_on())]
    boxes = [a.get_window_extent(renderer) for a in parts if a is not None and a.get_visible()]
    boxes += [b for b in (ax.xaxis.get_tightbbox(renderer), ax.yaxis.get_tightbbox(renderer)) if b is not None]
    return [ax.bbox, *(b for b in boxes if b.width > 0 and b.height > 0)]


def labels(fig) -> None:
    """Every axis label of the figure, colour bars' included, semibold in ink and at least LABEL_SIZE."""
    for ax in fig.axes:
        for lab in (ax.xaxis.label, ax.yaxis.label):
            if lab.get_text():
                lab.set_fontweight("semibold")
                lab.set_color(INK)
                lab.set_fontsize(max(lab.get_fontsize(), LABEL_SIZE))


def clear(fig, dpi: float | None = None, gap: float = 5.0) -> None:
    """Keep the text set on the figure itself (title, subtitle, footnote, source line) off its panels. Where a line above
    the panels reaches a panel's title, one below them reaches a tick label, an axis label or a colour bar's label, or
    a footnote runs past the bottom edge, the figure grows by the shortfall plus ``gap`` points and every panel keeps
    its size; a figure that is already clear
    is left as it is, and so is one laid out by an engine. Call it last, before saving, with the resolution it is saved
    at (hinted text is not the same height in points at every resolution); not on loop frames, which must keep one size
    from frame to frame."""
    labels(fig)
    own = fig.dpi
    fig.set_dpi(dpi or own)
    _clear(fig, gap)
    fig.set_dpi(own)


def _fit(fig, r) -> bool:
    """Wrap the left-aligned lines set on the figure that reach its right edge, at the margin they start from; true
    when any was wrapped. A paragraph that came wrapped by a count of characters is run together first, so that it
    fills its new lines."""
    wrapped = False
    for t in fig.texts:
        if not (t.get_visible() and t.get_text().strip()) or t.get_ha() != "left" or t.get_rotation():
            continue
        e = t.get_window_extent(r)
        room = fig.bbox.width - e.x0 - min(max(e.x0, 4.0), 0.03 * fig.bbox.width)
        if e.x1 <= 0.99 * fig.bbox.width or room < 0.15 * fig.bbox.width:
            continue
        said = t.get_text().split("\n")
        full = 0.7 * max(t._get_rendered_text_width(line) for line in said)
        if all(t._get_rendered_text_width(line) >= full for line in said[:-1]):
            said = [" ".join(said)]
        lines = []
        for line in said:
            now = ""
            for word in line.split(" "):
                if now and t._get_rendered_text_width(f"{now} {word}") > room:
                    lines.append(now)
                    now = word
                else:
                    now = f"{now} {word}" if now else word
            lines.append(now)
        t.set_text("\n".join(lines))
        wrapped = True
    # an axis label longer than its axis reaches the next panel's: on two lines, broken nearest its middle
    for ax in fig.axes:
        for lab, span in ((ax.xaxis.label, ax.bbox.width), (ax.yaxis.label, ax.bbox.height)):
            s = lab.get_text()
            if not (ax.get_visible() and lab.get_visible() and " " in s) or "\n" in s:
                continue
            e = lab.get_window_extent(r)
            if max(e.width, e.height) > 1.04 * span:
                cut = min((i for i, c in enumerate(s) if c == " "), key=lambda i: abs(i - len(s) / 2))
                lab.set_text(f"{s[:cut]}\n{s[cut + 1 :]}")
                wrapped = True
    return wrapped


def _clear(fig, gap: float) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    if _fit(fig, r):
        fig.canvas.draw()
    # an engine keeps the lines off the panels itself; the placeholder tight_layout() leaves behind does nothing more
    if not isinstance(fig.get_layout_engine(), (type(None), PlaceHolderLayoutEngine)):
        return
    h, pad = fig.bbox.height, gap * fig.dpi / 72
    axes = [ax for ax in fig.axes if ax.get_visible()]
    if not axes:  # a figure of text alone (a note in place of a chart): nothing to keep its lines off
        return
    body = [b for ax in axes for b in _extents(ax, r)] + [leg.get_window_extent(r) for leg in fig.legends]
    top, bottom = max(ax.bbox.y1 for ax in axes), min(ax.bbox.y0 for ax in axes)  # of the panels' frames
    texts = [(t, t.get_window_extent(r)) for t in fig.texts if t.get_visible() and t.get_text().strip()]
    head = [t for t, e in texts if e.y1 > top and e.y0 > bottom]
    foot = [t for t, e in texts if e.y0 < bottom and e.y1 < top]
    # the lines above the panels, top down: one that reaches the line over it moves down to sit under it
    drop, placed, apart = {}, [], 2 * fig.dpi / 72

    def line_top(t, e) -> float:
        """The top of the line a text was set at: a wrapped one that stands on its baseline has grown upwards."""
        n = t.get_text().count("\n") + 1
        return e.y1 - (e.height * (n - 1) / n if t.get_va() in ("baseline", "bottom") else 0.0)

    for t, e in sorted(((t, e) for t, e in texts if t in head), key=lambda q: -line_top(*q)):
        d = max([e.y1 - (y0 - apart) for x0, x1, y0 in placed if x0 < e.x1 and e.x0 < x1] + [0.0])
        drop[t] = d
        placed.append((e.x0, e.x1, e.y0 - d))

    def short(group, below: bool) -> float:
        """How far the texts of ``group`` reach into the panels under (above) them, plus the gap; 0 when clear."""
        need = 0.0
        for t, e in texts:
            for b in body if t in group else ():
                y0 = e.y0 - drop.get(t, 0.0)
                if b.x0 < e.x1 and e.x0 < b.x1 and (b.y0 < e.y1 if below else y0 < b.y1):  # (not one beyond the text)
                    need = max(need, (b.y1 - y0 if below else e.y1 - b.y0) + pad)
        return need

    up, down = short(head, True), short(foot, False)
    low = max([apart - e.y0 for t, e in texts if t in foot and e.y0 < 0] + [0.0])  # a footnote cut off at the bottom
    if up + down + low + max(drop.values(), default=0.0) < 0.5:
        return
    down, h2 = down + low, h + up + down + low

    for a in [*fig.texts, *fig.lines, *fig.patches, *fig.artists]:
        # (a patch's get_transform includes its own shape's, which set_transform does not take)
        base = a.get_data_transform() if isinstance(a, mpatches.Patch) else a.get_transform()
        if base.contains_branch(fig.transFigure):  # in figure fractions: the same pixels, dy higher
            above = a in head or (a not in foot and not hasattr(a, "get_text") and a.get_window_extent(r).y0 > top)
            dy = low if a in foot else down + up - drop.get(a, 0.0) if above else down
            a.set_transform(mtransforms.Affine2D().scale(1, h / h2).translate(0, dy / h2) + base)
    for leg in fig.legends:
        e = leg.get_window_extent(r)
        leg.borderaxespad = 0
        leg.set_loc("lower left")
        leg.set_bbox_to_anchor((e.x0 / fig.bbox.width, (e.y0 + down) / h2), transform=fig.transFigure)
    for ax in axes:  # (an inset placed by a locator follows its parent whatever is set here)
        p = ax.get_position(original=True)
        ax.set_position([p.x0, (p.y0 * h + down) / h2, p.width, p.height * h / h2])
    fig.set_figheight(h2 / fig.dpi)


def legend_room(ax, gap: float = 4.0) -> None:
    """Stretch a panel's linear y axis until the lines and bars under its legend pass clear of it, by the measured
    shortfall plus ``gap`` points; for a legend along the panel's top or bottom edge, and nothing where they are clear
    already. Call it once the panel's data, limits and legend are set."""
    leg = ax.get_legend()
    if leg is None or ax.get_yscale() != "linear":
        return
    fig = ax.figure
    fig.canvas.draw()
    box, frame, pad = leg.get_window_extent(fig.canvas.get_renderer()), ax.bbox, gap * fig.dpi / 72
    ys = []  # the heights, in pixels, that the data reaches across the legend's width
    for a in (*ax.lines, *ax.patches):
        if not a.get_visible() or not a.get_transform().contains_branch(ax.transData):  # (not a line across the panel)
            continue
        v = a.get_transform().transform_path(a.get_path()).vertices
        v = v[np.isfinite(v).all(1)]
        ys.append(v[(v[:, 0] >= box.x0 - pad) & (v[:, 0] <= box.x1 + pad), 1])
        x0, y0, x1, y1 = v[:-1, 0], v[:-1, 1], v[1:, 0], v[1:, 1]
        dx = np.where(x1 == x0, 1.0, x1 - x0)
        for edge in (box.x0 - pad, box.x1 + pad):  # where a segment crosses the legend's side
            t = (edge - x0) / dx
            ys.append((y0 + (y1 - y0) * t)[(x1 != x0) & (t > 0) & (t < 1)])
    ys = np.concatenate(ys) if ys else np.empty(0)
    ys = ys[(ys > frame.y0) & (ys < frame.y1)]
    if not ys.size:
        return
    lo, hi = ax.get_ylim()
    if box.y0 + box.y1 > frame.y0 + frame.y1:  # a legend along the top: room above the data
        have, need = (box.y0 - pad - frame.y0) / frame.height, (ys.max() - frame.y0) / frame.height
        if need > have > 0.25:
            ax.set_ylim(lo, lo + (hi - lo) * need / have)
    else:
        have, need = (frame.y1 - box.y1 - pad) / frame.height, (frame.y1 - ys.min()) / frame.height
        if need > have > 0.25:
            ax.set_ylim(hi - (hi - lo) * need / have, hi)


def spaced(axis, gap: float = 3.0) -> None:
    """Thin an axis's tick labels where neighbours run together: every second (third, ...) kept, counted in from both
    ends so that a scale symmetric about zero stays so. For fixed ticks, a colour bar's levels; call it once the
    figure's layout is set."""
    fig = axis.figure
    fig.canvas.draw()
    rend, horiz = fig.canvas.get_renderer(), axis.axis_name == "x"
    labs = [t for t in axis.get_ticklabels() if t.get_visible() and t.get_text()]
    span = [(b.x0, b.x1) if horiz else (b.y0, b.y1) for b in (t.get_window_extent(rend) for t in labs)]
    order = sorted(range(len(labs)), key=lambda i: span[i][0])
    n, pad = len(order), gap * fig.dpi / 72
    for k in range(1, max(n, 2)):
        keep = [order[i] for i in range(n) if min(i, n - 1 - i) % k == 0]
        if all(span[b][0] - span[a][1] >= pad for a, b in itertools.pairwise(keep)):
            break
    for i, t in enumerate(labs):
        t.set_visible(i in keep)


def halo(*texts, colour: str = "white", width: float = 2.4) -> None:
    """Outline labels in ``colour`` (that of the ground they stand on), so that the lines, contours or hatching
    behind them stop short of the letters."""
    for t in texts:
        t.set_path_effects([patheffects.withStroke(linewidth=width, foreground=colour)])


HALF = 1.1774  # Mahalanobis radius holding half of a bivariate normal: sqrt(2 ln 2)


def half(ax, a, b, colour, zorder: float = 5) -> None:
    """The ellipse holding half of an ensemble's members at the points (a, b): a bivariate normal's, from their
    covariance, tinted and outlined in ``colour``."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return
    w, v = np.linalg.eigh(np.cov(a[ok], b[ok]))
    for kw in (dict(fc=colour, ec="none", alpha=0.10), dict(fc="none", ec=colour, alpha=0.55, lw=1.0)):
        ax.add_patch(
            mpatches.Ellipse(
                (a[ok].mean(), b[ok].mean()),
                2 * HALF * np.sqrt(max(w[1], 0)),
                2 * HALF * np.sqrt(max(w[0], 0)),
                angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])),
                zorder=zorder,
                **kw,
            )
        )


def boxes(ax, x, y, radius: float = 4.0) -> list:
    """Display boxes of ``radius`` points around data points (markers, the vertices of a track): what ``place`` keeps
    a label off. Call it once the figure is drawn."""
    r = radius * ax.figure.dpi / 72
    pts = ax.transData.transform(np.column_stack([np.atleast_1d(x), np.atleast_1d(y)]))
    return [
        mtransforms.Bbox.from_extents(px - r, py - r, px + r, py + r) for px, py in pts if np.isfinite([px, py]).all()
    ]


def place(ax, text: str, xy, spots, avoid: list, **kw):
    """Label the data point ``xy`` at the first of ``spots`` (offsets of the label's centre, in points) where it lies
    inside the panel and clear of every box of ``avoid`` (display boxes: markers, other labels, a legend), else at the
    spot that overlaps them least; the label's own box then joins ``avoid``. Call it once the figure is drawn."""
    rend = ax.figure.canvas.get_renderer()
    lab = ax.annotate(text, xy, textcoords="offset points", xytext=spots[0], ha="center", va="center", **kw)
    best = (np.inf, spots[0])
    for spot in spots:
        lab.set_position(spot)
        b = lab.get_window_extent(rend)
        hit = sum(
            max(0.0, min(b.x1, a.x1) - max(b.x0, a.x0)) * max(0.0, min(b.y1, a.y1) - max(b.y0, a.y0)) for a in avoid
        )
        if not (ax.bbox.contains(b.x0, b.y0) and ax.bbox.contains(b.x1, b.y1)):
            hit += b.width * b.height
        if hit < best[0]:
            best = (hit, spot)
        if not hit:
            break
    lab.set_position(best[1])
    avoid.append(lab.get_window_extent(rend))
    return lab


def ring(angle: float, reach=(2, 10, 19, 30), half=(21, 11)) -> list:
    """Spots for ``place`` around a point: offsets of a label's centre on ellipses ``reach`` points beyond the label's
    half width and half height ``half``, nearest first, each ring starting at ``angle`` (degrees) and fanning out."""
    turns = [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180]
    return [
        ((half[0] + r) * np.cos(np.deg2rad(angle + t)), (half[1] + r) * np.sin(np.deg2rad(angle + t)))
        for r in reach
        for t in turns
    ]
