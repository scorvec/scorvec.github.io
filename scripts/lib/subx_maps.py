"""The map geometry and drawing the extended-range pages share (GEPS render_maps/prob_maps, GEFS gefs_live/gefs_probs and
AIFS-SUBS through gefs_live): the views, the weekly sheets' and the daily loops' layouts, the colour bands and one panel.

An anomaly is drawn as filled bands of even, round steps, on the model's grid carried to half a degree by cubic splines
(a 1.5 degree cell is a visible square on these maps). That smooths the drawing only: it adds no detail to the forecast."""

from __future__ import annotations

import numpy as np

# `extent`: west, east, south, north. `box`: the view's edges in its own projection (km: left, right, bottom, top), for
# a frame the map fills to its corners. `cols`: panels across a weekly sheet, up to six panels and past six. `single`:
# each week is drawn on its own too (week_map). `states`: state and province lines, drawn unless the view is polar.
DOMAINS = {
    # Alaska to Newfoundland and central Mexico to the Arctic coast: the open Pacific is in the hemispheric views
    "na": dict(
        label="North America",
        extent=(-168, -52, 12, 72),
        box=(-3650, 3650, -2050, 3750),
        central=-100,
        proj="lambert",
        cols=(3, 3),
        single=True,
        dpi=150,
        loop_dpi=165,
    ),
    "sa": dict(label="South America", extent=(-95, -30, -58, 15), central=-62, proj="plate", cols=(3, 4)),
    # Full longitude circle on Mercator, both hemispheres, centred on the Pacific: the view for Rossby wave trains,
    # where what matters is the zonal chain of alternating highs and lows and how far downstream it reaches. Cut at
    # 70N/60S because Mercator's stretch is 1/cos(lat).
    "glb": dict(label="Global", extent=(-180, 180, -60, 70), central=180, proj="merc", stack=False),
    # The pole in the middle, 20°N at the rim, North America at the bottom: the view for the polar vortex and
    # high-latitude blocking, which the Mercator view cuts off at 70°N. Three panels across, four past six panels.
    "nh": dict(label="Northern Hemisphere", extent=(-180, 180, 20, 90), central=-100, proj="polar", cols=(3, 4)),
}
# Ireland and Portugal to Kamchatka and Sri Lanka to the Arctic coast, on equal areas: drawn for AIFS-SUBS only
# (aifs_subs.VIEWS). No provinces: Russia's and China's would cover the colours.
EURASIA = dict(
    label="Eurasia",
    extent=(-25, 180, 0, 80),
    box=(-6000, 5550, -4350, 4250),
    central=75,
    proj="equal",
    states=False,
    cols=(3, 3),
    dpi=150,
    loop_dpi=165,
)
# the tercile maps are read for the populated part of the continent, and have no polar view
PROB_DOMAINS = {
    "na": dict(
        label="North America",
        extent=(-132, -58, 22, 62),
        central=-97,
        proj="lambert",
        cols=(3, 3),
        dpi=150,
    ),
    "sa": DOMAINS["sa"],
    "glb": DOMAINS["glb"],
}
EASE = 0.6  # exponent of the colour scale: 1 = in step with the value
DPI, LOOP_DPI = 105, 100  # where a view names none of its own
PANEL_W = {2: 5.8, 3: 4.4, 4: 3.4}  # inches, by the panels across a weekly sheet
# Percentile of |anomaly| at the ends of the colour bar. 95 suits fields whose extremes are small-scale noise; pressure
# and height keep more of their tail, which is the pattern itself.
SCALE_PCT = {"t2m": 98.5, "t850": 98.5, "pr": 98.0, "zg500": 98.0, "mslp": 99.0}
# Fields with the ensemble-mean FIELD contoured over the anomaly: the anomaly says how unusual, the contours what the
# pattern is. Standard intervals: 4 hPa and 60 m.
CONTOUR = {"mslp": (np.arange(880.0, 1084.0, 4.0), 0.6), "zg500": (np.arange(4680.0, 6121.0, 60.0), 0.5)}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def fetch_features() -> None:
    """The coastlines, borders and states the maps and loops draw, on disk before the render processes start: cartopy
    downloads a missing Natural Earth shapefile on first use, and processes doing that at once read each other's
    half-written files (struct.error in shapefile.py)."""
    import cartopy.feature as cfeature

    for feature, scale in (
        (cfeature.COASTLINE, "50m"),
        (cfeature.BORDERS, "50m"),
        (cfeature.STATES, "50m"),
        (cfeature.COASTLINE, "110m"),
    ):
        next(iter(feature.with_scale(scale).geometries()), None)


def projection(dom):
    import cartopy.crs as ccrs

    k = dom.get("proj", "plate")
    if k == "lambert":
        return ccrs.LambertConformal(central_longitude=dom["central"], standard_parallels=(33, 45))
    if k == "equal":
        return ccrs.LambertAzimuthalEqualArea(central_longitude=dom["central"], central_latitude=45)
    if k == "merc":
        return ccrs.Mercator(
            central_longitude=dom["central"], min_latitude=dom["extent"][2], max_latitude=dom["extent"][3]
        )
    if k == "polar":
        return ccrs.NorthPolarStereo(central_longitude=dom["central"])
    return ccrs.PlateCarree(central_longitude=dom["central"])


def frame(ax, dom) -> None:
    """Set the view's edges on ax."""
    import cartopy.crs as ccrs
    import matplotlib.path as mpath

    e = dom["extent"]
    if "box" in dom:
        x0, x1, y0, y1 = (1000.0 * v for v in dom["box"])
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
    elif dom.get("proj") == "merc":
        # set_extent(-180, 180) is degenerate on a Mercator centred on 180: those bounds are the seam, and the panel
        # collapses to a line. The full globe, cut in projection coordinates.
        ax.set_global()
        ax.set_ylim(*(ax.projection.transform_point(0.0, y, ccrs.PlateCarree())[1] for y in e[2:]))
    elif dom.get("proj") == "polar":
        # a square box first: the round edge is laid out in the box's own coordinates, and in a box the map does
        # not fill it clips the lines short of the rim
        (fw, fh), (x, y, w, h) = ax.figure.get_size_inches(), ax.get_position().bounds
        side = 0.95 * min(w * fw, h * fh)
        ax.set_position([x + (w - side / fw) / 2, y + h - side / fh, side / fw, side / fh])  # room left below
        ax.set_extent(e, crs=ccrs.PlateCarree())
        turn = np.linspace(0, 2 * np.pi, 180)
        ax.set_boundary(mpath.Path(0.5 + 0.5 * np.c_[np.sin(turn), np.cos(turn)]), transform=ax.transAxes)
    else:
        ax.set_extent(e, crs=ccrs.PlateCarree())


def aspect(dom) -> float:
    """Height/width of the view in its projection: a panel of any other shape leaves white bands beside the map."""
    e = dom["extent"]
    if "box" in dom:
        x0, x1, y0, y1 = dom["box"]
        return (y1 - y0) / (x1 - x0)
    if dom.get("proj") == "polar":
        return 1.0  # a circle
    if dom.get("proj") == "merc":  # y is log(tan(45 + lat/2)) and x spans 2 pi
        y0, y1 = np.log(np.tan(np.pi / 4 + np.deg2rad(e[2:]) / 2))
        return float((y1 - y0) / (2 * np.pi))
    plt = _plt()
    f = plt.figure(figsize=(4, 4))
    a = f.add_subplot(1, 1, 1, projection=projection(dom))
    frame(a, dom)
    x0, x1, y0, y1 = a.get_extent(projection(dom))
    plt.close(f)
    return abs((y1 - y0) / (x1 - x0))


def lat_range(dom) -> tuple[float, float]:
    """The latitudes the view shows, to its corners."""
    import cartopy.crs as ccrs

    if "box" not in dom:
        return dom["extent"][2:]
    x0, x1, y0, y1 = (1000.0 * v for v in dom["box"])
    x, y = np.meshgrid(np.linspace(x0, x1, 30), np.linspace(y0, y1, 30))
    lat = ccrs.PlateCarree().transform_points(projection(dom), x, y)[..., 1]
    return float(lat.min()), float(lat.max())


def in_view(lat, dom, margin: float = 3.0):
    """Which of the latitudes the view needs, a few degrees past its edges included."""
    lo, hi = lat_range(dom)
    return (np.asarray(lat) >= lo - margin) & (np.asarray(lat) <= hi + margin)


def weekly_grid(dom, n: int = 5):
    """Figure and axes rectangles of n weekly panels -> (fig, rects, cax_rect, note_y, title_y).

    stack: wide strips one above the other; otherwise two panels across (three past six panels) unless the view names
    its own count, a short last row centred. The geometry is explicit: subplots_adjust and a colour bar attached to the
    axes fight each other."""
    plt = _plt()
    asp = aspect(dom)
    if dom.get("stack", False):
        panel_w, top_in, bot_in = 11.0, 0.72, 1.15
        map_h = panel_w * asp
        fig_w = panel_w + 0.35
        fig_h = n * (map_h + 0.30) + top_in + bot_in
        fig = plt.figure(figsize=(fig_w, fig_h))
        rects = [[0.015, 1.0 - (top_in + (i + 1) * (map_h + 0.30)) / fig_h, 0.968, map_h / fig_h] for i in range(n)]
        return fig, rects, [0.28, 0.62 / fig_h, 0.44, 0.13 / fig_h], 0.12 / fig_h, 1.0 - 0.18 / fig_h
    cols = dom.get("cols", (2, 3))[n > 6]
    panel_w, top_in, bot_in, gap_y = PANEL_W[cols], 0.92, 0.98, 0.44
    map_h = panel_w * asp
    rows = -(-n // cols)
    fig_w = cols * panel_w + 0.30
    fig_h = rows * map_h + (rows - 1) * gap_y + top_in + bot_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    w_frac = panel_w / fig_w
    last = n - (rows - 1) * cols  # panels in the last row, centred as a group
    rects = []
    for i in range(n):
        row, col = divmod(i, cols)
        y = 1.0 - (top_in + (row + 1) * map_h + row * gap_y) / fig_h
        x = 0.010 + col * (w_frac + 0.006)
        if row == rows - 1 and last < cols:
            x += (cols - last) * (w_frac + 0.006) / 2
        rects.append([x, y, w_frac * 0.98, map_h / fig_h])
    return fig, rects, [0.23, 0.44 / fig_h, 0.54, 0.15 / fig_h], 0.06 / fig_h, 1.0 - 0.18 / fig_h


def loop_figure(dom):
    """One frame of a daily loop -> (fig, map axes, colour-bar axes). Every frame has the same pixels: the margins are
    set in inches and nothing is cropped to its content, or the loop would jitter."""
    plt = _plt()
    fw, top_in, bot_in = 7.6, 0.62, 0.72
    map_h = fw * aspect(dom)
    fig_h = map_h + top_in + bot_in
    fig = plt.figure(figsize=(fw, fig_h))
    ax = fig.add_axes([0.0, bot_in / fig_h, 1.0, map_h / fig_h], projection=projection(dom))
    return fig, ax, fig.add_axes([0.14, 0.27 / fig_h, 0.72, 0.14 / fig_h])


def week_map(dom, lat, lon, v, levels, cmap, title: str, label: str, path, over=None, clev=None, clw=0.5) -> str:
    """One week on its own, as large as the page shows a figure, on the colour bands of the week's sheet -> file name."""
    plt = _plt()
    fig, ax, cax = loop_figure(dom)
    mesh = panel(ax, lat, lon, v, dom, levels, cmap, over=over, clev=clev, clw=clw)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=5)
    colorbar(fig, mesh, cax, label, 9.0)
    fig.savefig(path, dpi=200, facecolor="white", pil_kwargs={"quality": 80, "method": 6})
    plt.close(fig)
    return path.name


def limit(fields, lat, lon, dom, tag: str) -> float:
    """The colour scale's end for a figure's panels (n, lat, lon) together, from the grid points inside the view: one
    deep week does not set it for all, nor does weather on the other side of the globe."""
    import cartopy.crs as ccrs

    lon, lat = np.meshgrid((np.asarray(lon) + 180.0) % 360.0 - 180.0, lat)
    if "box" in dom:
        x, y = np.moveaxis(projection(dom).transform_points(ccrs.Geodetic(), lon, lat)[..., :2] / 1000.0, -1, 0)
        w, e, s, n = dom["box"]
    else:
        x, y, (w, e, s, n) = lon, lat, dom["extent"]
    v = np.abs(np.asarray(fields)[:, (x >= w) & (x <= e) & (y >= s) & (y <= n)])
    v = v[np.isfinite(v)]
    return float(np.percentile(v, SCALE_PCT.get(tag, 95))) if v.size else 1.0


def bands(lim: float, tag: str = "", change: bool = False):
    """Round colour steps from -lim to lim, the same on both sides, with one band across zero that stays white: even
    steps outward, about ten a side, and one or two finer ones next to zero. A temperature's start at 0.5
    degrees, and its change from run to run at 0.2 or 0.25, whichever the steps fall on."""
    step = lim / 10
    mag = 10.0 ** np.floor(np.log10(step))
    step = mag * min((1, 2, 2.5, 5, 10), key=lambda s: abs(np.log(s * mag / step)))
    n = max(round(lim / step), 1)
    up = (
        step
        * np.r_[
            {1: (0.5,), 2: (0.25, 0.5), 2.5: (0.2, 0.4), 5: (0.2, 0.5), 10: (0.5,)}[round(step / mag, 1)], 1 : n + 1
        ]
    )
    if tag in ("t2m", "t850"):
        first = 0.5
        if change:
            first = 0.25 if np.isclose(step / 0.25, max(round(step / 0.25), 1)) else 0.2
        up = np.r_[first, up[up > first + 1e-9]]
    return np.r_[-up[::-1], up]


def balanced(x):
    """Blue below zero, red above, for x from -1 to 1: at the same distance from zero the two have the same lightness
    and the same strength (OKLCH), so that neither side of a map looks further from normal than the other."""
    x = np.asarray(x, float)
    far = np.abs(x)
    light = np.interp(far, (0, 0.2, 0.4, 0.6, 0.8, 1), (0.975, 0.90, 0.79, 0.65, 0.49, 0.33))
    chroma = np.interp(far, (0, 0.2, 0.4, 0.6, 0.8, 1), (0.0, 0.045, 0.092, 0.128, 0.135, 0.092))
    hue = np.deg2rad(np.where(x < 0, 250.0, 25.0))
    lab = np.stack([light, chroma * np.cos(hue), chroma * np.sin(hue)], -1)
    lms = lab @ np.array(
        [[1, 1, 1], [0.3963377774, -0.1055613458, -0.0894841775], [0.2158037573, -0.0638541728, -1.2914855480]]
    )
    rgb = lms**3 @ np.array(
        [
            [4.0767416621, -1.2684380046, -0.0041960863],
            [-3.3077115913, 2.6097574011, -0.7034186147],
            [0.2309699292, -0.3413193965, 1.7076147010],
        ]
    )
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


def shades(levels, cmap: str) -> list:
    """The colour of each band of bands(), or of any levels even about zero, and of the two ends beyond: colour comes
    on faster near zero (EASE) than in step with the value, or one deep Arctic anomaly leaves the 2-3 degrees of the
    middle latitudes almost white. The first band either side of a level at zero stays pale. Blue and red are
    balanced()'s."""
    import matplotlib

    cm = matplotlib.colormaps[cmap]
    mid = (levels[:-1] + levels[1:]) / 2 / levels[-1]
    x = np.sign(mid) * np.abs(mid) ** EASE
    zero = np.isclose(levels, 0, atol=1e-9 * levels[-1])
    x[zero[:-1] | zero[1:]] /= 2
    if cmap == "RdBu_r":
        return [(*c, 1.0) for c in balanced(np.r_[-1, x, 1])]
    return [cm(0.0), *cm(0.5 + 0.5 * x), cm(1.0)]


def tercile_shades(cmap: str):
    """The colour ramp of a most likely tercile, from no signal (a third) to the end of its colour bar: like an anomaly's
    it comes on faster at the low end. The top of the colour map is left out, it is nearly black,
    and more of the greys': near normal is the least news."""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap

    x = 0.08 + (0.37 if cmap == "Greys" else 0.64) * np.linspace(0, 1, 256) ** EASE
    return LinearSegmentedColormap.from_list(f"{cmap}_tercile", matplotlib.colormaps[cmap](x))


def finer(lat, lon, *fields, step: float = 0.5, order: int = 3):
    """Fields (lat, lon) of a regular grid round the globe carried to `step` degrees by splines of the given order ->
    (lat, lon, *fields). A grid already that fine is returned as it is. Cells whose nearest grid point is missing stay
    missing."""
    from scipy.ndimage import distance_transform_edt, map_coordinates

    d = abs(float(lon[1] - lon[0]))
    if d <= step * 1.01:
        return (lat, lon, *fields)
    k = round(d / step)
    y = np.arange((len(lat) - 1) * k + 1) / k
    x = np.arange(len(lon) * k) / k
    pad = 8  # columns repeated past the seam, so the splines are continuous there
    at = np.meshgrid(y, x + pad, indexing="ij")
    out = []
    for field in fields:
        f = np.pad(np.asarray(field, float), ((0, 0), (pad, pad)), mode="wrap")
        gone = ~np.isfinite(f)
        if gone.all():
            out.append(np.full(at[0].shape, np.nan))
            continue
        if gone.any():  # filled from the nearest value for the splines, blanked again after them
            f = f[tuple(distance_transform_edt(gone, return_distances=False, return_indices=True))]
        g = map_coordinates(f, at, order=order, mode="nearest")
        if gone.any():
            g[map_coordinates(gone.astype(float), at, order=0, mode="nearest") > 0.5] = np.nan
        out.append(g)
    return (np.interp(y, np.arange(len(lat)), lat), lon[0] + x * (lon[1] - lon[0]), *out)


def panel(ax, lat, lon, v, dom, levels, cmap, over=None, clev=None, clw=0.5):
    """One map: v (lat, lon) in filled bands, the field `over` contoured at clev on top. lon is a full circle."""
    import house
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib.axes import Axes

    frame(ax, dom)
    lat, lon, v, *more = finer(np.asarray(lat), np.asarray(lon), v, *([over] if over is not None else []))
    # columns west to east across the view, its far side the seam, closed by repeating the first
    rel = (lon - dom["central"] + 180.0) % 360.0 - 180.0
    o = np.argsort(rel)
    x = np.clip(np.r_[rel[o], rel[o][0] + 360.0], -179.999, 179.999) + dom["central"]
    # projected before the contours are traced: polygons projected after it are slow, and stop short of a round rim.
    # Geodetic, not PlateCarree: cartopy gives the pole no position from the latter, and a contour through it breaks.
    xy = ax.projection.transform_points(ccrs.Geodetic(), *np.meshgrid(x, lat))

    def closed(f):
        return np.concatenate([f[:, o], f[:, o][:, :1]], axis=1)

    # matplotlib's own method: the points are projected already, and cartopy's rebuilds every polygon to find its limits,
    # which fails on the ones of no area at the pole
    m = Axes.contourf(ax, xy[..., 0], xy[..., 1], closed(v), levels=levels, colors=shades(levels, cmap), extend="both")
    if more and clev is not None:
        f = closed(more[0])
        if "box" in dom:  # the lines end at the frame, so that their labels fall inside it
            x0, x1, y0, y1 = (1000.0 * v for v in dom["box"])
            f = np.where((xy[..., 0] > x0) & (xy[..., 0] < x1) & (xy[..., 1] > y0) & (xy[..., 1] < y1), f, np.nan)
        cs = Axes.contour(ax, xy[..., 0], xy[..., 1], f, levels=clev, colors="#1f1f1f", linewidths=clw)
        ax.clabel(cs, cs.levels[::2], inline=True, fontsize=6, fmt="%.0f")
    house.coasts(ax, lw=0.6, scale="50m")
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.45, edgecolor="#4a4a4a")
    if dom.get("states", dom.get("proj") != "polar"):
        ax.add_feature(cfeature.STATES.with_scale("50m"), lw=0.25, edgecolor="#7a7a7a")
    return m


def loop_label(tag: str, unit: str) -> str:
    """The colour bar's label on a loop frame, whose title names the field."""
    return f"{unit}, against 1991–2020" + ("   ·   contours: ensemble mean" if tag in CONTOUR else "")


def colorbar(fig, mesh, cax, label: str, size: float = 10.0):
    """The anomaly's colour bar, its label above it, every band as wide as the next: a tick at each level, or at every
    other one outward from the first either side of zero. Where the band across zero is too narrow for the labels of its
    two edges, one label between them names both."""
    up = mesh.levels[mesh.levels > 0]
    up = up[:: 1 if len(up) <= 9 else 2]
    band = 72 * fig.get_figwidth() * cax.get_position().width / (len(mesh.levels) - 1)  # points
    joint = band < 2.6 * size
    ticks = np.r_[-up[:0:-1], 0, up[1:]] if joint else np.r_[-up[::-1], up]
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", spacing="uniform", ticks=ticks)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}".replace("-", "−") if x else f"±{up[0]:g}")
    cb.set_label(label, fontsize=size, labelpad=4)
    cb.ax.tick_params(labelsize=size - 1.5, pad=1.5)
    return cb
