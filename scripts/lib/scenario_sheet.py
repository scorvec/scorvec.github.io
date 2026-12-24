"""The 500 hPa scenario sheet of the sub-seasonal pages (GEPS, GEFS, AIFS-SUBS): a row of maps for every week whose
members split into distinct scenarios, then the ensemble means of the weeks that do not."""

import datetime as dt
import textwrap

import numpy as np

import house

WIDTH, SIDE, GAP = 14.0, 0.15, 0.14  # inches: the sheet, its margins, between maps
HEAD, LINE, BELOW = 0.4, 0.27, 0.2  # a row's heading, a line of its maps' labels, the space under them
TOP, FOOT = 0.75, 1.35  # the title; the colour bar and the note
STRONG = 0.5  # pattern correlation from which a scenario is called like its nearest regime


def _limits(proj, spec):
    """The sector's outline in the projection: x and y limits."""
    import cartopy.crs as ccrs

    lon, lat = np.meshgrid(np.linspace(*sorted(spec["lon"]), 90), np.linspace(*sorted(spec["lat"]), 60))
    p = proj.transform_points(ccrs.PlateCarree(), lon, lat)
    return (p[..., 0].min(), p[..., 0].max()), (p[..., 1].min(), p[..., 1].max())


def _span(row, base) -> str:
    d0, d1 = (base + dt.timedelta(days=row[k] - 1) for k in ("w0", "w1"))
    name = f"Week {row['week']}" if row["w1"] - row["w0"] == 6 else f"Days {row['w0']}–{row['w1']}"
    return f"{name}  ·  {d0:%b %d} – {d1:%b %d}"


def _rows(weeks, base, colours) -> list:
    """The sheet's rows: (heading, [(label, field, frame colour, frame width)])."""
    out = []
    for r in (r for r in weeks if not r["noise"]):
        panels = [
            (
                f"{c['n']} of {len(r['lab'])} members ({c['n'] / len(r['lab']):.0%})\n{c['regime_name']} (r {c['r']:+.2f})",
                c["mean"],
                colours[c["regime"]],
                3.0 if c["r"] >= STRONG else 1.0,
            )
            for c in r["clusters"]
        ]
        if len(panels) < 4:
            panels.append(("Ensemble mean", r["ens"], "#b9b4a9", 1.0))
        out.append((f"{_span(r, base)}:  {r['k']} scenarios", panels))
    ncol = max((len(p) for _, p in out), default=3)
    single = [(_span(r, base), r["ens"], "#b9b4a9", 1.0) for r in weeks if r["noise"]]
    head = "No distinct scenarios:  the ensemble mean"
    return out + [("" if i else head, single[i : i + ncol]) for i in range(0, len(single), ncol)]


def draw(weeks: list, spec: dict, lat, lon, base, model: str, reference: str, colours: list, note: str = ""):
    """The sheet of one sector -> the figure. weeks: gefs_clusters.scenarios' rows; colours: one per regime."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    house.apply()
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    proj, data = ccrs.LambertConformal(np.mean(spec["lon"]), standard_parallels=(35, 55)), ccrs.PlateCarree()
    xlim, ylim = _limits(proj, spec)
    rows = _rows(weeks, base, colours)
    ncol = max(3, *(len(p) for _, p in rows))
    w = (WIDTH - 2 * SIDE - (ncol - 1) * GAP) / ncol
    h = w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    tall = [(HEAD if head else 0) + LINE * (1 + max(p[0].count("\n") for p in ps)) + h + BELOW for head, ps in rows]
    height = TOP + sum(tall) + FOOT
    fig = plt.figure(figsize=(WIDTH, height))
    lim = float(np.nanpercentile(np.abs([f for _, p in rows for _, f, _, _ in p]), 99))
    step = next((s for s in (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100) if s * 10 >= lim), 100)
    levels = np.arange(-10, 11) * step
    y = height - TOP
    for (head, panels), t in zip(rows, tall):
        if head:
            fig.text(SIDE / WIDTH, (y - 0.08) / height, head, fontsize=12.5, fontweight="bold", va="top")
        for i, (label, field, colour, line) in enumerate(panels):
            box = (SIDE + i * (w + GAP), y - t + BELOW, w, h)
            ax = fig.add_axes((box[0] / WIDTH, box[1] / height, w / WIDTH, h / height), projection=proj)
            ax.set(xlim=xlim, ylim=ylim)
            mesh = ax.contourf(lon, lat, field, levels=levels, cmap="RdBu_r", extend="both", transform=data)
            ax.contour(lon, lat, field, levels=levels[::2], colors="k", linewidths=0.4, transform=data)
            ax.add_feature(cfeature.COASTLINE.with_scale("110m"), lw=0.7, edgecolor="#333")
            for s in ax.spines.values():
                s.set(edgecolor=colour, linewidth=line)
            ax.set_title(label, fontsize=10.4, fontweight="normal", loc="left", pad=5)
        y -= t
    cb = fig.colorbar(mesh, cax=fig.add_axes((0.3, 0.98 / height, 0.4, 0.15 / height)), orientation="horizontal")
    cb.set_label("500 hPa height anomaly (m)", fontsize=10.4)
    cb.ax.tick_params(labelsize=9.6)
    foot = f"Frame colour and name: the nearest weather regime, thick from r = {STRONG}. {reference}"
    fig.text(
        0.5, 0.06 / height, "\n".join(textwrap.wrap(foot, 150)), ha="center", va="bottom", fontsize=8.8, color="#5a5650"
    )
    title = f"{spec['label']} — 500 hPa scenarios of the {len(weeks[0]['lab'])} {model} members, run of {base:%b %d, %Y}{note}"
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1 - 0.12 / height, va="top")
    return fig
