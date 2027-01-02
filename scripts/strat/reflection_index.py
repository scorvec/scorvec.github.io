#!/usr/bin/env python3
"""The regional reflection index (Messori et al. 2022) for every ensemble: assets/sst/reflection_index.webp, and the
days it is made of, reflection_index_daily.webp.

The index is reflection.py's: 15-day means of v*T* at 100 hPa over Siberia and Canada, so each model's boxes (the members'
daily values in its heat-flux JSON) are joined to the analysed days before its start, and a 15-day run gives the index to
day 8. The second figure has each day's own value on the index's scale, to the run's last day: the index is their 15-day
mean. The analysis is ERA5 and, after it, the AIFS control's step-0 fields (data/heatflux100_history.json).

    python reflection_index.py      # reads the published JSON, draws the figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import palette

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import reflection as RI

DATA = REPO / "assets" / "sst" / "data"
OUT = REPO / "assets" / "sst"
FIGURES = (("reflection_index.webp", False), ("reflection_index_daily.webp", True))  # file, each day's own value
MODELS = {"aifs": ("AIFS-ENS", "heatflux100.json"), "ifs": ("IFS-ENS", "ifs_heatflux100.json"),
          "gefs": ("GEFS", "gefs_heatflux100.json"), "geps": ("GEPS", "geps_heatflux100.json")}  # fmt: skip
STYLE = palette.MODEL
TAIL = 45
INK = "#1f2328"


def _read(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def model_series(era5: pd.DataFrame, daily: bool = False) -> dict:
    """{model: {init, valid, z_sib, z_can, ri, ri_p10, ri_p90}} from the models' heat-flux JSON, from the week before the
    start (those 15-day means lean on the forecast already) to a week before the run's end; `daily`, each day of the
    run by itself."""
    out, scale, seen = {}, RI.norm(era5), analysis(era5)
    for m, (_, f) in MODELS.items():
        d = _read(DATA / f)
        reg = (d or {}).get("hemispheres", {}).get("nh", {}).get("regional")
        if not reg:
            continue
        v = pd.DatetimeIndex([x[:10] for x in d["valid"]])
        x = np.stack([np.array(reg[k].get("members", [reg[k]["mean"]]), float) for k in RI.BOXES], -1)
        z = (x - scale[0]) / scale[1] if daily else RI.joined(seen, v[0], x, scale)[:, RI.BEFORE - RI.HALF :]
        ri = RI.index(z)
        out[m] = {
            "init": pd.Timestamp(d["init"]),
            "valid": pd.date_range(v[0] - pd.Timedelta(days=0 if daily else RI.HALF), periods=z.shape[1]),
            "z_sib": z[..., 0].mean(0),
            "z_can": z[..., 1].mean(0),
            "ri": ri.mean(0),
            "ri_p10": np.percentile(ri, 10, 0) if len(ri) > 1 else None,
            "ri_p90": np.percentile(ri, 90, 0) if len(ri) > 1 else None,
        }
    return out


def analysis(era5: pd.DataFrame) -> pd.DataFrame:
    """The boxes' daily v*T*: ERA5, then the AIFS control's analyses after it."""
    hist = _read(DATA / "heatflux100_history.json") or {}
    live = {k: v["nh_reg"] for k, v in hist.items() if "nh_reg" in v}
    if not live:
        return era5
    lv = pd.DataFrame(live).T[list(RI.BOXES)]
    lv.index = pd.to_datetime(lv.index, format="%Y-%m-%d %H")
    lv = lv.astype(float).groupby(lv.index.normalize()).mean()
    return pd.concat([era5, lv[lv.index > era5.index[-1]]]).asfreq("D")


def standardised(boxes: pd.DataFrame, scale, daily: bool = False) -> pd.DataFrame:
    """z_sib, z_can and the index of the analysed days; `daily`, of each day by itself on the same scale."""
    b = boxes.asfreq("D") if daily else RI.smooth_frame(boxes)
    z = pd.DataFrame((b.values - scale[0]) / scale[1], b.index, [f"z_{k}" for k in RI.BOXES])
    return z.assign(ri=RI.index(z.values)).dropna()


def render(out: Path, daily: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import house

    house.apply()

    era5 = RI.era5_boxes()
    ms = model_series(era5, daily)
    if not ms:
        raise SystemExit("no model carries the regional boxes yet")
    obs = standardised(analysis(era5), RI.norm(era5), daily)
    t1 = max(v["init"] for v in ms.values())
    x0, x1 = (t1 - pd.Timedelta(days=TAIL)).normalize(), max(v["valid"][-1] for v in ms.values())

    fig = plt.figure(figsize=(14.0, 9.4), dpi=112, facecolor=house.PAPER)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], left=0.06, right=0.88, top=0.825, bottom=0.06, hspace=0.3, wspace=0.16)  # fmt: skip
    ax = fig.add_subplot(gs[0, :])
    axs = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    o = obs[(obs.index >= x0) & (obs.index <= t1 - pd.Timedelta(days=0 if daily else RI.HALF))]
    ax.plot(o.index, o.ri, color=INK, lw=2.4)
    for m, v in ms.items():
        if v["ri_p10"] is not None:
            ax.fill_between(v["valid"], v["ri_p10"], v["ri_p90"], color=STYLE[m], alpha=0.10, lw=0)
        ax.plot(v["valid"], v["ri"], color=STYLE[m], lw=2.6)
    if not daily:  # an event is judged on the 15-day means
        ax.axhline(RI.THRESHOLD, color="#b3122b", lw=1.2, ls="--")
        ax.text(x0, RI.THRESHOLD, " event level, if held for ten days", color="#b3122b", fontsize=10, va="bottom")  # fmt: skip
    ax.set_title("Reflection index: Siberia minus Canada", loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel("sd")
    for a, k, title in ((axs[0], "z_sib", "Siberia: above zero, more eddy heat flux up than the winter mean"),
                        (axs[1], "z_can", "Canada: below zero, more eddy heat flux down than the winter mean")):  # fmt: skip
        a.plot(o.index, o[k], color=INK, lw=2.2)
        for m, v in ms.items():
            a.plot(v["valid"], v[k], color=STYLE[m], lw=2.2)
        a.set_title(title, loc="left", fontsize=11, fontweight="bold")
        a.set_ylabel("sd")
    for a in (ax, *axs):
        a.set_facecolor(house.PAPER)
        a.axhline(0, color="#9a958c", lw=0.9)
        a.axvline(t1, color="#8a8680", lw=1)
        a.set_xlim(x0, x1)
        a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    house.masthead(
        fig,
        f"FOUR ENSEMBLES, NEWEST RUN {t1:%-d %b %Y %HZ}".upper(),
        "Regional reflection index, every ensemble" + ": day by day" * daily,
        f"100 hPa eddy heat flux, {'each day by itself on the index’s scale' if daily else '15-day means, in standard deviations'}. "
        "Black: analysed. Lines: ensemble means; shading: 10–90 % of members.",
    )
    house.ends(ax, [(v["valid"][-1], v["ri"][-1], MODELS[m][0] + f" {v['ri'][-1]:+.1f}".replace("-", "−"), STYLE[m]) for m, v in ms.items()])  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=112, facecolor=house.PAPER, pil_kwargs={"quality": 88, "method": 6})
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    for name, each in FIGURES:
        render((Path(sys.argv[1]) if len(sys.argv) > 1 else OUT) / name, each)
