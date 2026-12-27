"""The homepage card's picture: the newest complete day's records on the world map.

python records_card.py assets/records out.webp"""

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

folder = Path(sys.argv[1])
index = json.loads((folder / "days.json").read_text())
newest = [d for d in index["days"] if d not in index["open"]][-1]
day = json.loads((folder / "days" / f"{newest}.json").read_text())
land = [np.reshape(r, (-1, 2)) / 100 for r in json.loads((folder / "world.json").read_text())["land"]]
fig = plt.figure(figsize=(6, 4), dpi=120)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_facecolor("#dfe8ee")
ax.add_collection(PolyCollection(land, facecolor="#f6f4ee", edgecolor="#a9a497", linewidth=0.5))
for kind, mark, colour in (("w", "v", "#c26a00"), ("c", "^", "#12808f"), ("h", "^", "#b8321f"), ("l", "v", "#1f5fa8")):
    rows = [r for r in day["records"] if r["k"] == kind]
    size = [{"d": 14, "m": 34, "a": 60}[r["t"]] for r in rows]
    ax.scatter(
        [r["x"] for r in rows],
        [r["y"] for r in rows],
        s=size,
        marker=mark,
        c=colour,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
ax.set(xlim=(-135, 60), ylim=(-50, 80))
ax.axis("off")
fig.patch.set_facecolor("#dfe8ee")
fig.savefig(sys.argv[2], pil_kwargs={"quality": 80, "method": 6})
