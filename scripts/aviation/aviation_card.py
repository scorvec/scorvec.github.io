"""The homepage card's picture: the forecast and the reports of the three hours with the most turbulence over the US.

python aviation_card.py assets/aviation assets/records/world.json out.webp"""

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap
from PIL import Image

folder, world, out = Path(sys.argv[1]) / "expected", Path(sys.argv[2]), sys.argv[3]
WEST, EAST, SOUTH, NORTH = -128, -64, 22, 54


def rough(day):
    """[lat, lon, share, severe] of the hours' moderate or worse reports on the card."""
    for _, la, lo, _, _, share, _, kind, value in (r[:9] for r in day["rows"]):
        if value >= (3 if kind == "p" else 0.2) and WEST < lo < EAST and SOUTH < la < NORTH:
            yield la, lo, share, value >= (4 if kind == "p" else 0.45)


day = max((json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))), key=lambda d: len(list(rough(d))))
sky = np.asarray(Image.open(folder / f"{day['valid']}.png"))
sky = sky.reshape(len(day["levels"]), -1, sky.shape[1]).max(axis=0) / day["steps"]
sky = np.roll(sky, sky.shape[1] // 2, axis=1)
shade = np.digitize(sky, [-np.log10(day["raised"]), -np.log10(day["flag"])]).astype(float)
top, step = day["lat"]
box = (-180 - step / -2, 180 - step / -2, top + (sky.shape[0] - 0.5) * step, top - step / 2)
land = [np.reshape(r, (-1, 2)) / 100 for r in json.loads(world.read_text())["land"]]

fig = plt.figure(figsize=(6, 4), dpi=120, facecolor="#dfe8ee")
ax = fig.add_axes((0, 0, 1, 1))
ax.add_collection(PolyCollection(land, facecolor="#f6f4ee", edgecolor="#a9a497", linewidth=0.6))
colours = ListedColormap(["#f3e0c0", "#eeb27c"])
ax.imshow(np.where(shade > 0, shade, np.nan), extent=box, cmap=colours, vmin=1, vmax=2, alpha=0.85, zorder=2, aspect="auto")  # fmt: skip
ax.add_collection(PolyCollection(land, facecolor="none", edgecolor="#8f8a7e", linewidth=0.7, zorder=3))
for la, lo, share, severe in rough(day):
    hue = "#26734d" if share <= day["flag"] else "#b67a00" if share <= day["raised"] else "#b3202a"
    ax.scatter(lo, la, s=130 if severe else 60, marker="^", c=hue, edgecolors="white", linewidths=0.8, zorder=4)
ax.set(xlim=(WEST, EAST), ylim=(SOUTH, NORTH))
ax.axis("off")
fig.savefig(out, pil_kwargs={"quality": 80, "method": 6})
