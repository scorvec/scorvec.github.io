"""Write the static study page scorvec.com/momentum-budget.html ("Earth's atmospheric momentum budget explained").

Its numbers come from the result files in studies/momentum-budget/; figures from momentum_figs.py and
momentum_anim.py.

    python scripts/aambudget/numerics_runs.py --all
    python scripts/aambudget/momentum_terms.py
    python scripts/aambudget/resolved_drag.py
    python scripts/aambudget/drag_parts_stats.py CLIM.npz FEB2014.npz      # the files of drag-parts.yml
    python scripts/aambudget/momentum_figs.py
    python scripts/aambudget/momentum_anim.py
    python scripts/aambudget/momentum_page.py
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys

import numpy as np
from momentum_terms import OUT, SITE
from PIL import Image

sys.path[:0] = [str(SITE / "scripts" / "lib"), str(SITE / "scripts" / "site")]
import apply_chrome
from svgdraw import INK, badge, head, phone, pill, svg, text, wave

PAGE = "momentum-budget.html"
URL = f"https://scorvec.com/{PAGE}"
IMG = "/studies/momentum-budget"
CODE = "https://github.com/scorvec/scorvec.github.io/blob/main/scripts"
TITLE = "The momentum budget explained"
H1 = "Earth's atmospheric momentum budget explained"
DESC = (
    "What speeds the atmosphere up and slows it down: friction, mountain torque and parameterized drag, how weather "
    "models compute each one, the false drag their numerics can add, and the pitfalls of closing the budget."
)
BLUE, ORANGE, SEA, LAND, ROCK = "#2f6fb0", "#c8611f", "#5f8fa8", "#7fa86b", "#8b8478"


def push(x0: float, x1: float, y: float, colour: str, width: float = 6) -> str:
    """A horizontal arrow from x0 to x1."""
    way = 1 if x1 > x0 else -1
    return (
        f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{colour}" stroke-width="{width}" stroke-linecap="round"/>'
        + head(x1 + way * width * 1.6, y, 0 if way > 0 else 180, width * 3, colour)
    )


def torques() -> str:
    """The three ways the ground takes momentum from a westerly wind, side by side."""
    W, H, G = 960, 430, 330
    b = [
        '<defs><linearGradient id="mb-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#a9c4de"/>'
        f'<stop offset="1" stop-color="#eaf2f9"/></linearGradient><clipPath id="mb-clip"><rect width="{W}" height="{H}" '
        f'rx="14"/></clipPath></defs><g clip-path="url(#mb-clip)"><rect width="{W}" height="{G}" fill="url(#mb-sky)"/>'
        f'<rect y="{G}" width="640" height="{H - G}" fill="{LAND}"/>'
        f'<rect x="640" y="{G}" width="320" height="{H - G}" fill="{SEA}"/>'
    ]
    # a range the grid sees, higher pressure on its upwind side
    b.append(
        f'<path d="M70 {G} L160 150 L160 {G} Z" fill="#a19a8e"/><path d="M160 150 L250 {G} L160 {G} Z" fill="{ROCK}"/>'
    )
    for x, letter, colour in ((48, "H", ORANGE), (272, "L", BLUE)):
        b.append(f'<circle cx="{x}" cy="216" r="26" fill="{colour}" stroke="#fff" stroke-width="3"/>')
        b.append(text(x, 226, letter, 28, "middle", "#fff", 700))
    b.append(push(60, 88, 276, ORANGE, 7) + push(248, 230, 276, BLUE, 4))
    b.append(pill(160, 122, "the air pushes the range", 17))
    # hills the grid does not see, their waves breaking aloft
    hills = "".join("q18 -52 36 0 " for _ in range(6))
    b.append(f'<path d="M372 {G} {hills}Z" fill="{ROCK}"/>')
    b += [
        f'<path d="{wave(x + 40, G - 34, x, 150, 6, 8)}" fill="none" stroke="#fff" stroke-width="3.5" stroke-linecap="round"/>'
        for x in (400, 440, 480, 520)
    ]
    b.append(push(540, 440, 132, INK, 6) + pill(480, 102, "breaking waves slow the air", 17))
    # the sea surface dragged along by the wind
    b.append("".join(push(690 + 14 * i, 690 + 14 * i + 40 + 34 * i, G - 24 - 34 * i, BLUE, 5) for i in range(5)))
    b.append(
        "".join(
            f'<path d="M{x} {G + 14} q9 -7 18 0" fill="none" stroke="#fff" stroke-opacity="0.45" stroke-width="2"/>'
            for x in range(656, 940, 44)
        )
    )
    b.append(pill(800, 122, "the surface slows the wind", 17))
    for i, (name, note) in enumerate(
        (
            ("Mountain torque", "pressure on slopes"),
            ("Parameterized drag", "hills below the grid"),
            ("Friction", "all surfaces"),
        )
    ):
        x = 160 + 320 * i
        b.append(badge(x - 128, 38, i + 1) + text(x - 102, 45, name, 21, "start", INK, 700))
        b.append(text(x, G + 58, note, 19, "middle", "#fff", 600))
        if i:
            b.append(f'<line x1="{320 * i}" y1="0" x2="{320 * i}" y2="{H}" stroke="#fff" stroke-width="6"/>')
    label = (
        "Three panels. Higher pressure upwind of a mountain range pushes the range along. Waves rise from hills too small "
        "for a model's grid and break aloft, slowing the air there. The sea surface slows the wind next to it."
    )
    return phone(svg(W, H, "".join(b) + "</g>", label, "art"), ((0, 320), (320, 320), (640, 320)))


def figure(n: int, name: str, alt: str, caption: str) -> str:
    with Image.open(OUT / f"{name}.webp") as im:
        w, h = im.size
    return (
        f'<figure id="fig{n}"><a href="{IMG}/{name}.webp" class="zoom"><img src="{IMG}/{name}.webp" width="{w}" '
        f'height="{h}" alt="{alt}" loading="lazy" decoding="async"></a>\n<figcaption><b>Figure {n}.</b> {caption}</figcaption></figure>'
    )


def film(n: int, name: str, alt: str, caption: str) -> str:
    """An animation of momentum_anim.py: it plays while it is on the screen, and not at all for a reader who asks for
    less motion; its picture is the last frame."""
    with Image.open(OUT / f"{name}.webp") as im:
        w, h = im.size
    return (
        f'<figure id="fig{n}"><video class="film" controls loop muted playsinline preload="none" poster="{IMG}/{name}.webp" '
        f'width="{w}" height="{h}" aria-label="{alt}"><source src="{IMG}/{name}.mp4" type="video/mp4"></video>\n'
        f"<figcaption><b>Figure {n} (animation).</b> {caption}</figcaption></figure>"
    )


PLAYER = """<script>
(function () {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window)) return;
  var seen = new IntersectionObserver(function (all) {
    all.forEach(function (e) {
      var v = e.target;
      if (e.isIntersecting && !v.dataset.held) v.play().catch(function () {});
      else if (!e.isIntersecting && !v.paused) { v.dataset.away = 1; v.pause(); }
    });
  }, { threshold: 0.4 });
  document.querySelectorAll("video.film").forEach(function (v) {
    v.addEventListener("pause", function () { if (!v.dataset.away) v.dataset.held = 1; delete v.dataset.away; });
    v.addEventListener("play", function () { delete v.dataset.held; });
    seen.observe(v);
  });
})();
</script>"""


def signed(x: float, d: int = 1) -> str:
    return f"{x:+.{d}f}".replace("-", "−") if round(x, d) else f"{0:.{d}f}"


def drag_parts() -> dict:
    """The numbers of the drag taken apart (drag_parts_stats.py), and its table."""
    d = json.loads((OUT / "drag_parts.json").read_text())
    areas = [d["areas"][a] for a in ("b3060n", "b6030s", "glob")]
    north = areas[0]

    def cells(show) -> str:
        return "".join(f"<td>{show(a)}</td>" for a in areas)

    rows = (
        ("Surface roughness", "none", lambda a: signed(a["roughness"]["mean"])),
        ("Turbulent orographic form drag", "under 5 km", lambda a: signed(a["form"]["mean"])),
        ("Blocked air", "5 to 31 km", lambda a: signed(a["blocking"]["mean"])),
        ("Waves under the grid", "5 to 31 km", lambda a: signed(a["waves_under"]["mean"])),
        (
            "Waves the grid resolves",
            "larger",
            lambda a: f"{signed(a['waves_low']['mean'])} to {signed(a['waves_high']['mean'])}",
        ),
    )
    ratio = north["form"]["mean"] / north["friction"]["mean"]
    february = d["february"]
    waves = json.loads((OUT / "resolved_models.json").read_text())
    ifs, gdps = (waves["areas"]["b3060n"]["day2"]["waves"][k]["1000"] for k in ("ifs-0p1", "gdps"))
    return {
        "parts": "".join(f"<tr><th scope='row'>{n}</th><td>{hills}</td>{cells(f)}</tr>" for n, hills, f in rows),
        "parts_days": str(d["days"]),
        "form_n": signed(north["form"]["mean"]),
        "fric_n": signed(north["friction"]["mean"]),
        "ifs_waves": f"{ifs[0]:.1f}",
        "ci_ifs_waves": f"{ifs[1]:.1f} to {ifs[2]:.1f}",
        "ifs_dates": str(waves["n"]),
        "gdps_dates": str(waves["n_gdps"]),
        "gdps_waves": f"{gdps[0]:.1f}",
        "ci_gdps_waves": f"{gdps[1]:.1f} to {gdps[2]:.1f}",
        "form_g": signed(areas[2]["form"]["mean"]),
        "fric_g": signed(areas[2]["friction"]["mean"]),
        "ci_rough_g": " to ".join(signed(x) for x in areas[2]["roughness"]["interval"]),
        "form_share": f"{ratio * 100:.0f}",
        "form_times": f"{north['form']['mean'] / north['scheme']['mean']:.1f}",
        "form_wind": signed(north["with_wind"]["form"][0], 2),
        "wave_share": f"{north['wave_share'][0] * 100:.0f}",
        "ci_wave_share": "{:.0f} to {:.0f}".format(*(x * 100 for x in north["wave_share"][1:])),
        "waves_low": signed(north["waves_low"]["mean"]),
        "waves_high": signed(north["waves_high"]["mean"]),
        "short_swing": f"{north['short']['swing']:.1f}",
        "aloft_swing": f"{north['waves_high']['swing']:.1f}",
        "aloft_blocked": f"{north['aloft_with']['blocked'][0]:.2f}",
        "aloft_wave": f"{north['aloft_with']['wave'][0]:.2f}",
        "feb_37": f"{february['37'][1]:.2f}",
        "feb_49": f"{february['49'][1]:.2f}",
        "feb_51s": f"{february['-51'][1]:.2f}",
    }


def values() -> dict:
    """Every number the text takes from the result files, by the name it has there."""
    t = json.loads((OUT / "terms.json").read_text())
    runs = json.loads((OUT / "numerics.json").read_text())
    v = {}

    def pick(**want):
        return [r for r in runs if all(r.get(k) == x for k, x in want.items())]

    def span(xs, scale=100, d=0) -> str:
        lo, hi = f"{min(xs) * scale:.{d}f}", f"{max(xs) * scale:.{d}f}"
        return lo if lo == hi else f"{lo} to {hi}"

    total = t["split"]["total"]
    v["explained"] = f"{total['explained'] * 100:.0f}"
    for k in ("mtn", "fric", "gwd"):
        v[f"b_{k}"] = f"{total['coefficients'][k]:.2f}"
        v[f"ci_{k}"] = "{:.2f} to {:.2f}".format(*total["interval"][k])
        for part in ("wind", "mass"):
            v[f"{part}_{k}"] = f"{t['split'][part]['coefficients'][k]:.2f}"
        v[f"sd_{k}"] = f"{t['spread'][k]:.0f}"
        north = t["belts"]["b3060n"][k]
        v[f"r_{k}"], v[f"days_{k}"] = signed(north["r"], 2), f"{north['westerly_days']:.0f}"
        v[f"mean_{k}"] = signed(t["means"][k])
    v["gap"], v["gap_sd"] = signed(t["gap"]["mean"]), f"{t['gap']['sd']:.0f}"
    v["winter_r"] = f"{t['winter']['r']:.2f}"
    v["mtn1"], v["mtn25"] = signed(t["means"]["mtn1"], 0), signed(t["means"]["mtn25"], 0)
    v["coarse_r"] = f"{t['coarse_r']['mtn1']:.3f}"
    v["hours"] = ", ".join(signed(x) for x in t["hours"].values())
    names = ("60–90°N", "30–60°N", "0–30°N", "30°S–0", "60–30°S", "90–60°S")
    rows = [
        f"<tr><th scope='row'>{n}</th>"
        + "".join(f"<td>{signed(x)}</td>" for x in (*b.values(), sum(b.values())))
        + "</tr>"
        for n, b in zip(names, t["budget"].values())
    ]
    whole = [t["means"][k] for k in ("mtn", "fric", "gwd")]
    rows.append(
        "<tr class='diff'><th scope='row'>Globe</th>"
        + "".join(f"<td>{signed(x)}</td>" for x in (*whole, sum(whole)))
        + "</tr>"
    )
    v["belts"] = "".join(rows)
    for g in t["grids"]:
        if g["eps"] == 0.2:
            km = "25x" if g["dx"] == 2500 else f"{g['dx'] / 1e3:g}"
            v[f"res{km}"], v[f"lost{km}"] = (
                f"{g['resolved'] * 100:.0f}",
                f"{(1 - g['aloft'] / g['resolved']) * 100:.0f}",
            )
    for angle, name in ((0.5, "small"), (1.0, "mid"), (2.0, "big")):
        v[f"false_{name}"] = span([r["drag"] for r in pick(set="short", angle=angle, eps=0.2)])
    v["false_even"] = f"{max(r['drag'] for r in pick(set='short', eps=0.0)) * 100:.0f}"
    v["false_coarse"] = span([r["drag"] for r in pick(set="coarse")])
    base = pick(set="smoothing", points=8, eps=0.0, order=0)[0]["drag"]
    for name, eps, order, digits in (("del2_hill", 0.0, 2, 0), ("del4_hill", 0.0, 4, 1), ("off_hill", 0.2, 0, 0)):
        extra = pick(set="smoothing", points=8, eps=eps, order=order)[0]["drag"] - base
        v[name] = f"{extra * 100:.{digits}f}"
    short = json.loads((OUT / "resolved.json").read_text())
    world, north = short["glob"], short["b3060n"]
    v["short_dates"] = f"{short['dates']:,}"
    v["short_sd"], v["scheme_sd"] = f"{world['short']['swing']:.1f}", f"{world['scheme_swing']:.1f}"
    v["short_r"], v["both_sd"] = f"{world['short']['with_scheme'][0]:.2f}", f"{world['short']['swing_with_scheme']:.1f}"
    v["short_wind"], v["scheme_wind"], v["all_wind"] = (
        signed(x[0], 2) for x in (north["short"]["with_wind"], north["scheme_with_wind"], north["all"]["with_wind"])
    )
    v["short_low"], v["short_high"] = (signed(x) for x in sorted(short["means"].values()))
    v |= drag_parts()
    direct = json.loads((OUT / "diffusion.json").read_text())
    for name, digits in (("del4", 2), ("del2", 1)):
        means = [
            x[0] for year in direct.values() for k, x in year.items() if k.startswith(name) and k.endswith("terrain")
        ]
        v[f"{name}_torque"] = f"+{min(means):.{digits}f} to +{max(means):.{digits}f}"
    v["n_2020"], v["n_2026"] = (str(direct[y]["dates"][2]) for y in ("2020", "2026"))
    first = json.loads((OUT / "globe.json").read_text())["day_one"]
    v["globe_dx"] = "62"  # 640 points around the equator
    v["day_one"] = span([first[r]["error"] for r in ("equal", "offset")], scale=1)
    v["no_change"] = f"{first['no_change']:.0f}"
    v |= global_runs(json.loads((OUT / "zonal.json").read_text()))
    v["short_gap"] = f"{np.ceil(max(abs(r['numerics']) for r in pick(set='short')) * 100):.0f}"
    v["slowed"] = (
        f"{(1 - pick(set='tall', eps=0.2)[0]['low_wind'] / pick(set='tall', eps=0.0)[0]['low_wind']) * 100:.0f}"
    )
    for eps, name in ((0.0, "even"), (0.2, "off")):
        near = [r for r in pick(set="waves", eps=eps) if r["courant"] in (0.65, 1.3)]
        low = [1 - np.interp(3e3, r["z"], r["flux"]) / r["drag"] for r in near]
        v[f"fade_{name}"] = span(low)
    v["levels"] = span([r["drag"] for r in pick(set="levels")])
    leak = [r["numerics"] * 100 for r in pick(set="waves")]
    v["leak_lost"], v["leak_made"] = f"{-min(leak):.0f}", f"{max(leak):.0f}"
    v["leak_wide"] = f"{max(abs(r['numerics']) for r in pick(set='wide')) * 100:.0f}"
    v["broad"] = span([r["drag"] for r in pick(set="broad")])
    off = [abs(r["drag"] / r["theory"] - 1) for r in pick(set="waves", eps=0.2)]
    v["theory_off"] = f"{max(off) * 100:.0f}"
    v["steep_off"] = f"{max(r['drag'] / r['long'] - 1 for r in pick(set='steep')) * 100:.0f}"
    return v


def global_runs(z: dict) -> dict:
    """The numbers of the global runs, over their start dates."""
    days = {}
    for d in z["dates"]:
        day = dt.datetime.strptime(d, "%Y%m%d")
        days.setdefault(f"{day:%B}", []).append(str(day.day))
    months = [f"{' and '.join(filter(None, (', '.join(d[:-1]), d[-1])))} {month}" for month, d in days.items()]
    v = {"n_starts": ("nine", "ten", "eleven", "twelve")[len(z["dates"]) - 9], "starts": f"{'; '.join(months)} 2026"}
    each = [x for run in ("equal", "offset") for x in z["terms"]["mountain"][run]]
    v["z_mtn_each"] = f"{signed(min(each), 0)} to {signed(max(each), 0)}"
    terms = {
        k: z["terms"][name]["difference"] for k, name in (("mtn", "mountain"), ("fric", "friction"), ("core", "core"))
    }
    for k, d in terms.items():
        v[f"z_{k}"], v[f"z_{k}_ci"] = signed(d["mean"], 2), f"{signed(d['lo'], 2)} to {signed(d['hi'], 2)}"
    for k, part in z["parts"].items():
        d = part["last_day"]
        v[f"p_{k}"], v[f"p_{k}_ci"] = signed(d["mean"]), f"{signed(d['lo'])} to {signed(d['hi'])}"
    behind = z["behind_last_day"]
    v["z_behind"], v["z_behind_ci"] = f"{-behind['mean']:.1f}", f"{-behind['hi']:.1f} to {-behind['lo']:.1f}"
    core = {run: np.mean(z["terms"]["core"][run]) for run in ("equal", "offset")}
    v["z_core_even"], v["z_core_off"] = f"{-core['equal']:.1f}", f"{-core['offset']:.1f}"
    v["z_more"] = f"{(core['offset'] / core['equal'] - 1) * 100:.0f}"
    v["z_fric_even"] = f"{-np.mean(z['terms']['friction']['equal']):.0f}"
    return v


BODY = r"""
<article class="study">
  <p class="crumbs"><a href="/">Home</a> › Studies › @TITLE@</p>
  <h1>@H1@</h1>
  <p class="dek">The atmosphere speeds up and slows down only as the ground pushes on it. This page takes that push apart term by
  term: what each one is, how a weather model computes it, what a model's arithmetic can add, and where budgets go wrong.</p>

  <section class="lede">
  <h2>The short answer</h2>
  <ul>
    <li><b>Three torques, one budget.</b> Friction, pressure on the mountains a grid can see, and a scheme's drag for the hills it cannot
    together explain @explained@% of the day-to-day change in the atmosphere's angular momentum in ERA5.</li>
    <li><b>The mountain torque is a pressure force, not a drag law.</b> Nothing in its formula depends on the wind, and it can speed the air
    up as well as slow it down. But the drag of every mountain wave and blocked flow a grid resolves is inside it.</li>
    <li><b>There is more than one drag.</b> At 30–60°N turbulent orographic form drag, which ERA5 counts as friction, slows the air @form_times@ times as much as
    its whole scheme for blocking and gravity waves.</li>
    <li><b>Models split the mountains at the grid.</b> Over idealized terrain a 25 km grid carries @res25@% of the wave drag
    itself and a 2.5 km grid @res25x@%. So a model's parameterized gravity-wave drag is never all of it: the rest is in the mountain torque.</li>
    <li><b>Numerics can make a drag that looks real.</b> Weighting each time step 0.6 to 0.4 toward its end, a common way to keep
    long steps smooth, shifted the pressure over short hills and gave them a drag they should not have.</li>
    <li><b>The budget still closed.</b> The false drag is a real pressure difference in the model, so it is counted as mountain torque. A closed
    budget shows that a model agrees with itself, not that its torques are right.</li>
    <li><b>On a coarse global grid some momentum simply went missing.</b> In a simple global model the same weighting barely changed the pattern of the mountain
    torque, yet the scheme itself lost more momentum from all @n_starts@ starting dates.</li>
  </ul>
  </section>

  <h2>The law</h2>
  <p>Angular momentum about the Earth's axis is mass times eastward speed times distance from the axis. The atmosphere's total, $M$,
  has two parts:</p>
  $$M=\underbrace{\int u\,a\cos\varphi\;dm}_{\text{wind}}+\underbrace{\int \Omega\,a^2\cos^2\!\varphi\;dm}_{\text{mass}}$$
  <p>The first is the wind relative to the ground. The second is the air's share of the Earth's own spin, and it changes
  when air moves toward or away from the equator. Nothing inside the atmosphere can change the sum. Storms, jets and the
  Hadley cell only pass momentum around, so the total answers to the ground alone:</p>
  $$\frac{dM}{dt}=T_{\text{friction}}+\underbrace{T_{\text{mountain}}+T_{\text{parameterized}}}_{\text{pressure on terrain}}$$
  <p>Nature has two torques, friction and pressure. A model has three, because its grid cuts the second in two: the mountains it sees, whose
  torque, the drag of their gravity waves and blocked air included, it works out from its own pressure, and the smaller hills, whose drag a scheme has to estimate.</p>
  <p>Torques are counted here in Hadley (1 Hadley = 10<sup>18</sup> N m), positive when they speed the air up toward the east.
  What the air gains the solid Earth loses: one Hadley held for a day lengthens the day by 1.4 millionths of a second.</p>
  <figure id="cartoon-torques">@cartoon@
  <figcaption>A model's three torques, each drawn slowing a westerly wind. The first can also push the other way.</figcaption></figure>
@fig_winter@

  <h2>The terms, one at a time</h2>
  <h3>Friction</h3>
  <p>Turbulence carries slow air up from the surface and fast air down. The stress grows with the wind near the ground and opposes it, so
  this is a drag in the plain sense: at 30–60°N its correlation with the belt's wind on the same day is @r_fric@.
  Easterly trade winds are slowed too, which <i>adds</i> westerly momentum.</p>
  <p><b>Part of it is mountains.</b> Terrain under 5 km across stirs up turbulence and slows the lowest few hundred metres of air. This turbulent orographic form
  drag has a scheme of its own (Beljaars et al., 2004) and is neither wave drag nor blocking. ERA5 adds it to its
  <a href="https://codes.ecmwf.int/grib/param-db/180">turbulent stress</a> without saying how much it is. At 30–60°N it comes to @form_share@% of the "friction"
  (<a href="#parts">below</a>).</p>

  <h3>Mountain torque</h3>
  <p>Where pressure is higher on one side of a range than on the other, the air pushes the range, and the range pushes back:</p>
  $$T_{\text{mountain}}=-a^2\!\iint p_s\,\frac{\partial h}{\partial\lambda}\cos\varphi\;d\lambda\,d\varphi$$
  <p>Here $p_s$ is surface pressure and $h$ the height of the ground. The wind does not appear. A high parked east of the Rockies speeds the air up
  whatever the wind over the peaks is doing. At 30–60°N the torque's correlation with the belt's wind is @r_mtn@, and it adds westerly
  momentum on @days_mtn@% of days, where friction does on fewer than 1%. It is also the busiest term, with a day-to-day spread of @sd_mtn@ Hadley
  against @sd_fric@ for friction and @sd_gwd@ for the parameterized drag.</p>
  <p>It is not just mass being moved around. Moving air changes how $M$ is divided, but this torque changes $M$ itself.</p>

  <h3>Parameterized drag: waves and blocking</h3>
  <p>Hills smaller than the grid launch waves that carry momentum up until they break, and they block air near the ground.
  A model cannot see them, so a scheme estimates their pull from the wind, the stability and the roughness of the terrain (Lott and
  Miller, 1997). It depends on the wind and mostly opposes it (@r_gwd@ at 30–60°N). In ERA5 it covers hills from
  <a href="https://codes.ecmwf.int/grib/param-db/195">5 km up to the grid</a>.</p>
  <p><b>This is not all of the gravity-wave drag.</b> The hills a grid does see launch waves too, and the drag of those is in the mountain
  torque. The parameterized value is what one grid leaves over. A finer model has less of it, which does not mean less wave drag. It also counts blocked air,
  which is not wave drag at all.</p>
@fig_drag@

  <h3>Where the air gains and where it loses</h3>
  <div class='tw'><table class='res'><thead><tr><th></th><th>Mountain</th><th>Friction</th><th>Parameterized</th><th>Sum</th></tr></thead>
  <tbody>@belts@</tbody></table></div>
  <p class="tcap">Mean torques in Hadley, ERA5 1991–2020, four times a day.</p>
  <p>The trade winds pick up westerly momentum from the tropical surface. The Hadley cell and the storm tracks carry it poleward, and the midlatitude
  westerlies give it back. Those transports are large, but they cancel over the globe, which is why the global budget is the
  cleanest test and a regional one the hardest (Egger et al., 2007, review both).</p>

  <h2>What a torque does to the air</h2>
  <p>A torque does not go into the wind alone. The Earth's rotation turns part of the push into a drift of air
  toward or away from the equator, which is the mass term. In ERA5, one unit of mountain torque changes the wind term by @wind_mtn@ and the mass
  term by @mass_mtn@.</p>
@fig_split@
  <p>The mountain torque counts at full value: @b_mtn@ (@ci_mtn@). Friction comes in at @b_fric@ (@ci_fric@) and the parameterized drag at
  @b_gwd@ (@ci_gwd@). Either ERA5's drag scheme is too weak or something else rises and falls with it, as the resolved drag of short hills
  <a href="#short">does</a>; this test cannot say which.</p>

  <h2 id="resolved">Where the resolved drag went</h2>
  <p>The equation has no term for the drag of mountains a model resolves, and it does not need one. The air touches the ground in two
  ways only, by pressure and by friction. Take the layer of air between a mountain and some level above it, per unit width:</p>
  $$\frac{d}{dt}\int\!\rho u\,dA=-\underbrace{\oint p_s\frac{\partial h}{\partial x}\,dx}_{\text{mountain}}-\underbrace{F_{\text{top}}}_{\text{waves leaving}}-\underbrace{\oint\tau\,dx}_{\text{friction}}$$
  <p>In a steady flow without friction the layer does not change, so the waves hand the whole loss upward, to wherever they break (Eliassen and Palm,
  1961). The mountain's pressure drag and the wave's momentum flux are one quantity measured at two heights. Adding them
  counts it twice.</p>
  <p>"Resolved drag" is used for both. For the surface, it means pressure times slope, the same product as the mountain torque (van Niekerk et al., 2016;
  Zadra, 2022). Aloft, it means the force where resolved waves break. That force moves momentum from one layer to another
  and never enters the global sum. The mountain torque is the larger idea: it holds the wave drag and the blocked air, and also the highs
  and lows drifting past, which are no drag at all.</p>

  <h2>How a model splits the mountains</h2>
  <p>As a grid is refined, hills move from the drag scheme to the mountain torque. If both are right, their sum stays put.</p>
@fig_grid@
  <p>In practice it does not. In one model the drag scheme gave up a lot between 130 and 25 km grids, and the resolved torque at 20–50°N
  hardly grew to replace it (van Niekerk et al., 2016). In most of the eleven models of the COORDE comparison the two parts together
  came to too little wave drag at coarse resolution, by up to half (van Niekerk et al., 2020). Two details matter:</p>
  <ul>
    <li><b>The terrain is smoothed first.</b> A model's hills stop well short of its grid. Until 2019 the Canadian GEM model's filter
    weakened terrain up to 20 grid lengths across; it now cuts off at 3 in the global model and 5 in the regional ones (McTaggart-Cowan et
    al., 2019; Zadra, 2022). The drag scheme has to start where the filter stops, not at the grid length.</li>
    <li><b>Too little smoothing also hurts.</b> Hills near the grid length are seen but badly handled. In GEM they warmed valleys that should have stayed cold,
    and the errors went away with terrain cut at 7 to 8 grid lengths (Zadra, 2022).</li>
  </ul>

  <h3 id="short">The resolved part in ERA5</h3>
  <p>ERA5's own pressure shows the resolved part at work. The mountain torque can be split exactly by the east–west wavelength of the terrain it acts on. The
  part from terrain under 500 km swings by @short_sd@ Hadley from day to day, about as much as the whole drag scheme (@scheme_sd@), and the two move together
  (correlation @short_r@). Added up they swing by @both_sd@. The parameterized value alone shows little more than half of that.</p>
@fig_short@
  <p>At 30–60°N this short part opposes the belt's wind as much as the scheme does (@short_wind@ and @scheme_wind@). The whole mountain torque hardly
  does (@all_wind@), because the long waves, highs and lows beside the great ranges, drown it out.</p>
  <p>Only a small part of it goes up as waves, as the next section shows. No average is given, because the terrain leaves its own imprint
  on surface pressure, and two ways of removing it give @short_low@ and @short_high@ Hadley.</p>

  <h2 id="parts">The drag, part by part</h2>
  <p>Models slow the air in five ways, and only two of them are gravity waves:</p>
  <ul>
    <li><b>Surface roughness.</b> Turbulence over grass, trees, buildings and sea waves. It acts on the lowest air and is part of the turbulent stress.</li>
    <li><b>Turbulent orographic form drag</b> (TOFD). Turbulence over terrain under about 5 km across, spread over the lowest few hundred metres. It is a mountain
    drag, but ERA5 and the IFS add it to the turbulent stress, so budgets file it under friction. Not every model has such a scheme: Canada's GDPS
    raises the roughness length of the ground instead (van Niekerk et al., 2020), so there it is part of the roughness.</li>
    <li><b>Blocking.</b> Air too slow or too stable to climb a hill goes round it and drags on its sides. Under the grid it belongs to the drag scheme; over hills the
    grid sees it is in the mountain torque.</li>
    <li><b>Mountain gravity waves.</b> Air that does climb launches waves, which slow the wind where they break. They are divided at the grid in the same way.</li>
    <li><b>Other gravity waves,</b> from storms and fronts. The IFS launches them near 450 hPa, equally in all directions (ECMWF, 2016). They move momentum from one
    layer to another, so they shape the stratosphere but put no torque on the atmosphere as a whole.</li>
  </ul>
  <p>ERA5 archives one number for the first two, one for the parts of the next two its grid cannot see, and none for the waves it resolves. Its winds and the terrain
  its schemes use are enough to take them apart:</p>
  <div class='tw'><table class='res'><thead><tr><th>What slows the air</th><th>Hills</th><th>30–60°N</th><th>30–60°S</th><th>Globe</th></tr></thead>
  <tbody>@parts@</tbody></table></div>
  <p class="tcap">Mean torques in Hadley, ERA5 1991–2020, @parts_days@ days. The first two rows add up to friction, the next two to the parameterized drag. The last is already inside the mountain torque.</p>
@fig_parts@
  <ul>
    <li><b>Turbulent orographic form drag is the largest mountain drag here.</b> It takes @form_n@ Hadley from the air at 30–60°N, @form_times@ times as much as the
    whole drag scheme. It depends on the wind alone and not on stability. The
    <a href="/aam.html#drag">newest IFS forecast</a> is split the same way twice a day.</li>
    <li><b>Over the globe it is about as large as all the friction</b> (@form_g@ against @fric_g@). Roughness slows the westerlies and the easterly
    trades alike, and the two nearly cancel: its global mean cannot be told from zero (@ci_rough_g@).</li>
    <li><b>The drag scheme is mostly blocking.</b> Waves make up about @wave_share@% of it at 30–60°N (@ci_wave_share@%), by a fit. The two halves cannot be separated inside the
    model itself (Sandu et al., 2016), so this is an estimate.</li>
    <li><b>The resolved waves are a small term.</b> They carry between @waves_low@ and @waves_high@ Hadley up past 500 hPa at 30–60°N. The low figure counts only what
    stands still for a day and exceeds the flux away from mountains; the high one counts every wave under 1,000 km near mountains.</li>
    <li><b>ERA5 misses part of them.</b> By the high count the IFS, on its 9 km grid, carries @ifs_waves@ times as much at 30–60°N (@ci_ifs_waves@; day 2 of
    @ifs_dates@ forecasts, October to December 2026) and the Canadian GDPS, on 15 km, @gdps_waves@ times (@ci_gdps_waves@; @gdps_dates@ of them). In the
    stratosphere over the southern Andes in August 2019, a 1.4 km model carried at least 2 to 2.5 times as much
    (Gupta et al., 2024).</li>
  </ul>
  <p>Little of the mountain torque over short hills goes up as waves. At 30–60°N it swings by @short_swing@ Hadley from day to day, and the waves near
  mountains by @aloft_swing@ at 500 hPa. The rest acts lower down: blocked air, waves that break below that level, and small pressure systems, which this
  method cannot tell apart. The waves aloft do follow the wave half of the scheme (correlation @aloft_wave@) better than its blocking
  (@aloft_blocked@).</p>
@fig_latitude@

  <h2 id="numerics">What a model's arithmetic adds</h2>
  <p>A model has one term that nature does not, $T_{\text{num}}$: the momentum its arithmetic gains or loses. Some of that shows up as a
  budget that does not close. Some of it hides inside the mountain torque.</p>

  <h3>Why 0.6 and 0.4</h3>
  <p>GEM, the IFS and many other models follow each parcel of air back along its path and average the forces at the two ends
  of the step:</p>
  $$\frac{\psi-\psi_{\text{dep}}}{\Delta t}=\tfrac{1+\varepsilon}{2}\,G+\tfrac{1-\varepsilon}{2}\,G_{\text{dep}}$$
  <p>Equal weights ($\varepsilon=0$) are the most accurate. But with long steps they resonate with mountains and fill the flow with noise (Rivest et al.,
  1994). Leaning toward the new time cures it. A published GEM configuration uses $\varepsilon=0.2$, or 0.6 to 0.4 (Husain
  et al., 2019). The IFS documentation (ECMWF, 2026) describes a different cure: the terrain is taken out of what is carried along the path and averaged on
  the grid (Ritchie and Tanguay, 1996).</p>
  <p>The lean has a price. A mountain wave stands still over the ground, but the air blowing through it feels it rise and fall, $kU$ radians a
  second for a hill of wavenumber $k$. Uneven weights damp anything that oscillates along the path, at a rate of about
  $\tfrac12\varepsilon\,(kU)^2\Delta t$. The scheme cannot tell a wave standing over a mountain from noise.</p>

  <h3>A drag that shows up in the pressure</h3>
  <p>Hills too short to launch waves should exert no net drag. Pressure dips over the crest, evenly on both sides, and the pushes cancel. Damping
  drags the pattern downwind. Pressure ends up higher on the upwind slope and lower in the lee, as in a real mountain wave.</p>
@fig_pressure@
  <p>This was run in a two-dimensional model written for the purpose, with levels that follow the terrain. The false drag grows with how far the air moves in
  a step compared with the hill: @false_small@% of a real wave's drag at a twelfth of the hill's length, @false_mid@% at a sixth
  and @false_big@% at a third. With equal weights it was never above @false_even@%. The IFS-style terrain treatment does not remove it; what makes the
  drag is the uneven weighting.</p>
@fig_false@
  <ul>
    <li><b>It looks like weather.</b> For 300 m of relief in a 10 m/s wind the difference between the slopes is about 0.1 hPa. It grows with wind and height,
    to about 1 hPa for 1,000 m of relief at 30 m/s.</li>
    <li><b>The budget does not notice.</b> It closed to within @short_gap@% of a wave drag in every short-hill run, because the force is real as far as the model is concerned.</li>
    <li><b>Interpolation does a little of the same.</b> Finding the wind at the point a parcel came from smooths the pattern too. With 8 grid points to a hill
    instead of 16, even equal weights left @false_coarse@%.</li>
    <li><b>Smoother levels do not help.</b> Letting the terrain-following levels flatten faster with height, as newer coordinates do (Husain et
    al., 2020), left it at @levels@%. The damping acts along the air's path, whatever shape the levels have.</li>
    <li><b>Which hills?</b> Waves need a hill longer than $2\pi U/N$, about 6 km in a 10 m/s wind and 19 km at 30 m/s. Shorter hills are
    resolved only by kilometre-scale models. Hills broad enough for the Earth's rotation to matter, near 1,000 km, also have no wave
    drag; there the false part was @broad@% with a one-hour step and is about 1% or less, by theory, with a 15-minute one.</li>
  </ul>

  <h3>The wind it takes</h3>
  <p>No wave carries this loss away, so the lowest air pays for it. Over 200 m of relief the runs start from a steady flow that without friction should
  last forever. With equal weights it does. With 0.6/0.4 the wind below 500 m is @slowed@% slower in under three hours.</p>

  <h3>Waves that fade on the way up</h3>
  <p>Longer hills do launch waves, and their surface drag comes out nearly right. The trouble is aloft. A steady wave should deliver its
  momentum unchanged until it breaks. With uneven weights it fades with height, by a factor of $e$ every</p>
  $$H=\frac{1}{\varepsilon\,N\,k\,\Delta t}$$
  <p>whatever the wind speed. In the runs, 0.6/0.4 weights left @fade_off@% of the momentum in the lowest 3 km, where equal weights
  left @fade_even@%.</p>
@fig_wave_film@
@fig_fade@
  <p>The global total does not change, but the drag lands too low: too much on the low-level wind and too little on the jet and the stratosphere. By linear
  theory a 25 km grid with 0.6/0.4 weights loses @lost25@% of its resolved wave drag before 10 km, and a 2.5 km grid @lost25x@% (Figure 4). Finer models take shorter steps, so the
  error does not vanish. It moves to the hills that have just been resolved.</p>

  <h3>Momentum lost outright</h3>
  <p>Interpolating to the point a parcel came from does not conserve momentum. This part does show up as a gap. Over hills two
  grid lengths in half-width the runs lost up to @leak_lost@% of the drag or gained up to @leak_made@%; at four grid lengths the error
  was @leak_wide@% or less. Dynamical cores differ widely. In one climate model the false sink acted at nearly every latitude until it
  was corrected (Toniazzo et al., 2020). In another comparison one core's false torques were as large as the physical ones and
  another's a thousand times smaller (<a href="https://ui.adsabs.harvard.edu/abs/2013AGUFM.A33B0213L">Lauritzen et al., 2013</a>).</p>

  <h3 id="globe">A simple global model on the real Earth</h3>
  <p>The hills above are two-dimensional and small. To see what the weights do to a whole atmosphere, the same time stepping was put in a
  global model written for this study. Its physics is idealized. Its mountains and its starting weather are real.</p>
  <ul>
    <li><b>What it solves.</b> The dry, hydrostatic equations on the rotating globe, on a @globe_dx@ km grid with 30 levels that follow the terrain.</li>
    <li><b>How it steps.</b> Semi-implicit and semi-Lagrangian, 20 minutes at a time, with cubic interpolation and nothing added to conserve momentum.</li>
    <li><b>What it includes.</b> The Earth's terrain, friction in the lowest 30% of the air, light ∇⁴ diffusion, and a damping layer at the top.</li>
    <li><b>What it leaves out.</b> Moisture, heating and any parameterized mountain drag. Its only torques are friction and the mountain torque it resolves.</li>
  </ul>
  <p><b>The experiment.</b> Each run starts from an IFS analysis and shares its first six hours with its twin. Then one continues with equal weights and the other with
  0.6/0.4, for five days. Nothing else differs. This was done from @n_starts@ dates: @starts@. The first day is a fair forecast: from
  25 November, 500 hPa heights end @day_one@ m off, where assuming no change is off by @no_change@ m.</p>
@fig_globe@
  <h4>Nearly the same mountain torque, less momentum</h4>
  <p>Latitude by latitude the two runs feel nearly the same mountain torque. Averaged over the globe and the five days it differs by @z_mtn@ Hadley
  (95% interval @z_mtn_ci@), where the torque itself ran from @z_mtn_each@ between dates. Friction differs by @z_fric@ (@z_fric_ci@).</p>
@fig_zonal@
  <p>The momentum does not stay the same. Averaged over the last day and the @n_starts@ dates, the 0.6/0.4 runs hold @z_behind@ Hadley-days less than their twins
  (@z_behind_ci@). Nine fell behind; the one from 19 December ended ahead. By latitude, the losses near 28 to 40°N and 52°S and the gain within 12° of the equator are
  significant.</p>
@fig_missing@
  <p><b>The part every date agrees on is lost in the arithmetic.</b> It makes up @p_core@ Hadley-days of the gap (@p_core_ci@), a loss that no torque
  accounts for. The scheme removes @z_core_off@ Hadley with 0.6/0.4 weights and @z_core_even@ with equal weights. So most of the leak is there whatever the
  weights, because a semi-Lagrangian scheme like this one does not conserve momentum, and leaning them adds about @z_more@%.</p>
  <p><b>The mountain torque may add to it, but these runs cannot settle it.</b> A small difference in torque adds up over five days, to @p_mountain@ Hadley-days on average. It
  varies widely from date to date and could be zero (@p_mountain_ci@); on two dates it had the opposite sign. Friction gives back @p_friction@ (@p_friction_ci@).</p>
  <p>Over the short hills the false drag sat inside the mountain torque and the budget closed. A @globe_dx@ km grid holds none of
  those hills, and here part of the loss shows up as a budget that does not close.</p>
  <p><b>What it cannot show.</b> Without heating the winds run down, and friction takes @z_fric_even@ Hadley. Only the difference between twins has a meaning. It shows
  what this kind of time stepping can do, not how large the error is in GEM, the IFS or any other forecast model.</p>

  <h3>Horizontal diffusion</h3>
  <p>Models smooth the wind sideways to keep noise from piling up at the grid scale. That takes momentum in two ways.</p>
  <p><b>Over hills it works like uneven weights.</b> It damps the air's swing as it crosses a hill, so the pressure leans and the loss is
  again booked as mountain torque. The type matters. With 8 grid points to a hill, ∇² diffusion added @del2_hill@% of a wave drag and ∇⁴ only
  @del4_hill@%, though both damp the smallest wave equally fast. The 0.6/0.4 weights added @off_hill@%.</p>
@fig_smooth@
  <p><b>It also pushes on the air directly.</b> Smoothing the wind is not the same as exchanging angular momentum, and leaves a false torque
  unless the stress is built symmetrically (Becker, 2001). On ERA5's winds, ∇⁴ diffusion at the strength the IFS documentation gives for
  this kind of grid comes to @del4_torque@ Hadley on average, and ∇² to @del2_torque@. Next to a gap of @gap@ Hadley that is small. Nearly
  all of the ∇⁴ part comes from smoothing along levels that follow the terrain: over flat ground it vanishes.</p>

  <h3>Other diffusion and the model top</h3>
  <ul>
    <li><b>Vertical diffusion</b> is safe when written as a flux. It moves momentum between layers, and whatever reaches the ground is counted as friction.</li>
    <li><b>Too much of any diffusion</b> weakens the eddies that feed the westerlies. The budget can close around the wrong circulation.</li>
    <li><b>The top.</b> A sponge that pulls the mean wind toward zero is a torque with nothing pushing back, and so is wave drag allowed to leave through the lid
    (Shaw and Shepherd, 2007).</li>
  </ul>

  <h2 id="reanalysis">A reanalysis is not a closed system</h2>
  <p>ERA5's torques follow the daily changes closely, with a spread of @gap_sd@ Hadley in what is left. On average they fall short. Over 1991–2020 they sum to
  @gap@ Hadley, enough to drain all of the atmosphere's westerly momentum in about five months, yet the air kept its speed. The observations supply the rest. Every
  12 hours the analysis nudges the model back toward what was measured, and in ERA5 those corrections added
  <a href="/torque-enso.html">about 8 Hadley</a> in 2025–26. So the model behind ERA5 slows the air too much, and the mean gap measures that along with
  missing drag, sampling and numerics. It is not a measure of any one of them.</p>

  <h2>Pitfalls</h2>
  <ul>
    <li><b>Closing the budget and stopping there.</b> A false pressure drag closes it perfectly.</li>
    <li><b>Taking the parameterized value for all the gravity-wave drag.</b> The resolved waves are in the mountain torque. Compare two models, or a model and a
    reanalysis, on the sum of the two and never on one of them.</li>
    <li><b>Taking "friction" for surface roughness.</b> In ERA5 and the IFS it includes turbulent orographic form drag; in the GDPS that drag is inside the
    roughness. Compare two models on all their friction together.</li>
    <li><b>Reading the gap as missing gravity-wave drag.</b> It also holds the numerics, the analysis corrections and the sampling.</li>
    <li><b>Counting the resolved drag twice.</b> Surface torques, or wave fluxes aloft, but not both.</li>
    <li><b>Using another model's terrain.</b> Surface pressure belongs to the hills it was computed on. Putting the IFS's pressure on ERA5's terrain
    shifted its <a href="/guides/aam.html#terrain">mean mountain torque by 7 Hadley</a>.</li>
    <li><b>Coarsening the fields first.</b> ERA5's mean mountain torque is @mean_mtn@ Hadley at 0.25°, @mtn1@ at 1° and @mtn25@ at 2.5°. Day-to-day
    changes survive (correlation @coarse_r@ at 1°), so trust the anomalies and not the mean.</li>
    <li><b>Sampling once or twice a day.</b> The daily pressure tide pushes on mountains too. ERA5's mean at 00, 06, 12 and 18 UTC is @hours@ Hadley.</li>
    <li><b>Drawing a box.</b> Pressure times slope and height times pressure gradient agree only around a full latitude circle. Cut out one range and they
    differ by what happens at its edges, and momentum also flows through the sides.</li>
    <li><b>Missing output.</b> Many archives omit the parameterized drag, and their gap has it built in. Another model's value fills it only if the grids match.</li>
    <li><b>Mass that drifts.</b> The mass term is large, so a small leak of air looks like a torque. AI models
    <a href="/aifs-aam-budget.html">do not conserve mass</a>, and publish no torques to check.</li>
    <li><b>Nudged runs.</b> Pulling a model toward an analysis changes its momentum without a torque, and has to be counted. Canada's GDPS has been
    pulled toward an AI model since <a href="https://eccc-msc.github.io/open-data/en/msc-data/nwp_gdps/changelog_gdps/">26 May 2026</a>, so how
    well its winds or its mountain torque hold up is not a test of its drag.</li>
    <li><b>Starting the clock on day 1.</b> Some models change at once. Between 30°S and 10°N the GFS loses 3.2 ± 0.5 Hadley (95%) of mountain torque against ERA5
    from its analysis to the mean of day 1 (39 runs, November and December 2026), and a <a href="/aam.html#drag/record">drift counted from day 1</a>
    misses that.</li>
  </ul>
  <p><b>How to catch the false drag.</b> Run the same case with $\varepsilon=0.2$ and 0, or with half the time step, and compare the surface pressure
  across the ranges. A real pressure difference stays; a numerical one shrinks. Then compare the wave flux at 3 and 10 km, which the surface
  budget cannot see.</p>

  <h2>How it was done, and its limits</h2>
  <ul>
    <li><b>ERA5</b> (Hersbach et al., 2020). Daily torques and angular momentum, 1979–2025, at 0.25° and four times a day. Statistics use departures from
    each calendar day's mean, with 95% intervals from 1,000 resamples of 30-day blocks. Torques are averaged to match a centred
    one-day change.</li>
    <li><b>Mountain torque by wavelength.</b> ERA5 surface pressure at 12 UTC every fifth day of 1991–2020 (@short_dates@ dates). Around a latitude circle each
    wavelength of the terrain is pushed only by the same wavelength of the pressure, so the parts add up to the daily torque. The season is taken out first.</li>
    <li><b>Turbulent orographic form drag.</b> Worked out from the scheme's published formula (ECMWF, 2016), ERA5's winds and its map of small-scale terrain. For February 2014 it gives
    @feb_37@ N/m² over land at 37°N, @feb_49@ at 49°N and @feb_51s@ at 51°S, as in the model's own diagnostics (Sandu et al., 2016, their Figure 2).</li>
    <li><b>Blocking and waves under the grid.</b> A reduced version of the scheme gives the shape of each; how strong they are is fitted to ERA5's stress, belt by belt.</li>
    <li><b>Resolved waves.</b> The upward flux $-\overline{u'\omega'}/g$ of east–west wavelengths under 1,000 km, four times a day on @parts_days@ days (every
    29th of 1991–2020). "Near mountains" is within a degree of rough terrain. ERA5 carries waves shorter than about 200 km poorly (Procházková et al., 2025, use the same kind of filter in the stratosphere).</li>
    <li><b>Idealized model.</b> Two-dimensional and incompressible, 10 m/s wind, constant stability (0.01 s<sup>−1</sup>), two time levels, cubic interpolation, no moisture or friction. Rotation
    only in the broad-hill runs.</li>
    <li><b>Diffusion torque.</b> Worked out from ERA5 winds at 12 UTC on terrain-following levels: @n_2020@ dates in 2020 with the zonal wind alone, and
    @n_2026@ in July and August 2026 with both components, smoothed as vorticity and divergence too. The ranges are across those means.</li>
    <li><b>Global runs.</b> Spectral (T213, 640 by 320 points), with three iterations a step. Friction slows the air at the ground over a day and ∇⁴ diffusion damps the
    smallest wave in two hours. The first six hours use 0.6/0.4 weights in both twins. Intervals are paired t tests over the @n_starts@ start dates. The momentum the
    scheme removes is its change over the dynamical step less the mountain torque.</li>
    <li><b>Checks.</b> With 0.6/0.4 weights its drag matches linear theory within @theory_off@% over 10 m wave-making hills. Over 400 and 600 m hills it is up to @steep_off@% above
    an exact solution (Long, 1953). It also has an error that grows with height at first: a 100 m hill reads 3% high and a 100 m hollow 3% low. The false drag and the fading are several times
    larger than that.</li>
    <li><b>Terrain mix (Figure 4).</b> Linear theory for hills with equal drag in every doubling of size, cut at four grid lengths,
    with a time step of 30 seconds per kilometre of grid.</li>
    <li><b>Not tested.</b> The hill runs have no shear, changing winds, moisture or third dimension, the global runs have no moisture, and
    operational models tune their weights, filters and steps. The runs show what this kind of scheme can do, not how large the error is in any forecast.</li>
  </ul>
  <p class="credits">Code: <a href="@CODE@/aambudget/slice_model.py">the slice model</a>, <a href="@CODE@/aambudget/numerics.py">the theory</a>,
  <a href="@CODE@/aambudget/numerics_runs.py">the runs</a>, <a href="@CODE@/aambudget/globe_model.py">the global model</a>, <a href="@CODE@/aambudget/momentum_anim.py">the animations</a>, <a href="@CODE@/aambudget/diffusion_torque.py">the diffusion torque</a>, <a href="@CODE@/aambudget/momentum_terms.py">the ERA5 statistics</a>, <a href="@CODE@/aambudget/resolved_drag.py">the torque by wavelength</a>, <a href="@CODE@/aambudget/drag_parts.py">the drag part by part</a>, <a href="@CODE@/aambudget/resolved_models.py">the forecast models' waves</a>. Daily budgets and forecasts:
  <a href="/aam.html">angular momentum page</a>. Contains modified Copernicus Climate Change Service information (2026); neither the European Commission nor ECMWF is
  responsible for any use of it. Forecasts: ECMWF open data (CC BY 4.0) and Environment and Climate Change Canada's MSC Datamart.</p>

  <h2>References</h2>
  <ol class="refs">
@refs@
  </ol>
  <p class="byline">Written by Claude, Anthropic's AI model, at the direction of <a href="/about.html">Shawn Corvec</a>, meteorologist. Published 30 December 2026; last revised 31 December, to keep the parameterized drag apart from the drag the grid resolves.</p>
  <p class="ai-note"><b>Made with Claude Code.</b> This study is a just-for-fun project: researched, coded and written entirely by Claude, Anthropic's AI model, working in Claude Code, to show what today's AI models can do with open meteorological data. It has not been peer reviewed.</p>
</article>
"""

REFS = (
    ("Becker, E., 2001: Symmetric stress tensor formulation of horizontal momentum diffusion in global models of atmospheric circulation. <i>J. Atmos. Sci.</i>, 58, 269–282.", "10.1175/1520-0469(2001)058<0269:SSTFOH>2.0.CO;2"),
    ("Beljaars, A. C. M., A. R. Brown and N. Wood, 2004: A new parametrization of turbulent orographic form drag. <i>Q. J. R. Meteorol. Soc.</i>, 130, 1327–1347.", "10.1256/qj.03.73"),
    ("ECMWF, 2016: <i>IFS Documentation Cy41r2, Part IV: Physical processes</i>.", "10.21957/tr5rv27xu"),
    ("ECMWF, 2026: <i>IFS Documentation Cy50r1, Part III: Dynamics and numerical procedures</i>.", ""),
    ("Egger, J., K. Weickmann and K.-P. Hoinka, 2007: Angular momentum in the global atmospheric circulation. <i>Rev. Geophys.</i>, 45, RG4007.", "10.1029/2006RG000213"),
    ("Eliassen, A., and E. Palm, 1961: On the transfer of energy in stationary mountain waves. <i>Geofys. Publ.</i>, 22(3), 1–23.", ""),
    ("Gupta, A., and co-authors, 2024: Estimates of Southern Hemispheric gravity wave momentum fluxes across observations, reanalyses, and kilometer-scale numerical weather prediction model. <i>J. Atmos. Sci.</i>, 81, 583–604.", "10.1175/JAS-D-23-0095.1"),
    ("Hersbach, H., and co-authors, 2020: The ERA5 global reanalysis. <i>Q. J. R. Meteorol. Soc.</i>, 146, 1999–2049.", "10.1002/qj.3803"),
    ("Husain, S. Z., C. Girard, A. Qaddouri and A. Plante, 2019: A new dynamical core of the Global Environmental Multiscale (GEM) model with a height-based terrain-following vertical coordinate. <i>Mon. Wea. Rev.</i>, 147, 2555–2578.", "10.1175/MWR-D-18-0438.1"),
    ("Husain, S. Z., and co-authors, 2020: On the progressive attenuation of finescale orography contributions to the vertical coordinate surfaces within a terrain-following coordinate system. <i>Mon. Wea. Rev.</i>, 148, 4143–4158.", "10.1175/MWR-D-20-0085.1"),
    ("Long, R. R., 1953: Some aspects of the flow of stratified fluids: I. A theoretical investigation. <i>Tellus</i>, 5, 42–58.", "10.1111/j.2153-3490.1953.tb01035.x"),
    ("Lott, F., and M. J. Miller, 1997: A new subgrid-scale orographic drag parametrization: Its formulation and testing. <i>Q. J. R. Meteorol. Soc.</i>, 123, 101–127.", "10.1002/qj.49712353704"),
    ("McTaggart-Cowan, R., and co-authors, 2019: Modernization of atmospheric physics parameterization in Canadian NWP. <i>J. Adv. Model. Earth Syst.</i>, 11, 3593–3635.", "10.1029/2019MS001781"),
    ("Procházková, Z., R. Zajíček and P. Šácha, 2025: Climatology, long-term variability and trend of resolved gravity wave drag in the stratosphere revealed by ERA5. <i>Weather Clim. Dynam.</i>, 6, 927–947.", "10.5194/wcd-6-927-2025"),
    ("Ritchie, H., and M. Tanguay, 1996: A comparison of spatially averaged Eulerian and semi-Lagrangian treatments of mountains. <i>Mon. Wea. Rev.</i>, 124, 167–181.", "10.1175/1520-0493(1996)124<0167:ACOSAE>2.0.CO;2"),
    ("Rivest, C., A. Staniforth and A. Robert, 1994: Spurious resonant response of semi-Lagrangian discretizations to orographic forcing: Diagnosis and solution. <i>Mon. Wea. Rev.</i>, 122, 366–376.", "10.1175/1520-0493(1994)122<0366:SRROSL>2.0.CO;2"),
    ("Sandu, I., and co-authors, 2016: Impacts of parameterized orographic drag on the Northern Hemisphere winter circulation. <i>J. Adv. Model. Earth Syst.</i>, 8, 196–211.", "10.1002/2015MS000564"),
    ("Shaw, T. A., and T. G. Shepherd, 2007: Angular momentum conservation and gravity wave drag parameterization: Implications for climate models. <i>J. Atmos. Sci.</i>, 64, 190–203.", "10.1175/JAS3823.1"),
    ("Toniazzo, T., and co-authors, 2020: Enforcing conservation of axial angular momentum in the atmospheric general circulation model CAM6. <i>Geosci. Model Dev.</i>, 13, 685–705.", "10.5194/gmd-13-685-2020"),
    ("van Niekerk, A., T. G. Shepherd, S. B. Vosper and S. Webster, 2016: Sensitivity of resolved and parametrized surface drag to changes in resolution and parametrization. <i>Q. J. R. Meteorol. Soc.</i>, 142, 2300–2313.", "10.1002/qj.2821"),
    ("van Niekerk, A., and co-authors, 2020: COnstraining ORographic Drag Effects (COORDE): A model comparison of resolved and parametrized orographic drag. <i>J. Adv. Model. Earth Syst.</i>, 12, e2020MS002160.", "10.1029/2020MS002160"),
    ('Zadra, A., 2022: Challenges representing orographic drag in (Canadian) numerical prediction systems. <i>ECMWF Annual Seminar 2022</i>. <a href="https://events.ecmwf.int/event/300/contributions/3292/attachments/1952/3525/AS2022_Zadra.pdf">Slides</a>.', ""),
)  # fmt: skip


def reference(entry: str, doi: str) -> str:
    if doi:
        shown = doi.replace("<", "&lt;").replace(">", "&gt;")
        entry += f' <a href="https://doi.org/{doi.replace("<", "%3C").replace(">", "%3E")}">doi:{shown}</a>'
    return f"    <li>{entry}</li>"


def figures() -> dict:
    return {
        "fig_winter": figure(
            1,
            "winter",
            "Daily change of global angular momentum, the sum of the three torques, and the mountain torque alone, November 2024 to March 2025",
            "The global budget in ERA5, day by day through one winter. The three torques follow the observed change (correlation "
            "@winter_r@) but run below it, a gap taken up <a href='#reanalysis'>under reanalysis</a>.",
        ),
        "fig_drag": figure(
            2,
            "drag_or_not",
            "Correlation of each torque with the wind of its own latitude belt, and the share of days on which it adds westerly momentum",
            "Each torque against the wind momentum of its own belt, 1979–2025, with 95% intervals. Friction opposes the wind; the mountain "
            "torque barely depends on it.",
        ),
        "fig_split": figure(
            3,
            "wind_and_mass",
            "Change of the wind and mass terms per unit of each torque",
            "How a unit of each torque is shared between wind and mass. The black bar is the 95% interval of the sum; the dashed line is a torque that "
            "counts at full value.",
        ),
        "fig_grid": figure(
            4,
            "hand_over",
            "Share of the total mountain wave drag resolved at grid spacings from 25 to 2.5 km, and the share that still reaches 10 km",
            "Who carries the wave drag, by grid spacing, for idealized terrain cut at four grid lengths. Markers: how much of the resolved part still reaches "
            "10 km with each time-step weighting (see <a href='#numerics'>below</a>).",
        ),
        "fig_short": figure(
            5,
            "resolved_drag",
            "Correlation of ERA5's mountain torque at 30 to 60 degrees north with its parameterized drag and with the wind, by the wavelength of the terrain",
            "ERA5's mountain torque at 30–60°N, split by the east–west wavelength of the terrain. Over short terrain it follows the drag scheme "
            "and opposes the wind; over long terrain both links are weak. Bars: 95% intervals; the season is taken out.",
        ),
        "fig_parts": figure(
            6,
            "drag_parts",
            "Mean torque on the air of surface roughness, turbulent orographic form drag, blocked air, unresolved waves and resolved waves, 30 to 60 degrees north and south",
            "ERA5's drag on the westerlies by what makes it, 1991–2020. The resolved waves are the high estimate of the table. Lines: 95% intervals.",
        ),
        "fig_latitude": figure(
            7,
            "drag_by_latitude",
            "Mean torque of surface roughness, turbulent orographic form drag, parameterized drag and resolved waves by latitude",
            "The same torques by latitude. Below zero they slow a westerly wind. Roughness turns positive in the tropics, where it slows the easterly trades.",
        ),
        "fig_pressure": figure(
            8,
            "hill_pressure",
            "Surface pressure across a short hill with equal weights and with 0.6 and 0.4 weights",
            "Surface pressure over a hill too short to launch waves, 3 km from trough to trough, with a 50-second step. Run over 20 m of relief and scaled to 300 m.",
        ),
        "fig_false": figure(
            9,
            "false_drag",
            "False drag as a percentage of a true wave drag against the phase turned per time step",
            "The drag of hills that should have none. Lines: theory. Markers: the model. A value of 1 on the axis means the air crosses a sixth of the hill's length in a step.",
        ),
        "fig_wave_film": film(
            10,
            "wave_lost",
            "Animation: mountain waves growing over a ridge for four hours. With equal weights they carry momentum to the top; with 0.6 and 0.4 weights they fade on the way up",
            "Waves growing over a 100 m ridge with a 260-second step. Shading: the momentum they carry upward. The bottom panel is the share of the true drag that "
            "reaches 10 km.",
        ),
        "fig_fade": figure(
            11,
            "wave_fading",
            "Momentum flux of a mountain wave with height for two time steps and both weightings",
            "Momentum carried up by the waves from a ridge two grid lengths (4 km) in half-width. Equal weights also lose some, to interpolation.",
        ),
        "fig_globe": film(
            12,
            "globe",
            "Animation: five days of simulated wind over the Earth, what 0.6 and 0.4 weights changed in it, and the westerly momentum they cost",
            "Five simulated days from 25 November. Middle: wind from the west with 0.6/0.4 weights minus equal weights; brown is less, blue more. Bottom: the atmosphere's westerly "
            "momentum against the equal-weights run. A Hadley-day is a torque of one Hadley for a day. Black outline: ground above 1,500 m.",
        ),
        "fig_zonal": figure(
            13,
            "zonal_torque",
            "Mountain torque by latitude with each weighting, nearly identical, and the change in momentum by latitude that uneven weights cause",
            "Top: five-day mean mountain torque by latitude in the global runs, averaged over the @n_starts@ start dates. Bottom: how much more or less angular "
            "momentum each latitude holds on the last day with 0.6/0.4 weights. Dots: the dates agree (paired t test, false discovery rate 5%).",
        ),
        "fig_missing": figure(
            14,
            "missing_momentum",
            "The momentum missing from the 0.6 and 0.4 runs over five days, split into arithmetic, mountain torque and friction",
            "How far the 0.6/0.4 runs fall behind their twins, and what each part adds. Thin lines: each start date. Thick: their mean. Diffusion's share is too small to show.",
        ),
        "fig_smooth": figure(
            15,
            "smoothing",
            "False drag against the number of grid points per hill for uneven weights, two kinds of horizontal diffusion and interpolation alone",
            "The drag of hills that should have none, by how well the grid resolves them. Lines: theory. Markers: the model. The air crosses 0.65 of a grid length "
            "in a step; the diffusion damps the smallest wave in six steps.",
        ),
    }  # fmt: skip


def main() -> None:
    v = {**figures(), **values(), "cartoon": torques(), "refs": "\n".join(reference(*r) for r in REFS)}
    v |= {"TITLE": TITLE, "H1": H1, "CODE": CODE}
    body = BODY
    for _ in range(2):  # a caption holds numbers of its own
        body = re.sub(r"@(\w+)@", lambda m: v[m.group(1)], body)
    model = (SITE / "aifs-aam-budget.html").read_text()  # the study pages' shared style and picture viewer
    style = model.split("<style>", 1)[1].split("</style>", 1)[0] + "\n  .refs li { overflow-wrap: anywhere; }\n"
    style += "  figure video { display: block; max-width: 100%; height: auto; max-height: 85vh; margin: 0 auto; border: 1px solid var(--rule); }\n"
    viewer = model.split("</main>", 1)[1].split("<!-- sf:start -->", 1)[0].strip()
    card = f"https://scorvec.com{IMG}/hill_pressure.webp"
    ld = {
        "@context": "https://schema.org",
        "@type": "Article",
        "headline": H1,
        "description": DESC,
        "url": URL,
        "image": [card],
        "datePublished": "2026-12-30",
        "author": {"@type": "Person", "name": "Shawn Corvec", "url": "https://scorvec.com/about.html"},
    }
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{TITLE} · Shawn Corvec</title>
<meta name="description" content="{DESC}">
<link rel="canonical" href="{URL}">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<meta name="author" content="Shawn Corvec">
<meta property="og:type" content="article">
<meta property="og:title" content="{H1}">
<meta property="og:description" content="{DESC}">
<meta property="og:url" content="{URL}">
<meta property="og:image" content="{card}">
<meta property="og:site_name" content="Shawn Corvec">
<meta name="twitter:card" content="summary_large_image">
<script type="application/ld+json">
{json.dumps(ld, indent=1, ensure_ascii=False)}
</script>
<link rel="stylesheet" href="/assets/site.css">
<script src="/assets/site.js" defer></script>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body,{{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}],throwOnError:false}});"></script>
<style>{style}</style>
</head>
<body>
<main>
{body.strip()}
</main>
{viewer}
{PLAYER}
</body>
</html>
"""
    (SITE / PAGE).write_text(page)
    apply_chrome.stamp_all(only={PAGE})


if __name__ == "__main__":
    main()
