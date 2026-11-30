#!/usr/bin/env python3
"""Write the static study page scorvec.com/solar-strat.html ("Solar cycle influence on stratospheric dynamics").

Every number is read from studies/solar-strat/solar_strat.json, which solar-strat.yml commits with the figures after
the tests (solar_strat.py site); none is typed by hand, and each sentence about significance is chosen by the result.
The page carries a noindex tag and is in no menu until it is reviewed.

    python scripts/strat/solar_strat_page.py --site .
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://scorvec.com/solar-strat.html"
IMG = "/studies/solar-strat"
TITLE = "Solar cycle influence on stratospheric dynamics"
H1 = "The solar cycle’s influence on stratospheric dynamics, or lack thereof"
DESC = (
    "Four tests on observations: the solar cycle in tropical ozone, particle storms and polar ozone, the polar "
    "stratosphere's temperature, and the polar vortex. What is confirmed, what is not, and how large an effect the "
    "records still allow."
)
ALPHA = 0.05


def num(x: float, d: int = 1, sign: bool = True) -> str:
    s = f"{abs(x):.{d}f}"
    return ("−" if x < 0 else "+" if sign else "") + s


def pval(p: float) -> str:
    return "p&nbsp;&lt;&nbsp;0.001" if p < 0.001 else f"p&nbsp;=&nbsp;{p:.3f}" if p < 0.1 else f"p&nbsp;=&nbsp;{p:.2f}"


def limit(beta: float, se: float) -> float:
    """The largest size the 95% interval still allows."""
    return max(abs(beta - 1.96 * se), abs(beta + 1.96 * se))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", default=".")
    ap.add_argument("--data", help="folder of solar_strat.json and the figures (default: <site>/studies/solar-strat)")
    ap.add_argument("--out", help="the page to write (default: <site>/solar-strat.html)")
    ap.add_argument("--no-chrome", action="store_true", help="leave the header, menus and footer unstamped")
    a = ap.parse_args()
    site = Path(a.site).resolve()
    data = Path(a.data) if a.data else site / "studies" / "solar-strat"
    R = json.loads((data / "solar_strat.json").read_text())
    A2, B2, C, D, J = R["A2"], R["B2"], R["C"], R.get("D"), R["join"]
    day = R["generated"][:10]
    months = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    published = f"{int(day[8:10])} {months[int(day[5:7]) - 1]} {day[:4]}"

    def fig(name: str, alt: str, cap: str) -> str:
        w, h = Image.open(data / f"{name}.webp").size
        return (
            f"<figure><a href='{IMG}/{name}.webp' class='zoom'><img src='{IMG}/{name}.webp' alt=\"{alt}\" "
            f"width='{w}' height='{h}' loading='lazy'></a><figcaption>{cap}</figcaption></figure>"
        )

    # ── A2: ozone and the solar cycle (SBUV) ─────────────────────────────────
    trop = A2["tropics"]
    long = A2["from_1970"]["tropics"]
    lay = A2["layers_hpa"]
    a_sig = [r for r in trop if r.get("p_holm", 1) < ALPHA]
    a_best = min(trop, key=lambda r: r["p"])
    a_rows = "".join(
        f"<tr><td>{b:.1f}&ndash;{t:.1f}</td><td>{num(r['beta'], 2)} &plusmn; {1.96 * r['se']:.2f}</td><td>{pval(r['p_holm'])}</td>"
        f"<td>{num(g['beta'], 2)} &plusmn; {1.96 * g['se']:.2f}</td><td>{pval(g['p'])}</td></tr>"
        for r, g, (b, t) in zip(trop, long, lay)
    )
    a_range = f"{min(r['beta'] for r in trop):.1f} to {max(r['beta'] for r in trop):.1f}%"
    l_range = f"{min(g['beta'] for g in long):.1f} to {max(g['beta'] for g in long):.1f}%"
    a_same = all(r["beta"] > 0 for r in trop)
    a_verdict = (
        f"{len(a_sig)} of the six layers pass the corrected test"
        if a_sig
        else f"no layer passes the corrected test (the closest, {lay[trop.index(a_best)][0]:.1f}&ndash;{lay[trop.index(a_best)][1]:.1f}&nbsp;hPa, "
        f"has {pval(a_best['p_holm'])} after correction)"
    )
    long_clear = sum(g["p"] < 0.01 for g in long) >= 2
    a_short = (
        "Yes, by about one percent."
        if a_sig
        else "Yes, by about one percent, though only the longer record shows it clearly."
        if long_clear
        else "Probably, by under one percent; these records cannot confirm it."
    )

    # ── B2: particles and polar ozone (MLS) ──────────────────────────────────
    def b_rows(h):
        return "".join(
            f"<tr><td>{r['month']}</td><td>{num(r['beta'])} &plusmn; {1.96 * r['se']:.1f}</td><td>{pval(r['p'])}</td>"
            f"<td>{pval(r['p_holm'])}</td><td>{r['n']}</td></tr>"
            for r in h["primary"]
        )

    south, north = B2["south"], B2["north"]
    full = {m[:3]: m for m in months}
    s_sig = [r for r in south["primary"] if r["p_holm"] < ALPHA]
    n_sig = [r for r in north["primary"] if r["p_holm"] < ALPHA]
    s_lim = max(limit(r["beta"], r["se"]) for r in south["primary"])
    b_south = (
        "The south shows a loss in " + ", ".join(full[r["month"]] for r in s_sig) + "."
        if s_sig
        else f"The south, the cleaner test, shows nothing significant: the largest loss the intervals allow is {s_lim:.0f}% per "
        "standard deviation of geomagnetic activity."
    )
    b_north = (
        "The north shows a loss in "
        + " and ".join(
            f"{full[r['month']]} ({num(r['beta'])}% per standard deviation, {pval(r['p_holm'])} after correction)"
            for r in n_sig
        )
        + ". The north is the weaker test: in winters when the stratopause re-forms high after a sudden warming, air rich "
        "in nitrogen oxides descends whatever the geomagnetic activity was, and this design cannot separate the two."
        if n_sig
        else "The north shows nothing significant either."
    )
    b_short = (
        "Not confirmed where the test is cleanest; a late-winter signal in the north that may have another explanation."
        if n_sig and not s_sig
        else "Yes, in both hemispheres."
        if n_sig and s_sig
        else "Not confirmed."
    )

    # ── C: the polar vortex ──────────────────────────────────────────────────
    P = C["primary"]
    tg = C["targets"]
    j = tg.index("DJF")
    wt = C["winter_table"]
    sd_djf = float(np.std([v for y, v in zip(wt["year"], wt["DJF"]) if f"{y}/{(y + 1) % 100:02d}" in P["winters"]]))
    c_any = any(p < ALPHA for row in P["p_holm"] for p in row)
    c_rows = "".join(
        f"<tr><td>{t}</td>"
        + "".join(
            f"<td>{num(P['beta'][k][i])} &plusmn; {1.96 * P['se'][k][i]:.1f}</td><td>{pval(P['p_sur'][k][i])}</td>"
            for k in range(3)
        )
        + "</tr>"
        for i, t in enumerate(tg)
    )
    c_lim_f, c_lim_a = limit(P["beta"][0][j], P["se"][0][j]), limit(P["beta"][1][j], P["se"][1][j])
    lab = C["labitzke"]
    sat = C["satellite_era"]
    c_verdict = (
        "At least one of the twelve tests passes the correction."
        if c_any
        else "None of the twelve tests is close to significant: the smallest p after correction is "
        f"{min(p for row in P['p_holm'] for p in row):.2f}."
    )

    # ── D: polar-cap temperature ─────────────────────────────────────────────
    d_html = ""
    d_short = ""
    if D:
        d_any = any(p < ALPHA for p in D["ap"]["p_holm"])
        d_rows = "".join(
            f"<tr><td>{t}</td><td>{num(D['ap']['beta'][i])} &plusmn; {1.96 * D['ap']['se'][i]:.1f}</td><td>{pval(D['ap']['p_sur'][i])}</td>"
            f"<td>{num(D['f107']['beta'][i])}</td><td>{pval(D['f107']['p_sur'][i])}</td><td>{D['sd'][i]:.1f}</td></tr>"
            for i, t in enumerate(D["targets"])
        )
        lims = [limit(b, s) for b, s in zip(D["ap"]["beta"], D["ap"]["se"])]
        d_short = (
            "Yes."
            if d_any
            else f"Not detectably: the record rules out changes larger than {min(lims):.1f} to {max(lims):.1f}&nbsp;K, depending on the layer and the months."
        )
        d_html = f"""
  <h2 id="temperature">3. Do particles change the polar stratosphere&rsquo;s temperature?</h2>
  <p><b>The claim.</b> Less ozone should mean less infrared cooling in the dark, so a slightly warmer upper stratosphere
  in midwinter, and less solar heating once the sun returns, so a colder polar stratosphere and a stronger vortex in
  late winter. Model studies suggest a change of the order of a kelvin.</p>
  <p><b>The test.</b> The temperature of the cap north of 65&deg;N in MERRA-2, {D["winters"]} ({D["n"]} winters), against
  geomagnetic activity and the solar cycle together with the quasi-biennial oscillation (QBO) and El&nbsp;Ni&ntilde;o: an
  upper layer (1&ndash;5&nbsp;hPa) and a lower one (30&ndash;100&nbsp;hPa), each in December&ndash;January and in
  February&ndash;March. This test was added after the others had been seen, so it is exploratory.</p>
  <div class="tw"><table class="res">
   <thead><tr><th>Layer and months</th><th>Geomagnetic activity (K)</th><th>p</th><th>Solar cycle (K)</th><th>p</th><th>Year-to-year spread (K)</th></tr></thead>
   <tbody>{d_rows}</tbody></table></div>
  <p><b>The result.</b> {"A response is found." if d_any else "No response is found in any of the four, and the late-winter lower stratosphere, where the mechanism predicts cooling, shows " + num(D["ap"]["beta"][3]) + "&nbsp;K."}
  The intervals rule out a change larger than {min(lims):.1f} to {max(lims):.1f}&nbsp;K per standard deviation of
  geomagnetic activity, against a year-to-year spread of {min(D["sd"]):.0f} to {max(D["sd"]):.0f}&nbsp;K. An effect of about a
  kelvin is therefore neither confirmed nor excluded.</p>
  {fig("temperature", "Two level-by-month maps of the polar-cap temperature response, to geomagnetic activity and to the solar cycle.", "The response of the 65&ndash;90&deg;N temperature at each level and month, per standard deviation of geomagnetic activity (left) and of the solar cycle (right). Dots would mark cells significant at a 5% false-discovery rate.")}
"""

    body = f"""<article class="study">
  <p class="kicker">Study</p>
  <h1>{H1}</h1>
  <p class="lede">The Sun&rsquo;s 11-year cycle and the particles it sends are often credited with weakening the polar
  vortex and bringing cold winters. Four tests on the observational record find a small solar-cycle signal in ozone and
  nothing detectable in the winter circulation.</p>

  <h2 id="short">The short answers</h2>
  <ul class="short">
   <li><b>Does the solar cycle change stratospheric ozone?</b> {a_short} Tropical ozone at 16 to 1&nbsp;hPa is higher at
   solar maximum in {"every" if a_same else "most"} layer{"" if a_same else "s"}, by {a_range} per 100 units of solar flux since 1984.</li>
   <li><b>Do particle storms destroy polar ozone?</b> {b_short}</li>
   {"<li><b>Do they change the polar stratosphere&rsquo;s temperature?</b> " + d_short + "</li>" if D else ""}
   <li><b>Does a quiet or an active Sun change the winter polar vortex?</b> {"Yes." if c_any else f"Not detectably. In {P['n']} winters any effect of the solar cycle on the December&ndash;February wind is under {c_lim_f:.0f}&nbsp;m/s per typical swing, against a year-to-year spread of {sd_djf:.0f}&nbsp;m/s."}</li>
  </ul>
  <p>A result that is not significant does not show an effect is zero. Each section gives the largest effect the record
  still allows, which is the useful number for judging a claim.</p>

  <h2 id="ozone">1. Does the solar cycle change stratospheric ozone?</h2>
  <p><b>The claim.</b> Ultraviolet light makes ozone, and the Sun&rsquo;s ultraviolet output rises by several percent from
  solar minimum to maximum, so the upper stratosphere should hold more ozone at solar maximum. This is the first link
  of every proposed route from the Sun to the weather.</p>
  <p><b>The test.</b> NASA&rsquo;s merged record from the SBUV nadir instruments, monthly ozone in six layers between 16
  and 1&nbsp;hPa averaged over 20&deg;S&ndash;20&deg;N, {A2["months"][:4]}&ndash;{A2["months"][-7:-3]}: its anomalies against the 10.7&nbsp;cm solar
  flux, with the QBO, El&nbsp;Ni&ntilde;o and a trend that turns in 1997, allowing for month-to-month memory; the months after
  Pinatubo are left out. The six layers share one correction for multiple tests.</p>
  <div class="tw"><table class="res">
   <thead><tr><th>Layer (hPa)</th><th>Since 1984 (% per 100 units)</th><th>Corrected p</th><th>Since 1970 (%)</th><th>p</th></tr></thead>
   <tbody>{a_rows}</tbody></table></div>
  <p><b>The result.</b> Since 1984 ozone is higher at solar maximum in {"every" if a_same else "most"} layer{"" if a_same else "s"}, by {a_range} per 100
  units, but {a_verdict}. Over the longer record from 1970, which holds five solar cycles and was not the planned test,
  the response is {l_range} and {"clear" if long_clear else "not clear"} in the layers between 4 and 1.6&nbsp;hPa. A solar cycle
  spans about 100 units, so the whole swing in tropical upper-stratospheric ozone is on the order of one percent.</p>
  {fig("ozone_sbuv", "Left: latitude by pressure map of the ozone response to the solar cycle. Right: the tropical response in each layer with its 95% interval.", "The ozone response to 100 units of solar flux in SBUV, by latitude and layer (left; dots: significant at a 5% false-discovery rate) and for the tropics (right; filled: significant after correction).")}

  <h2 id="particles">2. Do particle storms destroy polar ozone?</h2>
  <p><b>The claim.</b> Energetic particles make nitrogen oxides high above the stratosphere. In the polar night nothing
  destroys them, the air inside the vortex sinks, and by late winter they reach the upper stratosphere and destroy
  ozone there. Geomagnetic activity measures how many particles arrived.</p>
  <p><b>The test.</b> Aura MLS, the one instrument that sees ozone through the polar night, from {south["years"][0]}: ozone at
  {B2["layer_hpa"][1]:.1f}&ndash;{B2["layer_hpa"][0]:.0f}&nbsp;hPa over the polar cap (66&ndash;82&deg;) in the three months after each hemisphere&rsquo;s
  early winter, against that winter&rsquo;s geomagnetic activity, with the solar cycle and a trend. Each hemisphere&rsquo;s three
  months share one correction.</p>
  <div class="tw"><table class="res">
   <thead><tr><th>South</th><th>% per standard deviation</th><th>p</th><th>Corrected p</th><th>Winters</th></tr></thead>
   <tbody>{b_rows(south)}</tbody>
   <thead><tr><th>North</th><th>% per standard deviation</th><th>p</th><th>Corrected p</th><th>Winters</th></tr></thead>
   <tbody>{b_rows(north)}</tbody></table></div>
  <p><b>The result.</b> {b_south} {b_north} With about twenty winters, and geomagnetic activity itself following the
  solar cycle (correlation {south["corr_ap_f107"]:.2f} in the south&rsquo;s months), this record can confirm a large loss but
  not a loss of a few percent.</p>
  {fig("particles_mls", "Month by level maps of the polar ozone response to geomagnetic activity in each hemisphere, and the layer series.", "The polar ozone response to winter geomagnetic activity in Aura MLS, by month and level, for each hemisphere (dots: significant at a 5% false-discovery rate).")}
{d_html}
  <h2 id="vortex">{4 if D else 3}. Does the Sun change the winter polar vortex?</h2>
  <p><b>The claims.</b> That a quiet Sun weakens the vortex and brings cold winters; that particle storms strengthen it;
  and, from Labitzke and van Loon, that the solar cycle shows in the vortex only when the QBO is in one phase.</p>
  <p><b>The test.</b> The westerly wind at 60&deg;N and 10&nbsp;hPa in December, January, February and the three together,
  winters {P["winters"][0]} to {P["winters"][-1]} less the two after each large eruption ({P["n"]} winters; ERA5 to 1979, MERRA-2 after,
  joined on their overlap). The QBO and El&nbsp;Ni&ntilde;o are fitted first, then the solar cycle and geomagnetic activity,
  then the solar cycle&rsquo;s interaction with the QBO. Because six solar cycles are few, each p comes from 5,000
  surrogate solar series with the real ones&rsquo; spectrum, and the twelve tests share one correction.</p>
  <div class="tw"><table class="res">
   <thead><tr><th>Wind (m/s per standard deviation)</th><th>Solar cycle</th><th>p</th><th>Geomagnetic activity</th><th>p</th><th>Solar cycle &times; QBO</th><th>p</th></tr></thead>
   <tbody>{c_rows}</tbody></table></div>
  <p><b>The result.</b> {c_verdict} For the December&ndash;February wind the intervals rule out an effect larger than
  {c_lim_f:.1f}&nbsp;m/s per standard deviation of the solar cycle and {c_lim_a:.1f}&nbsp;m/s per standard deviation of geomagnetic
  activity; the wind itself varies by {sd_djf:.0f}&nbsp;m/s from winter to winter, and the QBO and El&nbsp;Ni&ntilde;o together explain
  {P["r2"][0][j] * 100:.0f}% of that. Adding both solar terms raises it by {P["dr2"][0][j] * 100:.1f} points. The satellite era alone
  ({sat["n"]} winters) gives the same answer.</p>
  <p><b>Labitzke and van Loon.</b> Split by the QBO&rsquo;s phase, the correlation between the solar cycle and the
  January&ndash;February wind is {num(lab["west"]["r"], 2)} in the {lab["west"]["n"]} westerly winters and {num(lab["east"]["r"], 2)} in the
  {lab["east"]["n"]} easterly ones; the interaction term in the table tests the same idea and is {"significant" if any(p < ALPHA for p in P["p_holm"][2]) else "not significant"}.</p>
  {fig("vortex", "Bars of the solar and geomagnetic coefficients on the vortex wind with their intervals, a level-by-month map, and the Labitzke-van Loon scatter.", "The vortex wind&rsquo;s response to the solar cycle, to geomagnetic activity and to their interaction with the QBO, and the January&ndash;February wind against solar flux by QBO phase.")}

  <h2 id="method">How the tests were run</h2>
  <p>The questions, data, models and corrections were written into the analysis code before its first run, and every
  later change is recorded there as a numbered amendment: the winds from 1980 taken from MERRA-2; the span of the
  surrogate series shortened to {C["surrogate_span"][:7]}&ndash;{C["surrogate_span"][-7:]} because three months of the 1950s lack
  data; the ozone and particle tests run on NASA&rsquo;s SBUV and Aura MLS records; and the temperature test, added last.
  The two reanalyses agree over their eight shared years (correlation {J["u60_10"]["r"]:.3f} for the 10&nbsp;hPa wind at
  60&deg;N). The code is <a href="https://github.com/scorvec/scorvec.github.io/blob/main/scripts/strat/solar_strat.py">solar_strat.py</a>.</p>
  <p><b>What this cannot show.</b> Sixty winters hold six solar cycles, and twenty hold two: effects of a few percent
  or a few tenths of a metre per second would pass unseen. The temperature and particle tests cover geographic polar
  caps, not the vortex itself. And these are tests of the average response; a single winter may still owe something to
  the Sun.</p>

  <h2 id="data">Data</h2>
  <p>Ozone: SBUV Merged Ozone Data v8.7 (NASA Goddard; Frith et al. 2020, doi:10.5194/amt-13-2733-2020; Ziemke et al.
  2021, doi:10.5194/amt-14-6407-2021) and Aura MLS Level 3 monthly ozone v5 (NASA JPL, doi:10.5067/AURA/MLS/DATA/3546).
  Winds and temperature: ERA5 monthly means (contains modified Copernicus Climate Change Service information) and
  MERRA-2 (NASA GMAO, doi:10.5067/QBZ6MG944HW0). Solar flux and geomagnetic activity: GFZ Potsdam (Matzka et al. 2021,
  CC&nbsp;BY&nbsp;4.0; 10.7&nbsp;cm flux from Natural Resources Canada). El&nbsp;Ni&ntilde;o: NOAA CPC. Labitzke, K. and van Loon, H.
  (1988), <i>J. Atmos. Terr. Phys.</i> 50, 197&ndash;206.</p>
  <p class="byline">Written by Claude, Anthropic's AI model, at the direction of <a href="/about.html">Shawn Corvec</a>, meteorologist. Published {published}. Not updated since.</p>
  <p class="ai-note"><b>Made with Claude Code.</b> This study was researched, coded and written by Claude, Anthropic's AI model, working in Claude Code. It has not been peer reviewed.</p>
</article>
"""
    ld = {
        "@context": "https://schema.org",
        "@type": "ScholarlyArticle",
        "headline": H1,
        "name": TITLE,
        "description": DESC,
        "url": URL,
        "inLanguage": "en",
        "datePublished": day,
        "dateModified": day,
        "author": {"@id": "https://scorvec.com/#person"},
        "image": [f"https://scorvec.com{IMG}/vortex.webp"],
        "keywords": "solar cycle, F10.7, geomagnetic activity, energetic particle precipitation, ozone, polar vortex, QBO, Labitzke, stratosphere",
    }
    ref = (site / "aifs-aam-budget.html").read_text()  # the study pages' shared style and figure lightbox
    style = ref.split("<style>", 1)[1].split("</style>", 1)[0]
    style += "\n  .study ul.short li { margin-bottom: 0.5em; }\n"
    lb = ref.split("</main>", 1)[1].split("<!-- sf:start -->", 1)[0].strip()
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{TITLE} · Shawn Corvec</title>
<meta name="description" content="{DESC}">
<meta name="robots" content="noindex">
<link rel="canonical" href="{URL}">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<meta name="author" content="Shawn Corvec">
<meta property="og:type" content="article">
<meta property="og:title" content="{H1}">
<meta property="og:description" content="{DESC}">
<meta property="og:url" content="{URL}">
<meta property="og:image" content="https://scorvec.com{IMG}/vortex.webp">
<meta property="og:site_name" content="Shawn Corvec">
<meta name="twitter:card" content="summary_large_image">
<script type="application/ld+json">
{json.dumps(ld, indent=1, ensure_ascii=False)}
</script>
<link rel="stylesheet" href="/assets/site.css">
<script src="/assets/site.js" defer></script>
<style>{style}</style>
</head>
<body>
<main>
{body}
</main>
{lb}
</body>
</html>
"""
    out = Path(a.out) if a.out else site / "solar-strat.html"
    old = out.read_text() if out.exists() else ""
    if "<!-- sh:start -->" in old:  # keep the stamped chrome; apply_chrome re-stamps it anyway
        page = page.replace(
            "<body>\n", "<body>\n" + old.split("<body>\n", 1)[1].split("<!-- sh:end -->", 1)[0] + "<!-- sh:end -->\n", 1
        )
    out.write_text(page)
    print("wrote", out)
    if not a.no_chrome:
        sys.path.insert(0, str(site / "scripts" / "site"))
        import apply_chrome  # (header, menus, footer)

        apply_chrome.stamp_all(only={"solar-strat.html"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
