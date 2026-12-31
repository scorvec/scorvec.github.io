#!/usr/bin/env python3
"""Methods pages: what every figure of a product page shows, how it is made and what it is built from, on a page of
its own under /guides/ (the "page guides"), so that the product pages carry numbers and figures and one Methods link.

A guide's text is the fragment scripts/site/guides/<slug>.html: an optional <section id="about"> on the page as a
whole, then <h2> group headings and one <section id="KEY"><h3>name</h3>...</section> per figure. KEY is the figure's
about id on its stage page without the "about-" (STAGE.products[...].about), which is where the figure's "Methods"
link lands, and the page's <template id="about-KEY"> (the figure's sources) is printed at the end of its section; a section's data-fig gives the fragment that opens the figure where that is not the KEY. The
contents list and each section's link back to its figure are built here. Text that belongs to a seasonal product sits
between <!-- season:name --> markers and is left out while the product is (enso_site.OFF_SEASON).

    python scripts/site/guides.py            # writes guides/*.html, stamps the site chrome, updates sitemap.xml
"""

from __future__ import annotations

import datetime as dt
import html
import re
import sys

import topics as T

sys.path.insert(0, str(T.REPO / "scripts" / "sst"))
import enso_site

SRC = T.REPO / "scripts" / "site" / "guides"
OUT = T.REPO / "guides"

# slug (the fragment's and the page's file name), the product page, its name, and the guide's description
GUIDES = [
    dict(
        slug="satellite",
        title="How to read an infrared satellite loop",
        page="/satellite.html",
        name="satellite imagery",
        desc="What the infrared satellite loops show and how they are made: the NOAA mosaic of the geostationary "
        "satellites, the two regions, and what the colours say about how high the clouds reach.",
    ),
    dict(
        slug="enso",
        title="How the El Niño monitor works: ONI, RONI and daily Niño-3.4",
        page="/enso.html",
        name="El Niño monitor",
        desc="What each figure of the El Niño monitor shows and how it is made: the ONI and RONI and their "
        "grading, the daily Niño-3.4 values, the satellite views, the winds and the Southern Oscillation, the subsurface ocean and the "
        "impacts on the Americas.",
    ),
    dict(
        slug="circulation",
        title="How to read jet stream, wave flux, Walker and Hadley cell charts",
        page="/circulation.html",
        name="circulation page",
        desc="What each figure of the circulation page shows and how it is made: the dynamic tropopause, the North "
        "Pacific jet and its branches, wave activity flux and teleconnections, the Walker and Hadley circulations, "
        "tropical rain and the subtropical jets.",
    ),
    dict(
        slug="stratosphere",
        title="How to read polar vortex, SSW and heat flux forecasts",
        page="/stratosphere.html",
        name="stratosphere page",
        desc="What each figure of the stratosphere page shows and how it is made: the polar vortex and the chance of a "
        "sudden warming, the waves that drive it, the descent to the surface, weeks 3 to 5 and the season ahead.",
    ),
    dict(
        slug="strat-record",
        title="QBO, Brewer–Dobson circulation and every SSW since 1980: methods",
        page="/strat-record.html",
        name="stratosphere observations and history page",
        desc="What each figure of the stratosphere observations and history page shows and how it is made: the QBO from radiosondes and its "
        "zero-wind line, the Brewer-Dobson circulation, the tape recorder and the age of air, every winter and sudden "
        "warming since 1980, what follows at the surface, and how the QBO and El Niño set a winter's odds.",
    ),
    dict(
        slug="tropical-waves",
        title="How to read Kelvin and Rossby wave charts: methods",
        page="/tropical-waves.html",
        name="tropical waves page",
        desc="What each figure of the tropical waves page shows and how it is made: the filtered Kelvin, equatorial "
        "Rossby and MJO signals along the equator, the wave trackers, the Kelvin-wave forecast and the ocean's "
        "Kelvin waves.",
    ),
    dict(
        slug="mjo",
        title="How to read MJO phase diagrams and forecasts: methods",
        page="/mjo.html",
        name="MJO forecast page",
        desc="What the figures of the MJO forecast page show and how they are made: the time-longitude chart of the "
        "MJO with the El Niño pattern taken out and its phase reading, and the phase diagram of every ensemble, run by run.",
    ),
    dict(
        slug="ar",
        title="How to read atmospheric river and IVT maps: methods",
        page="/ar.html",
        name="atmospheric rivers page",
        desc="What each figure of the atmospheric rivers page shows and how it is made: integrated vapour transport "
        "in four models, the West Coast landfall views, the ensembles' AR odds, weeks 3 to 5 and precipitable water.",
    ),
    dict(
        slug="seasonal",
        title="How C3S, SEAS5 and CanSIPS seasonal forecasts are made and read",
        page="/seasonal.html",
        name="seasonal forecasts page",
        desc="What each figure of the seasonal forecasts page shows and how it is made: the seven C3S systems' maps, "
        "terciles and indices, SEAS5's ENSO and ocean indices, maps, teleconnections, regimes and impact products, "
        "CanSIPS, and the significance tests behind the shading.",
    ),
    dict(
        slug="subseasonal",
        title="AIFS-SUBS, GEFS and GEPS subseasonal forecasts: methods",
        page="/subseasonal.html",
        name="extended-range outlook, days 1–46",
        desc="How the GEPS and GEFS (to day 35) and AIFS-SUBS (to day 46) outlooks are built and what each figure shows: the 1991-2020 "
        "reference, each model's reforecast climatology and drift correction, the MJO, weekly maps and terciles, the "
        "change since the last run, teleconnections, regimes and scenarios, and how each is scored on the reforecasts.",
    ),
    dict(
        slug="ens-anomalies",
        title="How to read ensemble anomaly maps: methods",
        page="/ens-anomalies.html",
        name="world ensemble maps",
        desc="How the four-ensemble maps are made and read: the days and periods, the anomaly and its dots, the "
        "normals, the change from an earlier run, the super-ensemble, the weather regimes and the members' main uncertainty.",
    ),
    dict(
        slug="verification",
        title="How weather models are scored: verification methods",
        page="/verification.html",
        name="model verification page",
        desc="What each view of the model verification page shows and how it is made: every model in one table, the "
        "single runs' scorecards, error by lead, 500 hPa anomaly correlation, upper-air error maps against ERA5 and "
        "each model's analysis, station and bias maps, errors country by country and US rain scores, "
        "the ensembles' CRPS, spread and reliability, weeks 1 to 5, a plot builder and the errors of a region you "
        "draw, the AIFS single against member 0 of AIFS-ENS, and the tests and intervals behind them.",
    ),
    dict(
        slug="enso-forecasts",
        title="How ENSO forecasts from C3S and CanSIPS are combined: methods",
        page="/enso-forecasts.html",
        name="ENSO forecasts page",
        desc="What each figure of the ENSO forecasts page shows and how it is made: the five C3S systems, CanSIPS on to "
        "twelve months, Niño-3.4, ONI and RONI, the strength odds and their calibration test, the observed record beside "
        "each chart, and the base periods.",
    ),
    dict(
        slug="ssw",
        title="How a sudden stratospheric warming is forecast: methods",
        page="/ssw.html",
        name="SSW outlook",
        desc="How each answer of the SSW outlook is made: the sudden warming and WMO definitions, weeks 3 to 5, the "
        "checklist of what a warming takes and its tests on past warmings, wave driving and direction, "
        "the polar cap down to the surface and the descent watch.",
    ),
    dict(
        slug="reflection",
        title="How stratospheric wave reflection is measured and forecast",
        page="/reflection.html",
        name="wave reflection page",
        desc="How the regional reflection index is made and forecast, what counts as an event, the tests of AIFS-SUBS and "
        "GEFS on past winters, and what followed the events since 1959 in ERA5 and in the model.",
    ),
    dict(
        slug="aam",
        title="Angular momentum and the length of day: methods",
        page="/aam.html",
        name="angular momentum page",
        desc="How each figure of the angular momentum page is made: the IERS length of day with the tides removed, its "
        "normal and the atmosphere's share, the test of the measured day length against GFZ's atmosphere and what the "
        "oceans and land water add, El Niño and the day length, the "
        "day-length forecast and its track record, the spin-up meter, the budget by hemisphere, the mountain ranges, "
        "the runs, the torque forecasts against ERA5 and where the momentum sits.",
    ),
    dict(
        slug="monthly-outlook",
        title="How Claude's long-range forecast is made",
        page="/monthly-outlook.html",
        name="long-range forecast",
        desc="How Claude's long-range forecast is made: the statistical forecast, the blend with C3S and the subseasonal runs, "
        "the Northeast summary, the Niño-3.4 forecast, the probabilities, skill and updates, what was tested and left out, and the data.",
    ),
    dict(
        slug="climate",
        title="US climate trends by county since 1895: methods",
        page="/climate.html",
        name="US climate trends page",
        desc="How the US climate trends are made: nClimDiv county series since 1895, Theil-Sen trends and their "
        "false-discovery control, the state-by-month table, one county's series and the trend-adjusted degree days.",
    ),
    dict(
        slug="records",
        title="Global temperature records: how they are decided",
        page="/records.html",
        name="global temperature records map",
        desc="How the map of yesterday's and today's record highs and lows is made: the stations and their history, records for the date, "
        "the month and all time, how many fall by chance, and the checks a reading has to pass.",
    ),
    dict(
        slug="aviation",
        title="Aviation hazards: how the maps are made and judged",
        page="/aviation.html",
        name="aviation hazards page",
        desc="How the clear-air turbulence forecast is made and judged: the IFS, HRRR and RRFS indices, what the shades mean out to 48 "
        "hours, pilot reports and measured EDR, what counts as expected or a surprise, and the likely causes; and how flight category "
        "and low-level wind shear are read from the 3 km models.",
    ),
    dict(
        slug="snow",
        title="Snow cover and depth against normal: methods",
        page="/snow.html",
        name="snow cover and depth page",
        desc="How the snow maps are made: NOAA's IMS analysis, ERA5 and SNODAS, what counts as snow-covered in each, the "
        "normals for the date, what makes snow or bare ground unusual, and the snow-covered area of each region.",
    ),
    dict(
        slug="cloud-albedo",
        title="Global cloud cover, albedo and energy imbalance: methods",
        page="/cloud-albedo.html",
        name="cloud cover and albedo page",
        desc="How the global cloud cover and albedo figures are made from NASA's CERES satellites: what each quantity is, the "
        "normals, the monthly maps, how trends are tested, and the limits of the record.",
    ),
    dict(
        slug="asos5",
        title="Five-minute airport temperatures (ASOS): methods",
        page="/asos5.html",
        name="five-minute airport observations",
        desc="How the five-minute airport observations are read and shown: the IEM, NWS and MADIS feeds and their "
        "delay, whole-degree 5-minute temperatures, the quality check, today's and yesterday's highs and lows, and the "
        "wind measures.",
    ),
]

STYLE = """<style>
  .guide .lede { margin: 0 0 1.4rem; }
  .guide .toc { border: 1px solid var(--rule); border-radius: 6px; background: var(--panel); padding: 0.9rem 1.1rem; margin: 0 0 1rem; font-size: 0.95em; }
  .guide .toc dl { display: grid; grid-template-columns: max-content 1fr; gap: 0.5rem 1.3rem; margin: 0; }
  .guide .toc dt { font-weight: 600; }
  .guide .toc dd { margin: 0; display: flex; flex-wrap: wrap; gap: 0.2rem 1.1rem; line-height: 1.5; }
  @media (max-width: 640px) {
    .guide .toc dl { grid-template-columns: 1fr; gap: 0.15rem; }
    .guide .toc dd { margin-bottom: 0.7rem; }
  }
  .guide section { scroll-margin-top: 1rem; }
  .guide section:target { border-left: 3px solid var(--accent); padding-left: 0.9rem; margin-left: calc(-0.9rem - 3px); }   /* the figure the reader came from */
  .guide h3 { margin: 1.9rem 0 0.15rem; text-align: left; }
  .guide pre { background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; padding: 0.7rem 0.9rem; font-size: 0.85em; white-space: pre-wrap; overflow-wrap: anywhere; }
  .guide .open { font-size: 0.92em; margin: 0 0 0.6rem; }
  .guide .src { font-size: 0.92em; color: var(--muted); }
</style>"""

SECTION = re.compile(r'<section id="([^"]+)"(?: data-fig="([^"]+)")?>\s*<h3>(.*?)</h3>', re.S)
BYLINE = (
    '<p class="byline">Written by Claude, Anthropic\'s AI model, at the direction of <a href="/">Shawn Corvec</a>, '
    "meteorologist.</p>"
)


def cap(name: str) -> str:
    """A page's name as it opens a line."""
    return name[0].upper() + name[1:]


def contents(body: str) -> str:
    """The contents list: each <h2> group of the fragment with links to its figures' sections."""
    rows = []
    for group in re.split(r"(?=<h2>)", body):
        figs = SECTION.findall(group)
        name = re.match(r"<h2>(.*?)</h2>", group, re.S)
        if name and figs:
            links = "".join(f'<a href="#{key}">{label}</a>' for key, _, label in figs)
            rows.append(f"<dt>{name.group(1)}</dt><dd>{links}</dd>")
    return f'<nav class="toc" aria-label="Figures"><dl>{"".join(rows)}</dl></nav>' if rows else ""


TEMPLATE = re.compile(r'<template id="about-([^"]+)">(.*?)</template>', re.S)


def with_sources(body: str, page: str) -> str:
    """Each figure's sources, which its page keeps in a <template id="about-KEY"> (the page shows only the Methods
    link), printed at the end of the figure's section."""
    path = page.lstrip("/").split("?")[0]  # a model's view of a page carries its query (?model=gefs)
    src = {k: v.strip() for k, v in TEMPLATE.findall((T.REPO / path).read_text())}

    def add(m: re.Match) -> str:
        inner = src.get(m.group(1), "")
        inner = re.sub(r"^<p[^>]*>|</p>$", "", inner).strip()
        return (
            m.group(0)
            if not inner
            else m.group(0).replace("</section>", f'<p class="src"><b>Sources.</b> {inner}</p>\n</section>')
        )

    return re.sub(r'<section id="([^"]+)"[^>]*>.*?</section>', add, body, flags=re.S)


def guide_page(g: dict) -> str:
    url = f"{T.SITE}/guides/{g['slug']}.html"
    title = g["title"]
    body = with_sources(enso_site.in_season((SRC / f"{g['slug']}.html").read_text()).strip(), g["page"])
    toc = contents(body)
    # a link to "#figure" was the page switching figures: here it opens that figure, unless the guide has the section
    here = {"about"} | {key for key, _, _ in SECTION.findall(body)}
    body = re.sub(r'href="#([^"]+)"', lambda m: m[0] if m[1] in here else f'href="{g["page"]}#{m[1]}"', body)
    # a section's link to its figure, where the page has a view or an element of that name: a section of method
    # alone (how the page works, its caveats) has no figure to open, and its link would land on the page's first view (data-fig="none"
    # says so where a name in the page's script reads like one)
    page = (T.REPO / g["page"].lstrip("/").split("?")[0].split("#")[0]).read_text()

    def figure(key: str) -> bool:
        k = re.escape(key.split("/")[0])
        return bool(re.search(rf"""id=["']{k}["']|(?<![\w-])["']?{k}["']?\s*:|\[\s*["']{k}["']\s*,""", page))

    body = SECTION.sub(
        lambda m: (
            f'{m.group(0)}\n<p class="open"><a href="{g["page"]}#{m.group(2) or m.group(1)}">Open this figure</a></p>'
            if m.group(2) != "none" and figure(m.group(2) or m.group(1))
            else m.group(0)
        ),
        body,
    )
    ld = {
        "@context": "https://schema.org",
        "@type": "TechArticle",
        "headline": title,
        "description": g["desc"],
        "url": url,
        "inLanguage": "en",
        "author": T.PERSON,
        "publisher": T.PERSON,
        "isPartOf": T.SITE + g["page"],
    }
    e = html.escape
    return (
        T.head(title, g["desc"], url, ld, math="$" in body, image=T.share_image(None), extra=STYLE)
        + f"""<main>
<article class="topic guide">
  <p class="crumbs"><a href="/">Home</a> › <a href="/guides/">Methods</a> › {e(cap(g["name"]))}</p>
  <h1>{e(title)}</h1>
  <p class="lede">What each figure shows, how it is made, how it is tested and what it is built from. <a href="{g["page"]}">Open the {e(g["name"])}</a></p>
{toc}
{body}
  {BYLINE}
</article>
</main>
</body>
</html>
"""
    )


def hub_page() -> str:
    url = f"{T.SITE}/guides/"
    title = "Methods: how each figure is made"
    desc = "The methods behind each product page: what every figure shows, how it is made, how it is tested and what it is built from."
    ld = {
        "@context": "https://schema.org",
        "@type": "CollectionPage",
        "url": url,
        "name": title,
        "description": desc,
        "author": T.PERSON,
        "mainEntity": {
            "@type": "ItemList",
            "itemListElement": [
                {
                    "@type": "ListItem",
                    "position": i + 1,
                    "url": f"{T.SITE}/guides/{g['slug']}.html",
                    "name": g["title"],
                }
                for i, g in enumerate(GUIDES)
            ],
        },
    }
    items = "".join(
        f'<li><a href="/guides/{g["slug"]}.html">{html.escape(cap(g["name"]))}</a><p>{html.escape(g["desc"])}</p></li>'
        for g in GUIDES
    )
    return (
        T.head(title, desc, url, ld, math=False, image=T.share_image(None), extra=STYLE)
        + f"""<main>
<article class="topic guide">
  <p class="crumbs"><a href="/">Home</a> › Methods</p>
  <h1>Methods</h1>
  <p class="lede">The product pages show numbers and figures; what each figure shows, how it is made, how it is tested
  and what it is built from is written up here, one page per product. The physics behind the diagnostics is in the
  <a href="/topics/">explainers</a>.</p>
  <ul class="hub-list">{items}</ul>
  {BYLINE}
</article>
</main>
</body>
</html>
"""
    )


def main() -> int:
    OUT.mkdir(exist_ok=True)
    pages = {f"guides/{g['slug']}.html": guide_page(g) for g in GUIDES} | {"guides/index.html": hub_page()}
    before = {p: (T.REPO / p).read_text() if (T.REPO / p).exists() else "" for p in pages}
    for p, text in pages.items():
        (T.REPO / p).write_text(text)
    import apply_chrome as A  # (PAGES picks up guides/*.html)

    A.stamp_all(only=set(pages), quiet=True)
    changed = [p for p in pages if (T.REPO / p).read_text() != before[p]]
    T.update_sitemap([p.removesuffix("index.html") for p in changed], dt.date.today().isoformat())
    print(f"wrote {len(pages)} pages to {OUT}, {len(changed)} changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
