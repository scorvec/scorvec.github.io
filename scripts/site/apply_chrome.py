#!/usr/bin/env python3
"""Stamp the shared site chrome (header, section tabs, footer) into every page.

One source of truth for the navigation: PRODUCTS below feeds the header's
Products menu on every page, and the same groups are what the homepage lists.
Re-run after adding a page or a product; the stamp is idempotent (it replaces
whatever sits between the <!-- sh:start --> / <!-- sf:start --> markers).

    python scripts/site/apply_chrome.py            # stamp every page in PAGES
    python scripts/site/apply_chrome.py --check    # exit 1 if any page is out of date

The look lives in assets/site.css; the menu behaviour in assets/site.js.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# ── the navigation, as data ──────────────────────────────────────────────────
# Five menus BY THEME. The product menus hold products only; the person (about, publications, profiles)
# lives in PERSONAL, apart.
# A page lives under its topic whatever model it comes from. A group is (title, blurb, columns), its columns
# (subtitle, items) and its items (href, label, what, when, note): the menus show the label with its short note,
# the homepage (between <!-- hp:start --> and <!-- hp:end --> in index.html) the blurb, then a card per item with
# its label, note and `when`. One entry per product: the sections of a stage page (circulation.html#...,
# stratosphere.html#...) that belong together share one entry, and the page's own section bar reaches the rest.
PRODUCTS = [
    # SUBJECT-FIRST: Models (the maps and how the models score) / Weather patterns (days 1-15 outside the tropics,
    # and the global budgets) / Tropics / Stratosphere / Long range / Observations / Climate / Studies. Lead time and
    # kind of page only split a menu into its columns. The tropical-cyclone products are diagnostic only. Products only (the
    # person, the explainers and the methods live in PERSONAL) and never a group called "Weather" or "Research".
    # One page with a model switch holds GEPS and GEFS (?model=gefs); stratosphere.html holds every stratosphere
    # forecast, strat-record.html the QBO tracker, the analyses and the history.
    (
        "Models",
        "The newest model runs on zoomable maps, and how the models score",
        [
            (
                "Maps",
                [
                    (
                        "/models.html",
                        "North America, short range",
                        "Zoomable maps of the newest HRRR, RRFS and RDPS runs for aviation, severe and winter weather and renewables: radar with "
                        "precipitation type, accumulation, snow-band diagnostics (frontogenesis, EPV*, dendritic-zone lift), ceiling, visibility, "
                        "temperature, dewpoint, wind, HRRR entraining CAPE (ECAPE), smoke and sunshine, with contours and hover values.",
                        "Four times daily",
                        "HRRR, RRFS and RDPS: radar, snow, storms",
                    ),
                    (
                        "/samerica-models.html",
                        "South America, to day 10",
                        "Zoomable maps of the newest IFS control (ECMWF's unperturbed 9 km run) and GDPS runs over South America to day 10: temperature, "
                        "wind at the surface and at 925 and 850 hPa, rain and its type, accumulation, precipitable water, 850 hPa θe and simulated IR, with "
                        "ECAPE, CAPE, shear and helicity computed on every column, airport meteograms, forecast soundings, contours and hover values.",
                        "Twice daily",
                        "IFS control and GDPS, with soundings",
                    ),
                    (
                        "/ens-anomalies.html",
                        "Global ensembles",
                        "Zoomable world maps of the newest IFS-ENS, AIFS-ENS, GEFS and GEPS runs to day 15: 2 m temperature (the IFS-ENS on its 0.1° grid), "
                        "500 hPa height and sea-level pressure against the 1991–2020 normal where the members agree on the sign, and the significant changes "
                        "from the previous run, for days 1–5, 6–10, 11–15 and each day, with contours and hover values; the strong cyclones (990 hPa or "
                        "lower) tracked in every member, with each storm's share of the members and the chance of a centre passing nearby; each member's "
                        "weather regime over the Euro-Atlantic and North America, with each regime's scenario maps.",
                        "Twice daily",
                        "Four ensembles: anomalies and regimes",
                    ),
                ],
            ),
            (
                "Verification",
                [
                    (
                        "/verification.html",
                        "Model verification",
                        "GFS, the IFS control, AIFS and Canada's GDPS to day 10 and four ensembles to day 15, scored on the same surface stations, "
                        "radiosondes, Stage IV rain and ERA5, with the uncertainty of every score and a database of every run, and the AIFS single against "
                        "member 0 of AIFS-ENS. Scored with mverify, an open-source verification package.",
                        "Daily",
                        "Scorecards, maps and the database",
                    )
                ],
            ),
        ],
    ),
    (
        "Weather patterns",
        "Days 1–15: the jets, the storms' airstreams, moisture and the patterns behind the weather",
        [
            (
                "The flow aloft",
                [
                    (
                        "/circulation.html#dt",
                        "Jet streams and tropopause",
                        "The flow aloft: the 2-PVU dynamic tropopause and PV on the 330 and 350 K isentropes from the IFS control (ECMWF's unperturbed 9 km "
                        "run), the North Pacific jet from every member with its extension and shift phases and what they usually bring downstream, the speed "
                        "and latitude of each hemisphere's subtropical jet core in the AIFS ensemble against the normal with the zonal-mean wind through the "
                        "15-day forecast, and the 250 hPa wave pattern: how much of it is El Niño, and the wave activity flux of the 15-day forecast.",
                        "Twice daily",
                        "Tropopause, Pacific and subtropical jets, wave trains",
                    ),
                    (
                        "/circulation.html#wcb",
                        "Warm conveyor belts",
                        "The moist airstreams that rise through cyclones and build the ridges downstream: the potential vorticity their heating makes and destroys and where their air meets rising heights, 3-hourly to day 6; the share of the 50 IFS-ENS members with a belt's "
                        "inflow, ascent and outflow over each point, 12-hourly to day 7, drawn where it is well above the usual frequency for the date, and "
                        "how fast their outflow is pushing the tropopause back.",
                        "Daily",
                        "Heating, PV, and the belts in 50 members",
                    ),
                    (
                        "/circulation.html#wmax",
                        "Severe-storm environments",
                        "Where the ingredients for large hail, damaging wind and tornadoes come together over the next ten days, for the world and "
                        "seven regions: WMAXSHEAR, which combines CAPE and 0-6 km wind shear, with the share of the 50 IFS-ENS members that make storms where "
                        "it passes the published criteria, the members' median and the IFS control.",
                        "Daily",
                        "CAPE and shear in 50 members, worldwide",
                    ),
                    (
                        "/circulation.html#telecon15",
                        "Teleconnections",
                        "The AO, NAO, PNA, EPO, WPO and seven more teleconnection patterns from every member of the IFS-ENS, AIFS-ENS, GEFS and GEPS runs, "
                        "each ensemble calibrated against its own archived runs, with the chance of each phase only at the leads where it has shown skill "
                        "and how the forecast has moved from run to run.",
                        "Twice daily",
                        "AO, NAO, PNA and more, calibrated",
                    ),
                    (
                        "/aam.html",
                        "Earth’s angular momentum and day length",
                        "How long today is against normal and how much of that is the atmosphere: the measured length of day, the atmosphere's angular "
                        "momentum and its budget by hemisphere, the mountain torques that change it, and the 15-day forecast in milliseconds of day length.",
                        "Daily",
                        "Day length, momentum budget, mountain torques",
                    ),
                ],
            ),
            (
                "Moisture and rain",
                [
                    (
                        "/ar.html",
                        "Atmospheric rivers",
                        "Integrated vapour transport maps to day 7 from AIFS, IFS, GFS and GDPS; West Coast landfall and AR-scale ranks; AR probabilities to "
                        "day 15 from four ensembles and their blend; how often a river is overhead in weeks 3–5 from AIFS-SUBS, GEFS and GEPS.",
                        "Twice daily",
                        "Moisture plumes, landfall and their odds",
                    ),
                    (
                        "/circulation.html#rainfc",
                        "Rain forecast, weeks 1–2",
                        "Bias-adjusted rain for weeks 1 and 2 from four ensembles (IFS-ENS, AIFS-ENS, GEFS, GEPS) and their verified blend over the tropics "
                        "and the globe: corrected rain, its anomaly, the favoured tercile against the GPCP normal and the change since the previous day's "
                        "runs, where significant.",
                        "Daily",
                        "Four ensembles, bias-adjusted, blended",
                    ),
                ],
            ),
        ],
    ),
    (
        "Tropics",
        "El Niño, the MJO, tropical waves and the tropical circulation",
        [
            (
                "ENSO and the MJO",
                [
                    (
                        "/enso.html",
                        "El Niño monitor",
                        "ONI and RONI, daily Niño-region sea surface temperatures, the subsurface and the winds, with SST anomaly maps and animation.",
                        "Daily",
                        "ONI, RONI, the subsurface and winds",
                    ),
                    (
                        "/enso-forecasts.html",
                        "ENSO forecasts",
                        "The latest El Niño forecast from five centres' seasonal models: every member, the chance of each strength, and how the forecast has changed.",
                        "Monthly",
                        "Niño-3.4 from five centres",
                    ),
                    (
                        "/mjo.html",
                        "MJO forecast",
                        "Real-time multivariate MJO index from the AIFS-ENS, IFS-ENS, GEFS and GEPS ensembles on one phase diagram, standard or "
                        "ENSO-removed, with the observed track and what each phase has meant for temperature and rain.",
                        "Twice daily",
                        "Four ensembles on one phase diagram",
                    ),
                    (
                        "/tropical-waves.html",
                        "Tropical waves",
                        "Where the equatorial waves are now: Kelvin and Rossby wave trackers along the equator with the forecast, the OLR wave decomposition "
                        "and ocean Kelvin waves.",
                        "Daily",
                        "Kelvin and Rossby waves, now and ahead",
                    ),
                ],
            ),
            (
                "Circulation",
                [
                    (
                        "/circulation.html#walker",
                        "Walker and Hadley cells",
                        "The tropical overturning: the Walker circulation and the Hadley cells in every analysed week since July 2025 and in the AIFS-ENS, "
                        "IFS-ENS and GEFS forecasts to day 15 against ERA5, by ocean basin; the cells' outflow, descent and turnover; 200 hPa velocity "
                        "potential and the GDPS 150 hPa outflow; and how much of it the rain itself explains (a Gill model forced by IMERG and AIFS-ENS "
                        "rainfall).",
                        "Daily",
                        "The overturning, its outflow and descent",
                    ),
                    (
                        "/circulation.html#mslp",
                        "Tropical Pacific weather",
                        "Sea-level pressure and 10 m wind over the tropical and subtropical Pacific to day 15 (the AIFS and IFS ensembles, separately and "
                        "blended, and the AIFS, IFS and GDPS single runs), and Environment Canada's GDPS drawn as an infrared satellite loop, 3-hourly to "
                        "day 10.",
                        "Twice daily",
                        "Pressure, wind and simulated satellite, days 1–15",
                    ),
                    (
                        "/circulation.html#troughs",
                        "Convergence and monsoon troughs",
                        "Low-level convergence and monsoon troughs across the tropics for each day of the latest IFS-ENS run to day 14: 850 hPa convergence "
                        "where the 50 members agree on its sign, the 850 hPa wind and the trough axes, by sector. From November to March also the outlook "
                        "for the South Atlantic Convergence Zone: the chance of a SACZ day to day 46 and the ingredients behind it.",
                        "Daily",
                        "Where the low-level wind converges, days 1–15",
                    ),
                    (
                        "/circulation.html#tc",
                        "Tropical cyclones",
                        "Every storm ECMWF's two ensembles carry: where their 100 members take it, the chance it recurves by day 10 and when, when it "
                        "becomes post-tropical and how deep it gets after; each storm on the IFS control's dynamic tropopause and in phase space; its shear "
                        "and environment, profile, tilt and ventilation; and the track record of the odds against best tracks.",
                        "Every 00Z and 12Z run; shear every 6 hours",
                        "Tracks and recurvature from 100 members",
                    ),
                    (
                        "/recon.html",
                        "Hurricane reconnaissance",
                        "Atlantic hurricane hunter flights decoded and mapped: the track by SFMR or flight-level wind, dropsonde skew-Ts, vortex fixes, best "
                        "track and forecast, with the aircraft's quality flags respected.",
                        "Live during flights",
                        "Flights, dropsondes and vortex fixes",
                    ),
                ],
            ),
        ],
    ),
    (
        "Stratosphere",
        "The polar vortex and the waves going up into it, from today's analysis to the season, and the QBO",
        [
            (
                "Forecasts",
                [
                    (
                        "/ssw.html",
                        "Polar vortex and SSW outlook",
                        "Is a sudden warming coming in the next 15 days, what kind of event it is and whether it will reach the surface, with every chart "
                        "behind the answer: each model's vortex to day 15, GEPS and GEFS to day 35 and AIFS-SUBS to day 46, every member's 10 hPa height, the 100 hPa heat flux, "
                        "waves 1 and 2, the E–P flux, the polar-cap height from the ground to 10 hPa, and the AO and NAO; and SEAS5 for the season ahead.",
                        "Twice daily",
                        "Sudden-warming odds, every vortex forecast, the season ahead",
                    ),
                    (
                        "/reflection.html",
                        "Wave reflection",
                        "The regional reflection index forecasts, in AIFS-SUBS, GEFS and every ensemble, and what followed the events since "
                        "1959 in observations and in the model.",
                        "Daily",
                        "The reflection index now, and what followed past events",
                    ),
                    (
                        "/stratosphere.html#z10m/aifssubs//one/1",
                        "Every ensemble member",
                        "Step through the members of AIFS-SUBS, AIFS-ENS, IFS-ENS, GEFS and GEPS one at a time: maps of the 10, 100 and 500 hPa "
                        "height, sea-level pressure and 2 m temperature, any of them enlarged with a click, with the member's dripping paint, 10 hPa "
                        "wind, heat flux and Arctic Oscillation; or every member's 10 hPa height side by side.",
                        "Daily",
                        "One member at a time, from 10 hPa to the ground",
                    ),
                    (
                        "/strat-models.html",
                        "Stratosphere model maps",
                        "Zoomable polar maps, a globe and cross-sections of the newest GFS (to day 16, 100 to 0.4 hPa), GDPS (to day 10, 100 to 1 hPa), AIFS single (100, 50 and 10 hPa) "
                        "and GEOS FP (100 to 0.4 hPa) runs at every stratospheric level they publish: temperature, height, wind speed and zonal wind, the "
                        "GFS's smoothed vertical motion, and Ertel potential vorticity on isentropic surfaces from 350 to 1600 K (GFS) and GEOS FP's own, "
                        "both hemispheres, with contours and hover values.",
                        "Four times daily",
                        "Polar maps at every level, zoomable",
                    ),
                ],
            ),
            (
                "Analyses and history",
                [
                    (
                        "/strat-record.html#qbo",
                        "QBO and past winters",
                        "The QBO from radiosondes since the 1950s and its zero-wind line forecast, every winter and sudden warming since 1980 with what "
                        "followed at the surface, this winter's odds from the QBO and ENSO, and the Brewer–Dobson circulation.",
                        "Daily",
                        "The QBO, every warming since 1980, the circulation",
                    ),
                ],
            ),
        ],
    ),
    (
        "Long range",
        "From weeks two to five out to the coming seasons",
        [
            (
                "Extended range",
                [
                    (
                        "/subseasonal.html",
                        "GEPS, GEFS and AIFS-SUBS",
                        "Canada's GEPS and NOAA's GEFS extended ensembles to day 35, and now ECMWF's AIFS-SUBS beta model run for this site to day 46, one switch "
                        "between them: weekly anomalies, terciles, the change since the previous run, teleconnections, regimes, scenarios and the MJO "
                        "(AIFS-SUBS: no terciles or teleconnections yet; the polar vortex is on the stratosphere page).",
                        "GEFS and AIFS-SUBS daily, GEPS Mondays and Thursdays",
                        "Three extended ensembles, one switch, now with AIFS-SUBS",
                    )
                ],
            ),
            (
                "Months and seasons",
                [
                    (
                        "/seasonal.html",
                        "Seasonal model forecasts",
                        "Seven C3S systems from six centres, Canada's CanSIPS among them: anomaly maps and tercile probabilities for every C3S model and "
                        "their mean, the member-level ECMWF SEAS5 outlook (indices, teleconnections, impacts; the polar vortex is on the stratosphere page) "
                        "and CanSIPS on to twelve months from Canada's own feed.",
                        "Monthly",
                        "Seven C3S systems, CanSIPS to a year",
                    ),
                    (
                        "/monthly-outlook.html",
                        "Claude's long-range forecast",
                        "An experiment, not an official forecast: designed and run by Claude, issued on the 15th, each of the next seven months of 2 m temperature, precipitation "
                        "and 500 hPa height over the Northern Hemisphere, as anomalies and tercile probabilities, and Niño-3.4 for twelve months from SST "
                        "and the TAO moorings' heat content. Claude's statistical forecasts are blended with the C3S seasonal systems and the subseasonal runs where "
                        "the hindcast shows they help, dotted where it shows skill, with a running record against ERA5.",
                        "Monthly, on the 15th",
                        "An experiment: seven months ahead",
                    ),
                ],
            ),
        ],
    ),
    (
        "Observations",
        "What the satellites, balloons and stations are measuring now, and how it compares with the record",
        [
            (
                "Now",
                [
                    (
                        "/satellite.html",
                        "Satellite imagery",
                        "Hourly infrared loops of the last three days over the tropical Pacific and over South and Central America, from NOAA's "
                        "mosaic of the geostationary satellites, with the coldest cloud tops in colour.",
                        "Six times daily",
                        "Infrared, the Pacific and South America",
                    ),
                    (
                        "/goes.html",
                        "GOES-East in true colour",
                        "The satellite's full disc in true colour with lightning, a new image every ten minutes and the last 48 hours to play back: "
                        "pan and zoom to half-kilometre detail.",
                        "Every 10 minutes",
                        "Full disc and lightning, zoom to 0.5 km",
                    ),
                    (
                        "/skewt/",
                        "Sounding explorer",
                        "Real-time and archived radiosondes worldwide, drawn and analysed in the browser, with launch history and record rings.",
                        "Hourly mirror",
                        "Radiosondes worldwide, live",
                    ),
                    (
                        "/skewt/gaps.html",
                        "US weather balloon launches",
                        "Which US stations make their routine 00Z and 12Z launches and which miss them: every station since 1958, on maps, by month and by "
                        "year.",
                        "Weekly",
                        "Made and missed, every site since 1958",
                    ),
                    (
                        "/asos5.html",
                        "Five-minute airport observations",
                        "Five-minute ASOS observations at 22 major US airports: temperature, dewpoint, wind, visibility, ceiling and weather, with running "
                        "daily highs and lows.",
                        "Live",
                        "22 major US airports, live",
                    ),
                ],
            ),
            (
                "Against normal",
                [
                    (
                        "/records.html",
                        "Global temperature records",
                        "A world map of the record highs and lows set yesterday and so far today, for the date, for the month and all-time, at stations "
                        "with at least 30 years of history, with each old record and when it was set.",
                        "Hourly",
                        "Yesterday's, and today's so far",
                    ),
                    (
                        "/snow.html",
                        "Snow cover and depth",
                        "Today's snow against normal from NOAA's IMS analysis, ERA5 and, over the US, SNODAS, side by side: where snow lies that rarely does "
                        "and where ground is bare that is usually white, depth beyond its usual range, and each hemisphere's and continent's snow-covered "
                        "area against its normal.",
                        "Daily",
                        "IMS, ERA5 and SNODAS, against normal",
                    ),
                ],
            ),
        ],
    ),
    (
        "Aviation",
        "Hazards to flight: where the forecasts put them, and what aircraft are reporting",
        [
            (
                "Hazards",
                [
                    (
                        "/aviation.html",
                        "Aviation hazards",
                        "The next 48 hours on one map of North America: clear-air turbulence by flight level, mountain waves, storm tops, "
                        "flight category from ceiling and visibility, low-level wind shear and icing; with the world's turbulence, and the last four "
                        "days of reports from pilots and airliners set against the forecast.",
                        "Every 30 minutes",
                        "Turbulence, icing, ceilings, visibility, wind shear",
                    ),
                ],
            ),
        ],
    ),
    (
        "Climate",
        "How the planet and the United States have changed over the instrumental record",
        [
            (
                "Long-term change",
                [
                    (
                        "/cloud-albedo.html",
                        "Cloud cover and albedo",
                        "How cloudy and how reflective the planet is, month by month since 2000, from NASA's CERES satellites: global albedo, cloud "
                        "cover, absorbed sunlight and energy imbalance, with maps against normal and where the trends are significant.",
                        "Monthly",
                        "The planet's reflectivity since 2000",
                    ),
                    (
                        "/climate.html",
                        "US climate trends",
                        "Every US county and calendar month since 1895: temperature, precipitation and degree-day trends per decade with significance, the "
                        "1991–2020 normal and what normal is now.",
                        "Monthly",
                        "Every county and month since 1895",
                    ),
                ],
            ),
        ],
    ),
    (
        "Studies",
        "What the record and the models say about El Niño, the MJO, the Sun and the forecasts themselves",
        [
            (
                "Studies",
                [
                    (
                        "/enso.html#imp_reg",
                        "ENSO impacts on the Americas",
                        "Thousands of El Niño and La Niña events in 16 CMIP6 models against the observed record: regressions, composites, super and "
                        "east-based El Niños, 500 hPa wave trains, and why the PDO mostly follows the atmosphere rather than driving it. Significant results "
                        "only.",
                        "Static",
                        "CMIP6 and the observed record",
                    ),
                    (
                        "/mjo.html#mi",
                        "MJO impacts",
                        "What each MJO phase has meant for temperature and rain, season by season, in CMIP6 models and the observed record. Significant "
                        "results only.",
                        "Static",
                        "Each phase, season by season",
                    ),
                    (
                        "/aifs-aam-budget.html",
                        "AI models and conservation laws",
                        "Do AI weather models obey the conservation laws? ECMWF's AI ensemble (AIFS-ENS), the single AIFS and the physics ensemble against "
                        "angular momentum and its torques, dry-air mass, water and energy. Winter 2025–26, days 1–15.",
                        "Static",
                        "Does the AIFS keep the budgets?",
                    ),
                    (
                        "/momentum-budget.html",
                        "The momentum budget explained",
                        "What speeds the atmosphere up and slows it down, term by term: friction, mountain torque and parameterized drag in ERA5, how "
                        "weather models compute each one, the false drag their time stepping can add, and the pitfalls of closing the budget.",
                        "Static",
                        "Every term, and how models get it",
                    ),
                    (
                        "/torque-enso.html",
                        "El Niño and angular momentum",
                        "Why the atmosphere spins up in El Niño: a standing shift in the Andes mountain torque adds angular momentum, friction takes most of "
                        "it back, and ERA5's own budget closes only with help from its analysis increments. ERA5 1959–2026, 41 CMIP6 models, the 2026 budget "
                        "hour by hour. Significant results only.",
                        "Static",
                        "Why the atmosphere spins up",
                    ),
                    (
                        "/ersst-oisst.html",
                        "Two ocean records, one El Niño",
                        "Why NOAA's OISST and ERSST sea-surface temperatures part by half a degree in the 2026 El Niño: maps, the moored buoys as "
                        "the judge, five El Niño autumns compared, and what it means for the official ONI and RONI.",
                        "Static",
                        "Why OISST and ERSST disagree in 2026",
                    ),
                    (
                        "/solar-strat.html",
                        "The solar cycle and the stratosphere",
                        "Does the Sun change the winter polar vortex? The three proposed routes tested on observations: ultraviolet and ozone, particle "
                        "storms and polar ozone, and the solar cycle acting through the QBO. A small ozone signal, and nothing detectable in the vortex.",
                        "Static",
                        "Three proposed routes, each tested",
                    ),
                ],
            ),
        ],
    ),
]
# Seasonal products left out of the menus and the homepage for now; their pages stay up.
# Tropical cyclones, until the next hurricane season; severe-storm environments, until their criteria are stricter.
OFF_SEASON = {"/circulation.html#tc", "/recon.html", "/circulation.html#wmax"}
PRODUCTS = [
    (title, blurb, [(sub, [item for item in items if item[0] not in OFF_SEASON]) for sub, items in columns])
    for title, blurb, columns in PRODUCTS
]

# The person, kept apart from the products: one "About" item at the far right of the header,
# behind a divider, and its own footer group, which gives the address to write to. External profiles open in the same tab like every other link.
EMAIL = "shawn@scorvec.com"
PROFILES = [
    ("https://github.com/scorvec", "GitHub"),
    ("https://scholar.google.com/citations?user=EYLRCJIAAAAJ&amp;hl=en", "Google Scholar"),
    ("https://www.linkedin.com/in/shawn-corvec-35895b231/", "LinkedIn"),
]
# the explainers and the site's methods index (every product's Methods page) sit here too
PERSONAL = [
    ("/about.html", "About me"),
    ("/research.html", "Publications"),
    ("/topics/", "Explainers"),
    ("/guides/", "Methods"),
    *PROFILES,
]


def _split_columns(items):
    """A menu's (subtitle, items) groups in two stacks, in order, split where the stacks' heights (a heading plus its
    links) come closest: each column then runs straight down, with no gap beside a shorter neighbour."""
    if len(items) < 2:
        return [items]
    h = [1 + len(its) for _, its in items]
    k = min(range(1, len(items)), key=lambda k: abs(sum(h[:k]) - sum(h[k:])))
    return [items[:k], items[k:]]


def group_items(columns):
    """A group's items, every column's in order."""
    return [it for _, sub in columns for it in sub]


# Plain header links between the product menus and the person's menu (none since the About menu took Resume).
PRIMARY: list = []

# Tab rows for page families. Keys are referenced from PAGES.
TABS = {
    "enso": [
        ("/enso.html", "Overview"),
        ("/enso-forecasts.html", "Forecasts"),
        ("/seasonal.html", "Seasonal models"),
        ("/circulation.html", "Atmospheric response"),
    ],
    "skewt": [
        ("/skewt/", "Explorer"),
        ("/skewt/methodology.html", "How it works"),
        ("/skewt/gaps.html", "US launches"),
    ],
}

# ── pages ────────────────────────────────────────────────────────────────────
# mode:
#   nav          replace the first <nav>…</nav>
#   site-header  replace the first <header class="site-header">…</header> (nav + sub-nav inside)
#   after-body   no nav on the page: insert right after <body…>
#   before       insert before the literal `anchor`; optionally delete `drop` (a regex) first
# fixes: literal (old, new) substrings — the top padding that used to clear a fixed nav.
PAGES = [
    dict(path="index.html", mode="nav", skin="overlay"),
    dict(
        path="enso-forecasts.html",
        mode="site-header",
        tabs="enso",
        fixes=[
            ("padding: 6.4rem 2.2rem 2.5rem;", "padding: 2rem 2.2rem 2.5rem;"),
            (
                "main { padding: 6rem 1rem 2rem; max-width: 100%; }",
                "main { padding: 1.5rem 1rem 2rem; max-width: 100%; }",
            ),
            ("main { padding: 9.5rem 1rem 3rem; }", "main { padding: 1.5rem 1rem 3rem; }"),
        ],
    ),
    dict(
        path="seasonal.html", mode="after-body", tabs="enso"
    ),  # seasonal model forecasts: C3S + SEAS5 (was seas5.html) + CanSIPS
    dict(path="enso.html", mode="after-body", tabs="enso"),
    dict(path="circulation.html", mode="after-body", tabs="enso"),
    dict(path="stratosphere.html", mode="after-body", tabs="enso"),  # every stratosphere forecast
    dict(path="strat-record.html", mode="after-body", tabs="enso"),  # the QBO, the circulation and past winters
    dict(path="ssw.html", mode="site-header"),  # the days 1-15 sudden-warming summary (scripts/strat/ssw_summary.py)
    dict(path="reflection.html", mode="site-header"),  # stratospheric wave reflection (scripts/strat/reflection_*.py)
    dict(path="aam.html", mode="site-header"),  # angular momentum and the length of day (scripts/mjo/src/aam_page.py)
    dict(path="tropical-waves.html", mode="after-body", tabs="enso"),  # every tropical-wave product
    dict(path="goes.html", mode="after-body"),  # GOES-East full-disc viewer (scripts/goes), WebGL
    dict(path="satellite.html", mode="after-body"),  # the infrared loops (scripts/sst/pacific_satellite.py)
    dict(
        path="subseasonal.html", mode="site-header", fixes=[]
    ),  # styled by /assets/outlook.css; no padding patches needed
    # gefs.html: merged into subseasonal.html (?model=gefs), now a redirect stub (no chrome)
    dict(path="monthly-outlook.html", mode="site-header"),  # Claude's long-range forecast (scripts/monthly)
    # subseasonal-method.html: retired, now a redirect stub to guides/subseasonal.html (no chrome)
    dict(path="mjo.html", mode="nav"),
    # ecape.html: retired, now a redirect stub to models.html#hrrr/ecape (no chrome)
    # aifs-verify.html: retired, now a redirect stub to verification.html#aifs (no chrome)
    dict(path="asos5.html", mode="site-header"),  # no fixed-header padding to undo
    dict(path="verification.html", mode="after-body"),  # multi-model verification (mverify scorecard JSON)
    dict(
        path="recon.html", mode="after-body"
    ),  # Atlantic recon plotter (scripts/recon, recon.yml -> recon-data branch)
    dict(path="ar.html", mode="after-body"),
    dict(path="aviation.html", mode="after-body"),  # turbulence reports against the forecast (scripts/aviation)
    dict(path="records.html", mode="after-body"),  # yesterday's station records (scripts/records, records.yml)
    dict(path="snow.html", mode="after-body"),  # snow monitor (scripts/snow, snow.yml)
    dict(path="cloud-albedo.html", mode="after-body"),  # CERES cloud and albedo (scripts/radiation, radiation.yml)
    dict(path="models.html", mode="after-body"),  # short-range model viewer (scripts/models), WebGL
    dict(path="samerica-models.html", mode="after-body"),  # South America viewer (scripts/models/samerica.py), WebGL
    dict(path="strat-models.html", mode="after-body"),  # stratosphere viewer (scripts/models/strat_maps.py), WebGL
    dict(path="ens-anomalies.html", mode="after-body"),  # world ensemble viewer (scripts/ensmaps/ensmaps.py), WebGL
    # snowbands.html: retired, now a noindex redirect stub to models.html#hrrr/sbing (no chrome)
    dict(path="aifs-aam-budget.html", mode="after-body"),  # static study, built offline
    dict(path="momentum-budget.html", mode="after-body"),  # static study, scripts/aambudget/momentum_page.py
    dict(path="torque-enso.html", mode="after-body"),  # static study, scripts/mjo/src/torque_enso_page.py
    dict(path="ersst-oisst.html", mode="after-body"),  # static study, figures by scripts/sst/ersst_oisst.py
    dict(path="solar-strat.html", mode="after-body"),  # static study, scripts/strat/solar_strat_page.py
    dict(path="about.html", mode="after-body"),  # the person: bio, contact, publications, profiles
    dict(path="climate.html", mode="after-body"),
    dict(
        path="research.html",
        mode="nav",
        fixes=[
            ("padding: 7.5rem 2rem 5rem;", "padding: 2.5rem 2rem 5rem;"),
            ("main { padding: 6rem 1.5rem 4rem; }", "main { padding: 1.5rem 1.5rem 4rem; }"),
            ('class="scholar-link"', 'class="button button--secondary"'),  # the standard outlined button
        ],
    ),
    # resume.html: retired, now a redirect stub to about.html (no chrome)
    dict(
        path="stats.html",
        mode="nav",
        fixes=[
            ("padding: 7.5rem 2.5rem 5rem;", "padding: 2.5rem 2.5rem 5rem;"),
            ("main { padding: 6.5rem 1.5rem 3.5rem; }", "main { padding: 1.5rem 1.5rem 3.5rem; }"),
            ("main { padding: 5.5rem 1rem 3rem; }", "main { padding: 1rem 1rem 3rem; }"),
            ('style="margin:4.5rem 0 0.5rem;"', 'style="margin:0.5rem 0 0.5rem;"'),
        ],
    ),
    dict(
        path="skewt/index.html",
        mode="before",
        anchor="<nav>",
        tabs="skewt",
        footer=False,
        local_assets=(
            "sharplib.js",
            "forecast.js",
            "app.js",
        ),  # the explorer's own scripts, versioned like the shared ones
        drop=[
            r'\s*<a href="\.\./index\.html" class="nav-name">Shawn Corvec</a>',
            r'\s*<a href="\.\./index\.html" class="back">← HOME</a>',
        ],
    ),
    dict(path="skewt/methodology.html", mode="nav", tabs="skewt"),
    dict(path="skewt/gaps.html", mode="nav", tabs="skewt"),
    # qbo/index.html: folded into stratosphere.html ("QBO from radiosondes"), now a redirect stub (no chrome)
    # the 404 body is a centring flexbox: stack it so the header spans the top and the message centres below
    dict(
        path="404.html",
        mode="after-body",
        fixes=[
            (
                "display:flex;\nmin-height:100vh;align-items:center;justify-content:center;margin:0;",
                "display:flex;flex-direction:column;\nmin-height:100vh;margin:0;",
            ),
            (
                "p{color:#8b8ba3}a{color:#64d2ff}",
                "p{color:#8b8ba3}a{color:#64d2ff}body>div:not(.fp){margin:auto;padding:2rem}",
            ),
        ],
    ),
]
# topic explainers and page guides (written by scripts/site/topics.py and guides.py): every page in topics/ and
# guides/ gets the header and footer (a redirect stub left at a merged guide's address does not)
PAGES += [
    dict(path=f"{d}/{p.name}", mode="after-body", footer=True)
    for d in ("topics", "guides")
    for p in sorted((REPO / d).glob("*.html"))
    if 'http-equiv="refresh"' not in p.read_text(encoding="utf-8")
]

HEAD_SNIPPET = '<link rel="stylesheet" href="/assets/site.css">\n<script src="/assets/site.js" defer></script>\n'

# ── web fonts: one Google Fonts request per page, for exactly the families it draws ─────────────────────────────
# site.css sets the type on every page (Source Serif 4 for titles, Source Sans 3 for text), and its html-prefixed
# rules outrank the families a page names itself, so those two are all the pages render. Every other Google Fonts tag in the
# head is dropped: the families a page still names but never renders cost a render-blocking request each.
FONT_BASE = (
    "Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,500;0,8..60,600;1,8..60,400",
    "Source+Sans+3:ital,wght@0,400;0,500;0,600;1,400",
)
_FONT_TAG = re.compile(r'[ \t]*<link\b[^>]*\bhref="https://fonts\.(?:googleapis|gstatic)\.com[^"]*"[^>]*>[ \t]*\n?')


def font_links() -> str:
    fams = "&".join("family=" + f for f in FONT_BASE)
    return (
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
        f'<link href="https://fonts.googleapis.com/css2?{fams}&display=swap" rel="stylesheet">\n'
    )


_SITE_CSS = re.compile(r'[ \t]*<link rel="stylesheet" href="/assets/site\.css[^"]*">[ \t]*\n?')
_FIRST_CSS = re.compile(r'<link\b(?![^>]*fonts\.googleapis)[^>]*rel="stylesheet"[^>]*>|<style\b')  # not the font link


def css_first(html: str) -> str:
    """The site stylesheet ahead of every other stylesheet and style block in the head: it carries the site tokens
    (site.css html:root) and the pages' own CSS layers on them in cascade order, so a theme stylesheet (outlook.css)
    or a page can override a token without a specificity contest."""
    end = html.find("</head>")
    if end < 0:
        return html
    head, rest = html[:end], html[end:]
    m = _SITE_CSS.search(head)
    if not m:
        return html
    tag = m.group(0).strip() + "\n"
    head = head[: m.start()] + head[m.end() :]
    first = _FIRST_CSS.search(head)
    at = first.start() if first else len(head)
    return head[:at] + tag + head[at:] + rest


def with_fonts(html: str) -> str:
    """The page's head with its one font block where its first font tag was (else right before the site
    stylesheet); every other font tag removed."""
    end = html.find("</head>")
    head, rest = (html[:end], html[end:]) if end >= 0 else (html, "")
    first = _FONT_TAG.search(head)
    css = re.search(r'[ \t]*<link rel="stylesheet" href="/assets/site\.css', head)
    at = first.start() if first else css.start() if css else len(head)  # no font tag before `at`
    return head[:at] + font_links() + _FONT_TAG.sub("", head[at:]) + rest


# ── cache-busting: the shared assets carry their content hash, so a new page never runs with yesterday's script ─
# The query is ignored by the server; it only makes a changed file a new URL for browsers and the CDN. Re-stamped on
# every run, so a page picks up a new hash whenever any workflow or edit re-applies the chrome.
VERSIONED = (
    "site.css",
    "site.js",
    "stage.css",
    "stage.js",
    "outlook.css",
    "outlook-charts.js",
    "frames_root.js",
    "graticule.js",
    "sstmap.js",
    "member_view.js",
    "mjo_phase.js",
    "lightbox.css",
    "lightbox.js",
    "seas5-cards.js",
    "wave-compass.js",
    "strat_nav.js",
    "jet_xsec.js",
    "verification/vcharts.js",
    "verification/vbuild.js",
)
_ASSET_REF = re.compile(r"""(["'])(/?assets/(""" + "|".join(map(re.escape, VERSIONED)) + r"""))(?:\?v=\w*)?\1""")


@functools.cache
def asset_hash(name: str) -> str:
    return hashlib.sha256((REPO / "assets" / name).read_bytes()).hexdigest()[:10]


def version_assets(html: str) -> str:
    return _ASSET_REF.sub(lambda m: f"{m[1]}{m[2]}?v={asset_hash(m[3])}{m[1]}", html)


def version_local(html: str, page: str, names: tuple) -> str:
    """Stamp a page's own scripts (`src="name"` beside the page, not under /assets/) with their content hash."""
    for name in names:
        digest = hashlib.sha256((REPO / page).parent.joinpath(name).read_bytes()).hexdigest()[:10]
        html = re.sub(r'src="' + re.escape(name) + r'(?:\?v=\w*)?"', f'src="{name}?v={digest}"', html)
    return html


# the loop embeds (in an iframe on most pages): no chrome, but their shared scripts carry the same versions
EMBEDS = [dict(path="sst_anim.html", mode="embed"), dict(path="loop.html", mode="embed")]


# ── analytics and third-party integrity, stamped into every page's <head> ─────────────────────────────────────
# ONE GoatCounter tag for the whole site: the versioned script, pinned by its hash. Every other GoatCounter script
# tag on a stamped page (a generator's own, the old unversioned count.js) is replaced by it. Embeds and redirect
# stubs are not in PAGES and never count.
GOATCOUNTER = (
    '<script data-goatcounter="https://scorvec.goatcounter.com/count" async src="https://gc.zgo.at/count.v4.js" '
    'integrity="sha384-nRw6qfbWyJha9LhsOtSb2YJDyZdKvvCFh0fJYlkquSFjUxp9FVNugbfy8q1jdxI+" crossorigin="anonymous"></script>'
)
_GC_TAG = re.compile(r"[ \t]*<script\b[^>]*gc\.zgo\.at/count[^>]*>\s*</script>[ \t]*\n?")
# Subresource Integrity (sha384 of the exact file) for the pinned CDN files the pages load as tags: a <script> or
# <link> with one of these URLs and no integrity attribute gets one, plus crossorigin, so the browser refuses a
# changed copy. Code that loads one of them itself sets the same hash (the Plotly
# loaders of ar, climate, enso and stratosphere). A new library version is a new URL: add its hash here or it simply loads without one.
SRI = {
    "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js": "sha384-7zkQWkzuo3B5mTepMUcHkMB5jZaolc2xDwL6VFqjFALcbeS9Ggm/Yr2r3Dy4lfFg",
    "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js": "sha384-43gviWU0YVjaDtb/GhzOouOXtZMP/7XUzwPTstBeZFe/+rCMvRwr4yROQP43s0Xk",
    "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css": "sha384-nB0miv6/jRmo5UMMR1wu3Gz6NLsoTkbqJghGIsx//Rlm+ZU03BU6SQNC66uf4l5+",
    "https://cdn.jsdelivr.net/npm/plotly.js-cartesian-dist-min@2.35.2/plotly-cartesian.min.js": "sha384-gKF7EaMDoWW1zLWkouldmVWF5jqEKrAswAciW73iNzqlomabVVPO60XkJvL5q/Ie",
    "https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js": "sha384-CjloA8y00+1SDAUkjs099PVfnY2KmDC2BZnws9kh8D/lX1s46w6EPhpXdqMfjK6i",
    "https://cdnjs.cloudflare.com/ajax/libs/topojson/3.0.2/topojson.min.js": "sha384-9dCJK6nh7skY14HrcvlLYlFga9/MehJjL9ONWRflmiXNRuf8p2jiF4Y5PR881PTq",
}
_ATTRS = r"""(?:[^>"']|"[^"]*"|'[^']*')*?"""  # attributes, quoted values may hold ">"
_CDN_TAG = re.compile(rf'<(?:script|link)\b{_ATTRS}\s(?:src|href)="({"|".join(map(re.escape, SRI))})"{_ATTRS}(/?)>')


def _with_sri(m: re.Match) -> str:
    tag = m.group(0)
    if re.search(r"\sintegrity=", tag):
        return tag
    extra = f' integrity="{SRI[m.group(1)]}"'
    if not re.search(r"\scrossorigin\b", tag):
        extra += ' crossorigin="anonymous"'
    end = len(tag) - 1 - len(m.group(2))
    return tag[:end].rstrip() + extra + (" />" if m.group(2) else ">")


def head_tags(html: str) -> str:
    """The site's one analytics tag at the end of <head>, and integrity attributes on the pinned CDN tags."""
    html = _GC_TAG.sub("", html)
    if "</head>" in html:
        html = html.replace("</head>", GOATCOUNTER + "\n</head>", 1)
    else:  # bare HTML5 document without <head> tags
        html = html.replace("<!-- sh:start -->", GOATCOUNTER + "\n<!-- sh:start -->", 1)
    return _CDN_TAG.sub(_with_sri, html)


def _current(href: str, page: str) -> str:
    return ' aria-current="page"' if href == page else ""


def _theme(page: str) -> int | None:
    """The menu a page belongs to: the one holding most of its entries (a page's views count, the first menu on a
    tie), a guide with the page it explains, the sounding pages with the explorer."""
    base = re.sub(r"^/guides/(?=.+\.html$)", "/", page)
    base = "/skewt/" if base.startswith("/skewt/") else base
    counts = [sum(it[0].split("#")[0] == base for it in group_items(columns)) for _title, _blurb, columns in PRODUCTS]
    return counts.index(max(counts)) if max(counts) else None


def header_html(page: str, skin: str, skip: bool = False) -> str:
    cls = "sh" + (f" sh--{skin}" if skin else "")
    # the first tab stop: past the header menus to the page's main region (only where the page has one)
    skip_link = '<a class="skip-link" href="#main">Skip to main content</a>\n' if skip else ""
    out = [
        f'<!-- sh:start -->\n{skip_link}<header class="{cls}" id="site-header">\n  <div class="sh-in">',
        '    <a class="sh-brand" href="/">Shawn Corvec</a>',
        '    <button class="sh-toggle" type="button" aria-expanded="false" aria-controls="sh-menu">Menu</button>',
        '    <nav class="sh-nav" id="sh-menu" aria-label="Site">\n      <ul class="sh-list">',
    ]
    theme = _theme(page)
    for n, (title, _blurb, columns) in enumerate(PRODUCTS):
        in_group = n == theme
        mid = f"sh-g{n}"
        out.append('        <li class="sh-item sh-has-menu">')
        out.append(
            f'          <button class="sh-link sh-menubtn" type="button" aria-expanded="false" aria-controls="{mid}"'
            f"{' aria-current=page' if in_group else ''}>{title}</button>"
        )
        split = _split_columns(columns)
        one = " sh-menu--one" if len(split) == 1 else ""
        out.append(f'          <div class="sh-menu sh-menu--cols{one}" id="{mid}">')
        for col in split:
            out.append('            <div class="sh-col">')
            for sub, its in col:
                out.append(f"              <div>\n                <h3>{sub}</h3>\n                <ul>")
                for href, text, _what, _when, note in its:  # each link its name over its one-line note
                    out.append(
                        f'                  <li><a href="{href}"{_current(href, page)}><span class="sh-t">{text}</span>'
                        f'<span class="sh-d">{note}</span></a></li>'
                    )
                out.append("                </ul>\n              </div>")
            out.append("            </div>")
        out.append("          </div>\n        </li>")
    for href, label in PRIMARY:
        out.append(
            f'        <li class="sh-item"><a class="sh-link" href="{href}"{_current(href, page)}>{label}</a></li>'
        )
    # the person, after a divider: a small quiet menu that does not read as one of the products
    mine = any(h == page for h, _ in PERSONAL)
    out.append('        <li class="sh-item sh-has-menu sh-item--me">')
    out.append(
        f'          <button class="sh-link sh-menubtn sh-me" type="button" aria-expanded="false" aria-controls="sh-me"'
        f"{' aria-current=page' if mine else ''}>About</button>"
    )
    out.append('          <div class="sh-menu sh-menu--list sh-menu--me" id="sh-me">\n            <ul>')
    for i, (href, label) in enumerate(PERSONAL):
        sep = ' class="sh-me-ext"' if i == len(PERSONAL) - len(PROFILES) else ""
        out.append(f'              <li{sep}><a href="{href}"{_current(href, page)}>{label}</a></li>')
    out.append("            </ul>\n          </div>\n        </li>")
    out.append("      </ul>\n    </nav>\n  </div>\n</header>")
    return "\n".join(out).replace(" aria-current=page", ' aria-current="page"')


# The homepage shows each menu as a section of cards (homepage_rows). HOME_ACCENT: group title -> the section's
# data-topic, its accent colour in index.html.
HOME_ACCENT = {
    "Models": "weather",
    "Weather patterns": "patterns",
    "Tropics": "drivers",
    "Stratosphere": "circulation",
    "Long range": "outlooks",
    "Observations": "observations",
    "Aviation": "aviation",
    "Climate": "climate",
    "Studies": "research",
}
# One large card per theme, shown first in its section.
# the card each theme starts with
HOME_FIRST = {
    "/ens-anomalies.html",
    "/circulation.html#dt",
    "/enso.html",
    "/ssw.html",
    "/seasonal.html",
    "/satellite.html",
    "/enso.html#imp_reg",
}
# Behind each card a faded still of its page's figure: assets/site/cards/<home_card(href)>.webp, a static picture
# refreshed by hand (a card without one shows the text alone).
HOME_CARDS = REPO / "assets/site/cards"


# pictures not named after their href: a view several switches deep, an entry whose href moved, a study borrowing its
# subject's
CARD_STEMS = {
    "/mjo.html#mi": "mjo",
    "/momentum-budget.html": "circulation_mslp",
    "/torque-enso.html": "aam",
    "/ersst-oisst.html": "enso",
    "/solar-strat.html": "stratosphere_shwinters",
    "/stratosphere.html#z10m/aifssubs//one/1": "stratosphere_members",
    "/strat-record.html#qbo": "stratosphere_qbo",
    "/cloud-albedo.html": "cloud-albedo",
}


def home_card(href: str) -> str:
    """The card picture's file stem for a menu href: "/circulation.html#dt" -> "circulation_dt"."""
    if href in CARD_STEMS:
        return CARD_STEMS[href]
    return re.sub(r"[-/#.]+", "_", href.replace(".html", "")).strip("_")


def _card_img(href: str) -> str:
    stem = home_card(href)
    if not (HOME_CARDS / f"{stem}.webp").exists():
        return ""
    return f'<img src="/assets/site/cards/{stem}.webp" alt="" loading="lazy" decoding="async">'


def homepage_rows() -> str:
    """The homepage theme sections (index.html, between <!-- hp:start --> and <!-- hp:end -->), from PRODUCTS: per
    menu its title and blurb, then a card per item, the HOME_FIRST card first. Every card is the same small square, as many columns as fit."""

    out = ["<!-- hp:start -->"]
    for title, blurb, columns in PRODUCTS:
        items = sorted(group_items(columns), key=lambda it: it[0] not in HOME_FIRST)
        out.append(f'    <section class="th" data-topic="{HOME_ACCENT.get(title, "")}">')
        out.append(f'      <header class="th-head"><h3>{title}</h3><p>{blurb}</p></header>')
        out.append('      <div class="cards">')
        for href, label, _what, when, note in items:
            out.append(
                f'        <a class="card" href="{href}">{_card_img(href)}<span class="c-name">{label}</span>'
                f'<span class="c-note">{note}</span><span class="c-when">{when}</span></a>'
            )
        out.append("      </div>\n    </section>")
    out.append("    <!-- hp:end -->")
    return "\n".join(out)


def stamp_homepage(check: bool = False) -> int:
    p = REPO / "index.html"
    html = p.read_text()
    if "<!-- hp:start -->" not in html:
        # first run: replace the hand-written groups between the index head and the end of the section
        m = re.search(
            r'(<section class="index" id="products">.*?</div>\s*\n)(\s*<div class="group">.*?)(\s*</section>)',
            html,
            re.S,
        )
        if not m:
            raise SystemExit("index.html: product groups not found")
        html2 = html[: m.start(2)] + "\n    " + homepage_rows() + html[m.end(2) :]
    else:
        html2 = re.sub(r"<!-- hp:start -->.*?<!-- hp:end -->", lambda _: homepage_rows(), html, count=1, flags=re.S)
    if html2 == html:
        return 0
    if check:
        print("out of date: index.html (product rows)")
    else:
        p.write_text(html2)
        print("stamped index.html product rows")
    return 1


SECTION_TABS = False


def tabs_html(key: str, page: str, dark: bool) -> str:
    cls = "st" + (" st--dark" if dark else "")
    links = "\n".join(f'    <a href="{h}"{_current(h, page)}>{l}</a>' for h, l in TABS[key])
    return f'<nav class="{cls}" aria-label="Section">\n  <div class="st-in">\n{links}\n  </div>\n</nav>'


def footer_html(dark: bool) -> str:
    cls = "sf" + (" sf--dark" if dark else "")
    site = [
        ("/", "Home"),
        ("/topics/", "Explainers"),
        ("/guides/", "Methods"),
        ("/stats.html", "Visitor stats"),
    ]
    me = [
        ("/about.html", "About"),
        ("/research.html", "Publications"),
        ("https://github.com/scorvec", "GitHub"),
        ("https://www.linkedin.com/in/shawn-corvec-35895b231/", "LinkedIn"),
        ("https://scholar.google.com/citations?user=EYLRCJIAAAAJ&amp;hl=en", "Google Scholar"),
    ]
    ext = ' rel="noopener"'

    def li(xs):
        return "\n".join(f'        <li><a href="{h}"{ext if h.startswith("http") else ""}>{l}</a></li>' for h, l in xs)

    return (
        f'<!-- sf:start -->\n<footer class="{cls}">\n  <div class="sf-in">\n'
        '    <p class="sf-disclaimer" role="note">This is not an operationally supported site. It is constantly being updated and improved by AI agents, with little human input. Products do not update in real time, may be delayed or break often, have not been checked for accuracy, and should not be relied on.</p>\n'
        '    <div class="sf-group">\n      <p class="sf-h" role="heading" aria-level="2">This site</p>\n      <ul>\n'
        + li(site)
        + "\n      </ul>\n"
        '      <p class="sf-cite"><b>Using something from this site?</b> Please credit Shawn Corvec, scorvec.com, with a link to '
        'the page, and the data sources it names. <a href="/about.html#cite">How to cite</a></p>\n'
        "    </div>\n"
        '    <div class="sf-group sf-group--me">\n      <p class="sf-h" role="heading" aria-level="2">Shawn Corvec</p>\n      <ul>\n'
        + li(me)
        + "\n      </ul>\n"
        f'      <p class="sf-contact">Questions or corrections? Contact me at <a href="mailto:{EMAIL}">{EMAIL}</a></p>\n'
        "    </div>\n"
        "  </div>\n</footer>\n<!-- sf:end -->"
    )


def is_dark(html: str) -> bool:
    """A page whose --bg is darker than mid-grey gets the dark header skin. Only the page's default --bg counts: one
    set inside an opt-in dark theme (a rule on data-theme or prefers-color-scheme) leaves a light page light."""
    for m in re.finditer(r"--bg:\s*#([0-9a-fA-F]{6})\b", html):
        before = html[: m.start()]
        brace = before.rfind("{")
        selector = before[max(before.rfind("}", 0, brace), before.rfind("{", 0, brace)) + 1 : brace]
        if "data-theme" not in selector and "prefers-color-scheme" not in selector:
            break
    else:
        m = re.search(r"body\s*\{[^}]*background:\s*#([0-9a-fA-F]{6})", html)
    if not m:
        return False
    r, g, b = (int(m.group(1)[i : i + 2], 16) for i in (0, 2, 4))
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) < 100


def page_key(path: str) -> str:
    return "/" + path.replace("index.html", "")


def stamp(cfg: dict) -> tuple[str, str]:
    p = REPO / cfg["path"]
    html = p.read_text()
    orig = html
    if cfg["mode"] == "embed":
        return orig, version_assets(html)
    page = page_key(cfg["path"])
    dark = cfg.get("skin") == "dark" or (is_dark(html) and cfg.get("skin") != "overlay")
    skin = cfg.get("skin") or ("dark" if dark else "")

    # the skip link's target is the page's <main>
    html = re.sub(r"<main\b(?![^>]*\sid=)", '<main id="main"', html, count=1)
    block = header_html(page, skin, skip=re.search(r'<main\b[^>]*\sid="main"', html) is not None)
    # Section tab strips (a second banner under the header) are off: two top menus confuse, and the
    # dropdown menu already reaches every page.
    # The `tabs` keys stay in PAGES so the strips can come back with one flag.
    if cfg.get("tabs") and SECTION_TABS:
        block += "\n" + tabs_html(cfg["tabs"], page, dark)
    block += "\n<!-- sh:end -->"

    for pat in [cfg["drop"]] if isinstance(cfg.get("drop"), str) else cfg.get("drop", []):
        html = re.sub(pat, "", html, count=1)
    if "<!-- sh:start -->" in html:  # re-stamp
        html = re.sub(r"<!-- sh:start -->.*?<!-- sh:end -->", lambda _: block, html, count=1, flags=re.S)
    else:
        mode = cfg["mode"]
        if mode == "nav":
            html, n = re.subn(r"<nav>.*?</nav>", lambda _: block, html, count=1, flags=re.S)
        elif mode == "site-header":
            html, n = re.subn(r'<header class="site-header">.*?</header>', lambda _: block, html, count=1, flags=re.S)
        elif mode == "after-body":
            html, n = re.subn(r"(<body[^>]*>)", lambda m: m.group(1) + "\n" + block, html, count=1)
        elif mode == "before":
            n = html.count(cfg["anchor"])
            html = html.replace(cfg["anchor"], block + "\n" + cfg["anchor"], 1)
        else:
            raise SystemExit(f"{cfg['path']}: unknown mode {mode}")
        if n != 1:
            raise SystemExit(f"{cfg['path']}: anchor for mode {mode} not found")
    for old, new in cfg.get("fixes", []):
        if new in html:  # already applied: never re-apply
            continue
        if old not in html:
            print(f"  warning: {cfg['path']}: fix not found: {old[:50]!r}", file=sys.stderr)
        html = html.replace(old, new)

    if "/assets/site.css" not in html:
        if "</head>" in html:
            html = html.replace("</head>", HEAD_SNIPPET + "</head>", 1)
        else:  # bare HTML5 document without <head> tags
            html = html.replace("<!-- sh:start -->", HEAD_SNIPPET + "<!-- sh:start -->", 1)
    elif (
        "/assets/site.js" not in html
    ):  # a page written with the styles alone: the menus and the chart type need the script
        html = html.replace("</head>", '<script src="/assets/site.js" defer></script>\n</head>', 1)
    html = css_first(html)

    html = head_tags(html)
    html = version_assets(with_fonts(html))
    if cfg.get("local_assets"):
        html = version_local(html, cfg["path"], cfg["local_assets"])

    if cfg.get("footer", True):
        foot = footer_html(dark)
        if "<!-- sf:start -->" in html:
            html = re.sub(r"<!-- sf:start -->.*?<!-- sf:end -->", lambda _: foot, html, count=1, flags=re.S)
        elif "</body>" in html:
            html = html.replace("</body>", foot + "\n</body>", 1)
        else:  # bare document (no <body>): footer goes last
            html = html.rstrip() + "\n" + foot + "\n"
    return orig, html


def stamp_all(check: bool = False, only: set | None = None, quiet: bool = False) -> int:
    """Stamp every page in PAGES (or the subset in `only`, repo-relative paths). Idempotent.
    Called by enso_site.render_all after it regenerates the ENSO pages from their partials —
    those partials carry no header, so without this every SST run shipped the old raw nav."""
    changed = 0
    for cfg in PAGES + EMBEDS:
        if only is not None and cfg["path"] not in only:
            continue
        if not (REPO / cfg["path"]).exists():
            continue
        orig, new = stamp(cfg)
        if orig != new:
            changed += 1
            if check:
                print(f"out of date: {cfg['path']}")
            else:
                (REPO / cfg["path"]).write_text(new)
                if not quiet:
                    print(f"stamped {cfg['path']}")
    return changed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report pages that would change; write nothing")
    args = ap.parse_args()
    changed = stamp_all(check=args.check) + stamp_homepage(check=args.check)
    if args.check:
        return 1 if changed else 0
    print(f"{changed} page(s) written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
