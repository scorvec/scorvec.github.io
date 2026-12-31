"""The site's colours by role, free of any plotting library so that a job without one can read them."""

# One colour per forecast model, on every figure and page (scripts/site/style_check.py holds the pages' own tables to
# it). A centre's models share its colour: ECMWF's IFS navy and AIFS sienna, NOAA blue, Canada green. The second
# colours are for the figures that draw two of a family together (the stratosphere's): the AIFS single gold, GFS olive
# beside GEFS, GDPS purple beside GEPS, AIFS-SUBS orange beside AIFS-ENS, NASA's GEOS FP magenta. A control run takes
# its ensemble's colour, dashed.
MODEL = {
    "ifs": "#1f4b6e",
    "hres": "#1f4b6e",
    "aifs": "#b4541f",
    "aifsc": "#b4541f",
    "aifssubs": "#e07b00",
    "aifs1": "#af9000",
    "gefs": "#3b88c4",
    "gfs": "#5a6f2b",
    "geps": "#2f7d4f",
    "gdps": "#6b4c9a",
    "geosfp": "#b0306a",
    "geos": "#b0306a",
}

# One colour per role beside the models', on every figure that draws a forecast against what happened: the observed
# or analysed series the page's ink, solid; the normal (a climatological mean or median) the muted grey, dashed; a
# zero or reference line the rule grey. A previous run is its model's colour, dashed and thinner.
ROLE = {"observed": "#1c1c1a", "normal": "#6f6b64", "zero": "#8a8680"}

# One colour per past El Niño, by the year it began, on every figure and page that lays events over one another; the
# current one is the house's warm accent, drawn thicker. Told apart under the common colour-vision deficiencies.
EVENT = {
    1972: "#5a6f2b",
    1982: "#c79a00",
    1997: "#5e3590",
    2009: "#b0306a",
    2015: "#1f77b4",
    2023: "#2fa89a",
}
EVENT_NOW = "#b4541f"

# One colour per sea-surface temperature record (sst_records_figures.py): OISST, the site's daily record, in ink and
# ERSSTv6, the record of the official indices, in the house's warm accent.
SST = {
    "oisst": "#1c1c1a",
    "ersst6": "#b4541f",
    "ersst5": "#af9000",
    "hadsst4": "#5a6f2b",
    "hadisst": "#d81e2c",
    "cobe2": "#b0306a",
    "mur": "#1f77b4",
    "cmc": "#2f7d4f",
    "giops": "#2fa89a",
    "amsr2": "#5e3590",
    "buoys": "#6f6b64",
    "blend": "#ef7d00",
}
