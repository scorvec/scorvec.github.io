"""The site's colours by role, free of any plotting library so that a job without one can read them."""

# One colour per forecast model, on every figure and page (scripts/site/style_check.py holds the pages' own tables to
# it). A centre's models share its colour: ECMWF's IFS navy and AIFS sienna, NOAA blue, Canada green. The second
# colours are for the figures that draw two of a family together (the stratosphere's): the AIFS single gold, GFS olive
# beside GEFS, GDPS purple beside GEPS, NASA's GEOS FP magenta. A control run takes its ensemble's colour, dashed.
MODEL = {
    "ifs": "#1f4b6e",
    "hres": "#1f4b6e",
    "aifs": "#b4541f",
    "aifsc": "#b4541f",
    "aifs1": "#af9000",
    "gefs": "#3b88c4",
    "gfs": "#5a6f2b",
    "geps": "#2f7d4f",
    "gdps": "#6b4c9a",
    "geosfp": "#b0306a",
    "geos": "#b0306a",
}
