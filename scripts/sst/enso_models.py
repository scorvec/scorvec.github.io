"""Which C3S systems the ENSO forecasts page leaves out — the ONE list.

Read by c3s_nino34.py (plume, enso_forecast.json), c3s_evolution.py (issue by issue), c3s_enso_flavour.py (east/central
forecast and the hindcast test), enso_flavour_obs.py (the daily OISST step) and stills_seasonal.py (the
page's charts). Changing the set is a one-line edit; the C3S products follow at their next build, the
charts and the daily step at the next sst.yml run.

Labels are the display labels in c3s_nino34.MODELS / MERGE (a merged system by its merged label).
"""

EXCLUDE_SYSTEMS = {"DWD GCFS2"}  # poor ENSO skill and drift
EXCLUDE_NOTE = "excluded for poor ENSO skill and drift"


def keep(label: str) -> bool:
    return label not in EXCLUDE_SYSTEMS
