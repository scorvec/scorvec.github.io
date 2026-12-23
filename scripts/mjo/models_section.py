"""The phase diagram of mjo.html: every ensemble, run by run, drawn in the browser by assets/mjo_phase.js from the runs
src/phase_runs.py archives. The ENSO- and IOD-removed forecast's verdict (rmm_clean_status.json, src/enso_rmm.py) heads
it. How the indices are made and checked is in the page's guide (scripts/site/guides/mjo.html #models): refit a
correction or the VPM's patterns, update it. Called by generate_page.py; returns "" until the first archive exists."""

import json
import sys
from pathlib import Path

ASSETS = Path("assets/mjo")
RUNS = ASSETS / "runs_rmm.json"
STATUS = ASSETS / "rmm_clean_status.json"

CSS = """
  .mp { position: relative; }
  .mp canvas { display: block; margin: 0 auto; max-width: 100%; touch-action: pan-y; }
  .mp-row { display: flex; flex-wrap: wrap; gap: 0.5rem 1.3rem; align-items: center; margin: 0 0 0.7rem; font-size: 0.92rem; color: var(--muted); }
  .mp-row > span { display: inline-flex; align-items: center; gap: 0.4rem; }
  .mp-models { gap: 0.5rem; }
  .mp-tog { display: inline-flex; align-items: center; gap: 0.5rem; width: 8.6rem; padding: 0.3rem 0.6rem; text-align: left;
            font: 600 0.9rem/1.25 var(--sans); color: var(--muted); background: #fff; border: 1px solid var(--edge); border-radius: 6px; cursor: pointer; }
  .mp-tog i { flex: none; width: 0.85rem; height: 0.85rem; border-radius: 3px; border: 2px solid var(--c); }
  .mp-tog.on { color: var(--ink); border-color: var(--c); }
  .mp-tog.on i { background: var(--c); }
  .mp-tog small { display: block; font-weight: 400; font-size: 0.875rem; color: var(--muted); font-variant-numeric: tabular-nums; }
  .mp-run { flex-wrap: nowrap; gap: 0.5rem; }
  .mp-run button { flex: none; font: 600 0.9rem var(--sans); color: var(--ink2); background: #fff; border: 1px solid var(--edge); border-radius: 6px; padding: 0.35rem 0.7rem; cursor: pointer; }
  .mp-run button:disabled { opacity: 0.4; cursor: default; }
  .mp-play { width: 4.4rem; }
  .mp-run input { flex: 1 1 auto; min-width: 4rem; accent-color: var(--accent); }
  .mp-when { flex: none; width: 10.2rem; color: var(--ink); font-variant-numeric: tabular-nums; }
  .mp-tip { position: absolute; pointer-events: none; background: rgba(28,28,26,0.92); color: #fff; font-size: 0.9rem; line-height: 1.35; padding: 0.3rem 0.5rem; border-radius: 4px; white-space: nowrap; }
  .mp-verdict { margin: 0 0 0.7rem; }
  .mp-note { color: var(--muted); font-size: 0.92rem; margin: 0.7rem 0 0; }
  @media (max-width: 640px) { .mp-tog { width: calc(50% - 0.25rem); } .mp-seg button { padding-inline: 0.5rem; } .mp-run { flex-wrap: wrap; } .mp-run input { order: 5; flex-basis: 100%; } }
"""


def load_status() -> dict | None:
    """The cleaned forecast's diagnosis (run_rmm.py -> enso_rmm.diagnose), or None before the first one."""
    return json.loads(STATUS.read_text()) if STATUS.exists() and RUNS.exists() else None


def _seg(name: str, key: str, options) -> str:
    buttons = "".join(f'<button type="button" data-v="{v}">{label}</button>' for v, label in options)
    return f'<span>{name} <span class="mm-seg mp-seg" data-k="{key}">{buttons}</span></span>'


def models_section() -> str:
    if not RUNS.exists():
        return ""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    head, clean_first = "", False
    st = load_status()
    try:
        from enso_rmm import ENSO_STRONG_DN34, status_sentence

        if st:
            head = status_sentence(st)[0]
            clean_first = abs(st["dn34"]) >= ENSO_STRONG_DN34
    except Exception as e:  # noqa: BLE001
        print(f"models_section: no status line ({type(e).__name__}: {e})", file=sys.stderr)
    removed = "ENSO + IOD removed" if st and st.get("ddmi") else "ENSO removed"
    return f"""
  <section id="mjo-models">
  {f'<p class="mp-verdict">{head}</p>' if head else ""}
  <div class="mp" id="mp" data-clean="{int(clean_first)}">
    <div class="mp-row mp-models"></div>
    <div class="mp-row">
      {_seg("Index", "ix", [("rmm", "winds (RMM)"), ("vpm", "velocity potential (VPM)")])}
      {_seg("Signal", "clean", [(0, "standard"), (1, removed)])}
      {_seg("Days", "horizon", [(15, 15), (35, 35), (46, 46)])}
      {_seg("Spread", "spread", [(0, "off"), (1, "on")])}
    </div>
    <div class="mp-row mp-run">
      <button type="button" class="mp-prev" aria-label="Earlier run">&larr;</button><button type="button" class="mp-next" aria-label="Later run">&rarr;</button>
      <button type="button" class="mp-play">Play</button>
      <input type="range" min="0" max="0" value="0" aria-label="Forecast run"><b class="mp-when"></b>
    </div>
    <canvas role="img" aria-label="MJO phase diagram: the observed track, each ensemble's mean forecast track, the members' amplitude and the share of them in each phase"></canvas>
    <div class="mp-tip" hidden></div>
    <p class="mp-note">Black: observed; dashed: what followed the run. Beads: days after the run. Grey: no MJO (amplitude below 1).</p>
  </div>
  <template id="about-models">
  <p class="chart-sources">ECMWF AIFS-ENS and IFS-ENS open data, &copy;&nbsp;2026 ECMWF,
  source <a href="https://www.ecmwf.int">www.ecmwf.int</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC&nbsp;BY&nbsp;4.0</a>,
  modified; ECMWF does not accept any liability for errors or omissions in the data, their availability, or any loss or damage
  arising from their use. ECMWF AIFS-SUBS v0.1 (beta; model weights under CC&nbsp;BY&nbsp;4.0), run for this site from ECMWF
  open-data analyses and not an ECMWF forecast. NOAA GEFS (AWS open data). ECCC GEPS (MSC Datamart; Data Source: Environment and Climate Change Canada).
  ERA5 (ARCO), contains modified Copernicus Climate Change Service information 2026; NOAA OISST v2.1 and ERSST v6 (NOAA NCEI /
  PSL); the observed RMM, computed here from ERA5 (ARCO and WeatherBench2).
  Methods: RMM, Wheeler &amp; Hendon (2004, <i>Mon. Wea. Rev.</i> 132, 1917&ndash;1932,
  <a href="https://doi.org/10.1175/1520-0493(2004)132%3C1917:AARMMI%3E2.0.CO;2">doi:10.1175/1520-0493(2004)132&lt;1917:AARMMI&gt;2.0.CO;2</a>);
  VPM, Ventrice, Wheeler, Hendon, Schreck, Thorncroft &amp; Kiladis (2013, <i>Mon. Wea. Rev.</i> 141, 4197&ndash;4210,
  <a href="https://doi.org/10.1175/MWR-D-12-00327.1">doi:10.1175/MWR-D-12-00327.1</a>).</p>
  </template>
  <script src="/assets/mjo_phase.js" defer></script>
  </section>
"""
