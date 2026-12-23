"""
Regenerate /mjo.html: the multi-model phase diagram (models_section.py), the ECMWF successive-runs animator from the
archived RMM plots in assets/mjo/, and the impacts composites, on the shared stage viewer.

Run from the repo root (the GitHub Action does this after each forecast):
    python scripts/mjo/generate_page.py
"""

import json
import re
from datetime import datetime, UTC
from pathlib import Path

import sys as _sys

_sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "src")]
from models_section import (
    CSS as MODELS_CSS,
    load_status,
    models_section,
)  # the multi-model diagram and the ENSO-removed diagnosis

ASSETS = Path("assets/mjo")
OUT = Path("mjo.html")
MANIFEST = ASSETS / "rmm_manifest.json"
# the time-longitude chart (src/mjo_chi.py; AIFS-SUBS by src/vpm_forecast.py)
CHI = {
    "aifs": ("AIFS-ENS, 15 days", ASSETS / "chi_hov.webp"),
    "aifssubs": ("AIFS-SUBS, 46 days", Path("assets/aifssubs/aifssubs_mjo_chi_hov.webp")),
}
# its MJO band at every latitude, one figure an ensemble (src/mjo_chi_map.py; the extended runs by their own jobs)
CHI_MAPS = {
    "aifs": ("AIFS-ENS", ASSETS / "chi_map.webp"),
    "ifs": ("IFS-ENS", ASSETS / "chi_map_ifs.webp"),
    "gefs": ("GEFS", Path("assets/gefs/mjo_chi_map.webp")),
    "geps": ("GEPS", Path("assets/geps/mjo_chi_map.webp")),
    "aifssubs": ("AIFS-SUBS", Path("assets/aifssubs/aifssubs_mjo_chi_map.webp")),
}
# the extended runs' RMM wheels, drawn for the extended-range page by their own jobs
EXTENDED = {
    "geps": ("GEPS", Path("assets/geps/geps_mjo_phase.webp")),
    "gefs": ("GEFS", Path("assets/gefs/gefs_mjo_phase.webp")),
    "aifssubs": ("AIFS-SUBS", Path("assets/aifssubs/aifssubs_mjo_phase.webp")),
}
RE = re.compile(r"rmm_(\d{8})_(\d{2})z\.(webp|png)$")

NAV = """<nav>
  <a href="index.html" class="nav-name">Shawn Corvec</a>
  <ul class="nav-links">
    <li><a href="index.html">Home</a></li>
    <li><a href="resume.html">Resume</a></li>
    <li><a href="research.html">Research</a></li>
    <li><a href="mjo.html" class="active">MJO</a></li>
  </ul>
</nav>"""


def discover():
    """(date, hour, path) per cycle, newest first. Frames are WebP since 2026-10-16; a cycle still held as PNG is
    shown from that until it ages out, and the WebP wins where a re-plot left both."""
    by = {}
    for p in sorted(ASSETS.glob("rmm_*z.*"), key=lambda q: q.suffix != ".webp"):
        m = RE.search(p.name)
        if m:
            by.setdefault((m.group(1), m.group(2)), p)
    return [(d, h, p) for (d, h), p in sorted(by.items(), reverse=True)]


def label(date, hh):
    return f"{date[:4]}-{date[4:6]}-{date[6:8]} {hh}Z"


def write_manifest(items):
    """Animator manifest for the sst_anim viewer: successive RMM runs, oldest→newest
    (the slider then defaults to the latest). Frames live in assets/mjo/ → base=assets,
    region=mjo, so the viewer loads assets/mjo/<file>."""
    frames = [
        {"idx": i, "file": p.name, "date": f"{d[:4]}-{d[4:6]}-{d[6:8]}", "label": label(d, h)}
        for i, (d, h, p) in enumerate(reversed(items))
    ]
    manifest = {
        "ver": int(datetime.now(UTC).timestamp()),
        "days": len(frames),
        "regions": {
            "mjo": {"label": "AIFS-ENS RMM — successive forecast runs", "n_frames": len(frames), "frames": frames}
        },
    }
    MANIFEST.write_text(json.dumps(manifest))


IMPACTS_REF = Path("scripts/mjo/data/reference/mjo_impacts_site.json")


def impacts_section():
    """'MJO impacts by phase and season': CMIP6 and observed composites drawn by
    scripts/mjo/src/mjo_impacts_render.py (mjo-impacts.yml) from the committed reference. Empty until it exists.
    The CMIP6 composites lead (a far larger sample); the observed record is the comparison, and the "compare" view
    stacks the two all-phase strips of the same field / month / lag. How it is built (the index, the field filter,
    the model screen and the tests, with the reference's numbers) is in the page's guide, scripts/site/guides/mjo.html
    #mi: rebuild the reference, update that section with it. The sources sit in <template id="about-mi">, which the
    guide prints."""
    if not IMPACTS_REF.exists():
        return ""
    m = json.loads(IMPACTS_REF.read_text())
    opts_f = "".join(
        f'<option value="{k}">{lab}</option>'
        for k, lab in [
            ("tas_na", "2 m temperature · North America"),
            ("tas_sa", "2 m temperature · South America"),
            ("pr_na", "Precipitation (mm/day) · North America"),
            ("pr_sa", "Precipitation (mm/day) · South America"),
            ("prpct_na", "Precipitation (% of normal) · North America"),
            ("prpct_sa", "Precipitation (% of normal) · South America"),
            ("prsn_na", "Snowfall (mm of water) · North America"),
            ("prsnpct_na", "Snowfall (% of normal) · North America"),
            ("pr_band", "Precipitation (mm/day) · tropics"),
            ("prpct_band", "Precipitation (% of normal) · tropics"),
            ("u850_band", "850 hPa zonal wind · tropics"),
            ("chi_trop", "200 hPa velocity potential · 45°S–45°N"),
            ("z500_nh", "500 hPa height · Northern Hemisphere"),
            ("psl_nh", "Sea-level pressure · Northern Hemisphere"),
            ("u250_nh", "250 hPa zonal wind · Northern Hemisphere"),
        ]
    )
    n_mod = len(m.get("models", []))
    n_mem = sum(len(v) for v in m.get("members", {}).values())
    per = m.get("periods", [])

    def ismon(k):
        return k[:1] == "m" and k[1:].isdigit()

    # the ENSO-split seasons (key season_class) are reached through the ENSO menu, not listed as seasons
    seas = [(k, "Nov&ndash;Mar (NDJFM)" if k == "ndjfm" else lab) for k, lab in per if not ismon(k) and "_" not in k]
    split = any("_" in k for k, _ in per)
    mons = [(k, lab) for k, lab in per if ismon(k)]
    opts_m = (
        f'<optgroup label="Seasons">{"".join(f"<option value={k!r}>{lab}</option>" for k, lab in seas)}</optgroup>'
        + (
            f'<optgroup label="Single months (a third of the sample)">'
            f"{''.join(f'<option value={k!r}>{lab}</option>' for k, lab in mons)}</optgroup>"
            if mons
            else ""
        )
    )
    lw = m.get("lag_windows", {"0": [-2, 2], "10": [8, 12]})
    kw = m.get("kelvin", {}).get("bases", [])
    opts_c = '<option value="mjo">MJO phases</option>' + (
        '<option value="mjo3">MJO phases, three at a time</option>' if m.get("triples") else ""
    )
    opts_c += "".join(f'<option value="kw{b.lower()}">Kelvin waves crossing {b[:-1]}&deg;W</option>' for b in kw)

    def sg(v):
        return f"+{v}" if v > 0 else (f"&minus;{-v}" if v < 0 else "0")

    return f"""
  <section class="mi" id="mjo-impacts">
  <h2>MJO impacts by phase and season</h2>
  <p class="lede">{n_mod} CMIP6 models ({n_mem} members, 1979&ndash;2014), the observed record for comparison. Shaded only where the models agree; blank means no significant signal.</p>
  <div class="mi-ctl">
    <label>Composite <select id="mi-c">{opts_c}</select></label>
    <label>Field <select id="mi-f">{opts_f}</select></label>
    <label>Data <select id="mi-d"><option value="cmip6">CMIP6 ({n_mod} models)</option><option value="obs">Observed (for comparison)</option></select></label>
    <label>Season <select id="mi-m">{opts_m}</select></label>
    <label>Lag <select id="mi-l"><option value="10">Days {sg(lw["10"][0])} to {sg(lw["10"][1])} after the phase</option><option value="0">Same days ({sg(lw["0"][0])} to {sg(lw["0"][1])})</option></select></label>
    <label>View <select id="mi-v"><option value="strip">All eight panels</option><option value="loop">One phase at a time</option><option value="compare">CMIP6 above observed</option></select></label>
    {'<label>ENSO <select id="mi-e"><option value="all">All years</option><option value="nino">El Ni&ntilde;o</option><option value="neutral">Neutral</option><option value="nina">La Ni&ntilde;a</option></select></label>' if split else ""}
  </div>
  <iframe class="anim-embed mi-embed" id="mi-frame" title="MJO impact composites" loading="lazy"></iframe>
  <iframe class="anim-embed mi-embed" id="mi-frame2" title="MJO impact composites, observed" loading="lazy" hidden></iframe>
  <p class="chart-sources">Written by Claude, Anthropic&rsquo;s AI model, at the direction of <a href="/about.html">Shawn Corvec</a>, meteorologist. Not peer reviewed.</p>
  <template id="about-mi">
  <p class="chart-sources">CMIP6 historical daily fields (Eyring et al. 2016, <i>Geosci. Model Dev.</i> 9, 1937&ndash;1958;
CC&nbsp;BY&nbsp;4.0) via the Pangeo cloud archive (anonymous GCS) &middot; ERA5 2&nbsp;m temperature, 500&nbsp;hPa height, sea-level pressure,
winds, snowfall (ARCO-ERA5 on Google Cloud) and outgoing longwave radiation (Hersbach et al. 2020, <i>Q. J. R. Meteorol. Soc.</i> 146, 1999&ndash;2049; Copernicus C3S, CC&nbsp;BY&nbsp;4.0, contains
modified Copernicus Climate Change Service information 2026), 1979&ndash;2024 &middot; GPCP 1DD v1.3 daily precipitation
(Huffman et al. 2001, <i>J. Hydrometeor.</i> 2, 36&ndash;50; Adler et al. 2017, NOAA NCEI CDR,
<a href="https://doi.org/10.7289/V5RX998Z">doi:10.7289/V5RX998Z</a>), 1997&ndash;2024 &middot; RMM index: Wheeler &amp; Hendon
(2004, <i>Mon. Wea. Rev.</i> 132, 1917&ndash;1932), computed here from ERA5 &middot; FDR: Benjamini &amp; Hochberg
1995, <i>J. R. Stat. Soc. B</i> 57, 289&ndash;300 &middot; Kelvin-wave filter: Wheeler &amp; Kiladis (1999, <i>J. Atmos.
Sci.</i> 56, 374&ndash;399) &middot; static product, redrawn only when the analysis changes.</p>
  </template>
  </section>
  <script>
  (function () {{
    // the ENSO and Composite menus come last in the link, so one from before them (#mi/f/d/m/l/v) opens the same view
    var phone = matchMedia("(max-width: 640px)");
    var ids = ["mi-f", "mi-d", "mi-m", "mi-l", "mi-v", "mi-e", "mi-c"].filter(function (k) {{ return document.getElementById(k); }}), el = {{}};
    ids.forEach(function (k) {{ el[k] = document.getElementById(k); }});
    // default = #mi/tas_na/cmip6/djf/10/strip/all/mjo; a hash value that is not an option is ignored
    var defs = {{"mi-f": "tas_na", "mi-d": "cmip6", "mi-m": "djf", "mi-l": "10", "mi-v": "strip", "mi-e": "all", "mi-c": "mjo"}};
    var def = ids.map(function (k) {{ return defs[k]; }});
    function apply(h) {{
      ids.forEach(function (k, i) {{
        var v = h[i], ok = v && [].some.call(el[k].options, function (o) {{ return o.value === v; }});
        el[k].value = ok ? v : def[i];
      }});
    }}
    apply((location.hash.indexOf("#mi/") === 0) ? location.hash.slice(4).split("/") : []);
    var fr1 = document.getElementById("mi-frame"), fr2 = document.getElementById("mi-frame2");
    function src(rid) {{
      return "sst_anim.html?embed=1&base=assets/mjo/impacts/anim&manifest=mjo_impacts_manifest.json&region="
        + rid + "&regions=" + rid + "&start=0";
    }}
    function go(push) {{
      var c = el["mi-c"].value, kw = c.indexOf("kw") === 0;
      // Kelvin waves: the seasons only, all years, the days from the passage in place of a lag
      [].forEach.call(el["mi-m"].querySelectorAll("option"), function (o) {{ o.disabled = kw && /^m[0-9][0-9]$/.test(o.value); }});
      if (kw && el["mi-m"].selectedOptions[0].disabled) el["mi-m"].value = "djf";
      el["mi-l"].disabled = kw;
      var f = el["mi-f"].value, d = el["mi-d"].value, mo = el["mi-m"].value, l = ("0" + el["mi-l"].value).slice(-2);
      // ENSO splits the seasons only; a one-phase loop exists for single phases in all years only
      var e = el["mi-e"] ? el["mi-e"].value : "all", month = /^m[0-9][0-9]$/.test(mo);
      if (el["mi-e"]) {{
        el["mi-e"].disabled = month || kw;
        if (month || kw) e = el["mi-e"].value = "all";
      }}
      var noloop = (e !== "all") || c !== "mjo";
      el["mi-v"].querySelector("option[value=loop]").disabled = noloop;
      if (noloop && el["mi-v"].value === "loop") el["mi-v"].value = "strip";
      var v = el["mi-v"].value, stem = "mi_" + f + "_";
      var tail = kw ? "_" + mo + "_" + c : "_" + mo + (e !== "all" ? "_" + e : "") + "_l" + l + (c === "mjo3" ? "_t" : "");
      el["mi-d"].disabled = (v === "compare");
      var sx = phone.matches ? "_sp" : "_s";  // a phone gets the strip drawn for its width (fewer columns, larger type)
      if (v === "compare") {{
        fr1.src = src(stem + "cmip6" + tail + sx); fr2.src = src(stem + "obs" + tail + sx); fr2.hidden = false;
      }} else {{
        fr1.src = src(stem + d + tail + (v === "strip" ? sx : ""));
        if (!fr2.hidden) {{ fr2.hidden = true; fr2.removeAttribute("src"); }}
      }}
      if (push) history.replaceState(null, "", "#mi/" + ids.map(function (k) {{ return el[k].value; }}).join("/"));
    }}
    ids.forEach(function (k) {{ el[k].addEventListener("change", function () {{ go(true); }}); }});
    phone.addEventListener("change", function () {{ go(false); }});
    go(false);
    // a link to another view of this page (the site finder, a pasted #mi/... link) arrives as a hashchange
    addEventListener("hashchange", function () {{
      var h2 = (location.hash.indexOf("#mi/") === 0) ? location.hash.slice(4).split("/") : null;
      if (!h2 || h2.length < 5) return;
      apply(h2);                                 // same validation as on load: stale values fall back to the defaults
      go(false);
      var st = document.getElementById("stage"); if (st) st.scrollIntoView({{ block: "start" }});
    }});
  }})();
  </script>"""


def main():
    items = discover()
    updated = datetime.now(UTC).strftime("%Y-%m-%d %H:%MZ")

    # One figure at a time on the shared stage viewer (assets/stage.js): the successive-runs animator is a frame
    # product, the time-longitude chart an image; the multi-model diagram and the impacts sections mount whole, with
    # their own controls (the impacts keep their #mi/f/d/m/l/v hash: ownHash); every
    # figure's explanation is in the page's guide (scripts/site/guides/mjo.html). The old
    # anchors #mjo-clean / #mjo-impacts are kept as aliases.
    models, impacts = models_section(), impacts_section()
    # The standard RMM keeps a changing ENSO in it, so the successive-runs view opens with the ENSO-removed verdict.
    st = load_status() if models else None
    verdict = ""
    if st:
        try:
            from enso_rmm import raw_caption

            verdict = raw_caption(st) + " "
        except Exception as e:  # noqa: BLE001
            print(f"  WARNING: no ENSO-removed verdict ({type(e).__name__}: {e})", flush=True)

    if items:
        d, h, _p = items[0]
        write_manifest(items)
        # Animator only (with the slider) — no separate static hero image. The iframe auto-sizes
        # to fit the plot + slider via the sstAnimHeight postMessage listener below.
        body = f'  <p class="sub">Latest ECMWF init: <strong>{label(d, h)}</strong>.</p>\n'
    else:
        body = '<p class="empty">No forecasts yet — the first scheduled run will populate this page.</p>'

    fc_items = [["rmm", "ECMWF successive runs", "AIFS-ENS and IFS-ENS, run by run"]]
    ext = [[k, lab] for k, (lab, f) in EXTENDED.items() if f.exists()]
    if ext:
        fc_items.append(["ext", "Extended runs", "GEPS and GEFS to day 35, AIFS-SUBS to day 46"])
    maps = [[k, lab, str(f)] for k, (lab, f) in CHI_MAPS.items() if f.exists()]
    if maps:
        fc_items.insert(
            0,
            [
                "chimap",
                "MJO-filtered velocity potential anomalies",
                "where its upper-level divergence is, in each ensemble",
            ],
        )
    charts = [[k, lab, str(f)] for k, (lab, f) in CHI.items() if f.exists()]
    if charts:
        fc_items.insert(0, ["chi", "Time–longitude chart", "the MJO without the El Niño pattern, with its phase"])
    if models:
        fc_items.insert(0, ["models", "All ensembles", "AIFS-ENS, IFS-ENS, GEFS, GEPS and AIFS-SUBS on one diagram"])
    groups = [{"label": "Forecast", "items": fc_items}]
    if impacts:
        groups.append(
            {
                "label": "Impacts",
                "items": [["mi", "Impacts by phase and season", "CMIP6 and observed composites, and Kelvin waves"]],
            }
        )
    stage_spec = (
        "window.STAGE = { groups: " + json.dumps(groups) + ",\n"
        '  guide: "/guides/mjo.html",\n'
        '  aliases: { "mjo-clean": "models", "clean": "models", "mjo-models": "models", "mjo-impacts": "mi" },\n'
        "  products: {\n"
        '    rmm: { label: "AIFS-ENS and IFS-ENS RMM forecast (ENSO not removed), successive runs", about: "about-rmm",\n'
        '           frame: function () { return "sst_anim.html?embed=1&base=assets&manifest=mjo/rmm_manifest.json&region=mjo"; },\n'
        '           ratio: function () { return "1259/1210"; },\n'
        "           cap: function () { return "
        + json.dumps(
            verdict
            + "Drag the slider to step through successive forecast runs (oldest to latest) and watch the predicted"
            " MJO track evolve."
        )
        + "; } },\n"
        '    chi: { label: "MJO time–longitude chart: 200 hPa velocity potential without the El Niño pattern", about: "about-chi",\n'
        '           a: { label: "Ensemble", items: ' + json.dumps([c[:2] for c in charts]) + " },\n"
        "           img: function (a) { return "
        + json.dumps({k: f for k, _, f in charts})
        + '[a]; }, bust: "hourly" },\n'
        '    chimap: { label: "MJO-filtered velocity potential anomalies: 200 hPa, El Niño removed", about: "about-chimap",\n'
        '           a: { label: "Ensemble", items: ' + json.dumps([m[:2] for m in maps]) + " },\n"
        "           img: function (a) { return "
        + json.dumps({k: f for k, _, f in maps})
        + '[a]; }, bust: "hourly" },\n'
        '    ext: { label: "MJO forecast from the extended runs (RMM, ENSO removed)", about: false,\n'
        '           a: { label: "Model", items: ' + json.dumps(ext) + " },\n"
        "           img: function (a) { return "
        + json.dumps({k: str(f) for k, (_, f) in EXTENDED.items()})
        + '[a]; }, bust: "hourly",\n'
        '           cap: function () { return "From the extended runs on the <a href=\\"/subseasonal.html#mjo/phase\\">extended-range page</a>; '
        "each ellipse holds half of the members on its bead's day.\"; } },\n"
        '    models: { label: "MJO forecasts from the global ensembles", about: "about-models", dom: function () { return "mjo-models"; } },\n'
        '    mi: { label: "MJO impacts by phase and season", about: "about-mi", ownHash: true, dom: function () { return "mjo-impacts"; } }\n'
        "  }\n};"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MJO Forecast — AIFS-ENS, IFS-ENS, GEFS, GEPS and AIFS-SUBS | Shawn Corvec</title>
<meta name="description" content="MJO (RMM) forecasts from the AIFS-ENS, IFS-ENS, GEFS, GEPS and AIFS-SUBS ensembles on one phase diagram, standard or ENSO-removed, after Wheeler &amp; Hendon (2004).">
<meta name="robots" content="index, follow">
<meta property="og:title" content="MJO Forecast — five global ensembles">
<meta property="og:description" content="Real-time MJO (RMM) phase-space forecasts from the AIFS-ENS, IFS-ENS, GEFS, GEPS and AIFS-SUBS ensembles.">
<meta property="og:type" content="website">
<link rel="canonical" href="https://scorvec.com/mjo.html">\n<link rel="icon" href="/favicon.svg" type="image/svg+xml">\n<meta property="og:url" content="https://scorvec.com/mjo.html">
<meta property="og:image" content="https://scorvec.com/hero-supercell-1280.webp">
<meta name="twitter:card" content="summary_large_image">
<script type="application/ld+json">
{{
 "@context": "https://schema.org",
 "@type": "WebPage",
 "name": "MJO forecasts from the global ensembles",
 "url": "https://scorvec.com/mjo.html",
 "description": "Real-time Multivariate MJO (RMM) forecasts from the ECMWF AIFS-ENS and IFS-ENS, NOAA GEFS, ECCC GEPS and AIFS-SUBS ensembles on one phase diagram, after Wheeler & Hendon (2004).",
 "isPartOf": {{
  "@type": "WebSite",
  "name": "Shawn Corvec",
  "url": "https://scorvec.com/"
 }},
 "author": {{
  "@id": "https://scorvec.com/#person"
 }}
}}
</script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--ink); font-family: var(--sans);
         font-weight: 300; line-height: 1.6; }}
  nav {{ display: flex; align-items: center; justify-content: space-between;
        padding: 1.5rem 2rem; border-bottom: 1px solid var(--rule);
        max-width: 1500px; margin: 0 auto; }}
  .nav-name {{ font-family: var(--serif); font-size: 1.1rem; color: var(--ink);
              text-decoration: none; font-weight: 500; }}
  .nav-links {{ display: flex; gap: 1.8rem; list-style: none; }}
  .nav-links a {{ color: var(--muted); text-decoration: none; font-size: 0.875rem;
                 letter-spacing: 0.02em; }}
  .nav-links a:hover, .nav-links a.active {{ color: var(--ink); }}
  main {{ max-width: min(94vw, 2000px); margin: 0 auto; padding: 2.5rem 2rem 4rem; }}
  h1 {{ font-family: var(--serif); font-weight: 600; font-size: var(--t-h1);
       margin-bottom: 0.4rem; }}
  .lede {{ color: var(--muted); max-width: 70ch; margin-bottom: 2rem; }}
  .hero {{ text-align: center; margin: 0 auto 2.5rem; }}
  .hero img {{ width: 100%; max-width: min(72vh, 920px); height: auto;
              border: 1px solid var(--rule); border-radius: 6px; }}
  .hero figcaption {{ color: var(--muted); font-size: 0.9rem; margin-top: 0.6rem; }}
  h2 {{ font-family: var(--serif); font-weight: 500; font-size: 1.2rem;
       margin: 2rem 0 1rem; padding-bottom: 0.4rem; border-bottom: 1px solid var(--rule); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
          gap: 1rem; }}
  .thumb {{ text-decoration: none; color: var(--muted); font-size: 0.875rem;
           text-align: center; }}
  .thumb img {{ width: 100%; height: auto; border: 1px solid var(--rule);
               border-radius: 4px; transition: border-color .15s; }}
  .thumb:hover img {{ border-color: var(--accent); }}
  .thumb span {{ display: block; margin-top: 0.35rem; }}
  /* Plot is 1259×1140 + a ~70px control row; the animator caps it at 88% of the
     window height, so the width that fits is (88vh - 70px) × 1259/1140. */
  .anim-embed {{ width: 100%; max-width: min(100%, calc((88vh - 70px) * 1259 / 1140));
               margin: 0 auto; display: block;
               border: 1px solid var(--rule); border-radius: 6px; background: #0f0f0d;
               aspect-ratio: 1259 / 1210; max-height: 92vh; }}
  @media (max-width: 768px) {{ .anim-embed {{ aspect-ratio: 1259 / 1330; }} }}
  .meta {{ color: var(--muted); font-size: 0.875rem; margin-top: 2.5rem;
          border-top: 1px solid var(--rule); padding-top: 1rem; }}
  .empty {{ color: var(--muted); padding: 3rem 0; text-align: center; }}
  .mi-ctl {{ display: flex; flex-wrap: wrap; gap: 0.6rem 1.2rem; margin: 0.4rem 0 1rem; font-size: 0.9rem; }}
  .mi-ctl label {{ display: flex; flex-direction: column; gap: 0.2rem; color: var(--muted); max-width: 100%; }}
  .mi-ctl select {{ font: inherit; color: var(--ink); padding: 0.3rem 0.4rem; border: 1px solid var(--rule);
                   border-radius: 4px; background: #fff; max-width: 100%; }}
  .mi-embed {{ aspect-ratio: 1056 / 900; max-width: 100%; }}   /* not the RMM wheel's height-derived cap */
  .mi-embed + .mi-embed {{ margin-top: 0.8rem; }}
  .mi-embed[hidden] {{ display: none; }}
  .mi-ctl select:disabled {{ color: var(--muted); background: transparent; }}
  .chart-sources {{ color: var(--muted); font-size: 0.875rem; }}
  a {{ color: var(--accent); }}
  .page-header {{ margin-bottom: 1rem; }}
  .stage section h2 {{ margin-top: 0.2rem; }}
{MODELS_CSS}
</style>
<link rel="stylesheet" href="/assets/stage.css">
<link rel="stylesheet" href="/assets/lightbox.css">
<script src="/assets/lightbox.js" defer></script>
</head>
<body>
{NAV}
<main>
  <div class="page-header">
  <h1>MJO forecasts from the global ensembles</h1>
  {body}
  </div>
  <div class="ss-layout">
    <aside class="ss-rail" id="rail" aria-label="Figures"></aside>
    <section class="ss-main">
      <div class="crumb"><div class="path" id="crumb"></div>
        <div class="nav"><button type="button" id="prevBtn" title="previous (←)">&larr; prev</button><button type="button" id="nextBtn" title="next (→)">next &rarr;</button></div></div>
      <div class="opts"><div class="controls" id="opts-a"></div><div class="controls" id="opts-b"></div><div class="controls" id="opts-c"></div></div>
      <div class="stage" id="stage"></div>
      <p class="cap" id="cap"></p>
      <div id="about"></div>
    </section>
  </div>
  <div class="lightbox" id="lightbox"><img alt=""></div>
  <div class="dom-holder">
{models}
{impacts}
  </div>
  <template id="about-rmm">
  <p class="chart-sources">Updated {updated} · Auto-generated from the AIFS-ENS and IFS-ENS open data, &copy;&nbsp;2026 European Centre for Medium-Range Weather Forecasts (ECMWF), source <a href="https://www.ecmwf.int">www.ecmwf.int</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC&nbsp;BY&nbsp;4.0</a>, modified; ECMWF does not accept any liability for errors or omissions in the data, their availability, or any loss or damage arising from their use.
  Methodology: NOAA CPC / Wheeler &amp; Hendon (2004), EOFs from NOAA OLR +
  NCEP wind with the 120-day low-frequency filter removed; pseudo-OLR from
  &minus;standardized daily precip vs an ERA5 1991&ndash;2020 band climatology.</p>
  </template>
  <template id="about-chi">
  <p class="chart-sources">Updated {updated} · Auto-generated from the AIFS-ENS open data, &copy;&nbsp;2026 European Centre for Medium-Range Weather Forecasts (ECMWF), source <a href="https://www.ecmwf.int">www.ecmwf.int</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC&nbsp;BY&nbsp;4.0</a>, modified; ECMWF does not accept any liability for errors or omissions in the data, their availability, or any loss or damage arising from their use.
  ECMWF AIFS-SUBS v0.1 (beta; model weights under CC&nbsp;BY&nbsp;4.0), run for this site from ECMWF open-data analyses and not an ECMWF forecast.
  ERA5 1991&ndash;2020 (Hersbach et al. 2020; contains modified Copernicus Climate Change Service information 2026); NOAA OISST v2.1;
  the observed RMM behind the phase patterns computed here from ERA5 after Wheeler &amp; Hendon (2004); wave bands after
  Wheeler &amp; Kiladis (1999).</p>
  </template>
  <template id="about-chimap">
  <p class="chart-sources">Updated {updated} · Auto-generated from the AIFS-ENS and IFS-ENS open data, &copy;&nbsp;2026 European Centre for Medium-Range Weather Forecasts (ECMWF), source <a href="https://www.ecmwf.int">www.ecmwf.int</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC&nbsp;BY&nbsp;4.0</a>, modified; ECMWF does not accept any liability for errors or omissions in the data, their availability, or any loss or damage arising from their use.
  Data Source: Environment and Climate Change Canada, GEPS extended ensemble (MSC Datamart), under the <a href="https://eccc-msc.github.io/open-data/licence/readme_en/">ECCC Data Servers End-use Licence</a>, and its GEPS8 hindcast 2001&ndash;2020; NOAA GEFSv12 and its reforecast 2000&ndash;2019 (NOAA Open Data Dissemination).
  ECMWF AIFS-SUBS v0.1 (beta; model weights under CC&nbsp;BY&nbsp;4.0), run for this site from ECMWF open-data analyses and not an ECMWF forecast.
  ERA5 1991&ndash;2020 (Hersbach et al. 2020; contains modified Copernicus Climate Change Service information 2026); NOAA OISST v2.1;
  the observed RMM behind the phase patterns computed here from ERA5 after Wheeler &amp; Hendon (2004); wave bands after
  Wheeler &amp; Kiladis (1999).</p>
  </template>
  <p class="meta">Updated {updated}</p>
</main>
<script>
{stage_spec}
</script>
<script src="/assets/stage.js" defer></script>
<script>
  // Size the animator iframe to its exact content height (plot + slider) so the slider is
  // never clipped — sst_anim.html posts its height; we match it and drop the fixed aspect-ratio.
  addEventListener('message', function (e) {{
    var d = e.data; if (!d || d.type !== 'sstAnimHeight') return;
    var fr = document.querySelectorAll('iframe.anim-embed');
    for (var i = 0; i < fr.length; i++) {{
      if (fr[i].contentWindow === e.source) {{
        fr[i].style.height = d.h + 'px'; fr[i].style.aspectRatio = 'auto'; fr[i].style.maxHeight = 'none';
        fr[i].style.maxWidth = d.w ? d.w + 'px' : '';   // hug the height-capped plot (see sst.html)
      }}
    }}
  }});
  addEventListener('resize', function () {{
    var fr = document.querySelectorAll('iframe.anim-embed');
    for (var i = 0; i < fr.length; i++) fr[i].style.maxWidth = '';
  }});
</script>
</body>
</html>
"""
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(items)} plot(s); latest {label(*[items[0][0], items[0][1]]) if items else 'none'})")
    # The template above carries a placeholder nav; the shared header/tabs/footer live in
    # scripts/site/apply_chrome.py and must be stamped after every regeneration, or the
    # page ships with the stale nav.
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "apply_chrome", Path(__file__).resolve().parents[1] / "site" / "apply_chrome.py"
        )
        chrome = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(chrome)
        chrome.stamp_all(only=[str(OUT)], quiet=True)
    except Exception as e:  # noqa: BLE001
        print(f"  WARNING: site chrome not applied ({e!r}) — run scripts/site/apply_chrome.py", flush=True)


if __name__ == "__main__":
    main()
