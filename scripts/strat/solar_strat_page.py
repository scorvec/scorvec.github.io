#!/usr/bin/env python3
"""Write the static study page scorvec.com/solar-strat.html ("Solar cycle influence on stratospheric dynamics").

Every number and chart is read from studies/solar-strat/solar_strat.json, which solar-strat.yml commits after the
tests (solar_strat.py site); none is typed by hand, and each sentence about significance is chosen by the result.
The cartoons and charts are inline SVG (solar_strat_figs.py); the maps and the latitude-level and month-level grids
are pictures the same job drew beside the results file (solar_strat_maps.py).

    python scripts/strat/solar_strat_page.py --site .
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solar_strat_figs as F

URL = "https://scorvec.com/solar-strat.html"
CARD = "https://scorvec.com/studies/solar-strat/card.webp"  # the cartoon of the routes, for link previews
TITLE = "The solar cycle and the polar vortex"
H1 = "The solar cycle and the polar vortex: no influence detected in {n} winters"  # n: the vortex test's winters
DESC = (
    "The three routes proposed from the Sun to the winter stratosphere, each tested on observations: ultraviolet "
    "and ozone, particle storms and polar ozone, and the solar cycle acting through the QBO. A small ozone signal in "
    "the satellite record from 1970, and nothing detectable in the polar vortex."
)
PUBLISHED = "2026-12-01"  # the page's first version; a later results file dates its revision
COUNT = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
ALPHA = 0.05
EARLY = 1986  # the QBO claim (1988) rests on winters up to 1986/87; the later ones test it
MONTHS = [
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

STYLE = """
  body { background: var(--bg); color: var(--ink); margin: 0; }
  .study { font-size: clamp(1.08rem, 0.94rem + 0.36vw, 1.7rem); max-width: clamp(46rem, 22rem + 42vw, 100rem);
           margin: 0 auto; padding: 2.2rem clamp(1rem, 4vw, 3rem) 3.5rem; }   /* text and column both grow with the window: 20 px on a 960 px column at 1440 px, 22 px on 1160 px at 1920, 24 px on 1430 px at 2560 */
  .study p, .study li { line-height: 1.6; }
  .study a { color: var(--accent); text-underline-offset: 0.2em; }
  .study h1 { text-align: left; margin: 0 0 0.8rem; }
  .study .dek { font-size: 1.18em; line-height: 1.5; color: var(--ink2); margin: 0 0 1.8rem; max-width: none; }
  .study h2 { display: flex; gap: 0.7rem; align-items: baseline; text-align: left; margin: 3.4rem 0 1rem;
              padding-top: 1.5rem; border-top: 1px solid var(--edge); font-size: 1.5em; }
  .study h2 .n { flex: none; font-family: var(--f-sans); font-weight: 700; font-size: 0.62em; color: #fff; background: var(--accent);
                 width: 1.9em; height: 1.9em; border-radius: 50%; display: grid; place-items: center; transform: translateY(-0.12em); }
  .study h3 { margin: 2rem 0 0.5rem; text-align: left; font-size: 1.08em; }
  .study h2, .study h3 { scroll-margin-top: 5rem; }   /* clear of the site's fixed header */
  figure { margin: 1.8rem 0 2rem; }
  .study figcaption { color: var(--muted); font-size: 0.86em; line-height: 1.5; margin-top: 0.6rem; }
  .study svg { display: block; width: 100%; height: auto; font-family: inherit; }
  .art-narrow { display: none; }   /* a wide drawing's phone form: the same drawing in parts, or drawn narrower */
  @media (max-width: 600px) {
    .art-wide { display: none; }
    .art-narrow { display: block; }
    .art-narrow svg + svg { margin-top: 0.4rem; }
  }
  .panels { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; align-items: start; }
  .panel { background: var(--paper); border: 1px solid var(--rule); border-radius: 10px; padding: 0.8rem 0.7rem 0.4rem; }
  .panel.pic { padding: 0; border: none; background: none; }
  .panel.shot { padding: 0; overflow: hidden; }   /* a picture drawn by the study's job, on the same ground */
  .panel.shot img { display: block; width: 100%; height: auto; }
  .panel.solo { max-width: 38rem; margin-inline: auto; }   /* one chart alone: no wider than a pair's would be */
  .split { display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap: 1.8rem; align-items: center; margin: 1rem 0 1.4rem; }
  .split > div > p:first-child { margin-top: 0; }
  .split figure { margin: 0; }
  .keys { list-style: none; padding: 0; margin: 0.9rem 0 0; display: grid; grid-template-columns: repeat(auto-fit, minmax(16rem, 1fr)); gap: 0.6rem 1.4rem; }
  .keys li { display: flex; gap: 0.6rem; align-items: baseline; margin: 0; line-height: 1.45; font-size: 0.92em; }
  .keys b.n, .route .n { flex: none; font-weight: 700; font-size: 0.82em; color: #fff; background: var(--ink); width: 1.7em; height: 1.7em;
                         border-radius: 50%; display: inline-grid; place-items: center; }
  .routes { display: grid; grid-template-columns: repeat(auto-fit, minmax(17rem, 1fr)); gap: 1rem; margin: 1.4rem 0; }
  .route { background: var(--panel); border: 1px solid var(--edge); border-radius: 12px; padding: 1.1rem 1.2rem 0.6rem; }
  .route h3 { display: flex; gap: 0.6rem; align-items: center; margin: 0 0 0.5rem; font-size: 1.1em; }
  .route p { margin: 0 0 0.8rem; font-size: 0.94em; line-height: 1.5; color: var(--ink2); }
  .route ul { list-style: none; padding: 0; margin: 0; }
  .route li { margin: 0; padding: 0.7rem 0; border-top: 1px solid var(--rule); font-size: 0.94em; line-height: 1.4; }
  .route li a { color: inherit; }
  .chip { display: inline-flex; gap: 0.4em; align-items: center; margin-top: 0.35rem; padding: 0.16em 0.7em 0.16em 0.55em; border-radius: 99px;
          font-size: 0.9em; font-weight: 600; border: 1.5px solid var(--edge); background: var(--bg); color: var(--ink); }
  .chip svg { width: 0.95em; height: 0.95em; flex: none; }
  .chip.yes { background: var(--accent); border-color: var(--accent); color: #fff; }
  .chip.part { background: var(--accent-light); border-color: var(--accent); }
  .chip + .lim { display: block; color: var(--muted); font-size: 0.92em; margin-top: 0.25rem; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr)); gap: 1rem; margin: 1.6rem 0; }
  .stat { border-left: 4px solid var(--accent); padding: 0.1rem 0 0.1rem 1rem; }
  .stat b { display: block; font-family: var(--f-serif); font-weight: 600; font-size: 2.1em; line-height: 1.1; }
  .stat span { display: block; color: var(--ink2); font-size: 0.92em; line-height: 1.4; margin-top: 0.3rem; }
  .result { background: var(--panel); border: 1px solid var(--rule); border-left: 4px solid var(--accent); border-radius: 0 8px 8px 0;
            padding: 0.9rem 1.2rem; margin: 1.4rem 0; }
  .result p { margin: 0; }
  .result ul { margin: 0.5rem 0; }
  .result ul + p { margin-top: 0.5rem; }
  .result table.why { margin: 0.8rem 0 0.4rem; }
  table.why td { white-space: normal; }
  details.nums { margin: 1rem 0 0; }
  details.nums summary { cursor: pointer; color: var(--accent); font-weight: 600; font-size: 0.94em; width: max-content; }
  .tw { overflow-x: auto; margin: 0.8rem 0 0; }
  table.res { border-collapse: collapse; width: 100%; font-size: 0.86em; font-variant-numeric: tabular-nums; }
  table.res th, table.res td { padding: 0.4rem 0.6rem; border-bottom: 1px solid var(--rule); text-align: right; }
  table.res td { white-space: nowrap; }
  table.res th:first-child, table.res td:first-child { text-align: left; }
  table.res thead th { border-bottom: 2px solid var(--ink); vertical-align: bottom; line-height: 1.3; }
  .ai-note { font-size: 0.9em; line-height: 1.5; margin: 2.2rem 0 0; padding: 0.65rem 0.95rem; background: var(--accent-light);
             border-left: 3px solid var(--accent); border-radius: 0 4px 4px 0; }
  .byline { color: var(--muted); font-size: 0.92em; margin-top: 2.2rem; }
  .small { font-size: 0.92em; }
  ol.refs { list-style: none; padding: 0; margin: 0; font-size: 0.9em; }
  ol.refs li { margin: 0 0 0.7em; padding-left: 1.6em; text-indent: -1.6em; line-height: 1.5; overflow-wrap: anywhere; scroll-margin-top: 5rem; }
  ol.refs li:target { background: var(--accent-light); }
  @media (max-width: 760px) {
    .study { padding: 1.2rem 1rem 2.5rem; }
    .split, .panels { grid-template-columns: minmax(0, 1fr); gap: 1rem; }
    .panel { padding: 0.6rem 0.3rem 0.3rem; }
    .study h2 { margin-top: 2.6rem; }
  }
  @media (max-width: 600px) {   /* no sideways scrolling: a table row is its label on one line, its values under it */
    .tw { overflow-x: visible; }
    table.res, table.res thead, table.res tbody { display: block; }
    table.res tr { display: flex; flex-wrap: wrap; border-bottom: 1px solid var(--rule); }
    table.res thead tr { border-bottom: 2px solid var(--ink); align-items: flex-end; }
    table.res th, table.res td { flex: 1 1 0; min-width: 0; white-space: normal; border-bottom: none; padding: 0.15rem 0.25rem 0.3rem; text-align: left; }
    table.res th:first-child, table.res td:first-child { flex: 0 0 100%; font-weight: 600; padding-bottom: 0; }
    table.res thead th { border-bottom: none; }
  }
"""

# The bibliography: key -> (the in-text label, the entry, its DOI or address). Each entry's details were checked
# against its DOI record.
REFS = {
    "anstey14": ("Anstey and Shepherd 2014", "Anstey, J. A. and Shepherd, T. G. (2014). High-latitude influence of the quasi-biennial oscillation. <i>Q. J. R. Meteorol. Soc.</i>, 140(678), 1&ndash;21.", "10.1002/qj.2132"),
    "baldwin01": ("Baldwin et al. 2001", "Baldwin, M. P., Gray, L. J., Dunkerton, T. J., and 12 co-authors (2001). The quasi-biennial oscillation. <i>Rev. Geophys.</i>, 39(2), 179&ndash;229.", "10.1029/1999RG000073"),
    "bh95": ("Benjamini and Hochberg 1995", "Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. <i>J. R. Stat. Soc. B</i>, 57(1), 289&ndash;300.", "10.1111/j.2517-6161.1995.tb02031.x"),
    "butchart14": ("Butchart 2014", "Butchart, N. (2014). The Brewer-Dobson circulation. <i>Rev. Geophys.</i>, 52(2), 157&ndash;184.", "10.1002/2013RG000448"),
    "camp07": ("Camp and Tung 2007", "Camp, C. D. and Tung, K. K. (2007). The influence of the solar cycle and QBO on the late-winter stratospheric polar vortex. <i>J. Atmos. Sci.</i>, 64(4), 1267&ndash;1283.", "10.1175/JAS3883.1"),
    "chiodo19": ("Chiodo et al. 2019", "Chiodo, G., Oehrlein, J., Polvani, L. M., Fyfe, J. C. and Smith, A. K. (2019). Insignificant influence of the 11-year solar cycle on the North Atlantic Oscillation. <i>Nat. Geosci.</i>, 12(2), 94&ndash;99.", "10.1038/s41561-018-0293-3"),
    "cpc": ("NOAA Climate Prediction Center", "NOAA Climate Prediction Center. Oceanic Ni&ntilde;o Index (ERSST, three-month running means).", "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"),
    "charlton07": ("Charlton and Polvani 2007", "Charlton, A. J. and Polvani, L. M. (2007). A new look at stratospheric sudden warmings. Part I: climatology and modeling benchmarks. <i>J. Climate</i>, 20(3), 449&ndash;469.", "10.1175/JCLI3996.1"),
    "damiani16": ("Damiani et al. 2016", "Damiani, A., Funke, B., L&oacute;pez Puertas, M., Santee, M. L., and 2 co-authors (2016). Energetic particle precipitation: a major driver of the ozone budget in the Antarctic upper stratosphere. <i>Geophys. Res. Lett.</i>, 43(7), 3554&ndash;3562.", "10.1002/2016GL068279"),
    "ebisuzaki97": ("Ebisuzaki 1997", "Ebisuzaki, W. (1997). A method to estimate the statistical significance of a correlation when the data are serially correlated. <i>J. Climate</i>, 10(9), 2147&ndash;2153.", "10.1175/1520-0442(1997)010<2147:AMTETS>2.0.CO;2"),
    "frith14": ("Frith et al. 2014", "Frith, S. M., Kramarova, N. A., Stolarski, R. S., McPeters, R. D., Bhartia, P. K. and Labow, G. J. (2014). Recent changes in total column ozone based on the SBUV Version 8.6 Merged Ozone Data Set. <i>J. Geophys. Res. Atmos.</i>, 119(16), 9735&ndash;9751.", "10.1002/2014JD021889"),
    "frith20": ("Frith et al. 2020", "Frith, S. M., Bhartia, P. K., Oman, L. D., Kramarova, N. A., and 2 co-authors (2020). Model-based climatology of diurnal variability in stratospheric ozone as a data analysis tool. <i>Atmos. Meas. Tech.</i>, 13(5), 2733&ndash;2749.", "10.5194/amt-13-2733-2020"),
    "fytterer15": ("Fytterer et al. 2015", "Fytterer, T., Mlynczak, M. G., Nieder, H., P&eacute;rot, K., Sinnhuber, M., Stiller, G. and Urban, J. (2015). Energetic particle induced intra-seasonal variability of ozone inside the Antarctic polar vortex observed in satellite data. <i>Atmos. Chem. Phys.</i>, 15(6), 3327&ndash;3338.", "10.5194/acp-15-3327-2015"),
    "funke14": ("Funke et al. 2014", "Funke, B., L&oacute;pez-Puertas, M., Stiller, G. P. and von Clarmann, T. (2014). Mesospheric and stratospheric NO<sub>y</sub> produced by energetic particle precipitation during 2002&ndash;2012. <i>J. Geophys. Res. Atmos.</i>, 119(7), 4429&ndash;4446.", "10.1002/2013JD021404"),
    "gelaro17": ("Gelaro et al. 2017", "Gelaro, R., McCarty, W., Su&aacute;rez, M. J., and 28 co-authors (2017). The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2). <i>J. Climate</i>, 30(14), 5419&ndash;5454.", "10.1175/JCLI-D-16-0758.1"),
    "gmao15": ("GMAO 2015", "Global Modeling and Assimilation Office (2015). MERRA-2 inst3_3d_asm_Np: 3d, 3-hourly, instantaneous, pressure-level, assimilated meteorological fields V5.12.4 [dataset]. NASA Goddard Earth Sciences Data and Information Services Center.", "10.5067/QBZ6MG944HW0"),
    "gray13": ("Gray et al. 2013", "Gray, L. J., Scaife, A. A., Mitchell, D. M., Osprey, S., and 6 co-authors (2013). A lagged response to the 11 year solar cycle in observed winter Atlantic/European weather patterns. <i>J. Geophys. Res. Atmos.</i>, 118(24), 13,405&ndash;13,420.", "10.1002/2013JD020062"),
    "gray10": ("Gray et al. 2010", "Gray, L. J., Beer, J., Geller, M., Haigh, J. D., and 11 co-authors (2010). Solar influences on climate. <i>Rev. Geophys.</i>, 48(4), RG4001.", "10.1029/2009RG000282"),
    "haigh94": ("Haigh 1994", "Haigh, J. D. (1994). The role of stratospheric ozone in modulating the solar radiative forcing of climate. <i>Nature</i>, 370(6490), 544&ndash;546.", "10.1038/370544a0"),
    "haigh96": ("Haigh 1996", "Haigh, J. D. (1996). The impact of solar variability on climate. <i>Science</i>, 272(5264), 981&ndash;984.", "10.1126/science.272.5264.981"),
    "hersbach20": ("Hersbach et al. 2020", "Hersbach, H., Bell, B., Berrisford, P., and 40 co-authors (2020). The ERA5 global reanalysis. <i>Q. J. R. Meteorol. Soc.</i>, 146(730), 1999&ndash;2049.", "10.1002/qj.3803"),
    "holm79": ("Holm 1979", "Holm, S. (1979). A simple sequentially rejective multiple test procedure. <i>Scand. J. Stat.</i>, 6(2), 65&ndash;70.", ""),
    "holton80": ("Holton and Tan 1980", "Holton, J. R. and Tan, H.-C. (1980). The influence of the equatorial quasi-biennial oscillation on the global circulation at 50 mb. <i>J. Atmos. Sci.</i>, 37(10), 2200&ndash;2208.", "10.1175/1520-0469(1980)037<2200:TIOTEQ>2.0.CO;2"),
    "kodera02": ("Kodera and Kuroda 2002", "Kodera, K. and Kuroda, Y. (2002). Dynamical response to the solar cycle. <i>J. Geophys. Res. Atmos.</i>, 107(D24), 4749.", "10.1029/2002JD002224"),
    "labitzke06": ("Labitzke et al. 2006", "Labitzke, K., Kunze, M. and Br&ouml;nnimann, S. (2006). Sunspots, the QBO and the stratosphere in the North Polar Region &ndash; 20 years later. <i>Meteorol. Z.</i>, 15(3), 355&ndash;363.", "10.1127/0941-2948/2006/0136"),
    "labitzke87": ("Labitzke 1987", "Labitzke, K. (1987). Sunspots, the QBO, and the stratospheric temperature in the north polar region. <i>Geophys. Res. Lett.</i>, 14(5), 535&ndash;537.", "10.1029/GL014i005p00535"),
    "labitzke88": ("Labitzke and van Loon 1988", "Labitzke, K. and van Loon, H. (1988). Associations between the 11-year solar cycle, the QBO and the atmosphere. Part I: the troposphere and stratosphere in the northern hemisphere in winter. <i>J. Atmos. Terr. Phys.</i>, 50(3), 197&ndash;206.", "10.1016/0021-9169(88)90068-2"),
    "matzka21": ("Matzka et al. 2021", "Matzka, J., Stolle, C., Yamazaki, Y., Bronkalla, O. and Morschhauser, A. (2021). The geomagnetic Kp index and derived indices of geomagnetic activity. <i>Space Weather</i>, 19(5), e2020SW002641.", "10.1029/2020SW002641"),
    "maycock16": ("Maycock et al. 2016", "Maycock, A. C., Matthes, K., Tegtmeier, S., Thi&eacute;blemont, R. and Hood, L. (2016). The representation of solar cycle signals in stratospheric ozone &ndash; Part 1: a comparison of recently updated satellite observations. <i>Atmos. Chem. Phys.</i>, 16(15), 10021&ndash;10043.", "10.5194/acp-16-10021-2016"),
    "meehl09": ("Meehl et al. 2009", "Meehl, G. A., Arblaster, J. M., Matthes, K., Sassi, F. and van Loon, H. (2009). Amplifying the Pacific climate system response to a small 11-year solar cycle forcing. <i>Science</i>, 325(5944), 1114&ndash;1118.", "10.1126/science.1172872"),
    "mitchell15": ("Mitchell et al. 2015", "Mitchell, D. M., Misios, S., Gray, L. J., Tourpali, K., and 8 co-authors (2015). Solar signals in CMIP-5 simulations: the stratospheric pathway. <i>Q. J. R. Meteorol. Soc.</i>, 141(691), 2390&ndash;2403.", "10.1002/qj.2530"),
    "randall07": ("Randall et al. 2007", "Randall, C. E., Harvey, V. L., Singleton, C. S., Bailey, S. M., and 4 co-authors (2007). Energetic particle precipitation effects on the Southern Hemisphere stratosphere in 1992&ndash;2005. <i>J. Geophys. Res. Atmos.</i>, 112(D8).", "10.1029/2006JD007696"),
    "randall09": ("Randall et al. 2009", "Randall, C. E., Harvey, V. L., Siskind, D. E., France, J., and 3 co-authors (2009). NO<sub>x</sub> descent in the Arctic middle atmosphere in early 2009. <i>Geophys. Res. Lett.</i>, 36(18).", "10.1029/2009GL039706"),
    "salminen19": ("Salminen et al. 2019", "Salminen, A., Asikainen, T., Maliniemi, V. and Mursula, K. (2019). Effect of energetic electron precipitation on the northern polar vortex: explaining the QBO modulation via control of meridional circulation. <i>J. Geophys. Res. Atmos.</i>, 124(11), 5807&ndash;5821.", "10.1029/2018JD029296"),
    "scaife13": ("Scaife et al. 2013", "Scaife, A. A., Ineson, S., Knight, J. R., Gray, L., Kodera, K. and Smith, D. M. (2013). A mechanism for lagged North Atlantic climate response to solar variability. <i>Geophys. Res. Lett.</i>, 40(2), 434&ndash;439.", "10.1002/grl.50099"),
    "schwartz21": ("Schwartz et al. 2021", "Schwartz, M., Froidevaux, L., Livesey, N., Read, W. and Fuller, R. (2021). MLS/Aura Level 3 monthly binned ozone (O<sub>3</sub>) mixing ratio on assorted grids V005 [dataset]. NASA Goddard Earth Sciences Data and Information Services Center.", "10.5067/AURA/MLS/DATA/3546"),
    "seppala13": ("Sepp&auml;l&auml; et al. 2013", "Sepp&auml;l&auml;, A., Lu, H., Clilverd, M. A. and Rodger, C. J. (2013). Geomagnetic activity signatures in wintertime stratosphere wind, temperature, and wave response. <i>J. Geophys. Res. Atmos.</i>, 118(5), 2169&ndash;2183.", "10.1002/jgrd.50236"),
    "simpson09": ("Simpson et al. 2009", "Simpson, I. R., Blackburn, M. and Haigh, J. D. (2009). The role of eddies in driving the tropospheric response to stratospheric heating perturbations. <i>J. Atmos. Sci.</i>, 66(5), 1347&ndash;1365.", "10.1175/2008JAS2758.1"),
    "tapping13": ("Tapping 2013", "Tapping, K. F. (2013). The 10.7 cm solar radio flux (F<sub>10.7</sub>). <i>Space Weather</i>, 11(7), 394&ndash;406.", "10.1002/swe.20064"),
    "ziemke21": ("Ziemke et al. 2021", "Ziemke, J. R., Labow, G. J., Kramarova, N. A., McPeters, R. D., and 4 co-authors (2021). A global ozone profile climatology for satellite retrieval algorithms based on Aura MLS measurements and the MERRA-2 GMI simulation. <i>Atmos. Meas. Tech.</i>, 14(10), 6407&ndash;6418.", "10.5194/amt-14-6407-2021"),
}  # fmt: skip
CITED: set = set()


def cite(*keys: str) -> str:
    """The in-text citation of one or more references, each linked to its entry."""
    CITED.update(keys)
    return "; ".join(f'<a href="#ref-{k}">{REFS[k][0]}</a>' for k in keys)


def bibliography() -> str:
    """The entries cited on the page, in alphabetical order; fails on an entry nothing cites."""
    if unused := set(REFS) - CITED:
        raise SystemExit(f"references never cited: {sorted(unused)}")
    out = []
    for k in sorted(REFS, key=lambda k: REFS[k][1].lower()):
        _, entry, where = REFS[k]
        url = where if where.startswith("http") else "https://doi.org/" + where.replace("<", "%3C").replace(">", "%3E")
        link = (
            f' <a href="{url}">{"doi:" + where.replace("<", "&lt;").replace(">", "&gt;") if not where.startswith("http") else "cpc.ncep.noaa.gov"}</a>'
            if where
            else ""
        )
        out.append(f'<li id="ref-{k}">{entry}{link}</li>')
    return '<ol class="refs">' + "".join(out) + "</ol>"


TICK = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3.2 3.2L13 5" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
CROSS = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></svg>'
HALF = '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 2a6 6 0 0 1 0 12z" fill="currentColor"/></svg>'


def num(x: float, d: int = 1, sign: bool = True) -> str:
    s = f"{abs(x):.{d}f}"
    return ("−" if x < 0 else "+" if sign else "") + s


def pval(p: float) -> str:
    return "p&nbsp;&lt;&nbsp;0.001" if p < 0.001 else f"p&nbsp;=&nbsp;{p:.3f}" if p < 0.1 else f"p&nbsp;=&nbsp;{p:.2f}"


def t95(dof: int) -> float:
    """The 95% multiplier of Student's t on `dof` degrees of freedom: the winters less the terms of the fit."""
    return float(stats.t.ppf(0.975, dof))


def dated(day: str) -> str:
    """ "2026-12-01" as "1 December 2026"."""
    return f"{int(day[8:10])} {MONTHS[int(day[5:7]) - 1]} {day[:4]}"


def limit(beta: float, half: float) -> float:
    """The largest size a 95% interval of half-width `half` still allows."""
    return max(abs(beta - half), abs(beta + half))


def span(lo: float, hi: float, d: int = 1) -> str:
    """An interval in words: "−3.9 to +6.2"."""
    return f"{num(lo, d)} to {num(hi, d)}"


def holm(p: list) -> list:
    """Holm-adjusted p values."""
    o = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * np.asarray(p, float)[o]))
    out = np.empty(len(p))
    out[o] = adj
    return out.tolist()


def cycle_swings(flux: list) -> list:
    """The rise of each solar cycle in a yearly flux series: every maximum (the highest value within four years either
    side) less the minimum before it, or after it for a cycle that opens the record."""
    f = np.asarray(flux, float)
    peak = [i for i in range(len(f)) if f[i] == f[max(0, i - 4) : i + 5].max()]
    low = [i for i in range(len(f)) if f[i] == f[max(0, i - 4) : i + 5].min()]
    out = []
    for i in peak:
        before, after = [k for k in low if k < i], [k for k in low if k > i]
        if before or after:
            out.append(float(f[i] - f[before[-1] if before else after[0]]))
    return out


def axis(reach: float) -> tuple:
    """A symmetric axis that holds `reach`: (its limit, five ticks)."""
    lim = next((v for v in (0.5, 1, 2, 4, 6, 8, 10, 12, 16, 20, 30, 40) if v >= reach), reach)
    return lim, [-lim, -lim / 2, 0, lim / 2, lim]


def fisher(r: float, n: int) -> tuple:
    """The 95% interval of a correlation r over n pairs."""
    lo, hi = np.tanh(np.arctanh(r) + np.array([-1.96, 1.96]) / np.sqrt(n - 3))
    return float(lo), float(hi)


def chip(kind: str, s: str, lim: str = "") -> str:
    icon = {"yes": TICK, "no": CROSS, "part": HALF}[kind]
    return f'<span class="chip {kind}">{icon}{s}</span>' + (f'<span class="lim">{lim}</span>' if lim else "")


def figure(panels: list, cap: str) -> str:
    """A row of chart panels over one caption; a cartoon's panel carries no frame."""
    kinds = (" pic" if "cartoon" in p[:60] else " shot" if p.startswith("<img") else "" for p in panels)
    cells = "".join(f'<div class="panel{k}">{p}</div>' for k, p in zip(kinds, panels))
    return f'<figure><div class="panels">{cells}</div><figcaption>{cap}</figcaption></figure>'


def shot(entry: dict, alt: str) -> str:
    """One of the pictures the study's job drew (solar_strat_maps.py), served beside its results file."""
    return (
        f'<img src="/studies/solar-strat/{entry["file"]}" width="{entry["w"]}" height="{entry["h"]}" '
        f'alt="{html.escape(alt)}" loading="lazy" decoding="async">'
    )


def passing(panels: dict, cells: int, names: dict) -> tuple[str, str]:
    """What a set of maps shows of its false-discovery test: a sentence for the text, and the end of the caption's
    note on the dots. names: each map's key and what the sentence calls it ("the map for the solar cycle")."""
    hit = {k: panels[k] for k in names if panels[k]["sig"]}
    if not hit:
        many = "either map" if len(names) == 2 else f"any of the {COUNT[len(names)]} maps"
        return f"None of the {cells:,} grid cells on {many} passes a 5% false-discovery rate.", "; none does"

    def one(k: str, q: dict) -> str:
        lo, hi = sorted(abs(v) for v in q["sig_lat"])
        side = "N" if q["sig_lat"][1] > 0 else "S"
        where = f"at {lo:g}&deg;{side}" if lo == hi else f"between {lo:g}&deg; and {hi:g}&deg;{side}"
        up, down = q["sig_up"], q["sig"] - q["sig_up"]
        sign = (
            "the wind more westerly in each"
            if not down
            else "the wind less westerly in each"
            if not up
            else f"the wind more westerly in {up:,} and less in {down:,}"
        )
        return f"{q['sig']:,} of the {cells:,} grid cells on {names[k]} ({where}; {sign})"

    rest = [names[k] for k in names if k not in hit]
    return (
        f"A 5% false-discovery rate is passed by {'; '.join(one(k, q) for k, q in hit.items())}."
        + (f" No cell passes on {' or on '.join(rest)}." if rest else ""),
        "",
    )


def table(head: list, rows: str) -> str:
    return (
        '<details class="nums"><summary>The numbers</summary><div class="tw"><table class="res"><thead><tr>'
        + "".join(f"<th>{h}</th>" for h in head)
        + f"</tr></thead><tbody>{rows}</tbody></table></div></details>"
    )


def beyond(lim: float, unit: str, *maps) -> str:
    """A caption's sentence where cells of the maps lie past the end of their colour scale; nothing where none does."""
    v = np.concatenate([np.ravel(np.array(m, float)) for m in maps])
    top = v[np.nanargmax(np.abs(v))]
    return (
        f" The colours stop at &plusmn;{lim:g}{unit}; the largest cell is {num(top)}{unit}." if abs(top) > lim else ""
    )


def trend_note(res: dict, base: list, unit: str, d: int = 1) -> str:
    """One sentence on the fit with a trend in the year added, or nothing for results from before that check."""
    wt = res.get("with_trend")
    if not wt:
        return ""
    shift = max(abs(a - b) for a, b in zip(wt["f107"]["beta"], base))
    k = max(range(len(wt["trend"]["beta"])), key=lambda i: abs(wt["trend"]["beta"][i]))
    sig = sum(q < ALPHA for q in wt["trend"]["p_t"])
    return (
        f"Allowing for a long-term trend moves the solar-cycle estimate by at most {shift:.{d}f}{unit} per standard "
        f"deviation of the flux; the trend itself is at most {num(wt['trend']['beta'][k], d)}{unit} a decade and "
        + (
            f"not significant (smallest {pval(min(wt['trend']['p_t']))})."
            if not sig
            else f"significant in {sig} of {len(wt['trend']['p_t'])} fits."
        )
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", default=".")
    ap.add_argument("--data", help="folder of solar_strat.json (default: <site>/studies/solar-strat)")
    ap.add_argument("--out", help="the page to write (default: <site>/solar-strat.html)")
    ap.add_argument("--no-chrome", action="store_true", help="leave the header, menus and footer unstamped")
    a = ap.parse_args()
    site = Path(a.site).resolve()
    data = Path(a.data) if a.data else site / "studies" / "solar-strat"
    R = json.loads((data / "solar_strat.json").read_text())
    A2, B2, C, D, J = R["A2"], R["B2"], R["C"], R["D"], R["join"]
    MAPS = R["maps"]
    SEC = MAPS["sections"]
    day = R["generated"][:10]
    full = {m[:3]: m for m in MONTHS}

    # ── 1: ozone and the solar cycle (SBUV) ──────────────────────────────────
    trop, long, lay = A2["tropics"], A2["from_1970"]["tropics"], A2["layers_hpa"]
    a_sig = [r for r in trop if r.get("p_holm", 1) < ALPHA]
    a_best = min(trop, key=lambda r: r["p"])
    a_range = f"{min(r['beta'] for r in trop):.1f} to {max(r['beta'] for r in trop):.1f}%"
    l_range = f"{min(g['beta'] for g in long):.1f} to {max(g['beta'] for g in long):.1f}%"
    a_same = all(r["beta"] > 0 for r in trop)
    a_verdict = (
        f"{len(a_sig)} of the six layers pass{'es' if len(a_sig) == 1 else ''} the corrected test"
        if a_sig
        else f"no layer passes the corrected test (the closest, {lay[trop.index(a_best)][0]:.1f}&ndash;{lay[trop.index(a_best)][1]:.1f}&nbsp;hPa, "
        f"has {pval(a_best['p_holm'])} after correction)"
    )
    long_holm = holm([g["p"] for g in long])  # the same correction on the descriptive record from 1970
    long_sig = sum(q < ALPHA for q in long_holm)
    long_clear = long_sig >= 2
    lb = min(range(len(long)), key=lambda i: long[i]["p"])  # the layer with the clearest response since 1970
    dek_ozone = (
        "The solar cycle leaves a small mark on tropical ozone."
        if a_sig
        else "Tropical ozone shows a small solar-cycle signal in the satellite record from 1970, though the planned "
        "test from 1984 does not confirm it."
        if long_clear
        else "No solar-cycle signal is confirmed in tropical ozone."
    )
    swings = cycle_swings(C["winter_table"]["f107"])
    sw_lo, sw_hi = (
        round(min(swings), -1),
        round(max(swings), -1),
    )  # the cycles' rise from minimum to maximum, flux units
    layer_names = [f"{b:.1f}&ndash;{t:.1f}" for b, t in lay]
    a_rows = "".join(
        f"<tr><td>{n}</td><td>{num(r['beta'], 2)} &plusmn; {1.96 * r['se']:.2f}</td><td>{pval(r['p_holm'])}</td>"
        f"<td>{num(g['beta'], 2)} &plusmn; {1.96 * g['se']:.2f}</td><td>{pval(q)}</td></tr>"
        for r, g, q, n in zip(trop, long, long_holm, layer_names)
    )
    up = range(len(lay) - 1, -1, -1)  # the layers from the top down
    fig_ozone = figure(
        [
            F.forest(
                [layer_names[i] + " hPa" for i in up],
                [
                    ("since 1984", F.BLUE, [(trop[i]["beta"], 1.96 * trop[i]["se"]) for i in up]),
                    ("since 1970", F.ORANGE, [(long[i]["beta"], 1.96 * long[i]["se"]) for i in up]),
                ],
                (-0.5, 2.0),
                [-0.5, 0, 0.5, 1, 1.5, 2],
                "ozone change per 100 units of solar flux (%)",
                "Tropical ozone's response to the solar cycle in each layer, since 1984 and since 1970, with 95% intervals.",
                unit="%",
                d=2,
            ),
            shot(
                SEC["ozone"],
                "Ozone's response to the solar cycle at every latitude and in each of the six layers since 1984, with "
                "the tropics boxed and dots on the cells that pass the false-discovery test.",
            ),
        ],
        "Ozone&rsquo;s response to 100 units of solar flux in the SBUV record. Left: the tropics, layer by layer, with 95% "
        "intervals. Right: every latitude since 1984 (box: the tropics; dots: significant at a 5% false-discovery rate; "
        "hatched: no data in the polar night).",
    )

    # ── 2: particles and polar ozone (MLS) ───────────────────────────────────
    south, north = B2["south"], B2["north"]
    s_sig = [r for r in south["primary"] if r["p_holm"] < ALPHA]
    n_sig = [r for r in north["primary"] if r["p_holm"] < ALPHA]

    def cells(h) -> list:
        """(month, level) of the map cells that pass the false-discovery test."""
        return [
            (h["months"][m], h["level"][i])
            for m in range(len(h["months"]))
            for i in range(len(h["level"]))
            if h["q"][m][i] is not None and h["q"][m][i] < ALPHA
        ]

    s0 = south["primary"][0]
    s_half = t95(s0["n"] - 4) * s0["se"]  # the fit has four terms
    s_ci = (s0["beta"] - s_half, s0["beta"] + s_half)
    z = np.sort((np.array(south["ap"]) - np.mean(south["ap"])) / np.std(south["ap"]))
    thirds = float(z[-len(z) // 3 :].mean() - z[: len(z) // 3].mean())  # upper less lower third, in standard deviations
    loss_refs, warming_ref = cite("fytterer15", "damiani16"), cite("randall09")  # cited whichever way the results fall
    b_south = (
        "The south shows a loss in " + ", ".join(full[r["month"]] for r in s_sig) + "."
        if s_sig
        else f"The south, where the vortex is steadier, shows no significant loss, but the test is weak. The {full[s0['month']]} "
        f"estimate is {num(s0['beta'])}% for one standard deviation of geomagnetic activity (95% interval "
        f"{span(*s_ci)}). Between the most and the least active thirds of the winters that is about {num(s0['beta'] * thirds, 0)}% "
        f"({span(s_ci[0] * thirds, s_ci[1] * thirds, 0)}): consistent with zero, and also with the losses of roughly 5 to 15% that "
        f"satellite studies report for active against quiet conditions ({loss_refs}). Geomagnetic activity and the solar flux "
        f"move together in these months (correlation {south['corr_ap_f107']:.2f}), which costs the test power. "
        f"{full[s0['month']]} also lies inside the {full[south['ap_window'][0]]}&ndash;{full[south['ap_window'][-1]]} window that measures the activity, and a fixed layer does not "
        "follow the loss as it sinks, so the later months test it less well."
    )
    hi_s = [c for c in cells(south) if c[1] < 1]
    if hi_s and len(hi_s) == len(cells(south)) + len(cells(north)):
        b_south += (
            f" The only cells of the maps below that pass the false-discovery test are in the south in "
            f"{' and '.join(sorted({full[m] for m, _ in hi_s}, key=MONTHS.index))} near {min(lv for _, lv in hi_s):.1f}&nbsp;hPa, above the "
            "stratosphere, where particles destroy ozone directly."
        )
    n_robust = False
    if n_sig:
        n0 = n_sig[0]
        lo, ww = n0["left_out"], n0["with_wind"]
        n_robust = lo["p_max"] < ALPHA and ww["p"] < ALPHA
        b_north = (
            "The north shows a loss in "
            + " and ".join(
                f"{full[r['month']]} ({num(r['beta'])}%, {pval(r['p_holm'])} after correction)" for r in n_sig
            )
            + f", which passes the planned test for that hemisphere. Two checks, made after a review of this page, {'support it' if n_robust else 'weaken it without removing it'}. With one winter left out at a time "
            f"the {full[n0['month']]} estimate runs from {num(lo['beta_min'])} to {num(lo['beta_max'])}%, and without "
            f"{lo['p_max_year']}/{(lo['p_max_year'] + 1) % 100:02d} its uncorrected p is {lo['p_max']:.2f}. With the vortex wind of "
            f"January&ndash;February added to the fit it is {num(ww['beta'])} &plusmn; {t95(ww['n'] - 5) * ww['se']:.1f}% (p&nbsp;=&nbsp;{ww['p']:.2f}). "
            + (
                "The signal holds."
                if n_robust
                else "A sudden warming changes February ozone in this layer whatever the particles did, and can bring extra "
                f"nitrogen oxides down afterwards ({warming_ref}). So the loss is in the record, but it leans on one winter and "
                f"{'most' if abs(ww['beta']) < 0.5 * abs(n0['beta']) else 'part'} of it goes once the vortex is allowed for: it cannot yet be credited to particles."
            )
        )
    else:
        b_north = "The north shows nothing significant either."

    def b_rows(h, name):
        return "".join(
            f"<tr><td>{name}, {full[r['month']]}</td><td>{num(r['beta'])} &plusmn; {t95(r['n'] - 4) * r['se']:.1f}</td><td>{pval(r['p'])}</td>"
            f"<td>{pval(r['p_holm'])}</td><td>{r['n']}</td></tr>"
            for r in h["primary"]
        )

    def b_scatter(h, name, winter):
        r = h["primary"][0]
        ys = [np.nan if v is None else v for v in h["layer_series"][r["month"]]]
        tips = [f"{y}/{(y + 1) % 100:02d}" if winter else str(y) for y in h["years"]]
        return F.scatter(
            h["ap"],
            ys,
            tips,
            (0, 22),
            (-20, 20),
            [0, 5, 10, 15, 20],
            [-20, -10, 0, 10, 20],
            f"geomagnetic activity, {h['ap_window'][0]}&ndash;{h['ap_window'][-1]} (Ap)",
            "ozone, % from the month's average",
            f"{name} polar ozone in {full[r['month']]} against the winter's geomagnetic activity.",
            f"{name}, {full[r['month']]}",
            note=f"r = {num(r['r_ap'], 2)}",
        )

    def swing(h) -> float:
        """The winter-to-winter spread (%) of the tested layer in the first tested month."""
        return float(np.nanstd([np.nan if v is None else v for v in h["layer_series"][h["primary"][0]["month"]]]))

    sw = sorted((swing(north), swing(south)))
    fig_particles = figure(
        [b_scatter(north, "North", True), b_scatter(south, "South", False)],
        f"Each dot is one winter: polar ozone at {B2['layer_hpa'][1]:.1f}&ndash;{B2['layer_hpa'][0]:.0f}&nbsp;hPa in the first tested month "
        "against the geomagnetic activity of the months on the axis. Dashed: the straight-line fit; the test also "
        "allows for the solar cycle and a trend.",
    )
    fig_particles_map = figure(
        [
            shot(
                SEC[f"particles_{k}"],
                f"{k.capitalize()}ern polar ozone's response to geomagnetic activity at every level from 100 to "
                "0.1 hPa in the six months after midwinter, with the tested layer and months boxed.",
            )
            for k in ("north", "south")
        ],
        "Polar ozone&rsquo;s response to one standard deviation of winter geomagnetic activity, month by month and level by level "
        "(box: the tested layer and months; dots: significant at a 5% false-discovery rate). A loss carried down by "
        "sinking air would show as a blue streak descending through the winter."
        + beyond(SEC["particles_north"]["lim"], "%", north["beta"], south["beta"]),
    )

    # ── 3: polar-cap temperature ─────────────────────────────────────────────
    d_any = any(p < ALPHA for p in D["ap"]["p_holm"])
    # the 95% half-widths: the wider of the two error models, on the t of M1's six terms
    HD = {k: [t95(D["n"] - 6) * max(a, b) for a, b in zip(D[k]["se"], D[k]["sd_sur"])] for k in ("ap", "f107")}
    lims = [limit(b, h) for b, h in zip(D["ap"]["beta"], HD["ap"])]
    d_zero = " Every one spans zero." if all(abs(b) < h for k in HD for b, h in zip(D[k]["beta"], HD[k])) else ""
    d_trend = max(abs(a - b) for a, b in zip(D["with_trend"]["ap"]["beta"], D["ap"]["beta"]))
    d_rows = "".join(
        f"<tr><td>{t.replace('-', '&ndash;')}</td><td>{num(D['ap']['beta'][i])} &plusmn; {HD['ap'][i]:.1f}</td><td>{pval(D['ap']['p_sur'][i])}</td>"
        f"<td>{num(D['f107']['beta'][i])} &plusmn; {HD['f107'][i]:.1f}</td><td>{pval(D['f107']['p_sur'][i])}</td><td>{D['sd'][i]:.1f}</td></tr>"
        for i, t in enumerate(D["targets"])
    )

    fig_temp_forest = F.forest(
        ["Upper|Dec&ndash;Jan", "Upper|Feb&ndash;Mar", "Lower|Dec&ndash;Jan", "Lower|Feb&ndash;Mar"],
        [
            ("geomagnetic", F.BLUE, list(zip(D["ap"]["beta"], HD["ap"]))),
            ("solar cycle", F.ORANGE, list(zip(D["f107"]["beta"], HD["f107"]))),
        ],
        (-4, 4),
        [-4, -2, 0, 2, 4],
        "temperature change per standard deviation (K)",
        "The polar cap's temperature response in the four tested layers and seasons, with 95% intervals.",
        left=100,
        row_h=62,
        unit=" K",
    )
    d_dots = sum(q is not None and q < ALPHA for k in ("ap", "f107") for row in D["grid"][k]["q"] for q in row)
    fig_temp = figure(
        [
            shot(
                SEC[f"temperature_{k}"],
                f"The polar cap's temperature response to {name} at nine levels from 100 to 1 hPa, month by month from "
                "November to March.",
            )
            for k, name in (("ap", "geomagnetic activity"), ("f107", "the solar cycle"))
        ],
        "The same response at every level and month from November to March (dots: cells significant at a 5% "
        f"false-discovery rate{'' if d_dots else '; there are none'}).",
    )

    # ── 4: the polar vortex ──────────────────────────────────────────────────
    P, tg, wt = C["primary"], C["targets"], C["winter_table"]
    h1 = H1.format(n=P["n"])
    j = tg.index("DJF")
    used = {int(w[:4]) for w in P["winters"]}
    keep = [y in used for y in wt["year"]]
    djf, flux, apw = (np.array(wt[k], float)[keep] for k in ("DJF", "f107", "ap"))
    sd_djf = float(np.std(djf))
    c_any = any(p < ALPHA for row in P["p_holm"] for p in row)
    # the 95% half-widths, [term][target]: the wider of the two error models, on the t of the fit's six or seven terms
    HC = [
        [t95(P["n"] - terms) * max(a, b) for a, b in zip(P["se"][k], P["sd_sur"][k])]
        for k, terms in enumerate((6, 6, 7))
    ]
    sd_f, sd_a = float(np.std(flux)), float(np.std(apw))
    per100 = 100 / sd_f  # a coefficient per standard deviation of flux, as one per 100 flux units

    def ci(k: int, i: int, scale: float = 1.0) -> tuple:
        return (P["beta"][k][i] - HC[k][i]) * scale, (P["beta"][k][i] + HC[k][i]) * scale

    f_est, f_ci, a_ci = P["beta"][0][j] * per100, ci(0, j, per100), ci(1, j)
    top_m = max((i for i in range(len(tg)) if i != j), key=lambda i: abs(P["beta"][2][i]))  # the interaction's month
    low_m = min(range(len(tg)), key=lambda i: P["p_sur"][2][i])  # and the target of its smallest p
    # the effect found four times in five, by simulation: [target][at the 5% level, at Holm's first step of twelve]
    found = [[v * per100 for v in row] for row in P["power"]["found_4_in_5"]]
    mde, mde_holm = found[j]
    mde_month = [found[i][0] for i in range(len(tg)) if i != j]
    f_stat = (P["r2"][0][j] / 3) / ((1 - P["r2"][0][j]) / (P["n"] - 4))
    m0_joint = float(stats.f.sf(f_stat, 3, P["n"] - 4))  # the QBO and El Niño together
    m0_p = [P["m0"]["p"][k][j] for k in range(3)]
    lab, sat = C["labitzke"], C["satellite_era"]
    sat_min = min(p for row in sat["p_sur"] for p in row)
    sat_note = f"The satellite era alone ({sat['n']} winters) " + (
        "also shows no significant term."
        if sat_min >= ALPHA
        else f"has a smallest p of {sat_min:.2f} before any correction."
    )
    c_rows = "".join(
        f"<tr><td>{full.get(t, 'December&ndash;February')}</td>"
        + "".join(
            f"<td>{num(P['beta'][k][i])} &plusmn; {HC[k][i]:.1f}</td><td>{pval(P['p_sur'][k][i])}</td>"
            for k in range(3)
        )
        + "</tr>"
        for i, t in enumerate(tg)
    )
    c_verdict = (
        "At least one of the twelve tests passes the correction."
        if c_any
        else f"None of the twelve tests is significant: the smallest p is {min(p for row in P['p_sur'] for p in row):.2f} before "
        "any correction."
    )
    tips = [f"{y}/{(y + 1) % 100:02d}" for y, k in zip(wt["year"], keep) if k]

    def c_scatter(xs, xlim, xticks, xlabel, name):
        r = float(np.corrcoef(xs, djf)[0, 1])
        return F.scatter(
            xs,
            djf,
            tips,
            xlim,
            (0, 60),
            xticks,
            [0, 20, 40, 60],
            xlabel,
            "vortex wind, December&ndash;February (m/s)",
            f"The winter vortex wind against {name}, one dot a winter.",
            f"Against {name}",
            note=f"r = {num(r, 2)}",
        )

    active = float(np.median(wt["f107"]))  # the flux above which a winter is shaded
    fig_timeline = (
        '<figure><div class="panel">'
        + "".join(
            f'<div class="{cls}">'
            + F.timeline(
                wt["year"],
                wt["DJF"],
                wt["f107"],
                used,
                active,
                "The winter polar vortex wind of every winter since 1958/59 above the solar flux of the same winters.",
                narrow=cls == "art-narrow",
            )
            + "</div>"
            for cls in ("art-wide", "art-narrow")
        )
        + f"</div><figcaption>Every winter since 1958/59. Shaded: the more active half of the winters (solar flux above its median, {active:.0f} units). "
        "Open dots: the two winters after each large eruption, left out of the test. If the solar cycle steered the vortex, "
        "the upper curve would sit higher or lower inside the shading than outside it.</figcaption></figure>"
    )
    fig_scatter = figure(
        [
            c_scatter(
                flux, (50, 250), [50, 100, 150, 200, 250], "solar flux, November&ndash;January", "the solar cycle"
            ),
            c_scatter(
                apw,
                (0, 32),
                [0, 10, 20, 30],
                "geomagnetic activity, October&ndash;December (Ap)",
                "geomagnetic activity",
            ),
        ],
        f"The same {P['n']} winters as dots: the December&ndash;February vortex wind against the solar flux and the "
        "geomagnetic activity of the months on each axis. Dashed: the straight-line fit.",
    )
    m0, g = P["m0"], C["grid"]
    # the month-by-level picture in the upper stratosphere: a change of sign through the winter?
    top = [g["level"].index(lv) for lv in (1, 3, 5)]
    g_jan = [g["beta"][i][g["months"].index("Jan")] for i in top]
    g_feb = [g["beta"][i][g["months"].index("Feb")] for i in top]
    pattern = (
        f"Month by month and level by level, from 1979/80 on, the solar coefficient at 1&ndash;5&nbsp;hPa is positive in January "
        f"({span(min(g_jan), max(g_jan))}&nbsp;m/s per standard deviation) and negative in February ({span(min(g_feb), max(g_feb))}). "
        "The ultraviolet route proposes a wind anomaly that starts near the subtropical stratopause in early winter and moves "
        f"poleward and downward ({cite('kodera02')}), so a change of sign at 60&deg;N through the winter is the kind of trace it "
        "would leave, and a December&ndash;February mean would partly cancel it. But no cell passes the false-discovery test "
        f"(smallest p {min(min(r) for r in g['p_sur']):.2f} before correction)."
        if min(g_jan) > 0 > max(g_feb)
        else "Month by month and level by level no cell of the solar coefficient passes the false-discovery test; a "
        f"December&ndash;February mean could hide an effect that changes sign through the winter ({cite('kodera02')})."
    )
    g_dots = sum(q is not None and q < ALPHA for row in g["q"] for q in row)
    fig_drivers = figure(
        [
            F.forest(
                [
                    "QBO, 30 hPa",
                    "QBO, 50 hPa",
                    "El Ni&ntilde;o",
                    "Solar cycle",
                    "Geomagnetic|activity",
                    "Solar cycle|&times; QBO",
                ],
                [
                    (
                        "known drivers",
                        F.BLUE,
                        [(m0["beta"][k][j], t95(P["n"] - 4) * m0["se"][k][j]) for k in range(3)] + [None] * 3,
                    ),
                    ("the Sun", F.ORANGE, [None] * 3 + [(P["beta"][k][j], HC[k][j]) for k in range(3)]),
                ],
                (-6, 6),
                [-6, -3, 0, 3, 6],
                "vortex wind change per standard deviation (m/s)",
                "What moves the December to February vortex wind: the QBO and El Niño beside the three solar terms, with 95% intervals.",
                left=132,
                row_h=50,
                unit=" m/s",
            ),
            shot(
                SEC["vortex"],
                "The response of the wind at 60°N to the solar cycle at nine levels from 100 to 1 hPa, month by month "
                "from November to March.",
            ),
        ],
        f"Left: what one standard deviation of each driver does to the December&ndash;February vortex wind, with 95% intervals "
        f"(one standard deviation is {sd_f:.0f} flux units or {sd_a:.0f} Ap units; the wind varies by {sd_djf:.0f}&nbsp;m/s from winter to "
        "winter). Right: the solar cycle&rsquo;s effect on the wind at 60&deg;N at every level and month from November to March, "
        f"1979/80 on, also per standard deviation (dots: cells that pass the false-discovery test{'' if g_dots else '; none does'}).",
    )
    V = MAPS["vortex"]
    v_names = dict(f107="the solar cycle", ap="geomagnetic activity", qbo="the solar cycle's interaction with the QBO")
    v_told, v_none = passing(V["panels"], V["cells"], {k: f"the map for {v}" for k, v in v_names.items()})
    fig_vortex_maps = figure(
        [
            shot(
                V["mean"],
                "A map of the Northern Hemisphere from the pole to 20°N: the average December to February wind at "
                "10 hPa, a ring of westerlies near 60°N.",
            ),
            *(
                shot(V["panels"][k], f"The same map: the change in that wind with {name}, cell by cell.")
                for k, name in v_names.items()
            ),
        ],
        f"ERA5&rsquo;s December&ndash;February wind at 10&nbsp;hPa in {V['n']} winters ({V['winters'].replace(' to ', '&ndash;')}, eruption winters out). "
        "Top left: the average wind; the vortex is the ring of westerlies near 60&deg;N (dotted). The other three: the "
        "change in that wind for one standard deviation more of each driver, from the same fit as the test (lines: the "
        f"average wind, every 10&nbsp;m/s; dots: cells that pass a 5% false-discovery rate{v_none}).",
    )

    # the claim's own winters against the ones since: a split made after the result was seen
    last = f"{EARLY}/{(EARLY + 1) % 100:02d}"

    def era(years, f107, u, until=EARLY):
        """(the mask of winters up to `until`, then r and n before and since)."""
        e, f107, u = np.array(years) <= until, np.array(f107, float), np.array(u, float)
        return e, [(float(np.corrcoef(f107[m], u[m])[0, 1]), int(m.sum())) for m in (e, ~e)]

    L5, LATER = C["labitzke_jf50"], 2005  # sorted close to how the authors sort; their own update ends with 2005/06
    eras = {ph: era(lab[ph]["years"], lab[ph]["f107"], lab[ph]["u"]) for ph in ("west", "east")}
    (rw0, _), (rw1, nw1) = eras["west"][1]
    (re0, _), (re1, ne1) = eras["east"][1]
    own = {ph: era(v["years"], v["f107"], v["u"])[1] for ph, v in L5.items()}
    upd = {ph: era(v["years"], v["f107"], v["u"], LATER)[1] for ph, v in L5.items()}
    later = f"{LATER}/{(LATER + 1) % 100:02d}"

    def q_row(name, when, k, d):
        return (
            f"<tr><td>{name}</td><td>{when}</td>"
            + "".join(f"<td>{num(d[ph][k][0], 2)} ({d[ph][k][1]})</td>" for ph in ("west", "east"))
            + "</tr>"
        )

    ours = {"west": eras["west"][1], "east": eras["east"][1]}
    qbo_table = (
        '<div class="tw"><table class="res"><thead><tr><th>Winters sorted by</th><th>Winters</th><th>QBO westerly: r (winters)</th>'
        "<th>QBO easterly: r (winters)</th></tr></thead><tbody>"
        + q_row("30&nbsp;hPa wind, October&ndash;November", f"to {last}", 0, ours)
        + q_row("", "since", 1, ours)
        + q_row("50&nbsp;hPa wind, January&ndash;February", f"to {last}", 0, own)
        + q_row("", "since", 1, own)
        + q_row("", f"to {later}", 0, upd)
        + q_row("", "since", 1, upd)
        + "</tbody></table></div>"
    )
    qbo_note = (
        f"With either sorting the claimed pattern (falling in the westerly phase, rising in the easterly) "
        f"{'is there' if rw0 < 0 < re0 and own['west'][0][0] < 0 < own['east'][0][0] else 'is not clear'} in the winters up to {last}, "
        f"roughly the record the claim was built on, and absent after: with our sorting the later correlations are {num(rw1, 2)} "
        f"(95% interval {span(*fisher(rw1, nw1), 2)}) and {num(re1, 2)} ({span(*fisher(re1, ne1), 2)})."
        + (
            f" In the westerly phase it lasted until about {LATER + 1} ({num(upd['west'][0][0], 2)} up to {later}) and has not shown "
            f"since ({num(upd['west'][1][0], 2)})."
            if upd["west"][0][0] < -0.3 and upd["west"][1][0] > 0
            else ""
        )
        + " Two cautions. Our index is not the authors&rsquo;: they follow the height of the 30&nbsp;hPa surface over the pole and "
        "sort by the mean of the 40 and 50&nbsp;hPa winds; we follow the vortex wind. "
        f"{cite('labitzke06')} report that the relation was confirmed in their index with the record extended to 65 years. "
        "And we chose the splits after seeing the data. What these data support is narrower than a refutation: the relation "
        "has not shown in the vortex wind in recent winters."
    )

    def l_scatter(phase, name, colour):
        s = lab[phase]
        early, ((r0, _), (r1, _)) = eras[phase]
        return F.scatter(
            s["f107"],
            s["u"],
            [f"{y}/{(y + 1) % 100:02d}" for y in s["years"]],
            (50, 250),
            (0, 70),
            [50, 100, 150, 200, 250],
            [0, 20, 40, 60],
            "solar flux, November&ndash;January",
            "vortex wind, January&ndash;February (m/s)",
            f"The January to February vortex wind against solar flux in {name} winters, up to {last} and since.",
            f"{name} ({s['n']} winters)",
            colour,
            first=early,
            notes=((True, f"to {last}: r = {num(r0, 2)}"), (False, f"since: r = {num(r1, 2)}")),
        )

    fig_qbo = figure(
        [l_scatter("west", "QBO westerly", F.BLUE), l_scatter("east", "QBO easterly", F.ORANGE)],
        f"What the winters show. Filled dots and the solid line: winters up to {last}. Open dots and the dashed line: the "
        "winters since. If the claim held, both lines would fall to the right with the QBO westerly (a weaker vortex "
        "under an active Sun) and rise to the right with the QBO easterly.",
    )

    # ── 5: the tests added after the review (each shown once its results are held) ───────────
    Rw, Rj, Rs = R.get("E"), R.get("F"), R.get("G")
    ssw_ref = cite("charlton07")
    more, extra_cards = [], {}

    def wide(beta: float, se: float, sd: float, dof: int, scale: float = 1.0) -> tuple:
        """(estimate, low, high) with the wider of the two error models on `dof` degrees of freedom, times `scale`."""
        h = t95(dof) * max(se, sd)
        return beta * scale, (beta - h) * scale, (beta + h) * scale

    if Rw:
        f_sd = float(np.std(Rw["table"]["f107"]))
        est = [
            wide(Rw["beta"][k], Rw["se"][k], Rw["sd_sur"][k], Rw["n"] - terms, 100 / f_sd if k == 0 else 1.0)
            for k, terms in enumerate((6, 6, 7))
        ]
        w_any = any(q < ALPHA for q in Rw["p_holm"])
        w_ax = axis(max(abs(v) for e in est for v in e[1:]))
        cell = {(c["sun"], c["qbo"]): c for c in Rw["cells"]}
        rate = max(c["warmings"] / max(c["winters"], 1) for c in Rw["cells"])
        fig_w = figure(
            [
                F.bars(
                    [
                        (
                            f"{sun} Sun",
                            [
                                (
                                    f"QBO {'westerly' if q == 'west' else 'easterly'}",
                                    F.BLUE if q == "west" else F.ORANGE,
                                    cell[sun, q]["warmings"] / max(cell[sun, q]["winters"], 1),
                                    f"{cell[sun, q]['warmings']} in {cell[sun, q]['winters']}",
                                )
                                for q in ("west", "east")
                            ],
                        )
                        for sun in ("quiet", "active")
                    ],
                    max(1.0, np.ceil(rate * 5) / 5 + 0.2),
                    [0, 0.5, 1],
                    "major warmings a winter",
                    "Major sudden warmings a winter by solar flux and QBO phase.",
                    "Warmings by Sun and QBO",
                ),
                F.forest(
                    ["Solar cycle|(per 100 units)", "Geomagnetic|activity", "Solar cycle|&times; QBO"],
                    [("", F.ORANGE, [(e[0], e[2] - e[0]) for e in est])],
                    (-w_ax[0], w_ax[0]),
                    w_ax[1],
                    "change in warmings a winter",
                    "The change in major warmings a winter with the solar cycle, geomagnetic activity and their interaction with the QBO, with 95% intervals.",
                    left=140,
                    row_h=62,
                    d=2,
                ),
            ],
            f"Left: major warmings a winter in the four combinations of solar flux (above or below its median, "
            f"{Rw['f107_median']:.0f} units) and QBO phase; the labels give warmings in winters. Right: the change in warmings a "
            "winter with each solar term, with 95% intervals.",
        )
        more.append(f"""
  <h3 id="warmings">Sudden warmings</h3>
  <p><b>The claim.</b> A sudden warming is the vortex breaking down in midwinter. The QBO claim began with them: with
  the QBO westerly, major warmings were reported only near solar maximum ({cite("labitzke87")}).</p>
  <p><b>The test.</b> The number of major warmings in each of {Rw["n"]} winters from 1980/81 ({Rw["warmings"]} warmings, dated in
  MERRA-2 by the reversal of the wind at 60&deg;N and 10&nbsp;hPa; {ssw_ref}), against the same drivers as the vortex
  wind. Added after the review, so exploratory.</p>
  {fig_w}
  <div class="result"><p><b>The result.</b> {"At least one term passes the correction." if w_any else f"No term is significant (smallest p {min(Rw['p_sur']):.2f} before correction)."}
  Per 100 flux units the count changes by {num(est[0][0], 2)} warmings a winter (95% interval {span(est[0][1], est[0][2], 2)}), against an
  average of {Rw["mean"]:.2f}; per standard deviation of geomagnetic activity by {num(est[1][0], 2)} ({span(est[1][1], est[1][2], 2)}). With the QBO westerly
  there were {cell["active", "west"]["warmings"]} warmings in {cell["active", "west"]["winters"]} winters under an active Sun and {cell["quiet", "west"]["warmings"]} in {cell["quiet", "west"]["winters"]} under a quiet one.
  {trend_note(Rw, [Rw["beta"][0]], " warmings a winter", 2)}</p></div>
""")
        extra_cards["warmings"] = (
            chip("yes", "Found")
            if Rw["p_holm"][2] < ALPHA
            else chip("no", "Not detected", f"95% interval {span(est[2][1], est[2][2], 2)} warmings a winter")
        )
    if Rj:
        f_sd = float(np.std(Rj["table"]["f107"]))
        fj = Rj["f107"]
        est = [
            wide(fj["beta"][i], fj["se"][i], fj["sd_sur"][i], Rj["n"] - 6, 100 / f_sd)
            for i in range(len(Rj["targets"]))
        ]
        j_sig = [full[t] for t, q in zip(Rj["targets"], fj["p_holm"]) if q < ALPHA]
        G_ = Rj["grid"]
        g_dots = sum(q is not None and q < ALPHA for mth in G_["q"] for row in mth for q in row)
        fig_j = figure(
            [
                shot(
                    SEC[f"jet_{name.lower()}"],
                    f"The solar cycle's effect on the westerly wind in {full[name]} from the equator to the pole and "
                    "from 100 to 1 hPa, over lines of the month's average wind"
                    + (", with the tested region boxed." if name in Rj["targets"] else "."),
                )
                for name in G_["months"]
            ],
            "The solar cycle&rsquo;s effect on the westerly wind from the equator to the pole, month by month, per standard "
            f"deviation of solar flux ({f_sd:.0f} units), in {G_['n']} winters of ERA5 from 1979/80{'' if G_['n'] == Rj['n'] else ', the newest left out until its later months are in'} "
            f"(lines: the month&rsquo;s average wind, every 10&nbsp;m/s; box: the tested region; dots: cells that pass the false-discovery test{'' if g_dots else '; none does'}). The route predicts a faster jet in the box in early winter, moving "
            "poleward and downward in the later panels." + beyond(SEC["jet_dec"]["lim"], "&nbsp;m/s", G_["beta"]),
        )
        JM = MAPS["jet"]
        gone = f"{JM['out']}/{(JM['out'] + 1) % 100:02d}"
        j_told, j_none = passing(
            JM["panels"], JM["cells"], dict(f107="the map of every winter", without=f"the map without {gone}")
        )
        fig_jm = figure(
            [
                shot(
                    JM["panels"]["f107"],
                    "A map from the pole to 10°N of the change in December's wind at 1 to 3 hPa with the solar cycle, "
                    "in every winter of the test.",
                ),
                shot(JM["panels"]["without"], f"The same map with the winter of {gone} left out."),
            ],
            f"December&rsquo;s wind at 1&ndash;3&nbsp;hPa for one standard deviation more solar flux, on the map. Left: the {JM['n']} "
            f"winters of the test. Right: the same without {gone} (lines: the average wind, every 20&nbsp;m/s; dotted: "
            f"the tested band, {Rj['box']['lat'][0]}&ndash;{Rj['box']['lat'][1]}&deg;N; dots: cells that pass a 5% false-discovery rate{j_none}).",
        )
        temp, h_sig = "", []
        if Rh := R.get("H"):
            fh, hb = Rh["f107"], Rh["box"]
            h_est = [
                wide(fh["beta"][i], fh["se"][i], fh["sd_sur"][i], Rh["n"] - 6, 100 / f_sd)
                for i in range(len(Rh["targets"]))
            ]
            h_sig = [full[t] for t, q in zip(Rh["targets"], fh["p_holm"]) if q < ALPHA]
            temp = f"""
  <div class="result"><p><b>The temperature behind it.</b> A faster jet has a larger temperature contrast beneath it, so the
  same question can be put to ERA5&rsquo;s temperatures: the {hb["levels"][0]}&ndash;{hb["levels"][-1]}&nbsp;hPa layer at {hb["warm"][0]}&ndash;{hb["warm"][1]}&deg;N less the same layer at
  {hb["cold"][0]}&ndash;{hb["cold"][1]}&deg;N, about {np.mean(Rh["mean"]):.0f}&nbsp;K in early winter. This was added after the wind result was seen, so it is a check on
  that result and not a second test. {"The contrast is larger at solar maximum in " + " and ".join(h_sig) + "." if h_sig else "Neither month passes the correction."}
  Per 100 flux units it changes by {"; ".join(f"{num(e[0])}&nbsp;K in {full[t]} (95% interval {span(e[1], e[2])}, {pval(q)} after correction)" for e, t, q in zip(h_est, Rh["targets"], fh["p_holm"]))},
  against a year-to-year spread of {min(Rh["sd"]):.0f} to {max(Rh["sd"]):.0f}&nbsp;K. {trend_note(Rh, Rh["f107"]["beta"], "&nbsp;K")}</p></div>
"""
        why = ""
        if Rh and not j_sig and not h_sig:
            # December's near miss, per 100 flux units: what it had to reach, and how far one winter moves it
            z2 = float(stats.norm.isf(ALPHA / len(Rj["targets"]) / 2))  # the bar for the family's smaller p
            d, hd = Rj["targets"].index("Dec"), Rh["targets"].index("Dec")
            lo, yrs_j = Rj["left_out"], Rj["table"]["year"]
            out = lo["p_max_year"][d]
            fastest = Rj["table"]["Dec"][yrs_j.index(out)] == max(Rj["table"]["Dec"])
            nov = Rh["sd"][Rh["targets"].index("Nov")]

            def bar(res: dict, i: int) -> float:
                """About what the estimate had to reach to pass."""
                f = res["f107"]
                return z2 * max(f["se"][i], f["sd_sur"][i]) * 100 / f_sd

            same = Rh["left_out"]["p_max_year"][hd] == out  # one winter moves both the most

            def without(res: dict, i: int, unit: str) -> str:
                """The estimate and its p with the winter left out that moves the p most."""
                w = res["left_out"]
                y = w["p_max_year"][i]
                which = "" if same else f" without {y}/{(y + 1) % 100:02d}"
                return f"{num(w['beta_at_p_max'][i])}{unit}{which} ({pval(w['p_max'][i])})"

            spans_zero = est[d][1] < 0 < est[d][2] and fj["p_sur"][d] < ALPHA
            why = f"""
  <div class="result"><p><b>December&rsquo;s near miss.</b> December&rsquo;s jet comes closest to passing, in the direction
  the route predicts, but it does not count as evidence.</p>
  <table class="res why">
    <thead><tr><th>December, per 100 flux units</th><th>Jet</th><th>Temperature contrast</th></tr></thead>
    <tbody>
      <tr><td>Estimate</td><td>{num(est[d][0])}&nbsp;m/s</td><td>{num(h_est[hd][0])}&nbsp;K</td></tr>
      <tr><td>Needed to pass, about</td><td>{bar(Rj, d):.0f}&nbsp;m/s</td><td>{bar(Rh, hd):.1f}&nbsp;K</td></tr>
      <tr><td>{f"Without {out}/{(out + 1) % 100:02d}" if same else "With one winter left out"}</td><td>{without(Rj, d, "&nbsp;m/s")}</td><td>{without(Rh, hd, "&nbsp;K")}</td></tr>
    </tbody>
  </table>
  <ul>
    <li><b>It leans on one winter.</b> Leaving out one winter at a time moves the jet estimate between {num(lo["beta_min"][d])} and
    {num(lo["beta_max"][d])}&nbsp;m/s. Without {out}/{(out + 1) % 100:02d}{", the fastest December jet of the record," if fastest else ""} its p before
    correction rises from {fj["p_sur"][d]:.3f} to {lo["p_max"][d]:.2f}.</li>
    <li><b>Two months were tested.</b> December&rsquo;s jet alone: {pval(fj["p_sur"][d])}; corrected for both months:
    {pval(fj["p_holm"][d])}.{" Its interval includes zero even before the correction, because the interval uses the wider of the two error estimates and the p uses the surrogates alone." if spans_zero else ""}</li>
    <li><b>A noisy month.</b> From winter to winter the jet varies by {Rj["sd"][d]:.0f}&nbsp;m/s and the temperature contrast by
    {Rh["sd"][hd]:.1f}&nbsp;K, {Rh["sd"][hd] / nov:.0f} times November&rsquo;s {nov:.1f}&nbsp;K.</li>
    <li><b>A short record.</b> {Rj["n"]} winters hold only about {(yrs_j[-1] - yrs_j[0] + 1) / 11:.0f} solar cycles.</li>
  </ul>
  <p>So the record can neither confirm this link nor rule it out.</p></div>
"""
        more.append(f"""
  <h3 id="jet">The early-winter jet</h3>
  <p><b>The claim.</b> The middle link of the ultraviolet route: the extra heating at solar maximum should speed up the
  westerly jet near the subtropical stratopause in early winter ({cite("kodera02")}).</p>
  <p><b>The test.</b> ERA5&rsquo;s wind at {Rj["box"]["lat"][0]}&ndash;{Rj["box"]["lat"][1]}&deg;N and {Rj["box"]["levels"][0]}&ndash;{Rj["box"]["levels"][-1]}&nbsp;hPa in {" and ".join(full[t] for t in Rj["targets"])}, in {Rj["n"]} winters
  from 1979/80, against the same drivers as the vortex wind. Added after the review, so exploratory.</p>
  {fig_j}
  <div class="result"><p><b>The result.</b> {"The jet is faster at solar maximum in " + " and ".join(j_sig) + "." if j_sig else "Neither month passes the correction."}
  Per 100 flux units the jet changes by {"; ".join(f"{num(e[0])}&nbsp;m/s in {full[t]} (95% interval {span(e[1], e[2])}, {pval(q)} after correction)" for e, t, q in zip(est, Rj["targets"], fj["p_holm"]))},
  against a year-to-year spread of {min(Rj["sd"]):.0f} to {max(Rj["sd"]):.0f}&nbsp;m/s. ERA5&rsquo;s winds near 1&nbsp;hPa rest on satellite temperatures
  whose instruments changed over the period, which this test does not remove. {trend_note(Rj, Rj["f107"]["beta"], "&nbsp;m/s")}</p></div>
{temp}{why}
  <p><b>On the map.</b> December&rsquo;s fit at every point north of 10&deg;N, with every winter and with {gone} left
  out. The largest change anywhere on the map is {num(JM["panels"]["f107"]["max"])}&nbsp;m/s per standard deviation of
  solar flux with every winter and {num(JM["panels"]["without"]["max"])}&nbsp;m/s without that one. {j_told}</p>
  {fig_jm}""")
        extra_cards["jet"] = (
            chip("yes", "Found", "in " + " and ".join(j_sig))
            if j_sig
            else chip(
                "no",
                "Not detected",
                f"95% interval {span(est[-1][1], est[-1][2])}&nbsp;m/s per 100 flux units in {full[Rj['targets'][-1]]}",
            )
        )
    if Rs:
        f_sd = float(np.std(Rs["table"]["f107"]))
        s_any = any(q < ALPHA for row in Rs["p_holm"] for q in row)
        est = [
            [
                wide(Rs["beta"][k][i], Rs["se"][k][i], Rs["sd_sur"][k][i], Rs["n"] - terms)
                for i in range(len(Rs["targets"]))
            ]
            for k, terms in enumerate((6, 6, 7))
        ]  # per standard deviation of each driver
        est100 = [tuple(v * 100 / f_sd for v in e) for e in est[0]]  # the solar cycle per 100 flux units
        names = ["&ndash;".join(full[m] for m in t.split("-")) for t in Rs["targets"]]
        short = [t.replace("-", "&ndash;") for t in Rs["targets"]]
        s_ax = axis(max(abs(v) for row in est for e in row for v in e[1:]))
        late = Rs["targets"][-1]
        fig_s = figure(
            [
                F.forest(
                    [f"{term}|{n}" for term in ("Solar cycle", "Geomagnetic", "Solar &times; QBO") for n in short],
                    [("", F.ORANGE, [(e[0], e[2] - e[0]) for row in est for e in row])],
                    (-s_ax[0], s_ax[0]),
                    s_ax[1],
                    "change in the wind per standard deviation (m/s)",
                    "The change in the southern vortex wind with the solar cycle, geomagnetic activity and their interaction with the QBO, with 95% intervals.",
                    left=132,
                    row_h=50,
                ),
                F.scatter(
                    Rs["table"]["f107"],
                    Rs["table"][late],
                    [str(y) for y in Rs["table"]["year"]],
                    (50, 250),
                    (0, 80),
                    [50, 100, 150, 200, 250],
                    [0, 20, 40, 60, 80],
                    "solar flux, June&ndash;August",
                    f"wind at 60&deg;S, 10 hPa, {names[-1]} (m/s)",
                    "The late-winter southern vortex wind against solar flux, one dot a year.",
                    "Against the solar cycle",
                    note=f"r = {num(float(np.corrcoef(Rs['table']['f107'], Rs['table'][late])[0, 1]), 2)}",
                ),
            ],
            f"Left: the change in the southern vortex wind per standard deviation of each driver ({f_sd:.0f} flux units for "
            "the solar cycle), with 95% intervals. Right: the wind of September&ndash;October against the solar flux of the same winter, "
            "one dot a year.",
        )
        SM = MAPS["south"]
        s_names = dict(f107="the solar cycle", ap="geomagnetic activity")
        s_told, s_none = passing(SM["panels"], SM["cells"], {k: f"the map for {v}" for k, v in s_names.items()})
        fig_sm = figure(
            [
                shot(
                    SM["panels"][k],
                    f"A map of the Southern Hemisphere from the pole to 20°S: the change in the September to October "
                    f"wind at 10 hPa with {name}, cell by cell.",
                )
                for k, name in s_names.items()
            ],
            f"ERA5&rsquo;s September&ndash;October wind at 10&nbsp;hPa in {SM['n']} years ({SM['years'].replace(' to ', '&ndash;')}): the change for one "
            "standard deviation more solar flux (left) and geomagnetic activity (right). Lines: the average wind, every "
            f"10&nbsp;m/s; dotted: 60&deg;S; dots: cells that pass a 5% false-discovery rate{s_none}.",
        )
        more.append(f"""
  <h3 id="south">The southern vortex</h3>
  <p><b>The test.</b> The same question in the other hemisphere: ERA5&rsquo;s wind at 60&deg;S and 10&nbsp;hPa in
  {" and ".join(names)}, in {Rs["n"]} years from 1979, against the QBO, El&nbsp;Ni&ntilde;o, the solar flux and the geomagnetic activity
  of the southern winter. Added after the review, so exploratory.</p>
  {fig_s}
  <div class="result"><p><b>The result.</b> {"At least one of the six tests passes the correction." if s_any else f"None of the six tests is significant (smallest p {min(p for row in Rs['p_sur'] for p in row):.2f} before correction)."}
  Per 100 flux units the wind changes by {" and ".join(f"{num(e[0])}&nbsp;m/s in {n} (95% interval {span(e[1], e[2])})" for e, n in zip(est100, names))},
  against a year-to-year spread of {min(Rs["sd"]):.0f} to {max(Rs["sd"]):.0f}&nbsp;m/s. {trend_note(Rs, Rs["beta"][0], "&nbsp;m/s")}
  At every point south of 20&deg;S: {s_told[0].lower()}{s_told[1:]}</p></div>
  {fig_sm}
""")
    more_html = (
        f"""
  <h2 id="more"><span class="n">5</span>Three more places to look</h2>
  <p>A review of this page named tests it lacked. These were written into the plan before they were run, but after
  everything above had been seen.</p>
{"".join(more)}"""
        if more
        else ""
    )
    untested = [
        "" if Rj else "the wind near the subtropical stratopause in early winter",
        "the temperature of the tropical stratosphere, a middle link of the ultraviolet route",
        "the timing of sudden warmings" if Rw else "the number and timing of sudden warmings",
        "" if Rs else "the Southern Hemisphere&rsquo;s vortex",
    ]

    # ── the route cards ──────────────────────────────────────────────────────
    def vx(k: int) -> str:
        if any(p < ALPHA for p in P["p_holm"][k]):
            return chip("yes", "Found")
        what = (
            f"{span(*f_ci)}&nbsp;m/s per 100 flux units",
            f"{span(*a_ci)}&nbsp;m/s per standard deviation",
            f"{span(*ci(2, top_m))}&nbsp;m/s in {full[tg[top_m]]}, the month where the estimate is largest",
        )[k]
        return chip("no", "Not detected", "95% interval " + what)

    oz = (
        chip("yes", "Found", "about 1%")
        if a_sig
        else chip(
            "part",
            "From 1970 only",
            f"{num(long[lb]['beta'])}% per 100 flux units at {layer_names[lb]}&nbsp;hPa (95% interval "
            f"{span(long[lb]['beta'] - 1.96 * long[lb]['se'], long[lb]['beta'] + 1.96 * long[lb]['se'])}) in the longer record, a "
            f"descriptive look; the planned test from 1984 does not confirm it ({pval(a_best['p_holm'])} after correction)",
        )
        if long_clear
        else chip("no", "Not confirmed")
    )
    if s_sig and n_robust:
        po = chip("yes", "Found", "in both hemispheres")
    elif s_sig or n_robust:
        hit, where, other = (s_sig, "south", "north") if s_sig else (n_sig, "north", "south")
        po = chip("part", f"In the {where} only", ", ".join(full[r["month"]] for r in hit) + f"; not in the {other}")
    elif n_sig:
        po = chip(
            "no",
            "Not confirmed",
            f"south, {full[s0['month']]}: 95% interval {span(*s_ci)}% per standard deviation; a {full[n_sig[0]['month']]} loss "
            "in the north passes the planned test but leans on one winter",
        )
    else:
        po = chip("no", "Not detected")
    te = (
        chip("yes", "Found")
        if d_any
        else chip("no", "Not detected", f"95% intervals reach {max(lims):.0f}&nbsp;K per standard deviation")
    )

    def route(n: int, name: str, what: str, steps: list) -> str:
        items = "".join(f"<li><a href='#{anchor}'>{s}</a><br>{c}</li>" for s, anchor, c in steps)
        return f'<div class="route"><h3><span class="n">{n}</span>{name}</h3><p>{what}</p><ul>{items}</ul></div>'

    routes = (
        route(
            1,
            "Ultraviolet",
            "More ultraviolet at solar maximum makes more ozone, which warms the tropical stratosphere and should change the winds around the pole.",
            [
                ("More ozone at solar maximum", "ozone", oz),
                *(
                    [("A faster subtropical jet in early winter", "jet", extra_cards["jet"])]
                    if "jet" in extra_cards
                    else []
                ),
                ("A vortex that follows the solar cycle", "vortex", vx(0)),
            ],
        )
        + route(
            2,
            "Particles",
            "Energetic particles make nitrogen oxides that sink into the polar stratosphere through the winter and destroy ozone, which should change its temperature and the vortex.",
            [
                ("Less polar ozone after active winters", "particles", po),
                ("A changed polar temperature", "temperature", te),
                ("A vortex that follows geomagnetic activity", "vortex", vx(1)),
            ],
        )
        + route(
            3,
            "The QBO",
            "The solar cycle acts on the vortex in opposite ways in the two phases of the quasi-biennial oscillation (QBO), so it hides in the average.",
            [
                ("A solar signal that flips with the QBO", "labitzke", vx(2)),
                *(
                    [("Sudden warmings that depend on Sun and QBO", "warmings", extra_cards["warmings"])]
                    if "warmings" in extra_cards
                    else []
                ),
            ],
        )
    )

    body = f"""<article class="study">
  <p class="kicker">Study</p>
  <h1>{h1}</h1>
  <p class="dek">The Sun&rsquo;s 11-year cycle and the particles it sends are often credited with weakening the polar vortex
  and bringing cold winters. We tested the three routes most often proposed. {dek_ozone} In the winter vortex we detect
  no effect, though the record is too short to rule out one of a few metres per second.</p>

  <figure><div class="art-wide">{F.cartoon_routes()}</div><div class="art-narrow">{F.cartoon_routes(0)}{F.cartoon_routes(1)}</div>
   <ul class="keys">
    <li><b class="n">1</b><span><b>Ultraviolet.</b> More ultraviolet at solar maximum makes more ozone and warms the tropical stratosphere.</span></li>
    <li><b class="n">2</b><span><b>Particles.</b> Energetic particles make nitrogen oxides that sink over the dark pole and destroy ozone.</span></li>
    <li><b class="n">3</b><span><b>The QBO.</b> The tropical winds that reverse every 14 months or so are said to flip the Sun&rsquo;s effect.</span></li>
   </ul>
   <figcaption>A slice of the winter atmosphere from the equator to the North Pole, with the three routes proposed from the Sun
   to the polar vortex, the belt of westerly winds around the winter pole. Not to scale.</figcaption></figure>

  <h2 id="routes">Three routes, each tested</h2>
  <p>Each route is a chain that ends in the polar vortex. We tested the first link of each and the vortex itself.</p>
  <div class="routes">{routes}</div>
  <div class="stats">
   <div class="stat"><b>{num(long[lb]["beta"])}%</b><span>tropical upper-stratosphere ozone per 100 units of solar flux in the record from 1970{"" if a_sig else ", a descriptive look that the planned test from 1984 does not confirm"}</span></div>
   <div class="stat"><b>{P["n"]} winters</b><span>of polar vortex winds, holding {COUNT[len(swings)]} solar maxima whose cycles rose by {sw_lo:.0f} to {sw_hi:.0f} flux units</span></div>
   <div class="stat"><b>{span(*f_ci, 0)}&nbsp;m/s</b><span>the change in the vortex wind per 100 flux units that the record allows; the wind varies by {sd_djf:.0f}&nbsp;m/s from winter to winter</span></div>
  </div>
  <p>&ldquo;Not detected&rdquo; does not mean absent. Beside each verdict is a 95% interval, the range of effects the
  record is consistent with. For the solar cycle it is given per 100 units of solar flux; for geomagnetic activity, per
  standard deviation of the winter&rsquo;s value (about {sd_a:.0f} Ap units).</p>
  <p>How large would a solar effect have to be for this record to find it four times in five? We planted effects of
  known size in synthetic winters and ran the same test on them. About {mde:.0f}&nbsp;m/s per 100 flux units for the
  December&ndash;February wind with no correction for the twelve tests, about {mde_holm:.0f} with the correction used here,
  and {min(mde_month):.0f} to {max(mde_month):.0f} for a single month without it. Smaller effects are missed more often than one time in five.
  The correction costs this much because the surrogate series keep the 11-year rhythm: some fall partly into step with
  the real cycle and reproduce part of any real effect, so a very small p is hard to reach.</p>

  <h2 id="ozone"><span class="n">1</span>Does the solar cycle change stratospheric ozone?</h2>
  <div class="split">
   <div>
    <p><b>The claim.</b> Ultraviolet light makes ozone, and the Sun&rsquo;s ultraviolet output rises by several percent from
    solar minimum to maximum, so the upper stratosphere should hold more ozone at solar maximum. That extra ozone and
    the heating it brings are the first step of the ultraviolet route ({cite("haigh94", "haigh96")}).</p>
    <p><b>The test.</b> Monthly ozone in six layers between 16 and 1&nbsp;hPa over the tropics (20&deg;S&ndash;20&deg;N) in
    NASA&rsquo;s merged SBUV satellite record, {A2["months"][:4]}&ndash;{A2["months"][-7:-3]}, against the 10.7&nbsp;cm solar flux. This
    record replaced the one named in the plan after the first results had been seen (see
    <a href="#method">how the tests were run</a>).</p>
   </div>
   <figure>{F.cartoon_ozone()}<figcaption>How ultraviolet light makes ozone.</figcaption></figure>
  </div>
  {fig_ozone}
  <div class="result"><p><b>The result.</b> Since 1984 ozone is higher at solar maximum in {"every" if a_same else "most"} layer{"" if a_same else "s"}, by {a_range} per 100
  units of flux, but {a_verdict}. Over the longer record from 1970, which holds five solar cycles and was a descriptive
  look and not the planned test, the response is {l_range}, and {long_sig} of the six layers pass{"es" if long_sig == 1 else ""} the same correction. A solar
  cycle in this record rose by {sw_lo:.0f} to {sw_hi:.0f} units from minimum to maximum, so the swing in tropical ozone over a cycle is
  about {long[lb]["beta"] * sw_lo / 100:.0f} to {long[lb]["beta"] * sw_hi / 100:.0f} percent where it is clearest. Other satellite records give from about 1% to about 4% per
  cycle, and an earlier version of this one was among the smallest ({cite("maycock16")}). The record joins several
  instruments. An offset between them could pass for a solar signal, and the errors of the fit make no allowance for
  one, so the p values of the longer record may be too small.</p></div>
  {table(["Layer (hPa)", "Since 1984 (% per 100 units)", "Corrected p", "Since 1970 (%)", "Corrected p"], a_rows)}

  <h3 id="two-ozones">Tropical ozone and polar ozone are different problems</h3>
  <div class="split">
   <div>
    <p><b>In the tropical upper stratosphere</b> ozone is made on the spot. Sunlight makes it and destroys it within
    days, so the amount follows the ultraviolet arriving and changes little from year to year. That is where the solar
    cycle should show directly, and where even a one-percent change can be found in a long record.</p>
    <p><b>Over the winter pole</b> there is no sunlight, so none is made. The ozone there was carried in by the slow
    overturning that moves air from the tropics toward the poles and downward ({cite("butchart14")}), and it lasts for months. How much there is
    depends on how the air sank and mixed that winter: at {B2["layer_hpa"][1]:.1f}&ndash;{B2["layer_hpa"][0]:.0f}&nbsp;hPa it swings by {sw[0]:.0f} to {sw[1]:.0f}%
    from one winter to the next. The route proposed for the Sun to reach it is particles, which add nitrogen oxides to the
    sinking air, and a loss of a few percent is hard to see against swings that large.</p>
    <p>So the two routes are tested in different places, and a signal in one says nothing about the other.</p>
   </div>
   <figure>{F.cartoon_two_ozones()}<figcaption>Where ozone is made and where it ends up. Most of the atmosphere&rsquo;s
   ozone sits at high latitudes although it is made in the tropics. Not to scale.</figcaption></figure>
  </div>

  <h2 id="particles"><span class="n">2</span>Do energetic particles destroy polar ozone?</h2>
  <div class="split">
   <div>
    <p><b>The claim.</b> Energetic particles make nitrogen oxides high above the stratosphere. In the polar night nothing
    destroys them, the air inside the vortex sinks, and by late winter they reach the upper stratosphere, where they
    destroy ozone once sunlight returns ({cite("randall07", "funke14", "damiani16")}). Geomagnetic activity is the usual proxy for how many particles arrived.</p>
    <p><b>The test.</b> Ozone at {B2["layer_hpa"][1]:.1f}&ndash;{B2["layer_hpa"][0]:.0f}&nbsp;hPa over each polar cap (66&ndash;82&deg;) in Aura MLS, which sees
    ozone through the polar night, from {south["years"][0]}: {full[north["primary"][0]["month"]]} to {full[north["primary"][-1]["month"]]} in the north against the
    geomagnetic activity of {full[north["ap_window"][0]]}&ndash;{full[north["ap_window"][-1]]}, and {full[south["primary"][0]["month"]]} to {full[south["primary"][-1]["month"]]} in the south against that of
    {full[south["ap_window"][0]]}&ndash;{full[south["ap_window"][-1]]}. This record too replaced the one named in the plan.</p>
   </div>
   <figure>{F.cartoon_particles()}<figcaption>The particle route over the winter pole. Not to scale.</figcaption></figure>
  </div>
  {fig_particles}
  <div class="result"><p><b>The result.</b> {b_south}</p><p>{b_north} With about twenty winters this record can confirm a large
  loss but not a loss of a few percent.</p></div>
  {fig_particles_map}
  {table(["Hemisphere and month", "Ozone (% per standard deviation, 95% interval)", "p", "Corrected p", "Winters"], b_rows(south, "South") + b_rows(north, "North"))}

  <h2 id="temperature"><span class="n">3</span>Do particles change the polar stratosphere&rsquo;s temperature?</h2>
  <div class="split">
   <div>
    <p><b>The claim.</b> Less ozone should mean less infrared cooling in the dark, so a slightly warmer upper stratosphere
  in midwinter, and less solar heating once the sun returns, so a colder polar stratosphere and a stronger vortex in
  late winter. {cite("seppala13")} report a stronger late-winter vortex after geomagnetically active periods in reanalyses,
  mainly under high solar activity or a westerly QBO; {cite("salminen19")}, with measured electron fluxes, find it
  stronger when the QBO is easterly. We test no such conditional effect.</p>
  <p><b>The test.</b> The temperature of the cap north of 65&deg;N in MERRA-2 over {D["n"]} winters from 1980/81, against
  geomagnetic activity and the solar cycle: an upper layer (1&ndash;5&nbsp;hPa) and a lower one (30&ndash;100&nbsp;hPa), each in
  December&ndash;January and in February&ndash;March.</p>
   </div>
   <figure><div class="panel solo">{fig_temp_forest}</div><figcaption>The cap&rsquo;s temperature for one standard deviation of
   geomagnetic activity and of the solar cycle, with 95% intervals.{d_zero}</figcaption></figure>
  </div>
  {fig_temp}
  <div class="result"><p><b>The result.</b> {"A response is found." if d_any else "No response is found in any of the four, and the late-winter lower stratosphere, where the mechanism predicts cooling, shows " + num(D["ap"]["beta"][3]) + "&nbsp;K."}
  The 95% intervals reach {min(lims):.1f} to {max(lims):.1f}&nbsp;K for one standard deviation of geomagnetic activity, against a
  year-to-year spread of {min(D["sd"]):.0f} to {max(D["sd"]):.0f}&nbsp;K, so a change of a kelvin or two is not excluded. Adding a trend to the fit
  moves the estimates by at most {d_trend:.1f}&nbsp;K. Reanalysis temperatures near 1&nbsp;hPa also carry steps where the
  satellite instruments change, which this test does not remove.</p></div>
  {table(["Layer and months", "Geomagnetic activity (K)", "p", "Solar cycle (K)", "p", "Year-to-year spread (K)"], d_rows)}

  <h2 id="vortex"><span class="n">4</span>Does the Sun change the winter polar vortex?</h2>
  <p><b>The claims.</b> That the solar cycle changes the strength of the vortex ({cite("kodera02")}; reviewed in
  {cite("gray10")}), with a quiet Sun often blamed for a weak vortex and cold winters; that energetic particles strengthen
  it ({cite("seppala13")}); and that the solar cycle shows in the vortex only once the winters are sorted by the QBO
  ({cite("labitzke88")}).</p>
  <p><b>The test.</b> The westerly wind at 60&deg;N and 10&nbsp;hPa in December, January, February and the three together,
  in {P["n"]} winters between {P["winters"][0]} and {P["winters"][-1]}. The QBO and El&nbsp;Ni&ntilde;o are accounted for first, then the
  solar cycle, geomagnetic activity and the solar cycle&rsquo;s interaction with the QBO.</p>
  {fig_timeline}
  {fig_scatter}
  <div class="result"><p><b>The result.</b> {c_verdict} For the December&ndash;February wind the estimate is {num(f_est)}&nbsp;m/s per 100
  units of solar flux (95% interval {span(*f_ci)}) and {num(P["beta"][1][j])}&nbsp;m/s per standard deviation of geomagnetic activity
  ({span(*a_ci)}). The QBO and El&nbsp;Ni&ntilde;o together explain {P["r2"][0][j] * 100:.0f}% of the winter-to-winter changes{"" if any(q < ALPHA for q in m0_p) else f", though none of the three is significant by itself in this fit (together they are, {pval(m0_joint)})"}; adding both solar terms
  raises that by {P["dr2"][0][j] * 100:.1f} points ({pval(P["p_dr2"][0][j])}). {sat_note} {trend_note(P, P["beta"][0], "&nbsp;m/s")}</p>
  <p>{pattern} We tested one index of the vortex; the routes it does not cover are listed
  <a href="#method">below</a>.</p>
  <p>Two published studies point the same way. {cite("chiodo19")} find no solar-cycle signal in the winter North
  Atlantic Oscillation before the mid-1960s, a marginal one since, and none in a climate model driven by the observed
  Sun. And among the climate models that resolve the stratosphere, the polar jet&rsquo;s response to the solar cycle
  differs from one model to the next ({cite("mitchell15")}).</p></div>
  {fig_drivers}
  <p><b>On the map.</b> The test follows the wind at one latitude. The same fit at every point of the 10&nbsp;hPa map
  asks whether the Sun moves the vortex somewhere that index does not see. {v_told}</p>
  {fig_vortex_maps}
  {table([f"Wind (m/s per standard deviation; multiply the solar column by {per100:.1f} for 100 flux units)", "Solar cycle", "p", "Geomagnetic activity", "p", "Solar cycle &times; QBO", "p"], c_rows)}

  <h3 id="labitzke">The QBO route</h3>
  <div class="split">
   <div>
  <p>The QBO, the wind over the equator that reverses about every 14 months ({cite("baldwin01")}), is known to affect
  the vortex by itself ({cite("holton80")}). {cite("labitzke87")} and {cite("labitzke88")} proposed that the vortex
  answers the solar cycle in opposite ways in its two phases; later analyses include {cite("camp07")}, and the QBO&rsquo;s
  influence on the vortex is reviewed in {cite("anstey14")}. Over all {P["n"]} winters, the correlation between the solar cycle and the January&ndash;February wind is
  {num(lab["west"]["r"], 2)} in the {lab["west"]["n"]} westerly winters and {num(lab["east"]["r"], 2)} in the {lab["east"]["n"]} easterly ones. The
  interaction term in the test asks the same question and is {"significant" if any(p < ALPHA for p in P["p_holm"][2]) else "not significant"}: its smallest p before
  correction is {P["p_sur"][2][low_m]:.2f}, in {full.get(tg[low_m], "December&ndash;February")} (an ordinary t test gives {P["p_t"][2][low_m]:.2f}; the two differ more for this term than for
  the others).</p>
   </div>
   <figure>{F.cartoon_qbo()}<figcaption>The claim: the vortex&rsquo;s answer to the Sun flips with the QBO.</figcaption></figure>
  </div>
  {fig_qbo}
  <div class="result"><p><b>Not reproduced in recent winters, with our index.</b> {qbo_note}</p>
  <p class="small">The correlation between solar flux and the January&ndash;February vortex wind, by QBO phase:</p>{qbo_table}</div>
{more_html}
  <h2 id="method">How the tests were run</h2>
  <p><b>What was planned and what was added.</b> The questions and statistics were fixed in the analysis code before its
  first run, and every later change is recorded there as a numbered amendment. Two changes matter for reading this
  page: the temperature test was added after the others had been seen, and the split of the QBO winters by era, the
  checks on the northern ozone result and the wider intervals were added after a review of this page. A second review
  added the simulation of what the vortex test can find and the jet result with one winter left out. The maps of the
  wind were drawn last, with every result known: they describe, and no verdict rests on one.</p>
  <p><b>The fits.</b> Tropical ozone is fitted month by month with the solar flux, the QBO, El&nbsp;Ni&ntilde;o and a trend that
  turns in 1997, allowing for month-to-month memory. Polar ozone is fitted winter by winter with geomagnetic activity,
  the solar flux and a trend, and nothing for the state of the vortex. The vortex wind and the cap temperature are
  fitted with the QBO and El&nbsp;Ni&ntilde;o first, then the solar flux of November&ndash;January and the geomagnetic activity
  of October&ndash;December{", with no trend; a fit with a trend in the year added is reported beside each result as a check" if P.get("with_trend") else ""}.
  The months and winters after the large eruptions are left out.</p>
  <p><b>Significance.</b> Tests of one kind share a correction for multiple testing ({cite("holm79")}): the six ozone layers,
  each hemisphere&rsquo;s three months, and the twelve vortex tests (three terms in four periods). The dots on the maps
  and grids use a 5% false-discovery rate within each panel ({cite("bh95")}). Because about six solar cycles are few, each vortex and temperature p comes
  from 5,000 surrogate solar series with the real ones&rsquo; spectrum (phase randomisation, {cite("ebisuzaki97")};
  {C["surrogate_span"][:7]}&ndash;{C["surrogate_span"][-7:]}), and their intervals use the wider of the regression&rsquo;s standard
  error and the coefficient&rsquo;s spread across the surrogates, with Student&rsquo;s t for the winters in the fit. A p from
  the surrogates can therefore fall below 0.05 while the interval still includes zero.</p>
  <p><b>The winds.</b> ERA5 to 1979 and MERRA-2 after, joined on their eight shared years. The two agree there
  (correlation {J["u60_10"]["r"]:.3f}), but those are satellite years; before 1979 the wind at 10&nbsp;hPa rests on balloon
  soundings and is less certain. MERRA-2 months are means of the days held: {J["days_north"]["months_short"]} months lack some days,
  none with fewer than {J["days_north"]["fewest"]}. The maps use ERA5 alone. The code is
  <a href="https://github.com/scorvec/scorvec.github.io/blob/main/scripts/strat/solar_strat.py">solar_strat.py</a>; the maps are drawn by
  <a href="https://github.com/scorvec/scorvec.github.io/blob/main/scripts/strat/solar_strat_maps.py">solar_strat_maps.py</a>.</p>
  <p><b>What this leaves open.</b> Sixty winters hold about six solar cycles, and twenty hold two, so the tests can find
  only large effects. We followed one index of the vortex, the wind at 60&deg;N and 10&nbsp;hPa, in the same winter.
  Not tested: {"; ".join(u for u in untested if u)}; March and the waves that drive the vortex; the nitrogen oxides themselves, which satellites
  measure; a particle effect that depends on the QBO or the solar cycle; a response that reaches the weather
  below without passing through the vortex ({cite("simpson09")}) or through the tropical ocean ({cite("meehl09")}); and
  one delayed by years ({cite("gray13", "scaife13")}). The particle test does not allow for the water vapour that
  the Hunga Tonga eruption put into the southern stratosphere in 2022. These are also tests of the average response; a
  single winter may still owe something to the Sun.</p>

  <h2 id="data">Data</h2>
  <p class="small">Ozone: NASA&rsquo;s SBUV Merged Ozone Data v8.7 ({cite("frith14", "frith20", "ziemke21")}) and Aura MLS
  Level 3 monthly ozone v5 ({cite("schwartz21")}). Winds and temperature: ERA5 monthly means ({cite("hersbach20")}; contains
  modified Copernicus Climate Change Service information) and MERRA-2 ({cite("gelaro17")}; {cite("gmao15")}). Geomagnetic
  activity and solar flux: GFZ Potsdam ({cite("matzka21")}, CC&nbsp;BY&nbsp;4.0), with the 10.7&nbsp;cm flux from Natural
  Resources Canada ({cite("tapping13")}). El&nbsp;Ni&ntilde;o: the Oceanic Ni&ntilde;o Index ({cite("cpc")}).</p>

  <h2 id="refs">References</h2>
  {bibliography()}
  <p class="byline">Written by Claude, Anthropic's AI model, at the direction of <a href="/about.html">Shawn Corvec</a>, meteorologist. Published {dated(PUBLISHED)}. {"Not updated since." if day <= PUBLISHED else f"Revised {dated(day)} after a second review."}</p>
  <p class="ai-note"><b>Made with Claude Code.</b> This study was researched, coded and written by Claude, Anthropic's AI model, working in Claude Code. It has not been peer reviewed.</p>
</article>
"""
    ld = {
        "@context": "https://schema.org",
        "@type": "ScholarlyArticle",
        "headline": h1,
        "name": TITLE,
        "description": DESC,
        "url": URL,
        "inLanguage": "en",
        "datePublished": PUBLISHED,
        "dateModified": max(day, PUBLISHED),
        "author": {"@id": "https://scorvec.com/#person"},
        "image": [CARD],
        "keywords": "solar cycle, F10.7, geomagnetic activity, energetic particle precipitation, ozone, polar vortex, QBO, Labitzke, stratosphere",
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
<meta property="og:title" content="{h1}">
<meta property="og:description" content="{DESC}">
<meta property="og:url" content="{URL}">
<meta property="og:image" content="{CARD}">
<meta property="og:site_name" content="Shawn Corvec">
<meta name="twitter:card" content="summary_large_image">
<script type="application/ld+json">
{json.dumps(ld, indent=1, ensure_ascii=False)}
</script>
<link rel="stylesheet" href="/assets/site.css">
<script src="/assets/site.js" defer></script>
<style>{STYLE}</style>
</head>
<body>
<main>
{body}
</main>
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
