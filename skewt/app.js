/* Skew-T Explorer — all client-side.
   Data: recent soundings mirrored to the skewt-data branch by
   .github/workflows/skewt-data.yml — real-time North America from the Iowa
   Environmental Mesonet (IEM), the rest of the world in real time from the WMO
   WIS 2.0 Global Cache (BUFR from each national service); stations neither
   carries from NOAA NCEI IGRA v2's daily update; older dates straight from IGRA v2.
   Physics: SHARPlib via WebAssembly (sharplib.js/.wasm). */
"use strict";

const MISSING = -9999.0;
// ── data-branch fetching with host fallbacks ─────────────────────────────────
// The mirror/climatology/archive live on git branches (kept off main so the hourly
// force-pushes don't bloat the repo or churn Pages). Every branch fetch goes
// to the site's own CDN first (many work networks block
// raw.githubusercontent.com): frames.scorvec.com is a Bunny pull zone whose
// origin is raw.githubusercontent.com/scorvec/scorvec.github.io, so
// CDN/<branch>/<path> serves raw/<branch>/<path>. The edge ignores query
// strings, so CDN URLs carry none. Freshness: an Edge Rule holds /skewt-data/*
// (and /frames/*, /asos5-data/*) for 60 s at the edge and in the browser, so the
// live files are at most ~6 min old (60 s + raw's own ~5 min) — the hourly
// mirror's cadence is unaffected. skewt-archive (append-only day zips, never
// rewritten) and skewt-climo (rebuilt by hand) take the zone's
// year-long cache; skewt-climo.yml clears /skewt-climo/* after a rebuild.
// 404s are not cached at the edge (cache-control: no-cache), so a CDN 404 is the
// origin's own "file absent".
// Fallbacks, silent: raw.githubusercontent.com, then api.github.com (different
// domain, always fresh, ~60 req/h) and jsDelivr (widely whitelisted; caches
// branches up to ~12 h).
const GH_REPO = "scorvec/scorvec.github.io";
const CDN = "https://frames.scorvec.com/";
const GH_RAW = "https://raw.githubusercontent.com/" + GH_REPO + "/";
let cdnDown = 0;                    // CDN unreachable (refused / silent) this many times: skip it after 2
function fetchT(url, init, ms) {    // fetch with a time-to-headers budget (a silently dropped host hangs ~1 min)
  if (typeof AbortController !== "function") return fetch(url, init);
  const ctrl = new AbortController(), t = setTimeout(() => ctrl.abort(), ms);
  return fetch(url, Object.assign({}, init || {}, { signal: ctrl.signal })).finally(() => clearTimeout(t));
}
async function ghFetch(branch, path, bust, staticish) {
  const q = bust ? "?t=" + encodeURIComponent(bust) : "";
  // Fallback order matters on networks that block raw.githubusercontent:
  // api.github.com allows only ~60 anonymous requests/hour, so save it for
  // the fresh-critical files (manifest, anomalies, latest soundings).
  // Content that never changes once written (climo, archive zips, dated
  // soundings) passes `staticish` and prefers jsDelivr — its cache
  // staleness is harmless there, and the api quota stays alive for the
  // record map + "Extreme today" panel.
  const cdn = [`${CDN}${branch}/${path}`, null, 8000];
  const raw = [`${GH_RAW}${branch}/${path}${q}`, null, 8000];
  const api = [`https://api.github.com/repos/${GH_REPO}/contents/${path}?ref=${branch}`,
     { headers: { Accept: "application/vnd.github.raw" } }, 15000];
  const jsd = [`https://cdn.jsdelivr.net/gh/${GH_REPO}@${branch}/${path}`, null, 15000];
  const tries = (cdnDown >= 2 ? [] : [cdn]).concat(staticish ? [raw, jsd, api] : [raw, api, jsd]);
  for (let i = 0; i < tries.length; i++) {
    try {
      const r = await fetchT(tries[i][0], tries[i][1] || undefined, tries[i][2]);
      if (tries[i] === cdn) cdnDown = 0;
      if (r.ok) return r;
      if (r.status === 404 && i === 0) return r;   // host fine, file truly absent
    } catch (e) {                                  // blocked / offline / silent — try the next host
      if (tries[i] === cdn) cdnDown++;
    }
  }
  return { ok: false, status: 0 };
}
let climo = null, climoGid = null;                 // current station climatology
let lastProf = null, lastRes = null, lastDoy = null;
let lastValidDt = null;                 // "YYYY-MM-DD HH:MM" of the plotted sounding
let lastHourZ = 12;
let lastProfFull = null;              // un-thinned profile for the full-res mobile card
let EXPORT_PX = null, BARB_GAP = 22;  // overrides during full-res export
// design aspect (w/h) of each on-screen plot — fitCanvas() letterboxes to
// these and fitLayout() sizes the dialog so the two together fill its width
const PLOT_ASPECT = { skewt: 19 / 21, hodo: 14 / 15 };
const MOBILE_MQ = matchMedia("(max-width: 1020px)");   // mirrors the stacked-layout CSS breakpoint
const hourOf = s => { const m = /[T ](\d{2}):/.exec(String(s)); return m ? +m[1] : 12; };
function doyOf(ymd) {                     // "YYYY-MM-DD" -> 1..366 on a 366-slot calendar (29 Feb = 60, 1 Mar = 61 every year)
  const d = new Date(ymd.slice(0, 10) + "T00:00:00Z");
  const y = d.getUTCFullYear(), j0 = Date.UTC(y, 0, 1);
  const doy = Math.floor((d.getTime() - j0) / 864e5) + 1;
  const leap = (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
  return !leap && doy >= 60 ? doy + 1 : doy;
}
// climatology is anchored every 5 days; pick the nearest anchor (wrapping)
function climoSlot() {
  if (!climo || !climo.doy || lastDoy === null) return -1;
  let best = -1, bd = 1e9;
  climo.doy.forEach((a, i) => {
    let d = Math.abs(a - lastDoy); d = Math.min(d, 366 - d);
    if (d < bd) { bd = d; best = i; }
  });
  return best;
}
// The climatology is split by synoptic hour (climo.hr["00"], climo.hr["12"]): a
// launch within climo.tol hours of 00Z or 12Z ranks against that hour's launches
// only, and any other launch has no same-hour climatology. Older files pool
// every hour in climo.idx.
function synClass(h, tol = 3) {
  if (!isFinite(h)) return null;
  h = ((h % 24) + 24) % 24;
  for (const s of [0, 12]) { const d = Math.abs(h - s); if (Math.min(d, 24 - d) <= tol) return s; }
  return null;
}
const hzLabel = c => String(c).padStart(2, "0") + "Z";
function climoTab() {                    // per-index tables for the plotted launch's hour, or null
  if (!climo) return null;
  if (!climo.hr) return climo.idx || null;
  const c = synClass(lastHourZ, climo.tol);
  return c === null ? null : climo.hr[String(c).padStart(2, "0")] || null;
}
const climoTabs = () => !climo ? [] : climo.hr ? Object.values(climo.hr) : [climo.idx || {}];
// what the annual chart shows: the launch's own hour, else (no same-hour
// climatology) the station's first hour, without the dot for this launch
function climoView() {
  const same = climoTab();
  if (same || !climo || !climo.hr) return { T: same || {}, same: !!same, hz: null };
  const hz = Object.keys(climo.hr).sort()[0];
  return { T: hz ? climo.hr[hz] : {}, same: false, hz };
}
const climoCache = new Map();
async function loadClimo(gid) {
  if (!gid) { climo = null; climoGid = null; return; }
  if (gid === climoGid) return;
  climoGid = gid; climo = null;
  if (climoCache.has(gid)) { climo = climoCache.get(gid); refreshTables(); return; }
  try {
    const r = await ghFetch("skewt-climo", "climo/" + gid + ".json", null, true);
    const d = r.ok ? await r.json() : null;
    // only a station with no file is remembered as having none: a failed fetch is tried again next time
    if (d || r.status === 404) climoCache.set(gid, d);
    else if (gid === climoGid) climoGid = null;
    if (gid === climoGid) { climo = d; refreshTables(); }
  } catch (e) { if (gid === climoGid) climoGid = null; }
}
function refreshTables() {
  if (lastProf && lastRes && !modal.hidden) fillTables(lastProf, lastRes);
}
let climoNow = {};
const CLIMO_VARS = [
  ["pwat", "Precipitable water", "mm"], ["850t", "850 hPa temperature", "°C"],
  ["700t", "700 hPa temperature", "°C"], ["500t", "500 hPa temperature", "°C"],
  ["850td", "850 hPa dewpoint", "°C"], ["700td", "700 hPa dewpoint", "°C"],
  ["h500", "500 hPa height", "m"], ["thick", "1000–500 hPa thickness", "m"],
  ["fzl", "Freezing level (AGL)", "m"], ["wbz", "Wet-bulb 0 °C (AGL)", "m"],
  ["ecape", "ECAPE (MU)", "J/kg"], ["ship", "Significant Hail (SHIP)", ""],
  ["850spd", "850 hPa wind speed", "m/s"], ["250spd", "250 hPa wind speed", "m/s"],
];
const MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const climoModal = document.getElementById("climo-modal");
function openClimo() {
  if (!climo) return;
  const sel = document.getElementById("climo-var");
  const T = climoView().T;
  sel.innerHTML = CLIMO_VARS.filter(([k]) =>
    T[k] && (T[k].n || []).some(x => x >= 30))
    .map(([k, lab]) => `<option value="${k}">${lab}</option>`).join("");
  document.getElementById("climo-title").textContent =
    `${current.n || current.gid} · climatology`;
  climoModal.hidden = false;
  drawClimo(sel.value);
  drawClimoDist(sel.value);
}
function drawClimo(key) {
  const meta = CLIMO_VARS.find(v => v[0] === key) || [key, key, ""];
  const cv = document.getElementById("climo-canvas"), x = cv.getContext("2d");
  const W = cv.width, H = cv.height, L = 66, R = 22, T = 26, B = 46;
  x.clearRect(0, 0, W, H);
  const view = climoView();
  const A = view.T[key];
  if (!A) return;
  const D = climo.doy;

  // usable anchors only (thin windows are dropped by the builder)
  const ok = D.map((_, i) => A.p[i] && A.p[i][0] !== null && (A.n[i] || 0) >= 5);
  const vals = [];
  D.forEach((_, i) => { if (!ok[i]) return;
    vals.push(A.min[i], A.max[i]); });
  if (vals.length < 4) return;
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.05 || 1; lo -= pad; hi += pad;

  const px = d => L + (W - L - R) * (d - 1) / 365;
  const py = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));

  // grid
  x.strokeStyle = "#2a2a40"; x.fillStyle = "#b6b6cc"; x.font = "15px 'Source Sans 3', sans-serif";
  x.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * i / 4, yy = py(v);
    x.beginPath(); x.moveTo(L, yy); x.lineTo(W - R, yy); x.stroke();
    x.fillText(Math.round(v), L - 8, yy + 5);
  }
  x.textAlign = "center"; x.font = "600 14px 'Source Sans 3', sans-serif";
  const MSTART = [1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336];
  MSTART.forEach((d, m) => x.fillText(MON[m], px(d + 14), H - 16));

  // band between two percentile indices (or min/max arrays)
  const band = (getA, getB, col) => {
    x.fillStyle = col; x.beginPath();
    let started = false;
    D.forEach((d, i) => { if (!ok[i]) return;
      const xx = px(d), yy = py(getA(i));
      started ? x.lineTo(xx, yy) : x.moveTo(xx, yy); started = true; });
    for (let i = D.length - 1; i >= 0; i--) { if (!ok[i]) continue;
      x.lineTo(px(D[i]), py(getB(i))); }
    x.closePath(); x.fill();
  };
  // record envelope (all-time daily max/min), then the percentile bands
  band(i => A.max[i], i => A.min[i], "rgba(140,150,180,0.13)");
  band(i => A.p[i][6], i => A.p[i][2], "rgba(74,122,181,0.26)");   // p10-p90
  band(i => A.p[i][5], i => A.p[i][3], "rgba(74,122,181,0.38)");   // p25-p75

  const line = (get, col, w, dash) => {
    x.strokeStyle = col; x.lineWidth = w; x.setLineDash(dash || []);
    x.beginPath(); let st = false;
    D.forEach((d, i) => { if (!ok[i]) return;
      const xx = px(d), yy = py(get(i));
      st ? x.lineTo(xx, yy) : x.moveTo(xx, yy); st = true; });
    x.stroke(); x.setLineDash([]);
  };
  line(i => A.max[i], "#e0603a", 1.6);                 // record high envelope
  line(i => A.min[i], "#4a7ab5", 1.6);                 // record low envelope
  line(i => A.p[i][4], "#9fc4f5", 2.6);                // median

  // the sounding on display
  const cur = climoNow[key];
  if (view.same && isFinite(cur) && lastDoy !== null) {
    x.fillStyle = "#ffd60a"; x.beginPath(); x.arc(px(lastDoy), py(cur), 8, 0, 7); x.fill();
    x.strokeStyle = "#000"; x.lineWidth = 1.2; x.stroke();
  }

  // legend
  x.textAlign = "left"; x.font = "600 12px 'Source Sans 3', sans-serif";
  const key3 = [["#e0603a", "record high"], ["#4a7ab5", "record low"],
                ["#9fc4f5", "median"], ["rgba(74,122,181,0.55)", "10–90 / 25–75 %ile"]];
  let lx = L + 6;
  key3.forEach(([c, lab]) => {
    x.fillStyle = c; x.fillRect(lx, T - 16, 14, 5);
    x.fillStyle = "#a8a8c2"; x.fillText(lab, lx + 19, T - 11);
    lx += 22 + x.measureText(lab).width + 14;
  });
  const c = synClass(lastHourZ, climo.tol);
  const hrs = !climo.hr ? ""
    : view.same ? ` · ${hzLabel(c)} launches (±${climo.tol} h)`
    : ` · ${view.hz}Z launches; this ${hzLabel(lastHourZ)} launch has no same-hour climatology`;
  document.getElementById("climo-sub").textContent =
    `${meta[1]}${meta[2] ? " (" + meta[2] + ")" : ""} · ` +
    (climo.base ? `percentiles ${climo.base[0]}–${climo.base[1]}` +
      (A.tr ? ` at ${climo.base[1]}'s level (trend ${A.tr > 0 ? "+" : "−"}${Math.abs(A.tr)} a decade)` : "") + ", records "
      : "record ") +
    `${climo.yr0}–${climo.yr1}${hrs}`;
}

// ---- fog diagnostics (BUFKIT-style radiation-fog screening) ----
// Empirical fog/stratus probabilities: logistic models fit on 87,568 matched
// sounding-METAR pairs (14 co-located stations incl. Buenos Aires, 2006-2025).
// Features standardized with the training means/sds; missing features fall
// back to the training mean (standardized 0). Station-held-out AUC 0.89-0.92.
const FOG_MODEL = {"fog":{"mu":[3.5493,80.5304,4.1064,2.2102,1.8378,114.3392,41.5371,142.164,82.3222,72.5089,1.4016,0.996,443.6591,7.3728,10.2455,-0.0083,0.0013,0.9926],"sd":[3.6834,16.3206,3.9419,5.665,2.6478,154.3423,250.1182,471.2011,16.6885,23.5149,1.5727,7.1132,460.4216,4.2844,8.8232,0.7064,0.7077,0.0854],"w":[-7.1094,-0.043,1.9138,-0.6283,0.0184,-0.535,0.1701,0.017,-0.0878,2.6623,-0.056,0.1444,0.68,-0.043,-0.3321,0.111,-0.161,0.3622,-0.0711]},"strat10":{"mu":[3.5493,80.5304,4.1064,2.2102,1.8378,114.3392,41.5371,142.164,82.3222,72.5089,1.4016,0.996,443.6591,7.3728,10.2455,-0.0083,0.0013,0.9926],"sd":[3.6834,16.3206,3.9419,5.665,2.6478,154.3423,250.1182,471.2011,16.6885,23.5149,1.5727,7.1132,460.4216,4.2844,8.8232,0.7064,0.7077,0.0854],"w":[-6.2643,-2.1899,-2.4963,0.1273,-0.0937,-0.721,-0.4567,0.0536,0.2154,4.2937,-0.3149,-0.181,-0.1266,-2.1899,-0.8317,0.9305,-0.0806,-0.1061,0.0186]},"strat30":{"mu":[3.5493,80.5304,4.1064,2.2102,1.8378,114.3392,41.5371,142.164,82.3222,72.5089,1.4016,0.996,443.6591,7.3728,10.2455,-0.0083,0.0013,0.9926],"sd":[3.6834,16.3206,3.9419,5.665,2.6478,154.3423,250.1182,471.2011,16.6885,23.5149,1.5727,7.1132,460.4216,4.2844,8.8232,0.7064,0.7077,0.0854],"w":[-3.2605,-0.7998,-1.5181,0.1717,-0.0661,-0.3892,-0.5033,0.0778,0.3497,2.6957,0.4889,-0.1052,-0.7021,-0.7998,-0.7401,0.4621,-0.0805,-0.0387,0.0836]}};
const FOG_FEATS = ["dep_sfc","rh_sfc","spd_sfc","ri","inv_dt","inv_top","sat95_dep",
  "rh90_dep","rhmax_lo","rhmax_mid","dq_mix","lapse500","lcl_m","q_sfc","t_sfc",
  "sin_doy","cos_doy","is12z"];
function fogModelFeatures(prof) {
  const esw = tc => 6.112 * Math.exp(17.67 * tc / (tc + 243.5));
  const t0 = prof.T[0] - 273.15, d0 = prof.D[0] - 273.15;
  if (!isFinite(t0) || !isFinite(d0)) return null;
  const f = { dep_sfc: t0 - d0, rh_sfc: 100 * esw(d0) / esw(t0),
    lcl_m: 125 * (t0 - d0), t_sfc: t0,
    q_sfc: 622 * esw(d0) / (prof.P[0] / 100 - esw(d0)) };
  f.spd_sfc = isFinite(prof.U[0]) && isFinite(prof.wTopP) ? Math.hypot(prof.U[0], prof.V[0]) * KT : null;
  const rb = bulkRi(prof);
  f.ri = rb ? Math.max(-25, Math.min(25, rb.ri)) : null;
  const z0 = prof.H[0];
  let invDt = 0, invTop = 0, tmax = t0;
  let sat95 = 0, rh90 = 0, b95 = false, b90 = false, rhLo = 0, rhMid = 0;
  const qs = [];
  for (let i = 0; i < prof.P.length; i++) {
    const za = prof.H[i] - z0, tC = prof.T[i] - 273.15, dC = prof.D[i] - 273.15;
    if (za <= 1000 && isFinite(tC) && i > 0) {
      if (tC >= tmax - 0.05 && invTop >= 0) {
        tmax = Math.max(tmax, tC); invDt = tmax - t0; invTop = za;
      } else invTop = -1;                      // inversion scan stopped
    }
    if (za > 3000 || !isFinite(tC) || !isFinite(dC)) continue;
    const rh = 100 * esw(dC) / esw(tC);
    if (rh >= 95 && !b95) sat95 = za; else if (rh < 95) b95 = true;
    if (rh >= 90 && !b90) rh90 = za; else if (rh < 90) b90 = true;
    if (za <= 500) rhLo = Math.max(rhLo, rh);
    else if (za <= 1500) rhMid = Math.max(rhMid, rh);
    if (za <= 1500) qs.push([za, 622 * esw(dC) / (prof.P[i] / 100 - esw(dC))]);
  }
  f.inv_dt = invDt; f.inv_top = Math.max(0, invTop);
  f.sat95_dep = sat95; f.rh90_dep = rh90; f.rhmax_lo = rhLo; f.rhmax_mid = rhMid;
  const qlo = qs.filter(q => q[0] <= 300).map(q => q[1]);
  const qhi = qs.filter(q => q[0] >= 600 && q[0] <= 1200).map(q => q[1]);
  f.dq_mix = qlo.length && qhi.length
    ? qlo.reduce((a, b) => a + b) / qlo.length - qhi.reduce((a, b) => a + b) / qhi.length : null;
  let t500 = null;
  for (let i = 1; i < prof.P.length; i++) {
    const za = prof.H[i] - z0;
    if (za >= 500 && isFinite(prof.T[i]) && isFinite(prof.T[i - 1])) {
      const zp = prof.H[i - 1] - z0;
      const fr = (500 - zp) / Math.max(1, za - zp);
      t500 = (prof.T[i - 1] - 273.15) + fr * (prof.T[i] - prof.T[i - 1]); break;
    }
  }
  f.lapse500 = t500 !== null ? (t500 - t0) / 0.5 : null;
  const doy = lastDoy ?? 183;
  f.sin_doy = Math.sin(2 * Math.PI * doy / 366);
  f.cos_doy = Math.cos(2 * Math.PI * doy / 366);
  f.is12z = lastHourZ === 12 ? 1 : 0;
  return f;
}
function fogModelProbs(prof) {
  const f = fogModelFeatures(prof);
  if (!f) return null;
  const out = {};
  for (const [name, m] of Object.entries(FOG_MODEL)) {
    let z = m.w[0];
    for (let i = 0; i < FOG_FEATS.length; i++) {
      const v = f[FOG_FEATS[i]];
      if (v !== null && isFinite(v)) z += m.w[i + 1] * (v - m.mu[i]) / m.sd[i];
    }
    out[name] = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  }
  return out;
}
function fogRows(prof) {
  const T0 = prof.T[0] - 273.15, D0 = prof.D[0] - 273.15;
  if (!isFinite(T0) || !isFinite(D0))
    return [["Fog panel", "needs temperature and dewpoint — wind-only sounding"]];
  const spd0 = isFinite(prof.wTopP) ? Math.hypot(prof.U[0], prof.V[0]) * KT : NaN;   // no winds reported is not calm
  // FSI needs a real 850 level: at high-elevation stations interpP falls back
  // to the surface value for "850", which would fabricate the index
  const t850 = prof.P[0] > 87000 ? interpP(prof, "T", 85000) : NaN;
  const w8 = windAt(prof, Math.max(100, (interpHagl(prof, 85000) ?? 1500)));
  const v850 = w8 ? Math.hypot(w8[0], w8[1]) * KT : NaN;
  const fsi = (isFinite(t850)) ? 4 * T0 - 2 * ((t850 - 273.15) + D0) + v850 : NaN;
  const cat = !isFinite(fsi) ? "—" : fsi < 31 ? "HIGH risk" : fsi <= 55 ? "moderate" : "low";
  // surface-based inversion: T rising from the surface
  let invTop = null, invDT = 0;
  for (let i = 1; i < prof.P.length; i++) {
    if (!isFinite(prof.T[i]) || !isFinite(prof.T[i - 1])) break;
    if (prof.T[i] >= prof.T[i - 1] - 0.05) { invTop = prof.H[i] - prof.H[0]; invDT = prof.T[i] - prof.T[0]; }
    else break;
    if (prof.H[i] - prof.H[0] > 1500) break;
  }
  const rh500 = layerRH(prof, prof.P[0], Math.max(prof.P[0] - 6000, 50000));
  const rb = bulkRi(prof);
  const riTxt = !rb ? "—"
    : `${rb.ri > 25 ? ">25" : rb.ri < -25 ? "<-25" : rb.ri.toFixed(2)} over lowest ${Math.round(rb.dz)} m — ` +
      (rb.ri > 0.25 ? "stable, turbulence suppressed (surface decoupled)"
       : rb.ri >= 0 ? "weakly stable, mechanical mixing active"
       : "unstable, convective mixing");
  // dew vs frost: below 0 °C deposition happens at the FROST point, which sits
  // above the dew point (ice saturation < water saturation) — invert ice Magnus
  const tf = frostPtC(D0);
  const deposit = D0 > 0.2
    ? `dew (Td above freezing)${T0 - D0 <= 3 ? " — likely tonight with clear skies" : ""}`
    : D0 > -0.2 ? "dew/frost mix — Td right at freezing"
    : `FROST — frost point ${tf.toFixed(1)} °C, only ${Math.max(T0 - tf, 0).toFixed(1)} °C of cooling needed`;
  const mp = fogModelProbs(prof);
  const pct = v => v < 0.01 ? "<1%" : Math.round(v * 100) + "%";
  const probRows = mp ? [
    ["Fog probability", `${pct(mp.fog)} (vis \u2264 1 km at the airport now)`],
    ["Stratus \u2264 1 kft", `${pct(mp.strat10)} \u00b7 \u2264 3 kft: ${pct(mp.strat30)} (ceiling)`],
  ] : [];
  return [
    ...probRows,
    ["FSI", isFinite(fsi) ? `${fsi.toFixed(0)} — ${cat}` : "—"],
    ["Sfc T − Td", `${(T0 - D0).toFixed(1)} °C ${(T0 - D0) <= 2.5 ? "(near saturation)" : ""}`],
    ["Fog point (sfc Td)", `${D0.toFixed(1)} °C — cool ${(T0 - D0).toFixed(1)} °C to saturate`],
    ["If sfc cools to saturation", deposit],
    ["Surface wind", isFinite(spd0) ? windTxt(spd0 / KT) : "—"],
    ["Bulk Richardson", riTxt],
    ["Sfc inversion", invTop ? `yes — top ${Math.round(invTop)} m, +${invDT.toFixed(1)} °C` : "none detected"],
    ["Mean RH lowest 60 hPa", isFinite(rh500) ? rh500.toFixed(0) + " %" : "—"],
    ["Wet-bulb (sfc)", `${wetbulbC(T0, D0, prof.P[0]).toFixed(1)} °C`],
  ];
}
// Bulk Richardson number over the lowest resolved layer: buoyant suppression
// vs shear production of turbulence. Ri > ~0.25 means the surface layer is
// dynamically stable/decoupled — radiative cooling and moisture stay trapped.
function bulkRi(prof) {
  const z0 = prof.H[0];
  let i = 1;
  while (i < prof.P.length &&
         (prof.H[i] - z0 < 30 || !isFinite(prof.T[i]) || !isFinite(prof.U[i]))) i++;
  if (i >= prof.P.length || !isFinite(prof.T[0]) || !(prof.P[i] >= prof.wTopP - 1)) return null;
  const thv = k => {
    const dC = prof.D[k] - 273.15;
    const e = isFinite(dC) ? 6.112 * Math.exp(17.67 * dC / (dC + 243.5)) : 0;
    const r = 0.622 * e / (prof.P[k] / 100 - e);
    return prof.T[k] * (1 + 0.61 * r) * Math.pow(100000 / prof.P[k], 0.2854);
  };
  const dz = prof.H[i] - z0;
  const du = prof.U[i] - prof.U[0], dv = prof.V[i] - prof.V[0];
  const s2 = Math.max(du * du + dv * dv, 1e-4);
  return { ri: 9.80665 / (0.5 * (thv(0) + thv(i))) * (thv(i) - thv(0)) * dz / s2, dz };
}
function frostPtC(tdC) {
  const e = 6.112 * Math.exp(17.67 * tdC / (tdC + 243.5));
  return 272.62 * Math.log(e / 6.112) / (22.46 - Math.log(e / 6.112));
}
// PBL-zoom charts: T / Td / frost point vs height AGL (lowest ~2 km, where fog,
// frost and dew are decided) plus an RH strip showing the hydrolapse.
function drawFogCharts(prof) {
  const cv = document.getElementById("fog-canvas");
  const { W, H, ctx } = fitCanvas(cv);
  ctx.fillStyle = TH.panel; ctx.fillRect(0, 0, W, H);
  ctx.font = "13px 'Source Sans 3', sans-serif";
  const z0 = prof.H[0], pts = [];
  for (let i = 0; i < prof.P.length; i++) {
    const z = prof.H[i] - z0;
    if (z > 2300) break;
    if (!isFinite(prof.T[i])) continue;
    const t = prof.T[i] - 273.15, d = isFinite(prof.D[i]) ? prof.D[i] - 273.15 : NaN;
    const ev = isFinite(d) ? 6.112 * Math.exp(17.67 * d / (d + 243.5)) : NaN;
    pts.push({ z, t, d, p: prof.P[i], u: prof.U[i], v: prof.V[i],
      spd: isFinite(prof.U[i]) ? Math.hypot(prof.U[i], prof.V[i]) * windK() : NaN,
      f: isFinite(d) ? frostPtC(d) : NaN,
      w: isFinite(ev) ? 622 * ev / (prof.P[i] / 100 - ev) : NaN });
  }
  if (pts.length < 3) {
    ctx.fillStyle = TH.muted; ctx.fillText("not enough low-level data", 12, 20); return;
  }
  const zMax = Math.max(1000, pts[pts.length - 1].z);
  const Mg = { l: 58, t: 22, b: 28 }, wL = Math.round(W * 0.5), gap = 32;
  let xmin = 99, xmax = -99;
  for (const q of pts) {
    xmax = Math.max(xmax, q.t);
    if (isFinite(q.d)) xmin = Math.min(xmin, q.d);
    if (isFinite(q.f) && q.f <= 0.5) xmin = Math.min(xmin, q.f);
  }
  xmin = Math.floor(xmin) - 2; xmax = Math.ceil(xmax) + 2;
  const x = v => Mg.l + (v - xmin) / (xmax - xmin) * (wL - Mg.l - 6);
  const y = z => H - Mg.b - z / zMax * (H - Mg.t - Mg.b);
  let wTop = 0, sMax = 0;
  for (const q of pts) {
    if (isFinite(q.w)) wTop = Math.max(wTop, q.w);
    if (isFinite(q.spd)) sMax = Math.max(sMax, q.spd);
  }
  wTop = Math.max(1, Math.ceil(wTop * 1.15));
  sMax = Math.max(10, Math.ceil(sMax * 1.15 / 5) * 5);
  const rxL = wL + gap, rxR = rxL + (W - wL - 8 - 2 * gap) * 0.5;
  const sxL = rxR + gap, sxR = W - 8;
  const rx = v => rxL + v / wTop * (rxR - rxL);
  const sx = v => sxL + v / sMax * (sxR - sxL);
  // height grid across both panels
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let z = 0; z <= zMax; z += 500) {
    ctx.strokeStyle = TH.gridSub; ctx.beginPath();
    ctx.moveTo(Mg.l, y(z)); ctx.lineTo(wL - 6, y(z));
    ctx.moveTo(rx(0), y(z)); ctx.lineTo(rx(wTop), y(z));
    ctx.moveTo(sx(0), y(z)); ctx.lineTo(sx(sMax), y(z)); ctx.stroke();
    ctx.fillStyle = TH.muted; ctx.fillText(z ? z + " m" : "sfc", Mg.l - 4, y(z));
  }
  // temp ticks + 0C isotherm
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  const step = (xmax - xmin) > 24 ? 10 : 5;
  for (let v = Math.ceil(xmin / step) * step; v <= xmax; v += step) {
    ctx.strokeStyle = TH.gridSub; ctx.beginPath();
    ctx.moveTo(x(v), y(0)); ctx.lineTo(x(v), Mg.t); ctx.stroke();
    ctx.fillStyle = TH.muted; ctx.fillText(v + "\u00b0", x(v), y(0) + 4);
  }
  if (xmin < 0 && xmax > 0) {
    ctx.strokeStyle = TH.isotherm0; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(x(0), y(0)); ctx.lineTo(x(0), Mg.t); ctx.stroke();
    ctx.setLineDash([]); ctx.lineWidth = 1;
  }
  // inversion layers shaded
  for (let i = 1; i < pts.length; i++)
    if (pts[i].t > pts[i - 1].t + 0.02) {
      ctx.fillStyle = "rgba(255,159,10,0.10)";
      ctx.fillRect(Mg.l, y(pts[i].z), wL - 6 - Mg.l, y(pts[i - 1].z) - y(pts[i].z));
    }
  const trace = (key, color, dash, cond) => {
    ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.setLineDash(dash);
    ctx.beginPath(); let pen = false;
    for (const q of pts) {
      const ok = isFinite(q[key]) && (!cond || cond(q));
      if (!ok) { pen = false; continue; }
      pen ? ctx.lineTo(x(q[key]), y(q.z)) : ctx.moveTo(x(q[key]), y(q.z)); pen = true;
    }
    ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
  };
  trace("t", TH.temp, []);
  trace("d", TH.dwpt, []);
  trace("f", "#7dd8ff", [4, 3], q => q.f <= 0.5);   // frost pt only meaningful near/below 0C
  // mixing-ratio strip: constant w with height = well-mixed moisture that will
  // survive daytime mixing; a sharp surface spike is a shallow skin that won't
  ctx.strokeStyle = TH.grid; ctx.strokeRect(rx(0), Mg.t, rx(wTop) - rx(0), y(0) - Mg.t);
  const wSfc = pts.find(q => isFinite(q.w))?.w;
  if (isFinite(wSfc)) {
    ctx.strokeStyle = "rgba(255,159,10,0.75)"; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(rx(wSfc), y(0)); ctx.lineTo(rx(wSfc), Mg.t); ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillStyle = "rgba(48,209,88,0.14)";
  ctx.beginPath(); ctx.moveTo(rx(0), y(0)); let pen = false;
  for (const q of pts) if (isFinite(q.w)) ctx.lineTo(rx(q.w), y(q.z));
  ctx.lineTo(rx(0), y(Math.min(zMax, pts[pts.length - 1].z))); ctx.closePath(); ctx.fill();
  ctx.strokeStyle = TH.dwpt; ctx.lineWidth = 1.6; ctx.beginPath();
  for (const q of pts) if (isFinite(q.w)) { pen ? ctx.lineTo(rx(q.w), y(q.z)) : ctx.moveTo(rx(q.w), y(q.z)); pen = true; }
  ctx.stroke(); ctx.lineWidth = 1;
  ctx.textAlign = "center"; ctx.fillStyle = TH.muted;
  const wStep = wTop <= 2 ? 0.5 : wTop <= 5 ? 1 : wTop <= 12 ? 2 : 5;
  for (let v = 0; v <= wTop; v += wStep) ctx.fillText(v, rx(v), y(0) + 4);
  ctx.fillText("w g/kg", (rx(0) + rx(wTop)) / 2, 4);
  // wind strip: speed trace + barbs for direction (drainage flow, nocturnal jet)
  ctx.strokeStyle = TH.grid; ctx.strokeRect(sx(0), Mg.t, sx(sMax) - sx(0), y(0) - Mg.t);
  ctx.strokeStyle = TH.barb; ctx.lineWidth = 1.6; ctx.beginPath();
  let spen = false;
  for (const q of pts) if (isFinite(q.spd)) {
    spen ? ctx.lineTo(sx(q.spd), y(q.z)) : ctx.moveTo(sx(q.spd), y(q.z)); spen = true;
  }
  ctx.stroke(); ctx.lineWidth = 1;
  const bp = { P: [], U: [], V: [] }, py = new Map();
  for (const q of pts) if (isFinite(q.u)) {
    bp.P.push(q.p); bp.U.push(q.u); bp.V.push(q.v); py.set(q.p, y(q.z));
  }
  if (bp.P.length) {
    // a surface barb's staff stays inside the strip, off the axis numbers
    ctx.save(); ctx.beginPath(); ctx.rect(sx(0), Mg.t, sx(sMax) - sx(0), y(0) - Mg.t); ctx.clip();
    drawBarbs(ctx, bp, sxR - 18, pp => py.get(pp));
    ctx.restore();
  }
  ctx.textAlign = "center"; ctx.fillStyle = TH.muted;
  const sStep = sMax <= 20 ? 5 : sMax <= 50 ? 10 : 20;
  for (let v = 0; v <= sMax; v += sStep) ctx.fillText(v, sx(v), y(0) + 4);
  ctx.fillText("wind " + windU(), (sx(0) + sx(sMax)) / 2, 4);
  // legend
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  let lx = Mg.l;
  for (const [lab, col] of [["T", TH.temp], ["Td", TH.dwpt], ["frost pt", "#7dd8ff"], ["inversion", "rgba(255,159,10,0.7)"]]) {
    ctx.fillStyle = col; ctx.fillRect(lx, 8, 10, 3);
    ctx.fillStyle = TH.ink; ctx.fillText(lab, lx + 13, 13);
    lx += 13 + ctx.measureText(lab).width + 12;
  }
}
// ---- cloud layer estimate ----
// A level is "cloudy" when RH — with respect to ice below 0 C, where deposition
// saturates first — exceeds a height-dependent threshold (radiosonde humidity
// sensors read dry in cold air, so the bar drops with altitude).
function cloudLayers(prof) {
  const z0 = prof.H[0], levs = [];
  for (let i = 0; i < prof.P.length; i++) {
    const tC = prof.T[i] - 273.15, dC = prof.D[i] - 273.15;
    const z = prof.H[i] - z0;
    if (z > 15000) break;
    if (!isFinite(tC) || !isFinite(dC)) continue;
    const ew = 6.112 * Math.exp(17.67 * dC / (dC + 243.5));
    let rh = 100 * ew / (6.112 * Math.exp(17.67 * tC / (tC + 243.5)));
    const rhw = rh;                                  // water RH: the fog / near-surface test
    if (tC < 0) rh = Math.max(rh, 100 * ew / (6.112 * Math.exp(22.46 * tC / (tC + 272.62))));
    levs.push({ z, tC, rh: Math.min(rh, 105), rhw });
  }
  // calibrated against 49,259 METAR-verified cloud bases at 14 stations
  // (2006-2025): 85/80 beat 90/85 on both POD (0.77) and FAR (0.51)
  const thr = z => z < 2000 ? 85 : 80;
  const raw = [];
  let cur = null;
  for (const L of levs) {
    if (L.rh >= thr(L.z)) {
      if (!cur) cur = { base: L.z, top: L.z, tBase: L.tC, tTop: L.tC, maxRh: 0 };
      cur.top = L.z; cur.tTop = L.tC; cur.maxRh = Math.max(cur.maxRh, L.rh);
    } else if (cur) { raw.push(cur); cur = null; }
  }
  if (cur) raw.push(cur);
  const layers = [];
  for (const l of raw) {
    const prev = layers[layers.length - 1];
    if (prev && l.base - prev.top < 300) {
      prev.top = l.top; prev.tTop = l.tTop; prev.maxRh = Math.max(prev.maxRh, l.maxRh);
    } else layers.push(l);
  }
  return { layers, levs, thr };
}
// shared by the cloud pop-up and the key-number strip. bar 94 = CSI optimum;
// conf = fraction of matched layers in that peak-RH bin that verified as BKN/OVC
// ceilings in training.
// Near the ground: a surface reading at 94-96 % RH is mist/haze, not fog, and
// the ice-RH bar makes any cold surface layer look saturated. In a sample of
// 618 live soundings the plain 94 % bar called 90 "obscured (fog)"; only 1 of
// them had a fog-model probability >= 50 %, 48 had T-Td > 0.5 C at the surface
// and most were saturated at the surface level alone. So "obscured"
// needs water RH >= 97 % (T-Td <~ 0.4 C) continuously from the surface through
// >= 30 m; otherwise, inside a surface-based moist layer below 300 m, a ceiling
// base needs water RH >= 97 % held over >= 30 m (one wet level is not a deck).
// Above 300 m, and in layers that start aloft, the calibrated 94 % bar stands.
const CEIL_NEAR_M = 300, CEIL_SAT = 97, CEIL_DEPTH_M = 30;
function estCeiling(res) {
  if (!res || res.levs.length < 3) return undefined;
  const L = res.levs;
  // share of estimated bases 50 m-3 km with a BKN/OVC/VV at or below 12,000 ft, by RH class, from
  // scripts/skewt/verify_fog.py + verify_fog_score.py (airport launch sites, IGRA vs routine METARs); the score's
  // confidence check reports each class on the held-out years. fogport.py p_ceil must match this table.
  const pCeil = rh => rh >= 100 ? 85 : rh >= 98 ? 74 : rh >= 96 ? 65 : rh >= 94 ? 56 : 54;
  const runTop = i => { let j = i; while (j + 1 < L.length && L[j + 1].rhw >= CEIL_SAT) j++; return j; };
  const fog = L[0].z < 15 && L[0].rhw >= CEIL_SAT && L[runTop(0)].z >= CEIL_DEPTH_M;
  const mist = L[0].z < 15 && L[0].rh >= 94 && !fog;
  for (const l of res.layers) {
    if (l.maxRh < 94) continue;
    const sfcBased = l.base < 50;
    if (sfcBased && fog)
      return { zb: 0, top: l.top, satTop: L[runTop(0)].z, obscured: true, conf: pCeil(l.maxRh) };
    for (let i = 0; i < L.length; i++) {
      const v = L[i];
      if (v.z < Math.max(50, l.base - 1) || v.z > l.top + 1) continue;
      if (!sfcBased || v.z >= CEIL_NEAR_M) {
        if (v.rh >= 94) return { zb: v.z, top: l.top, obscured: false, conf: pCeil(l.maxRh), mist };
        continue;
      }
      if (v.rhw < CEIL_SAT) continue;
      const j = runTop(i);
      if (L[j].z - v.z >= CEIL_DEPTH_M) return { zb: v.z, top: l.top, obscured: false, conf: pCeil(l.maxRh), mist };
      i = j;
    }
  }
  return mist ? { none: true, mist } : null;
}
function cloudRows(res) {
  const fz = z => `${Math.round(z)} m / ${(z * 3.28084 / 1000).toFixed(1)} kft`;
  if (res.levs.length < 3)
    return [["Cloud layers", "needs temperature and dewpoint — no moisture profile"]];
  if (!res.layers.length)
    return [["Cloud layers", "none detected — column subsaturated at every level"]];
  const rows = [];
  // ceiling base = where RH first reaches the broken/overcast bar (94%) inside
  // the layer, not the 85% detection edge; near the ground see estCeiling
  const ec = estCeiling(res);
  const mistNote = ec && ec.mist ? " · surface near-saturated (mist/haze), not saturated through a layer — no fog" : "";
  rows.push(["Est. ceiling", !ec || ec.none ? "none — no likely ceiling layer" + mistNote
    : ec.obscured
    ? `obscured — saturated from the ground through ${Math.round(ec.satTop)} m (fog, or stratus down to the surface); ` +
      `moist layer top ${Math.round(ec.top)} m / ${(ec.top * 3.28084 / 1000).toFixed(1)} kft`
    : `${Math.round(ec.zb)} m / ${Math.round(ec.zb * 3.28084 / 100) * 100} ft AGL ` +
      `(~${ec.conf}% of similar layers verify as ceilings)` + mistNote]);
  res.layers.forEach((l, i) => {
    const lvl = l.base < 2000 ? "low" : l.base < 6000 ? "mid" : "high";
    const cov = l.maxRh >= 100 ? "likely broken/overcast"
      : l.maxRh >= 94 ? "broken possible" : "few/scattered";
    const lo = Math.min(l.tBase, l.tTop), hi = Math.max(l.tBase, l.tTop);
    const icing = lo < 0 && hi > -20;
    rows.push([`Layer ${i + 1} (${lvl})`,
      `${fz(l.base)} \u2192 ${fz(l.top)} \u00b7 ${Math.max(1, Math.round((l.top - l.base) / 10) * 10)} m thick \u00b7 ` +
      `peak RH ${Math.round(l.maxRh)}% \u00b7 ${cov}` +
      (icing ? " \u00b7 supercooled (icing range)" : "") +
      (lo <= -12 && hi >= -18 ? " \u00b7 spans DGZ (dendritic snow growth)" : "")]);
  });
  return rows;
}
function drawCloudChart(prof, res) {
  const cv = document.getElementById("cloud-canvas");
  const { W, H, ctx } = fitCanvas(cv);
  ctx.fillStyle = TH.panel; ctx.fillRect(0, 0, W, H);
  ctx.font = "13px 'Source Sans 3', sans-serif";
  const { layers, levs, thr } = res;
  if (levs.length < 3) {
    ctx.fillStyle = TH.muted; ctx.fillText("not enough moisture data", 12, 20); return;
  }
  const zTop = Math.min(15000, Math.max(8000, (layers.length ? layers[layers.length - 1].top : 0) + 2000,
    levs[levs.length - 1].z));
  const Mg = { l: 44, t: 20, b: 24 }, colR = Math.round(W * 0.5);
  const y = z => H - Mg.b - z / zTop * (H - Mg.t - Mg.b);
  const rxL = colR + 40, rxR = W - 44;
  const rx = v => rxL + v / 105 * (rxR - rxL);
  ctx.textBaseline = "middle";
  for (let z = 0; z <= zTop; z += 2000) {
    ctx.strokeStyle = TH.gridSub; ctx.beginPath();
    ctx.moveTo(Mg.l, y(z)); ctx.lineTo(colR - 6, y(z));
    ctx.moveTo(rx(0), y(z)); ctx.lineTo(rx(105), y(z)); ctx.stroke();
    ctx.fillStyle = TH.muted; ctx.textAlign = "right";
    ctx.fillText(z ? z / 1000 + " km" : "sfc", Mg.l - 4, y(z));
    ctx.textAlign = "left";
    ctx.fillText(z ? (z * 3.28084 / 1000).toFixed(0) + " kft" : "", rx(105) + 4, y(z));
  }
  // freezing level across the cloud column
  const zf = freezingLvlAgl(prof);
  if (isFinite(zf) && zf > 0 && zf < zTop) {
    ctx.strokeStyle = TH.isotherm0; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(Mg.l, y(zf)); ctx.lineTo(colR - 6, y(zf)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = TH.isotherm0; ctx.textAlign = "left";
    ctx.fillText("0\u00b0C", Mg.l + 2, y(zf) - 8);
  }
  // dendritic growth zone (-12 to -18 C): efficient snow growth where a
  // saturated layer intersects this band
  const dgz = [];
  for (let i = 1; i < levs.length; i++) {
    const a1 = levs[i - 1], b1 = levs[i];
    if (!isFinite(a1.tC) || !isFinite(b1.tC)) continue;
    const zAt = tt => a1.z + (tt - a1.tC) / ((b1.tC - a1.tC) || 1e-9) * (b1.z - a1.z);
    const cutz = [a1.z, b1.z];
    for (const tt of [-12, -18])
      if ((a1.tC - tt) * (b1.tC - tt) < 0) cutz.push(zAt(tt));
    cutz.sort((x1, x2) => x1 - x2);
    for (let k = 1; k < cutz.length; k++) {
      const zm = (cutz[k - 1] + cutz[k]) / 2;
      const tm = a1.tC + (zm - a1.z) / ((b1.z - a1.z) || 1e-9) * (b1.tC - a1.tC);
      if (tm <= -12 && tm >= -18 && cutz[k] > cutz[k - 1]) {
        const prev = dgz[dgz.length - 1];
        if (prev && cutz[k - 1] <= prev[1] + 1) prev[1] = cutz[k];
        else dgz.push([cutz[k - 1], cutz[k]]);
      }
    }
  }
  for (const [zb, zt] of dgz) {
    if (zb > zTop) continue;
    ctx.fillStyle = "rgba(100,210,255,0.09)";
    ctx.fillRect(Mg.l, y(Math.min(zt, zTop)), colR - 6 - Mg.l,
      Math.max(2, y(zb) - y(Math.min(zt, zTop))));
  }
  // cloud boxes, opacity by peak RH, colored by phase regime:
  // liquid (>0 C) white, supercooled (0 to -20 C) cyan, ice (<-20 C) violet
  const reg = tc => tc > 0 ? 0 : tc > -20 ? 1 : 2;
  const regCol = (r, a) => [`rgba(225,228,238,${a})`, `rgba(100,210,255,${a})`, `rgba(191,90,242,${a})`][r];
  const tAtZ = z => {
    for (let i = 1; i < levs.length; i++)
      if (levs[i].z >= z) {
        const f = (z - levs[i - 1].z) / Math.max(1, levs[i].z - levs[i - 1].z);
        return levs[i - 1].tC + f * (levs[i].tC - levs[i - 1].tC);
      }
    return levs[levs.length - 1].tC;
  };
  for (const l of layers) {
    const a = Math.min(0.85, 0.25 + (l.maxRh - 75) / 40);
    const hPx = Math.max(4, y(l.base) - y(l.top));
    // split the box at 0 C / -20 C crossings so each band wears its phase color
    const cuts = [l.base];
    for (let i = 1; i < levs.length; i++) {
      const a1 = levs[i - 1], b1 = levs[i];
      if (b1.z <= l.base || a1.z >= l.top) continue;
      for (const thrT of [0, -20]) {
        if ((a1.tC - thrT) * (b1.tC - thrT) < 0) {
          const zc = a1.z + (thrT - a1.tC) / (b1.tC - a1.tC) * (b1.z - a1.z);
          if (zc > l.base && zc < l.top) cuts.push(zc);
        }
      }
    }
    cuts.push(l.top); cuts.sort((x1, x2) => x1 - x2);
    for (let i = 1; i < cuts.length; i++) {
      const zb = cuts[i - 1], zt = cuts[i];
      ctx.fillStyle = regCol(reg(tAtZ((zb + zt) / 2)), a);
      ctx.fillRect(Mg.l + 10, y(zt), colR - Mg.l - 26, Math.max(2, y(zb) - y(zt)));
    }
    if (hPx >= 15) {
      ctx.fillStyle = "#0b0b12"; ctx.textAlign = "center";
      ctx.fillText(`${(l.base * 3.28084 / 1000).toFixed(1)}\u2013${(l.top * 3.28084 / 1000).toFixed(1)} kft`,
        (Mg.l + colR - 16) / 2, (y(l.top) + y(l.base)) / 2);
    }
  }
  // DGZ edges + label AFTER the cloud boxes — a supercooled deck otherwise
  // hides the band entirely
  for (const [zb, zt] of dgz) {
    if (zb > zTop) continue;
    const zt2 = Math.min(zt, zTop);
    ctx.strokeStyle = "rgba(100,210,255,0.8)"; ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(Mg.l, y(zb)); ctx.lineTo(colR - 6, y(zb));
    ctx.moveTo(Mg.l, y(zt2)); ctx.lineTo(colR - 6, y(zt2)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(140,225,255,0.95)"; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("DGZ", Mg.l + 3, (y(zb) + y(zt2)) / 2);
    ctx.textBaseline = "alphabetic";
  }
  // phase legend
  ctx.textAlign = "left"; ctx.textBaseline = "middle";
  let lx = Mg.l + 10;
  for (const [lab, r] of [["liquid", 0], ["supercooled", 1], ["ice", 2]]) {
    ctx.fillStyle = regCol(r, 0.8); ctx.fillRect(lx, H - 13, 9, 8);
    ctx.fillStyle = TH.muted; ctx.fillText(lab, lx + 12, H - 9);
    lx += 12 + 7 * lab.length + 12;
  }
  ctx.textBaseline = "alphabetic";
  // RH profile with the cloudy threshold
  ctx.strokeStyle = TH.grid; ctx.strokeRect(rx(0), Mg.t, rx(105) - rx(0), y(0) - Mg.t);
  ctx.strokeStyle = "rgba(255,159,10,0.65)"; ctx.setLineDash([4, 3]); ctx.beginPath();
  let tpen = false;
  for (let z = 0; z <= zTop; z += 100) {
    tpen ? ctx.lineTo(rx(thr(z)), y(z)) : ctx.moveTo(rx(thr(z)), y(z)); tpen = true;
  }
  ctx.stroke(); ctx.setLineDash([]);
  ctx.strokeStyle = TH.dwpt; ctx.lineWidth = 1.6; ctx.beginPath();
  let pen = false;
  for (const L of levs) { pen ? ctx.lineTo(rx(L.rh), y(L.z)) : ctx.moveTo(rx(L.rh), y(L.z)); pen = true; }
  ctx.stroke(); ctx.lineWidth = 1;
  ctx.fillStyle = TH.muted; ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const v of [0, 50, 80, 100]) ctx.fillText(v, rx(v), y(0) + 4);
  ctx.fillText("RH % (wrt ice below 0\u00b0C)", (rx(0) + rx(105)) / 2, 4);
  ctx.fillText("cloud layers", (Mg.l + colR) / 2, 4);
  ctx.textBaseline = "alphabetic";
}
document.getElementById("cloud-btn").addEventListener("click", () => {
  if (!lastProf) return;
  const res = cloudLayers(lastProf);
  document.getElementById("cloud-table").innerHTML =
    cloudRows(res).map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  document.getElementById("cloud-modal").hidden = false;
  requestAnimationFrame(() => { try { drawCloudChart(lastProf, res); } catch (e) {} });
});
document.getElementById("cloud-close").addEventListener("click",
  () => document.getElementById("cloud-modal").hidden = true);
document.getElementById("cloud-modal").addEventListener("click", e => {
  if (e.target.id === "cloud-modal") document.getElementById("cloud-modal").hidden = true;
});

document.getElementById("fog-btn").addEventListener("click", () => {
  if (!lastProf) return;
  document.getElementById("fog-table").innerHTML =
    fogRows(lastProf).map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  document.getElementById("fog-modal").hidden = false;
  requestAnimationFrame(() => { try { drawFogCharts(lastProf); } catch (e) {} });
});
document.getElementById("fog-close").addEventListener("click",
  () => document.getElementById("fog-modal").hidden = true);
document.getElementById("fog-modal").addEventListener("click", e => {
  if (e.target.id === "fog-modal") document.getElementById("fog-modal").hidden = true;
});

document.getElementById("climo-btn").addEventListener("click", openClimo);
document.getElementById("rec-btn").addEventListener("click", openRecords);
document.getElementById("rec-close").addEventListener("click",
  () => document.getElementById("rec-modal").hidden = true);
document.getElementById("rec-modal").addEventListener("click", e => {
  if (e.target.id === "rec-modal") document.getElementById("rec-modal").hidden = true;
});
document.getElementById("climo-var").addEventListener("change", e => {
  drawClimo(e.target.value); drawClimoDist(e.target.value);
});

// ---- distribution on this date, same synoptic hour ----
// The same-hour +/-10-day sample behind the shipped climatology, read from the
// period-of-record text (cached once per station).
function igraKeyVal(get, key) {
  const sl = pa => get(pa);
  const t85 = sl(85000), t70 = sl(70000), t50 = sl(50000);
  switch (key) {
    case "850t": return t85 && t85.t;
    case "850td": return t85 && t85.d;
    case "700t": return t70 && t70.t;
    case "700td": return t70 && t70.d;
    case "500t": return t50 && t50.t;
    case "h500": return t50 && t50.z;
    case "thick": { const b = sl(100000);
      return (t50 && b && t50.z !== null && b.z !== null) ? t50.z - b.z : null; }
    case "kidx": return (t85 && t70 && t50 && [t85.t, t85.d, t70.t, t70.d, t50.t].every(v => v !== null))
      ? t85.t - t50.t + t85.d - (t70.t - t70.d) : null;
    case "tott": return (t85 && t50 && [t85.t, t85.d, t50.t].every(v => v !== null))
      ? t85.t + t85.d - 2 * t50.t : null;
    case "850spd": return t85 && t85.s;
    case "250spd": { const t25 = sl(25000); return t25 && t25.s; }
    default: return null;
  }
}
function climoDistSamples(text, key, doyC, cls) {
  const out = [];
  let keep = false, levs = null;
  const flush = () => {
    if (!levs) return;
    const get = pa => levs.get(pa) || null;
    const v = igraKeyVal(get, key);
    if (v !== null && isFinite(v)) out.push(v);
  };
  for (const line of text.split("\n")) {
    if (line[0] === "#") {
      if (keep) flush();
      keep = false; levs = null;
      const mo = +line.slice(18, 20), dy = +line.slice(21, 23);
      let hr = +line.slice(24, 26);
      if (!(hr >= 0 && hr <= 23)) {           // no nominal hour: the release time (HHMM)
        const rt = +line.slice(27, 31), hh = Math.floor(rt / 100), mm = rt % 100;
        hr = hh >= 0 && hh <= 23 ? hh + (mm <= 59 ? mm / 60 : 0) : NaN;
      }
      if (synClass(hr) !== cls || !mo) continue;
      let d = Math.abs(doyOf(`2000-${String(mo).padStart(2, "0")}-${String(dy).padStart(2, "0")}`) - doyC);
      d = Math.min(d, 366 - d);
      if (d <= 10) { keep = true; levs = new Map(); }
    } else if (keep) {
      const pa = +line.slice(9, 15);
      if (![100000, 85000, 70000, 50000, 25000].includes(pa)) continue;
      const iv2 = (a, b) => { const v = parseInt(line.slice(a, b)); return (!isFinite(v) || v <= -8888) ? null : v; };
      const tt = iv2(22, 27), dpdp = iv2(34, 39), gph = iv2(16, 21), ws = iv2(46, 51);
      levs.set(pa, { t: tt !== null ? tt / 10 : null,
        d: (tt !== null && dpdp !== null) ? (tt - dpdp) / 10 : null,
        z: gph, s: ws !== null ? ws / 10 : null });
    }
  }
  if (keep) flush();
  return out;
}
async function drawClimoDist(key) {
  const note = document.getElementById("climo-hist-note");
  const cv = document.getElementById("climo-hist"), x = cv.getContext("2d");
  x.clearRect(0, 0, cv.width, cv.height);
  if (!current || !current.gid || lastDoy === null) { note.textContent = ""; return; }
  cv.hidden = false;
  if (["pwat", "fzl", "ecape", "ship"].includes(key)) {
    cv.hidden = true;                       // the dialog shrinks to the chart
    note.textContent = "distribution view: not available for this variable"; return;
  }
  if (!igraCache.has(current.gid + ":por")) {
    note.innerHTML = `<button id="climo-dist-load">load this station's full record to see ` +
      `the distribution on this date (tens of MB, cached)</button>`;
    document.getElementById("climo-dist-load").onclick = async () => {
      note.textContent = "downloading period of record…";
      try { await igraText(current.gid, 1900); } catch (e) { note.textContent = "download failed"; return; }
      drawClimoDist(document.getElementById("climo-var").value);
    };
    return;
  }
  const text = igraCache.get(current.gid + ":por");
  const cls = synClass(lastHourZ);
  if (cls === null) {
    cv.hidden = true;
    note.textContent = `no same-hour sample: this ${hzLabel(lastHourZ)} launch is more than 3 h from 00Z and 12Z`;
    return;
  }
  const vals = climoDistSamples(text, key, lastDoy, cls);
  if (vals.length < 30) { note.textContent = `only ${vals.length} same-hour soundings in the window`; return; }
  const cur = (() => {
    if (!lastProf) return NaN;
    const get = pa => {
      const tK = interpP(lastProf, "T", pa), dK = interpP(lastProf, "D", pa);
      const z = interpP(lastProf, "H", pa);
      return { t: isFinite(tK) ? tK - 273.15 : null, d: isFinite(dK) ? dK - 273.15 : null,
               z: isFinite(z) ? z : null };
    };
    const v = igraKeyVal(get, key);
    return v === null ? NaN : v;
  })();
  vals.sort((a, b) => a - b);
  const lo = vals[0], hi = vals[vals.length - 1], span = Math.max(hi - lo, 1e-6);
  const NB = 24, bins = new Array(NB).fill(0);
  for (const v of vals) bins[Math.min(NB - 1, Math.floor((v - lo) / span * NB))]++;
  const W = cv.width, H = cv.height, L = 66, R = 22, T = 16, B = 40;
  const bw = (W - L - R) / NB, peak = Math.max(...bins);
  x.fillStyle = "rgba(100,170,255,0.55)";
  bins.forEach((c, i) => {
    const h = c / peak * (H - T - B);
    x.fillRect(L + i * bw + 1, H - B - h, bw - 2, h);
  });
  x.strokeStyle = "#3a3a5c"; x.strokeRect(L, T, W - L - R, H - T - B);
  x.fillStyle = "#8b8ba3"; x.font = "20px 'Source Sans 3', sans-serif"; x.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const v = lo + span * i / 4;
    x.fillText(v.toFixed(Math.abs(span) > 20 ? 0 : 1), L + (W - L - R) * i / 4, H - B + 26);
  }
  if (isFinite(cur)) {
    const cx = L + Math.max(0, Math.min(1, (cur - lo) / span)) * (W - L - R);
    x.strokeStyle = "#ffd60a"; x.lineWidth = 3;
    x.beginPath(); x.moveTo(cx, T); x.lineTo(cx, H - B); x.stroke();
    const below = vals.filter(v => v < cur).length;
    note.textContent = `distribution of ${vals.length} soundings launched within 3 h of ${hzLabel(cls)} ` +
      `within ±10 days of this date · current value (yellow) sits at P${Math.round(100 * below / vals.length)} ` +
      `of the same-hour sample`;
  } else {
    note.textContent = `distribution of ${vals.length} soundings launched within 3 h of ${hzLabel(cls)} within ±10 days of this date`;
  }
}
document.getElementById("climo-close").addEventListener("click", () => climoModal.hidden = true);
climoModal.addEventListener("click", e => { if (e.target === climoModal) climoModal.hidden = true; });
// (Escape handling is centralized in the topmost-overlay keydown handler below)
const CLIMO_PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99];
const CLIMO_MIN_N = 30;                  // a percentile from 4 soundings is noise
// A record needs more (as flag_anomalies.py): ten years of soundings in the window, twenty for an all-time
// record, and a clear margin over the old mark, not a tie at the reports' rounding.
const CLIMO_REC_N = 210, CLIMO_ALL_N = 420;
const CLIMO_MARGIN = { h500: 10, thick: 10, pwat: 1, "850spd": 2, "250spd": 2, ecape: 100 };   // others 0.5 °C
// Only interesting at the top end: a sounding with no convective energy is in
// its normal state and calm air is no event, so a low ECAPE, SHIP or wind speed
// is noise, not news (the record watch applies the same list).
const CLIMO_HIGH_ONLY = new Set(["ecape", "ship", "850spd", "250spd"]);
// …and a value has to be big enough to MEAN anything. At Barrow the SHIP
// climatology is p10 = p50 = p90 = 0, so a SHIP of 0.01 scores "P99" — a record
// hail day in the Arctic. Percentiles are useless where the distribution is a
// spike at zero, so these indices also have to clear an absolute floor.
const CLIMO_FLOOR = { ecape: 100, ship: 0.5 };
// The record watch's gates, applied to the card too (flag_anomalies.py): a value outside
// what is possible anywhere is not ranked, and a record needs a full report (16 levels)
// and a value within 3 tail-spans of the old mark, beyond which it is a garbled report.
const CLIMO_PHYS = { h500: [4600, 6050], thick: [4700, 6050], "850t": [-60, 45], "700t": [-55, 35],
  "500t": [-60, 5], "850td": [-75, 27], "700td": [-75, 20], pwat: [0, 95], "850spd": [0, 110],
  "250spd": [0, 140], ecape: [0, 12000], ship: [0, 15] };
const CLIMO_REC_LEVELS = 16;
function climoPct(key, v) {                          // -> {pct, rec} or null
  if (!climo || !isFinite(v)) return null;
  const ph = CLIMO_PHYS[key];
  if (ph && (v < ph[0] || v > ph[1])) return null;
  const A = (climoTab() || {})[key];
  const s = A ? climoSlot() : -1;
  if (!A || s < 0 || !A.p[s] || A.p[s][0] === null || (A.n[s] || 0) < CLIMO_MIN_N)
    return null;
  const d = { p: A.p[s], min: A.min[s], max: A.max[s],
              minY: A.minY[s], maxY: A.maxY[s], nr: (A.nr || A.n)[s] };   // nr: the soundings behind the records
  const X = [d.min, ...d.p, d.max], Y = [0, ...CLIMO_PCTS, 100];
  let pct = v <= X[0] ? 0 : v >= X[X.length - 1] ? 100 : 50;
  for (let i = 1; i < X.length; i++) {
    if (v <= X[i]) { const f = (v - X[i - 1]) / ((X[i] - X[i - 1]) || 1);
      pct = Y[i - 1] + f * (Y[i] - Y[i - 1]); break; }
  }
  // A value tied with the bulk of the distribution is not an extreme. ECAPE is
  // zero on nearly every Antarctic sounding, so a zero there is the MEDIAN — yet
  // a naive percentile calls it P0. Require genuine separation from the middle.
  const degenerateLow = v >= d.p[3];      // not actually below the 25th
  const degenerateHigh = v <= d.p[5];     // not actually above the 75th
  if ((pct <= CLIMO_LO && degenerateLow) || (pct >= CLIMO_HI && degenerateHigh))
    return null;
  if (pct <= CLIMO_LO && CLIMO_HIGH_ONLY.has(key)) return null;   // low = a quiet day
  if (CLIMO_FLOOR[key] !== undefined && v < CLIMO_FLOOR[key]) return null;
  // no meaningful upper tail (the whole distribution is a spike): nothing to rank
  if (pct >= CLIMO_HI && !(d.p[6] > d.p[4])) return null;
  // A record carries WHAT it broke: the same-hour ±10-day mark by default,
  // escalating to the station's all-time extreme when it clears that too.
  // All-time is exact — every sounding lands inside some anchor window of its
  // hour, so the envelope's max over anchors and hours is the true
  // period-of-record extreme.
  let rec = null;
  const by = CLIMO_MARGIN[key] ?? 0.5, all = d.nr >= CLIMO_ALL_N;
  const fenced = CLIMO_FLOOR[key] !== undefined ||
    (v <= d.max + 3 * Math.max(d.p[8] - d.p[4], 1) && v >= d.min - 3 * Math.max(d.p[4] - d.p[0], 1));
  const long = d.nr >= CLIMO_REC_N && fenced && (!lastProf || lastProf.P.length >= CLIMO_REC_LEVELS);
  if (long && d.max !== null && v >= d.max + by && v > d.p[5]) {
    rec = { t: "high", y: d.maxY, prev: d.max };
    const at = climoAllTime(key, "high");
    if (all && at && v >= at.v + by) { rec.tier = "all"; rec.prev = at.v; rec.y = at.y; }
  } else if (long && d.min !== null && v <= d.min - by && v < d.p[3]) {
    rec = { t: "low", y: d.minY, prev: d.min };
    const at = climoAllTime(key, "low");
    if (all && at && v <= at.v - by) { rec.tier = "all"; rec.prev = at.v; rec.y = at.y; }
  }
  return { pct: Math.max(0, Math.min(100, pct)), rec };
}
// station all-time extreme for one index: scan every anchor's envelope, every hour
function climoAllTime(key, sense) {
  let best = null;
  for (const T of climoTabs()) {
    const A = T[key];
    if (!A) continue;
    for (let i = 0; i < A.max.length; i++) {
      const v = sense === "high" ? A.max[i] : A.min[i];
      const y = sense === "high" ? A.maxY[i] : A.minY[i];
      if (v === null || v === undefined) continue;
      if (!best || (sense === "high" ? v > best.v : v < best.v)) best = { v, y };
    }
  }
  return best;
}
// Only the tails are worth flagging: a value sitting at P53 is by definition
// unremarkable, and tagging it just adds noise. Nothing between p10 and p90 is
// colored or labelled; beyond that the tint ramps within the tail itself, so
// P91 is a whisper and P99 is loud.
const CLIMO_LO = 10, CLIMO_HI = 90;
function pctColor(pct) {
  const high = pct >= CLIMO_HI;
  const frac = high ? (pct - CLIMO_HI) / (100 - CLIMO_HI)   // 0 at p90 -> 1 at p100
                    : (CLIMO_LO - pct) / CLIMO_LO;          // 0 at p10 -> 1 at p0
  const a = 0.26 + 0.5 * Math.max(0, Math.min(1, frac));
  const c = high ? [224, 70, 55] : [56, 120, 216];          // red high / blue low
  return `rgba(${c[0]},${c[1]},${c[2]},${a.toFixed(2)})`;
}
// value cell HTML: tinted + labelled ONLY outside p10-p90; ★ + year on a record
function climoCell(key, v, txt) {
  const r = climoPct(key, v);
  if (!r) return txt;
  const notable = r.rec || r.pct >= CLIMO_HI || r.pct <= CLIMO_LO;
  if (!notable) return txt;                                  // unremarkable: plain
  const ord = Math.max(1, Math.min(99, Math.round(r.pct)));
  const tip = r.rec
    ? (r.rec.tier === "all"
        ? `ALL-TIME station record ${r.rec.t} — previous ${r.rec.prev} (${r.rec.y})`
        : `record ${r.rec.t} for this time of year (±10 days) — previous ${r.rec.prev} (${r.rec.y})`)
    : `${ord}th percentile for this time of year`;
  const hi = r.rec ? r.rec.t === "high" : r.pct >= CLIMO_HI;
  const star = r.rec
    ? ` <span class="rectag ${hi ? "hi" : "lo"}">${r.rec.tier === "all" ? "★★" : "★"}${String(r.rec.y).slice(2)}</span>`
    : "";
  const sub = r.rec ? "" : `<span class="pcttag ${hi ? "hi" : "lo"}">P${ord}</span>`;
  return `<span class="pctcell" style="background:${pctColor(r.pct)}" title="${tip}">${txt}${star}</span>${sub}`;
}

// ---- 🏆 station records drill-down: what stands, and what this sounding broke ----
function openRecords() {
  if (!climo) return;
  const fmtV = v => (v === null || v === undefined || !isFinite(v)) ? "—"
    : (+v).toFixed(Math.abs(v) >= 1000 ? 0 : 1);
  const cell = (r, sense, broken) => {
    if (!r) return "<td>—</td>";
    const bg = broken ? (sense === "high" ? "rgba(224,70,55,0.42)" : "rgba(56,120,216,0.45)") : "";
    // a freezing level at the ground is every sub-freezing launch, not a mark
    if (sense === "low" && r.v === 0) return "<td>at the surface</td>";
    return `<td${bg ? ` style="background:${bg}"` : ""}>${fmtV(r.v)}` +
           ` <span class="pctlab">${r.y}</span></td>`;
  };
  const rows = [], broke = [];
  const tab = climoTab() || {};
  for (const [k, name, unit] of CLIMO_VARS) {
    if (!climoTabs().some(T => T[k])) continue;
    const A = tab[k];
    // ECAPE/SHIP lows are quiet days, not records — blank their low columns
    const lowMeaningful = !CLIMO_HIGH_ONLY.has(k);
    const atHi = climoAllTime(k, "high");
    const atLo = lowMeaningful ? climoAllTime(k, "low") : null;
    if (!atHi) continue;
    const s = A ? climoSlot() : -1;
    const wOk = s >= 0 && A.max[s] !== null && ((A.nr || A.n)[s] || 0) >= CLIMO_MIN_N;
    const wHi = wOk ? { v: A.max[s], y: A.maxY[s] } : null;
    const wLo = wOk && lowMeaningful ? { v: A.min[s], y: A.minY[s] } : null;
    const cur = climoNow[k];
    // climoPct applies every honesty guard (degenerate tails, floors, spike
    // distributions) — the modal must not claim a record the tags wouldn't
    const rec = (isFinite(cur) ? (climoPct(k, cur) || {}).rec : null) || null;
    const lab = `${name}${unit ? ` <span class="pctlab">${unit}</span>` : ""}`;
    rows.push(`<tr><td>${lab}</td>` +
      cell(atLo, "low", rec && rec.t === "low" && rec.tier === "all") +
      cell(atHi, "high", rec && rec.t === "high" && rec.tier === "all") +
      cell(wLo, "low", rec && rec.t === "low") +
      cell(wHi, "high", rec && rec.t === "high") +
      `<td>${isFinite(cur) ? climoCell(k, cur, fmtV(cur)) : "—"}</td></tr>`);
    if (rec) broke.push(
      `<b>${name} ${fmtV(cur)}${unit ? " " + unit : ""}</b> — ` +
      (rec.tier === "all" ? "ALL-TIME station record" : "record for this time of year") +
      ` ${rec.t} (previous ${fmtV(rec.prev)}, ${rec.y})`);
  }
  const hc = climo.hr ? synClass(lastHourZ, climo.tol) : null;
  const hourHead = climo.hr ? (hc === null ? ", no same-hour climatology" : `, ${hzLabel(hc)}`) : "";
  document.getElementById("rec-title").textContent =
    `${(current && current.n) || "Station"} records`;
  document.getElementById("rec-table").innerHTML =
    `<tr><th></th><th colspan="2">all-time ${climo.yr0}–${climo.yr1}</th>` +
    `<th colspan="2">this time of year${hourHead} (±10 d)</th><th>this sounding</th></tr>` +
    `<tr><th></th><th>low</th><th>high</th><th>low</th><th>high</th><th></th></tr>` +
    rows.join("");
  document.getElementById("rec-note").innerHTML =
    (broke.length ? `<span style="color:#ff9f95">⚡ This sounding sets: ` +
      broke.join("; ") + `.</span><br>` : "") +
    `Records from this station's ${climo.yr0}–${climo.yr1} radiosonde archive` +
    (climo.hr
      ? `. "This time of year" pools launches at the same synoptic hour as this one (00Z or 12Z, ` +
        `within ${climo.tol} h) within ±10 days of the plotted date; all-time spans every 00Z and 12Z ` +
        `launch on record`
      : ` (00Z and 12Z pooled). "This time of year" pools soundings within ±10 days of the plotted ` +
        `date; all-time spans the whole period of record`) +
    `. The year shown is when the mark was set; ` +
    `a record has to clear the old mark by a margin (0.5 °C, 10 m, 1 mm, 2 m/s). Highlighted cells are marks this sounding takes over.`;
  document.getElementById("rec-modal").hidden = false;
}
const SPC = "https://www.spc.noaa.gov/exper/soundings";
const IEM = "https://mesonet.agron.iastate.edu/json/raob.py";
let iemMap = null;                                  // WMO -> ICAO (US/Canada)
fetch("iem_raob.json").then(r => r.ok ? r.json() : {}).then(m => { iemMap = m; })
  .catch(() => { iemMap = {}; });

// Most recent synoptic slots, newest first, stepping every SIX hours. Stepping
// 12 h only ever looked at 00Z/12Z, so a station launching off-hour (06Z/18Z)
// was never found. A source that doesn't publish that hour simply 404s and we
// fall through to the next slot.
function synopticSlots(n = 5) {
  const out = [];
  const now = new Date();
  let d = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate(),
                            Math.floor(now.getUTCHours() / 6) * 6));
  for (let k = 0; k < n; k++) {
    out.push({ y: d.getUTCFullYear(), mo: d.getUTCMonth() + 1, d: d.getUTCDate(),
               hh: d.getUTCHours() });
    d = new Date(d.getTime() - 6 * 3600e3);
  }
  return out;
}
// hours since a manifest timestamp ("YYYY-MM-DD HH:MM", UTC)
function ageHours(dt) {
  if (!dt) return Infinity;
  const ms = Date.parse(dt.replace(" ", "T") + ":00Z");
  return isFinite(ms) ? (Date.now() - ms) / 3600e3 : Infinity;
}
// Blue = reported at the most recent DUE regular slot (00Z or 12Z). A slot
// becomes due 2.5 h after its nominal time (balloons take ~2 h to reach the
// archive); 1.2 h of slack below covers early releases stamped before the
// nominal hour. Hours since that due slot:
function dueAgeH() {
  const slot = 43200e3, grace = 2.5 * 3600e3;
  const now = Date.now();
  let tdue = Math.floor(now / slot) * slot;
  if (now - tdue < grace) tdue -= slot;
  return (now - tdue) / 3600e3;
}
// A launch outside the 00Z/12Z routine is usually a SPECIAL release — an extra
// sounding fired ahead of severe weather or to sample a fast-evolving system —
// so it's worth spotting on the map rather than blending in with the synoptic
// crowd.
function launchHour(dt) {
  const m = /\s(\d{2}):/.exec(dt || "");
  return m ? parseInt(m[1], 10) : null;
}
const isOffHour = dt => { const h = launchHour(dt); return h !== null && h !== 0 && h !== 12; };
const p2 = n => String(n).padStart(2, "0");
// manifest entries carry their source: "IEM" (real time, North America), "ECCC" (real time, Canada:
// Environment and Climate Change Canada's MSC Datamart, the stations' own high-resolution BUFR), "WIS2"
// (real time, the rest of the world: WMO WIS 2.0 Global Cache, credited to the national service that
// sent it - entry.by, per launch entry.hx), "TAC" (real time, text-format GTS TEMP from services that send
// no BUFR - most of Africa - via the WIS 2.0 gateways; by = "TAC:<CCCC>") or "IGRA" (NOAA NCEI's daily
// IGRA v2 update — about a day behind, so never shown as live)
let centres = {};                // manifest: originating-centre code -> service name
const centreName = code => centres[code] || code || "unknown";
// station and centre names come from the data feeds: escaped wherever they go into HTML
const escH = x => String(x == null ? "" : x).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const srcLabel = (src, by) => src === "IGRA" ? "NOAA IGRA v2 daily update, about a day behind"
  : src === "WIS2" ? `real time, WMO WIS 2.0, from ${centreName(by)}`
  : src === "ECCC" ? "MSC Datamart real-time · Data Source: Environment and Climate Change Canada"
  : src === "TAC" ? `real time, WMO GTS TEMP, from ${centreName(by)}`
  : "real time, IEM";
// source of one held launch "YYYY-MM-DD HH:00" of a manifest entry -> [src, by]
function launchSrc(me, h) {
  if (!me) return ["IEM", null];
  const code = (me.hx && me.hx[h]) || me.by;
  if (!code) return [me.src, null];
  return code === "IEM" ? ["IEM", null] : code === "ECCC" ? ["ECCC", null]
    : code.startsWith("TAC:") ? ["TAC", code] : ["WIS2", code];
}
const viaTip = (src, by) => src === "WIS2" ? ` · via WMO WIS 2.0, from ${escH(centreName(by))}`
  : src === "ECCC" ? " · from Environment and Climate Change Canada (MSC Datamart)"
  : src === "TAC" ? ` · WMO GTS TEMP via WIS 2.0, from ${escH(centreName(by))}` : "";

// SPC/IEM report wind on only some levels; zero-filling the rest would drag the
// hodograph to the origin, so interpolate U/V across the gaps in log-p.
function fillWinds(o) {
  if (o.wTopP !== undefined) return;       // filled when it was read: a second pass would take the filled winds for measured
  const n = o.P.length, ok = [];
  for (let i = 0; i < n; i++) if (isFinite(o.U[i]) && isFinite(o.V[i])) ok.push(i);
  // the highest reported wind: the levels above it are filled for the parcel code only,
  // and no wind number is read from them (windAt, the level winds)
  o.wTopP = ok.length ? o.P[ok[ok.length - 1]] : Infinity;
  if (!ok.length) { for (let i = 0; i < n; i++) { o.U[i] = 0; o.V[i] = 0; } return; }
  for (let i = 0; i < n; i++) {
    if (isFinite(o.U[i]) && isFinite(o.V[i])) continue;
    let lo = null, hi = null;
    for (const j of ok) { if (j < i) lo = j; else { hi = j; break; } }
    if (lo === null) { o.U[i] = o.U[ok[0]]; o.V[i] = o.V[ok[0]]; }
    else if (hi === null) { o.U[i] = o.U[lo]; o.V[i] = o.V[lo]; }
    else {
      const f = Math.log(o.P[lo] / o.P[i]) / Math.log(o.P[lo] / o.P[hi]);
      o.U[i] = o.U[lo] + f * (o.U[hi] - o.U[lo]);
      o.V[i] = o.V[lo] + f * (o.V[hi] - o.V[lo]);
    }
  }
}

// SPC observed soundings — CORS-open and the fastest public US source (it
// carries 12Z about an hour before IEM does, at slightly coarser resolution)
function spcProfile(text) {
  if (!text || !text.includes("%RAW%")) return null;
  const tm = text.match(/([0-9]{6})\/([0-9]{4})/);
  const raw = text.split("%RAW%")[1].split("%END%")[0];
  const o = { P: [], H: [], T: [], D: [], U: [], V: [] };
  for (const line of raw.trim().split("\n")) {
    const c = line.split(",").map(s => parseFloat(s));
    if (c.length < 6) continue;
    const [pp, hh, tc, dc, wd, ws] = c;
    if (!(pp > 20) || !(tc > -9990)) continue;       // temperature required
    o.P.push(pp * 100);
    o.H.push(hh > -9990 ? hh : NaN);
    o.T.push(tc + 273.15);
    o.D.push(dc > -9990 ? dc + 273.15 : NaN);
    if (ws > -9990 && wd > -9990) {
      const wsms = ws / KT;
      o.U.push(-wsms * Math.sin(wd * Math.PI / 180));
      o.V.push(-wsms * Math.cos(wd * Math.PI / 180));
    } else { o.U.push(NaN); o.V.push(NaN); }   // filled below, never zeroed
  }
  if (o.P.length < 8) return null;
  fillWinds(o);
  const valid = tm ? `20${tm[1].slice(0, 2)}-${tm[1].slice(2, 4)}-${tm[1].slice(4, 6)} ` +
    `${tm[2].slice(0, 2)}:00` : "";
  return { prof: o, valid, src: "SPC real-time" };
}
// SPC files a few sites under an id that is not the ICAO minus its K (Albany is ALB at SPC, KALY at IEM;
// Key West is KEY at SPC, KEYW at IEM). iem_raob.json holds the online IEM code for each WMO
// number, not whichever of several historical codes came last (Albany KRME, retired 1955).
const SPC_ID = { "72518": "ALB", "72201": "KEY" };
async function fetchSPCRaw(wmo) {
  const icao = iemMap && iemMap[wmo];
  if (!icao || icao[0] !== "K") return null;         // SPC OBS = US sites
  const id3 = SPC_ID[wmo] || icao.slice(1);
  for (const s of synopticSlots()) {
    const stamp = String(s.y).slice(2) + p2(s.mo) + p2(s.d) + p2(s.hh);
    try {
      const r = await fetch(`${SPC}/${stamp}_OBS/${id3}.txt`);
      if (!r.ok) continue;
      const got = spcProfile(await r.text());
      if (got) return got;
    } catch (e) { /* older slot */ }
  }
  return null;
}

// IEM RAOB json — CORS-open, US + Canada, more levels but ~1 h behind SPC
function iemProfile(j) {
  const pr = j && j.profiles && j.profiles[0];
  if (!pr || !pr.profile) return null;
  const o = { P: [], H: [], T: [], D: [], U: [], V: [] };
  for (const L of pr.profile) {
    if (L.pres == null || L.tmpc == null || L.pres < 20) continue;
    o.P.push(L.pres * 100);
    o.H.push(L.hght == null ? NaN : L.hght);
    o.T.push(L.tmpc + 273.15);
    o.D.push(L.dwpc == null ? NaN : L.dwpc + 273.15);
    if (L.sknt != null && L.drct != null) {
      const ws = L.sknt / KT, wd = L.drct;
      o.U.push(-ws * Math.sin(wd * Math.PI / 180));
      o.V.push(-ws * Math.cos(wd * Math.PI / 180));
    } else { o.U.push(NaN); o.V.push(NaN); }
  }
  if (o.P.length < 8) return null;
  fillWinds(o);
  return { prof: o, valid: (pr.valid || "").slice(0, 16).replace("T", " "),
           src: "IEM real-time" };
}
async function fetchIEMRaw(wmo) {
  const icao = iemMap && iemMap[wmo];
  if (!icao) return null;
  for (const s of synopticSlots()) {
    const ts = `${s.y}${p2(s.mo)}${p2(s.d)}${p2(s.hh)}00`;
    try {
      const r = await fetch(`${IEM}?ts=${ts}&station=${icao}`);
      if (!r.ok) continue;
      const got = iemProfile(await r.json());
      if (got) return got;
    } catch (e) { /* older slot */ }
  }
  return null;
}
// Real-time fetches are memoised for 5 minutes: SPC walks back slot by slot (a 404 per missing
// slot), so a hover prefetch or a re-open would otherwise pay the whole walk again.
const rtMemo = new Map();
function memoRT(kind, wmo, fn) {
  const k = kind + wmo, hit = rtMemo.get(k);
  if (hit && Date.now() - hit.t < 300000) return hit.p;
  const pr = fn(wmo).catch(() => null);
  rtMemo.set(k, { t: Date.now(), p: pr });
  return pr;
}
const fetchSPC = wmo => memoRT("spc", wmo, fetchSPCRaw);
const fetchIEM = wmo => memoRT("iem", wmo, fetchIEMRaw);
// The map comes from the mirror (hourly, a launch hour is asked once it is >= 2 h old), a click/hover fetches the
// station live from SPC/IEM. When that live fetch finds a launch newer than the map's, restyle the station's marker
// on the spot - purple for an off-hour special, blue for a regular launch - so the map never contradicts the sounding
// on screen. No extra requests.
function noteLatest(id, valid) {
  if (!id || !valid || !/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$/.test(valid)) return;
  const e = entries[id];
  if (e && e.dt && e.dt >= valid) return;
  entries[id] = Object.assign({}, e || {}, { dt: valid, src: "IEM" });
  const rec = markerById[id]; if (!rec) return;
  const off = isOffHour(valid);
  rec.m.setStyle({ weight: 1.5, color: off ? MK.offRim : MK.liveRim, opacity: 1, fill: true,
                   fillColor: off ? MK.off : MK.live, fillOpacity: 0.95 });
  rec.m.setRadius(off ? RAD.live + 1 : RAD.live); rec.m.bringToFront();
  rec.m.setTooltipContent(`${escH(rec.n || id)} (${escH(id)}) · latest ${valid}Z (${Math.round(ageHours(valid))} h ago)` +
    (off ? ` <b style="color:${TIP.off}">· off-hour launch (${p2(launchHour(valid))}Z)</b>` : "") +
    " · found live; the map's own feed refreshes hourly");
}
function prefetchLatest(id) {                 // warm whatever loadSounding() will ask for first
  if (mode !== "latest" || !id) return;
  if (iemMap && iemMap[id]) { fetchSPC(id).then(g => g || fetchIEM(id)).then(g => { if (g) noteLatest(id, g.valid); }); return; }
  const s = entries[id];
  if (s && s.dt) ghFetch("skewt-data", "soundings/" + id + ".csv", s.dt).catch(() => {});
}
// NCEI serves the same IGRA files under /pub/data/igra/data/ (CORS-open, and outside the /data* tree its robots.txt
// disallows). A visitor opening a station fetches that ONE station's file — the mirror downloads no IGRA data.
const IGRA = "https://www.ncei.noaa.gov/pub/data/igra/data/";
const DAY_ARCHIVE_START = "2026-10-05";     // day-YYYYMMDD.zip bundles exist from here on
const dayZipCache = new Map();              // YYYYMMDD -> {filename: Uint8Array} | null
let M = null;                    // wasm module
let entries = {};                // mirror manifest: id -> {n, la, lo, dt, src}
const markerById = {};           // wmo id -> {m: circleMarker, n}: restyled when a click finds a newer launch (noteLatest)
let anomalies = {};              // wmo -> {dt, flags:[{k,lab,v,pct,sense}]} (record watch)
let igraStations = {};           // gid -> station meta (all 2,921 incl. closed)
let byWmo = {};                  // wmo id -> gid
let current = null;              // selected: {gid, id, n, e}  (model soundings: {model: true, id, n}; aircraft: {air, i, id, n})
// ?embed=model: the card alone, fed forecast soundings by models.html — see "model soundings" at the end
const EMBED = new URLSearchParams(location.search).get("embed") === "model";
const MS = { items: [], idx: 0, title: "", coords: "", model: "", pt: {}, kind: "model", stripLabel: "",   // kind "drop": recon.html dropsondes
             sid: undefined, asked: {}, wait: -1, shown: 0, chips: null };   // hours the host has yet to send: see "model soundings"
let plotTitle = "", plotCoords = "";
// drawn under the sounding on screen, on both plots: { prof, title, o (analysis output), name (short) }
let pinned = null;                 // one the reader pinned with Compare
let forecast = null;               // a model's at this station
const overlays = prof => [[pinned, "#9a9ab0"], [forecast, "#ffb454"]].filter(([x]) => x && x.prof !== prof);
let plotNote = "";               // secondary blurb (e.g. wind-only)
let selectedMarker = null;       // highlighted dot on the map
let mode = "latest";
let archHour = 12;
let archDate = new Date(Date.now() - 3 * 864e5).toISOString().slice(0, 10);
const igraCache = new Map();     // gid -> decompressed text
// fflate unzips the archive downloads only: it loads with the first one, not with the page
let fflateP = null;
const needFflate = () => fflateP || (fflateP = new Promise((ok, no) => {
  if (window.fflate) { ok(window.fflate); return; }
  const sc = document.createElement("script");
  sc.src = "vendor/fflate.js";
  sc.onload = () => ok(window.fflate);
  sc.onerror = () => { fflateP = null; no(new Error("fflate did not load")); };
  document.head.appendChild(sc);
}));

// ---------- wasm ----------
// Version the .wasm URL as well: sharplib.js resolves it itself, so without
// this a cached WASM could pair with fresh JS — mismatched out[] indices and
// silently wrong numbers, which is far worse than a crash. WASM_V is stamped by
// scripts/skewt/stamp_assets.py.
const WASM_V = "f8a6eed8";
const wasmReady = createSharp({
  locateFile: (f) => f.endsWith(".wasm") ? `${f}?v=${WASM_V}` : f,
  // SHARPlib's messages come after a failure compute() already handles (rc 2): a warning, not an error
  printErr: (t) => console.warn("SHARPlib: " + t),
}).then(mod => { M = mod; })
  .catch(e => { wasmFailed = String(e).slice(0, 120); });
let wasmFailed = null;

function f32(arr) {
  const p = M._malloc(arr.length * 4);
  M.HEAPF32.set(arr instanceof Float32Array ? arr : new Float32Array(arr), p / 4);
  return p;
}

// ---------- station map ----------
const COARSE = window.matchMedia && matchMedia("(pointer:coarse)").matches;
// Map marker palette — one place, shared by the markers, the legend card and the toolbar key.
// Each colour clears ~3:1 against the dark basemap; state pairs that colour-blind viewers could confuse are also
// split by SHAPE/SIZE (live = large with a light rim, special = larger still, stale = hollow ring, closed = small).
const MK = { live: "#5a8fd8", liveRim: "#dbe8ff", off: "#bf5af2", offRim: "#f0dcff", recent: "#33c495",
             recentRim: "#1f7a5e", stale: "#a3a9b2", closed: "#e0533f", closedRim: "#7a1f1f",
             rec: "#ff2d2d", p95: "#ff9a6e", sel: "#ffd60a", air: "#f3ead7", airRim: "#3a3428" };
// the same states as TEXT in a tooltip (Leaflet's tooltips are white): the marker colours fall under 4.5:1 there
const TIP = { off: "#7d22b3", rec: "#b3001b" };
const RAD = COARSE ? { closed: 5, active: 7, live: 10 } : { closed: 2.5, active: 4, live: 6 };
// opens on North America, fitted to the map's size; the rest of the world is a drag or a zoom away
const map = L.map("map", { worldCopyJump: true, preferCanvas: true, zoomSnap: 0.25 })
  .fitBounds([[22, -128], [56, -62]]);
Graticule.leaflet(map, L, true);
// mobile nav wraps after fonts/layout settle, resizing the map container —
// Leaflet must re-measure or tiles/markers render for stale geometry
addEventListener("resize", () => map.invalidateSize());
addEventListener("orientationchange", () => setTimeout(() => map.invalidateSize(), 200));
if (window.ResizeObserver) new ResizeObserver(() => map.invalidateSize())
  .observe(document.querySelector(".mapwrap"));
setTimeout(() => map.invalidateSize(), 400);
let redrawTimer = null;
function redrawCharts() {
  if (modal.hidden || !lastProf || !lastRes) return;
  inRender = true;                          // we draw right below — no double draw
  try { fitLayout(); } finally { inRender = false; }
  drawSkewT(lastProf, lastRes); drawHodo(lastProf, lastRes);
}
addEventListener("resize", () => { clearTimeout(redrawTimer); redrawTimer = setTimeout(redrawCharts, 120); });
if (window.ResizeObserver) new ResizeObserver(() => {
  clearTimeout(redrawTimer); redrawTimer = setTimeout(redrawCharts, 120);
}).observe(document.querySelector(".main"));
const modal = document.getElementById("modal");
function setStatus(text, busy = false) {
  for (const id of ["status", "mstatus"]) {
    const el = document.getElementById(id);
    if (el) { el.textContent = text; el.classList.toggle("busy", busy); }
  }
}
function openModal() { modal.hidden = false; sizePlots(); }
// give both plots their layout size before anything is drawn (a freshly
// opened card would otherwise show the canvases at their attribute size)
function sizePlots() { for (const id of ["skewt", "hodo"]) plotBox(document.getElementById(id)); }
function closeModal() {
  if (EMBED) { parent.postMessage({ type: "mv-close" }, location.origin); return; }   // the host closes its dock
  modal.hidden = true;
}
document.getElementById("close").onclick = closeModal;
modal.addEventListener("click", e => { if (e.target === modal) closeModal(); });
// Dialogs (the card and the overlays above it): on open the dialog takes the focus, Tab stays inside the topmost
// one, and on close the focus goes back to whatever opened it. Watching the hidden attribute covers every way an
// overlay opens or closes. Embedded (models.html, recon.html) the host's dock does this for the card.
const DLG = [];                                    // open overlays, newest last: {el, back}
const FOCUSABLE = 'button, [href], input, select, textarea, summary, [tabindex]:not([tabindex="-1"])';
if (EMBED) { const box = modal.querySelector('[role="dialog"]'); if (box) { box.removeAttribute("role"); box.removeAttribute("aria-modal"); } }
for (const id of ["modal", "png-view", "cloud-modal", "fog-modal", "rec-modal", "anom-modal", "trend-modal", "climo-modal"]) {
  const el = document.getElementById(id);
  if (!el) continue;
  new MutationObserver(() => {
    const i = DLG.findIndex(d => d.el === el);
    if (!el.hidden && i < 0) {
      DLG.push({ el, back: document.activeElement });
      const box = el.querySelector('[role="dialog"]') || el;
      if (!(EMBED && el === modal) && !box.contains(document.activeElement)) box.focus({ preventScroll: true });
    } else if (el.hidden && i >= 0) {
      const [d] = DLG.splice(i, 1), a = document.activeElement;
      if (d.back && d.back !== document.body && d.back.isConnected && (!a || a === document.body || el.contains(a)))
        d.back.focus({ preventScroll: true });
    }
  }).observe(el, { attributes: true, attributeFilter: ["hidden"] });
}
// The browser's Back (a phone's back gesture) closes what is open, topmost first, instead of leaving the page: an open
// card has a history entry of its own, taken away again when it is closed another way. The address never changes.
if (!EMBED) {
  const inCard = () => !!(history.state && history.state.card);
  new MutationObserver(() => {
    if (!modal.hidden && !inCard()) history.pushState({ card: true }, "");
    else if (modal.hidden && inCard()) history.back();
  }).observe(modal, { attributes: true, attributeFilter: ["hidden"] });
  addEventListener("popstate", () => {
    if (inCard() || modal.hidden) return;
    const over = DLG.filter(d => d.el !== modal && !d.el.hidden).pop();
    if (over) { over.el.hidden = true; history.pushState({ card: true }, ""); } else modal.hidden = true;
  });
}
addEventListener("keydown", e => {
  if (e.key !== "Tab" || !DLG.length) return;
  const top = DLG[DLG.length - 1].el;
  if (EMBED && top === modal) return;
  const f = [...top.querySelectorAll(FOCUSABLE)].filter(x => !x.disabled && x.getClientRects().length);
  if (!f.length) return;
  const i = f.indexOf(document.activeElement);
  if (e.shiftKey ? i <= 0 : (i < 0 || i === f.length - 1)) { e.preventDefault(); f[e.shiftKey ? f.length - 1 : 0].focus(); }
});
addEventListener("keydown", e => {
  if (e.key !== "Escape") return;
  // close only the TOPMOST visible overlay per keystroke — stacked dialogs
  // (climo/cloud/fog/records/anomaly/png over the sounding) peel one at a time
  for (const id of ["png-view", "cloud-modal", "fog-modal", "rec-modal", "anom-modal", "trend-modal"]) {
    const el = document.getElementById(id);
    if (el && !el.hidden) { el.hidden = true; return; }
  }
  if (typeof climoModal !== "undefined" && !climoModal.hidden) { climoModal.hidden = true; return; }
  closeModal();
});
// dark basemap to match the app. Esri's Dark Gray Canvas needs no key (CARTO's dark tiles now
// stamp "API KEY REQUIRED"); the reference layer adds place names above the station dots' pane.
const ESRI = "https://services.arcgisonline.com/arcgis/rest/services/Canvas/";
L.tileLayer(ESRI + "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
  { attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors", maxZoom: 10 }).addTo(map);
L.tileLayer(ESRI + "World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { maxZoom: 10, opacity: 0.85 }).addTo(map);

const closedLayer = L.layerGroup();          // stations with no data since 2024
const airLayer = L.layerGroup();             // aircraft profiles (diamonds, drawn under the balloon stations)
const airTrack = L.layerGroup();             // the flight path of the profile last opened
const ACTIVE_YEAR = new Date().getUTCFullYear() - 1;   // "active" = reported within ~a year

// Long-lived tabs and blocked networks must not fail silently: the
// manifest/record-watch load once, so a tab open since yesterday would show
// yesterday's map, and a network that blocks every data host (the CDN and
// its GitHub fallbacks behind the mirror, climatology and record watch) would
// just look broken.
let feedsLoadedAt = 0;
function feedBanner(msg) {
  let el = document.getElementById("feed-banner");
  if (!msg) { if (el) el.remove(); return; }
  if (!el) {
    el = document.createElement("div");
    el.id = "feed-banner";
    el.style.cssText = "position:absolute; top:10px; left:50%; transform:translateX(-50%);" +
      "z-index:950; background:rgba(120,35,35,0.94); color:#ffe0dc; font:600 13px 'Source Sans 3', sans-serif;" +
      "padding:8px 16px; border-radius:9px; cursor:pointer; max-width:min(92%,640px)";
    el.title = "click to reload";
    el.addEventListener("click", () => location.reload());
    document.querySelector(".mapwrap").appendChild(el);
  }
  el.textContent = msg;
}
// a tab that slept through the night: offer a reload instead of stale silence
setInterval(() => {
  if (feedsLoadedAt && Date.now() - feedsLoadedAt > 2.5 * 3600e3)
    feedBanner("This page was loaded " +
      Math.round((Date.now() - feedsLoadedAt) / 3600e3) +
      " h ago — newer soundings exist. Click to refresh.");
}, 5 * 60e3);

Promise.all([
  fetch("stations.json").then(r => r.json()),
  ghFetch("skewt-data", "manifest.json", Date.now()).then(r => r.ok ? r.json() : null).catch(() => null),
  ghFetch("skewt-data", "anomalies.json", Date.now()).then(r => r.ok ? r.json() : {}).catch(() => ({})),
]).then(([stns, man, anom]) => {
  entries = (man && man.entries) || {};
  centres = (man && man.centres) || {};
  anomalies = anom || {};
  rwBadgeCount();
  feedsLoadedAt = Date.now();
  if (!man)
    feedBanner("⚠ The live data feed is unreachable from this network (all hosts " +
      "tried: frames.scorvec.com, then GitHub's raw.githubusercontent.com, api.github.com " +
      "and cdn.jsdelivr.net) — live dots " +
      "and climatology are unavailable; US real-time and archive browsing still work. " +
      "Click to retry.");
  for (const s of stns.stations) {
    igraStations[s.gid] = s;
    if (s.id) byWmo[s.id] = s.gid;
  }
  // A station sits in the mirror manifest for up to 96 h (retention for the
  // per-launch archive), so "in the manifest" is NOT the same as "reported
  // recently". Live means it reported at the last regular interval (00Z/12Z).
  const isLive = id => id && entries[id] && entries[id].src !== "IGRA" &&
    ageHours(entries[id].dt) <= dueAgeH() + 1.2;

  // closed stations: archive-only, hidden behind the toggle. Single-year
  // records are one-off pilot-balloon campaigns (63 of them) — map clutter
  // with nothing meaningful behind the dot, so they're scrubbed entirely.
  for (const s of stns.stations) {
    if (s.y1 >= ACTIVE_YEAR || (s.id && entries[s.id])) continue;
    if (s.y1 <= s.y0) continue;
    const m = L.circleMarker([s.la, s.lo], {
      radius: RAD.closed, weight: 0.5, color: MK.closedRim, fillColor: MK.closed, fillOpacity: 0.85,
    }).addTo(closedLayer);
    m.bindTooltip(`${escH(s.n)} (${escH(s.gid)}) · closed ${s.y0}–${s.y1} — click for archive`);
    m.on("click", () => { setMode("archive"); highlight(m); selectStation(s); });
  }
  // Not live. Teal = a RECENT sounding that is not from the last regular slot: a real-time (IEM / WIS2) station
  // that missed the slot, or one only NOAA IGRA's daily update carries (about a day behind; the browser fetches
  // the station's file on click).
  // Hollow grey ring = active station with nothing in the last ~4 days (archive only).
  for (const s of stns.stations) {
    if (s.y1 < ACTIVE_YEAR || isLive(s.id)) continue;
    const me = s.id ? entries[s.id] : null, stale = me ? me.dt : null;
    const viaIgra = me && me.src === "IGRA";
    const flag = me && me.dt && anomalies[s.id] && anomalies[s.id].dt === me.dt ? anomalies[s.id] : null;
    if (flag)
      L.circleMarker([s.la, s.lo], flag.flags.some(f => f.rec)
        ? { radius: RAD.active + 4, weight: 2.5, color: MK.rec, opacity: 0.95, fill: false }
        : { radius: RAD.active + 3, weight: 1.4, color: MK.p95, opacity: 0.8, fill: false }).addTo(map);
    const m = L.circleMarker([s.la, s.lo], me
      ? { radius: RAD.active, weight: 1, color: MK.recentRim, fillColor: MK.recent, fillOpacity: 0.9 }
      : { radius: RAD.active - 0.5, weight: 1.6, color: MK.stale, opacity: 0.9, fill: true, fillOpacity: 0 }
    ).addTo(map);
    m.bindTooltip(viaIgra
      ? `${escH(s.n)} (${escH(s.gid)}) · new launches in NOAA IGRA v2's daily update (${escH(me.upd || "?")}Z) — ` +
        `about a day behind; click to open the newest`
      : stale
      ? `${escH(s.n)} (${escH(s.gid)}) · last sounding ${escH(stale)}Z (${Math.round(ageHours(stale))} h ago), not at the last 00Z/12Z` +
        `${viaTip(me.src, me.by)} — click to open`
      : `${escH(s.n)} (${escH(s.gid)}) · no sounding in the last ~4 days — click for the archive (${s.y0}–${s.y1})`);
    m.on("click", () => { highlight(m); selectStation(s); });
    if (s.id) markerById[s.id] = { m, n: s.n };
  }
  // stations that reported at the last regular interval: big blue, on top
  for (const [id, s] of Object.entries(entries)) {
    if (!isLive(id)) continue;                    // stale carry-forward: not live
    const ig = igraStations[byWmo[id]];
    if (ig || /dtype|Name:/i.test(s.n || "")) s.n = (ig && ig.n) || id;
    const flag = anomalies[id];
    if (flag) {
      // record watch, in two voices: a station that SET a record today (for
      // the date or all-time) gets the loud red ring; one merely outside its
      // 5th/95th percentile gets a thin warm ring. P95 flags outnumber records
      // several-fold: one ring for both would make the whole map look like an
      // emergency and hide the stations that matter.
      const isRec = flag.flags.some(f => f.rec);
      L.circleMarker([s.la, s.lo], isRec
        ? { radius: RAD.live + 4, weight: 3, color: MK.rec, opacity: 0.95, fill: false }
        : { radius: RAD.live + 3, weight: 1.4, color: MK.p95, opacity: 0.8, fill: false }
      ).addTo(map);
    }
    const off = isOffHour(s.dt);                         // 06Z / 18Z special release
    const m = L.circleMarker([s.la, s.lo], {
      radius: off ? RAD.live + 1 : RAD.live, weight: 1.5,
      color: off ? MK.offRim : MK.liveRim,
      fillColor: off ? MK.off : MK.live, fillOpacity: 0.95,
    }).addTo(map);
    const arch = ig ? ` · archive ${ig.y0}–${ig.y1}` : "";
    const anomTip = flag ? `<br><b style="color:${TIP.rec}">⚡ record watch:</b> ` +
      flag.flags.map(f => f.rec
        ? `${escH(f.lab)} ${escH(f.v)} — <b>${f.rec.tier === "all" ? "ALL-TIME RECORD" : "RECORD for the date"} ${escH(f.rec.t)}</b> (prev ${escH(f.rec.prev)}, ${escH(f.rec.y)})`
        : `${escH(f.lab)} ${escH(f.v)} (P${escH(f.pct)} ${escH(f.sense)})`).join(", ") : "";
    const offTip = off
      ? ` <b style="color:${TIP.off}">· off-hour launch (${String(launchHour(s.dt)).padStart(2, "0")}Z)</b>`
      : "";
    m.bindTooltip(`${escH(s.n || id)} (${escH(id)}) · latest ${escH(s.dt)}Z ` +
      `(${Math.round(ageHours(s.dt))} h ago)${offTip}${viaTip(s.src, s.by)}${arch}${anomTip}`);
    markerById[id] = { m, n: s.n || id };
    if (!COARSE) m.on("mouseover", () => prefetchLatest(id));
    m.on("click", () => {
      highlight(m);   // respects the current Latest/Archive mode + chosen date
      selectStation({ gid: byWmo[id], id, n: s.n, e: (igraStations[byWmo[id]] || {}).e || 0 });
    });
  }
  if (!man) setStatus("live mirror unavailable — archive mode still works");
  // Deep links: #72249 opens the latest; #72249/2023-08-16/12 opens that exact
  // archived sounding. Browsing never writes the URL — links
  // are minted only by the share button.
  openFromHash();
}).catch(e => {
  console.error(e);
  setStatus("the station list could not be loaded — reload the page to try again");
  feedBanner("⚠ The station list could not be loaded. Click to retry.");
});
function openFromHash() {
  const frag = location.hash.replace("#", "").split("/");
  const want = frag[0];
  if (want && (entries[want] || byWmo[want])) {
    if (frag.length >= 2 && /^\d{4}-\d{2}-\d{2}$/.test(frag[1])) {
      archDate = frag[1];
      archHour = Math.max(0, Math.min(23, parseInt(frag[2], 10) || 0));
      mode = "archive";
      syncControls();
    }
    selectStation({ gid: byWmo[want], id: want,
                    n: (entries[want] || {}).n || (igraStations[byWmo[want]] || {}).n,
                    e: (igraStations[byWmo[want]] || {}).e || 0 });
  }
}
addEventListener("hashchange", openFromHash);

// mint a shareable link for whatever is on screen
function shareLink() {
  if (!current || !current.id) return;
  const base = "https://scorvec.com/skewt/#" + current.id;
  const url = current.air ? `${base}/${lastValidDt.slice(0, 10)}/${lastValidDt.slice(11, 13)}` : mode === "archive"
    ? `${base}/${archDate}/${String(archHour).padStart(2, "0")}`
    : base;
  navigator.clipboard.writeText(url).then(() => {
    const b = document.getElementById("share-btn");
    if (b) { const was = b.textContent; b.textContent = "✓ copied";
             setTimeout(() => { b.textContent = was; }, 1400); }
  }).catch(() => { prompt("Copy this link:", url); });
}
document.getElementById("share-btn").addEventListener("click", shareLink);

// ---- "extreme today": rank the record watch and make it a destination ----
// ---- record watch: an interactive map + a filterable,
// ranked list of every flagged station. A flag = a value outside the station's own 5th-95th percentile for the
// time of year; rec = a new record for the date window, rec.tier "all" = all-time. The static labelled map
// (drawRecordMap below) is still drawn, off screen, for the PNG download.
const RW = { grp: "all", dir: "all", kind: "all", age: 48, map: null, layer: null, marks: {}, limit: 60 };
const RW_GROUP = { "850t": "t", "700t": "t", "500t": "t", "850td": "m", "700td": "m", pwat: "m",
                   h500: "h", thick: "h", "850spd": "w", "250spd": "w" };          // everything else: instability
const RW_UNIT = { "850t": "°C", "700t": "°C", "500t": "°C", "850td": "°C", "700td": "°C", pwat: "mm",
                  h500: "m", thick: "m", ecape: "J/kg" };
const rwGroup = k => RW_GROUP[k] || "i";
const rwAgeH = dt => (Date.now() - Date.parse((dt || "").replace(" ", "T") + "Z")) / 3600e3;
function rwFlagScore(f) { return (f.rec ? (f.rec.tier === "all" ? 300 : 200) : 0) + Math.abs(f.pct - 50); }
function rwRows() {
  const rows = [];
  for (const [wmo, d] of Object.entries(anomalies)) {
    const e = entries[wmo] || {}, ig = igraStations[byWmo[wmo]] || {};
    const la = isFinite(e.la) ? e.la : ig.la, lo = isFinite(e.lo) ? e.lo : ig.lo;
    if (!isFinite(la) || !isFinite(lo)) continue;
    const age = rwAgeH(d.dt);
    if (isFinite(age) && age > RW.age) continue;
    const flags = d.flags.filter(f => (RW.grp === "all" || rwGroup(f.k) === RW.grp) &&
      (RW.dir === "all" || f.sense === RW.dir) && (RW.kind === "all" || f.rec))
      .sort((a, b) => rwFlagScore(b) - rwFlagScore(a));
    if (!flags.length) continue;
    let name = (e.n || ig.n || wmo) + "";
    if (/dtype|Name:/i.test(name)) name = ig.n || wmo;
    const c = COUNTRY[(byWmo[wmo] || "").slice(0, 2)];
    rows.push({ wmo, name: name.replace(/[;,]\s*$/, ""), country: c && !name.includes(c) ? c : "", la, lo, dt: d.dt, age, flags,
                score: rwFlagScore(flags[0]) + 0.01 * flags.length });
  }
  return rows.sort((a, b) => b.score - a.score);
}
function rwOpen(wmo) {
  document.getElementById("anom-modal").hidden = true;   // the sounding opens beneath this modal otherwise
  setMode("latest");
  selectStation({ gid: byWmo[wmo], id: wmo, n: (entries[wmo] || {}).n, e: (igraStations[byWmo[wmo]] || {}).e || 0 });
}
function rwFmt(f) {
  const v = Math.abs(f.v) >= 100 ? Math.round(f.v) : (+f.v).toFixed(1);
  return v + (RW_UNIT[f.k] ? " " + RW_UNIT[f.k] : "");
}
function rwBadge(f) {
  if (f.rec) return f.rec.tier === "all" ? `<span class="badge all">ALL-TIME RECORD</span>` : `<span class="badge rec">Record for the date</span>`;
  const p = f.sense === "high" ? f.pct : 100 - f.pct;
  return `<span class="badge pc">${f.sense === "high" ? "top" : "bottom"} ${Math.max(1, 100 - p)}%</span>`;
}
function rwWhen(r) {
  if (!r.dt) return "";
  const hh = r.dt.slice(5, 10).replace("-", "/") + " " + r.dt.slice(11, 13) + "Z";
  return isFinite(r.age) ? `${hh} · ${r.age < 1 ? "<1" : Math.round(r.age)} h ago` : hh;
}
// the count on the map's Records button: stations that set a record (date or all-time) within the last 48 h
function rwBadgeCount() {
  const el = document.getElementById("rw-n"); if (!el) return;
  const n = Object.values(anomalies).filter(d => rwAgeH(d.dt) <= 48 && d.flags.some(f => f.rec)).length;
  el.textContent = n; el.hidden = !n;
  const b = document.getElementById("anom-toggle");
  if (b) b.setAttribute("aria-label", `Records${n ? ` — ${n} station${n > 1 ? "s" : ""} set a record` : ""}`);
}
function buildAnomPanel() {
  const rows = rwRows(), all = Object.values(anomalies);
  // headline counts are for the WHOLE feed (fresh within the age filter), not the variable filter
  let nAll = 0, nRec = 0, nSt = 0, newest = "";
  for (const d of all) {
    if (rwAgeH(d.dt) > RW.age) continue;
    nSt++; if (d.dt > newest) newest = d.dt;
    if (d.flags.some(f => f.rec && f.rec.tier === "all")) nAll++;
    if (d.flags.some(f => f.rec)) nRec++;
  }
  const stat = (n, t, c) => `<div class="rw-stat ${c || ""}"><b>${n}</b><span>${t}</span></div>`;
  document.getElementById("rw-stats").innerHTML =
    stat(nAll, "stations with an all-time record", "all") + stat(nRec, "stations with a record for the date", "rec") +
    stat(nSt, "stations outside their 5th–95th percentile") + stat(newest ? newest.slice(5, 16).replace("-", "/") + "Z" : "—", "newest launch");
  document.getElementById("rw-sub").innerHTML = "Every sounding on the live map is ranked against its <b>own station's archive</b> " +
    "for the same time of year (±10 days). Stars are records; dots are values beyond the 5th or 95th percentile. " +
    "Click any station for its full sounding.";
  document.getElementById("rw-count").textContent = rows.length
    ? `${rows.length} station${rows.length > 1 ? "s" : ""} · most extreme first` : "";
  const el = document.getElementById("anom-list");
  el.innerHTML = rows.length ? rows.slice(0, RW.limit).map(r => {
    const fl = r.flags.slice(0, 4).map(f => {
      const pos = Math.max(0, Math.min(100, f.pct));
      return `<span class="lab">${f.lab}</span><span class="val ${f.sense === "high" ? "hi" : "lo"}">${rwFmt(f)}</span>` +
        `<span>${rwBadge(f)}${f.rec ? `<span class="prev">prev ${f.rec.prev}${RW_UNIT[f.k] ? " " + RW_UNIT[f.k] : ""} (${f.rec.y})</span>` : ""}</span>` +
        `<span class="bar" title="${f.pct}th percentile for the date"><i style="left:${pos}%"></i></span>`;
    }).join("");
    return `<li class="st" tabindex="0" data-wmo="${escH(r.wmo)}"><div><span class="nm">${escH(r.name)}${r.country ? " · " + escH(r.country) : ""}</span>` +
      `<span class="when">${rwWhen(r)}</span></div><div class="fl">${fl}</div></li>`;
  }).join("") + (rows.length > RW.limit ? `<li class="more"><button type="button" id="rw-more">Show all ${rows.length} stations</button></li>` : "")
    : `<li style="color:var(--muted);padding:8px">Nothing matches these filters — try "Any" launch time or "All flagged".</li>`;
  const more = document.getElementById("rw-more");
  if (more) more.onclick = e => { e.stopPropagation(); RW.limit = 1e9; buildAnomPanel(); };
  rwDrawMap(rows);
}
function rwDrawMap(rows) {
  if (!RW.map) {
    RW.map = L.map("rw-map", { worldCopyJump: true, preferCanvas: true, zoomSnap: 0.25 }).setView([25, -40], 2);
    Graticule.leaflet(RW.map, L, true);
    const ESRI_ = "https://services.arcgisonline.com/arcgis/rest/services/Canvas/";
    L.tileLayer(ESRI_ + "World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors", maxZoom: 9 }).addTo(RW.map);
    L.tileLayer(ESRI_ + "World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { maxZoom: 9, opacity: 0.8 }).addTo(RW.map);
    RW.layer = L.layerGroup().addTo(RW.map);
  }
  RW.layer.clearLayers(); RW.marks = {};
  const pts = [];
  // dots first, stars on top
  for (const r of rows.slice().reverse()) {
    const f = r.flags[0], hi = f.sense === "high";
    const tip = `<b>${escH(r.name)}</b>${r.country ? " · " + escH(r.country) : ""}<br><span style="opacity:.8">${rwWhen(r)}</span><br>` +
      r.flags.slice(0, 4).map(g => `${g.lab} <b>${rwFmt(g)}</b> — ${g.rec ? (g.rec.tier === "all" ? "ALL-TIME RECORD" : "record for the date") +
        ` (prev ${g.rec.prev}, ${g.rec.y})` : (g.sense === "high" ? "top " : "bottom ") + Math.max(1, 100 - (g.sense === "high" ? g.pct : 100 - g.pct)) + "%"}`).join("<br>");
    let m;
    if (f.rec) {
      const cls = f.rec.tier === "all" ? "all" : (hi ? "hi" : "lo"), sz = cls === "all" ? 26 : 20;
      m = L.marker([r.la, r.lo], { icon: L.divIcon({ className: "", html: `<div class="rw-star ${cls}">★</div>`, iconSize: [sz, sz], iconAnchor: [sz / 2, sz / 2] }),
                                   riseOnHover: true, zIndexOffset: cls === "all" ? 1000 : 500, keyboard: false });
    } else {
      const rad = 3.5 + Math.min(1, Math.abs(f.pct - 50) / 50) * 4;
      m = L.circleMarker([r.la, r.lo], { radius: rad, weight: 1, color: "#11111c", fillColor: hi ? "#ff7a5c" : "#5aa2ff", fillOpacity: 0.9 });
    }
    m.bindTooltip(tip, { direction: "top", offset: [0, -6] });
    m.on("click", () => rwOpen(r.wmo));
    m.on("mouseover", () => { const li = document.querySelector(`#anom-list li[data-wmo="${r.wmo}"]`); if (li) li.classList.add("hl"); });
    m.on("mouseout", () => { const li = document.querySelector(`#anom-list li[data-wmo="${r.wmo}"]`); if (li) li.classList.remove("hl"); });
    m.addTo(RW.layer); RW.marks[r.wmo] = m; pts.push([r.la, r.lo]);
  }
  setTimeout(() => {
    RW.map.invalidateSize();
    if (pts.length > 1) RW.map.fitBounds(L.latLngBounds(pts).pad(0.12), { maxZoom: 6 });
    else if (pts.length === 1) RW.map.setView(pts[0], 5);
  }, 30);
}
(function wireRecordWatch() {
  const segs = [["rw-grp", "grp"], ["rw-dir", "dir"], ["rw-kind", "kind"], ["rw-age", "age"]];
  for (const [id, key] of segs) {
    const el = document.getElementById(id); if (!el) continue;
    el.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x.classList.contains("on")));
    el.addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b) return;
      el.querySelectorAll("button").forEach(x => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b); });
      RW[key] = key === "age" ? +b.dataset.v : b.dataset.v; RW.limit = 60;
      buildAnomPanel();
    });
  }
  const list = document.getElementById("anom-list");
  if (list) {
    list.addEventListener("click", e => { const li = e.target.closest("li[data-wmo]"); if (li) rwOpen(li.dataset.wmo); });
    list.addEventListener("keydown", e => { if (e.key === "Enter") { const li = e.target.closest("li[data-wmo]"); if (li) rwOpen(li.dataset.wmo); } });
    list.addEventListener("mouseover", e => { const li = e.target.closest("li[data-wmo]"); const m = li && RW.marks[li.dataset.wmo];
      if (m) m.openTooltip(); });
    list.addEventListener("mouseout", e => { const li = e.target.closest("li[data-wmo]"); const m = li && RW.marks[li.dataset.wmo];
      if (m) m.closeTooltip(); });
  }
})();
// ---- the record-watch MAP: a static, labeled snapshot of today's extremes ----
let coastSegs = null;                        // cached 110m coastline polylines
async function loadCoast() {
  if (coastSegs) return coastSegs;
  try {
    const r = await fetch("coast110.json");
    coastSegs = (await r.json()).segs;
  } catch (e) { coastSegs = []; }            // map still works, just bare
  return coastSegs;
}

// The record MAP labels stick to the state variables — temps, dews, moisture,
// heights/thickness. ECAPE and friends stay on the dots and the ranked list.
const REC_MAP_KEYS = new Set(["850t", "700t", "500t", "850td", "700td",
                              "pwat", "h500", "thick", "850spd", "250spd"]);
const REC_MAP_CLON = -100;                   // map centered on 100°W
async function drawRecordMap() {
  const cv = document.getElementById("anom-canvas"), ctx = cv.getContext("2d");
  // size the backing store to the dialog's real width so wide monitors get a
  // wide map (canvas CSS is width:100%, so aspect follows these dimensions)
  const panelW = Math.min(window.innerWidth * 0.95, 1800);       // off-screen now (PNG only): size from the window
  const W = Math.max(1100, Math.min(2200, Math.round(panelW || 1240)));
  const H = Math.round(Math.min(820, Math.max(560, W * 0.42)));
  // retina-sharp: DPR-scaled backing store, logical-pixel drawing (like fitCanvas)
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  await loadCoast();
  // longitudes as signed offsets from the center meridian (seam at 80°E)
  const offLon = lon => ((lon - REC_MAP_CLON + 540) % 360) - 180;

  // stations to feature: true records labeled; near-records as context dots
  const pts = [];
  for (const [wmo, d] of Object.entries(anomalies)) {
    const e = entries[wmo];
    if (!e || !isFinite(e.la) || !isFinite(e.lo)) continue;
    const name = ((e.n || wmo) + "").split(/[;,]/)[0].trim();
    const recs = d.flags.filter(f => f.rec && REC_MAP_KEYS.has(f.k));
    pts.push({ wmo, la: e.la, lo: offLon(e.lo), name, recs, flags: d.flags, dt: d.dt,
               top: Math.max(...d.flags.map(f => Math.abs(f.pct - 50))) });
  }
  if (!pts.length) {
    ctx.fillStyle = "#f4f5f7"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#5b6270"; ctx.font = "600 16px 'Source Sans 3', sans-serif"; ctx.textAlign = "center";
    ctx.fillText("nothing unusual on the record watch right now", W / 2, H / 2);
    ctx.textAlign = "left";
    return;
  }
  // age-out: a record stays flagged until its station launches again, so a
  // 4-day-old record from an infrequent launcher (a proving ground, a campaign
  // site) lingers and makes the whole map read as stale. Only label records
  // whose sounding is within 48 h of the newest one; older record-holders
  // stay visible as faded stars (no label).
  const parseDt = s => Date.parse((s || "").replace(" ", "T") + "Z");
  const newestT = Math.max(...pts.map(p => parseDt(p.dt)).filter(isFinite));
  const freshP = p => !isFinite(newestT) || !isFinite(parseDt(p.dt)) ||
                      newestT - parseDt(p.dt) <= 48 * 3600e3;
  const recHolders = pts.filter(p => p.recs.length)
    .sort((a, b) =>
      b.recs.filter(r => r.rec.tier === "all").length -
      a.recs.filter(r => r.rec.tier === "all").length || b.top - a.top);
  const labeled = recHolders.filter(freshP);
  const aged = recHolders.filter(p => !freshP(p));
  // Nothing broke a record today (or anomalies.json predates the rec field):
  // label the highest-percentile extremes instead, so the map is never empty.
  const fallback = !labeled.length;
  const featured = (fallback ? pts.filter(freshP).sort((a, b) => b.top - a.top) : labeled).slice(0, 14);

  // extent: fit the featured stations, pad, enforce a minimum window
  const ext = featured.length ? featured : pts;
  let lo0 = Math.min(...ext.map(p => p.lo)), lo1 = Math.max(...ext.map(p => p.lo));
  let la0 = Math.min(...ext.map(p => p.la)), la1 = Math.max(...ext.map(p => p.la));
  lo0 -= 10; lo1 += 10; la0 -= 7; la1 += 7;
  // keep 100°W on the vertical centerline: symmetric span about offset 0
  lo1 = Math.min(180, Math.max(Math.abs(lo0), Math.abs(lo1), 27.5)); lo0 = -lo1;
  if (la1 - la0 < 30) { const c = (la0 + la1) / 2; la0 = c - 15; la1 = c + 15; }
  la0 = Math.max(-85, la0); la1 = Math.min(85, la1);
  const M = { l: 10, r: 10, t: 46, b: 22 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b;
  // equirectangular, aspect-preserving (1° lat ≈ 1° lon at the extent's center)
  const kLon = Math.cos(((la0 + la1) / 2) * Math.PI / 180);
  const sc = Math.min(pw / ((lo1 - lo0) * kLon), ph / (la1 - la0));
  // fill the canvas: widen the lon window (symmetric about the center meridian)
  // and the lat window to consume any letterbox slack with more map context
  lo1 = Math.min(180, (pw / (kLon * sc)) / 2); lo0 = -lo1;
  { const c = (la0 + la1) / 2, half = (ph / sc) / 2;
    la0 = Math.max(-85, c - half); la1 = Math.min(85, c + half); }
  const ox = M.l + (pw - (lo1 - lo0) * kLon * sc) / 2;
  const oy = M.t + (ph - (la1 - la0) * sc) / 2;
  const X = lon => ox + (lon - lo0) * kLon * sc;
  const Y = lat => oy + (la1 - lat) * sc;

  ctx.fillStyle = "#f4f5f7"; ctx.fillRect(0, 0, W, H);
  ctx.save();
  ctx.beginPath(); ctx.rect(M.l, M.t, pw, ph); ctx.clip();
  ctx.strokeStyle = "#9aa2ad"; ctx.lineWidth = 1;
  for (const seg of coastSegs || []) {
    ctx.beginPath(); let st = false, prev = null;
    for (const [rawLn, lt] of seg) {
      const ln = offLon(rawLn);
      if (prev !== null && Math.abs(ln - prev) > 180) st = false;   // seam crossing
      prev = ln;
      if (ln < lo0 - 5 || ln > lo1 + 5 || lt < la0 - 5 || lt > la1 + 5) { st = false; continue; }
      const x = X(ln), y = Y(lt);
      st ? ctx.lineTo(x, y) : ctx.moveTo(x, y); st = true;
    }
    ctx.stroke();
  }
  // context: every live station as a faint dot, flagged near-records brighter
  ctx.fillStyle = "rgba(90,98,110,0.35)";
  for (const [, s] of Object.entries(entries))
    if (isFinite(s.la) && isFinite(s.lo)) { ctx.beginPath(); ctx.arc(X(offLon(s.lo)), Y(s.la), 1.4, 0, 7); ctx.fill(); }
  for (const p of pts) {
    const hi = p.flags[0].sense === "high";
    ctx.fillStyle = hi ? "rgba(200,68,44,0.75)" : "rgba(47,107,179,0.75)";
    ctx.beginPath(); ctx.arc(X(p.lo), Y(p.la), 2.4, 0, 7); ctx.fill();
  }

  // featured stations: star + collision-avoided label with a leader line
  const placed = [];    // occupied label rects
  const star = (x, y, r, col) => {
    ctx.fillStyle = col; ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * 0.45 : r;
      ctx[i ? "lineTo" : "moveTo"](x + rr * Math.cos(a), y + rr * Math.sin(a));
    }
    ctx.closePath(); ctx.fill();
  };
  // aged-out record holders (>48 h): faded star, no label — still on the map,
  // but they do not pin days-old text that would make the watch look frozen
  for (const p of aged) {
    const hi = (p.recs[0] || p.flags[0]).sense !== "low";
    star(X(p.lo), Y(p.la), 4, hi ? "rgba(200,68,44,0.35)" : "rgba(47,107,179,0.35)");
  }
  const lineH = 12;
  const GAP = 8;        // min clearance between label boxes (and around stars)
  // reserve every featured star's spot up front so no label covers a star
  for (const p of featured)
    placed.push({ x: X(p.lo) - 7, y: Y(p.la) - 7, w: 14, h: 14 });
  for (const p of featured) {
    const x = X(p.lo), y = Y(p.la);
    const hi = (p.recs[0] || p.flags[0]).sense !== "low";
    const col = hi ? "#c8442c" : "#2f6bb3";
    star(x, y, 5.5, col);
    const shown = (fallback ? p.flags : p.recs).slice(0, 2);
    // each label carries ITS sounding's launch time — records persist until
    // the station launches again, so without this two views hours apart look
    // identical and the map reads as stale when it isn't
    const hh = p.dt ? p.dt.slice(5, 10).replace("-", "/") + " " + p.dt.slice(11, 13) + "Z" : "";
    const lines = [p.name + (hh ? "  ·  " + hh : "")].concat(shown.map(f => f.rec
      ? `${f.lab} ${f.v} · ${f.rec.tier === "all" ? "ALL-TIME" : "date rec"} (prev ${f.rec.prev} '${String(f.rec.y).slice(2)})`
      : `${f.lab} ${f.v} · P${f.pct} ${f.sense}`));
    ctx.font = "600 10.5px 'Source Sans 3', sans-serif";
    const wpx = Math.max(...lines.map(s => ctx.measureText(s).width)) + 10;
    const hpx = lines.length * lineH + 7;
    // candidate anchor points around the station, nearest first
    let spot = null;
    outer:
    for (const rad of [16, 34, 56, 84, 120]) {
      for (const ang of [0, 180, 315, 225, 45, 135, 270, 90]) {
        const ax = x + rad * Math.cos(ang * Math.PI / 180);
        const ay = y + rad * Math.sin(ang * Math.PI / 180);
        const rx = ang > 90 && ang < 270 ? ax - wpx : ax;   // left side: right-align
        const ry = ay - hpx / 2;
        if (rx < M.l || rx + wpx > W - M.r || ry < M.t || ry + hpx > H - M.b) continue;
        if (placed.some(q => rx < q.x + q.w + GAP && rx + wpx + GAP > q.x &&
                             ry < q.y + q.h + GAP && ry + hpx + GAP > q.y)) continue;
        spot = { x: rx, y: ry, ax, ay };
        break outer;
      }
    }
    if (!spot) continue;                               // too crowded: star only
    placed.push({ x: spot.x, y: spot.y, w: wpx, h: hpx });
    ctx.strokeStyle = "rgba(60,64,76,0.5)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(spot.ax, spot.ay); ctx.stroke();
    ctx.fillStyle = "rgba(255,255,255,0.92)";
    ctx.fillRect(spot.x, spot.y, wpx, hpx);
    ctx.strokeStyle = col; ctx.lineWidth = 0.8; ctx.strokeRect(spot.x, spot.y, wpx, hpx);
    lines.forEach((s, i) => {
      ctx.fillStyle = i ? (s.includes("ALL-TIME") ? "#9a6b00" : "#2a2d35") : col;
      ctx.font = i ? "10px 'Source Sans 3', sans-serif" : "600 10.5px 'Source Sans 3', sans-serif";
      ctx.fillText(s, spot.x + 5, spot.y + 11.5 + i * lineH);
    });
  }
  ctx.restore();

  // title + footer
  const newest = pts.map(p => p.dt).sort().pop() || "";
  const nRec = labeled.length;
  const nAll = labeled.filter(p => p.recs.some(r => r.rec.tier === "all")).length;
  ctx.fillStyle = "#1c1f26"; ctx.font = "700 17px 'Source Sans 3', sans-serif"; ctx.textAlign = "left";
  ctx.fillText(`⚡ Radiosonde record watch — newest sounding ${newest}Z`, 14, 25);
  ctx.fillStyle = "#5b6270"; ctx.font = "11.5px 'Source Sans 3', sans-serif";
  ctx.fillText(fallback
    ? `no station records today — ${pts.length} stations at climatological extremes (P95+)`
    : `${nRec} station(s) set records vs their own sounding archives` +
      (nAll ? ` — ${nAll} ALL-TIME` : "") + ` · ${pts.length} stations flagged P95+` +
      (aged.length ? ` · ${aged.length} older record(s) faded (>48 h)` : "") +
      ` · each label shows its station's latest launch`, 14, 41);
  ctx.font = "11px 'Source Sans 3', sans-serif";
  ctx.fillText("scorvec.com/skewt · records vs each station's full IGRA archive, ±10-day time-of-year window",
    14, H - 7);
}

document.getElementById("anom-toggle").addEventListener("click", async () => {
  document.getElementById("anom-modal").hidden = false;
  // the record watch regenerates hourly — refetch when this tab's copy is
  // older than 10 min, so a long-open page never shows yesterday's records
  if (Date.now() - feedsLoadedAt > 10 * 60e3) {
    try {
      const r = await ghFetch("skewt-data", "anomalies.json", Date.now());
      if (r.ok) { anomalies = await r.json(); rwBadgeCount(); }
      const m = await ghFetch("skewt-data", "manifest.json", Date.now());
      if (m.ok) {
        const man = await m.json();
        if (man && man.entries) entries = man.entries;   // fresh coords + dts
      }
      feedsLoadedAt = Date.now();
      feedBanner(null);
    } catch (e) { /* keep showing what we have */ }
  }
  buildAnomPanel();
});
document.getElementById("anom-close").addEventListener("click",
  () => document.getElementById("anom-modal").hidden = true);
document.getElementById("anom-modal").addEventListener("click", e => {
  if (e.target.id === "anom-modal") document.getElementById("anom-modal").hidden = true;
});
document.getElementById("anom-save").addEventListener("click", async () => {
  await drawRecordMap();                       // the labelled static map, drawn off screen just for the image
  document.getElementById("anom-canvas").toBlob(b => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(b);
    a.download = "record_watch.png";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  });
});

// ---- PNG export: skew-T + hodograph on one branded card ----
function buildExportCanvas(fscale = 1) {
  const sk = document.getElementById("skewt"), ho = document.getElementById("hodo");
  const F = n => Math.round(n * fscale);
  const pad = F(24), foot = F(54);

  // The indices live in HTML tables, so the export re-typesets them from the
  // DOM — whatever is on screen (pairings, percentile tags, records) is exactly
  // what lands in the image.
  const grab = id => [...document.querySelectorAll(`#${id} tr`)]
    .map(tr => [...tr.children].map(td =>
      [...td.childNodes].map(n => n.textContent).join(" ").replace(/\s+/g, " ").trim()));
  const columns = [                       // the card's own 5-column layout
    [["Parcels", grab("pcl-table")]],
    [["Kinematics", grab("kin-table")]],
    [["Composites", grab("kin-table-b")], ["Winter", grab("winter-table")]],
    [["Thermo & moisture", grab("kin-table2")], ["Tropical", grab("tropic-table")]],
    [["Levels", grab("kin-table3")]],
  ];
  const ROW = F(19), TITLE = F(30), GAP = F(10);
  // percentile/record tags ("P95", "\u2605 1988") drawn smaller and colored so
  // "5914 m P95" reads as value + tag, not one number
  const drawValCell = (txt, xr, yb, basePx) => {
    const m = /^(.*?)\s*((?:P\d{1,3})|(?:\u2605\s*\S*))$/.exec(txt);
    if (!m || !m[1]) { x.fillText(txt, xr, yb); return; }
    const prevFont = x.font, prevFill = x.fillStyle;
    x.font = `600 ${F(basePx - 3.5)}px 'Source Sans 3', sans-serif`;
    x.fillStyle = m[2][0] === "\u2605" ? "#ffd60a" : "#7f8ab8";
    const tw = x.measureText(m[2]).width;
    x.fillText(m[2], xr, yb);
    x.font = prevFont; x.fillStyle = prevFill;
    x.fillText(m[1], xr - tw - F(6), yb);
  };
  const colH = col => col.reduce((s, [, rows]) => s + TITLE + rows.length * ROW + GAP, 0);
  const tableH = Math.max(...columns.map(colH)) + 18;

  const W = sk.width + ho.width + pad * 3;
  const H = Math.max(sk.height, ho.height) + pad * 2 + tableH + foot;
  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const x = cv.getContext("2d");
  x.fillStyle = "#0b0b12"; x.fillRect(0, 0, W, H);
  x.drawImage(sk, pad, pad);
  x.drawImage(ho, sk.width + pad * 2, pad);

  // typeset the index columns
  const tTop = Math.max(sk.height, ho.height) + pad * 2;
  x.strokeStyle = "#23233a";
  x.beginPath(); x.moveTo(pad, tTop - F(8)); x.lineTo(W - pad, tTop - F(8)); x.stroke();
  const weights = [1.35, 1, 1, 1.05, 0.95];
  const totalW = W - pad * 2, wSum = weights.reduce((a, b) => a + b, 0);
  let cx = pad;
  columns.forEach((col, ci) => {
    const cw = totalW * weights[ci] / wSum - 14;
    let cy = tTop + 8;
    for (const [title, rows] of col) {
      x.fillStyle = "#c8c8dc"; x.font = `600 ${F(15)}px 'Source Serif 4', Georgia, serif`;
      x.textAlign = "left";
      x.fillText(title, cx, cy + F(12));
      cy += TITLE;
      for (const cells of rows) {
        if (cells.length > 2) {                       // the wide parcels grid
          const step = cw / cells.length;
          let fpx = 12.5;                             // shrink to the column step
          x.font = `${F(fpx)}px 'Source Sans 3', sans-serif`;
          while (fpx > 8 && Math.max(...cells.map(c => x.measureText(c).width)) > step - F(6)) {
            fpx -= 0.5; x.font = `${F(fpx)}px 'Source Sans 3', sans-serif`;
          }
          cells.forEach((c, i) => {
            x.fillStyle = rows.indexOf(cells) === 0 ? "#8b8ba3" : "#e8e8f0";
            x.textAlign = i === 0 ? "left" : "right";
            if (i === 0) x.fillText(c, cx, cy + F(6));
            else drawValCell(c, cx + step * (i + 1) - 4, cy + F(6), fpx);
          });
        } else {
          let fpx = 12.5;               // shrink to fit: long label + long value
          x.font = `${F(fpx)}px 'Source Sans 3', sans-serif`;
          while (fpx > 8.5 && x.measureText(cells[0] || "").width +
                 x.measureText(cells[1] || "").width + F(10) > cw) {
            fpx -= 0.5; x.font = `${F(fpx)}px 'Source Sans 3', sans-serif`;
          }
          x.fillStyle = "#8b8ba3";
          x.textAlign = "left"; x.fillText(cells[0] || "", cx, cy + F(6));
          x.fillStyle = "#e8e8f0"; x.textAlign = "right";
          drawValCell(cells[1] || "", cx + cw, cy + F(6), fpx);
        }
        cy += ROW;
      }
      cy += GAP;
    }
    cx += totalW * weights[ci] / wSum;
  });

  x.fillStyle = "#64d2ff"; x.font = `700 ${F(26)}px 'Source Sans 3', sans-serif`;
  x.textAlign = "left";
  x.fillText("scorvec.com/skewt", pad, H - F(20));
  x.fillStyle = "#8b8ba3"; x.font = `${F(20)}px 'Source Sans 3', sans-serif`;
  x.textAlign = "right";
  x.fillText(plotTitle, W - pad, H - F(20));
  return cv;
}
// Full-resolution card: re-render the UN-thinned profile onto oversized
// canvases with dense barbs (every reportable wind level), compose, then
// restore the on-screen state — all synchronous, so nothing flickers.
function buildFullCard() {
  const keep = lastProf;
  try {
    EXPORT_PX = { skewt: { w: 1150, h: 1750, fs: 1.5 }, hodo: { w: 950, h: 950, fs: 1.5 } };
    BARB_GAP = 10;
    render(lastProfFull || keep);
    return buildExportCanvas(1.5);
  } finally {
    EXPORT_PX = null; BARB_GAP = 22;
    render(keep);
  }
}
function exportPNG() {
  const cv = buildFullCard();
  const a = document.createElement("a");
  a.download = (plotTitle || "sounding").replace(/[^\w.-]+/g, "_") + ".png";
  a.href = cv.toDataURL("image/png");
  a.click();
}
// click/tap the skew-T on ANY device to open the full card in an overlay —
// same image the PNG button saves
document.getElementById("skewt").addEventListener("click", () => {
  if (!lastProf) return;
  document.getElementById("png-view-img").src = buildFullCard().toDataURL("image/png");
  document.getElementById("png-view").hidden = false;
});
document.getElementById("png-view").addEventListener("click", e => {
  if (e.target.id !== "png-view-img") document.getElementById("png-view").hidden = true;
});
document.getElementById("export-btn").addEventListener("click", exportPNG);
function unitsLabel() { document.getElementById("units-btn").textContent = METRIC ? "m/s, m" : "kt, ft"; }
document.getElementById("units-btn").addEventListener("click", () => {
  METRIC = !METRIC;
  try { localStorage.setItem("skewt-metric", METRIC ? "1" : "0"); } catch (e) { /* storage blocked: this visit only */ }
  unitsLabel();
  if (!lastProf || !lastRes) return;
  fillTables(lastProf, lastRes); redrawCharts(); plotLabels(lastProf, lastRes);
});

// ---- compare: pin the current sounding, overlay it under the next one ----
document.getElementById("pin-btn").addEventListener("click", () => {
  const b = document.getElementById("pin-btn");
  if (pinned) {
    pinned = null;
    b.textContent = "Compare";
    b.title = "pin this sounding, then load another to overlay them";
  } else if (lastProf) {
    pinned = { prof: lastProf, title: plotTitle };
    b.textContent = "Unpin";
    b.title = "comparing against " + pinned.title;
    if (current && current.model) {
      // a host's sounding (models.html, recon.html): there is no station map behind the card - hiding it left a blank
      // panel that said to click a station; the next sounding comes from the host's hours, sondes or map
      setStatus(`📌 pinned ${pinned.title} — ${MS.kind === "drop" ? "pick another sonde" : "pick another hour, or click another spot on the map,"} to compare`);
    } else {
      modal.hidden = true;                    // straight back to the map — no manual close
      setStatus(`📌 pinned ${pinned.title} — click any station (or use the date arrows) to compare`);
    }
  }
  redrawCharts();
});

// legend + closed-station toggle (Leaflet control)
const legend = L.control({ position: "bottomleft" });
// the colour key, written ONCE from MK: the legend card and the wide-screen toolbar key are the same list
function mapKeyHTML() {
  const dot = (c, rim, big) => `<i class="dot${big ? " big" : ""}" style="background:${c};box-shadow:0 0 0 1.5px ${rim}"></i>`;
  const ring = (c, w) => `<i class="ring" style="border-color:${c};border-width:${w}px"></i>`;
  return [
    `<span>${dot(MK.live, MK.liveRim, 1)}live</span>`,
    `<span>${dot(MK.off, MK.offRim, 1)}off-hour release</span>`,
    `<span>${dot(MK.recent, MK.recentRim)}recent, not live</span>`,
    `<span>${ring(MK.stale, 2)}nothing in 4 days</span>`,
    `<span>${dot(MK.closed, MK.closedRim)}closed</span>`,
    `<span>${ring(MK.rec, 3)}record</span>`,
    `<span>${ring(MK.p95, 2)}top or bottom 5 %</span>`,
    `<span>${ring(MK.sel, 3)}selected</span>`,
    `<span><i class="dia" style="background:${MK.air}"></i>aircraft</span>`,
    `<label><input type="checkbox" class="show-closed"> show closed stations</label>`,
  ].join("");
}
{ const k = document.getElementById("map-key"); if (k) k.innerHTML = mapKeyHTML(); }
legend.onAdd = () => {
  const div = L.DomUtil.create("div");
  div.className += " maplegend";
  div.innerHTML =
    '<span class="leg-chip" title="legend">ⓘ&nbsp;key</span><div class="leg-body">' + mapKeyHTML() + '</div>';
  div.addEventListener("click", e => {          // chip toggles on mobile; CSS gates visibility
    if (!e.target.closest("label"))
      div.classList.toggle("expanded");
  });
  L.DomEvent.disableClickPropagation(div);
  return div;
};
legend.addTo(map);
for (const box of document.querySelectorAll(".show-closed"))
  box.onchange = () => {
    box.checked ? closedLayer.addTo(map) : map.removeLayer(closedLayer);
    document.querySelectorAll(".show-closed").forEach(b => { b.checked = box.checked; });   // keep both boxes in step
  };

function highlight(marker) {
  if (selectedMarker)                      // restore BOTH weight and color, else
    selectedMarker.setStyle({ weight: selectedMarker._baseW || 1,     // every
                              color: selectedMarker._baseC || "#333", opacity: selectedMarker._baseO ?? 1 }); // past
  marker._baseW = marker.options.weight;   // selection keeps a yellow outline
  marker._baseC = marker.options.color;
  marker._baseO = marker.options.opacity;
  marker.setStyle({ weight: 3.5, color: MK.sel, opacity: 1 });
  selectedMarker = marker;
}

function syncControls() {
  document.querySelectorAll('[data-act="latest"], [data-act="archive"]').forEach(b => {
    const on = b.dataset.act === mode;
    b.classList.toggle("on", on); b.setAttribute("aria-pressed", on);
  });
  document.querySelectorAll(".arch-controls").forEach(el =>
    el.style.display = mode === "archive" ? "inline-flex" : "none");
  document.querySelectorAll(".datectl").forEach(el => { el.value = archDate; });
  renderHours();
  renderLaunchStrip();
}

// ── launches: what actually happened at this station, hour by hour ───────
// The old controls offered 00Z and 12Z and nothing else, so an 18Z special
// release that the mirror already held was unreachable — the map could show a
// purple dot the card could not open. Everything below is built from the
// launches that EXIST: the mirror's per-station hour list (last ~4 days), the
// day bundles already unzipped, and the IGRA header lines once that text is
// loaded. Hours are only guessed (00/12) where nothing is known yet.
const igraLaunchCache = new Map();          // gid -> ["YYYY-MM-DD HH:MM", ...] sorted
function igraLaunches(text, gid) {
  if (igraLaunchCache.has(gid)) return igraLaunchCache.get(gid);
  const re = new RegExp("^#" + gid + " ([0-9]{4}) ([0-9]{2}) ([0-9]{2}) ([0-9]{2})", "gm");
  const seen = new Set();
  let m;
  while ((m = re.exec(text)) !== null) {
    const hh = m[4] === "99" ? "12" : m[4];          // 99 = hour unknown, IGRA convention
    seen.add(`${m[1]}-${m[2]}-${m[3]} ${hh}:00`);
  }
  const arr = [...seen].sort();
  igraLaunchCache.set(gid, arr);
  return arr;
}
function knownLaunches() {
  if (!current) return [];
  const set = new Set();
  const me = current.id ? entries[current.id] : null;
  if (me) { (me.hours || []).forEach(h => set.add(h)); if (me.dt) set.add(me.dt); }
  if (current.id) {
    for (const [dkey, bundle] of dayZipCache) {
      if (!bundle) continue;
      const pre = current.id + "_" + dkey;
      for (const k of Object.keys(bundle)) if (k.startsWith(pre))
        set.add(`${dkey.slice(0, 4)}-${dkey.slice(4, 6)}-${dkey.slice(6, 8)} ${k.slice(-6, -4)}:00`);
    }
  }
  if (current.gid && igraLaunchCache.has(current.gid))
    igraLaunchCache.get(current.gid).forEach(h => set.add(h));
  if (lastValidDt) set.add(lastValidDt);
  return [...set].sort();
}
const hourZ = h => String(h).padStart(2, "0") + "Z";
// hours with a known launch on `ymd`; [] when nothing is known for that day
function hoursOn(ymd) {
  return knownLaunches().filter(h => h.startsWith(ymd)).map(h => +h.slice(11, 13));
}
function renderHours() {
  const known = hoursOn(archDate);
  // nothing known (station not loaded, or a date before the mirror window with
  // no IGRA text yet): show the synoptic pair plus the requested hour and say so
  // via title. archHour is left alone - a deep link to an off-hour launch must
  // still ask the sources for that hour; it snaps only once a real launch list
  // says the hour does not exist on this date.
  const hours = known.length ? known : [...new Set([0, 12, archHour])].sort((a, b) => a - b);
  if (known.length && !known.includes(archHour)) {
    archHour = known.reduce((a, b) => Math.abs(b - archHour) < Math.abs(a - archHour) ? b : a);
  }
  const html = hours.map(h =>
    `<button data-hour="${h}" class="${h % 6 ? "special" : ""}${h === archHour ? " on" : ""}" aria-pressed="${h === archHour}"` +
    ` title="${known.length ? (h % 6 ? "off-hour (special) release" : "synoptic launch")
                             : "no launch list for this date yet"}">${hourZ(h)}</button>`).join("");
  document.querySelectorAll(".hours").forEach(el => { el.innerHTML = html; });
}
const MON_S = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function renderLaunchStrip() {
  const el = document.getElementById("launches");
  if (!el) return;
  if (current && current.model) { renderModelStrip(el); return; }
  if (current && current.air) { renderAirStrip(el); return; }
  if (!current || !current.id || !entries[current.id]) { el.innerHTML = ""; return; }
  // the strip is the MIRROR's window (the last ~4 days), plus whatever is on
  // screen — a full IGRA record would be thousands of chips
  const me = entries[current.id];
  const set = new Set(me.hours || []); if (me.dt) set.add(me.dt);
  if (lastValidDt) set.add(lastValidDt);
  const list = [...set].sort();
  if (!list.length) { el.innerHTML = ""; return; }
  const shown = list.slice(-14);
  let html = `<span class="lbl" title="every release the mirror holds for this station">launches</span>`;
  let day = "";
  for (const h of shown) {
    const d = h.slice(0, 10), hh = +h.slice(11, 13);
    if (d !== day) {
      day = d;
      html += `<span class="day">${MON_S[+d.slice(5, 7) - 1]} ${+d.slice(8, 10)}</span>`;
    }
    const on = lastValidDt === h;
    const [ls, lb] = (me.hours || []).includes(h) ? launchSrc(me, h) : [null, null];
    const via = ls === "WIS2" ? ` — WMO WIS 2.0, ${escH(centreName(lb))}` : ls === "IEM" ? " — IEM"
      : ls === "ECCC" ? " — Environment and Climate Change Canada (MSC Datamart)"
      : ls === "TAC" ? ` — WMO GTS TEMP via WIS 2.0, ${escH(centreName(lb))}` : "";
    html += `<button data-launch="${h}" class="${hh % 6 ? "special" : ""}${on ? " on" : ""}" aria-pressed="${on}"` +
      ` title="${d} ${hourZ(hh)}${hh % 6 ? " — off-hour (special) release" : ""}${via}${on ? " — on screen" : ""}">${hourZ(hh)}</button>`;
  }
  el.innerHTML = html;
}
document.getElementById("launches").addEventListener("click", e => {
  const b = e.target.closest("button[data-launch]");
  if (!b) return;
  const h = b.dataset.launch;
  archDate = h.slice(0, 10); archHour = +h.slice(11, 13);
  // the newest launch is what "Latest" shows; anything else is the archive
  const me = current && current.id ? entries[current.id] : null;
  mode = (me && me.dt === h) ? "latest" : "archive";
  syncControls();
  maybeReload();
});
document.addEventListener("click", e => {
  const b = e.target.closest(".hours button[data-hour]");
  if (!b) return;
  archHour = +b.dataset.hour;
  if (mode !== "archive") mode = "archive";
  syncControls();
  maybeReload();
});

function setMode(m2) {
  mode = m2;
  if (m2 === "latest" && current && current.id && entries[current.id] && entries[current.id].dt) {
    const dt = entries[current.id].dt;                  // keep the controls honest
    archDate = dt.slice(0, 10); archHour = +dt.slice(11, 13);
  }
  syncControls();
}

function maybeReload() {
  if (!current) return;
  if (modal.hidden && pinned) modal.hidden = false;   // arrows re-open a pinned compare
  if (!modal.hidden) loadSounding();
}

function stepDate(dir) {
  // Step to the NEXT LAUNCH, whatever hour it was. The known-launch list
  // (mirror hours, unzipped day bundles, IGRA headers once loaded) is walked
  // first; only beyond its ends does the old 00Z/12Z day-stepping apply.
  const cur = `${archDate} ${String(archHour).padStart(2, "0")}:00`;
  const known = knownLaunches();
  if (known.length) {
    let i = known.findIndex(h => h >= cur);
    if (i < 0) i = known.length;                        // past the newest
    let j;
    if (dir < 0) j = i - 1;
    else j = (known[i] === cur) ? i + 1 : i;
    if (j >= 0 && j < known.length) {
      archDate = known[j].slice(0, 10); archHour = +known[j].slice(11, 13);
      if (mode !== "archive") mode = "archive";
      syncControls();
      maybeReload();
      return;
    }
  }
  const dates = (current && current.gid && igraDatesCache.get(current.gid)) || null;
  const dayStep = d => {
    if (dates && dates.length) {
      let i = dates.findIndex(x => x >= archDate);
      if (i < 0) i = dates.length - 1;
      if (dates[i] !== archDate && d < 0) i--;        // between entries going back
      const j = Math.max(0, Math.min(dates.length - 1, i + d));
      return dates[j];
    }
    const dt = new Date(archDate + "T00:00:00Z");
    return new Date(dt.getTime() + d * 864e5).toISOString().slice(0, 10);
  };
  if (dir < 0) {
    if (archHour === 12) archHour = 0;                // 12Z -> 00Z same day
    else { archDate = dayStep(-1); archHour = 12; }   // 00Z -> prev day's 12Z
  } else {
    if (archHour === 0) archHour = 12;                // 00Z -> 12Z same day
    else { archDate = dayStep(1); archHour = 0; }     // 12Z -> next day's 00Z
  }
  if (mode !== "archive") mode = "archive";
  syncControls();
  maybeReload();
}

document.querySelectorAll("[data-act]").forEach(b => {
  b.addEventListener("click", () => {
    const a = b.dataset.act;
    if (a === "latest" || a === "archive") { setMode(a); maybeReload(); }
    else if (a === "dprev") stepDate(-1);
    else if (a === "dnext") stepDate(1);
    else if (a === "lprev") stepLaunch(-1);
    else if (a === "lnext") stepLaunch(1);
  });
});
// one launch back or on from the sounding on screen, whatever the card holds: a station's launches, an aircraft's
// profiles, a model's hours (the strip's own buttons, one along), then a station's archive
function stepLaunch(dir) {
  const strip = [...document.querySelectorAll("#launches button")], i = strip.findIndex(b => b.classList.contains("on"));
  if (i >= 0 && strip[i + dir]) { strip[i + dir].click(); return; }
  if (!current || current.model || current.air) return;
  if (lastValidDt) {
    if (dir > 0 && i >= 0 && i === strip.length - 1) { setStatus("this is the newest launch"); return; }
    archDate = lastValidDt.slice(0, 10); archHour = +lastValidDt.slice(11, 13);
  }
  stepDate(dir);
}
addEventListener("keydown", e => {
  if (EMBED || modal.hidden || DLG.length > 1 || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
  if (e.altKey || e.metaKey || e.ctrlKey || (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName))) return;
  stepLaunch(e.key === "ArrowRight" ? 1 : -1);
  e.preventDefault();
});
document.querySelectorAll("[data-jump]").forEach(b => b.addEventListener("click", () =>
  document.getElementById(b.dataset.jump).scrollIntoView({ block: "start", behavior: "smooth" })));
document.getElementById("tools-btn").addEventListener("click", e =>
  e.currentTarget.setAttribute("aria-expanded", e.currentTarget.getAttribute("aria-expanded") !== "true"));
document.getElementById("goto").addEventListener("change", e => {
  const [s, w, n, east] = e.target.value.split(",").map(Number);
  if (isFinite(east)) map.fitBounds([[s, w], [n, east]]);
  e.target.value = "";
});
// stations that pass `keep`, nearest first: [[km, station], ...]
function nearest(la, lo, keep) {
  return Object.values(igraStations).filter(s => s.id && byWmo[s.id] === s.gid && keep(s))
    .map(s => [map.distance([la, lo], [s.la, s.lo]) / 1000, s]).sort((a, b) => a[0] - b[0]);
}
// the nearest station with a sounding in the last days. The reader's position is used here, in the browser, and sent nowhere.
document.getElementById("near-me").addEventListener("click", () => {
  if (!navigator.geolocation) { setStatus("this browser gives no location"); return; }
  setStatus("finding your location…", true);
  navigator.geolocation.getCurrentPosition(({ coords: c }) => {
    const [hit] = nearest(c.latitude, c.longitude, s => entries[s.id]);
    if (!hit) { setStatus("no station has reported in the last days"); return; }
    map.setView([hit[1].la, hit[1].lo], Math.max(map.getZoom(), 6));
    if (mode !== "latest") setMode("latest");
    selectStation(hit[1]);
  }, e => setStatus(e.code === 1 ? "your browser did not share a location: allow it for this site, or type a city" : "your location could not be found"),
  { maximumAge: 6e5, timeout: 15000 });
});
// the nearest stations that still launch, to go on to without closing the card
function fillNear(la, lo, self) {
  const el = document.getElementById("near");
  el.hidden = !(isFinite(la) && isFinite(lo));
  if (el.hidden) return;
  const rad = Math.PI / 180, near = nearest(la, lo, s => s.id !== self && (entries[s.id] || s.y1 >= ACTIVE_YEAR));
  el.innerHTML = `<option value="">Nearby…</option>` + near.slice(0, 10).map(([km, s]) => {
    const dir = Math.atan2(Math.sin((s.lo - lo) * rad) * Math.cos(s.la * rad),
      Math.cos(la * rad) * Math.sin(s.la * rad) - Math.sin(la * rad) * Math.cos(s.la * rad) * Math.cos((s.lo - lo) * rad)) / rad;
    return `<option value="${escH(s.gid)}">${escH(s.n)}, ${Math.round(km)} km ${["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round((dir + 360) / 45) % 8]}</option>`;
  }).join("");
}
document.getElementById("near").addEventListener("change", e => {
  const s = igraStations[e.target.value];
  if (!s) return;
  map.setView([s.la, s.lo], Math.max(map.getZoom(), 5));
  selectStation(s);
});
// what a number means is in its tooltip; a finger gets the same words on a tap
if (COARSE) document.addEventListener("click", e => {
  const old = document.getElementById("tapnote");
  if (old) old.remove();
  const t = e.target.closest("#keystrip [title], .tables-wrap [title]");
  if (!t) return;
  const n = document.createElement("div");
  n.id = "tapnote"; n.setAttribute("role", "status"); n.textContent = t.title;
  document.body.appendChild(n);
});
document.querySelectorAll(".datectl").forEach(el => {
  el.addEventListener("change", () => {
    if (!el.value) return;                  // cleared, or half typed
    archDate = el.value;
    if (mode !== "archive") mode = "archive";
    syncControls();
    maybeReload();
  });
});
syncControls();

const COUNTRY = { US:"USA", CA:"Canada", MX:"Mexico", BR:"Brazil", AR:"Argentina",
  CH:"China", JA:"Japan", KS:"South Korea", IN:"India", AS:"Australia", NZ:"New Zealand",
  UK:"UK", FR:"France", GM:"Germany", SP:"Spain", PO:"Portugal", IT:"Italy", RS:"Russia",
  NO:"Norway", SW:"Sweden", FI:"Finland", IC:"Iceland", GL:"Greenland", DA:"Denmark",
  NL:"Netherlands", PL:"Poland", AU:"Austria", SZ:"Switzerland", GR:"Greece", TU:"Turkey",
  EG:"Egypt", SF:"South Africa", KE:"Kenya", SA:"Saudi Arabia", IS:"Israel", PK:"Pakistan",
  TH:"Thailand", VM:"Vietnam", ID:"Indonesia", MY:"Malaysia", PH:"Philippines",
  CI:"Chile", PE:"Peru", CO:"Colombia", VE:"Venezuela", EC:"Ecuador", UY:"Uruguay",
  PM:"Panama", CU:"Cuba", FJ:"Fiji" };
function selectStation(s) {
  if (s.id && markerById[s.id] && selectedMarker !== markerById[s.id].m) highlight(markerById[s.id].m);
  current = s;
  document.body.classList.remove("air");
  airTrack.clearLayers();
  if (s.gid && s.n) {                       // country from the IGRA FIPS prefix
    const c = COUNTRY[s.gid.slice(0, 2)];
    if (c && !s.n.includes(c))
      s.n = s.n.replace(/[;,]\s*$/, "") + " (" + c + ")";
  }
  openModal();
  loadClimo(s.gid);
  // coordinates: useful for cross-referencing model soundings / satellite
  const ig = s.gid ? igraStations[s.gid] : null;
  const la = s.la ?? (ig && ig.la), lo = s.lo ?? (ig && ig.lo);
  const el = s.e ?? (ig && ig.e);
  plotCoords = (isFinite(la) && isFinite(lo))
    ? `${Math.abs(la).toFixed(2)}°${la >= 0 ? "N" : "S"}  ` +
      `${Math.abs(lo).toFixed(2)}°${lo >= 0 ? "E" : "W"}` +
      (isFinite(el) ? `  ${Math.round(el)} m` : "")
    : "";
  fillNear(la, lo, s.id);
  fillForecast(la, lo);
  // deep links (#wmoid) are honored on page load, but clicking never rewrites the URL
  document.getElementById("stn-label").textContent = `${s.n || s.gid} · ${s.id || s.gid}`;
  setStatus(mode === "latest"
    ? "fetching latest sounding from the mirror…"
    : "fetching from the NOAA IGRA archive (first load per station can be tens of MB)…", true);
  loadSounding();
}

// ---------- data fetch ----------
function parseCSV(text) {
  const rows = text.trim().split("\n");
  if (!rows[0] || !rows[0].startsWith("time")) return null;
  const out = { P: [], H: [], T: [], D: [], U: [], V: [] };
  let lastP = 1e9;
  for (let i = 1; i < rows.length; i++) {
    const c = rows[i].split(",");
    if (c.length < 13) continue;
    // parseFloat, not +: an empty field must read as missing, never as 0
    const num = k => parseFloat(c[k]);
    const p = num(3) * 100, h = num(4), t = num(5) + 273.15, d = num(6) + 273.15;
    const wd = num(11), ws = num(12);
    if (!isFinite(p) || !isFinite(t) || p >= lastP || p < 2000) continue;
    lastP = p;
    out.P.push(p); out.H.push(isFinite(h) ? h : NaN); out.T.push(t);
    out.D.push(isFinite(d) ? d : NaN);
    if (isFinite(wd) && isFinite(ws)) {
      out.U.push(-ws * Math.sin(wd * Math.PI / 180));
      out.V.push(-ws * Math.cos(wd * Math.PI / 180));
    } else { out.U.push(NaN); out.V.push(NaN); }
  }
  if (out.P.length < 10) return null;
  fillWinds(out);                        // never hand NaN winds to SHARPlib
  return out;
}

function thin(prof, target = 350) {
  const N = prof.P.length;
  if (N <= target) return prof;
  const k = Math.ceil(N / target);
  const out = { P: [], H: [], T: [], D: [], U: [], V: [] };
  for (let i = 0; i < N; i++) {
    if (i === 0 || i === N - 1 || i % k === 0)
      for (const key of Object.keys(out)) out[key].push(prof[key][i]);
  }
  out.wTopP = prof.wTopP;
  return out;
}

async function igraText(gid, year) {
  // the period-of-record file contains everything, so it satisfies any request
  if (igraCache.has(gid + ":por")) return igraCache.get(gid + ":por");
  const recent = year >= new Date().getUTCFullYear() - 1;
  if (recent && igraCache.has(gid + ":y2d")) return igraCache.get(gid + ":y2d");
  const urls = [];
  if (recent) {
    // NCEI names the y2d file by its actual begin year, which tracks how fresh
    // the station's POR file is — usually the current year, sometimes last
    // year. Try both before surrendering to the multi-MB POR download.
    const Y = new Date().getUTCFullYear();
    urls.push(IGRA + `data-y2d/${gid}-data-beg${Y}.txt.zip`);
    urls.push(IGRA + `data-y2d/${gid}-data-beg${Y - 1}.txt.zip`);
  }
  urls.push(IGRA + `data-por/${gid}-data.txt.zip`);
  for (const url of urls) {
    try {
      const r = await fetch(url);
      if (!r.ok) continue;
      const len = +r.headers.get("content-length");
      setStatus(len ? `downloading IGRA archive (${(len / 1048576).toFixed(1)} MB)…`
                    : "downloading IGRA archive…", true);
      const buf = new Uint8Array(await r.arrayBuffer());
      setStatus("decompressing…", true);
      const fz = await needFflate();
      const files = fz.unzipSync(buf);
      const text = fz.strFromU8(files[Object.keys(files)[0]]);
      // decompressed POR texts run 50–150+ MB; unbounded caching OOMs mobile
      // tabs after a few archive stations — keep only the most recent two
      while (igraCache.size >= 2) igraCache.delete(igraCache.keys().next().value);
      igraCache.set(url.includes("data-y2d") ? gid + ":y2d" : gid + ":por", text);
      return text;
    } catch (e) { /* try next */ }
  }
  return null;
}

const igraDatesCache = new Map();
function igraDates(text, gid) {
  if (igraDatesCache.has(gid)) return igraDatesCache.get(gid);
  const re = new RegExp("^#" + gid + " ([0-9]{4}) ([0-9]{2}) ([0-9]{2})", "gm");
  const seen = new Set();
  let m;
  while ((m = re.exec(text)) !== null) seen.add(m[1] + "-" + m[2] + "-" + m[3]);
  const arr = [...seen].sort();
  igraDatesCache.set(gid, arr);
  return arr;
}

const iv = (line, a, b) => {
  const v = parseInt(line.slice(a, b), 10);
  return (v === -9999 || v === -8888 || isNaN(v)) ? null : v;
};

function parseIGRA(text, gid, ymd, wantHour, elev) {
  const [Y, Mo, D] = ymd.split("-");
  const re = new RegExp("^#" + gid + " " + Y + " " + Mo + " " + D + " ([0-9]{2})", "gm");
  let best = null, m;
  while ((m = re.exec(text)) !== null) {
    const hh = +m[1] === 99 ? 12 : +m[1];
    if (best === null || Math.abs(hh - wantHour) < Math.abs(best.hh - wantHour))
      best = { idx: m.index, hh };
  }
  if (!best) return null;
  const lines = text.slice(best.idx).split("\n");
  const nlev = parseInt(lines[0].slice(32, 36), 10);
  // IGRA levels can be thermo-only, wind-only, or both — collect separately
  const stdP = h => 101325 * Math.pow(1 - 2.25577e-5 * h, 5.25588);  // ISA, Pa
  const thermo = [], winds = [];
  for (let i = 1; i <= nlev && i < lines.length; i++) {
    const L = lines[i];
    let p = iv(L, 9, 15);
    const gph = iv(L, 16, 21), tt = iv(L, 22, 27), dpdp = iv(L, 34, 39);
    const rh = iv(L, 28, 33);               // pre-~1990 US records carry RH, not DPDP
    const wd = iv(L, 40, 45), ws = iv(L, 46, 51);
    // pilot-balloon levels report by height with pressure missing
    if (p === null && gph !== null && gph > -900) p = stdP(gph);
    if (p === null || p < 2000) continue;
    if (wd !== null && ws !== null && ws >= 0)
      winds.push({ p, h: gph, u: -(ws / 10) * Math.sin(wd * Math.PI / 180),
                              v: -(ws / 10) * Math.cos(wd * Math.PI / 180) });
    if (tt !== null && tt > -8888) {
      // moisture: dewpoint depression when present; otherwise derive Td from RH
      // (1970s US soundings report RH only — requiring DPDP threw away the whole
      // thermo profile and mislabelled real soundings as wind-only pibals)
      let D = NaN;
      if (dpdp !== null) D = tt / 10 + 273.15 - dpdp / 10;
      else if (rh !== null && rh > 0) {
        const tc = tt / 10, RH = Math.min(100, rh / 10);
        const gamma = Math.log(RH / 100) + 17.67 * tc / (tc + 243.5);
        D = 243.5 * gamma / (17.67 - gamma) + 273.15;
      }
      thermo.push({ p, gph, T: tt / 10 + 273.15, D });
    }
  }
  thermo.sort((a, b) => b.p - a.p);
  winds.sort((a, b) => b.p - a.p);
  // "wind-only" means genuinely no usable thermo — NOT "coarse". 1960s marine
  // records (ships, buoy sites) carry 5-7 mandatory-level temperatures, which
  // an 8-level cutoff would throw away.
  const windOnly = thermo.length < 3;
  if (windOnly && winds.length < 4) return null;
  const windAtP = p => {
    if (!winds.length) return { u: 0, v: 0 };
    if (p >= winds[0].p) return winds[0];
    for (let j = 1; j < winds.length; j++) {
      if (winds[j].p <= p) {
        const f = Math.log(winds[j - 1].p / p) / Math.log(winds[j - 1].p / winds[j].p);
        return { u: winds[j - 1].u + f * (winds[j].u - winds[j - 1].u),
                 v: winds[j - 1].v + f * (winds[j].v - winds[j - 1].v) };
      }
    }
    return winds[winds.length - 1];
  };
  const out = { P: [], H: [], T: [], D: [], U: [], V: [], wTopP: winds.length ? winds[winds.length - 1].p : Infinity };
  let lastP = 1e9, lastH = elev, lastT = null;
  if (windOnly) {                                   // pilot-balloon: hodograph only
    let lp = 1e9;
    for (const w of winds) {
      if (w.p >= lp) continue;
      lp = w.p;
      const Hm = (w.h !== null && w.h > -900) ? w.h
        : elev + (287.05 * 250.0 / 9.80665) * Math.log(1e5 / w.p);
      out.P.push(w.p); out.H.push(Hm); out.T.push(NaN); out.D.push(NaN);
      out.U.push(w.u); out.V.push(w.v);
    }
    return out.P.length >= 4
      ? { prof: out, hh: best.hh, nWind: winds.length, windOnly: true } : null;
  }
  for (const lv of thermo) {
    if (lv.p >= lastP) continue;
    let Hm;
    if (lv.gph !== null) Hm = lv.gph;
    else {
      const Tbar = lastT === null ? lv.T : (lv.T + lastT) / 2;
      Hm = lastH + (287.05 * Tbar / 9.80665) * Math.log(lastP / lv.p);
    }
    if (out.P.length === 0 && lv.gph === null) Hm = elev;
    lastP = lv.p; lastH = Hm; lastT = lv.T;
    const w = windAtP(lv.p);
    out.P.push(lv.p); out.H.push(Hm); out.T.push(lv.T); out.D.push(lv.D);
    out.U.push(w.u); out.V.push(w.v);
  }
  // 1960s marine soundings are mandatory-levels-only — 5-7 levels is a real
  // profile, not noise. Require just enough for SHARPlib to work with.
  return out.P.length >= 4 ? { prof: out, hh: best.hh, nWind: winds.length } : null;
}

let loadSeq = 0;
async function loadSounding() {
  if (!current) return;
  if (current.model) { showModelHour(MS.idx); return; }
  if (current.air) { showAircraft(current.i); return; }
  const seq = ++loadSeq;                 // stale-response guard
  const stale = () => seq !== loadSeq;
  await wasmReady;
  if (wasmFailed) {
    setStatus(`analysis engine failed to load (${wasmFailed}) — reload the page`);
    return;
  }
  if (stale()) return;
  if (mode === "latest") {
    const s = entries[current.id];
    // real-time first: SPC (fastest US), then IEM (US/Canada, more levels)
    if (current.id && iemMap && iemMap[current.id]) {
      setStatus("fetching real-time sounding…", true);
      let got = await fetchSPC(current.id).catch(() => null)
        || await fetchIEM(current.id).catch(() => null);
      if (stale()) return;
      // SPC/IEM walk back up to 3 slots when the newest is missing on their
      // side — never let that beat a NEWER launch already on the mirror
      if (got && s && s.dt && s.dt > got.valid) got = null;
      if (got) {
        setStatus(`valid ${got.valid}Z · ${got.prof.P.length} levels (${got.src})`);
        plotTitle = `${current.n || ""} ${current.id}  ·  ${got.valid}Z`.trim();
        plotNote = ""; lastDoy = doyOf(got.valid); lastHourZ = hourOf(got.valid);
        lastValidDt = got.valid;
        noteLatest(current.id, got.valid);
        render(thin(lastProfFull = got.prof));
        return;
      }
    }
    if (s && s.dt && s.src !== "IGRA") {
      setStatus("fetching…", true);
      try {
        const r = await ghFetch("skewt-data", "soundings/" + current.id + ".csv", s.dt);
        if (!r.ok) throw 0;
        const prof = parseCSV(await r.text());
        if (stale()) return;
        if (!prof) throw 0;
        setStatus(`valid ${s.dt}Z · ${prof.P.length} levels (${srcLabel(s.src, s.by)})`);
        plotTitle = `${current.n || ""} ${current.id}  ·  ${s.dt}Z`.trim();
        plotNote = ""; lastDoy = doyOf(s.dt); lastHourZ = hourOf(s.dt);
        lastValidDt = s.dt;
        render(thin(lastProfFull = prof));
        return;
      } catch (e) { /* mirror failed — fall through to the archive */ }
    }
    // No live source at all (station absent from SPC/IEM and the mirror):
    // "Latest" should still mean something — show the newest ARCHIVED sounding
    // rather than a dead end. The nearest-available fallback below finds it.
    setStatus(s && s.src === "IGRA"
      ? "fetching this station's newest sounding from NOAA IGRA v2 (daily update, about a day behind)…"
      : "no live feed — fetching this station's newest archived sounding…", true);
  }
  // archive mode: recent launches come from the mirror's per-launch files when
  // available (~4-day retention), else the day bundles, else NOAA IGRA v2.
  // (Latest mode lands here too when no live source exists — with today's
  // date, so the fallback resolves to the newest launch on record.)
  const ymd = mode === "latest" ? new Date().toISOString().slice(0, 10) : archDate;
  const me = current.id ? entries[current.id] : null;
  const wantDt = `${ymd} ${String(archHour).padStart(2, "0")}:00`;
  if (me && (me.hours || []).includes(wantDt)) {
    setStatus("fetching sounding from the mirror…", true);
    try {
      const tag = wantDt.replace(/[-: ]/g, "").slice(0, 10);
      const r = await ghFetch("skewt-data", "soundings/" + current.id + "_" + tag + ".csv", tag);
      if (r.ok) {
        const prof = parseCSV(await r.text());
        if (stale()) return;              // user switched station mid-download
        if (prof) {
          const [hs, hb] = launchSrc(me, wantDt);
          setStatus(`valid ${wantDt}Z · ${prof.P.length} levels (${srcLabel(hs, hb)})`);
          plotTitle = `${current.n || ""} ${current.id}  ·  ${wantDt}Z`.trim();
          plotNote = ""; lastDoy = doyOf(wantDt); lastHourZ = hourOf(wantDt);
          lastValidDt = wantDt;
          render(thin(lastProfFull = prof));
          return;
        }
      }
    } catch (e) { /* fall through to IGRA */ }
  }
  // permanent day bundles (IEM + IGRA launches, from the archive branch)
  if (current.id && ymd >= DAY_ARCHIVE_START) {
    const dkey = ymd.replaceAll("-", "");
    if (!dayZipCache.has(dkey)) {
      setStatus(`downloading day bundle ${ymd}…`, true);
      try {
        const r = await ghFetch("skewt-archive", "day-" + dkey + ".zip", null, true);
        // a day with no bundle (404) is remembered; a failed fetch is tried again
        if (r.ok) dayZipCache.set(dkey, (await needFflate()).unzipSync(new Uint8Array(await r.arrayBuffer())));
        else if (r.status === 404) dayZipCache.set(dkey, null);
      } catch (e) { /* transient network failure — don't cache, retry next time */ }
    }
    if (stale()) return;                  // user switched station mid-download
    const bundle = dayZipCache.get(dkey);
    if (bundle) {
      const want = `${current.id}_${dkey}${p2(archHour)}.csv`;
      let pick = bundle[want] ? want : null;
      if (!pick) {
        // the requested hour is not in the bundle: the station's launch nearest
        // to it that day (the newest one in Latest mode)
        const mine = Object.keys(bundle).filter(k => k.startsWith(current.id + "_") && k.endsWith(".csv")).sort();
        const hhOf = k => +k.slice(-6, -4);
        pick = mode === "latest" ? mine[mine.length - 1]
          : mine.reduce((a, k) => !a || Math.abs(hhOf(k) - archHour) < Math.abs(hhOf(a) - archHour) ? k : a, null);
      }
      if (pick) {
        const prof = parseCSV((await needFflate()).strFromU8(bundle[pick]));
        if (prof) {
          const hh = pick.slice(-6, -4);
          setStatus(`valid ${ymd} ${hh}Z · ${prof.P.length} levels (day archive)`);
          plotTitle = `${current.n || ""} ${current.id}  ·  ${ymd} ${hh}Z`.trim();
          plotNote = ""; lastDoy = doyOf(ymd); lastHourZ = +hh;
          lastValidDt = `${ymd} ${hh}:00`;
          render(thin(lastProfFull = prof));
          return;
        }
      }
    }
  }
  if (!current.gid) { clearPlot("station not in the IGRA archive"); return; }   // never leave the previous station's plot under this name
  const text = await igraText(current.gid, +ymd.slice(0, 4));
  if (stale()) return;
  if (!text) { clearPlot("IGRA archive file unavailable for this station"); return; }
  igraLaunches(text, current.gid);          // hour chips + ◀ ▶ now know every launch
  let shown = ymd, fellBack = false;
  let got = parseIGRA(text, current.gid, ymd, archHour, current.e || 0);
  if (!got) {
    // walk outward from the requested date (nearest-first), capped, until a
    // sounding parses. parseIGRA returns wind-only pibal profiles too, so this
    // also lands hodograph-only stations on a usable launch.
    const dates = igraDates(text, current.gid);
    let ci = dates.length - 1;
    while (ci >= 0 && dates[ci] > ymd) ci--;        // nearest index <= requested
    const order = [];
    for (let d = 0; d < dates.length && order.length < 400; d++) {
      if (ci - d >= 0) order.push(ci - d);
      if (ci + 1 + d < dates.length) order.push(ci + 1 + d);
    }
    for (const k of order) {
      // Latest wants that date's last launch, not the one nearest an hour picked earlier
      got = parseIGRA(text, current.gid, dates[k], mode === "latest" ? 23 : archHour, current.e || 0);
      if (got) { shown = dates[k]; fellBack = true; archDate = dates[k]; syncControls(); break; }
    }
  }
  if (!got) {
    clearPlot("this station reported pilot-balloon winds only — no temperature soundings");
    return;
  }
  setStatus(`valid ${shown} ${String(got.hh).padStart(2, "0")}Z · ` +
    (got.windOnly ? `${got.nWind} wind levels — pilot balloon, hodograph only`
                  : `${got.prof.P.length} levels, ${got.nWind} wind levels`) +
    ` (NOAA IGRA v2)` + (fellBack ? (mode === "latest" ? " — newest on file; IGRA updates daily, about a day behind"
                                    : ` — nearest available to ${ymd}`) : ""));
  plotTitle = `${current.n || ""} ${current.id || current.gid}  ·  ${shown} ` +
    `${String(got.hh).padStart(2, "0")}Z`.trim();
  plotNote = got.windOnly
    ? "⚠ WIND-ONLY DATA (pilot balloon) — no temperature; hodograph valid" : "";
  // shown is date-only — hourOf() would default every IGRA sounding to 12Z and
  // skew the fog model + same-hour climatology for 00Z launches; use the real hour
  lastDoy = doyOf(shown); lastHourZ = got.hh;
  lastValidDt = `${shown} ${String(got.hh).padStart(2, "0")}:00`;
  render(thin(lastProfFull = got.prof));
}

// ---------- compute ----------
// Latitude of the sounding on screen, from the line under its title; NaN when it is not known.
function siteLat() {
  const m = /([\d.]+)°([NS])/.exec(plotCoords || "");
  return m ? +m[1] * (m[2] === "S" ? -1 : 1) : NaN;
}
// South of the equator the cyclonic supercell is Bunkers' LEFT mover, and SHARPlib works with the right one only. Its
// winds are therefore given mirrored north to south, and the vectors and helicities mirrored back: o[22..23] is the
// cyclonic mover everywhere (the left one in the south), o[24..25] the other; helicity keeps its real sign, so the
// cyclonic storm's is negative in the south; SCP, STP and ECAPE are the cyclonic storm's.
const O_NORTHWARD = [19, 21, 23, 25, 48, 50, 52], O_SRH = [26, 27, 30];
function unmirror(o) {
  for (const i of [...O_NORTHWARD, ...O_SRH]) if (o[i] !== MISSING) o[i] = -o[i];
}
// Numbers that need winds higher than the balloon reported them: missing, not worked out from its last wind carried up.
function dropUnmeasuredWinds(prof, o) {
  const top = isFinite(prof.wTopP) ? interpHagl(prof, prof.wTopP) + 1 : -1, el = interpHagl(prof, o[14]);
  const drop = (need, ix) => { if (top < need) for (const i of ix) o[i] = MISSING; };
  drop(1000, [20, 21]);
  drop(6000, [18, 19, 22, 23, 24, 25, 26, 27, 30, 31, 32, 33, 42, 43, 44, 45, 47, 48]);
  if (el !== null) drop(el / 2, [31, 32, 33]);
  if (!(prof.wTopP <= 30000)) for (const i of [49, 50, 51, 52]) o[i] = MISSING;
}
function compute(prof) {
  const N = prof.P.length, south = siteLat() < 0;
  const ptrs = ["P", "H", "T", "D", "U", "V"].map(k => f32(k === "V" && south ? prof.V.map(v => -v) : prof[k]));
  const nOut = M._out_size();          // ask the WASM; never hardcode the output size
  const out = M._malloc(nOut * 4);
  const tr = [M._malloc(N * 4), M._malloc(N * 4), M._malloc(N * 4)];
  const _rc = M._compute_sounding(...ptrs, N, out, tr[0], tr[1], tr[2]);
  // ECAPE comes back as a ~1e8 sentinel when a profile is too short for a parcel (truncated IGRA soundings ending
  // near 650 hPa printed "99915704 J/kg"); nothing in the output is legitimately that large, so read it as missing
  const o = Array.from(M.HEAPF32.subarray(out / 4, out / 4 + nOut), v => Math.abs(v) >= 1e7 ? MISSING : v);
  const traces = tr.map(p => Array.from(M.HEAPF32.subarray(p / 4, p / 4 + N)));
  [...ptrs, out, ...tr].forEach(p => M._free(p));
  if (_rc !== 0) console.warn("compute_sounding rc=", _rc);
  if (south) unmirror(o);
  dropUnmeasuredWinds(prof, o);
  return { rc: _rc, o, sb: traces[0], ml: traces[1], mu: traces[2] };
}

function traceAdiabat(startP, startT, startD, pGrid) {
  const pp = f32(pGrid), oo = M._malloc(pGrid.length * 4);
  M._trace_adiabat(startP, startT, startD, pp, oo, pGrid.length);
  const r = Array.from(M.HEAPF32.subarray(oo / 4, oo / 4 + pGrid.length));
  M._free(pp); M._free(oo);
  return r;
}

// ---------- theme + helpers ----------
const TH = {
  bg: "#0a0a14", panel: "#11111c", grid: "#23233a", gridSub: "#191928",
  ink: "#e8e8f0", muted: "#8b8ba3",
  temp: "#ff453a", dwpt: "#30d158", vtmp: "#ff9f9b",
  parcelMU: "#ffffff", parcelSB: "#ff9f0a", parcelML: "#64d2ff",
  isotherm: "#26263e", isotherm0: "#3d5a8f", dryad: "#3a2f1f", moistad: "#1d3a2a",
  mixr: "#245536", lcl: "#30d158", lfc: "#ffd60a", el: "#bf5af2", eil: "#64d2ff",
  barb: "#cfd0e2",
};
const KT = 1.9438;
// the reader's units, kept in this browser: knots and feet, or metres a second and metres. Barbs, the flight categories
// and every threshold stay on the knots and feet they are defined in.
let METRIC = false;
try { METRIC = localStorage.getItem("skewt-metric") === "1"; } catch (e) { /* storage blocked: knots */ }
const windK = () => METRIC ? 1 : KT, windU = () => METRIC ? "m/s" : "kt";
const windTxt = ms => `${Math.round(ms * windK())} ${windU()}`;
const kftTxt = z => METRIC ? "" : ` · ${(z * 3.28084 / 1000).toFixed(1)} kft`;

function interpHagl(prof, pPa) {          // height AGL (m) at pressure, log-p linear
  if (!isFinite(pPa) || pPa === MISSING) return null;
  const P = prof.P, H = prof.H;
  if (pPa >= P[0]) return 0;
  for (let i = 1; i < P.length; i++) {
    if (P[i] <= pPa) {
      const f = Math.log(P[i - 1] / pPa) / Math.log(P[i - 1] / P[i]);
      return H[i - 1] + f * (H[i] - H[i - 1]) - H[0];
    }
  }
  return null;
}
function h1000Msl(prof) {                  // 1000 hPa height (m MSL); under a surface within 20 hPa, hypsometric
  const p0 = prof.P[0];
  if (p0 >= 100000) return interpP(prof, "H", 100000);
  if (100000 - p0 >= 2000 || !isFinite(prof.T[0])) return NaN;
  const e = isFinite(prof.D[0]) ? 611.2 * Math.exp(17.67 * (prof.D[0] - 273.15) / (prof.D[0] - 29.65)) : 0;
  const tv = prof.T[0] / (1 - 0.378 * e / p0);
  return prof.H[0] - 287.05 * tv / 9.80665 * Math.log(100000 / p0);
}
function interpP(prof, key, pPa) {         // interp any field at pressure (log-p)
  const P = prof.P, A = prof[key];
  if (!isFinite(pPa)) return NaN;
  if ((key === "U" || key === "V") && pPa < prof.wTopP - 1) return NaN;   // above the last reported wind
  if (pPa >= P[0]) return (pPa - P[0] < 2000) ? A[0] : NaN;   // underground = "—"''
  for (let i = 1; i < P.length; i++) {
    if (P[i] <= pPa) {
      if (!isFinite(A[i]) || !isFinite(A[i - 1])) return NaN;
      const f = Math.log(P[i - 1] / pPa) / Math.log(P[i - 1] / P[i]);
      return A[i - 1] + f * (A[i] - A[i - 1]);
    }
  }
  return NaN;
}
// Equivalent potential temperature, Bolton (1980) eq. 43 — accurate to ~0.3 K,
// the operational standard (same formulation SPC/SHARPpy use).
function thetaEK(Pa, Tk, Dk) {
  if (![Pa, Tk, Dk].every(isFinite)) return NaN;
  const tdc = Dk - 273.15;
  const e = 6.112 * Math.exp(17.67 * tdc / (tdc + 243.5));         // hPa
  const r = 0.622 * e / Math.max(Pa / 100 - e, 0.1);               // kg/kg
  const TL = 2840 / (3.5 * Math.log(Tk) - Math.log(Math.max(e, 1e-3)) - 4.805) + 55;
  return Tk * Math.pow(100000 / Pa, 0.2854 * (1 - 0.28 * r)) *
         Math.exp((3376 / TL - 2.54) * r * (1 + 0.81 * r));
}

// SHARPlib has no tropopause routine.
//  • WMO: lowest level (its height above sea level, as tropopause heights are given) from which the lapse rate drops to <=2 K/km AND the mean lapse
//    rate stays <=2 K/km through the next 2 km (guards against false hits).
function tropopause(prof) {
  const P = prof.P, T = prof.T, H = prof.H, n = P.length;
  let wmoZ = NaN, wmoP = NaN;
  for (let i = 1; i < n; i++) {
    if (P[i] > 50000) continue;                 // search above 500 hPa
    if (P[i] < 7000) break;
    if (!isFinite(T[i]) || !isFinite(T[i - 1]) || !isFinite(H[i]) || !isFinite(H[i - 1])) continue;
    const dz = H[i] - H[i - 1];
    if (dz <= 0) continue;
    const lr = -(T[i] - T[i - 1]) / dz * 1000;  // K/km, + = cooling upward
    if (lr > 2) continue;
    let ok = true, above = 0;                   // sustained through the next 2 km?
    for (let j = i; j < n; j++) {
      if (!isFinite(T[j]) || !isFinite(H[j])) continue;
      above = H[j] - H[i - 1];
      if (above > 2000) break;
      if (-(T[j] - T[i - 1]) / above * 1000 > 2) { ok = false; break; }
    }
    // a sounding that ends inside those 2 km has not shown a tropopause
    if (ok && above >= 2000) { wmoZ = H[i - 1]; wmoP = P[i - 1]; break; }
  }
  return { wmoZ, wmoP };
}

// Column relative humidity: CRH = ∫q dp / ∫q_sat dp — the mass-weighted column
// saturation fraction. In the tropics this, not CAPE, is what convective onset
// scales with, so it's the moisture variable that actually matters there.
function columnRH(prof, pTopPa = 10000) {
  const esat = tc => 611.2 * Math.exp(17.67 * tc / (tc + 243.5));   // Pa
  const mix = (Pa, Tk) => { const e = esat(Tk - 273.15); return 0.622 * e / Math.max(Pa - e, 1); };
  let w = 0, ws = 0;
  for (let i = 1; i < prof.P.length; i++) {
    const P0 = prof.P[i - 1], P1 = prof.P[i];
    if (P1 < pTopPa) break;
    if (![prof.T[i], prof.T[i - 1], prof.D[i], prof.D[i - 1]].every(isFinite)) continue;
    const dp = P0 - P1;
    if (dp <= 0) continue;
    w  += 0.5 * (mix(P0, prof.D[i - 1]) + mix(P1, prof.D[i])) * dp;
    ws += 0.5 * (mix(P0, prof.T[i - 1]) + mix(P1, prof.T[i])) * dp;
  }
  return ws > 0 ? 100 * w / ws : NaN;
}

// mean RH through a pressure layer (mid-levels drive entrainment)
function layerRH(prof, pBotPa, pTopPa) {
  const esat = tc => 611.2 * Math.exp(17.67 * tc / (tc + 243.5));
  let s = 0, dpSum = 0;
  for (let i = 1; i < prof.P.length; i++) {
    const P1 = prof.P[i];
    if (P1 > pBotPa || P1 < pTopPa) continue;
    if (!isFinite(prof.T[i]) || !isFinite(prof.D[i])) continue;
    const rh = 100 * esat(prof.D[i] - 273.15) / esat(prof.T[i] - 273.15);
    const dp = prof.P[i - 1] - P1;
    if (dp <= 0) continue;
    s += Math.min(100, rh) * dp; dpSum += dp;
  }
  return dpSum > 0 ? s / dpSum : NaN;
}

// ---- winter diagnostics ----------------------------------------------------
// Precipitation type by the energy areas of Bourgouin (2000). Going down from the top, each run of levels above or below
// 0 °C is one area, Rd ∫ (T − 273.15) d ln p: a warm one melts the snow, a cold one under it may refreeze the drops.
//   warm area at the ground: under 5.6 J/kg snow, to 13.2 a mix, over it rain;
//   warm area aloft: under 2 J/kg it stays snow; else ice pellets if the cold area under it is over 66 + 0.66 PA,
//   freezing rain if it is under 46 + 0.66 PA, a mix between.
const RD = 287.05;
function precipType(prof) {
  const P = prof.P, lv = [];
  for (let i = P.length - 1; i >= 0; i--) if (P[i] >= 20000 && isFinite(prof.T[i])) lv.push([Math.log(P[i]), prof.T[i] - 273.15]);
  if (lv.length < 2) return { type: "—", PA: NaN, NA: NaN };
  const areas = [];                                  // signed, J/kg, from the top down
  const add = (x0, t0, x1, t1) => {
    const e = RD * 0.5 * (t0 + t1) * (x1 - x0);
    if (!e) return;
    if (areas.length && Math.sign(areas[areas.length - 1]) === Math.sign(e)) areas[areas.length - 1] += e; else areas.push(e);
  };
  for (let k = 1; k < lv.length; k++) {
    const [x0, t0] = lv[k - 1], [x1, t1] = lv[k];
    if (t0 * t1 < 0) { const x = x0 + (x1 - x0) * t0 / (t0 - t1); add(x0, t0, x, 0); add(x, 0, x1, t1); } else add(x0, t0, x1, t1);
  }
  let type = "Snow", PA = 0, NA = 0;
  areas.forEach((e, k) => {
    if (e > 0) {
      const solid = type === "Snow" || type === "Ice pellets";
      if (k === areas.length - 1) {                  // it reaches the ground
        if (!solid || e > 13.2) type = "Rain"; else if (e >= 5.6) type = `${type} / rain mix`;
        if (e >= 5.6 || !PA) { PA = e; NA = 0; }
      } else if (e >= 2) { PA = e; NA = 0; type = "Rain"; }
    } else if (PA && type === "Rain") {
      NA = -e;
      type = NA > 66 + 0.66 * PA ? "Ice pellets" : NA < 46 + 0.66 * PA ? "Freezing rain" : "Ice pellets / freezing rain";
      if (k < areas.length - 1 && type !== "Ice pellets") type = "Rain";   // still liquid when it falls into the warm air below
    }
  });
  return { type, PA, NA };
}

function wetbulbC(Tc, Tdc, pPa) {          // psychrometric equation at the level's pressure (°C)
  const es = tc => 6.112 * Math.exp(17.67 * tc / (tc + 243.5));
  const e = es(Math.min(Tdc, Tc)), p = pPa / 100;
  let lo = Math.min(Tdc, Tc), hi = Tc;     // e = es(Tw) - 6.6e-4 (1 + 0.00115 Tw) p (T - Tw), bisected
  for (let k = 0; k < 40; k++) {
    const tw = 0.5 * (lo + hi);
    if (es(tw) - 6.6e-4 * (1 + 0.00115 * tw) * p * (Tc - tw) > e) hi = tw; else lo = tw;
  }
  return 0.5 * (lo + hi);
}
function wbzAgl(prof) {                    // wet-bulb 0 °C height, m AGL
  const P = prof.P, T = prof.T, D = prof.D, H = prof.H;
  let prevW = null, prevH = null;
  for (let i = 0; i < P.length; i++) {
    if (!isFinite(T[i]) || !isFinite(D[i])) continue;
    const w = wetbulbC(T[i] - 273.15, D[i] - 273.15, P[i]);
    if (prevW !== null && prevW >= 0 && w < 0) {
      const f = prevW / (prevW - w);
      return prevH + f * (H[i] - prevH) - H[0];
    }
    prevW = w; prevH = H[i];
  }
  return NaN;
}
function freezingLvlAgl(prof) {            // lowest 0 °C crossing, m AGL
  const P = prof.P, T = prof.T, H = prof.H;
  for (let i = 1; i < P.length; i++) {
    if (isFinite(T[i]) && isFinite(T[i - 1]) &&
        (T[i - 1] - 273.15) >= 0 && (T[i] - 273.15) < 0) {
      const f = (273.15 - T[i - 1]) / (T[i] - T[i - 1]);
      return H[i - 1] + f * (H[i] - H[i - 1]) - H[0];
    }
  }
  return NaN;
}
function meanWindAgl(prof, z0, z1) {        // height-weighted mean wind through an AGL layer (m/s)
  const sfc = prof.H[0], Z = [], U = [], V = [];
  for (let i = 0; i < prof.P.length; i++) {
    if (!isFinite(prof.H[i]) || !isFinite(prof.U[i]) || !isFinite(prof.V[i])) continue;
    if (prof.P[i] < prof.wTopP - 1) break;   // past the last reported wind
    Z.push(prof.H[i] - sfc); U.push(prof.U[i]); V.push(prof.V[i]);
  }
  if (Z.length < 2) return null;
  const a = Math.max(z0, Z[0]), b = Math.min(z1, Z.at(-1));
  if (b - a < 0.8 * (z1 - z0)) return null;  // the winds must span most of the layer
  const at = z => {
    let i = 1;
    while (i < Z.length - 1 && Z[i] < z) i++;
    const f = (z - Z[i - 1]) / (Z[i] - Z[i - 1]);
    return [U[i - 1] + f * (U[i] - U[i - 1]), V[i - 1] + f * (V[i] - V[i - 1])];
  };
  const pts = [[a, at(a)]];
  for (let i = 0; i < Z.length; i++) if (Z[i] > a && Z[i] < b) pts.push([Z[i], [U[i], V[i]]]);
  pts.push([b, at(b)]);
  let su = 0, sv = 0;
  for (let i = 1; i < pts.length; i++) {
    const dz = pts[i][0] - pts[i - 1][0];
    su += 0.5 * (pts[i][1][0] + pts[i - 1][1][0]) * dz;
    sv += 0.5 * (pts[i][1][1] + pts[i - 1][1][1]) * dz;
  }
  return [su / (b - a), sv / (b - a)];
}
// ---- Gust estimate (methodology.html#gust): quantile gradient-boosted trees on the profile alone, trained on US
// raob/airport pairs against the highest gust in the 2 h after launch (scripts/skewt/verify_gust_score.py export).
// The features port scripts/skewt/gustport.py line for line (numpy.interp included); gustport_jstest.js checks it.
const GUST_V = "e5dc4369";  // gust_model.json's hash, pinned by scripts/skewt/stamp_assets.py
let GUST_MODEL = null, gustModelAsked = false;
const gustNum = v => typeof v === "number" && isFinite(v) && v !== MISSING;
function npInterp(x, xp, fp) {              // numpy.interp, clamped at the ends
  const n = xp.length;
  if (!(x > xp[0])) return x === xp[0] || x < xp[0] ? fp[0] : NaN;
  if (x >= xp[n - 1]) return fp[n - 1];
  let lo = 0, hi = n - 1;                   // xp[lo] <= x < xp[hi]
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m] <= x) lo = m; else hi = m; }
  if (x === xp[lo]) return fp[lo];
  return (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo]) * (x - xp[lo]) + fp[lo];
}
function gustGrid(prof) {                   // (z, u, v, theta-v) every 25 m from the ground to 4 km AGL
  const H = prof.H, z = H.map(h => h - H[0]), top = Math.min(4000, z[z.length - 1]), zg = [];
  for (let k = 0; k * 25 < top + 1e-6; k++) zg.push(k * 25);
  const thv = prof.P.map((P, i) => {
    const D = prof.D[i], e = 611.2 * Math.exp(17.67 * (D - 273.15) / (D - 29.65)), q = 0.622 * e / (P - 0.378 * e);
    return prof.T[i] * (1e5 / P) ** 0.2857 * (1 + 0.608 * q);
  });
  const at = a => zg.map(x => npInterp(x, z, a));
  return { zg, u: at(prof.U), v: at(prof.V), thv: at(thv) };
}
function gustBrasseur(g, alpha = 1, lam = 150, ric = 0.25) {   // Brasseur (2001) with diagnosed TKE -> [gust, upper, z]
  const { zg, u, v, thv } = g, n = zg.length, spd = zg.map((_, i) => Math.hypot(u[i], v[i]));
  if (n < 3) return [spd[0], spd[0], 0];
  const E = [];
  for (let i = 0; i < n - 1; i++) {
    const dz = zg[i + 1] - zg[i], du = (u[i + 1] - u[i]) / dz, dv = (v[i + 1] - v[i]) / dz, s2 = du * du + dv * dv;
    const zm = 0.5 * (zg[i + 1] + zg[i]), n2 = 9.80665 / (0.5 * (thv[i + 1] + thv[i])) * (thv[i + 1] - thv[i]) / dz;
    const ri = n2 / Math.max(s2, 1e-8), c = Math.max(1 - ri / ric, 0);
    const f = ri < 0 ? Math.sqrt(Math.max(1 - 16 * ri, 0)) : c * c, l = 0.4 * zm / (1 + 0.4 * zm / lam);
    const e = l * Math.sqrt(s2) * f / 0.5;
    E.push(e * e);
  }
  E.unshift(E[0]);
  let cumE = 0, inv = 0, k = 0, best = -Infinity, upper = spd[0], turb = true;
  for (let i = 0; i < n; i++) {
    if (i > 0) {
      const dz = zg[i] - zg[i - 1];
      cumE += 0.5 * (E[i] + E[i - 1]) * dz;
      inv += 0.5 * (1 / thv[i] + 1 / thv[i - 1]) * dz;
    }
    const meanE = zg[i] > 0 ? cumE / Math.max(zg[i], 1e-9) : E[0];
    const ok = i === 0 || alpha * meanE >= 9.80665 * (thv[i] * inv - zg[i]);
    if ((ok ? spd[i] : -1) > best) { best = ok ? spd[i] : -1; k = i; }
    if (i > 0) turb = turb && alpha * E[i] >= 0.01;
    if (i === 0 || turb) upper = Math.max(upper, spd[i]);
  }
  return [spd[k], upper, zg[k]];
}
function gustFeatures(prof, pblPa, dcape, sbcape) {   // gustport.features: m/s, m AGL, J/kg, K; NaN where missing
  const g = gustGrid(prof), { zg, thv } = g, spd = zg.map((_, i) => Math.hypot(g.u[i], g.v[i])), top = zg[zg.length - 1];
  const f = { sfc: spd[0], dcape: gustNum(dcape) ? dcape : NaN, sbcape: gustNum(sbcape) ? sbcape : NaN };
  const zp = gustNum(pblPa) && pblPa > 0 ? interpHagl(prof, pblPa) : null;
  f.pbl_m = zp === null ? NaN : zp;
  const mw = zp !== null && zp >= 50 ? meanWindAgl(prof, 0, zp) : null;
  f.pbl_mean = mw ? Math.hypot(mw[0], mw[1]) : NaN;
  f.pbl_max = zp !== null && zp >= 50 ? Math.max(...spd.filter((_, i) => zg[i] <= zp)) : NaN;
  for (const h of [250, 500, 1000, 1500, 2000, 3000]) {
    f["w" + h] = top >= h ? npInterp(h, zg, spd) : NaN;
    f["dthv" + h] = top >= h ? npInterp(h, zg, thv) - thv[0] : NaN;
  }
  f.top_m = top;
  [f["bw_1_150_0.25"], f["bu_1_150_0.25"], f["bz_1_150_0.25"]] = gustBrasseur(g);
  return f;
}
function gustTrees(tr, x) {                 // one quantile model: the baseline plus every tree's leaf
  let s = tr.base;
  for (const r of tr.root) {
    let k = r;
    while (tr.f[k] >= 0) { const v = x[tr.f[k]]; k = (Number.isNaN(v) ? tr.m[k] : v <= tr.t[k]) ? tr.l[k] : tr.r[k]; }
    s += tr.t[k];
  }
  return s;
}
function gustEstimate(f, M = GUST_MODEL) {  // -> {p10, p50, p90, lo, hi} m/s; lo-hi the conformally widened 80 % range
  const x = M.features.map(k => f[k]), q = [M.p10, M.p50, M.p90].map(tr => gustTrees(tr, x));
  return { p10: q[0], p50: q[1], p90: q[2], lo: Math.max(0, Math.min(q[0] - M.widen, q[1])), hi: Math.max(q[2] + M.widen, q[1]) };
}
function gustShown() {                     // observed soundings at US stations, where the model was verified
  return !!(current && !current.model && MS.kind !== "drop" && current.gid && current.gid.startsWith("USM"));
}
function gustCell(prof, o) {
  if (!GUST_MODEL) {
    if (!gustModelAsked) {
      gustModelAsked = true;
      fetch("gust_model.json?v=" + GUST_V).then(r => r.json()).then(m => {
        GUST_MODEL = m;
        if (lastProf && lastRes) fillTables(lastProf, lastRes);
      }).catch(() => { gustModelAsked = false; });
    }
    return "…";
  }
  const e = gustEstimate(gustFeatures(prof, o[46], o[39], o[0])), n = v => Math.round(v * windK());
  if (!isFinite(e.p50)) return "—";
  const txt = `${n(e.p50)} ${windU()} (${n(e.lo)}–${n(e.hi)})`;
  const tipTxt = "likely highest gust in the 2 h after launch, and the range 4 in 5 gusts fell in on 2020–25 tests; " +
    "thunderstorm gusts are not captured";
  if (e.hi * KT < 39) return `<span title="${tipTxt}">${txt}</span>`;
  const a = 0.25 + 0.45 * Math.min(1, (e.hi * KT - 39) / 21);   // top of the range 39 kt -> 60 kt
  return `<span class="pctcell" style="background:rgba(224,70,55,${a.toFixed(2)})" title="${tipTxt}; ` +
    `gusts of ${METRIC ? "20 m/s" : "39 kt"} or more possible">${txt}</span>`;
}
function windAt(prof, hAgl) {             // interp u,v at height AGL
  const H = prof.H, sfc = H[0];
  for (let i = 1; i < H.length; i++) {
    if (H[i] - sfc >= hAgl) {
      if (prof.P[i] < prof.wTopP - 1) return null;   // past the last reported wind
      const f = (hAgl - (H[i - 1] - sfc)) / (H[i] - H[i - 1]);
      return [prof.U[i - 1] + f * (prof.U[i] - prof.U[i - 1]),
              prof.V[i - 1] + f * (prof.V[i] - prof.V[i - 1])];
    }
  }
  return null;   // above the top wind: no value, never the last one carried up
}
const dirOf = (u, v) => ((Math.atan2(-u, -v) * 180 / Math.PI) + 360) % 360;
// mean storm-relative wind (m/s) through an AGL layer, the cyclonic Bunkers mover as the motion
function meanSR(prof, o, z0, z1) {
  if (o[22] === MISSING || !isFinite(o[22])) return null;
  const mw = meanWindAgl(prof, z0, z1);
  return mw ? Math.hypot(mw[0] - o[22], mw[1] - o[23]) : null;
}
// BRN shear: 0.5 |V(0-6 km mean) - V(0-500 m mean)|^2  (m^2/s^2)
function brnShear(prof) {
  const a = meanWindAgl(prof, 0, 6000), b = meanWindAgl(prof, 0, 500);
  return a && b ? 0.5 * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) : null;
}

// ---------- skew-t drawing ----------
// Margins are lean on purpose: the pressure labels right-align against the
// axis and the barb/T-adv columns pack tight, so the profile gets the pixels.
// The full-res export (1150 px, fonts ×1.5) is the binding constraint on l —
// a right-aligned "1000" at 18 px must still start on-canvas.
const SK = { l: 46, r: 70, t: 48, b: 38, pBot: 105000, pTop: 10000, tL: -35, tR: 45 };

// Some feeds report geopotential height as a literal 0 where it's missing
// (Curacao's CSV does this above ~145 hPa), and SHARPlib REQUIRES monotonically
// increasing height — a zeroed level makes it build an inverted height layer and
// throw, which in WASM is an unrecoverable abort. Rebuild any bad height
// hypsometrically from pressure and temperature.
function sanitizeHeights(prof) {
  const Rd = 287.05, g = 9.80665;
  const P = prof.P, T = prof.T, H = prof.H;
  let fixed = 0;
  for (let i = 1; i < P.length; i++) {
    const bad = !isFinite(H[i]) || H[i] <= H[i - 1];
    if (!bad) continue;
    if (isFinite(T[i]) && isFinite(T[i - 1]) && P[i] > 0 && P[i - 1] > P[i]) {
      const tbar = 0.5 * (T[i] + T[i - 1]);
      H[i] = H[i - 1] + Rd * tbar / g * Math.log(P[i - 1] / P[i]);
    } else {
      H[i] = H[i - 1] + 1;                 // last resort: keep it strictly increasing
    }
    fixed++;
  }
  return fixed;
}

// A single missing dewpoint poisons any column integral — SPC files omit it on
// some stratospheric levels, which would make PWAT NaN for the whole sounding.
// Heights and winds are gap-filled the same way.
function fillDewpoints(prof) {
  const P = prof.P, T = prof.T, D = prof.D;
  const ok = [];
  for (let i = 0; i < P.length; i++) if (isFinite(D[i])) ok.push(i);
  if (!ok.length) {                                  // no moisture at all: assume dry
    for (let i = 0; i < P.length; i++) D[i] = T[i] - 30;
    prof.dewSynth = true;                            // flag so render() warns on-plot
    return 0;
  }
  let filled = 0;
  for (let i = 0; i < P.length; i++) {
    if (isFinite(D[i])) continue;
    let lo = null, hi = null;
    for (const j of ok) { if (j < i) lo = j; else { hi = j; break; } }
    if (lo !== null && hi !== null) {                // interpolate across the gap
      const f = Math.log(P[lo] / P[i]) / Math.log(P[lo] / P[hi]);
      D[i] = D[lo] + f * (D[hi] - D[lo]);
    } else {                                         // beyond the last observation
      // (usually the dry stratosphere): the last reported dewpoint depression, 10 K at
      // least, so a filled level can never read as cloud or add much water
      const ref = lo !== null ? lo : hi;
      D[i] = T[i] - Math.max(T[ref] - D[ref], 10);
    }
    if (D[i] > T[i]) D[i] = T[i];                    // never supersaturated
    filled++;
  }
  return filled;
}

// A canvas context that sets every font fs times larger (and, gently, the lines): the draw code sizes its type for a
// plot about 800 px wide.
function scaledType(ctx, fs) {
  return new Proxy(ctx, {
    get(tg, k) { const v = tg[k]; return typeof v === "function" ? v.bind(tg) : v; },
    set(tg, k, val) {
      if (k === "font" && typeof val === "string")
        val = val.replace(/(\d+(?:\.\d+)?)px/, (m, n) => (parseFloat(n) * fs).toFixed(1) + "px");
      else if (k === "lineWidth") val = val * Math.sqrt(fs);
      tg[k] = val; return true;
    },
  });
}
function fitCanvas(cv) {                    // backing store = panel size × dpr
  if (typeof EXPORT_PX !== "undefined" && EXPORT_PX && EXPORT_PX[cv.id]) {
    const { w, h, fs } = EXPORT_PX[cv.id];  // full-res export: fixed big canvas
    cv.width = w; cv.height = h;
    let ctx = cv.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    if (fs && fs !== 1) ctx = scaledType(ctx, fs);
    return { W: w, H: h, ctx };
  }
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let { w, h } = plotBox(cv);
  const ctx = cv.getContext("2d");
  if (w && h) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // drawn for a plot about this wide; a large screen's plot takes larger type
    const fs = Math.min(1.4, w / ({ skewt: 780, hodo: 520 }[cv.id] || Infinity));
    return { W: w, H: h, ctx: fs > 1.03 ? scaledType(ctx, fs) : ctx };
  }
  return { W: cv.width, H: cv.height, ctx };
}
// The CSS size a plot should draw at. Desktop: the skew-T fills its panel (the left grid column,
// full card height) at its design aspect; the hodograph fills the right column's width at its aspect, capped at
// ~half the card height so the key numbers and tables keep room. Mobile: the stacked CSS pins each canvas to
// width 100% at its aspect, so the box itself is right.
function plotBox(cv) {
  if (!cv || !cv.isConnected || !cv.parentElement) return { w: 0, h: 0 };
  const R = PLOT_ASPECT[cv.id], main = cv.closest(".main");
  if (R && main && !MOBILE_MQ.matches) {
    const panel = cv.parentElement, cs = getComputedStyle(panel);
    const padX = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight) + 2;
    const padY = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom) + 2;
    let aw = panel.clientWidth - padX, ah;
    if (cv.id === "hodo") {                 // beside the key-number chips: ~60 % of the column, at most half the card,
      const rc = cv.closest(".rcol");       // and never so tall that the tables lose their ~250 px
      // beside the chips when the column is wide enough for both, above them when it is not; the right column
      // scrolls, so on a short screen the hodograph keeps a usable size and the tables simply come further down
      const cw = rc ? rc.clientWidth - 4 : 400, narrow = cw < 480, top = cv.closest(".rtop");
      if (top) top.classList.toggle("narrow", narrow);
      aw = (narrow ? Math.min(cw, 460) : cw * 0.58) - padX;
      ah = Math.max(220, Math.min(main.clientHeight * 0.52, 560)) - padY;
    }
    else ah = main.clientHeight - padY;
    if (aw <= 0 || ah <= 0) return { w: 0, h: 0 };          // modal hidden: leave the size alone
    let w = aw, h = aw / R;
    if (h > ah) { h = ah; w = ah * R; }
    w = Math.floor(w); h = Math.floor(h);
    cv.style.width = w + "px"; cv.style.height = h + "px";
    return { w, h };
  }
  cv.style.width = ""; cv.style.height = "";
  let w = cv.clientWidth, h = cv.clientHeight;
  if (R && w && h) { if (w / h > R) w = h * R; else h = w / R; }   // never stretch a plot
  return { w: Math.floor(w), h: Math.floor(h) };
}
function drawSkewT(prof, res) {
  const cv = document.getElementById("skewt");
  const { W, H, ctx } = fitCanvas(cv);
  const o = res.o;
  const pw = W - SK.l - SK.r, ph = H - SK.t - SK.b;
  const yOf = p => SK.t + (1 - Math.log(SK.pBot / p) / Math.log(SK.pBot / SK.pTop)) * ph;
  // The 45° skew shifts a point right by (bottom − y) pixels, so a HOT surface
  // at a HIGH-ELEVATION station — whose surface already sits well up the diagram
  // — can land past the right edge and be clipped (a 1600 m station at 37 °C
  // overflows by several px). Widen the temperature axis until the whole
  // profile fits, rather than silently cropping the data.
  // The skew must scale with the plot's ASPECT, not 1 px right per 1 px up.
  // On the old 760×840 canvas those were nearly the same thing; on a tall
  // portrait phone canvas a pixel-for-pixel skew shifts the top of the plot
  // right by MORE than the plot's width — everything aloft displaced out of
  // frame ("cut off above 100 mb / shifted right"). skewR makes an isotherm
  // run corner-to-corner at any canvas shape.
  const skewR = pw / ph;
  let TR = SK.tR;
  for (let i = 0; i < prof.P.length; i++) {
    const tc = prof.T[i] - 273.15;
    if (!isFinite(tc) || !isFinite(prof.P[i])) continue;
    const skew = ((SK.t + ph) - yOf(prof.P[i])) * skewR;  // px the skew pushes it right
    if (skew >= pw - 10) continue;
    const need = SK.tL + (tc - SK.tL) / (1 - skew / pw);
    if (need > TR) TR = need;
  }
  TR = Math.min(75, Math.ceil((TR + 3) / 5) * 5);       // headroom, rounded, sane cap
  const xOf = (tC, y) => SK.l + ((tC - SK.tL) / (TR - SK.tL)) * pw + ((SK.t + ph) - y) * skewR;
  ctx.fillStyle = TH.bg; ctx.fillRect(0, 0, W, H);
  // on-canvas title: station + valid time
  // On a phone the canvas is half the desktop width: the title ran into the
  // watermark and off the edge. Compact mode truncates the title to the space
  // that exists and drops the watermark (it's in the page footer anyway).
  const compact = W < 560;
  ctx.fillStyle = TH.ink; ctx.font = compact ? "700 13px 'Source Sans 3', sans-serif" : "700 16px 'Source Sans 3', sans-serif";
  {
    const maxW = W - SK.l - (compact ? 10 : 200);
    let title = plotTitle;
    if (ctx.measureText(title).width > maxW) {
      // never sacrifice the date/time — ellipsize the STATION NAME instead
      const cut = title.lastIndexOf("·");
      if (cut > 0) {
        const suffix = title.slice(cut);              // "· 2026-07-11 06Z"
        let prefix = title.slice(0, cut);
        while (prefix.length > 3 &&
               ctx.measureText(prefix.trimEnd() + "… " + suffix).width > maxW)
          prefix = prefix.slice(0, -2);
        title = prefix.trimEnd() + "… " + suffix;
      } else {
        while (title.length > 4 && ctx.measureText(title).width > maxW)
          title = title.slice(0, -2);
        title = title.trimEnd() + "…";
      }
    }
    ctx.fillText(title, SK.l, 22);
  }
  if (plotCoords && !(compact && overlays(prof).length)) {       // a phone has room for one of the two
    ctx.fillStyle = TH.muted; ctx.font = compact ? "11px 'Source Sans 3', sans-serif" : "12px 'Source Sans 3', sans-serif";
    ctx.fillText(plotCoords, SK.l, 38);
  }
  // what it is compared with, right to left over the plot's corner
  ctx.font = compact ? "600 12px 'Source Sans 3', sans-serif" : "600 14px 'Source Sans 3', sans-serif";
  let vsX = SK.l + pw - 4;
  for (const [x, col] of overlays(prof)) {
    const txt = "vs " + x.title;
    vsX -= ctx.measureText(txt).width;
    ctx.fillStyle = col; ctx.fillText(txt, Math.max(4, vsX), 39);
    vsX -= 14;
  }
  if (!compact) {
    ctx.fillStyle = TH.muted; ctx.font = "12px 'Source Sans 3', sans-serif";
    ctx.fillText("SHARPlib · scorvec.com/skewt", W - 190, 22);
  }
  if (plotNote) {
    ctx.fillStyle = "#ffd60a"; ctx.font = "700 15px 'Source Sans 3', sans-serif";
    ctx.fillText(plotNote, SK.l + 8, SK.t + 18);
  }

  ctx.save();
  ctx.beginPath(); ctx.rect(SK.l, SK.t, pw, ph); ctx.clip();

  for (let T = -120; T <= 50; T += 10) {
    const hot = (T === 0 || T === -20);
    ctx.strokeStyle = hot ? TH.isotherm0 : TH.isotherm; ctx.lineWidth = hot ? 1.3 : 1;
    ctx.beginPath();
    ctx.moveTo(xOf(T, SK.t + ph), SK.t + ph); ctx.lineTo(xOf(T, SK.t), SK.t); ctx.stroke();
    if (hot) {
      ctx.fillStyle = TH.isotherm0; ctx.font = "600 12px 'Source Sans 3', sans-serif";
      ctx.fillText(T + "°", xOf(T, yOf(30000)) + 4, yOf(30000));
    }
  }
  const pGrid = [];
  for (let lp = Math.log(105000); lp >= Math.log(SK.pTop); lp -= 0.03) pGrid.push(Math.exp(lp));
  ctx.strokeStyle = TH.dryad; ctx.lineWidth = 1;
  for (let th = 230; th <= 440; th += 10) {
    ctx.beginPath();
    pGrid.forEach((p, i) => {
      const T = th * Math.pow(p / 100000, 0.2854) - 273.15;
      i ? ctx.lineTo(xOf(T, yOf(p)), yOf(p)) : ctx.moveTo(xOf(T, yOf(p)), yOf(p));
    });
    ctx.stroke();
  }
  ctx.strokeStyle = TH.moistad; ctx.lineWidth = 1;
  const pG32 = new Float32Array(pGrid);
  for (let Ts = -24; Ts <= 40; Ts += 8) {
    const tk = traceAdiabat(105000, Ts + 273.15, Ts + 273.15, pG32);
    ctx.beginPath();
    pGrid.forEach((p, i) => {
      i ? ctx.lineTo(xOf(tk[i] - 273.15, yOf(p)), yOf(p))
        : ctx.moveTo(xOf(tk[i] - 273.15, yOf(p)), yOf(p));
    });
    ctx.stroke();
  }
  ctx.strokeStyle = TH.mixr; ctx.setLineDash([2, 4]); ctx.lineWidth = 1;
  for (const w of [1, 2, 3, 5, 8, 12, 20]) {
    ctx.beginPath();
    let started = false;
    for (const p of pGrid) {
      if (p < 55000) break;
      const e = (w * (p / 100)) / (622 + w);
      const Td = (243.5 * Math.log(e / 6.112)) / (17.67 - Math.log(e / 6.112));
      started ? ctx.lineTo(xOf(Td, yOf(p)), yOf(p)) : ctx.moveTo(xOf(Td, yOf(p)), yOf(p));
      started = true;
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // parcel traces: MU white dashed (bold), SB orange dashed
  const drawTrace = (tr, style, lw, dash) => {
    ctx.strokeStyle = style; ctx.lineWidth = lw; ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < prof.P.length; i++) {
      if (!isFinite(tr[i]) || tr[i] < 100) continue;
      const x = xOf(tr[i] - 273.15, yOf(prof.P[i]));
      started ? ctx.lineTo(x, yOf(prof.P[i])) : ctx.moveTo(x, yOf(prof.P[i]));
      started = true;
    }
    ctx.stroke(); ctx.setLineDash([]);
  };
  drawTrace(res.ml, TH.parcelML, 1.2, [2, 3]);      // mixed-layer
  drawTrace(res.sb, TH.parcelSB, 1.4, [5, 4]);      // surface-based
  drawTrace(res.mu, TH.parcelMU, 1.8, [6, 4]);      // most-unstable (on top)

  // the soundings it is compared with, behind it
  for (const [x, col] of overlays(prof)) {
    const line = (arr, dash) => {
      ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.setLineDash(dash);
      ctx.beginPath(); let st = false;
      for (let i = 0; i < x.prof.P.length; i++) {
        if (!isFinite(arr[i]) || x.prof.P[i] < SK.pTop || x.prof.P[i] > SK.pBot) continue;
        const px = xOf(arr[i] - 273.15, yOf(x.prof.P[i]));
        st ? ctx.lineTo(px, yOf(x.prof.P[i])) : ctx.moveTo(px, yOf(x.prof.P[i])); st = true;
      }
      ctx.stroke(); ctx.setLineDash([]);
    };
    line(x.prof.T, []);
    line(x.prof.D, [3, 4]);
  }

  // environment: virtual temp (thin), dewpoint, temperature
  const vtC = prof.T.map((T, i) => {
    const TdC = prof.D[i] - 273.15;
    const e = 6.112 * Math.exp(17.67 * TdC / (TdC + 243.5));
    const r = 0.622 * e / (prof.P[i] / 100 - e);
    return (T * (1 + 0.61 * r)) - 273.15;
  });
  const drawProf = (valsC, color, lw, dash = []) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < prof.P.length; i++) {
      const x = xOf(valsC[i], yOf(prof.P[i]));
      i ? ctx.lineTo(x, yOf(prof.P[i])) : ctx.moveTo(x, yOf(prof.P[i]));
    }
    ctx.stroke(); ctx.setLineDash([]);
  };
  if (prof.T.some(v => isFinite(v))) {
    drawProf(vtC, TH.vtmp, 1.1, [2, 3]);
    // frost point: wherever Td is below freezing, deposition happens at ice
    // saturation — a hair warmer than the dewpoint. Drawn segmented (pen up
    // through any above-freezing layers), under the Td trace.
    ctx.strokeStyle = "#7dd8ff"; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
    ctx.beginPath();
    let fpen = false, fBase = null;
    for (let i = 0; i < prof.P.length; i++) {
      const dC = prof.D[i] - 273.15;
      if (!isFinite(dC) || dC > 0.2) { fpen = false; continue; }
      const fy = yOf(prof.P[i]), fx = xOf(frostPtC(dC), fy);
      fpen ? ctx.lineTo(fx, fy) : ctx.moveTo(fx, fy); fpen = true;
      if (!fBase) fBase = [fx, fy];
    }
    ctx.stroke(); ctx.setLineDash([]);
    if (fBase) {
      ctx.fillStyle = "#7dd8ff"; ctx.font = "600 10px 'Source Sans 3', sans-serif";
      ctx.fillText("Tf", fBase[0] + 5, fBase[1] - 3);
    }
    drawProf(prof.D.map(v => v - 273.15), TH.dwpt, 2.8);
    drawProf(prof.T.map(v => v - 273.15), TH.temp, 2.8);
  } else {
    ctx.fillStyle = TH.muted; ctx.font = "600 17px 'Source Sans 3', sans-serif"; ctx.textAlign = "center";
    ctx.fillText("pilot balloon — winds only (see hodograph →)", SK.l + pw / 2, SK.t + ph / 2);
    ctx.textAlign = "left";
  }

  // MU parcel levels, labeled with height AGL

  ctx.font = "700 12px 'Source Sans 3', sans-serif";
  ctx.textAlign = "right";
  const marks = [["LCL", o[12], TH.lcl], ["LFC", o[13], TH.lfc], ["EL", o[14], TH.el]];
  const usedY = [];                     // coincident levels (LCL=LFC) stagger down
  for (const [lab, pP, col] of marks) {
    if (pP === MISSING || !isFinite(pP)) continue;
    const y = yOf(pP), hm = interpHagl(prof, pP);
    ctx.strokeStyle = col; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(SK.l + pw - 26, y); ctx.lineTo(SK.l + pw - 4, y); ctx.stroke();
    let ly = y + 4;
    while (usedY.some(u => Math.abs(u - ly) < 13)) ly += 14;
    usedY.push(ly);
    ctx.fillStyle = col;
    // a dark halo: on a narrow diagram the label sits on the temperature and parcel traces
    const ltxt = `${lab} ${hm === null ? "" : Math.round(hm) + "m"}`;
    ctx.save(); ctx.lineWidth = 3.5; ctx.lineJoin = "round"; ctx.strokeStyle = TH.bg; ctx.strokeText(ltxt, SK.l + pw - 30, ly); ctx.restore();
    ctx.fillText(ltxt, SK.l + pw - 30, ly);
  }
  ctx.textAlign = "left";
  // tropopause (WMO lapse-rate definition): dashed line across the diagram
  const tpM = tropopause(prof);
  if (isFinite(tpM.wmoP) && tpM.wmoP < SK.pBot && tpM.wmoP > SK.pTop) {
    const yT = yOf(tpM.wmoP);
    ctx.strokeStyle = "rgba(191,90,242,0.5)"; ctx.lineWidth = 1.2; ctx.setLineDash([7, 5]);
    ctx.beginPath(); ctx.moveTo(SK.l + 2, yT); ctx.lineTo(SK.l + pw - 2, yT); ctx.stroke();
    ctx.setLineDash([]); ctx.lineWidth = 1;
    ctx.fillStyle = "rgba(214,150,255,0.95)"; ctx.font = "600 11px 'Source Sans 3', sans-serif";
    // the longest form that fits the diagram (on a phone the full line ran past the frame and was clipped)
    const tKm = (tpM.wmoZ / 1000).toFixed(1), tHpa = Math.round(tpM.wmoP / 100);
    const tTxt = [`TROP ${tKm} km${kftTxt(tpM.wmoZ)} · ${tHpa} hPa`, `TROP ${tKm} km · ${tHpa} hPa`, `TROP ${tKm} km`]
      .find(t => ctx.measureText(t).width <= pw - 56) || `TROP ${tKm} km`;
    ctx.fillText(tTxt, SK.l + 48, yT < SK.t + 20 ? yT + 14 : yT - 5);
    ctx.font = "700 12px 'Source Sans 3', sans-serif";
  }
  let eilLabY = null;                                // the EIL label's y: a km tick label there is skipped (they overlapped)
  if (o[28] !== MISSING && o[29] !== MISSING) {
    const y0 = yOf(o[28]), y1 = yOf(o[29]); eilLabY = (y0 + y1) / 2 + 4;
    ctx.strokeStyle = TH.eil; ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(SK.l + 14, y0); ctx.lineTo(SK.l + 5, y0);
    ctx.lineTo(SK.l + 5, y1); ctx.lineTo(SK.l + 14, y1); ctx.stroke();
    ctx.fillStyle = TH.eil; ctx.fillText("EIL", SK.l + 17, (y0 + y1) / 2 + 4);   // right of the bracket (a thin layer's ticks struck through it)
  }
  ctx.restore();

  // frame + axes
  ctx.strokeStyle = TH.grid; ctx.strokeRect(SK.l, SK.t, pw, ph);
  ctx.fillStyle = TH.muted; ctx.font = "12px 'Source Sans 3', sans-serif";
  for (const pp of (SK.pTop < 10000 ? [70, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
                                     : [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])) {
    if (pp * 100 < SK.pTop) continue;                // zoomed (low-level dropsonde): only isobars inside the frame
    const y = yOf(pp * 100);
    ctx.strokeStyle = TH.gridSub; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(SK.l, y); ctx.lineTo(SK.l + pw, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(pp, SK.l - 6, y + 4); ctx.textAlign = "left";
  }
  // height ticks (km AGL) on the left inside
  ctx.font = "600 12px 'Source Sans 3', sans-serif"; ctx.fillStyle = "#a8a8c2";
  for (const km of [1, 3, 6, 9, 12, 15]) {
    const hTarget = prof.H[0] + km * 1000;
    let pAt = null;
    for (let i = 1; i < prof.P.length; i++) {
      if (prof.H[i] >= hTarget) {
        const f = (hTarget - prof.H[i - 1]) / (prof.H[i] - prof.H[i - 1]);
        pAt = prof.P[i - 1] * Math.pow(prof.P[i] / prof.P[i - 1], f);
        break;
      }
    }
    if (pAt && pAt > SK.pTop) {
      const y = yOf(pAt);
      ctx.fillRect(SK.l, y - 0.5, 8, 1);
      if (eilLabY === null || Math.abs(y + 3.5 - eilLabY) > 13) ctx.fillText(km + "km", SK.l + 10, y + 3.5);
    }
  }
  ctx.font = "12px 'Source Sans 3', sans-serif"; ctx.fillStyle = TH.muted;
  for (let T = -30; T <= 40; T += 10)
    ctx.fillText(T, xOf(T, SK.t + ph) - 8, SK.t + ph + 16);
  ctx.fillText("°C", SK.l + pw / 2, H - 5);
  drawBarbs(ctx, prof, W - SK.r + 40, yOf);
  drawTempAdv(prof, ctx, W - SK.r + 4, yOf);

}

// Inferred temperature advection vs height (SPC-style): assume the wind is
// geostrophic, read the thermal wind from its turning with height —
// T_adv = -f/(Rd ln(pb/pt)) * (u_mean*dv - v_mean*du). Veering = warm (NH).
// Skipped within 10 deg of the equator where f is too small for geostrophy.
function drawTempAdv(prof, ctx, x0, yOf) {
  const lat = siteLat();
  if (!(Math.abs(lat) >= 10)) return;
  const f = 2 * 7.292e-5 * Math.sin(lat * Math.PI / 180), Rd = 287.05;
  const pSfc = prof.P[0], half = 12;   // 14 grazed the barbs in the packed margin
  ctx.font = "600 9px 'Source Sans 3', sans-serif"; ctx.textAlign = "center";
  ctx.fillStyle = TH.muted;
  ctx.fillText("T-adv", x0, SK.t - 6);
  for (let pb = Math.floor(pSfc / 2500) * 2500; pb - 7500 >= 25000; pb -= 7500) {
    const pt = pb - 7500;
    const ub = interpP(prof, "U", pb), vb = interpP(prof, "V", pb);
    const ut = interpP(prof, "U", pt), vt = interpP(prof, "V", pt);
    if (![ub, vb, ut, vt].every(isFinite)) continue;
    const ubar = (ub + ut) / 2, vbar = (vb + vt) / 2;
    const ta = -f / (Rd * Math.log(pb / pt)) *
               (ubar * (vt - vb) - vbar * (ut - ub)) * 3600;   // K/hr
    const wpx = Math.min(1, Math.abs(ta) / 2.5) * half;
    const y0 = yOf(pb), y1 = yOf(pt);
    if (wpx > 0.8) {
      ctx.fillStyle = ta > 0 ? "rgba(255,90,72,0.55)" : "rgba(100,170,255,0.55)";
      ctx.fillRect(x0 - wpx, y1 + 1, wpx * 2, y0 - y1 - 2);
    }
    if (Math.abs(ta) >= 0.5) {
      ctx.fillStyle = ta > 0 ? "#ff9f95" : "#9fc9ff";
      ctx.fillText(ta.toFixed(1), x0, (y0 + y1) / 2 + 3);
    }
  }
}

function drawBarbs(ctx, prof, x0, yOf) {
  let lastY = -1e9;
  const south = siteLat() < 0;
  for (let i = 0; i < prof.P.length; i++) {
    const y = yOf(prof.P[i]);
    const gap = typeof BARB_GAP !== "undefined" ? BARB_GAP : 22;
    if (Math.abs(y - lastY) < gap || prof.P[i] < SK.pTop || prof.P[i] < prof.wTopP - 1) continue;
    lastY = y;
    const u = prof.U[i], v = prof.V[i];
    const kt = Math.hypot(u, v) * KT;
    ctx.save();
    ctx.translate(x0, y); ctx.rotate(Math.atan2(-u, -v));
    if (south) ctx.scale(-1, 1);             // the feathers point to low pressure: the other side in the south
    ctx.strokeStyle = TH.barb; ctx.lineWidth = 1.1; ctx.fillStyle = TH.barb;
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(0, -26); ctx.stroke();
    let rem = Math.round(kt / 5) * 5, yb = -26;
    while (rem >= 50) { ctx.beginPath(); ctx.moveTo(0, yb); ctx.lineTo(9, yb + 3.5);
      ctx.lineTo(0, yb + 7); ctx.closePath(); ctx.fill(); yb += 8; rem -= 50; }
    while (rem >= 10) { ctx.beginPath(); ctx.moveTo(0, yb); ctx.lineTo(10, yb - 4);
      ctx.stroke(); yb += 5; rem -= 10; }
    if (rem >= 5) { ctx.beginPath(); ctx.moveTo(0, yb); ctx.lineTo(5, yb - 2); ctx.stroke(); }
    ctx.restore();
  }
}

// ---------- hodograph ----------
const HODO_SEGS = [[0, 1000, "#ff453a"], [1000, 3000, "#ff9f0a"], [3000, 6000, "#30d158"], [6000, 9000, "#ffd60a"],
                   [9000, 12000, "#bf5af2"]];   // m above ground, colour: the hodograph's and an aircraft's flight path
function drawHodo(prof, res) {
  const cv = document.getElementById("hodo");
  const { W, H, ctx } = fitCanvas(cv);
  ctx.fillStyle = TH.bg; ctx.fillRect(0, 0, W, H);
  const o = res.o;
  const agl = prof.H.map(h => h - prof.H[0]);
  let n = agl.findIndex(h => h > 12000); if (n < 0) n = prof.P.length;

  // knots or m/s; data-driven viewport including origin and Bunkers vectors
  const K = windK(), ring = METRIC ? 5 : 10;
  const us = [], vs = [0];
  for (let i = 0; i < n; i++) { us.push(prof.U[i] * K); vs.push(prof.V[i] * K); }
  us.push(0);
  for (const [{ prof: q }] of overlays(prof))
    for (let i = 0; i < q.P.length && q.H[i] - q.H[0] <= 12000; i++) { us.push(q.U[i] * K); vs.push(q.V[i] * K); }
  if (o[22] !== MISSING) { us.push(o[22] * K, o[24] * K); vs.push(o[23] * K, o[25] * K); }
  const uMin = Math.min(...us), uMax = Math.max(...us);
  const vMin = Math.min(...vs), vMax = Math.max(...vs);
  const span = Math.max(uMax - uMin, vMax - vMin, 3 * ring) * 1.25;
  // the legend rows at the top and the critical-angle line at the bottom get their own bands (so the trace and the
  // storm-motion labels never run under the legend text in the narrow panels)
  const segs = HODO_SEGS;
  ctx.font = "600 15px 'Source Sans 3', sans-serif";
  let legRows = 1;
  { let lx = 12 + ctx.measureText("km AGL:").width + 10;
    for (const [b2, t2] of segs) { const wItem = 20 + ctx.measureText(`${b2 / 1000}–${t2 / 1000}`).width;
      if (lx + wItem > W - 8 && lx > 12) { lx = 12; legRows++; } lx += wItem + 14; } }
  const topBand = 22 + (legRows - 1) * 20 + 12, botBand = 22;   // the two small note lines under the key are haloed instead
  const scale = Math.min(W - 30, H - topBand - botBand - 6) / span;
  const cx = W / 2 - ((uMin + uMax) / 2) * scale;
  const cy = topBand + (H - topBand - botBand) / 2 + ((vMin + vMax) / 2) * scale;
  const X = u => cx + u * scale, Y = v => cy - v * scale;

  // rings + crosshair
  ctx.strokeStyle = "#2c2c48"; ctx.fillStyle = "#9d9dbb"; ctx.font = "14px 'Source Sans 3', sans-serif";
  const rMax = Math.ceil((span * 0.75) / ring) * ring + 2 * ring;
  for (let r = ring; r <= rMax; r += ring) {
    ctx.beginPath(); ctx.arc(X(0), Y(0), r * scale, 0, 7); ctx.stroke();
    if (ring * scale >= 26 || r % (2 * ring) === 0) ctx.fillText(r, X(r) - 7, Y(0) + 14);   // every other ring when they crowd
  }
  ctx.strokeStyle = "#34345a"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(W, Y(0)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(X(0), 0); ctx.lineTo(X(0), H); ctx.stroke();

  // trace segments by height (segs, above)
  // resample on regular height steps (interpolating across level voids) so the
  // trace is continuous regardless of native level spacing
  const topAgl = Math.min(12000, agl[n - 1] ?? 12000);
  const pts = [];
  for (let h = 0; h <= topAgl; h += 125) {
    const w = windAt(prof, h);
    if (!w) break;
    pts.push([h, X(w[0] * K), Y(w[1] * K)]);
  }
  // Effective inflow layer — the air the storm can actually ingest, and thus the
  // stretch of curve that generates the effective SRH. A wide translucent
  // underlay: emphasis on what's already drawn, not another label.
  const eilBot = o[28] !== MISSING ? interpHagl(prof, o[28]) : null;
  const eilTop = o[29] !== MISSING ? interpHagl(prof, o[29]) : null;
  if (eilBot !== null && eilTop !== null && eilTop > eilBot) {
    ctx.strokeStyle = "rgba(100,210,255,0.5)"; ctx.lineWidth = 12;
    ctx.lineCap = "round"; ctx.beginPath();
    let est = false;
    for (const [h, x, y] of pts) {
      if (h < eilBot || h > eilTop) continue;
      est ? ctx.lineTo(x, y) : ctx.moveTo(x, y); est = true;
    }
    ctx.stroke(); ctx.lineCap = "butt";
  }
  for (const [b, tt, col] of segs) {
    if (b > topAgl) break;
    ctx.strokeStyle = col; ctx.lineWidth = 3.4;
    ctx.beginPath();
    let started = false;
    for (const [h, x, y] of pts) {
      if (h < b || h > tt) { if (h > tt) break; continue; }
      started ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      started = true;
    }
    ctx.stroke();
  }

  // the soundings it is compared with: thin dashed traces under the live markers
  for (const [{ prof: q }, col] of overlays(prof)) {
    const topP = Math.min(12000, (q.H[q.H.length - 1] || 0) - q.H[0]);
    ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.setLineDash([4, 4]);
    ctx.beginPath(); let st = false;
    for (let h = 0; h <= topP; h += 250) {
      const w = windAt(q, h);
      if (!w) continue;
      const x = X(w[0] * K), y = Y(w[1] * K);
      st ? ctx.lineTo(x, y) : ctx.moveTo(x, y); st = true;
    }
    ctx.stroke(); ctx.setLineDash([]);
  }

  // text with a background-coloured halo, so labels stay legible where they cross the trace or the rings
  const halo = (txt, x, y) => {
    ctx.save(); ctx.lineWidth = 4; ctx.lineJoin = "round"; ctx.strokeStyle = TH.bg; ctx.strokeText(txt, x, y); ctx.restore();
    ctx.fillText(txt, x, y);
  };
  // storm motion + mean wind markers, SHARPpy-style dir/spd labels
  const markUsed = [];                  // placed label boxes; nudge collisions down
  const mark = (uMs, vMs, lab, col, hollow) => {
    if (uMs === MISSING || !isFinite(uMs)) return;
    const u = uMs * K, v = vMs * K;
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(X(u), Y(v), 6, 0, 7);
    hollow ? ctx.stroke() : ctx.fill();
    ctx.font = "700 15px 'Source Sans 3', sans-serif";
    const txt = `${Math.round(dirOf(uMs, vMs))}/${Math.round(Math.hypot(u, v))} ${lab}`;
    const tw = ctx.measureText(txt).width;
    let tx = X(u) + 9, ty = Y(v) + 4.5;
    if (tx + tw > W - 4) tx = X(u) - 9 - tw;          // near the right edge: label on the left of the marker (was cut off)
    while (markUsed.some(([ux, uy, mw]) => Math.abs(uy - ty) < 17 && tx < ux + mw && ux < tx + tw))
      ty += 18;
    markUsed.push([tx, ty, tw]);
    halo(txt, tx, ty);
  };
  const [cycl, anti] = siteLat() < 0 ? ["LM", "RM"] : ["RM", "LM"];
  mark(o[22], o[23], cycl, "#ff453a", false);
  mark(o[24], o[25], anti, "#64d2ff", true);
  // 0-6 km mean wind
  const mw6 = meanWindAgl(prof, 0, 6000);
  if (mw6) mark(mw6[0], mw6[1], "MW", "#a8a8c2", true);


  // Effective-layer Bunkers — only when it differs from the fixed-layer vector.
  if (o[47] !== MISSING && o[22] !== MISSING &&
      Math.hypot(o[47] - o[22], o[48] - o[23]) * KT > 3)
    mark(o[47], o[48], cycl + " eff", "#ff8a7a", true);

  // critical angle: sfc SR inflow vs 0-500 m shear vector (the cyclonic mover)
  if (o[22] !== MISSING && windAt(prof, 500)) {
    const [u5, v5] = windAt(prof, 500);
    const shU = u5 - prof.U[0], shV = v5 - prof.V[0];
    const srU = o[22] - prof.U[0], srV = o[23] - prof.V[0];
    const dot = shU * srU + shV * srV;
    const mag = Math.hypot(shU, shV) * Math.hypot(srU, srV);
    if (mag > 0.1) {
      const ang = Math.acos(Math.max(-1, Math.min(1, dot / mag))) * 180 / Math.PI;
      ctx.fillStyle = "#ffd60a"; ctx.font = "700 16px 'Source Sans 3', sans-serif";
      halo(`Critical angle = ${ang.toFixed(0)}°`, 12, H - 12);
    }
  }
  // height-band legend (labeled colors); wraps onto a second row in a narrow panel instead of running off the edge
  ctx.font = "600 15px 'Source Sans 3', sans-serif";
  let lx = 12, ly = 22;
  ctx.fillStyle = "#9d9dbb"; halo("km AGL:", lx, ly);
  lx += ctx.measureText("km AGL:").width + 10;
  for (const [b2, t2, col] of segs) {
    const lab2 = `${b2 / 1000}–${t2 / 1000}`, wItem = 20 + ctx.measureText(lab2).width;
    if (lx + wItem > W - 8 && lx > 12) { lx = 12; ly += 20; }
    ctx.fillStyle = col;
    ctx.fillRect(lx, ly - 9, 16, 5);
    halo(lab2, lx + 20, ly);
    lx += wItem + 14;
  }
  ctx.fillStyle = "#9d9dbb"; ctx.font = "13px 'Source Sans 3', sans-serif";
  halo(METRIC ? "rings: m/s" : "rings: knots", 12, ly + 18);
  ctx.fillStyle = "rgba(100,210,255,0.85)"; ctx.font = "600 13px 'Source Sans 3', sans-serif";
  if (current && current.air && !airFull(prof)) return;    // no inflow layer is worked out for it
  const eilLab = ["▬ effective inflow layer (air the storm ingests)", "▬ effective inflow layer", "▬ eff. inflow layer"]
    .find(t => ctx.measureText(t).width <= W - 20) || "▬ eff. inflow layer";
  halo(eilLab, 12, ly + 38);
}

// ---------- tables ----------
const fmt = (v, d = 0, unit = "") =>
  (v === MISSING || v === undefined || !isFinite(v)) ? "—" : v.toFixed(d) + unit;

function fillTables(prof, res) {
  const o = res.o;
  lastProf = prof; lastRes = res;
  if (current && current.air && !airFull(prof)) { airTables(prof, res); return; }
  const hAt = pP => {
    const h = interpHagl(prof, pP);
    return h === null ? "—" : Math.round(h) + "m";
  };
  const rows = [["PCL", "CAPE", "ECAPE", "CINH", "LCL", "LI", "LFC", "EL"]];
  const ecapeIx = { SFC: 44, ML: 45, MU: 42 };
  const defs = [["SFC", 0, 36], ["ML", 5, 37], ["MU", 10, 38]];
  for (const [nm, i0, li] of defs) {
    const ec = o[ecapeIx[nm]];
    const ecTxt = ec === MISSING ? "—" : fmt(ec);
    rows.push([nm, fmt(o[i0]),
               nm === "MU" ? climoCell("ecape", ec === MISSING ? NaN : ec, ecTxt) : ecTxt,
               fmt(o[i0 + 1]), hAt(o[i0 + 2]), fmt(o[li], 1), hAt(o[i0 + 3]), hAt(o[i0 + 4])]);
  }
  document.getElementById("pcl-table").innerHTML = rows.map((r, i) =>
    `<tr>${r.map(c => i === 0 ? `<th>${c}</th>` : `<td>${c}</td>`).join("")}</tr>`).join("");

  const ktf = (u, v) => (u === MISSING) ? "—" : windTxt(Math.hypot(u, v));
  const vecf = (u, v) => (u === MISSING) ? "—" :
    `${Math.round(dirOf(u, v))}/${windTxt(Math.hypot(u, v))}`;
  const south = siteLat() < 0, cyc = south ? -1 : 1;   // cyc * SRH: positive for the cyclonic storm in both hemispheres
  const ehi = (cape, srh) => (isFinite(cape) && cape > 0 && srh !== MISSING)
    ? (cape * cyc * srh / 160000).toFixed(1) : "—";
  const mover = south ? "Bunkers left mover, the cyclonic storm south of the equator: negative helicity favours it" : "Bunkers right mover";
  const effIL = (o[28] === MISSING || o[29] === MISSING) ? "—"
    : `${(o[28] / 100).toFixed(0)}–${(o[29] / 100).toFixed(0)} hPa`;
  const pair = (a, b) => `${a} <span class="pctlab">/</span> ${b}`;
  const tip = (txt, t) => `<span title="${t}">${txt}</span>`;

  // ---- further rows: SRH 0-500 m, convective T/CCL, cap, DCAPE gust,
  //      hail growth zone, inversion, sounding top ----
  // SRH 0-500 m, the cyclonic mover — same integration jsKinematics uses
  const srh500 = (() => {
    if (o[22] === MISSING || !isFinite(o[22])) return NaN;
    let sum = 0, prev = null;
    for (let h = 0; h <= 500; h += 50) {
      const uv = windAt(prof, h);
      if (!uv || !isFinite(uv[0]) || !isFinite(uv[1])) continue;
      if (prev) sum += (uv[0] - o[22]) * (prev[1] - o[23]) - (prev[0] - o[22]) * (uv[1] - o[23]);
      prev = uv;
    }
    return prev ? sum : NaN;
  })();
  // Convective temperature and CCL from the mixed-layer (lowest 100 hPa) mixing
  // ratio: the CCL is where that moisture saturates against the environment,
  // Tc is the CCL temperature brought dry-adiabatically back to the surface.
  const mixr = (Tdk, Pa) => { const e = 611.2 * Math.exp(17.67 * (Tdk - 273.15) / (Tdk - 29.65)); return 0.622 * e / (Pa - e); };
  const tdOfW = (w, Pa) => { const l = Math.log(w * Pa / (0.622 + w) / 611.2); return 243.5 * l / (17.67 - l) + 273.15; };
  const convT = (() => {
    const P = prof.P, T = prof.T, D = prof.D;
    let sw = 0, n = 0;                                 // each layer by its mass
    for (let i = 1; i < P.length && P[0] - P[i] <= 10000; i++) if (isFinite(D[i]) && isFinite(D[i - 1])) {
      const dp = P[i - 1] - P[i]; sw += 0.5 * (mixr(D[i], P[i]) + mixr(D[i - 1], P[i - 1])) * dp; n += dp;
    }
    if (!isFinite(T[0]) || !isFinite(D[0])) return null;
    const w = n ? sw / n : mixr(D[0], P[0]);
    if (tdOfW(w, P[0]) >= T[0]) return { pC: P[0], zC: 0, tConv: T[0] - 273.15 };   // saturated at the ground
    for (let i = 1; i < P.length && P[i] > 30000; i++) {
      if (!isFinite(T[i]) || !isFinite(T[i - 1])) continue;
      const d0 = tdOfW(w, P[i - 1]) - T[i - 1], d1 = tdOfW(w, P[i]) - T[i];
      if (d1 >= 0) {
        const f = d0 < 0 ? d0 / (d0 - d1) : 1;
        const pC = P[i - 1] + f * (P[i] - P[i - 1]), tC = T[i - 1] + f * (T[i] - T[i - 1]);
        return { pC, zC: interpHagl(prof, pC), tConv: tC * Math.pow(P[0] / pC, 0.2854) - 273.15 };
      }
    }
    return null;
  })();
  // Cap: the largest warm excess of the environment over the mixed-layer parcel
  // between its LCL and LFC, both as virtual temperatures (the parcel trace is one, on the profile's own levels)
  const cap = (() => {
    const tr = res.ml, pL = o[7], pF = o[8];
    if (!tr || !tr.length || pL === MISSING || !isFinite(pL)) return null;
    if (pF === MISSING || !isFinite(pF)) return { noLFC: true };
    let mx = 0;
    for (let i = 0; i < prof.P.length; i++) {
      if (prof.P[i] > pL || prof.P[i] < pF) continue;
      if (!(tr[i] > 150 && tr[i] < 350) || !isFinite(prof.T[i]) || !isFinite(prof.D[i])) continue;
      mx = Math.max(mx, prof.T[i] * (1 + 0.61 * mixr(prof.D[i], prof.P[i])) - tr[i]);
    }
    const zL = interpHagl(prof, pL), zF = interpHagl(prof, pF);
    return { mx, depth: (zL !== null && zF !== null) ? zF - zL : NaN };
  })();
  // Hail growth zone: the -10 to -30 °C layer (first crossings from the ground up)
  const pAtT = tc => {
    const P = prof.P, T = prof.T;
    for (let i = 1; i < P.length; i++) {
      if (!isFinite(T[i]) || !isFinite(T[i - 1])) continue;
      const a = T[i - 1] - 273.15, b = T[i] - 273.15;
      if (a !== b && (a - tc) * (b - tc) <= 0) return P[i - 1] * Math.pow(P[i] / P[i - 1], (a - tc) / (a - b));
    }
    return NaN;
  };
  const hgz = (() => {
    const pb = pAtT(-10), pt = pAtT(-30);
    if (!isFinite(pb) || !isFinite(pt) || pt >= pb) return null;
    const zb = interpHagl(prof, pb), zt = interpHagl(prof, pt);
    if (zb === null || zt === null) return null;
    return { zb, zt, rh: layerRH(prof, pb, pt) };
  })();
  // Strongest temperature inversion in the lowest 3 km (contiguous warming layers)
  const inv = (() => {
    const P = prof.P, T = prof.T, H = prof.H, z0 = H[0];
    let best = null, cur = null;
    for (let i = 1; i < P.length; i++) {
      const z = H[i] - z0;
      if (z > 3000) break;
      if (!isFinite(T[i]) || !isFinite(T[i - 1])) { cur = null; continue; }
      if (T[i] > T[i - 1]) {
        if (!cur) cur = { zb: H[i - 1] - z0, tb: T[i - 1], zt: z, tt: T[i] };
        else { cur.zt = z; cur.tt = T[i]; }
        if (!best || cur.tt - cur.tb > best.tt - best.tb) best = { ...cur };
      } else cur = null;
    }
    return best;
  })();
  const kinem = [
    ["Shear 0–1 / 0–6 km", pair(ktf(o[20], o[21]), ktf(o[18], o[19]))],
    ["SRH 0–1 / 0–3 km", pair(fmt(o[26]), fmt(o[27])) + " m²/s²"],
    ["SRH 0–500 m", isFinite(srh500)
      ? tip(srh500.toFixed(0) + " m²/s²", `storm-relative helicity in the lowest 500 m (${mover}) — ` +
            "the layer that best separated significantly tornadic from non-tornadic severe supercells (Coffer et al. 2019)") : "—"],
    ["Eff. SRH / shear", pair(fmt(o[30]) + " m²/s²",
      o[31] === MISSING ? "—" : windTxt(o[31]))],
    ["Eff. inflow", effIL],
    ["SR wind 4–6 / 9–11 km", (() => {
      const a = meanSR(prof, o, 4000, 6000), b = meanSR(prof, o, 9000, 11000);
      return (a === null && b === null) ? "—"
        : `${a === null ? "—" : Math.round(a * windK())} / ${b === null ? "—" : windTxt(b)}`;
    })()],
    // Gust estimate (methodology.html#gust): the likely highest gust in the 2 h after launch and the range 4 in 5
    // gusts fell in on the 2020-25 test years; the top of the range at 39 kt or more is highlighted (it caught 44 % of
    // such gusts, half its flags false, against 18 % for the old PBL mean wind row). US stations only: verified there.
    ...(gustShown() ? [["Gust estimate", gustCell(prof, o)]] : []),
    [`Bunkers ${south ? "LM / RM" : "RM / LM"}`, pair(vecf(o[22], o[23]), vecf(o[24], o[25]))],
    ["Corfidi up / down", pair(vecf(o[49], o[50]), vecf(o[51], o[52]))],
  ];
  const wmaxE = o[42] > 0 ? Math.sqrt(2 * o[42]) : NaN;   // ECAPE-limited updraft (Peters 2023)
  const wmaxC = o[10] > 0 ? Math.sqrt(2 * o[10]) : NaN;   // undilute CAPE updraft
  // meaningless (and explosive) when there's essentially no CAPE to dilute
  const entEff = (o[42] > 0 && o[10] >= 25) ? (100 * o[42] / o[10]) : NaN;
  const composites = [
    ["EHI 0–1 / 0–3 km", pair(ehi(o[0], o[26]), ehi(o[0], o[27]))],
    ["SCP / STP (eff.)", pair(fmt(o[32], 1), fmt(o[33], 1))],
    ["SHIP", climoCell("ship", o[43], fmt(o[43], 1))],
    ["Max updraft E / C", pair(isFinite(wmaxE) ? wmaxE.toFixed(0) : "—",
      isFinite(wmaxC) ? wmaxC.toFixed(0) + " m/s" : "—")],
    // NOT an "efficiency": SHARPlib returns E_tilde × CAPE, and E_tilde carries a
    // storm-relative kinetic-energy term, so strong SR inflow can push this >100%.
    ["BRN / BRN shear", (() => {
      const bs = brnShear(prof);
      if (bs === null) return "—";
      const cape = o[5] !== MISSING && isFinite(o[5]) ? o[5] : NaN;   // the mixed-layer parcel's, as SPC has it
      return `${isFinite(cape) && bs > 5 ? Math.round(cape / bs) : "—"} / ${Math.round(bs)} m²/s²`;
    })()],
    ["ECAPE / CAPE", isFinite(entEff) ? entEff.toFixed(0) + " %" : "—"],
  ];
  const thermo = [
    ["DCAPE", fmt(o[39]) + " J/kg" + (o[39] !== MISSING && o[39] > 0
      ? " · " + tip(`≤${windTxt(Math.sqrt(2 * o[39]))}`,
                    "√(2·DCAPE): the theoretical downdraft speed, an upper bound on the surface gust — real gusts run about half to two-thirds of it")
      : "")],
    ["0–3 km CAPE", fmt(o[40]) + " J/kg"], ["NCAPE", fmt(o[41], 2)],
    ["PWAT", climoCell("pwat", o[15], (o[15] === MISSING || !isFinite(o[15])) ? "—"
      : `${o[15].toFixed(1)} mm${METRIC ? "" : ` · ${(o[15] / 25.4).toFixed(2)}"`}`)],
    ["Lapse 0–3 / 3–6 km", pair(fmt(o[16], 1), fmt(o[17], 1) + " K/km")],
    ["RH column / mid-lvl", (() => {
      const c = columnRH(prof), r = layerRH(prof, 70000, 50000);
      return pair(isFinite(c) ? c.toFixed(0) : "—",
                  isFinite(r) ? r.toFixed(0) + " %" : "—");
    })()],
    ["PBL top (mixing depth)", (() => {
      const pp = o[46];
      if (pp === MISSING || !isFinite(pp)) return "—";
      const zz = interpHagl(prof, pp);
      return (zz === null ? "—" : Math.round(zz) + " m AGL") + ` · ${(pp / 100).toFixed(0)} hPa`;
    })()],
    ["Conv. temp · CCL", convT && isFinite(convT.tConv)
      ? tip(`${convT.tConv.toFixed(0)} °C (sfc ${(prof.T[0] - 273.15).toFixed(0)}) · CCL ${convT.zC === null ? "—" : Math.round(convT.zC) + " m"}`,
            "surface temperature at which heating alone lifts the mixed-layer moisture to its convective condensation level; " +
            "the closer the forecast high gets to it, the more likely surface-based storms fire without a trigger") : "—"],
    ["Cap (ML)", !cap ? "—" : cap.noLFC ? tip("no LFC", "the mixed-layer parcel never becomes buoyant — capped, or no instability at all")
      : tip(`${cap.mx.toFixed(1)} °C · LCL→LFC ${isFinite(cap.depth) ? Math.round(cap.depth) + " m" : "—"}`,
            "largest warm excess of the environment over the mixed-layer parcel between its LCL and LFC — what heating or lift must " +
            "overcome; ≳2 °C usually holds without forcing")],
    ["Hail growth zone", hgz
      ? tip(`${(hgz.zb / 1000).toFixed(1)}–${(hgz.zt / 1000).toFixed(1)} km · ${Math.round(hgz.zt - hgz.zb)} m` +
            (isFinite(hgz.rh) ? ` · RH ${hgz.rh.toFixed(0)}%` : ""),
            "the −10 to −30 °C layer where hail embryos grow: deep and moist favors large hail; " +
            "pair with SHIP, the wet-bulb zero and the updraft speed above") : "—"],
  ];

  // --- level values & classic thermodynamic indices (from the profile) ---
  const C = k => { const v = interpP(prof, "T", k * 100); return isFinite(v) ? v - 273.15 : NaN; };
  const Cd = k => { const v = interpP(prof, "D", k * 100); return isFinite(v) ? v - 273.15 : NaN; };
  const t850 = C(850), t700 = C(700), t500 = C(500);
  const d850 = Cd(850), d700 = Cd(700);
  const h500 = interpP(prof, "H", 50000);          // MSL geopotential height (m)
  const h1000 = h1000Msl(prof);
  const Cw = k => {
    const u = interpP(prof, "U", k * 100), v = interpP(prof, "V", k * 100);
    return (isFinite(u) && isFinite(v)) ? Math.hypot(u, v) : NaN; };
  const s850 = Cw(850), s250 = Cw(250);
  // (K-index and Total Totals are not shown; the climatology JSON still carries them)
  const fzl = freezingLvlAgl(prof);
  const g = (v, u, dp = 1) => isFinite(v) ? v.toFixed(dp) + u : "—";
  const levels = [
    ["850 hPa T / Td", climoCell("850t", t850, g(t850, "°", 0)) + " / " +
      climoCell("850td", d850, g(d850, " °C", 0))],
    ["700 hPa T / Td", climoCell("700t", t700, g(t700, "°", 0)) + " / " +
      climoCell("700td", d700, g(d700, " °C", 0))],
    ["500 hPa T", climoCell("500t", t500, g(t500, " °C", 0))],
    ["500 hPa height", climoCell("h500", h500, isFinite(h500) ? Math.round(h500) + " m" : "—")],
    ["1000–500 thick.", climoCell("thick", (isFinite(h500) && isFinite(h1000)) ? h500 - h1000 : NaN, (isFinite(h500) && isFinite(h1000)) ? Math.round(h500 - h1000) + " m" : "—")],
    ["850 / 250 wind", climoCell("850spd", s850, isFinite(s850) ? windTxt(s850) : "—") + " / " +
      climoCell("250spd", s250, isFinite(s250) ? windTxt(s250) : "—")],
    ["Freezing level", climoCell("fzl", fzl, isFinite(fzl) ? Math.round(fzl) + " m AGL" : "—")],
    ["Wet-bulb 0 °C", (() => { const w = wbzAgl(prof); return climoCell("wbz", w, isFinite(w) ? Math.round(w) + " m AGL" : "—"); })()],
    ["Tropopause (WMO)", (() => { const tp = tropopause(prof);
      if (!isFinite(tp.wmoZ)) return "—";
      return tip(`${(tp.wmoZ / 1000).toFixed(1)} km${kftTxt(tp.wmoZ)} · ${Math.round(tp.wmoP / 100)} hPa`, "above sea level");
    })()],
    ["Inversion (<3 km)", inv
      ? tip(`${inv.zb < 30 ? "sfc" : "base " + Math.round(inv.zb) + " m"} · ${Math.round(inv.zt - inv.zb)} m deep · +${(inv.tt - inv.tb).toFixed(1)} °C`,
            "strongest temperature inversion in the lowest 3 km: base height AGL, depth, and the warming across it — " +
            "fog, smoke and cold-pool lid") : "none"],
    ["Sounding top", (() => {
      const P = prof.P, H = prof.H;
      const pt = P[P.length - 1], zt = H[H.length - 1] - H[0];
      return (isFinite(pt) && isFinite(zt))
        ? tip(`${(pt / 100).toFixed(pt < 10000 ? 1 : 0)} hPa · ${(zt / 1000).toFixed(1)} km AGL · ${P.length} levels`,
              "how far the balloon got: a record ring on a flight that burst low deserves more skepticism") : "—";
    })()],
  ];

  climoNow = { pwat: o[15], "850t": t850, "700t": t700, "500t": t500,
    "850td": d850, "700td": d700,
    h500: h500, thick: (isFinite(h500) && isFinite(h1000)) ? h500 - h1000 : NaN,
    fzl: fzl,
    ecape: o[42] === MISSING ? NaN : o[42], ship: o[43] === MISSING ? NaN : o[43],
    "850spd": s850, "250spd": s250,
    wbz: wbzAgl(prof) };
  document.getElementById("climo-btn").style.display = climo ? "" : "none";
  document.getElementById("rec-btn").style.display = climo ? "" : "none";

  const winter = [
    ["Precip type (Bourgouin)", (() => {
      // Always answer. This says what WOULD fall if it were precipitating, and
      // that's a year-round question — a warm column reads "Rain", not blank.
      const pt = precipType(prof);
      if (!isFinite(pt.PA)) return "—";
      const detail = pt.PA > 0
        ? `melt ${pt.PA.toFixed(0)}${pt.NA > 0 ? " / refreeze " + pt.NA.toFixed(0) : ""} J/kg`
        : "no melting layer";
      return `<b>${pt.type}</b> <span class="pctlab">${detail}</span>`;
    })()],
    ["Dendritic zone", (() => {
      const b = o[53], tp = o[54];
      if (b === MISSING || tp === MISSING || !isFinite(b) || !isFinite(tp)) return "—";
      const zb = interpHagl(prof, b), zt = interpHagl(prof, tp);
      const depth = (zb !== null && zt !== null) ? Math.round(zt - zb) : null;
      const rh = layerRH(prof, b, tp);
      return `${(b / 100).toFixed(0)}–${(tp / 100).toFixed(0)} hPa` +
        (depth !== null ? ` · ${depth} m` : "") +
        (isFinite(rh) ? ` · RH ${rh.toFixed(0)}%` : "");
    })()],
  ];

  // --- tropical: is the column primed for deep, efficient, warm-rain convection ---
  const the0 = thetaEK(prof.P[0], prof.T[0], prof.D[0]);
  let theMin = Infinity, theMinP = NaN;
  for (let i = 0; i < prof.P.length; i++) {
    const p = prof.P[i];
    if (p > 85000 || p < 40000) continue;
    const te = thetaEK(p, prof.T[i], prof.D[i]);
    if (isFinite(te) && te < theMin) { theMin = te; theMinP = p; }
  }
  if (!isFinite(theMin) || theMin === Infinity) { theMin = NaN; }
  const dThe = the0 - theMin;
  const lclZ = interpHagl(prof, o[2]);              // SB parcel LCL
  const wcd = (isFinite(fzl) && lclZ !== null) ? Math.max(0, fzl - lclZ) : NaN;
  const du = interpP(prof, "U", 20000) - interpP(prof, "U", 85000);
  const dv = interpP(prof, "V", 20000) - interpP(prof, "V", 85000);
  const deepShr = (isFinite(du) && isFinite(dv)) ? Math.hypot(du, dv) : NaN;
  const tt = (txt, tip) => `<span title="${tip}">${txt}</span>`;
  const tropical = [
    ["θe sfc / min aloft", (isFinite(the0) && isFinite(theMin))
      ? tt(`${the0.toFixed(0)} / ${theMin.toFixed(0)} K @ ${(theMinP / 100).toFixed(0)} hPa`,
           "Bolton (1980) equivalent potential temperature at the surface, and its minimum " +
           "between 850 and 400 hPa — the driest, lowest-energy air a storm can entrain or " +
           "bring down") : "—"],
    ["Δθe (sfc − min)", isFinite(dThe)
      ? tt(`${dThe.toFixed(0)} K`,
           "convective overturning potential: ≳20 K = strong downdrafts and cold pools " +
           "(squally, self-destructive); ≲10 K = moist-neutral column, the steady rain / " +
           "tropical-cyclone regime") : "—"],
    ["Warm cloud depth", isFinite(wcd)
      ? tt(`${(wcd / 1000).toFixed(1)} km`,
           "LCL to the freezing level: the layer where collision–coalescence makes rain. " +
           "≳4 km = high precipitation efficiency (and a rainfall-flood signal); shallow " +
           "warm layers favor ice-process hail instead") : "—"],
    ["Shear 850–200", isFinite(deepShr)
      ? tt(windTxt(deepShr),
           `deep-layer vector shear, the tropical-cyclone metric: ≲${METRIC ? "8 m/s" : "15 kt"} favors genesis / ` +
           `intensification, ≳${METRIC ? "13 m/s" : "25 kt"} ventilates and tilts the core`) : "—"],
  ];

  const other = overlays(prof).filter(([x]) => x.o).map(([x, col]) => [x.name, col, keyNumbers(x.prof, x.o)]);
  document.getElementById("keystrip").innerHTML = keyNumbers(prof, o).map(k =>
    `<div class="kchip${k.cls ? " " + k.cls : ""}"${k.title ? ` title="${k.title}"` : ""}${k.col ? ` style="border-color:${k.col}88;"` : ""}>` +
    `<span class="kl">${k.label}</span><span class="kv"${k.col ? ` style="color:${k.col}"` : ""}>${k.val}${k.unit ? `<small>${k.unit}</small>` : ""}</span>` +
    other.map(([name, col, ks]) => {
      const x = ks.find(q => q.label === k.label);
      return x ? `<span class="kf" style="color:${col}">${escH(name)} ${x.val}${x.unit.startsWith(" ") ? x.unit : ""}</span>` : "";
    }).join("") + `</div>`).join("");
  modelPointChips();
  const row = ([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`;
  document.getElementById("kin-table").innerHTML = kinem.map(row).join("");
  document.getElementById("kin-table-b").innerHTML = composites.map(row).join("");
  document.getElementById("kin-table2").innerHTML = thermo.map(row).join("");
  document.getElementById("kin-table3").innerHTML = levels.map(row).join("");
  document.getElementById("winter-table").innerHTML = winter.map(row).join("");
  document.getElementById("tropic-table").innerHTML = tropical.map(row).join("");
  fitLayout();
}

// The handful of numbers a forecaster looks at first, above the full tables: [{label, val, unit, cls, title, col}]
// (unit is the pair's second number, after a space, where a label names two)
function keyNumbers(prof, o) {
  const num = v => v !== MISSING && isFinite(v);
  const south = siteLat() < 0, cyc = south ? -1 : 1;
  const ks = [], add = (label, val, unit, cls, title, col) => ks.push({ label, val, unit: unit || "", cls, title, col });
  const sh6 = num(o[18]) ? Math.hypot(o[18], o[19]) : NaN, sh6kt = sh6 * KT;
  const lclML = num(o[7]) ? interpHagl(prof, o[7]) : null, fzl = freezingLvlAgl(prof);
  const pt = (() => { try { return precipType(prof); } catch (e) { return null; } })();
  const cold = isFinite(prof.T[0]) && prof.T[0] - 273.15 < 4;
  add("MLCAPE / CIN", num(o[5]) ? Math.round(o[5]) : "—", num(o[6]) ? " / " + Math.round(o[6]) : "",
    o[5] >= 2000 ? "hot" : o[5] >= 1000 ? "warm" : "", "mixed-layer (lowest 100 hPa) parcel CAPE and CIN, J/kg");
  add("MUCAPE · ECAPE", num(o[10]) ? Math.round(o[10]) : "—", num(o[42]) ? " · " + Math.round(o[42]) : "",
    o[10] >= 2500 ? "hot" : o[10] >= 1000 ? "warm" : "", "most-unstable parcel CAPE and entraining CAPE (ECAPE), J/kg");
  add("LCL (ML)", lclML === null ? "—" : Math.round(lclML), lclML === null ? "" : "m", lclML !== null && lclML < 1000 && o[5] > 500 ? "warm" : "");
  add("Shear 0–6 km", isFinite(sh6) ? Math.round(sh6 * windK()) : "—", isFinite(sh6) ? windU() : "", sh6kt >= 40 ? "hot" : sh6kt >= 30 ? "warm" : "");
  add("SRH 0–1 / 0–3", num(o[26]) ? Math.round(o[26]) : "—", num(o[27]) ? " / " + Math.round(o[27]) : "",
    num(o[26]) && cyc * o[26] >= 200 ? "hot" : num(o[26]) && cyc * o[26] >= 100 ? "warm" : "",
    `storm-relative helicity, Bunkers ${south ? "left mover, the cyclonic storm south of the equator: negative helicity favours it" : "right mover"}, m²/s²`);
  add("STP / SCP", num(o[33]) ? o[33].toFixed(1) : "—", num(o[32]) ? " / " + o[32].toFixed(1) : "",
    o[33] >= 1 || o[32] >= 4 ? "hot" : o[32] >= 1 ? "warm" : "", "effective-layer significant tornado and supercell composites");
  add("PWAT", num(o[15]) ? o[15].toFixed(1) : "—", num(o[15]) ? "mm" : "");
  add("DCAPE", num(o[39]) ? Math.round(o[39]) : "—", num(o[39]) ? "J/kg" : "", o[39] >= 1000 ? "warm" : "");
  // sounding-estimated ceiling (cloud pop-up for the layers); colours = flight categories
  const ec = (() => { try { return estCeiling(cloudLayers(prof)); } catch (e) { return undefined; } })();
  const ft = ec && !ec.none && !ec.obscured ? Math.round(ec.zb * 3.28084 / 100) * 100 : NaN;
  const base = METRIC ? String(Math.round(ec && ec.zb / 10) * 10) : ft >= 10000 ? (ft / 1000).toFixed(0) + "k" : String(ft);
  const ttl = ec === undefined ? "needs a moisture profile"
    : ec && ec.obscured ? `saturated from the ground through ${Math.round(ec.satTop)} m — fog, or stratus down to the surface`
    : (!ec || ec.none ? "no likely broken/overcast layer" : `lowest likely broken/overcast base, ~${ec.conf}% of similar layers verify as ceilings`) +
      (ec && ec.mist ? "; surface near-saturated (mist/haze) but not saturated through a layer, so not fog" : "");
  add(current && current.model ? "Ceiling (sounding)" : "Ceiling (est.)",
    ec === undefined ? "—" : !ec || ec.none ? "none" : ec.obscured ? "fog" : base, isFinite(ft) ? (METRIC ? "m" : "ft") : "", "",
    `Estimated ceiling from the sounding: ${ttl}. Colours = flight categories (LIFR, IFR, MVFR, VFR); Clouds button for the layers`,
    ec && ec.obscured ? "#e36be3" : !isFinite(ft) ? (ec === undefined ? null : "#4cc24f")
      : ft < 500 ? "#e36be3" : ft < 1000 ? "#ff5a4f" : ft <= 3000 ? "#6aa6ff" : "#4cc24f");
  add("Freezing level", isFinite(fzl) ? (fzl / 1000).toFixed(1) : "—", isFinite(fzl) ? "km AGL" : "");
  if (cold && pt && pt.type) add(current && current.model ? "Bourgouin type" : "Precip type", pt.type, "", "",
    "Bourgouin energy method: what would fall if it precipitated");
  return ks;
}

// Size the sounding card: the skew-T column is as wide as the card height allows at its aspect; the right column
// (hodograph, key numbers, tables) gets 400-760 px; the card itself is no wider than the two need.
let inRender = false;                 // render()/redrawCharts() draw right after fitLayout — no double draw
function fitLayout() {
  const dlg = modal.querySelector(".dialog"), main = modal.querySelector(".main");
  if (!dlg || !main) return;
  if (MOBILE_MQ.matches || modal.hidden) { dlg.style.width = ""; main.style.gridTemplateColumns = ""; return; }
  const maxW = Math.floor(window.innerWidth * 0.98), chrome = 32, gap = 12, pad = 20;
  const H = main.clientHeight;
  const skW = Math.floor((H - pad) * PLOT_ASPECT.skewt) + pad;
  let rW = Math.max(400, Math.min(window.innerWidth >= 1800 ? 1120 : 760, maxW - chrome - gap - skW));   // the right column takes the spare width
  let dW = Math.min(maxW, skW + gap + rW + chrome);
  if (dW - chrome - gap - skW < 400) rW = Math.max(360, dW - chrome - gap - skW);
  dlg.style.width = dW + "px";
  const W = main.clientWidth;
  rW = Math.min(rW, Math.max(360, W - gap - 280));
  // embedded in models.html: the skew-T keeps its aspect, so a wide dock would leave black bands either side of it;
  // give the right column (hodograph, tables) everything else
  if (EMBED) {
    // size the skew-T column from the panel's REAL padding and border (the nominal 20 px left bands above and below)
    const pnl = document.getElementById("skewt").parentElement, cs = getComputedStyle(pnl);
    const padX = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight) + parseFloat(cs.borderLeftWidth) + parseFloat(cs.borderRightWidth) + 2;
    const padY = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom) + parseFloat(cs.borderTopWidth) + parseFloat(cs.borderBottomWidth) + 2;
    const skFit = Math.floor((H - padY) * PLOT_ASPECT.skewt) + padX;
    rW = Math.max(360, W - gap - skFit);
  }
  main.style.gridTemplateColumns = `${W - gap - rW}px ${rW}px`;
  if (inRender || !lastProf || !lastRes) return;
  const sk = document.getElementById("skewt");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const { w, h } = plotBox(sk);
  if (Math.round(w * dpr) !== sk.width || Math.round(h * dpr) !== sk.height) {
    drawSkewT(lastProf, lastRes); drawHodo(lastProf, lastRes);
  }
}
document.getElementById("dlg-footer").addEventListener("click",
  e => { if (e.target.tagName !== "A") e.currentTarget.classList.toggle("open"); });

// ---------- render ----------
function clearPlot(msg) {
  setStatus(msg || "no data");
  sizePlots();
  for (const id of ["skewt", "hodo"]) {
    const cv = document.getElementById(id);
    const ctx = cv.getContext("2d");
    ctx.fillStyle = "#0a0a14"; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.fillStyle = "#8b8ba3"; ctx.font = "600 16px 'Source Sans 3', sans-serif"; ctx.textAlign = "center";
    ctx.fillText(msg || "no data", cv.width / 2, cv.height / 2);
    ctx.textAlign = "left";
  }
  for (const id of ["pcl-table", "kin-table", "kin-table-b", "kin-table2", "kin-table3", "winter-table", "tropic-table", "keystrip"])
    document.getElementById(id).innerHTML = "";
  plotTitle = "";
  lastProf = lastRes = null;      // else a resize redraw resurrects the wiped chart
}

// Kinematics for WIND-ONLY (pilot balloon) soundings: shear, Bunkers and SRH
// are pure wind quantities — no thermodynamics required.
function jsKinematics(prof, o) {
  const w = h => windAt(prof, h);
  const w0 = w(0), w1 = w(1000), w6 = w(6000);
  if (!w0 || !w6) return;
  o[18] = w6[0] - w0[0]; o[19] = w6[1] - w0[1];        // 0-6 km shear
  if (w1) { o[20] = w1[0] - w0[0]; o[21] = w1[1] - w0[1]; }
  const mw = meanWindAgl(prof, 0, 6000);
  if (mw) {
    const sm = Math.hypot(o[18], o[19]);
    if (sm > 0.5) {                                     // Bunkers ±7.5 m/s off the shear
      const dx = 7.5 * o[19] / sm, dy = -7.5 * o[18] / sm;
      const s = siteLat() < 0 ? -1 : 1;                 // the cyclonic mover first: right, in the south left
      o[22] = mw[0] + s * dx; o[23] = mw[1] + s * dy;
      o[24] = mw[0] - s * dx; o[25] = mw[1] - s * dy;
      const srh = (top, cu, cv) => {
        let s = 0, prev = null;
        for (let h = 0; h <= top; h += 100) {
          const uv = w(h); if (!uv) continue;
          if (prev) s += (uv[0] - cu) * (prev[1] - cv) - (prev[0] - cu) * (uv[1] - cv);
          prev = uv;
        }
        return s;
      };
      o[26] = srh(1000, o[22], o[23]);                  // SRH 0-1
      o[27] = srh(3000, o[22], o[23]);                  // SRH 0-3
    }
  }
}

function render(prof) {
  offerForecast();
  sanitizeHeights(prof);                   // before ANY analysis touches it
  // an aircraft profile without measured humidity, or ending low, gets no parcel or moisture analysis at all: the
  // gaps stay gaps, and its own short tables are filled (airTables)
  const limited = !!(current && current.air) && !airFull(prof);
  if (!limited) fillDewpoints(prof);       // a lone NaN would void PWAT, CRH…
  fillWinds(prof);                         // interpolate wind gaps, never truncate
  const hasT = prof.T.some(v => isFinite(v));
  // a dropsonde released low (recon.html: a C-130 at 850 hPa) covers the boundary layer only: SHARPlib's parcel and
  // layer routines need levels it does not have (they fail), so it gets the charts and the wind analysis, zoomed in
  const topP = prof.P[prof.P.length - 1];
  const shallowDrop = MS.kind === "drop" && current && current.model && topP > 50000;
  let res = hasT && !shallowDrop && !limited ? compute(prof) : { o: new Array(64).fill(MISSING),
    sb: [], ml: [], mu: [] };
  if (!hasT || shallowDrop || limited) jsKinematics(prof, res.o);    // pibal: winds still give shear/SRH/Bunkers
  // a dropsonde ends at the aircraft (a G-IV releases near 150-200 hPa), often still in moist air: SHARPlib's
  // effective-inflow-layer search then finds no top and the whole analysis throws. Keep the winds rather than nothing.
  let dropFail = false;
  if (res.rc === 2 && MS.kind === "drop" && current && current.model) {
    res = { o: new Array(64).fill(MISSING), sb: [], ml: [], mu: [] };
    jsKinematics(prof, res.o); dropFail = true;
  }
  if (shallowDrop) plotNote = `low-level drop (top ${Math.round(topP / 100)} hPa): no parcel analysis`;
  if (dropFail) plotNote = `no parcel analysis: the drop ends at ${Math.round(topP / 100)} hPa, still in moist air`;
  if (res.rc === 2) plotNote = "⚠ analysis failed on this profile — charts only";
  if (prof.dewSynth) plotNote = (plotNote ? plotNote + "   " : "") +
    "⚠ NO DEWPOINT DATA — green trace synthesized (T−30°); moisture parameters invalid";
  lastProf = prof; lastRes = res;
  // deep tropical soundings: the tropopause/cold point sits near 100 hPa and
  // was clipped at the old fixed plot top — extend to 70 hPa when the trop is
  // high and the data reaches it
  const tpTop = tropopause(prof);
  SK.pTop = (isFinite(tpTop.wmoP) && tpTop.wmoP < 12500 &&
             prof.P[prof.P.length - 1] < 9000) ? 7000 : 10000;
  if (shallowDrop) SK.pTop = topP > 75000 ? 60000 : 40000;
  // tables first: fillTables -> fitLayout settles the card width, so the
  // plots draw once at their final size instead of drawing, then redrawing
  inRender = true;
  try {
    if (hasT) fillTables(prof, res);
    else try { fillTables(prof, res); } catch (e) { /* fall back to clearing */ }
  } finally { inRender = false; }
  drawSkewT(prof, res);
  drawHodo(prof, res);
  plotLabels(prof, res);
  renderLaunchStrip(); renderHours();
}

// text alternatives for the two plots: what each shows and its headline numbers (the tables carry the rest)
function plotLabels(prof, res) {
  const o = res.o, ok = v => v !== MISSING && isFinite(v);
  const val = (v, unit, d = 0) => ok(v) ? `${v.toFixed(d)} ${unit}` : "missing";
  const degC = v => isFinite(v) ? `${(v - 273.15).toFixed(1)} °C` : "missing";
  const what = (plotTitle || "this sounding").replace(/\s*·\s*/g, ", ");
  document.getElementById("skewt").setAttribute("aria-label",
    `Skew-T log-P diagram, ${what}: temperature and dewpoint against pressure, with the parcel paths. ` +
    `Lowest level ${degC(prof.T.find(isFinite))}, dewpoint ${degC(prof.D.find(isFinite))}; MLCAPE ${val(o[5], "J/kg")}, ` +
    `MUCAPE ${val(o[10], "J/kg")}, precipitable water ${val(o[15], "mm", 1)}. The tables beside the plot hold every value.`);
  const sh6 = ok(o[18]) && ok(o[19]) ? Math.hypot(o[18], o[19]) * windK() : NaN;
  document.getElementById("hodo").setAttribute("aria-label",
    `Hodograph, ${what}: the wind vector by height, with the storm motions. 0–6 km shear ${val(sh6, windU())}; ` +
    `storm-relative helicity ${val(o[26], "m²/s²")} over 0–1 km and ${val(o[27], "m²/s²")} over 0–3 km. The kinematics table has the rest.`);
}

// ---------- station finder + recents ----------
// Type a city, WMO number, ICAO code or country; the list ranks exact codes first, then name starts, then
// anywhere-in-name, live stations ahead of archive-only ones. Enter or a click opens the station and centres
// the map on it. The last six stations opened are kept in this browser as one-click chips.
(function () {
  const inp = document.getElementById("stn-search"), list = document.getElementById("stn-results");
  const recEl = document.getElementById("recents");
  if (!inp || !list) return;
  let idx = null, hits = [], cur = -1;
  const norm = t => (t || "").toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "");
  function build() {
    const icaoOf = {};
    if (iemMap) for (const [w, ic] of Object.entries(iemMap)) icaoOf[w] = ic;
    const seen = new Set(), out = [];
    for (const s of Object.values(igraStations)) {
      const c = COUNTRY[(s.gid || "").slice(0, 2)] || "";
      out.push({ s, id: s.id || "", icao: icaoOf[s.id] || "", n: s.n || s.gid, c, live: !!(s.id && entries[s.id]),
                 key: norm(`${s.n} ${c} ${s.id || ""} ${icaoOf[s.id] || ""} ${s.gid}`) });
      if (s.id) seen.add(s.id);
    }
    for (const [id, e] of Object.entries(entries)) {
      if (seen.has(id)) continue;
      out.push({ s: { id, n: e.n || id, la: e.la, lo: e.lo, e: 0 }, id, icao: icaoOf[id] || "", n: e.n || id, c: "", live: true,
                 key: norm(`${e.n || ""} ${id} ${icaoOf[id] || ""}`) });
    }
    return out;
  }
  function search(q) {
    if (!idx || idx.length < 50) idx = build();
    q = norm(q.trim()); if (!q) return [];
    const r = [];
    for (const x of idx) {
      let sc = -1;
      if (x.id === q || norm(x.icao) === q) sc = 100;
      else if (norm(x.n).startsWith(q)) sc = 60;
      else if (x.key.split(/[\s,()/-]+/).some(w => w.startsWith(q))) sc = 40;
      else if (x.key.includes(q)) sc = 20;
      if (sc < 0) continue;
      if (x.live) sc += 15;
      if (x.s.y1 && x.s.y1 < ACTIVE_YEAR) sc -= 10;
      r.push([sc, x]);
    }
    r.sort((a, b) => b[0] - a[0] || a[1].n.localeCompare(b[1].n));
    return r.slice(0, 12).map(z => z[1]);
  }
  function show() {
    list.innerHTML = hits.map((x, i) => `<li role="option" id="stn-opt-${i}" aria-selected="${i === cur}" data-i="${i}" class="${i === cur ? "on" : ""}">${escH(x.n)}` +
      (x.c && !x.n.includes(x.c) ? ` <small>· ${escH(x.c)}</small>` : "") +
      ` <small>· ${escH([x.id, x.icao].filter(Boolean).join(" / ") || x.s.gid)}</small>` +
      (x.live ? `<span class="lv">live</span>` : (x.s.y0 ? ` <small>· ${x.s.y0}–${x.s.y1}</small>` : "")) + "</li>").join("") ||
      `<li aria-disabled="true"><small>no station matches</small></li>`;
    list.hidden = false; inp.setAttribute("aria-expanded", "true");
    if (cur >= 0 && hits[cur]) inp.setAttribute("aria-activedescendant", "stn-opt-" + cur); else inp.removeAttribute("aria-activedescendant");
  }
  function hide() { list.hidden = true; inp.setAttribute("aria-expanded", "false"); inp.removeAttribute("aria-activedescendant"); cur = -1; }
  function open(x) {
    hide(); inp.value = ""; inp.blur();
    const s = x.s, ig = s.gid ? igraStations[s.gid] : null;
    const la = s.la ?? (ig && ig.la), lo = s.lo ?? (ig && ig.lo);
    if (isFinite(la) && isFinite(lo)) map.setView([la, lo], Math.max(map.getZoom(), 5));
    if (!(s.id && entries[s.id]) && mode === "latest" && s.y1 && s.y1 < ACTIVE_YEAR) setMode("archive");
    selectStation({ gid: s.gid || byWmo[s.id], id: s.id, n: (ig && ig.n) || s.n, e: s.e ?? (ig && ig.e) ?? 0 });
  }
  inp.addEventListener("input", () => { hits = search(inp.value); cur = hits.length ? 0 : -1; inp.value.trim() ? show() : hide(); });
  inp.addEventListener("keydown", e => {
    if (list.hidden) return;
    if (e.key === "ArrowDown") { cur = Math.min(hits.length - 1, cur + 1); show(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { cur = Math.max(0, cur - 1); show(); e.preventDefault(); }
    else if (e.key === "Enter" && hits[cur]) { open(hits[cur]); e.preventDefault(); }
    else if (e.key === "Escape") { hide(); e.stopPropagation(); }
  });
  list.addEventListener("mousedown", e => { const li = e.target.closest("li[data-i]"); if (li) { e.preventDefault(); open(hits[+li.dataset.i]); } });
  inp.addEventListener("blur", () => setTimeout(hide, 120));
  addEventListener("keydown", e => {                 // "/" focuses the finder, as on many map sites
    if (e.key === "/" && document.activeElement === document.body && modal.hidden) { inp.focus(); e.preventDefault(); }
  });

  // recents
  const RK = "skewt.recent.v1";
  const getR = () => { try { return JSON.parse(localStorage.getItem(RK)) || []; } catch (e) { return []; } };
  function drawRecents() {
    const r = getR();
    recEl.innerHTML = r.length ? `<span class="lbl">Recent</span>` + r.map((x, i) =>
      `<button type="button" data-i="${i}" title="${escH(x.n || "")}">${escH((x.n || x.id || x.gid).split(/[(,]/)[0].trim().slice(0, 18))}</button>`).join("") : "";
  }
  recEl.addEventListener("click", e => {
    const b = e.target.closest("button[data-i]"); if (!b) return;
    const x = getR()[+b.dataset.i]; if (!x) return;
    const ig = x.gid ? igraStations[x.gid] : null;
    if (ig && isFinite(ig.la)) map.setView([ig.la, ig.lo], Math.max(map.getZoom(), 5));
    selectStation({ gid: x.gid, id: x.id, n: x.n, e: x.e || 0 });
  });
  const _sel = selectStation;
  window.selectStation = selectStation = function (s) {
    _sel(s);
    try {
      const r = getR().filter(x => (x.id || x.gid) !== (s.id || s.gid));
      r.unshift({ id: s.id, gid: s.gid, n: s.n, e: s.e || 0 });
      localStorage.setItem(RK, JSON.stringify(r.slice(0, 6)));
    } catch (e) { /* storage blocked: no recents */ }
    drawRecents();
  };
  drawRecents();
})();

// ---------- aircraft profiles ----------
// Airliners' temperature and wind while climbing from or descending to an airport (scripts/skewt/mirror_aircraft.py),
// from their own list and files. They never enter `entries`, so nothing about a balloon station (its latest launch, its
// trend, its climatology ranks, the record watch) can come from one.
const AIR_SRC = { MADIS: "NOAA MADIS", WIS2: "AMDAR via WMO WIS 2.0" };
const AIR_WAY = { up: "climbing", down: "descending" };
const AirMark = L.CircleMarker.extend({            // a diamond on the canvas
  _updatePath() {
    const r = this._renderer, c = r._ctx, p = this._point, a = this._radius;
    if (!r._drawing || this._empty()) return;
    c.beginPath(); c.moveTo(p.x, p.y - a); c.lineTo(p.x + a, p.y); c.lineTo(p.x, p.y + a); c.lineTo(p.x - a, p.y); c.closePath();
    r._fillStroke(c, this);
  },
});
const airBtn = document.getElementById("air-toggle");
function showAir(on) {                             // the aircraft layer and the path last opened, on or off, kept for next time
  for (const l of [airLayer, airTrack]) on ? l.addTo(map) : map.removeLayer(l);
  if (on) airToBack();
  airBtn.setAttribute("aria-pressed", on);
  airBtn.classList.toggle("on", on);
}
airBtn.onclick = () => {
  const on = !map.hasLayer(airLayer);
  showAir(on);
  try { localStorage.setItem("skewt-aircraft", on ? "1" : "0"); } catch (e) { /* storage blocked: this visit only */ }
};
function airToBack() { airLayer.eachLayer(m => m.bringToBack()); }   // a balloon station at the airport stays on top
const airWhat = h => `${AIR_WAY[h[2]]}, ${h[3] ? "with humidity" : "no humidity"}`;
const airFull = prof => isFinite(prof.D[0]) && prof.P[prof.P.length - 1] <= 30000;
if (!EMBED) ghFetch("skewt-data", "aircraft.json", Date.now(), true).then(r => r.ok ? r.json() : null).then(d => {
  if (!d) return;
  for (const a of Object.values(d.entries)) {
    const h = a.hours[a.hours.length - 1];
    const m = new AirMark([a.la, a.lo], { radius: RAD.active + 1.5, weight: 1, color: MK.airRim, fillColor: MK.air, fillOpacity: 0.9 });
    m.bindTooltip(`${escH(a.n)} (${escH(a.id)}) · aircraft, ${airWhat(h)} · ${escH(h[0])}Z (${Math.round(ageHours(h[0]))} h ago) · ${AIR_SRC[h[1]]}`);
    m.on("click", () => { highlight(m); selectAircraft(a, a.hours.length - 1); });
    m.addTo(airLayer);
  }
  let on = true;
  try { on = localStorage.getItem("skewt-aircraft") !== "0"; } catch (e) { /* storage blocked */ }
  airBtn.hidden = false;
  showAir(on);
  const [kind, id, day, hour] = location.hash.replace("#", "").split("/"), a = kind === "air" && d.entries[id];
  if (!a) return;
  const i = a.hours.findIndex(h => h[0].startsWith(`${day} ${hour}`));
  selectAircraft(a, i < 0 ? a.hours.length - 1 : i);
}).catch(e => console.warn("aircraft profiles", e));

function selectAircraft(a, i) {
  current = { air: a, i, id: "air/" + a.id, n: a.n };
  document.body.classList.add("air");
  climo = null; climoGid = null;
  fillForecast(NaN, NaN);
  openModal();
  plotCoords = `${Math.abs(a.la).toFixed(2)}°${a.la >= 0 ? "N" : "S"}  ${Math.abs(a.lo).toFixed(2)}°${a.lo >= 0 ? "E" : "W"}  ${a.e} m`;
  fillNear(a.la, a.lo, null);
  document.getElementById("stn-label").textContent = `${a.n} · ${a.id} · aircraft`;
  showAircraft(i);
}
async function showAircraft(i) {
  const a = current.air, h = a.hours[i], seq = ++loadSeq;
  current.i = i;
  setStatus("fetching aircraft profile…", true);
  await wasmReady;
  if (seq !== loadSeq) return;
  if (wasmFailed) { setStatus(`analysis engine failed to load (${wasmFailed}) — reload the page`); return; }
  const tag = h[0].replace(/[-: ]/g, "").slice(0, 10);
  const r = await ghFetch("skewt-data", `aircraft/${a.id}_${tag}.csv`, h[0], true);
  const text = r.ok ? await r.text() : "", prof = parseCSV(text);
  if (seq !== loadSeq) return;
  drawTrack(a, h, prof ? trackOf(text) : []);
  lastValidDt = h[0]; lastDoy = doyOf(h[0]); lastHourZ = hourOf(h[0]);
  if (!prof) { clearPlot("this aircraft profile could not be loaded"); renderLaunchStrip(); return; }
  setStatus(`${h[0]}Z · ${prof.P.length} levels · aircraft ${airWhat(h)} (${AIR_SRC[h[1]]})`);
  plotTitle = `${a.n} ${a.id} aircraft  ·  ${h[0]}Z`;
  const top = Math.round(prof.P[prof.P.length - 1] / 100);
  plotNote = !h[3] ? "No humidity measured" : airFull(prof) ? `CAPE counted up to ${top} hPa only` : `Ends at ${top} hPa: no parcel analysis`;
  render(lastProfFull = prof);
}
// where the aircraft was at each level, lowest first
function trackOf(text) {
  const pts = text.trim().split("\n").slice(1).map(row => {
    const c = row.split(",").map(parseFloat);
    return { lo: c[1], la: c[2], h: c[4], t: c[5], wd: c[11], ws: c[12] };
  });
  return pts.filter(q => Math.abs(q.la) <= 90 && Math.abs(q.lo) <= 180 && isFinite(q.h));
}
let trackMap = null, trackBox = null;              // the card's own small map, made when first needed
const TRACK_LAYER = L.layerGroup();
function drawTrack(a, h, pts) {
  const panel = document.getElementById("track-panel");
  TRACK_LAYER.clearLayers(); airTrack.clearLayers();
  // longitudes run on past 180 so that a path over the date line stays in one piece
  for (let k = 0, last = a.lo; k < pts.length; k++) { pts[k].lo += 360 * Math.round((last - pts[k].lo) / 360); last = pts[k].lo; }
  panel.hidden = pts.length < 2;
  if (panel.hidden) return;
  const top = pts[pts.length - 1], agl = q => Math.max(0, q.h - a.e), km = q => `${(agl(q) / 1000).toFixed(1)} km`;
  const colour = z => (HODO_SEGS.find(([lo, hi]) => z >= lo && z < hi) || HODO_SEGS[HODO_SEGS.length - 1])[2];
  for (const layer of [TRACK_LAYER, airTrack]) {
    const line = pts.map(q => [q.la, q.lo]);
    L.polyline(line, { color: "#0a0a14", weight: 7, opacity: 0.8, interactive: false }).addTo(layer);
    for (let k = 1; k < pts.length; k++)
      L.polyline([line[k - 1], line[k]], { color: colour((agl(pts[k - 1]) + agl(pts[k])) / 2), weight: 4, interactive: false }).addTo(layer);
    for (const q of pts) {
      const wind = isFinite(q.wd) && isFinite(q.ws) ? `, wind ${Math.round(q.wd)}°/${windTxt(q.ws)}` : "";
      L.circleMarker([q.la, q.lo], { radius: 6, stroke: false, fillOpacity: 0 })
        .bindTooltip(`${km(q)} above the airport, ${q.t.toFixed(1)} °C${wind}`).addTo(layer);
    }
  }
  const far = map.distance([pts[0].la, pts[0].lo], [top.la, top.lo]) / 1000;
  document.getElementById("track-note").textContent = `${h[2] === "up" ? "Climbing away" : "Coming in"}: ${km(pts[0])} to ${km(top)} above the airport, the ends ${Math.round(far)} km apart. Colours: height, as in the hodograph.`;
  if (!trackMap) {
    trackMap = L.map("track-map", { scrollWheelZoom: false, dragging: !COARSE, maxZoom: 12, attributionControl: false });
    for (const [name, opacity] of [["Base", 1], ["Reference", 0.85]])
      L.tileLayer(`${ESRI}World_Dark_Gray_${name}/MapServer/tile/{z}/{y}/{x}`, { maxZoom: 12, maxNativeZoom: 10, opacity }).addTo(trackMap);
    new ResizeObserver(() => { trackMap.invalidateSize(); if (trackBox) trackMap.fitBounds(trackBox, { padding: [28, 28], animate: false }); })
      .observe(trackMap.getContainer());
    Graticule.leaflet(trackMap, L, true);
    TRACK_LAYER.addTo(trackMap);
  }
  L.marker([a.la, a.lo], { interactive: false, icon: L.divIcon({ className: "track-apt", html: `<i class="dia" style="background:${MK.air}"></i>${escH(a.id)}`, iconSize: null }) }).addTo(TRACK_LAYER);
  trackBox = L.latLngBounds([[a.la, a.lo], ...pts.map(q => [q.la, q.lo])]);
  trackMap.invalidateSize();
  trackMap.fitBounds(trackBox, { padding: [28, 28], animate: false });
}
function renderAirStrip(el) {
  let html = `<span class="lbl">aircraft</span>`, day = "";
  current.air.hours.forEach((h, i) => {
    const d = h[0].slice(0, 10), on = i === current.i;
    if (i < current.air.hours.length - 24 && !on) return;
    if (d !== day) { day = d; html += `<span class="day">${MON_S[+d.slice(5, 7) - 1]} ${+d.slice(8, 10)}</span>`; }
    html += `<button data-air="${i}" class="${on ? "on" : ""}" aria-pressed="${on}" title="${escH(h[0])}Z, ${airWhat(h)}">${h[0].slice(11, 13)}Z</button>`;
  });
  el.innerHTML = html;
}
document.getElementById("launches").addEventListener("click", e => {
  const b = e.target.closest("button[data-air]");
  if (b && current && current.air) showAircraft(+b.dataset.air);
});
// the tables of a profile with no parcel or moisture analysis: temperature and wind only
function airTables(prof, res) {
  const o = res.o, num = v => v !== MISSING && isFinite(v), P = prof.P, top = P.length - 1;
  const kt = (u, v) => num(u) ? windTxt(Math.hypot(u, v)) : "—";
  const wind = (u, v) => num(u) ? `${Math.round(dirOf(u, v))}/${windTxt(Math.hypot(u, v))}` : "—";
  const chip = (k, v) => `<div class="kchip"><span class="kl">${k}</span><span class="kv">${v}</span></div>`;
  const row = ([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`;
  const w0 = windAt(prof, 0), shear = z => { const w = windAt(prof, z); return w && w0 ? kt(w[0] - w0[0], w[1] - w0[1]) : null; };
  const deep = shear(6000) ? 6 : 3;
  const fz = freezingLvlAgl(prof);
  const fzTxt = isFinite(fz) ? `${(fz / 1000).toFixed(1)}<small>km AGL</small>` : prof.T[0] < 273.15 ? "below 0 °C" : "—";
  document.getElementById("keystrip").innerHTML = chip("Freezing level", fzTxt) + chip(`Shear 0–${deep} km`, shear(deep * 1000) || "—") +
    chip("Profile top", `${((prof.H[top] - prof.H[0]) / 1000).toFixed(1)}<small>km AGL</small>`);
  document.getElementById("kin-table").innerHTML = [
    ...[1, 3, 6].map(z => [`Shear 0–${z} km`, shear(z * 1000)]).filter(r => r[1]),
    ...(num(o[26]) ? [["SRH 0–1 / 0–3 km", `${Math.round(o[26])} / ${Math.round(o[27])} m²/s²`],
      [siteLat() < 0 ? "Bunkers LM / RM" : "Bunkers RM / LM", `${wind(o[22], o[23])} / ${wind(o[24], o[25])}`]] : [])].map(row).join("");
  document.getElementById("kin-table3").innerHTML = [925, 850, 700, 600, 500, 400, 300, 250].filter(p => p * 100 < P[0] && p * 100 >= P[top])
    .map(p => row([`${p} hPa`, `${(interpP(prof, "T", p * 100) - 273.15).toFixed(1)} °C, ${wind(interpP(prof, "U", p * 100), interpP(prof, "V", p * 100))}`])).join("");
  for (const id of ["pcl-table", "kin-table-b", "kin-table2", "winter-table", "tropic-table"])
    document.getElementById(id).innerHTML = "";
  fitLayout();
}

// ---------- model soundings (click anywhere on models.html or samerica-models.html for a forecast sounding) ----------
// The host page opens this page as <iframe src="/skewt/?embed=model"> in a dock, decodes the model column itself
// (scripts/ecape/to_soundings.py tiles: the HRRR's, or the IFS control's and the GDPS's) and posts every forecast hour
// of it here:
//   in : {type: "mv-sounding", model, title, coords, items: [{label, fxx, valid: "YYYY-MM-DD HH:MM", prof: {P,H,T,D,U,V}}], idx, sid}
//        {type: "mv-sel", idx}                       the map's hour changed
//        {type: "mv-prof", sid, items: [{fxx, prof}], failed: [fxx]}   profiles of hours that were pending (or could not be read)
//   out: {type: "mv-ready", pending: true} once loaded (pending: it takes items without profiles, see below),
//        {type: "mv-hour", fxx} when an hour chip is picked, {type: "mv-close"},
//        {type: "mv-need", sid, fxx: [fxx]}          hours the host has not sent yet and this page needs now
// An item may come WITHOUT its profile ({pending: true}; the host reads hours only as they are needed): the strip lists
// it, and showing that hour asks the host with mv-need and
// says "loading" until mv-prof brings it. `sid` names the host's sounding, so a late answer for an earlier one is
// ignored. A host that sends every profile up front (recon.html's dropsondes) never sees mv-need.
// The analysis is exactly the station card's: same SHARPlib build, same tables, same charts. No climatology ranks
// (there is no station).
// The model's own point values for the shown hour (models.html samples its HRRR map frames and posts
// {type: "mv-point", fxx, ceil: ft | null (no ceiling) | undefined (not in the run), ptype: {code, name, dbz} | undefined}).
// Ceiling colours = the map's flight categories; type colours = the map's radar ramps. mv-sounding may describe the
// host's model for these boxes: chips {grid: "3 km grid", ceiling: false (the model has none: no box), none: what
// "none" means for the type} (samerica-models.html); without it, the HRRR's.
const MODEL_PT = { "-1": ["none", "#8b8ba3"], 0: ["type not given", "#a6e3a0"], 1: ["rain", "#4cc24f"], 2: ["snow", "#8cc3f0"],
                   3: ["freezing rain", "#f09fc6"], 4: ["sleet", "#f8bb72"], 5: ["rain/snow mix", "#c09ae8"] };
function modelPointChips() {
  const ks = document.getElementById("keystrip");
  if (!ks || !current || !current.model || MS.kind === "drop") return;
  ks.querySelectorAll(".kchip.mpt").forEach(el => el.remove());
  const it = MS.items[MS.idx], v = it && MS.pt[it.fxx], ch = MS.chips || {};
  const grid = escH(ch.grid || "3 km grid"), none = escH(ch.none || "no echo above 5 dBZ at 1 km"), who = escH(MS.model);
  const box = (label, val, unit, col, title) =>
    `<div class="kchip mpt" title="${title}" style="${col ? `border-color:${col}88;` : ""}"><span class="kl">${label}</span>` +
    `<span class="kv"${col ? ` style="color:${col}"` : ""}>${val}${unit ? `<small>${unit}</small>` : ""}</span></div>`;
  let ce = "…", ceU = "", ceC = null;
  if (v) {
    if (v.ceil === undefined) ce = "—";
    else if (v.ceil === null) { ce = "none"; ceC = "#4cc24f"; }
    else {
      ce = METRIC ? (v.ceil < 50 ? "<15" : String(Math.round(v.ceil * 0.03048) * 10)) : v.ceil < 50 ? "<50" : v.ceil >= 10000 ? Math.round(v.ceil / 1000) + "k" : String(Math.round(v.ceil / 100) * 100);
      ceU = METRIC ? "m" : "ft"; ceC = v.ceil < 500 ? "#e36be3" : v.ceil < 1000 ? "#ff5a4f" : v.ceil <= 3000 ? "#6aa6ff" : "#4cc24f";
    }
  }
  let pt = "…", ptC = null;
  if (v) {
    if (v.ptype === undefined) pt = "—";
    else { const m = MODEL_PT[v.ptype.code] || MODEL_PT[0]; pt = v.ptype.code === 0 ? "precip" : m[0]; ptC = m[1]; }
  }
  ks.insertAdjacentHTML("beforeend",
    (ch.ceiling === false ? "" : box(`Ceiling (${who})`, ce, ceU, ceC, `the ${who}'s cloud ceiling where you clicked (${grid}), this hour: ` +
        "lowest broken-or-overcast layer, feet above ground; colours = flight categories (LIFR, IFR, MVFR, VFR)")) +
    box("Sfc precip type", pt, "", ptC, `the ${who}'s surface precipitation type where you clicked (${grid}), this hour (none = ${none}); ` +
        "colours as on the map's precipitation type"));
}
function copyProf(p) { const o = {}; for (const k of ["P", "H", "T", "D", "U", "V"]) o[k] = Array.from(p[k]); return o; }
function requestModelHours(fxx) {                   // ask the host for pending hours, once each
  const ask = fxx.filter(f => !MS.asked[f]);
  if (!ask.length || !EMBED) return;
  ask.forEach(f => { MS.asked[f] = true; });
  parent.postMessage({ type: "mv-need", sid: MS.sid, fxx: ask }, location.origin);
}
async function showModelHour(i) {
  await wasmReady;
  if (wasmFailed) { setStatus(`analysis engine failed to load (${wasmFailed}) — reload the page`); return; }
  const it = MS.items[i]; if (!it) return;
  MS.idx = i;
  if (!it.prof) {                                    // shown when mv-prof brings it; the strip marks the hour now
    requestModelHours([it.fxx]);
    MS.wait = i;
    setStatus(`${MS.model} forecast ${it.label} · valid ${it.valid}Z · loading…`, true);
    renderLaunchStrip();
    return;
  }
  MS.wait = -1; MS.shown = i;
  plotTitle = `${MS.title}  ·  ${it.label}  ·  ${it.valid.slice(5, 13)}Z`;
  plotCoords = MS.coords; plotNote = "";
  lastDoy = doyOf(it.valid); lastHourZ = hourOf(it.valid); lastValidDt = it.valid;
  setStatus(MS.kind === "drop" ? (it.status || `${MS.model} · ${it.label} · ${it.prof.P.length} levels`)
    : `${MS.model} forecast ${it.label} · valid ${it.valid}Z · ${it.prof.P.length} levels`);
  render(lastProfFull = copyProf(it.prof));         // render() sanitises in place: never hand it the stored profile
}
function renderModelStrip(el) {
  let html = MS.kind === "drop" ? `<span class="lbl" title="every dropsonde of this mission">${MS.stripLabel || "sondes"}</span>`
    : `<span class="lbl" title="forecast hours of this run">forecast</span>`, day = "";
  MS.items.forEach((it, i) => {
    const d = it.valid.slice(0, 10);
    if (d !== day) { day = d; html += `<span class="day">${MON_S[+d.slice(5, 7) - 1]} ${+d.slice(8, 10)}</span>`; }
    html += `<button data-mhour="${i}" class="${i === MS.idx ? "on" : ""}" aria-pressed="${i === MS.idx}" title="${escH(it.label)} · valid ${escH(it.valid)}Z">${it.chip || it.valid.slice(11, 13) + "Z"}</button>`;
  });
  el.innerHTML = html;
}
document.getElementById("launches").addEventListener("click", e => {
  const b = e.target.closest("button[data-mhour]"); if (!b || !current || !current.model) return;
  const j = +b.dataset.mhour;                       // showModelHour is async: report the hour picked, not MS.idx
  showModelHour(j);
  if (EMBED && MS.items[j]) parent.postMessage({ type: "mv-hour", fxx: MS.items[j].fxx }, location.origin);
});
if (EMBED) {
  document.body.classList.add("embed");
  const ft = document.getElementById("dlg-footer");
  if (ft) ft.innerHTML = "<b>Model sounding:</b> one 12 km column of the 3 km HRRR (every 4th grid point, the nearest one to " +
    "where you clicked), 42 native levels to ~70 hPa plus the 2 m temperature and dewpoint and the 10 m wind. Heights are " +
    "rebuilt from the surface. <b>Analysis:</b> <a href=\"https://github.com/keltonhalbert/SHARPlib\">SHARPlib</a> as WebAssembly, " +
    "the same as for the balloon soundings. Not for operational use.";
  addEventListener("keydown", e => {                 // left/right step the forecast hours
    if (!current || !current.model || (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName))) return;
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const j = Math.max(0, Math.min(MS.items.length - 1, MS.idx + (e.key === "ArrowRight" ? 1 : -1)));
    if (j !== MS.idx) { showModelHour(j); parent.postMessage({ type: "mv-hour", fxx: MS.items[j].fxx }, location.origin); }
    e.preventDefault();
  });
  addEventListener("message", e => {
    if (e.origin !== location.origin) return;
    const d = e.data || {};
    if (d.type === "mv-sounding") {
      MS.items = d.items || []; MS.title = d.title || ""; MS.coords = d.coords || ""; MS.model = d.model || ""; MS.pt = {};
      MS.chips = d.chips || null;
      MS.sid = d.sid; MS.asked = {}; MS.wait = -1;
      MS.idx = Math.max(0, Math.min(MS.items.length - 1, d.idx || 0));
      MS.kind = d.kind === "drop" ? "drop" : "model"; MS.stripLabel = d.stripLabel || "";
      if (d.footer) { const ft = document.getElementById("dlg-footer"); if (ft) ft.innerHTML = d.footer; }
      current = { model: true, id: "model:" + MS.title, n: MS.title };
      climo = null; climoGid = null;
      document.getElementById("stn-label").textContent = MS.title;
      openModal();
      showModelHour(MS.idx);
    } else if (d.type === "mv-sel" && current && current.model && d.idx !== MS.idx) showModelHour(d.idx);
    else if (d.type === "mv-prof" && current && current.model && d.sid === MS.sid) {
      (d.items || []).forEach(x => { const it = MS.items.find(y => y.fxx === x.fxx); if (it && x.prof) { it.prof = x.prof; delete it.pending; } });
      const failed = d.failed || [];
      failed.forEach(f => { delete MS.asked[f]; });   // asked again the next time it is needed
      const w = MS.wait >= 0 ? MS.items[MS.wait] : null;
      if (w && w.prof) showModelHour(MS.wait);
      else if (w && failed.includes(w.fxx)) {           // back to the hour on screen, and say so
        MS.wait = -1; MS.idx = MS.shown; renderLaunchStrip();
        setStatus(`${MS.model} forecast ${w.label} could not be loaded — try again`);
      }
    }
    else if (d.type === "mv-point" && current && current.model) {
      MS.pt[d.fxx] = { ceil: d.ceil, ptype: d.ptype };
      const it = MS.items[MS.idx]; if (it && it.fxx === d.fxx) modelPointChips();
    }
  });
  parent.postMessage({ type: "mv-ready", pending: true }, location.origin);
}

// ---------- the forecast at this station (forecast.js), beside its soundings ----------
// The list offers every hour of the HRRR's newest run; of the global models', the 00Z and 12Z hours balloons go up at.
// The one picked is drawn under the sounding on both plots and in the key numbers until another station is opened.
let fcRuns = [], fcSeq = 0;
const fcEl = document.getElementById("fcst");
const ymdh = d => d.toISOString().slice(0, 13).replace("T", " ");
const dayLab = d => `${d.getUTCDate()} ${MON_S[d.getUTCMonth()]}`;
const launchHours = run => run.items.map((it, i) => [it, i]).filter(([it]) => it.t.getUTCHours() % 12 === 0);
function fillForecast(la, lo) {
  const seq = ++fcSeq;
  fcRuns = []; forecast = null; fcEl.hidden = true;
  if (EMBED || !isFinite(la) || !isFinite(lo)) return;
  Forecast.at(la, lo).then(runs => {
    if (seq !== fcSeq || !runs.length) return;
    fcRuns = runs;
    fcEl.innerHTML = `<option value="">Forecast…</option>` + runs.map((r, m) =>
      `<optgroup label="${r.name}, ${dayLab(r.init)} ${hourZ(r.init.getUTCHours())} run">` +
      (r.name === "HRRR" ? r.items.map((it, i) => [it, i]) : launchHours(r)).map(([it, i]) =>
        `<option value="${m}/${i}">${r.name} ${dayLab(it.t)} ${hourZ(it.t.getUTCHours())} (+${it.fxx} h)</option>`).join("") + `</optgroup>`).join("");
    offerForecast();
  });
}
// a forecast goes beside a launch of the last days, not beside one from the archive
function offerForecast() {
  fcEl.hidden = !fcRuns.length || !(Date.now() - utc(lastValidDt || "") < 4 * 864e5);
  if (fcEl.hidden && forecast) { forecast = null; fcEl.value = ""; }
}
// a profile made ready and analysed as render() does; null where there is no temperature to analyse
function analysed(p) {
  if (!p || !p.T.some(isFinite)) return null;
  const prof = thin(copyProf(p));
  if (p.wTopP !== undefined) prof.wTopP = p.wTopP;       // already filled once: what was measured is known from then
  if (p.dewSynth) prof.dewSynth = true;
  sanitizeHeights(prof); fillDewpoints(prof); fillWinds(prof);
  const { rc, o } = compute(prof);
  return rc === 0 ? { prof, o } : null;
}
fcEl.addEventListener("change", async () => {
  const [m, i] = fcEl.value.split("/"), seq = fcSeq, picked = fcEl.value, run = fcRuns[m];
  forecast = null;
  if (run) {
    const it = run.items[i], was = document.getElementById("mstatus").textContent;
    setStatus(`loading the ${run.name} forecast…`, true);
    try {
      await wasmReady;
      const got = analysed(await it.load());
      if (seq !== fcSeq || fcEl.value !== picked) return;
      if (!got) throw new Error("no analysis");
      forecast = { ...got, name: run.name, title: `${run.name} +${it.fxx} h, ${dayLab(it.t)} ${hourZ(it.t.getUTCHours())}` };
      const dz = lastProf ? Math.round(got.prof.H[0] - lastProf.H[0]) : 0;
      setStatus(was + (Math.abs(dz) >= 100 ? ` · the ${run.name}'s ground is ${Math.abs(dz)} m ${dz > 0 ? "higher" : "lower"} here` : ""));
    } catch (e) {
      if (seq !== fcSeq || fcEl.value !== picked) return;
      fcEl.value = "";
      setStatus(`the ${run.name} forecast could not be loaded — try again`);
    }
  }
  if (lastProf && lastRes) { fillTables(lastProf, lastRes); redrawCharts(); }
});

// ---------- trend: the key numbers over the station's last launches, and the forecast after them ----------
const TREND_N = 12, TREND_FC_H = 72;                 // launches shown; hours of forecast after the last of them
const TREND_VARS = [                                 // [name, unit, decimals, value, least span of the axis]; no value from a made-up dewpoint
  ["Most-unstable CAPE", () => "J/kg", 0, ({ prof, o }) => prof.dewSynth ? NaN : o[10], 100],
  ["Precipitable water", () => "mm", 1, ({ prof, o }) => prof.dewSynth ? NaN : o[15], 4],
  ["Wind shear, 0–6 km", windU, 0, ({ o }) => o[18] === MISSING ? NaN : Math.hypot(o[18], o[19]) * windK(), 10],
  ["Storm-relative helicity, 0–3 km", () => "m²/s²", 0, ({ o }) => o[27], 40],
  ["Freezing level above ground", () => "km", 1, ({ prof }) => freezingLvlAgl(prof) / 1000, 1],
  ["850 hPa temperature", () => "°C", 1, ({ prof }) => interpP(prof, "T", 85000) - 273.15, 4],
  ["500 hPa temperature", () => "°C", 1, ({ prof }) => interpP(prof, "T", 50000) - 273.15, 4],
  ["500 hPa height", () => "m", 0, ({ prof }) => interpP(prof, "H", 50000), 40],
];
const utc = dt => Date.parse(dt.replace(" ", "T") + ":00Z");
// the launches to show, [{dt, prof}]: the mirror's when the one on screen is among them, else the archive's up to it
async function recentLaunches(s, shown) {
  const me = s.id ? entries[s.id] : null, held = [...((me && me.hours) || [])].sort();
  const own = { dt: shown.dt, prof: shown.prof };
  if (held.includes(shown.dt) || (held.length && shown.dt > held[0])) {
    const got = await Promise.all(held.filter(h => h !== shown.dt).slice(-TREND_N).map(async dt => {
      const tag = dt.replace(/[-: ]/g, "").slice(0, 10);
      const r = await ghFetch("skewt-data", `soundings/${s.id}_${tag}.csv`, tag, true);
      return { dt, prof: r.ok ? parseCSV(await r.text()) : null };
    }));
    return [...got, own];
  }
  const text = s.gid && await igraText(s.gid, +shown.dt.slice(0, 4));
  if (!text) return [own];
  return [...igraLaunches(text, s.gid).filter(dt => dt < shown.dt).slice(1 - TREND_N).map(dt => {
    const g = parseIGRA(text, s.gid, dt.slice(0, 10), +dt.slice(11, 13), s.e || 0);
    return { dt, prof: g && !g.windOnly ? g.prof : null };
  }), own];
}
const trendModal = document.getElementById("trend-modal");
document.getElementById("trend-close").addEventListener("click", () => { trendModal.hidden = true; });
trendModal.addEventListener("click", e => { if (e.target === trendModal) trendModal.hidden = true; });
document.getElementById("trend-btn").addEventListener("click", async () => {
  if (!current || !lastProf || !lastValidDt) return;
  const s = current, shown = { dt: lastValidDt, prof: lastProf }, note = document.getElementById("trend-note");
  const grid = document.getElementById("trend-grid"), status = document.getElementById("mstatus").textContent;
  const live = () => current === s && !trendModal.hidden;
  document.getElementById("trend-title").textContent = `${s.n || s.id}: last launches`;
  grid.innerHTML = ""; note.textContent = "Loading the launches…";
  trendModal.hidden = false;
  const got = await recentLaunches(s, shown);
  setStatus(status);                                 // an archive download reports its progress there
  if (!live()) return;
  const pts = got.map(x => ({ t: utc(x.dt), r: analysed(x.prof), on: x.dt === shown.dt })).filter(x => x.r).sort((a, b) => a.t - b.t);
  const last = pts.length ? pts[pts.length - 1].t : NaN, run = fcRuns[0];
  const steps = run && Date.now() - last < 2 * 864e5
    ? launchHours(run).map(([it]) => it).filter(it => it.t > last && it.t - last <= TREND_FC_H * 3600e3) : [];
  const fc = (await Promise.all(steps.map(it => it.load().then(p => ({ t: +it.t, r: analysed(p) }), () => null)))).filter(x => x && x.r);
  if (!live()) return;
  if (pts.length + fc.length < 2) { note.textContent = "Only this launch is on file here."; return; }
  note.innerHTML = `<span><i class="tr-dot"></i>launches</span><span><i class="tr-dot on"></i>the one on screen</span>` +
    (fc.length ? `<span><i class="tr-dot fc"></i>${run.name} forecast, ${dayLab(run.init)} ${hourZ(run.init.getUTCHours())} run</span>` : "");
  grid.innerHTML = TREND_VARS.map(() => `<figure></figure>`).join("");
  [...grid.children].forEach((el, k) => { el.innerHTML = trendChart(TREND_VARS[k], pts, fc, el.clientWidth); });
});
function trendChart([name, unit, dec, of, least], pts, fc, W) {
  const val = x => { const v = of(x.r); return v === MISSING || !isFinite(v) ? null : v; };
  const A = pts.map(x => ({ ...x, v: val(x) })).filter(x => x.v !== null), F = fc.map(x => ({ ...x, v: val(x) })).filter(x => x.v !== null);
  const all = [...A, ...F], u = unit();
  if (!all.length) return `<figcaption>${name}<span>no data</span></figcaption>`;
  const H = 170, L = 52, R = 14, T = 10, B = 26, t0 = Math.min(...pts.map(x => x.t)), t1 = Math.max(...pts.map(x => x.t), ...fc.map(x => x.t));
  let lo = Math.min(...all.map(x => x.v)), hi = Math.max(...all.map(x => x.v));
  const step = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
    .find(x => Math.max(hi - lo, least) / x <= 4) || 5000;
  lo = Math.floor(lo / step) * step; hi = Math.max(Math.ceil(hi / step) * step, lo + step);
  const X = t => L + (t - t0) / (t1 - t0) * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B), f = v => (Math.abs(v) < 1e-9 ? 0 : v).toFixed(dec);
  let g = "";
  for (let v = lo; v <= hi + step / 2; v += step)
    g += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2a2a40"/><text x="${L - 7}" y="${Y(v) + 5}" text-anchor="end">${f(v)}</text>`;
  const days = Math.max(1, Math.ceil((t1 - t0) / 864e5 / Math.max(1, (W - L - R) / 62)));
  for (let t = Math.ceil(t0 / 864e5) * 864e5, k = 0; t <= t1; t += 864e5, k++)
    g += `<line x1="${X(t)}" x2="${X(t)}" y1="${T}" y2="${H - B}" stroke="#20202f"/>` +
      (k % days ? "" : `<text x="${Math.min(X(t), W - 22)}" y="${H - 7}" text-anchor="middle">${dayLab(new Date(t))}</text>`);
  const path = (q, col, dash) => q.length > 1 ? `<polyline points="${q.map(x => X(x.t).toFixed(1) + "," + Y(x.v).toFixed(1)).join(" ")}" fill="none" stroke="${col}" stroke-width="2"${dash ? ` stroke-dasharray="5 4"` : ""}/>` : "";
  const dot = (x, col, fill) => `<circle cx="${X(x.t).toFixed(1)}" cy="${Y(x.v).toFixed(1)}" r="${x.on ? 6 : 4}" fill="${fill}" stroke="${col}" stroke-width="2"><title>${ymdh(new Date(x.t))}Z: ${f(x.v)} ${u}</title></circle>`;
  g += path(A, "#64d2ff") + path(F, "#ffb454", true) + A.map(x => dot(x, x.on ? "#fff" : "#64d2ff", "#64d2ff")).join("") + F.map(x => dot(x, "#ffb454", "#11111c")).join("");
  // the newest launch against the one a day before it: the same hour, so the daily cycle is not taken for a trend
  const z = A[A.length - 1], y = z && A.find(x => Math.abs(z.t - x.t - 864e5) <= 36e5);
  const now = z ? `${f(z.v)} ${u}${y ? (f(Math.abs(z.v - y.v)) === f(0) ? ", no change in a day" : `, ${z.v > y.v ? "+" : "−"}${f(Math.abs(z.v - y.v))} in a day`) : ""}` : "";
  return `<figcaption>${name}<span>${now}</span></figcaption>` +
    `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${name}, ${u}: ${all.map(x => `${ymdh(new Date(x.t))}Z ${f(x.v)}`).join("; ")}">${g}</svg>`;
}
unitsLabel();
