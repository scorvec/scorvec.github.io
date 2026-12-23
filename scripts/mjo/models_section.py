"""The 'MJO forecast, all ensembles' block of mjo.html: one phase diagram drawn in the browser from
assets/mjo/rmm_models.json (AIFS-ENS and IFS-ENS, src/rmm_export.py), assets/gefs/data/gefs_rmm_wind.json and
assets/geps/data/geps_rmm_wind.json and assets/aifssubs/data/aifssubs_rmm_wind.json (the extended runs' wind-only tracks), with the models, their members, the
horizon and the raw / cleaned index (ENSO removed, and the IOD from June to December) switchable. A second index, the
velocity-potential VPM (src/vpm.py), reads assets/mjo/vpm_models.json (src/vpm_forecast.py) and
the extended runs' *_vpm.json beside them. How the indices are made and checked is in
the page's guide (scripts/site/guides/mjo.html #models): refit a correction or the VPM's patterns, update it. Called by
generate_page.py; returns "" until the first data file exists, so the page never shows an empty block."""

import json
import sys
from pathlib import Path

ASSETS = Path("assets/mjo")
DATA = ASSETS / "rmm_models.json"
STATUS = ASSETS / "rmm_clean_status.json"


def load_status() -> dict | None:
    """The cleaned forecast's diagnosis (run_rmm.py -> enso_rmm.diagnose), or None before the first one."""
    return json.loads(STATUS.read_text()) if STATUS.exists() and DATA.exists() else None


def _active_change(gr) -> str:
    d = [x["clean"]["active"] - x["raw"]["active"] for _, x in gr]
    return "lowers" if all(v < 0 for v in d) else "raises" if all(v > 0 for v in d) else "changes"


SCRIPT = r"""
(function () {
  var box = document.getElementById('mm-box'), cv = document.getElementById('mm-cv'), tip = document.getElementById('mm-tip');
  if (!box || !cv) return;
  // key, label, colour, the file of each index (the RMM's, the VPM's; null: the model has none)
  var MODELS = [
    ['aifs', 'AIFS-ENS', '#b4541f', { rmm: '/assets/mjo/rmm_models.json', vpm: '/assets/mjo/vpm_models.json' }],
    ['ifs',  'IFS-ENS',  '#1f4b6e', { rmm: '/assets/mjo/rmm_models.json', vpm: '/assets/mjo/vpm_models.json' }],
    ['gefs', 'GEFS',     '#3b88c4', { rmm: '/assets/gefs/data/gefs_rmm_wind.json', vpm: '/assets/gefs/data/gefs_vpm.json' }],
    ['geps', 'GEPS',     '#2f7d4f', { rmm: '/assets/geps/data/geps_rmm_wind.json', vpm: '/assets/geps/data/geps_vpm.json' }],
    ['aifssubs', 'AIFS-SUBS', '#e07b00', { rmm: '/assets/aifssubs/data/aifssubs_rmm_wind.json', vpm: '/assets/aifssubs/data/aifssubs_vpm.json' }]
  ];
  function empty() { return { obs: null, dn34: null, c: null, ddmi: null, d: null, models: {} }; }
  var DS = { rmm: empty(), vpm: empty() }, D = DS.rmm;
  var S = { on: { aifs: true, ifs: true, gefs: true, geps: true, aifssubs: true }, members: false, clean: box.dataset.clean === '1', horizon: 15, obsDays: 40, idx: 'rmm' };
  var AX = { rmm: ['RMM1', 'RMM2'], vpm: ['VPM1', 'VPM2'] };
  // the wheel's colours, those of the static wheels (scripts/lib/mjo_wheel.py): a hue per region, the lighter shade for
  // the phase the MJO enters it by, and the frame's side that names it
  var TINT = { 1: '#7d5fb0', 2: '#86b8e2', 3: '#2f76b8', 4: '#86c9a6', 5: '#2e8f62', 6: '#f1ba68', 7: '#d9822b', 8: '#b9a3d8' };
  var REGION = [['Western Hemisphere and Africa', '#6a4f9c', Math.PI], ['Indian Ocean', '#2a6aa6', -Math.PI / 2], ['Maritime Continent', '#2a7f58', 0], ['Western Pacific', '#bf6f1f', Math.PI / 2]];   // name, colour, side
  var pts = [];   // hover targets
  var labs = [], dots = [];   // the labels to place, and the markers they keep clear of

  function fmtDate(s) { var d = new Date(s + ':00Z'); return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' }); }
  // cleaned = raw - dN34 * c - dDMI * d (the DMI term only where the run applied it: June-December, with the DMI series)
  function clean1(r, dn, dd) { return S.clean && D.c && dn != null ? r - dn * D.c[0] - (D.d && dd ? dd * D.d[0] : 0) : r; }
  function clean2(r, dn, dd) { return S.clean && D.c && dn != null ? r - dn * D.c[1] - (D.d && dd ? dd * D.d[1] : 0) : r; }

  function draw() {
    var W = box.clientWidth; if (!W) return;
    // as large as the window allows once scrolled to (the sticky header and the controls above it), 760 px at least
    var size = Math.min(W, Math.max(760, window.innerHeight - 280)), dpr = window.devicePixelRatio || 1;
    cv.style.width = size + 'px'; cv.style.height = size + 'px';
    cv.width = Math.round(size * dpr); cv.height = Math.round(size * dpr);
    var x = cv.getContext('2d'); x.setTransform(dpr, 0, 0, dpr, 0, 0);
    // the wheel ends just past the furthest point on show, so the tracks keep their room
    var lim = Math.min(4.2, Math.max(2.2, reach() + 0.3));
    var fs = Math.max(0.85, size / 700), band = Math.round(28 * fs), R = size / 2 - band, cx = size / 2, cy = cx, k = R / lim;
    var X = function (v) { return cx + v * k; }, Y = function (v) { return cy - v * k; };
    pts = []; labs = []; dots = []; var beads = [];
    x.clearRect(0, 0, size, size);
    x.fillStyle = '#fff'; x.fillRect(0, 0, size, size);
    var face = function (weight, px) { x.font = weight + ' ' + Math.round(px * fs) + 'px "Source Sans 3", sans-serif'; };
    x.textAlign = 'center'; x.textBaseline = 'middle';
    // the frame: a side per region, cut on the diagonals
    REGION.forEach(function (r) {
      x.save(); x.translate(cx, cy); x.rotate(-r[2]);
      x.fillStyle = r[1]; x.beginPath(); x.moveTo(R, -R); x.lineTo(size / 2, -size / 2); x.lineTo(size / 2, size / 2); x.lineTo(R, R); x.fill();
      x.translate(R + band / 2, 0); x.rotate(r[2] < 0 ? -Math.PI / 2 : Math.PI / 2);   // read upright along the foot
      x.fillStyle = '#fff'; face('600', 15); x.fillText(r[0], 0, 1); x.restore();
    });
    x.save(); x.beginPath(); x.rect(band, band, 2 * R, 2 * R); x.clip();
    // the octants, their borders and the rings in white, the disc of no MJO
    Object.keys(TINT).forEach(function (p) {
      var a = Math.PI + (p - 1) * Math.PI / 4, far = 2 * R;
      x.fillStyle = hexa(TINT[p], 0.17); x.beginPath(); x.moveTo(cx, cy);
      x.lineTo(cx + far * Math.cos(a), cy - far * Math.sin(a)); x.lineTo(cx + far * Math.cos(a + Math.PI / 4), cy - far * Math.sin(a + Math.PI / 4)); x.fill();
    });
    x.strokeStyle = '#fff'; x.lineWidth = 2.2;
    for (var oct = 0; oct < 4; oct++) { var oa = oct * Math.PI / 4, ox2 = 2 * R * Math.cos(oa), oy2 = 2 * R * Math.sin(oa); x.beginPath(); x.moveTo(cx - ox2, cy - oy2); x.lineTo(cx + ox2, cy + oy2); x.stroke(); }
    x.lineWidth = 1.6;
    for (var ring = 2; ring < 1.42 * lim; ring++) { x.beginPath(); x.arc(cx, cy, ring * k, 0, 2 * Math.PI); x.stroke(); }
    x.fillStyle = '#fff'; x.strokeStyle = '#6f6b64'; x.lineWidth = 1.3; x.beginPath(); x.arc(cx, cy, k, 0, 2 * Math.PI); x.fill(); x.stroke();
    // the phases on their badges
    face('700', 17);
    Object.keys(TINT).forEach(function (p) {
      var a = Math.PI + (p - 0.5) * Math.PI / 4, bx = X(0.87 * lim * Math.cos(a)), by = Y(0.87 * lim * Math.sin(a));
      x.fillStyle = TINT[p]; x.beginPath(); x.arc(bx, by, 14 * fs, 0, 2 * Math.PI); x.fill();
      x.fillStyle = p % 2 ? '#fff' : '#1c1c1a'; x.fillText(p, bx, by + 1);
    });
    face('400', 14); x.fillStyle = '#6f6b64'; x.textAlign = 'left'; x.textBaseline = 'bottom';
    for (var am = 1; am < lim; am++) x.fillText(am, X(am) + 3, cy - 2);
    x.textAlign = 'right'; x.textBaseline = 'top'; x.fillText(AX[S.idx][0], cx + R - 5, cy + 4);
    x.save(); x.translate(cx - 4, band + 5); x.rotate(-Math.PI / 2); x.textBaseline = 'bottom'; x.fillText(AX[S.idx][1], 0, 0); x.restore();
    x.restore();
    x.textAlign = 'center'; x.textBaseline = 'middle';

    // the observed track: the daily 00Z values of the last obsDays days (the archive is 12-hourly; the 12Z points
    // zigzag about the daily path), older points fainter, a label at each month's first point
    var o = D.obs;
    if (o && o.t.length) {
      var idx = []; for (var q = 0; q < o.t.length; q++) if (o.t[q].slice(11) === '00') idx.push(q);
      idx = idx.slice(-S.obsDays);
      var n = idx.length, lastMonth = '';
      var odn = function (q) { return o.dn && o.dn[q]; }, odd = function (q) { return o.dd && o.dd[q]; };
      var ox = function (q) { return X(clean1(o.r1[q], odn(q), odd(q))); }, oy = function (q) { return Y(clean2(o.r2[q], odn(q), odd(q))); };
      for (var i = 1; i < n; i++) {
        x.strokeStyle = 'rgba(40,40,40,' + (0.25 + 0.7 * i / n).toFixed(2) + ')'; x.lineWidth = 1.8;
        x.beginPath(); x.moveTo(ox(idx[i - 1]), oy(idx[i - 1])); x.lineTo(ox(idx[i]), oy(idx[i])); x.stroke();
      }
      for (var j = 0; j < n; j++) {
        var q2 = idx[j], px = ox(q2), py = oy(q2), mo = o.t[q2].slice(0, 7);
        pts.push({ x: px, y: py, s: 'Observed ' + fmtDate(o.t[q2]), r1: clean1(o.r1[q2], odn(q2), odd(q2)), r2: clean2(o.r2[q2], odn(q2), odd(q2)) });
        x.fillStyle = 'rgba(40,40,40,' + (0.35 + 0.65 * j / n).toFixed(2) + ')'; x.beginPath(); x.arc(px, py, 2.4, 0, 2 * Math.PI); x.fill();
        dots.push([px, py, 2.4]);
        if (j && mo !== lastMonth) labs.push({ x: px, y: py, s: new Date(o.t[q2] + ':00Z').toLocaleDateString('en-GB', { month: 'short', timeZone: 'UTC' }), col: '#444', dy: -11 });
        lastMonth = mo;
      }
      if (n) {
        var lq = idx[n - 1];
        x.fillStyle = '#111'; x.strokeStyle = '#fff'; x.lineWidth = 1.5; x.beginPath(); x.arc(ox(lq), oy(lq), 5.5, 0, 2 * Math.PI); x.fill(); x.stroke();
      }
    }

    // the models: members faint under the means; a numbered bead every 5 days on the mean, every 7 past day 15
    var step = S.horizon > 15 ? 7 : 5;
    MODELS.forEach(function (M) {
      var key = M[0], col = M[2], m = D.models[key]; if (!m || !S.on[key]) return;
      var dn = D.dn34, dd = D.ddmi, L = m.lead.length, last = L - 1;
      while (last > 0 && m.lead[last] > S.horizon + 0.01) last--;
      if (S.members) {
        x.strokeStyle = hexa(col, 0.11); x.lineWidth = 0.9;
        for (var mi = 0; mi < m.m1.length; mi++) {
          x.beginPath();
          for (var li = 0; li <= last; li++) { var a1 = m.m1[mi][li], a2 = m.m2[mi][li]; if (a1 == null) continue; var qx = X(clean1(a1, dn, dd)), qy = Y(clean2(a2, dn, dd)); li ? x.lineTo(qx, qy) : x.moveTo(qx, qy); }
          x.stroke();
        }
      }
      x.strokeStyle = col; x.lineWidth = 2.6; x.lineJoin = 'round'; x.beginPath();
      for (var li2 = 0; li2 <= last; li2++) { var bx = X(clean1(m.r1[li2], dn, dd)), by = Y(clean2(m.r2[li2], dn, dd)); li2 ? x.lineTo(bx, by) : x.moveTo(bx, by); }
      x.stroke();
      for (var li3 = 0; li3 <= last; li3++) {
        var ld = m.lead[li3], px2 = X(clean1(m.r1[li3], dn, dd)), py2 = Y(clean2(m.r2[li3], dn, dd));
        pts.push({ x: px2, y: py2, s: m.label + ' day ' + Math.round(ld) + ' · ' + fmtDate(m.t[li3]), r1: clean1(m.r1[li3], dn, dd), r2: clean2(m.r2[li3], dn, dd) });
        // a run whose days fall at half leads (12 UTC) carries the bead on the first one past it
        var bd = Math.floor(ld + 0.01);
        if (bd && bd % step === 0 && (!li3 || Math.floor(m.lead[li3 - 1] + 0.01) < bd)) beads.push([px2, py2, String(bd), col]);
        else if (li3 === last) { x.fillStyle = col; x.beginPath(); x.arc(px2, py2, 4, 0, 2 * Math.PI); x.fill(); }
      }
    });
    // the beads over every track, the latest day on top
    beads.sort(function (a, b) { return a[2] - b[2]; });
    beads.forEach(function (b) {
      var r = 9.5 * fs; dots.push([b[0], b[1], r]);
      x.fillStyle = b[3]; x.strokeStyle = '#fff'; x.lineWidth = 1.6; x.beginPath(); x.arc(b[0], b[1], r, 0, 2 * Math.PI); x.fill(); x.stroke();
      face('700', 14); x.fillStyle = '#fff'; x.fillText(b[2], b[0], b[1] + 1);
    });
    place(x, fs);
  }
  // the largest amplitude on show: the observed days and each model's mean out to the horizon
  function reach() {
    var a = 0, o = D.obs;
    if (o) for (var q = Math.max(0, o.t.length - 2 * S.obsDays); q < o.t.length; q++) a = Math.max(a, Math.hypot(clean1(o.r1[q], o.dn && o.dn[q], o.dd && o.dd[q]), clean2(o.r2[q], o.dn && o.dn[q], o.dd && o.dd[q])));
    MODELS.forEach(function (M) {
      var m = D.models[M[0]]; if (!m || !S.on[M[0]]) return;
      for (var i = 0; i < m.lead.length && m.lead[i] <= S.horizon + 0.01; i++) a = Math.max(a, Math.hypot(clean1(m.r1[i], D.dn34, D.ddmi), clean2(m.r2[i], D.dn34, D.ddmi)));
    });
    return a;
  }
  function hexa(h, a) { var n = parseInt(h.slice(1), 16); return 'rgba(' + (n >> 16) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')'; }
  // the labels, drawn last so no line crosses them: each takes the first spot around its point (its own side, the
  // opposite one, beside, the corners, then a step further out) that is clear of the markers and of the labels placed
  // before it, or the spot that overlaps them least
  function place(x, fs) {
    var h = Math.round(14 * fs), boxes = dots.map(function (d) { return [d[0] - d[2], d[1] - d[2], 2 * d[2], 2 * d[2]]; });
    x.font = '600 ' + h + 'px "Source Sans 3", sans-serif'; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.lineWidth = 3; x.strokeStyle = 'rgba(255,255,255,0.9)';
    labs.forEach(function (l) {
      var w = x.measureText(l.s).width + 2, best = null, cost = Infinity;
      [1, 1.9].forEach(function (far) {
        var dy = l.dy * far, dx = w / 2 + 6 * far;
        [[0, dy], [0, -dy], [dx, 0], [-dx, 0], [dx, 0.8 * dy], [-dx, 0.8 * dy], [dx, -0.8 * dy], [-dx, -0.8 * dy]].forEach(function (o) {
          if (!cost) return;
          var b = [l.x + o[0] - w / 2, l.y + o[1] - h / 2, w, h], c = 0;
          boxes.forEach(function (q) {
            c += Math.max(0, Math.min(b[0] + b[2], q[0] + q[2]) - Math.max(b[0], q[0])) * Math.max(0, Math.min(b[1] + b[3], q[1] + q[3]) - Math.max(b[1], q[1]));
          });
          if (c < cost) { cost = c; best = b; }
        });
      });
      boxes.push(best);
      x.strokeText(l.s, best[0] + w / 2, best[1] + h / 2); x.fillStyle = l.col; x.fillText(l.s, best[0] + w / 2, best[1] + h / 2);
    });
  }

  // the controls
  var legend = document.getElementById('mm-legend');
  function controls() {
    legend.innerHTML = '';
    MODELS.forEach(function (M) {
      var m = D.models[M[0]], b = document.createElement('button'); b.type = 'button'; b.className = 'mm-tog' + (S.on[M[0]] && m ? ' on' : '');
      b.style.setProperty('--c', M[2]);
      b.innerHTML = '<i></i>' + M[1] + (m ? ' <small>' + m.n + ' members · init ' + m.init + '</small>' : ' <small>' + (M[3][S.idx] ? 'not published yet' : 'no ' + S.idx.toUpperCase() + ' for this model') + '</small>');
      if (!m) { b.disabled = true; } else { b.onclick = function () { S.on[M[0]] = !S.on[M[0]]; b.classList.toggle('on', S.on[M[0]]); draw(); }; }
      legend.appendChild(b);
    });
  }
  function seg(id, key, vals) {
    var el = document.getElementById(id); if (!el) return;
    el.querySelectorAll('button').forEach(function (b) {
      var v = b.dataset.v; v = v === '1' ? true : v === '0' ? false : isNaN(+v) ? v : +v;
      b.classList.toggle('on', S[key] === v);
      b.onclick = function () { S[key] = v; el.querySelectorAll('button').forEach(function (q) { q.classList.remove('on'); }); b.classList.add('on'); if (key === 'idx') { D = DS[v]; controls(); } draw(); note(); };
    });
  }
  function note() {
    var el = document.getElementById('mm-idx'); if (!el) return;
    var f = function (v) { return v == null ? '—' : (v > 0 ? '+' : '') + v.toFixed(2) + ' °C'; };
    if (S.idx === 'vpm') {
      el.textContent = 'Velocity-potential index (VPM): 200 hPa velocity potential with the 850 and 200 hPa winds, previous 120-day mean removed' +
        (!S.clean ? '.' : D.c ? '; ENSO removed: every track minus ΔNiño-3.4 × c (ΔNiño-3.4 ' + f(D.dn34) + ').' : '; its ENSO slope is not significant, so nothing is removed.');
      return;
    }
    el.textContent = !S.clean
      ? 'Standard index (' + (D.d && D.ddmi ? 'ENSO and IOD' : 'ENSO') + ' not removed): the wind-only RMM with the previous 120-day mean removed, the filter of the observed index on this site.'
      : D.d && D.ddmi
        ? 'ENSO and IOD removed: every track minus ΔNiño-3.4 × c and ΔDMI × d (ΔNiño-3.4 ' + f(D.dn34) + ', ΔDMI ' + f(D.ddmi) + '), the parts of the wind index tied to the changes of Niño-3.4 and of the Indian Ocean Dipole over the 120-day filter window.'
        : 'ENSO removed: every track minus ΔNiño-3.4 × c (ΔNiño-3.4 ' + f(D.dn34) + '), the part of the wind index tied to the Niño-3.4 change over the 120-day filter window' + (D.ddmi === 0 ? '; the IOD term applies from June to December.' : '.');
  }
  cv.addEventListener('pointermove', function (e) {
    var r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, best = null, bd = 144;
    for (var i = 0; i < pts.length; i++) { var d = (pts[i].x - mx) * (pts[i].x - mx) + (pts[i].y - my) * (pts[i].y - my); if (d < bd) { bd = d; best = pts[i]; } }
    if (!best) { tip.hidden = true; return; }
    var amp = Math.hypot(best.r1, best.r2), ph = Math.floor((((Math.atan2(best.r2, best.r1) * 180 / Math.PI + 360) % 360 - 180 + 360) % 360) / 45) + 1;
    tip.textContent = best.s + ' · ' + AX[S.idx][0] + ' ' + best.r1.toFixed(2) + ', ' + AX[S.idx][1] + ' ' + best.r2.toFixed(2) + ' · amplitude ' + amp.toFixed(2) + (amp >= 1 ? ', phase ' + ph : ' (no MJO)');
    tip.hidden = false; tip.style.left = Math.min(mx + 12, r.width - tip.offsetWidth - 4) + 'px'; tip.style.top = (my + 14) + 'px';
  });
  cv.addEventListener('pointerleave', function () { tip.hidden = true; });

  function got(T, key, j) {
    if (j.models) { T.obs = j.obs; T.dn34 = j.dn34; T.c = j.c; T.ddmi = j.ddmi; T.d = j.d; Object.keys(j.models).forEach(function (k) { T.models[k] = j.models[k]; }); }
    else if (j.r1) T.models[key] = j;
  }
  var urls = {};
  MODELS.forEach(function (M) { ['rmm', 'vpm'].forEach(function (ix) { var u = M[3][ix]; if (u) { urls[u] = urls[u] || []; urls[u].push([ix, M[0]]); } }); });
  Promise.all(Object.keys(urls).map(function (u) {
    return fetch(u, { cache: 'no-cache' }).then(function (r) { return r.ok ? r.json() : null; }).catch(function () { return null; })
      .then(function (j) { if (j) urls[u].forEach(function (p) { got(DS[p[0]], p[1], j); }); });
  })).then(function () {
    if (!DS.rmm.c) { S.clean = false; var cb = document.querySelector('#mm-clean [data-v="1"]'); if (cb) cb.disabled = true; }
    if (!Object.keys(DS.vpm.models).length) { var vb = document.querySelector('#mm-idx-pick [data-v="vpm"]'); if (vb) vb.disabled = true; }
    controls(); seg('mm-idx-pick', 'idx', null); seg('mm-clean', 'clean', null); seg('mm-horizon', 'horizon', null); seg('mm-members', 'members', null); note(); draw();
  });
  if (window.ResizeObserver) new ResizeObserver(function () { draw(); }).observe(box); else addEventListener('resize', draw);
})();
"""

CSS = """
  #mjo-models .mm-ctl { display: flex; flex-wrap: wrap; gap: 0.5rem 1.4rem; align-items: center; margin: 0.6rem 0 0.8rem; font-size: 0.92rem; color: var(--muted); }
  #mjo-models .mm-ctl > span { display: inline-flex; align-items: center; gap: 0.3rem; flex-wrap: wrap; }
  #mjo-models .mm-tog { font: 500 0.875rem var(--sans); color: var(--ink2); background: #fff; border: 1px solid var(--edge); border-radius: 6px; cursor: pointer; }
  #mjo-models .mm-legend { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0 0 0.6rem; }
  #mjo-models .mm-tog { display: inline-flex; align-items: center; gap: 0.5rem; padding: 0.35rem 0.85rem 0.35rem 0.6rem; text-align: left; }
  #mjo-models .mm-tog i { width: 1.1rem; height: 0.3rem; border-radius: 2px; background: var(--c); opacity: 0.35; flex: none; }
  #mjo-models .mm-tog.on { border-color: var(--c); box-shadow: inset 0 0 0 1px var(--c); }
  #mjo-models .mm-tog.on i { opacity: 1; }
  #mjo-models .mm-tog small { display: block; font-weight: 400; font-size: 0.875rem; color: var(--muted); }
  #mjo-models .mm-tog:disabled { color: var(--muted); cursor: default; }
  #mjo-models .mm-box { position: relative; max-width: max(760px, calc(100vh - 280px)); margin: 0 auto; }
  #mjo-models canvas { display: block; width: 100%; border: 1px solid var(--rule); border-radius: 6px; touch-action: pan-y; }
  #mjo-models .mm-tip { position: absolute; pointer-events: none; background: rgba(28,28,26,0.92); color: #fff; font-size: 0.9rem; line-height: 1.35; padding: 0.3rem 0.5rem; border-radius: 4px; max-width: 18rem; }
  #mjo-models .mm-idx { color: var(--ink2); font-size: 0.92rem; margin: 0.6rem 0 0; max-width: 90ch; }
"""


def models_section() -> str:
    if not DATA.exists():
        return ""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    head = detail = ""
    try:
        from enso_rmm import ENSO_STRONG_DN34, status_sentence

        st = load_status()
        if st:
            head, detail = status_sentence(st)
        clean_first = bool(st and abs(st["dn34"]) >= ENSO_STRONG_DN34)
    except Exception as e:  # noqa: BLE001
        print(f"models_section: no status line ({type(e).__name__}: {e})", file=sys.stderr)
        st, clean_first = None, False
    clean_label = "ENSO + IOD removed" if st and st.get("ddmi") else "ENSO removed"
    return f"""
  <section id="mjo-models">
  {f'<p style="font-size:0.95rem;line-height:1.55;margin:0.4rem 0 0.6rem">{head}</p>' if head else ""}
  <div class="mm-legend" id="mm-legend"></div>
  <div class="mm-ctl">
    <span>Index <span class="mm-seg" id="mm-idx-pick"><button type="button" data-v="rmm">winds (RMM)</button><button type="button" data-v="vpm">velocity potential (VPM)</button></span></span>
    <span>Signal <span class="mm-seg" id="mm-clean"><button type="button" data-v="0">standard</button><button type="button" data-v="1">{clean_label}</button></span></span>
    <span>Horizon <span class="mm-seg" id="mm-horizon"><button type="button" data-v="15">15 days</button><button type="button" data-v="35">35 days</button><button type="button" data-v="46">46 days</button></span></span>
    <span>Members <span class="mm-seg" id="mm-members"><button type="button" data-v="0">off</button><button type="button" data-v="1">on</button></span></span>
  </div>
  <div class="mm-box" id="mm-box" data-clean="{1 if clean_first else 0}"><canvas id="mm-cv" role="img" aria-label="MJO phase diagram: observed track and the ensembles' forecast tracks"></canvas><div class="mm-tip" id="mm-tip" hidden></div></div>
  <p class="mm-idx" id="mm-idx"></p>
  <p style="color:var(--muted);font-size:0.95rem;line-height:1.55;margin:0.6rem 0 0">{detail}</p>
  <template id="about-models">
  <p class="chart-sources"> ECMWF AIFS-ENS and IFS-ENS open data, &copy;&nbsp;2026 ECMWF,
  source <a href="https://www.ecmwf.int">www.ecmwf.int</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC&nbsp;BY&nbsp;4.0</a>,
  modified; ECMWF does not accept any liability for errors or omissions in the data, their availability, or any loss or damage
  arising from their use. ECMWF AIFS-SUBS v0.1 (beta; model weights under CC&nbsp;BY&nbsp;4.0), run for this site from ECMWF
  open-data analyses and not an ECMWF forecast. NOAA GEFS (AWS open data). ECCC GEPS (MSC Datamart; Data Source: Environment and Climate Change Canada).
  ERA5 (ARCO), contains modified Copernicus Climate Change Service information 2026; NOAA OISST v2.1 and ERSST v6 (NOAA NCEI /
  PSL); ROMI (NOAA PSL / CPC OLR); the observed RMM, computed here from ERA5 (ARCO and WeatherBench2).
  Methods: RMM, Wheeler &amp; Hendon (2004, <i>Mon. Wea. Rev.</i> 132, 1917&ndash;1932,
  <a href="https://doi.org/10.1175/1520-0493(2004)132%3C1917:AARMMI%3E2.0.CO;2">doi:10.1175/1520-0493(2004)132&lt;1917:AARMMI&gt;2.0.CO;2</a>);
  VPM, Ventrice, Wheeler, Hendon, Schreck, Thorncroft &amp; Kiladis (2013, <i>Mon. Wea. Rev.</i> 141, 4197&ndash;4210,
  <a href="https://doi.org/10.1175/MWR-D-12-00327.1">doi:10.1175/MWR-D-12-00327.1</a>).</p>
  </template>
  <script>{SCRIPT}</script>
  </section>
"""
