/* The MJO page's phase diagram: every ensemble, run by run. Two views of a run: the Wheeler-Hendon wheel with the
   observed track and each ensemble's mean, and, by date, the members' amplitude and their share in each phase. Reads
   assets/mjo/runs_<index>.json (scripts/mjo/src/phase_runs.py). Every scale is set by the whole archive and not by the
   run on show, and every block has a fixed size, so stepping through the runs moves the tracks and nothing else. */
(function () {
  "use strict";
  var root = document.getElementById("mp");
  if (!root) return;
  // key, label, colour, the days a run may be older than the one the slider is on and still stand beside it
  var MODELS = [
    ["aifs", "AIFS-ENS", "#b4541f", 0],
    ["ifs", "IFS-ENS", "#1f4b6e", 0],
    ["gefs", "GEFS", "#3b88c4", 2.5],
    ["geps", "GEPS", "#2f7d4f", 4.5],
    ["aifssubs", "AIFS-SUBS", "#e07b00", 2.5]
  ];
  // the colours of the static wheels (scripts/lib/mjo_wheel.py): a hue per region, the lighter shade for the phase the
  // MJO enters it by, and the frame's side that names it
  var TINT = { 1: "#7d5fb0", 2: "#86b8e2", 3: "#2f76b8", 4: "#86c9a6", 5: "#2e8f62", 6: "#f1ba68", 7: "#d9822b", 8: "#b9a3d8" };
  var REGION = [
    ["Western Hemisphere and Africa", "#6a4f9c", Math.PI],
    ["Indian Ocean", "#2a6aa6", -Math.PI / 2],
    ["Maritime Continent", "#2a7f58", 0],
    ["Western Pacific", "#bf6f1f", Math.PI / 2]
  ];
  var INK = "#1c1c1a", MUTED = "#6f6b64", QUIET = "#d9d6cf", GRID = "#e6e3dc";
  var AXES = { rmm: ["RMM1", "RMM2"], vpm: ["VPM1", "VPM2"] };
  var DAY = 864e5, TRACK = 20, CLOSE = 1.8;   // observed days on the wheel; the amplitude at the close-up's edge
  var S = { ix: "rmm", clean: root.dataset.clean === "1", horizon: 15, spread: false, view: "wheel", close: false, at: -1, on: {} };
  MODELS.forEach(function (m) { S.on[m[0]] = true; });
  var ARC = {}, A = null, cycles = [], pts = [], timer = null;
  var $ = function (s) { return root.querySelector(s); };
  var cv = $("canvas"), box = $(".mp-plot"), x = cv.getContext("2d"), tip = $(".mp-tip"), slider = $("input[type=range]");

  function ms(t) { return Date.parse(t + ":00Z"); }
  function date(v, o) { return new Date(v).toLocaleDateString("en-GB", Object.assign({ timeZone: "UTC", day: "numeric", month: "short" }, o)); }
  function rgba(h, a) { var n = parseInt(h.slice(1), 16); return "rgba(" + (n >> 16) + "," + ((n >> 8) & 255) + "," + (n & 255) + "," + a + ")"; }
  function phase(a, b) { return Math.hypot(a, b) < 1 ? 0 : (Math.floor((Math.atan2(b, a) * 180 / Math.PI + 180) / 45) % 8) + 1; }

  // ---- the archive ---------------------------------------------------------------------------------------------- //
  function shift(dn, dd) {   // what the ENSO and IOD terms take out, or nothing
    if (!S.clean || !A.c || dn == null) return [0, 0];
    var d = A.d || [0, 0];
    return [dn * A.c[0] + (dd || 0) * d[0], dn * A.c[1] + (dd || 0) * d[1]];
  }
  function view(r) {   // one run in the index on show, in its own units
    var k = (S.clean ? "c" : "r") + S.ix;
    if (r[k]) return r[k];
    var s = shift(r.dn, r.dd), sp = (S.clean && r.clean) || r.raw;
    return (r[k] = {
      init: ms(r.init), n: r.n, t: r.t.map(ms),
      a: r.r1.map(function (v) { return v / 100 - s[0]; }), b: r.r2.map(function (v) { return v / 100 - s[1]; }),
      cov: r.cov, q: sp.q, s: sp.s
    });
  }
  function run(key, at) {   // the ensemble's newest run at that time, unless it is too old to stand beside it
    var rs = A.runs[key] || [], age = MODELS.filter(function (m) { return m[0] === key; })[0][3], best = null;
    rs.forEach(function (r) { var i = ms(r.init); if (i <= at && at - i <= age * DAY) best = r; });
    return best && view(best);
  }
  function observed() {
    var k = S.clean ? "oc" : "or";
    return A[k] || (A[k] = A.obs.map(function (o) { var s = shift(o[3], o[4]); return { t: ms(o[0]), a: o[1] - s[0], b: o[2] - s[1] }; }));
  }
  // the archive's reach at this horizon: the wheel's edge and the amplitude's axis, the same for every run
  function scales() {
    var k = "lim" + S.clean + S.horizon;
    if (A[k]) return A[k];
    var far = 0, top = 2;
    observed().forEach(function (o) { var h = Math.hypot(o.a, o.b); far = Math.max(far, h); });
    top = Math.max(top, far);
    MODELS.forEach(function (m) {
      (A.runs[m[0]] || []).forEach(function (r) {
        var v = view(r);
        v.t.forEach(function (t, i) {
          if (t - v.init > S.horizon * DAY) return;
          far = Math.max(far, Math.hypot(v.a[i], v.b[i])); top = Math.max(top, v.q[3][i] / 100);
        });
      });
    });
    return (A[k] = { lim: Math.min(4.3, Math.max(2.3, far + 0.25)), top: Math.min(4.5, top + 0.15) });
  }

  // ---- drawing -------------------------------------------------------------------------------------------------- //
  function font(weight, px) { x.font = weight + " " + px + 'px "Source Sans 3", sans-serif'; }
  function text(s, px, py, align, base, colour) { x.textAlign = align; x.textBaseline = base; x.fillStyle = colour; x.fillText(s, px, py); }
  function path(p, close) { x.beginPath(); p.forEach(function (q, i) { i ? x.lineTo(q[0], q[1]) : x.moveTo(q[0], q[1]); }); if (close) x.closePath(); }
  function disc(px, py, r, fill, ring) { x.beginPath(); x.arc(px, py, r, 0, 2 * Math.PI); x.fillStyle = fill; x.fill(); if (ring) { x.strokeStyle = "#fff"; x.lineWidth = ring; x.stroke(); } }

  function wheel(size, lim) {
    var fs = Math.min(1.2, Math.max(0.85, size / 640)), band = Math.round(27 * fs), R = size / 2 - band, c = size / 2, k = R / lim;
    x.save(); x.beginPath(); x.rect(band, band, 2 * R, 2 * R); x.clip();
    var p, a, far = 2 * R;
    for (p = 1; p <= 8; p++) {
      a = Math.PI + (p - 1) * Math.PI / 4;
      x.fillStyle = rgba(TINT[p], 0.13);
      path([[c, c], [c + far * Math.cos(a), c - far * Math.sin(a)], [c + far * Math.cos(a + Math.PI / 4), c - far * Math.sin(a + Math.PI / 4)]]); x.fill();
    }
    x.strokeStyle = "#fff"; x.lineWidth = 2;
    for (p = 0; p < 4; p++) { a = p * Math.PI / 4; path([[c - far * Math.cos(a), c - far * Math.sin(a)], [c + far * Math.cos(a), c + far * Math.sin(a)]]); x.stroke(); }
    x.lineWidth = 1.5;
    for (p = 2; p < 1.42 * lim; p++) { x.beginPath(); x.arc(c, c, p * k, 0, 2 * Math.PI); x.stroke(); }
    x.beginPath(); x.arc(c, c, k, 0, 2 * Math.PI); x.fillStyle = "#fff"; x.fill(); x.strokeStyle = MUTED; x.lineWidth = 1.2; x.stroke();
    font(600, Math.round(15 * fs));
    for (p = 1; p <= 8; p++) {   // named in words along the edge: a number on the wheel is a day of the forecast
      a = Math.PI + (p - 0.5) * Math.PI / 4;
      var side = Math.abs(Math.cos(a)) > 0.8 ? Math.sign(Math.cos(a)) : 0;
      if (side) text("Phase " + p, c + side * (R - 9), c - 0.94 * R * Math.sin(a), side > 0 ? "right" : "left", "middle", MUTED);
      else text("Phase " + p, c + 0.94 * R * Math.cos(a), c - Math.sign(Math.sin(a)) * (R - 20), "center", "middle", MUTED);
    }
    font(400, 14);
    for (p = 1; p < lim - 0.2; p++) text(p, c + p * k + 3, c - 2, "left", "bottom", MUTED);
    text(AXES[S.ix][0], c + R - 5, c + 4, "right", "top", MUTED);
    x.save(); x.translate(c - 4, band + 5); x.rotate(-Math.PI / 2); text(AXES[S.ix][1], 0, 0, "right", "bottom", MUTED); x.restore();
    x.restore();
    REGION.forEach(function (r) {   // the frame, last: Safari strokes the outer rings past the clip; a side per region, cut on the diagonals
      x.save(); x.translate(c, c); x.rotate(-r[2]);
      x.fillStyle = r[1]; path([[R, -R], [c, -c], [c, c], [R, R]]); x.fill();
      x.translate(R + band / 2, 0); x.rotate(r[2] < 0 ? -Math.PI / 2 : Math.PI / 2);   // read upright along the foot
      font(600, Math.round(15 * fs)); text(r[0], 0, 1, "center", "middle", "#fff"); x.restore();
    });
    return { X: function (v) { return c + v * k; }, Y: function (v) { return c - v * k; }, k: k, band: band, R: R };
  }

  function tracks(W, at) {
    var end = at + S.horizon * DAY, step = S.horizon > 15 ? 7 : 5, beads = [];
    x.save(); x.beginPath(); x.rect(W.band, W.band, 2 * W.R, 2 * W.R); x.clip();
    // the observed days to the run, a point a day at 00 UTC and the run's own hour, older days fainter; then, dashed, what followed
    var past = [], next = [];
    observed().forEach(function (o) {
      var midnight = o.t % DAY === 0;
      if (o.t <= at && o.t > at - TRACK * DAY && (midnight || o.t === at)) past.push(o);
      if (o.t >= at && o.t <= end && (midnight || o.t === at)) next.push(o);
    });
    if (next.length > 1) {
      path(next.map(function (o) { return [W.X(o.a), W.Y(o.b)]; }));
      x.strokeStyle = INK; x.lineWidth = 2; x.setLineDash([6, 5]); x.stroke(); x.setLineDash([]);
    }
    past.forEach(function (o, i) {
      var px = W.X(o.a), py = W.Y(o.b), f = i / past.length;
      if (i) { path([[W.X(past[i - 1].a), W.Y(past[i - 1].b)], [px, py]]); x.strokeStyle = "rgba(28,28,26," + (0.18 + 0.75 * f) + ")"; x.lineWidth = 1.2 + 0.9 * f; x.stroke(); }
      disc(px, py, 2.2, "rgba(28,28,26," + (0.3 + 0.7 * f) + ")");
    });
    past.concat(next.slice(1)).forEach(function (o) { pts.push([W.X(o.a), W.Y(o.b), "Observed " + date(o.t), o.a, o.b]); });
    MODELS.forEach(function (m) {
      var r = S.on[m[0]] && run(m[0], at);
      if (!r) return;
      var line = [], prev = 0;
      r.t.forEach(function (t, i) {
        if (t < at - DAY / 2 || t > end) return;
        var p = [W.X(r.a[i]), W.Y(r.b[i])], d = Math.floor((t - at) / DAY + 0.01);
        line.push(p);
        pts.push([p[0], p[1], m[1] + " " + date(t), r.a[i], r.b[i]]);
        if (d > 0 && d % step === 0 && d !== prev) beads.push([p[0], p[1], d, m[2], r, i]);
        prev = d;
      });
      if (!line.length) return;
      x.lineJoin = x.lineCap = "round"; path(line);
      x.strokeStyle = "#fff"; x.lineWidth = 5; x.stroke(); x.strokeStyle = m[2]; x.lineWidth = 2.8; x.stroke();
    });
    beads.sort(function (p, q) { return p[2] - q[2]; });
    if (S.spread === true) beads.forEach(function (b) { ellipse(W, b); });
    beads.forEach(function (b) { disc(b[0], b[1], 4.5, b[3], 1.5); });
    days(W, beads);
    if (past.length) { var o = past[past.length - 1]; disc(W.X(o.a), W.Y(o.b), 6.5, INK, 1.6); }
    x.restore();
  }
  function days(W, beads) {   // the day beside each dot, on the first side that is free; left out where none is
    var taken = beads.map(function (b) { return [b[0] - 5, b[1] - 5, b[0] + 5, b[1] + 5]; });
    font(700, 15); x.lineJoin = "round";
    beads.forEach(function (b) {
      var w = x.measureText(b[2]).width, h = 13;
      [[8, -h / 2], [-8 - w, -h / 2], [-w / 2, -8 - h], [-w / 2, 8], [6, -7 - h], [-6 - w, -7 - h], [6, 7], [-6 - w, 7]].some(function (o) {
        var q = [b[0] + o[0], b[1] + o[1], b[0] + o[0] + w, b[1] + o[1] + h];
        if (taken.some(function (t) { return q[0] < t[2] && q[2] > t[0] && q[1] < t[3] && q[3] > t[1]; })) return false;
        taken.push(q);
        x.textAlign = "left"; x.textBaseline = "middle"; x.strokeStyle = "#fff"; x.lineWidth = 4; x.strokeText(b[2], q[0], q[1] + h / 2 + 1);
        x.fillStyle = b[3]; x.fillText(b[2], q[0], q[1] + h / 2 + 1);
        return true;
      });
    });
  }
  function ellipse(W, b) {   // holds half of the members, as of a bivariate normal with their covariance
    var c = b[4].cov, i = b[5], xx = c[0][i] / 100, yy = c[1][i] / 100, xy = c[2][i] / 100;
    var m = (xx + yy) / 2, d = Math.hypot((xx - yy) / 2, xy), f = Math.sqrt(2 * Math.LN2) * W.k;
    x.beginPath(); x.ellipse(b[0], b[1], f * Math.sqrt(m + d), f * Math.sqrt(Math.max(m - d, 0)), -0.5 * Math.atan2(2 * xy, xx - yy), 0, 2 * Math.PI);
    x.fillStyle = rgba(b[3], 0.09); x.fill(); x.strokeStyle = rgba(b[3], 0.6); x.lineWidth = 1.2; x.stroke();
  }

  function panels(L, T, w, h, at, top) {
    var back = Math.max(11, 0.36 * S.horizon), t0 = at - back * DAY, t1 = at + (S.horizon + 0.5) * DAY;
    var X = function (t) { return L + 26 + (w - 26) * (t - t0) / (t1 - t0); }, left = L + 26, right = L + w;
    var shown = MODELS.filter(function (m) { return S.on[m[0]]; }), obs = observed().filter(function (o) { return o.t >= t0 && o.t <= t1; });
    var foot = 22 + key(L, T + h, w), strip = 20, ha = Math.round((h - foot) * 0.36), y0 = T + 22, y1 = T + ha - 8;
    var Y = function (v) { return y1 - (y1 - y0) * Math.min(v, top) / top; };
    // the members' amplitude
    font(600, 15); text("Amplitude", left, T, "left", "top", INK);
    font(400, 14); text("median and middle half of the members", left + 76, T + 1, "left", "top", MUTED);
    x.fillStyle = rgba(QUIET, 0.45); x.fillRect(left, Y(1), right - left, y1 - Y(1));
    x.lineWidth = 1;
    for (var v = 0; v <= top; v++) {
      x.strokeStyle = GRID; path([[left, Y(v)], [right, Y(v)]]); x.stroke();
      text(v, left - 7, Y(v), "right", "middle", MUTED);
    }
    text("no MJO", left + 5, y1 - 4, "left", "bottom", MUTED);
    x.save(); x.beginPath(); x.rect(left, y0 - 4, right - left, y1 - y0 + 6); x.clip();
    shown.forEach(function (m) {
      var r = run(m[0], at); if (!r) return;
      var i = r.t.map(function (t, j) { return j; }).filter(function (j) { return r.t[j] >= at - DAY / 2 && r.t[j] <= t1; });
      var at1 = function (n) { return i.map(function (j) { return [X(r.t[j]), Y(r.q[n][j] / 100)]; }); };
      path(at1(1).concat(at1(3).reverse()), true); x.fillStyle = rgba(m[2], 0.13); x.fill();
      path(at1(2)); x.strokeStyle = m[2]; x.lineWidth = 2.4; x.stroke();
    });
    [true, false].forEach(function (before) {
      var o = obs.filter(function (p) { return before ? p.t <= at : p.t >= at; });
      if (o.length < 2) return;
      path(o.map(function (p) { return [X(p.t), Y(Math.hypot(p.a, p.b))]; }));
      x.strokeStyle = INK; x.lineWidth = 2.2; x.setLineDash(before ? [] : [6, 5]); x.stroke(); x.setLineDash([]);
    });
    x.restore();
    // the phase of each day: the observed one, then a row an ensemble
    var bar = X(t0 + DAY) - X(t0), gap = 9, ys = T + ha;
    var block = function (t, y, hh, colour) { var a = Math.max(left, X(t) - bar / 2), b = Math.min(right, X(t) + bar / 2); if (b > a) { x.fillStyle = colour; x.fillRect(a, y, Math.max(1, b - a - 0.7), hh); } };
    var days = obs.filter(function (o) { return o.t % DAY === 0; }), spell = 0;
    days.forEach(function (o, i) {
      var p = phase(o.a, o.b), q = days[i + 1];
      block(o.t, ys, strip, p ? TINT[p] : QUIET);
      if (!q || phase(q.a, q.b) !== p) {   // the phase once a spell, where it fits
        if (p && (i - spell + 1) * bar > 11) number(p, (X(days[spell].t) + X(o.t)) / 2, ys + strip / 2);
        spell = i + 1;
      }
    });
    var last = days.length ? X(days[days.length - 1].t) + bar / 2 : left;
    if (right - last > 125) { font(400, 14); text("observed phase", last + 7, ys + strip / 2 + 1, "left", "middle", MUTED); }
    var y = ys + strip + gap, hr = (T + h - foot - y - gap * (shown.length - 1)) / Math.max(1, shown.length);
    hr = Math.min(hr, 0.3 * h);
    shown.forEach(function (m) {
      var r = run(m[0], at), edge = X(at);
      font(600, 15); text(m[1], left, y + hr / 2 - 8, "left", "middle", m[2]);
      font(400, 14); text(r ? r.n + " members" : "no run", left, y + hr / 2 + 9, "left", "middle", MUTED);
      if (r) {
        r.t.forEach(function (t, j) {
          if (t <= at || t > t1 || t % DAY) return;
          var yy = y + hr, p, hh;
          block(t, y, hr, QUIET);
          for (p = 1; p <= 8; p++) { hh = hr * r.s[p - 1][j] / 100; if (hh) block(t, yy - hh, hh, TINT[p]); yy -= hh; }
        });
        for (var p = 1; p <= 8; p++) {   // each phase numbered once, on the day most members are in it
          var best = -1;
          r.t.forEach(function (t, j) { if (t > at && t <= t1 && t % DAY === 0 && (best < 0 || r.s[p - 1][j] > r.s[p - 1][best])) best = j; });
          if (best < 0 || hr * r.s[p - 1][best] / 100 < 15) continue;
          var under = 0; for (var q = 1; q < p; q++) under += r.s[q - 1][best];
          number(p, X(r.t[best]), y + hr - hr * (under + r.s[p - 1][best] / 2) / 100);
        }
      }
      x.strokeStyle = INK; x.lineWidth = 1.2; path([[edge, y], [edge, y + hr]]); x.stroke();
      y += hr + gap;
    });
    x.strokeStyle = INK; x.lineWidth = 1.2; path([[X(at), y0 - 4], [X(at), ys + strip]]); x.stroke();
    // the dates, on fixed calendar days so they slide with the axis
    var every = S.horizon > 15 ? 14 : 7, base = y - gap;
    font(400, 14);
    for (var t = Math.ceil(t0 / DAY) * DAY; t <= t1; t += DAY) {
      if (Math.round(t / DAY) % every) continue;
      x.strokeStyle = MUTED; path([[X(t), base], [X(t), base + 4]]); x.stroke();
      if (X(t) > left + 20 && X(t) < right - 18) text(date(t), X(t), base + 6, "center", "top", MUTED);
    }
  }
  function key(L, foot, w) {   // the phases' colours, by region, along the foot; returns the height it takes
    var cols = w > 640 ? 4 : 2, row = 24, rows = 4 / cols, names = [[8, 1, REGION[0][0]], [2, 3, REGION[1][0]], [4, 5, REGION[2][0]], [6, 7, REGION[3][0]]];
    if (cols === 2) names[0][2] = "W. Hem. and Africa";
    var wide = names.map(function (n) { font(400, 14); return 50 + x.measureText(n[2]).width; });
    var gap = cols === 4 ? (w - wide.reduce(function (a, b) { return a + b; })) / 3 : 0, at = L;
    names.forEach(function (n, i) {
      var px = cols === 4 ? at : L + (i % 2) * w / 2, py = foot - row * (rows - Math.floor(i / cols)) + 4;
      at += wide[i] + gap;
      [0, 1].forEach(function (j) { x.fillStyle = TINT[n[j]]; x.fillRect(px + 21 * j, py, 20, 18); number(n[j], px + 21 * j + 10, py + 9); });
      font(400, 14); text(n[2], px + 47, py + 10, "left", "middle", MUTED);
    });
    return row * rows + 10;
  }
  function number(p, px, py) { font(700, 14); text(p, px, py + 1, "center", "middle", p % 2 ? "#fff" : INK); }

  function draw() {
    var w = box.clientWidth;
    if (!w || !A || !cycles.length) return;
    var phone = root.clientWidth < 640, h = Math.max(phone ? 560 : 480, Math.min(820, window.innerHeight - 190)), wheels = S.view === "wheel";
    if (wheels) h = w = Math.min(w, h);
    var dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.width = w + "px"; cv.style.height = h + "px";
    }
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    x.fillStyle = "#fff"; x.fillRect(0, 0, w, h);
    var at = cycles[S.at], sc = scales();
    pts = [];
    if (wheels) tracks(wheel(w, S.close ? CLOSE : sc.lim), at); else panels(0, 0, w, h, at, sc.top);
  }

  // ---- controls ------------------------------------------------------------------------------------------------- //
  function pad(n) { return (n < 10 ? "0" : "") + n; }
  function stamp(t) { return date(t, { day: "2-digit" }) + " " + pad(new Date(t).getUTCHours()) + "Z"; }
  function labels() {
    var at = cycles[S.at];
    $(".mp-when").textContent = date(at, { weekday: "short", day: "2-digit" }) + ", " + pad(new Date(at).getUTCHours()) + " UTC";
    slider.value = S.at;
    $(".mp-prev").disabled = S.at === 0; $(".mp-next").disabled = S.at === cycles.length - 1;
    root.querySelectorAll(".mp-tog").forEach(function (b) {
      var r = run(b.dataset.k, at);
      b.classList.toggle("on", S.on[b.dataset.k]); b.setAttribute("aria-pressed", S.on[b.dataset.k]);
      b.querySelector("small").textContent = r ? stamp(r.init) : "no run";
    });
  }
  function go(i) { S.at = Math.max(0, Math.min(cycles.length - 1, i)); labels(); draw(); tip.hidden = true; }
  function stop() { clearInterval(timer); timer = null; $(".mp-play").textContent = "Play"; }
  function use(ix) {   // an index: its archive, fetched once, and the run nearest the one on show
    var had = A && cycles[S.at];
    S.ix = ix;
    return (ARC[ix] || (ARC[ix] = fetch("/assets/mjo/runs_" + ix + ".json", { cache: "no-cache" }).then(function (r) { if (!r.ok) throw r.status; return r.json(); }))).then(function (a) {
      if (S.ix !== ix) return;
      A = a; cycles = (a.runs.aifs || []).map(function (r) { return ms(r.init); });
      slider.max = cycles.length - 1;
      var i = cycles.length - 1;
      if (had) while (i > 0 && cycles[i] > had) i--;
      go(i);
    }).catch(function () { $(".mp-note").textContent = "The runs could not be loaded. Try again in a few minutes."; });
  }
  MODELS.forEach(function (m) {
    var b = document.createElement("button");
    b.type = "button"; b.className = "mp-tog"; b.dataset.k = m[0]; b.style.setProperty("--c", m[2]);
    b.innerHTML = "<i></i><span>" + m[1] + "<small></small></span>";
    b.onclick = function () { S.on[m[0]] = !S.on[m[0]]; labels(); draw(); };
    $(".mp-models").appendChild(b);
  });
  root.querySelectorAll(".mp-seg").forEach(function (g) {
    var name = g.dataset.k, bs = g.querySelectorAll("button");
    var val = function (b) { return name === "ix" || name === "view" ? b.dataset.v : name === "horizon" ? +b.dataset.v : b.dataset.v === "1"; };
    var mark = function () { bs.forEach(function (b) { b.classList.toggle("on", val(b) === S[name]); b.setAttribute("aria-pressed", val(b) === S[name]); }); root.dataset.view = S.view; };
    bs.forEach(function (b) { b.onclick = function () { S[name] = val(b); mark(); tip.hidden = true; if (name === "ix") { stop(); use(S.ix); } else if (A) { labels(); draw(); } }; });
    mark();
  });
  slider.oninput = function () { stop(); go(+slider.value); };
  $(".mp-prev").onclick = function () { stop(); go(S.at - 1); };
  $(".mp-next").onclick = function () { stop(); go(S.at + 1); };
  $(".mp-play").onclick = function () {
    if (timer) return stop();
    if (S.at === cycles.length - 1) go(0);
    $(".mp-play").textContent = "Pause";
    timer = setInterval(function () { if (!root.clientWidth || S.at >= cycles.length - 1) return stop(); go(S.at + 1); }, 450);
  };
  function point(e) {
    var b = cv.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top, best = null, near = e.pointerType === "touch" ? 700 : 144;
    pts.forEach(function (p) { var d = (p[0] - mx) * (p[0] - mx) + (p[1] - my) * (p[1] - my); if (d < near) { near = d; best = p; } });
    if (!best) { tip.hidden = true; return; }
    var ph = phase(best[3], best[4]);
    tip.textContent = best[2] + ": amplitude " + Math.hypot(best[3], best[4]).toFixed(2) + (ph ? ", phase " + ph : ", no MJO");
    tip.hidden = false;
    tip.style.left = cv.offsetLeft + Math.min(mx + 12, b.width - tip.offsetWidth - 4) + "px"; tip.style.top = cv.offsetTop + my + 14 + "px";
  }
  cv.addEventListener("pointermove", point); cv.addEventListener("pointerdown", point);
  cv.addEventListener("pointerleave", function (e) { if (e.pointerType !== "touch") tip.hidden = true; });
  if (window.ResizeObserver) new ResizeObserver(draw).observe(root); else addEventListener("resize", draw);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(draw);
  use("rmm");
})();
