/* The wave compass (stratosphere.html#compass), from assets/sst/data/wave_compass_<model>.json (scripts/strat/
   wave_compass.py): the 500 hPa wave-k along 55-65N on a polar map, the normal standing wave, this run's anomaly and
   the two added, day by day, and a sentence on what the pair means for the 100 hPa heat flux. The page's guide
   (guides/stratosphere.html#compass) draws the schematic of why a leaning wave carries heat north, through
   WaveCompass.schematic().
   A coefficient c means a height |c| cos(k lon + arg c) along the band, lon east from 0 E: its ridge is at -arg(c)/k.
   The expected flux is the ERA5 fit a + b 2 Re(N A*) + c |A|^2 averaged over the members, which is
   a + b 2|N||mean A| cos(offset) + c mean|A|^2. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg", D2R = Math.PI / 180;
  var LABEL = { aifs: "AIFS-ENS", ifs: "IFS-ENS", gefs: "GEFS", geps: "GEPS" };
  var docs = {}, coast = null;
  var st = { model: null, k: 1, day: null, timer: null, lean: 40, size: 1.5 };
  var $ = function (id) { return document.getElementById(id); };
  var hour = function () { return new Date().toISOString().slice(0, 13); };
  var getJSON = function (url) { return fetch(url).then(function (r) { return r.ok ? r.json() : null; }).catch(function () { return null; }); };

  // complex numbers as [re, im]
  var cx = {
    add: function (a, b) { return [a[0] + b[0], a[1] + b[1]]; },
    sub: function (a, b) { return [a[0] - b[0], a[1] - b[1]]; },
    abs: function (a) { return Math.hypot(a[0], a[1]); },
    arg: function (a) { return Math.atan2(a[1], a[0]); }
  };
  var wrap = function (d, p) { p = p || 360; return ((d % p) + p + p / 2) % p - p / 2; };   // into (-p/2, p/2]
  var ridge = function (c, k) { return wrap(-cx.arg(c) / D2R / k, 360 / k); };              // deg E of the first ridge
  var fmt = function (v, n) { return v.toFixed(n === undefined ? 0 : n); };
  function el(tag, attrs, parent, text) {
    var e = document.createElementNS(NS, tag);
    for (var a in attrs) e.setAttribute(a, attrs[a]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  // ── the run's state on the chosen day ────────────────────────────────────────────────────────────────────────────
  function state(doc, k, day) {
    var w = doc.waves[String(k)], N = w.normal[day], mean = [0, 0], a2 = 0, n = w.members[day].length;
    var members = w.members[day].map(function (m) {
      var A = cx.sub(m, N); mean = cx.add(mean, A); a2 += A[0] * A[0] + A[1] * A[1]; return cx.add(N, A);
    });
    mean = [mean[0] / n, mean[1] / n]; a2 /= n;
    var off = Math.abs(wrap((cx.arg(mean) - cx.arg(N)) / D2R)), e = w.era5, f = e.fit;
    var flux = e.linked ? Math.max(0, f.a + f.b * 2 * cx.abs(N) * cx.abs(mean) * Math.cos(off * D2R) + f.c * a2) : null;
    var p = w.p_anomaly[day];
    return { N: N, A: mean, T: cx.add(N, mean), members: members, off: off, era5: e, agree: p !== null && p < 0.05, flux: flux };
  }

  // ── the polar map ────────────────────────────────────────────────────────────────────────────────────────────────
  var MAP = 440, C = MAP / 2, RIM = 186, EDGE = 20;
  var rad = function (lat) { return (90 - lat) / (90 - EDGE) * RIM; };
  var xy = function (lon, r) { return [C + r * Math.sin(lon * D2R), C + r * Math.cos(lon * D2R)]; };   // 0 E at the bottom, 90 E right
  var SCALE = { 1: 0.22, 2: 0.26 };   // px per metre of height: a ridge pulls the 60N contour this far poleward
  function coastPath() {
    if (!coast) return "";
    var L = coast.layers.coast, q = L.q, d = [];
    L.lines.forEach(function (ln) {
      var x = ln[0], y = ln[1], pen = false;
      for (var i = 0; i < ln.length / 2; i++) {
        if (i) { x += ln[2 * i]; y += ln[2 * i + 1]; }
        var lat = y / q;
        if (lat < EDGE) { pen = false; continue; }
        var p = xy(x / q, rad(lat)); d.push((pen ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)); pen = true;
      }
    });
    return d.join("");
  }
  function contour(c, k, s) {
    var d = [];
    for (var lon = 0; lon <= 360; lon += 3) {
      var h = cx.abs(c) * Math.cos(k * lon * D2R + cx.arg(c)), p = xy(lon, rad(60) - s * h);
      d.push((lon ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1));
    }
    return d.join("") + "Z";
  }
  function drawMap(S, k) {
    var svg = $("wcMap"); svg.innerHTML = "";
    var s = SCALE[k], amax = 200;
    el("circle", { cx: C, cy: C, r: RIM, class: "wc-disc" }, svg);
    // the anomaly as shading on the 50-70N annulus: warm where it raises the heights, cool where it lowers them
    for (var lon = 0; lon < 360; lon += 5) {
      var h = cx.abs(S.A) * Math.cos(k * (lon + 2.5) * D2R + cx.arg(S.A)), o = Math.min(1, Math.abs(h) / amax);
      var a = xy(lon, rad(70)), b = xy(lon + 5, rad(70)), c = xy(lon + 5, rad(50)), d = xy(lon, rad(50));
      el("path", { d: "M" + a + "A" + rad(70) + " " + rad(70) + " 0 0 0 " + b + "L" + c + "A" + rad(50) + " " + rad(50) + " 0 0 1 " + d + "Z",
                   class: h > 0 ? "wc-warm" : "wc-cool", "fill-opacity": (S.agree ? 0.75 : 0.3) * o }, svg);
    }
    el("path", { d: coastPath(), class: "wc-coast" }, svg);
    [30, 60].forEach(function (la) { el("circle", { cx: C, cy: C, r: rad(la), class: "wc-grat" }, svg); });
    for (var m = 0; m < 360; m += 90) { var e = xy(m, RIM); el("line", { x1: C, y1: C, x2: e[0], y2: e[1], class: "wc-grat" }, svg); }
    [[0, "0°"], [90, "90°E"], [180, "180°"], [-90, "90°W"]].forEach(function (t) {
      var p = xy(t[0], RIM + 13);
      el("text", { x: p[0], y: p[1] + 4, class: "wc-tick", "text-anchor": "middle" }, svg, t[1]);
    });
    // every member's ridge as a tick on the rim, then the normal and this run's 60N contours with their ridge marks
    S.members.forEach(function (M) {
      for (var j = 0; j < k; j++) {
        var lon = ridge(M, k) + j * 360 / k, a = xy(lon, RIM - 9), b = xy(lon, RIM);
        el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "wc-member" }, svg);
      }
    });
    el("path", { d: contour(S.N, k, s), class: "wc-normal" }, svg);
    el("path", { d: contour(S.T, k, s), class: "wc-total" }, svg);
    [[S.N, "wc-mark-normal"], [S.T, "wc-mark-total"]].forEach(function (x) {
      for (var j = 0; j < k; j++) {
        var lon = ridge(x[0], k) + j * 360 / k, p = xy(lon, rad(60) - s * cx.abs(x[0]));
        el("circle", { cx: p[0], cy: p[1], r: 5.5, class: x[1] }, svg);
      }
    });
    el("circle", { cx: C, cy: C, r: RIM, class: "wc-rim" }, svg);
  }

  // ── the sentence ─────────────────────────────────────────────────────────────────────────────────────────────────
  function words(doc, S, k, day) {
    var e = S.era5, rel = cx.abs(S.T) / cx.abs(S.N), usual = e.mean;
    var size = rel >= 1.15 ? fmt(rel, 1) + " times its normal size" : rel <= 0.85 ? "only " + fmt(100 * rel) + "% of its normal size" : "about its normal size";
    var where = !S.agree ? "the members do not agree on where the departure from normal sits" :
      S.off < 60 ? "this run's departure sits on the normal ridges and builds the wave" :
      S.off > 120 ? "this run's departure sits on the normal troughs and works against the wave" : "this run's departure sits between the normal ridges and troughs and shifts the wave";
    var text = "Day " + day + ": wave " + k + " is " + size + ", and " + where + ".";
    if (S.flux !== null) text += " In past winters that has gone with " + (S.flux >= 1.15 * usual ? "more" : S.flux <= 0.85 * usual ? "less" : "about the usual") +
      " wave-" + k + " heat flux into the vortex over the next " + (e.lead_days[1] + 1) + " days: " + fmt(S.flux, 1) + " K m/s, usually " + fmt(usual, 1) + ".";
    $("wcSay").textContent = text;
  }

  // ── the lean schematic: air following a meander, coloured by its temperature ─────────────────────────────────────
  var parcels = null, anim = null;
  function leanFlux(lean, size) { return size * size * Math.sin(lean * D2R); }   // the two levels' amplitudes x sin(lean)
  function drawLean() {
    var svg = $("wcLean"); if (!svg) return; svg.innerHTML = "";
    var W = 520, H = 220, y0 = 110, amp = 26 * st.size, k = 2, lean = st.lean * D2R, g = 1.6;
    var X = function (x) { return 20 + x / (2 * Math.PI) * (W - 120); };
    // layer-mean height (500 and 100 hPa, the upper ridge `lean` west) sets the path; the thickness, the temperature
    var zbar = function (p) { return (Math.cos(k * p) + g * Math.cos(k * p + lean)) / (1 + g); };
    var temp = function (p) { return (g * Math.cos(k * p + lean) - Math.cos(k * p)) / (g + 1); };
    var d = [];
    for (var i = 0; i <= 200; i++) { var ph = i / 200 * 2 * Math.PI; d.push((i ? "L" : "M") + X(ph).toFixed(1) + " " + (y0 - amp * zbar(ph)).toFixed(1)); }
    for (i = 0; i < 100; i++) {
      var a = i / 100 * 2 * Math.PI, tv = temp(a + Math.PI / 100);
      el("rect", { x: X(a), y: 20, width: X(2 * Math.PI / 100) - X(0) + 0.6, height: H - 50, class: tv > 0 ? "wc-warm" : "wc-cool", "fill-opacity": Math.min(1, Math.abs(tv) * st.size / 1.6) * 0.5 }, svg);
    }
    el("path", { d: d.join(""), class: "wc-stream" }, svg);
    el("text", { x: 22, y: 16, class: "wc-tick" }, svg, "north ↑");
    el("text", { x: X(2 * Math.PI), y: 16, class: "wc-tick", "text-anchor": "end" }, svg, "east →");
    el("text", { x: X(Math.PI), y: H - 10, class: "wc-tick", "text-anchor": "middle" }, svg, "round 60°N; shading: the layer's temperature");
    // the heat carried north: the mean of (northward wind × temperature) along the band
    var f = leanFlux(st.lean, st.size), fx = W - 70, base = 160, full = 9;   // the largest size the slider gives, squared
    el("rect", { x: fx, y: 30, width: 34, height: base - 30, class: "wc-gauge" }, svg);
    var hgt = Math.max(-1, Math.min(1, f / full)) * (base - 40);
    el("rect", { x: fx, y: hgt > 0 ? base - hgt - 10 : base - 10, width: 34, height: Math.abs(hgt) + 0.5, class: hgt >= 0 ? "wc-warm" : "wc-cool" }, svg);
    el("text", { x: fx + 17, y: base + 14, class: "wc-tick", "text-anchor": "middle" }, svg, f >= 0 ? "heat north" : "heat south");
    parcels = { X: X, y0: y0, amp: amp, zbar: zbar, temp: temp, g: svg.appendChild(document.createElementNS(NS, "g")) };
    if (!anim && !matchMedia("(prefers-reduced-motion: reduce)").matches) anim = requestAnimationFrame(tick);
    else if (!anim) tick(0, true);
  }
  function tick(t, still) {
    anim = null;
    var P = parcels, svg = $("wcLean");
    if (!P || !svg || !svg.isConnected) return;
    P.g.innerHTML = "";
    for (var i = 0; i < 24; i++) {
      var ph = ((i / 24) * 2 * Math.PI + (still ? 0 : t / 2600)) % (2 * Math.PI), y = P.y0 - P.amp * P.zbar(ph), tv = P.temp(ph);
      var y2 = P.y0 - P.amp * P.zbar(ph + 0.12);
      el("line", { x1: P.X(ph), y1: y, x2: P.X(ph + 0.12), y2: y2, class: "wc-parcel " + (tv > 0 ? "wc-parcel-warm" : "wc-parcel-cool") }, P.g);
      el("circle", { cx: P.X(ph + 0.12), cy: y2, r: 4, class: tv > 0 ? "wc-parcel-warm" : "wc-parcel-cool" }, P.g);
    }
    if (!still) anim = requestAnimationFrame(tick);
  }

  // ── redraw and controls ──────────────────────────────────────────────────────────────────────────────────────────
  function redraw() {
    var doc = docs[st.model]; if (!doc) return;
    var S = state(doc, st.k, st.day);
    drawMap(S, st.k); words(doc, S, st.k, st.day);
    $("wcDay").value = st.day; $("wcDate").textContent = doc.valid[st.day].slice(0, 10);
  }
  function bestDay(doc, k) {
    var best = 1, top = -1;
    for (var d = 0; d <= Math.min(10, doc.valid.length - 1); d++) { var S = state(doc, k, d); if (S.flux !== null && S.flux > top) { top = S.flux; best = d; } }
    return best;
  }
  function bind() {
    if (bind.done) return; bind.done = true;
    $("wcDay").addEventListener("input", function () { st.day = +this.value; stop(); redraw(); });
    $("wcPlay").addEventListener("click", function () {
      if (st.timer) return stop();
      var doc = docs[st.model]; if (!doc) return;
      if (st.day >= doc.valid.length - 1) st.day = 0;
      this.textContent = "Pause"; this.setAttribute("aria-pressed", "true");
      st.timer = setInterval(function () { if (st.day >= doc.valid.length - 1) return stop(); st.day++; redraw(); }, 900);
    });
  }
  function schematic() {   // the guide's lean schematic and its two sliders
    var say = function () { $("wcLeanVal").textContent = leanText(); $("wcSizeVal").textContent = fmt(st.size, 1) + "×"; drawLean(); };
    $("wcLeanSlider").addEventListener("input", function () { st.lean = +this.value; say(); });
    $("wcSizeSlider").addEventListener("input", function () { st.size = +this.value; say(); });
    say();
  }
  function leanText() { return st.lean === 0 ? "upright" : fmt(Math.abs(st.lean)) + "° " + (st.lean > 0 ? "west" : "east"); }
  function stop() { if (st.timer) clearInterval(st.timer); st.timer = null; var b = $("wcPlay"); if (b) { b.textContent = "Play"; b.setAttribute("aria-pressed", "false"); } }

  function draw(sel) {
    var model = sel.b || "aifs", k = sel.a === "2" ? 2 : 1;
    bind(); stop();
    var fresh = model !== st.model || k !== st.k;
    st.model = model; st.k = k;
    var go = function () {
      var doc = docs[model];
      // without the ensemble's file the run's numbers, figures and day controls go
      [$("wcSay"), $("wcMap").closest(".wc-fig"), $("wcDay").closest(".wc-controls")].forEach(function (el) { el.style.display = doc ? "" : "none"; });
      if (!doc) { $("wcNote").textContent = "The " + LABEL[model] + " compass has not been published yet: it appears with that ensemble's next run."; return; }
      $("wcDay").max = doc.valid.length - 1;
      if (fresh || st.day === null || st.day >= doc.valid.length) st.day = bestDay(doc, k);
      $("wcNote").textContent = doc.label + " run of " + doc.init.slice(0, 10) + " " + doc.init.slice(11, 13) + "Z, " + doc.n_members +
        " members.";
      redraw();
    };
    var want = [];
    if (!docs[model]) want.push(getJSON("/assets/sst/data/wave_compass_" + model + ".json?v=" + hour()).then(function (d) { docs[model] = d; }));
    if (!coast) want.push(getJSON("/assets/models/geo_polar_coarse.json").then(function (d) { coast = d || { layers: { coast: { q: 1, lines: [] } } }; }));
    if (want.length) Promise.all(want).then(go); else go();
  }
  window.WaveCompass = { draw: draw, schematic: schematic };
})();
