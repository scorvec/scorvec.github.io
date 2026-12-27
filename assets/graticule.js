// Lines of latitude and longitude for the maps drawn in the browser, the look of scripts/lib/house.py graticule().
//   var g = Graticule.of({w, h, ll: (x, y) -> [lon, lat] or null, px: (lon, lat) -> [x, y] or null, flat: true where
//                         longitude runs on past 180 across the map, every: degrees apart (else from the view)});
//   Graticule.lines(ctx, g, {ink, width});          the lines, in the pixels of ll and px
//   Graticule.names(ctx, g, {ink, halo, occ});      their values at the map's edge; occ {hits(box), add(box)}: taken room
//   Graticule.leaflet(map, L, dark);                both, on a Leaflet map; dark: light lines for dark tiles
(function () {
  "use strict";
  var STEPS = [0.5, 1, 2, 5, 10, 20, 30];
  function step(span, most) { for (var i = 0; i < STEPS.length; i++) if (span / STEPS[i] <= most) return STEPS[i]; return 30; }

  function of(o) {
    var n = 24, lats = [], lons = [], i, j;
    for (j = 0; j <= n; j++) for (i = 0; i <= n; i++) {
      var q = o.ll(o.w * i / n, o.h * j / n);
      if (q && isFinite(q[0]) && isFinite(q[1]) && Math.abs(q[1]) <= 90) { lons.push(o.flat ? q[0] : (q[0] % 360 + 360) % 360); lats.push(q[1]); }
    }
    if (lats.length < 4) return { runs: [], w: o.w, h: o.h };
    var la0 = Math.min.apply(null, lats), la1 = Math.max.apply(null, lats), lo0, lo1;
    lons.sort(function (a, b) { return a - b; });
    lo0 = lons[0]; lo1 = lons[lons.length - 1];
    if (!o.flat) {                                                 // the longitudes seen: all but their widest gap
      var gap = lo0 + 360 - lo1, at = 0;
      for (i = 1; i < lons.length; i++) if (lons[i] - lons[i - 1] > gap) { gap = lons[i] - lons[i - 1]; at = i; }
      if (at) { lo1 = lons[at - 1] + 360; lo0 = lons[at]; }
      if (gap < 40) { lo0 = 0; lo1 = 359.9; }
    }
    var polar = !o.flat && lo1 - lo0 > 300 && Math.max(-la0, la1) > 80, few = Math.max(3, Math.min(7, o.h / 90)), dla, dlo;
    dla = o.every || (polar ? (la1 - la0 > 50 ? 20 : 10) : step(la1 - la0, few));
    dlo = o.every || (polar ? 30 : Math.max(dla, step(lo1 - lo0, Math.max(3, Math.min(12, o.w / 90)))));
    if (!polar) { la0 = Math.max(-90, la0 - dla); la1 = Math.min(90, la1 + dla); } else { la0 = Math.max(-80, la0 - dla); la1 = Math.min(80, la1 + dla); }
    if (lo1 - lo0 < 359) { lo0 -= dlo; lo1 += dlo; }
    var runs = [], v, t, r, m = 60;
    for (v = Math.ceil(la0 / dla) * dla; v <= la1; v += dla) {
      if (Math.abs(v) > 89) continue;
      for (r = [], t = 0; t <= 2 * m; t++) r.push(o.px(lo0 + (lo1 - lo0) * (lo1 - lo0 > 359 && !o.flat ? 360 / 359.9 : 1) * t / (2 * m), v));
      runs.push({ lat: true, name: name(v, "N", "S"), at: r });
    }
    for (v = Math.ceil(lo0 / dlo) * dlo; v <= lo1; v += dlo) {
      for (r = [], t = 0; t <= m; t++) r.push(o.px(v, la0 + (la1 - la0) * t / m));
      runs.push({ lat: false, name: name(((v + 180) % 360 + 360) % 360 - 180, "E", "W"), at: r });
    }
    return { runs: runs, w: o.w, h: o.h, polar: polar };
  }
  function name(v, up, down) { var a = Math.abs(v); return +a.toFixed(1) + "°" + (a === 0 || (a === 180 && up === "E") ? "" : v > 0 ? up : down); }

  function lines(ctx, g, s) {
    s = s || {};
    var far = 0.5 * Math.max(g.w, g.h), k = s.width || 1;
    ctx.save();
    ctx.strokeStyle = s.ink || "rgba(61,59,55,0.55)"; ctx.lineWidth = k; ctx.setLineDash([5 * k, 4 * k]); ctx.lineCap = "butt"; ctx.beginPath();
    g.runs.forEach(function (r) {
      var was = null;
      r.at.forEach(function (q) {
        if (q && !(isFinite(q[0]) && isFinite(q[1]))) q = null;
        if (q && was && Math.hypot(q[0] - was[0], q[1] - was[1]) < far) ctx.lineTo(q[0], q[1]); else if (q) ctx.moveTo(q[0], q[1]);
        was = q;
      });
    });
    ctx.stroke(); ctx.restore();
  }

  // where a line first shows from the left (a parallel) or from the foot (a meridian; its outer end on a polar map)
  function spot(g, r) {
    var best = null, w = g.w, h = g.h, i, a, b, t;
    function inside(p) { return p && p[0] >= 0 && p[0] <= w && p[1] >= 0 && p[1] <= h; }
    function take(p) { if (!best || (r.lat ? p[0] < best[0] : g.polar ? Math.hypot(p[0] - g.cx, p[1] - g.cy) > Math.hypot(best[0] - g.cx, best[1] - g.cy) : p[1] > best[1])) best = p; }
    for (i = 0; i < r.at.length; i++) {
      b = r.at[i]; if (inside(b)) take(b);
      if (a && b && inside(a) !== inside(b)) {                     // over the edge between two points: the place it crosses
        for (var lo = 0, hi = 1, n = 0, from = inside(a); n < 12; n++) { t = (lo + hi) / 2; if (inside([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]) === from) lo = t; else hi = t; }
        t = from ? lo : hi; take([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
      }
      a = b;
    }
    return best;
  }
  function names(ctx, g, s) {
    s = s || {};
    if (g.w < 260) return;
    var own = [], size = s.size || 13;
    if (g.polar) {                                                 // the pole: the middle of the innermost parallel
      var ring = g.runs.filter(function (r) { return r.lat; }).map(function (r) { return r.at.filter(Boolean); }).filter(function (p) { return p.length > 100; })
        .map(function (p) { var xs = p.map(function (q) { return q[0]; }), ys = p.map(function (q) { return q[1]; }), x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys); return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0]; })
        .sort(function (a, b) { return a[2] - b[2]; })[0] || [g.w / 2, g.h / 2];
      g.cx = ring[0]; g.cy = ring[1];
    }
    ctx.save();
    ctx.font = "500 " + size + "px 'Source Sans 3', Arial, sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.lineJoin = "round";
    g.runs.forEach(function (r) {
      var p = spot(g, r); if (!p) return;
      var tw = ctx.measureText(r.name).width, x = p[0] + 4, y = p[1] - size * 0.65;
      if (!r.lat && g.polar) {
        var d = Math.hypot(g.cx - p[0], g.cy - p[1]) || 1;
        x = p[0] + (g.cx - p[0]) / d * size * 1.4 - tw / 2; y = p[1] + (g.cy - p[1]) / d * size * 1.4;
      } else if (!r.lat && p[1] < g.h * 0.85) return;              // it leaves by a side
      var b = [x - 2, y - size * 0.6, x + tw + 2, y + size * 0.6];
      if (b[0] < 0 || b[2] > g.w || b[1] < 0 || b[3] > g.h) return;
      if ((s.occ && s.occ.hits(b)) || own.some(function (o) { return b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]; })) return;
      own.push(b); if (s.occ) s.occ.add(b);
      ctx.lineWidth = 3; ctx.strokeStyle = s.halo || "rgba(255,255,255,0.85)"; ctx.strokeText(r.name, x, y);
      ctx.fillStyle = s.ink || "#3d3b37"; ctx.fillText(r.name, x, y);
    });
    ctx.restore();
  }

  function leaflet(map, L, dark) {
    var pane = map.createPane("graticule"), cv = L.DomUtil.create("canvas", "leaflet-zoom-hide", pane), dpr = Math.min(window.devicePixelRatio || 1, 2);
    pane.style.zIndex = 250; pane.style.pointerEvents = "none";    // over the tiles, under the markers
    function draw() {
      var s = map.getSize(); if (!s.x || !s.y) return;
      L.DomUtil.setPosition(cv, map.containerPointToLayerPoint([0, 0]));
      cv.width = s.x * dpr; cv.height = s.y * dpr; cv.style.width = s.x + "px"; cv.style.height = s.y + "px";
      var ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      var g = of({ w: s.x, h: s.y, flat: true, ll: function (x, y) { var q = map.containerPointToLatLng([x, y]); return [q.lng, q.lat]; },
        px: function (lon, lat) { var q = map.latLngToContainerPoint([Math.max(-85, Math.min(85, lat)), lon]); return [q.x, q.y]; } });
      lines(ctx, g, dark && { ink: "rgba(255,255,255,0.3)" }); names(ctx, g, dark && { ink: "#d5d8de", halo: "rgba(0,0,0,0.7)" });
    }
    map.on("moveend zoomend resize viewreset", draw); map.whenReady(draw);
  }
  window.Graticule = { of: of, lines: lines, names: names, leaflet: leaflet };
})();
