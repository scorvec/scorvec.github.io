/* The El Niño monitor's sea-surface temperature maps, drawn in the browser from each record's daily fields.
   Data (scripts/sst/sst_sources.py tiles): assets/sst/data/sstmap.json lists every record's days, the packing and
   the colour ladders; assets/sst/maps/<record>/a<yyyymmdd>.webp is a day's anomaly and t<yyyymmdd>.webp its
   temperature on OISST's quarter-degree cells, the value's steps in the red and green bytes (0: none), north at the
   top, each with a half-resolution copy (_h) that phones and a running loop take. Coastlines: the verification
   maps' assets/verification/upper/coast.json.
   The page gives an empty <div id="dom-sstmap"> and calls SSTMap.show(field, record, less) when the stage shows it;
   less: another record, drawn as record minus it, or "none". A pointer names the value under it; + and −, a pinch,
   ctrl and the wheel or a double click zoom a map, and a drag pans one that is zoomed in. */
(function () {
  "use strict";
  var NINO = [["Niño-4", -5, 5, 160, 210, 1], ["Niño-3.4", -5, 5, 190, 240, 0], ["Niño-3", -5, 5, 210, 270, 1], ["Niño-1+2", -10, 0, 270, 280, 1]];
  var PAIR = [{ name: "Global, 65°S–65°N", x0: 0, x1: 360, y0: -65, y1: 65 }, { name: "Tropical Pacific, 120°E–70°W", x0: 120, x1: 290, y0: -30, y1: 30, boxes: true }];
  var BELT = [{ name: "Pacific, 120°E–60°W", x0: 120, x1: 300, y0: -30, y1: 30, boxes: true }, { name: "Atlantic and Indian Ocean, 60°W–120°E", x0: -60, x1: 120, y0: -30, y1: 30 }];
  var FIELDS = {
    anomaly: { name: "SST anomaly", tile: "a", ladder: "anom" },
    absolute: { name: "Sea-surface temperature", tile: "t", ladder: "abs" },
    relative: { name: "SST anomaly, global mean removed", tile: "a", ladder: "anom", less: [-90, 90] },
    tropical_rel: { name: "SST anomaly, tropical mean removed", tile: "a", ladder: "anom", less: [-20, 20], belt: true }
  };
  var RECORDS = ["oisst", "mur", "cmc", "ostia", "mw", "giops", "blend"], MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  var INK = "#191919", LINE = "#2b2b2b", EVERY = 200, AHEAD = 6, MAXZ = 8, ROOM = 120;   // ROOM: fields kept, in half-resolution ones (0.5 MB each)
  var index = null, tiles = new Map(), held = 0, coast = null, root, state = { field: "anomaly", a: "oisst", b: "none", day: null, playing: false }, timer = 0, drawn = 0, built = false, panels = [], wide = 0, queued = false;

  function $(id) { return document.getElementById(id); }
  function urls(rel) { return window.frameUrls ? window.frameUrls(rel) : ["/" + rel]; }
  function signed(v) { return (v < 0 ? "−" : "+") + Math.abs(v).toFixed(2); }
  function dated(d) { return +d.slice(8) + " " + MONTHS[+d.slice(5, 7) - 1] + " " + d.slice(0, 4); }
  function small() { return Math.min(window.innerWidth, window.innerHeight) <= 700; }

  // ---- data ---------------------------------------------------------------------------------------------------------
  function listing() {
    if (!index) {
      index = fetch("/assets/sst/data/sstmap.json?v=" + Math.floor(Date.now() / 6e5)).then(function (r) { return r.ok ? r.json() : null; }).catch(function () { return null; });
      index.then(function (d) { if (!d) index = null; else Object.keys(d.records).forEach(function (k) { d.records[k].days = Object.keys(d.records[k].of).sort(); }); });
    }
    return index;
  }
  // a day's field as steps (Uint16, 0: none), with its grid: { v, ny, nx, step, low, per, north, west }
  function tile(name, X, kind, day, half) {
    var key = [name, kind, day, half ? "h" : "f"].join("/"), hit = tiles.get(key), cost = half ? 1 : 4;
    if (hit) { tiles.delete(key); tiles.set(key, hit); return hit.p; }
    var rel = "assets/sst/maps/" + name + "/" + kind + day.replace(/-/g, "") + (half ? "_h" : "") + ".webp";
    var p = (async function () {
      var hosts = urls(rel), i, r, bmp = null;
      for (i = 0; i < hosts.length && !bmp; i++) {
        try {
          r = await fetch(hosts[i]);
          if (r.ok) bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        } catch (e) { bmp = null; }
      }
      if (!bmp) { if (tiles.get(key)) { tiles.delete(key); held -= cost; } return null; }
      var c = document.createElement("canvas"); c.width = bmp.width; c.height = bmp.height;
      var g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(bmp, 0, 0);
      var px = g.getImageData(0, 0, c.width, c.height).data, v = new Uint16Array(c.width * c.height), k;
      for (k = 0; k < v.length; k++) v[k] = px[4 * k] * 256 + px[4 * k + 1];
      return { v: v, ny: c.height, nx: c.width, step: X.grid.step * X.grid.nx / c.width, low: X.low[kind], per: X.per, north: X.grid.north, west: X.grid.west };
    })();
    tiles.set(key, { p: p, cost: cost }); held += cost;
    tiles.forEach(function (t, k) { if (held > ROOM && k !== key) { tiles.delete(k); held -= t.cost; } });   // the oldest go first
    return p;
  }
  function coastline() {
    if (!coast) {
      coast = (async function () {
        var hosts = urls("assets/verification/upper/coast.json"), i, r;
        for (i = 0; i < hosts.length; i++) { try { r = await fetch(hosts[i]); if (r.ok) return (await r.json()).coast; } catch (e) { /* the next host */ } }
        return null;
      })();
      coast.then(function (d) { if (!d) coast = null; });
    }
    return coast;
  }
  // the cosine-weighted mean of a field, in degrees, between two latitudes and (optionally) two longitudes
  function mean(t, y0, y1, x0, x1) {
    var s = 0, n = 0, j, i, lat, w, k, v, j0 = Math.max(0, Math.ceil((t.north - y1) / t.step - 0.5)), j1 = Math.min(t.ny - 1, Math.floor((t.north - y0) / t.step - 0.5));
    var i0 = x0 == null ? 0 : Math.ceil((x0 - t.west) / t.step - 0.5), i1 = x1 == null ? t.nx - 1 : Math.floor((x1 - t.west) / t.step - 0.5);
    for (j = j0; j <= j1; j++) {
      lat = t.north - (j + 0.5) * t.step; w = Math.cos(lat * Math.PI / 180);
      for (i = i0, k = j * t.nx + i0; i <= i1; i++, k++) { v = t.v[k]; if (v) { s += w * v; n += w; } }
    }
    return n ? (s / n - 1) / t.per + t.low : NaN;
  }
  // the same mean of one field less another, over the cells both have
  function meanOf(a, b, y0, y1, x0, x1) {
    if (!b) return mean(a, y0, y1, x0, x1);
    var s = 0, n = 0, j, i, w, k, j0 = Math.max(0, Math.ceil((a.north - y1) / a.step - 0.5)), j1 = Math.min(a.ny - 1, Math.floor((a.north - y0) / a.step - 0.5));
    var i0 = x0 == null ? 0 : Math.ceil((x0 - a.west) / a.step - 0.5), i1 = x1 == null ? a.nx - 1 : Math.floor((x1 - a.west) / a.step - 0.5);
    for (j = j0; j <= j1; j++) {
      w = Math.cos((a.north - (j + 0.5) * a.step) * Math.PI / 180);
      for (i = i0, k = j * a.nx + i0; i <= i1; i++, k++) if (a.v[k] && b.v[k]) { s += w * (a.v[k] - b.v[k]); n += w; }
    }
    return n ? s / n / a.per : NaN;
  }

  // ---- colours ------------------------------------------------------------------------------------------------------
  function rgba(hex) { var n = parseInt(hex.slice(1), 16); return (255 << 24 | (n & 255) << 16 | (n >> 8 & 255) << 8 | n >> 16 & 255) >>> 0; }
  // a colour for every count of steps from `first`: value = (count - zero) / per - shift
  function table(ladder, per, zero, shift, size) {
    var lut = new Uint32Array(size), lv = ladder.levels, cols = ladder.colours.map(rgba), under = rgba(ladder.under), over = rgba(ladder.over), k = 0, c, v;
    for (c = 0; c < size; c++) {
      v = (c - zero) / per - shift;
      while (k < lv.length && v >= lv[k] - 1e-9) k++;
      lut[c] = k === 0 ? under : k === lv.length ? over : cols[k - 1];
    }
    return lut;
  }

  // ---- the block ----------------------------------------------------------------------------------------------------
  function build() {
    root = $("dom-sstmap");
    root.innerHTML = '<p class="sm-title" id="sm-title"></p><p class="sm-sub" id="sm-sub"></p>' +
      '<div class="sm-play"><button type="button" class="pill" id="sm-play">Play</button>' +
      '<input type="range" id="sm-day" min="0" max="0" step="1" value="0" aria-label="Day"></div>' +
      '<div id="sm-panels"></div>' +
      '<div class="sm-key"><canvas id="sm-ramp" height="16"></canvas><div class="sm-ticks" id="sm-ticks"></div></div>' +
      '<p class="sm-read" id="sm-read"></p>';
    $("sm-play").addEventListener("click", function () { state.playing = !state.playing; $("sm-play").textContent = state.playing ? "Pause" : "Play"; if (state.playing) run(); else { clearTimeout(timer); draw(); } });
    $("sm-day").addEventListener("input", function () { state.day = state.days[+this.value]; draw(); });
    var again = 0;
    window.addEventListener("resize", function () {                        // the stage sends one after every render too
      clearTimeout(again); again = setTimeout(function () { if (root.offsetParent && root.clientWidth !== wide) draw(); }, 150);
    });
    built = true;
  }
  function layout(set) {
    var box = $("sm-panels");
    if (box.dataset.set === set.map(function (p) { return p.name; }).join("|")) return;
    box.dataset.set = set.map(function (p) { return p.name; }).join("|");
    box.innerHTML = "";
    box._tall = set.reduce(function (t, p) { return t + (p.y1 - p.y0) / (p.x1 - p.x0); }, 0);   // the maps' height per unit of width
    panels = set.map(function (p) {
      var f = document.createElement("figure"), o = { p: p, v: { x0: p.x0, y0: p.y0, w: p.x1 - p.x0 } };
      f.innerHTML = '<div class="sm-head"><figcaption></figcaption><div class="sm-zoom"><button type="button" aria-label="Zoom out" disabled>−</button>' +
        '<button type="button" aria-label="Zoom in">+</button></div></div><div class="sm-map"><canvas></canvas><div class="sm-tip" hidden></div></div>';
      f.querySelector("figcaption").textContent = p.name; box.appendChild(f);
      o.c = f.querySelector("canvas"); o.tip = f.querySelector(".sm-tip"); o.out = f.querySelectorAll("button")[0];
      f.querySelectorAll("button")[1].addEventListener("click", function () { zoomAt(o, 2, 0.5, 0.5); });
      o.out.addEventListener("click", function () { zoomAt(o, 0.5, 0.5, 0.5); });
      gestures(o);
      return o;
    });
  }
  // A map's view: its west and south edges and its width in degrees, inside the panel's own region (the global map
  // turns freely), no closer than MAXZ times; the height follows the panel's shape.
  function tall(o) { return (o.p.y1 - o.p.y0) / (o.p.x1 - o.p.x0); }
  function zoomed(o) { return o.v.w < o.p.x1 - o.p.x0 - 1e-6; }
  function setView(o, x0, y0, w) {
    var p = o.p, full = p.x1 - p.x0, was = zoomed(o);
    w = Math.max(full / MAXZ, Math.min(full, w));
    x0 = full >= 360 ? ((x0 + 180) % 360 + 360) % 360 - 180 : Math.max(p.x0, Math.min(p.x1 - w, x0));
    if (full >= 360 && w >= full) x0 = p.x0;
    o.v = { x0: x0, y0: Math.max(p.y0, Math.min(p.y1 - w * tall(o), y0)), w: w };
    o.out.disabled = !zoomed(o);
    o.c.style.touchAction = zoomed(o) ? "none" : "";                       // one finger pans a map that is zoomed in, else scrolls the page
    o.at = null; o.tip.hidden = true;
    if (small() && was !== zoomed(o)) draw();                              // a phone takes the full field once a map is zoomed in
    else if (!queued) { queued = true; requestAnimationFrame(function () { queued = false; if (state.shown) panels.forEach(function (q) { paint(q, state.shown, state.coast); }); }); }
  }
  // zoom by f, the point at fractions (fx, fy) of the map staying where it is
  function zoomAt(o, f, fx, fy) {
    var w = o.v.w, nw = Math.max((o.p.x1 - o.p.x0) / MAXZ, Math.min(o.p.x1 - o.p.x0, w / f)), k = tall(o);
    setView(o, o.v.x0 + fx * (w - nw), o.v.y0 + (1 - fy) * (w - nw) * k, nw);
  }
  // a pointer names the value under it; on a zoomed map a drag pans; two fingers pinch; ctrl and the wheel, or a double click, zoom
  function gestures(o) {
    var c = o.c, pts = new Map(), g = null;
    function frac(x, y) { var r = c.getBoundingClientRect(); return [(x - r.left) / r.width, (y - r.top) / r.height]; }
    function mid(a) { return a.length > 1 ? [(a[0][0] + a[1][0]) / 2, (a[0][1] + a[1][1]) / 2] : a[0]; }
    function start() { g = pts.size && (zoomed(o) || pts.size > 1) ? { v: o.v, at: new Map(pts) } : null; }
    c.addEventListener("wheel", function (ev) {
      if (!(ev.ctrlKey || ev.metaKey)) return;                             // a plain wheel scrolls the page
      ev.preventDefault(); var q = frac(ev.clientX, ev.clientY); zoomAt(o, Math.exp(-ev.deltaY / 150), q[0], q[1]);
    }, { passive: false });
    c.addEventListener("dblclick", function (ev) { var q = frac(ev.clientX, ev.clientY); zoomAt(o, ev.shiftKey ? 0.5 : 2, q[0], q[1]); });
    c.addEventListener("pointerdown", function (ev) {
      pts.set(ev.pointerId, [ev.clientX, ev.clientY]);
      if (zoomed(o) || pts.size > 1) { try { c.setPointerCapture(ev.pointerId); } catch (e) { /* a pointer already gone */ } }
      start();
      if (!g) { var q = frac(ev.clientX, ev.clientY); point(o, q[0], q[1]); }
    });
    c.addEventListener("pointermove", function (ev) {
      if (!g || !pts.has(ev.pointerId)) { if (!g && (ev.pointerType === "mouse" || pts.has(ev.pointerId))) { var q = frac(ev.clientX, ev.clientY); point(o, q[0], q[1]); } return; }
      pts.set(ev.pointerId, [ev.clientX, ev.clientY]);
      var ids = Array.from(pts.keys()).slice(0, 2), now = ids.map(function (id) { return pts.get(id); }), was = ids.map(function (id) { return g.at.get(id) || pts.get(id); });
      function dist(a) { return Math.max(1, Math.hypot(a[0][0] - a[1][0], a[0][1] - a[1][1])); }
      var w = g.v.w, full = o.p.x1 - o.p.x0, nw = Math.max(full / MAXZ, Math.min(full, now.length > 1 ? w * dist(was) / dist(now) : w)), k = tall(o);
      var f0 = frac.apply(null, mid(was)), f1 = frac.apply(null, mid(now));
      setView(o, g.v.x0 + f0[0] * w - f1[0] * nw, g.v.y0 + (1 - f0[1]) * w * k - (1 - f1[1]) * nw * k, nw);
    });
    function up(ev) { pts.delete(ev.pointerId); start(); }
    c.addEventListener("pointerup", up); c.addEventListener("pointercancel", up);
    c.addEventListener("pointerleave", function (ev) { if (ev.pointerType === "mouse") { o.at = null; o.tip.hidden = true; } });
  }
  // the value under the pointer, in a label beside it
  function point(o, fx, fy) {
    var s = state.shown; if (!s || fx < 0 || fx > 1 || fy < 0 || fy > 1) return;
    o.at = [fx, fy];
    var lon = o.v.x0 + fx * o.v.w, lat = o.v.y0 + (1 - fy) * o.v.w * tall(o), t = s.a;
    var i = Math.floor((((lon - t.west) % 360 + 360) % 360) / t.step), j = Math.floor((t.north - lat) / t.step), k = j * t.nx + i, v;
    if (j < 0 || j >= t.ny || !t.v[k] || (s.b && !s.b.v[k])) v = null;
    else v = s.b ? (t.v[k] - s.b.v[k]) / t.per - s.shift : (t.v[k] - 1) / t.per + t.low - s.shift;
    var e = ((lon % 360) + 360) % 360, where = Math.abs(lat).toFixed(1) + "°" + (lat < 0 ? "S" : "N") + ", " + (e > 180 ? (360 - e).toFixed(1) + "°W" : e.toFixed(1) + "°E");
    o.tip.innerHTML = "<b>" + (v == null ? "no value" : (s.signed ? signed(v) : v.toFixed(2)) + " °C") + "</b> " + where;
    o.tip.hidden = false;
    var w = o.c.clientWidth, h = o.c.clientHeight, x = fx * w, y = fy * h;
    o.tip.style.left = Math.max(0, Math.min(w - o.tip.offsetWidth, x > w / 2 ? x - o.tip.offsetWidth - 12 : x + 12)) + "px";
    o.tip.style.top = (y > 44 ? y - o.tip.offsetHeight - 8 : y + 18) + "px";
  }
  function paint(o, s, lines) {
    var c = o.c, x0 = o.v.x0, x1 = x0 + o.v.w, y0 = o.v.y0, y1 = y0 + o.v.w * tall(o);
    var dpr = Math.min(2, window.devicePixelRatio || 1), wide = c.parentNode.clientWidth, W = Math.max(2, Math.round(wide * dpr)), H = Math.max(2, Math.round(W * tall(o)));
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    var ctx = c.getContext("2d"), img = ctx.createImageData(W, H), out = new Uint32Array(img.data.buffer), t = s.a, b = s.b ? s.b.v : null, lut = s.lut, land = s.land;
    var col = new Int32Array(W), x, y, k, row, n = 0, va, vb;
    for (x = 0; x < W; x++) col[x] = Math.floor(((((x0 + (x + 0.5) / W * (x1 - x0) - t.west) % 360) + 360) % 360) / t.step) % t.nx;
    for (y = 0; y < H; y++) {
      row = Math.min(t.ny - 1, Math.max(0, Math.floor((t.north - (y1 - (y + 0.5) / H * (y1 - y0))) / t.step))) * t.nx;
      for (x = 0; x < W; x++, n++) {
        k = row + col[x]; va = t.v[k];
        if (!va) out[n] = land;
        else if (!b) out[n] = lut[va];
        else { vb = b[k]; out[n] = vb ? lut[va - vb + 65535] : land; }
      }
    }
    ctx.putImageData(img, 0, 0);
    var sx = W / (x1 - x0), sy = H / (y1 - y0), type = wide < 520 ? 12 : 14, taken = [];
    function px(lon, lat) { return [(lon - x0) * sx, (y1 - lat) * sy]; }
    if (window.Graticule) {
      var g = window.Graticule.of({ w: W / dpr, h: H / dpr, flat: true, every: wide < 520 && x1 - x0 > 300 ? 60 : 0, ll: function (u, v) { return [x0 + u * dpr / sx, y1 - v * dpr / sy]; },
        px: function (lon, lat) { return [(lon - x0) * sx / dpr, (y1 - lat) * sy / dpr]; } });
      ctx.save(); ctx.scale(dpr, dpr); window.Graticule.lines(ctx, g, { width: 0.8 }); window.Graticule.names(ctx, g, { size: type }); ctx.restore();
    }
    if (lines) {
      ctx.strokeStyle = LINE; ctx.lineWidth = 0.8 * dpr; ctx.lineJoin = "round"; ctx.beginPath();
      [-360, 0, 360].forEach(function (turn) {
        if (turn - 180 > x1 || turn + 180 < x0) return;
        lines.forEach(function (l) {
          var lon = l[0], lat = l[1], m;
          ctx.moveTo((lon / 100 + turn - x0) * sx, (y1 - lat / 100) * sy);
          for (m = 2; m < l.length; m += 2) { lon += l[m]; lat += l[m + 1]; ctx.lineTo((lon / 100 + turn - x0) * sx, (y1 - lat / 100) * sy); }
        });
      });
      ctx.stroke();
    }
    if (o.p.boxes) {
      ctx.font = "600 " + Math.round(type * dpr) + "px 'Source Sans 3', system-ui, sans-serif"; ctx.textAlign = "center"; ctx.lineJoin = "round";
      NINO.forEach(function (q) {
        var a = px(q[3], q[2]), z = px(q[4], q[1]);
        ctx.strokeStyle = "#141414"; ctx.lineWidth = (q[0] === "Niño-3.4" ? 2.2 : 1.3) * dpr; ctx.strokeRect(a[0], a[1], z[0] - a[0], z[1] - a[1]);
      });
      NINO.slice().sort(function (q, r) { return q[5] - r[5]; }).forEach(function (q) {   // a name only where it has room: Niño-3.4 first
        var a = px(q[3], q[2]), z = px(q[4], q[1]);
        var tx = q[0] === "Niño-4" ? (a[0] + px(190, 0)[0]) / 2 : q[0] === "Niño-3" ? px(255, 0)[0] : (a[0] + z[0]) / 2, ty = q[5] ? z[1] + (type + 2) * dpr : a[1] - 6 * dpr;
        var half = ctx.measureText(q[0]).width / 2 + 3 * dpr, box = [tx - half, ty - type * dpr, tx + half, ty + 4 * dpr];
        if (box[0] < 0 || box[2] > W || box[1] < 0 || box[3] > H || taken.some(function (u) { return box[0] < u[2] && box[2] > u[0] && box[1] < u[3] && box[3] > u[1]; })) return;
        taken.push(box);
        ctx.lineWidth = 3 * dpr; ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.strokeText(q[0], tx, ty); ctx.fillStyle = INK; ctx.fillText(q[0], tx, ty);
      });
    }
  }
  function key(ladder) {
    var c = $("sm-ramp"), wide = Math.min(560, c.parentNode.clientWidth - 44), dpr = Math.min(2, window.devicePixelRatio || 1), cols = [ladder.under].concat(ladder.colours, [ladder.over]), n = cols.length;
    c.style.width = wide + "px"; c.width = Math.round(wide * dpr); c.height = Math.round(16 * dpr);
    var ctx = c.getContext("2d"), w = c.width / n;
    cols.forEach(function (h, i) { ctx.fillStyle = h; ctx.fillRect(Math.floor(i * w), 0, Math.ceil(w), c.height); });
    // the names that fit: zero, the two ends, then the rest from the middle outwards
    function spot(t) { var at = ladder.levels.indexOf(t); return 100 * ((at < 0 ? (ladder.levels.length - 1) / 2 : at) + 1) / n; }   // 0 may sit inside the neutral step
    var all = ladder.ticks.slice(), mid = (all[0] + all[all.length - 1]) / 2, kept = [], gap = 100 * 30 / wide;
    all.sort(function (p, q) { return Math.abs(p - mid) - Math.abs(q - mid); });
    [all[0], all[all.length - 1], all[all.length - 2]].concat(all.slice(1, -2)).forEach(function (t) {
      if (t != null && kept.every(function (k) { return Math.abs(spot(k) - spot(t)) >= gap; })) kept.push(t);
    });
    $("sm-ticks").style.width = wide + "px";
    $("sm-ticks").innerHTML = kept.map(function (t) {
      return '<span style="left:' + spot(t).toFixed(2) + '%">' + (t < 0 ? "−" : "") + Math.abs(t) + "</span>";
    }).join("") + '<span class="sm-unit">°C</span>';
  }

  async function draw() {
    var turn = ++drawn, f = FIELDS[state.field], X = await listing();
    if (turn !== drawn) return;
    var A = X && X.records[state.a], B = state.b === "none" ? null : X && X.records[state.b];
    if (!A || (state.b !== "none" && !B)) { $("sm-title").textContent = "No fields for this record yet."; return; }
    var days = B ? A.days.filter(function (d) { return B.of[d]; }) : A.days;
    if (!days.length) { $("sm-title").textContent = A.name + " and " + B.name + " share no day."; return; }
    state.days = days;
    if (!state.day || days.indexOf(state.day) < 0) state.day = state.day && state.day < days[0] ? days[0] : days[days.length - 1];
    var day = state.day, half = (small() && !panels.some(zoomed)) || state.playing, got = await Promise.all([tile(state.a, X, f.tile, day, half), B ? tile(state.b, X, f.tile, day, half) : null, coastline()]);
    if (turn !== drawn) return;
    var a = got[0], b = got[1];
    if (!a || (B && !b)) { $("sm-title").textContent = "The field of " + dated(day) + " did not load."; return; }
    var ladder = X.ladders[B ? "diff" : f.ladder], shift = f.less ? meanOf(a, b, f.less[0], f.less[1]) : 0;
    var lut = b ? table(ladder, a.per, 65535, shift, 131071) : table(ladder, a.per, 1 - a.low * a.per, shift, 65536);
    state.shown = { a: a, b: b, lut: lut, land: rgba(X.ladders.land), shift: shift, signed: !!b || f.tile === "a" };
    layout(f.belt ? BELT : PAIR);
    // on a wide screen the maps take the width that lets both, the key and the slider fit the window's height
    var box = $("sm-panels"), room = window.innerHeight - 400;
    wide = root.clientWidth;
    box.style.maxWidth = wide >= 700 ? Math.max(560, Math.round(room / box._tall)) + "px" : "";
    state.coast = got[2];
    panels.forEach(function (o) { paint(o, state.shown, state.coast); if (o.at) point(o, o.at[0], o.at[1]); });
    key(ladder);
    $("sm-title").textContent = f.name + ", " + A.name + (B ? " minus " + B.name : "") + ", " + dated(day);
    $("sm-sub").textContent = B ? "Brown: " + A.name + " is the warmer of the two. Purple: the cooler. Grey: land, ice, or no value in one of them."
      : A.source + (f.tile === "a" ? ", against " + A.against : "") + (f.less ? ", less the day’s " + (f.belt ? "20°S–20°N" : "global") + " mean" : "");
    var n34 = meanOf(a, b, -5, 5, 190, 240), trop = meanOf(a, b, -20, 20), rows;
    if (b) rows = [["Niño-3.4", signed(n34)], ["Tropics, 20°S–20°N", signed(trop)]];
    else if (f.tile === "t") rows = [["Niño-3.4", n34.toFixed(2)], ["Tropics, 20°S–20°N", trop.toFixed(2)]];
    else rows = [["Niño-3.4 anomaly", signed(n34)], ["Tropical mean, 20°S–20°N", signed(trop)], ["Niño-3.4 less the tropical mean", signed(n34 - trop)]];
    $("sm-read").innerHTML = rows.map(function (r) { return "<span>" + r[0] + " <b>" + r[1] + " °C</b></span>"; }).join("");
    var s = $("sm-day"); s.max = days.length - 1; s.value = days.indexOf(day);
    s.setAttribute("aria-valuetext", dated(day));
    for (var k = 1; k <= (state.playing ? AHEAD : 1); k++) {                // the days a loop shows next
      var next = days[(days.indexOf(day) + k) % days.length];
      tile(state.a, X, f.tile, next, half); if (B) tile(state.b, X, f.tile, next, half);
    }
  }
  function run() {
    clearTimeout(timer);
    if (!state.playing || !root.offsetParent) { state.playing = false; $("sm-play").textContent = "Play"; return; }
    var t0 = Date.now();
    state.day = state.days[(state.days.indexOf(state.day) + 1) % state.days.length];
    draw().then(function () { timer = setTimeout(run, Math.max(0, EVERY - (Date.now() - t0))); });
  }
  function show(field, record, less) {
    if (!$("dom-sstmap")) return;
    if (!built) build();
    state.field = FIELDS[field] ? field : "anomaly";
    state.a = RECORDS.indexOf(record) >= 0 ? record : "oisst";
    state.b = RECORDS.indexOf(less) >= 0 && less !== state.a ? less : "none";
    draw();
  }
  window.SSTMap = { show: show };
})();
