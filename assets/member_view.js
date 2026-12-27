/* member_view.js - one member of an ensemble on its own, for the stratosphere page's "10 hPa height, every member"
   (#z10m/<model>/<range, or nothing>/one/<member>): its 10, 100 and 500 hPa heights, sea-level pressure and 2 m temperature on
   polar maps, a day at a time (a click on one enlarges it), its dripping paint (the polar-cap height at every level against time), and its zonal wind at 10 hPa,
   heat flux at 100 hPa, Arctic and North Atlantic Oscillations and polar-cap height at 700 hPa among the other members'.
   The maps are drawn here from files the member sheets' step writes beside the sheets (scripts/lib/member_detail.py),
   named after the run, so a file is never another run's. The series come from files of their own: a member is
   matched by name, and a series of another run is not drawn. */
(function () {
  "use strict";
  var MODELS = {
    aifs: { label: "AIFS-ENS", colour: "#b4541f", dir: "assets/sst/anim/", rid: "z10m_aifs", wind: "assets/sst/data/vortex_members_aifs.json", flux: "assets/sst/data/heatflux100.json" },
    ifs: { label: "IFS-ENS", colour: "#1f4b6e", dir: "assets/sst/anim/", rid: "z10m_ifs", wind: "assets/sst/data/vortex_members_ifs.json", flux: "assets/sst/data/ifs_heatflux100.json" },
    gefs: { label: "GEFS", colour: "#3b88c4", dir: "assets/sst/anim/", rid: "z10m_gefs", wind: "assets/sst/data/vortex_members_gefs.json", flux: "assets/sst/data/gefs_heatflux100.json" },
    geps: { label: "GEPS", colour: "#2f7d4f", dir: "assets/sst/anim/", rid: "z10m_geps", wind: "assets/sst/data/vortex_members_geps.json", flux: "assets/sst/data/geps_heatflux100.json" }
  };
  [["gefs", "gefs35"], ["geps", "geps35"], ["aifssubs", "aifssubs"]].forEach(function (m) {
    var base = MODELS[m[0]] || { label: "AIFS-SUBS", colour: "#b4541f" };
    MODELS[m[1]] = { label: base.label, colour: base.colour, dir: "assets/" + m[0] + "/anim/", rid: "z10m35_" + m[0],
                     wind: "assets/" + m[0] + "/data/" + m[0] + "_vortex_members.json", flux: "assets/" + m[0] + "/data/" + m[0] + "_heatflux100.json",
                     ao: m[0] === "aifssubs" ? null : "assets/" + m[0] + "/data/" + m[0] + "_ao_members.json" };   // else in the run's own file
  });
  Object.keys(MODELS).forEach(function (k) { MODELS[k].drip = MODELS[k].wind.replace(/[^/]+$/, k.replace("35", "") + "_drip_members.json"); });
  var LEVELS = [["10", "10 hPa height anomaly"], ["100", "100 hPa height anomaly"], ["500", "500 hPa height anomaly"], ["msl", "Sea-level pressure anomaly"], ["t2m", "2 m temperature anomaly"]];
  var FILL = ["#053061", "#124984", "#1f63a8", "#2f79b5", "#3f8ec0", "#5fa5cd", "#87beda", "#a7d0e4", "#c5dfec", "#dbeaf2", "#edf2f5", "#f9f0eb", "#fbe3d4", "#fbd0b9", "#f7b799", "#f09c7b", "#e17860", "#d25849", "#c13639", "#ae172a", "#8a0b25", "#67001f"];   // RdBu_r: ten steps each side of zero, and beyond
  var SMALL = 600, LARGE = 1200, SIZES = [1200, 600, 400, 280, 200], INK = "#1f1f1f", OTHER = "#8f8a80", MUTED = "#6f6b64", DAY = 864e5;
  var box = document.getElementById("z10-member"); if (!box) return;
  var PHONE = window.matchMedia("(max-width: 700px)");      // one large map over the small ones, the controls at the foot of the screen
  var key = null, run = null, member = null, lead = 0, timer = null, token = 0, big = null, runs = {}, planes = {}, asked = 0, resting = null, pace = 0.15;   // pace: ms a thousand pixels of a map take here

  // ── files ────────────────────────────────────────────────────────────────────────────────────────────────────
  function get(url) { return fetch(url).then(function (r) { if (!r.ok) throw new Error(r.status + " " + url); return r; }); }
  function frameFile(path) {                              // the frames hosts in their order (frames_root.js), then here
    var hosts = [window.FRAME_ROOT_STORE, window.FRAME_ROOT_CDN && window.FRAME_ROOT_CDN + "frames/", window.FRAME_ROOT_RAW, "/"].filter(Boolean);
    return hosts.reduce(function (p, h) { return p.catch(function () { return get(h + path); }); }, Promise.reject());
  }
  function json(path) { return get(path + "?h=" + new Date().toISOString().slice(0, 13)).then(function (r) { return r.json(); }); }
  function unpack(r) {
    return r.arrayBuffer().then(function (b) {
      var u = new Uint8Array(b);
      if (u[0] !== 0x1f || u[1] !== 0x8b) return b;       // a host that already unpacked it
      return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    });
  }
  function heights(R, level, name) {                      // name: a member's number in the list, or "normal"
    var g = R.doc.levels[level]; name = level + "_" + name;
    return R.fields[name] || (R.fields[name] = frameFile(R.dir + "_" + name + ".bin").then(unpack).then(function (b) {
      var q = new Int16Array(b), nx = g.lon, z = new Float32Array(q.length), v = 0;
      if (q.length !== R.doc.valid.length * g.lat[2] * nx) throw new Error("size");
      for (var i = 0; i < q.length; i++) { v = i % nx ? v + q[i] : q[i]; z[i] = v * g.pack + g.base; }
      return z;
    }).catch(function (e) { delete R.fields[name]; throw e; }));
  }
  function load(k) {
    var M = MODELS[k];
    if (runs[k]) return runs[k];
    runs[k] = json(M.dir + M.rid + "_manifest.json").then(function (man) {
      var dir = M.dir + M.rid + "/" + man.ver;
      return Promise.all([
        frameFile(dir + "_view.json").then(function (r) { return r.json(); }),
        json(M.wind).catch(function () { return null; }), json(M.flux).catch(function () { return null; }),
        M.ao ? json(M.ao).catch(function () { return null; }) : null, json(M.drip).catch(function () { return null; })
      ]).then(function (x) {
        var init = man.ver.slice(0, 4) + "-" + man.ver.slice(4, 6) + "-" + man.ver.slice(6, 8) + "T" + man.ver.slice(8, 10);
        var R = { M: M, dir: dir, doc: x[0], init: init, fields: {} };
        R.times = R.doc.valid.map(time);
        R.wind = x[1] && x[1].names && sameRun(x[1], init) ? series(x[1], x[1].u6010) : null;
        var h = x[2] && x[2].names && sameRun(x[2], init) ? x[2].hemispheres.nh : null;
        R.flux = h ? series(x[2], h.tot.members, h.tot.control) : null;
        ["ao", "nao"].forEach(function (q) {
          R[q] = R.doc[q] ? series({ names: R.doc.names.slice(1), valid: R.doc.valid }, R.doc[q])
            : x[3] && x[3][q] && sameRun(x[3], init) ? series(x[3], x[3][q]) : null;
        });
        R.drip = x[4] && sameRun(x[4], init) ? paintOf(x[4]) : null;
        R.cap = R.drip ? levelOf(x[4], 700) : null;
        return R;
      });
    });
    runs[k].catch(function () { delete runs[k]; });
    return runs[k];
  }
  function time(s) { return Date.parse(s.replace(" ", "T").slice(0, 16) + "Z"); }
  function sameRun(j, init) { return j.init.slice(0, 13) === init; }
  function series(j, rows, control) {
    var by = {}; j.names.forEach(function (n, i) { by[n] = rows[i]; });
    if (control && !by.Control) by.Control = control;
    var names = Object.keys(by), mean = j.valid.map(function (_, k) {
      var s = 0, n = 0; names.forEach(function (m) { var v = by[m][k]; if (v !== null) { s += v; n++; } }); return n ? s / n : null;
    });
    by.Mean = mean;
    return { t: j.valid.map(time), by: by, names: names };
  }

  function levelOf(j, hPa) {                              // one level of the dripping paint as a series, forecast days only
    var l = j.levels.indexOf(hPa);
    return l < 0 ? null : series(j, j.sd.map(function (m) { return m.map(function (row) { return row[l] === null ? null : row[l] / 100; }); }));
  }
  function paintOf(j) {                                   // the dripping paint: each member's days after the observed ones
    var by = {}, lev = j.levels.map(function (_, l) { return l; });
    j.names.forEach(function (n, i) { by[n] = j.tail.concat(j.sd[i]); });
    by.Mean = j.tail.concat(j.valid.map(function (_, k) { return lev.map(function (l) {
      var s = 0, n = 0; j.sd.forEach(function (m) { if (m[k][l] !== null) { s += m[k][l]; n++; } }); return n ? s / n : null; }); }));
    return { t: j.tail_valid.concat(j.valid).map(time), start: time(j.init), levels: j.levels, by: by };
  }

  // ── the map ──────────────────────────────────────────────────────────────────────────────────────────────────
  var TURN = -100 * Math.PI / 180, COS = Math.cos(TURN), SIN = Math.sin(TURN);   // the meridian at the foot of the map, 100 W; the coast's file has 0 E there
  function grid(g, south, N) {                            // each pixel's place among a level's cells
    var la = g.lat, nx = g.lon, k = [la.join(), nx, south, N].join("/");
    if (planes[k]) return planes[k];
    var tan = Math.tan((90 - south) * Math.PI / 360), dy = (la[1] - la[0]) / (la[2] - 1);
    var fy = new Float32Array(N * N), fx = new Float32Array(N * N);
    for (var j = 0; j < N; j++) for (var i = 0; i < N; i++) {
      var x = 2 * (i + 0.5) / N - 1, y = 1 - 2 * (j + 0.5) / N, r = Math.hypot(x, y), n = j * N + i;
      if (r > 1) { fy[n] = -1; continue; }
      fy[n] = (90 - Math.atan(r * tan) * 360 / Math.PI - la[0]) / dy;
      fx[n] = (((Math.atan2(x, -y) + TURN) / (2 * Math.PI) + 2) % 1) * nx;
    }
    return (planes[k] = { fy: fy, fx: fx });
  }
  function sample(z, at, ny, nx, G) {                     // cubic between the cells; rows past the pole come from across it
    var N2 = G.fy.length, out = new Float32Array(N2), P = 3, wx = nx + 2 * P, pad = new Float32Array((ny + 2 * P) * wx);
    for (var r = -P; r < ny + P; r++) for (var c = -P; c < nx + P; c++) {
      var q = r < 0 ? 0 : r > ny - 1 ? 2 * (ny - 1) - r : r, m = r > ny - 1 ? c + nx / 2 : c;
      pad[(r + P) * wx + c + P] = z[at + q * nx + (m + 2 * nx) % nx];
    }
    for (var n = 0; n < N2; n++) {
      var y = G.fy[n], x = G.fx[n]; if (y < 0) { out[n] = NaN; continue; }
      var r0 = Math.floor(y), c0 = Math.floor(x), t = y - r0, u = x - c0, o = (r0 - 1 + P) * wx + c0 - 1 + P, s = 0;
      var u0 = ((2 - u) * u - 1) * u / 2, u1 = ((3 * u - 5) * u * u + 2) / 2, u2 = ((4 - 3 * u) * u + 1) * u / 2, u3 = (u - 1) * u * u / 2;
      var t0 = ((2 - t) * t - 1) * t / 2, t1 = ((3 * t - 5) * t * t + 2) / 2, t2 = ((4 - 3 * t) * t + 1) * t / 2, t3 = (t - 1) * t * t / 2;
      s += t0 * (u0 * pad[o] + u1 * pad[o + 1] + u2 * pad[o + 2] + u3 * pad[o + 3]); o += wx;
      s += t1 * (u0 * pad[o] + u1 * pad[o + 1] + u2 * pad[o + 2] + u3 * pad[o + 3]); o += wx;
      s += t2 * (u0 * pad[o] + u1 * pad[o + 1] + u2 * pad[o + 2] + u3 * pad[o + 3]); o += wx;
      out[n] = s + t3 * (u0 * pad[o] + u1 * pad[o + 1] + u2 * pad[o + 2] + u3 * pad[o + 3]);
    }
    return out;
  }
  function contours(g, STEP, ctx, N) {                    // marching squares every few pixels
    var D = N > SMALL ? 6 : N < SMALL ? 2 : 4, q = [];
    ctx.beginPath();
    for (var j = 0; j + D < N; j += D) for (var i = 0; i + D < N; i += D) {
      var v = [g[j * N + i], g[j * N + i + D], g[(j + D) * N + i + D], g[(j + D) * N + i]];
      if (isNaN(v[0] + v[1] + v[2] + v[3])) continue;
      var lo = Math.min(v[0], v[1], v[2], v[3]), hi = Math.max(v[0], v[1], v[2], v[3]);
      for (var L = Math.ceil(lo / STEP) * STEP; L <= hi; L += STEP) {
        q.length = 0;
        [[i, j, 0, 1, D, 0], [i + D, j, 1, 2, 0, D], [i + D, j + D, 2, 3, -D, 0], [i, j + D, 3, 0, 0, -D]].forEach(function (e) {
          var a = v[e[2]], b = v[e[3]];
          if ((a < L) !== (b < L)) { var t = (L - a) / (b - a); q.push([e[0] + t * e[4], e[1] + t * e[5]]); }
        });
        for (var k = 0; k + 1 < q.length; k += 2) { ctx.moveTo(q[k][0], q[k][1]); ctx.lineTo(q[k + 1][0], q[k + 1][1]); }
      }
    }
    ctx.stroke();
  }
  function drawMap(R, level, z, normal, N) {
    var began = performance.now(), g = R.doc.levels[level], ny = g.lat[2], nx = g.lon, at = lead * ny * nx, la = g.lat, cv = $(".mv-" + level), G = grid(g, R.doc.south, N), fine = N < SMALL ? N / SMALL : Math.sqrt(N / SMALL);
    var a = new Float32Array(ny * nx), sum = 0, wt = 0;
    for (var j = 0; j < ny; j++) {
      var w = Math.cos((la[0] + j * (la[1] - la[0]) / (ny - 1)) * Math.PI / 180);
      for (var i = 0; i < nx; i++) { var d = z[at + j * nx + i] - normal[at + j * nx + i]; a[j * nx + i] = d; sum += w * d; wt += w; }
    }
    if (g.demean) for (i = 0; i < a.length; i++) a[i] -= sum / wt;      // as the sheets: less its own mean over the map
    var shade = sample(a, 0, ny, nx, G), ctx = cv.getContext("2d"), im = ctx.createImageData(N, N);
    if (cv.width !== N) cv.width = cv.height = N;
    for (i = 0; i < N * N; i++) {
      if (isNaN(shade[i])) continue;
      var c = RGB[Math.max(0, Math.min(21, Math.floor(shade[i] / g.shade) + 11))];
      im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = 255;
    }
    if (g.hide) for (i = 0; i < N * N; i++) {              // high ground: no sea-level pressure to speak of
      if (G.fy[i] >= 0 && g.hide[Math.min(ny - 1, Math.max(0, Math.round(G.fy[i]))) * nx + Math.round(G.fx[i]) % nx] === "1") { im.data[4 * i] = 217; im.data[4 * i + 1] = 214; im.data[4 * i + 2] = 208; }
    }
    ctx.clearRect(0, 0, N, N); ctx.putImageData(im, 0, 0);
    ctx.save(); ctx.beginPath(); ctx.arc(N / 2, N / 2, N / 2 - 1, 0, 7); ctx.clip();
    ctx.strokeStyle = "#5a5650"; ctx.lineWidth = 0.9 * fine * 2 / N;
    ctx.save(); ctx.setTransform(N / 2, 0, 0, N / 2, N / 2, N / 2); ctx.stroke(coast(R)); ctx.restore();
    var tan = Math.tan((90 - R.doc.south) * Math.PI / 360);
    Graticule.lines(ctx, Graticule.of({ w: N, h: N,
      ll: function (x, y) { var u = 2 * x / N - 1, v = 1 - 2 * y / N, r = Math.hypot(u, v); return r > 1 ? null : [(Math.atan2(u, -v) + TURN) * 180 / Math.PI, 90 - Math.atan(r * tan) * 360 / Math.PI]; },
      px: function (lon, lat) { var r = Math.tan((90 - lat) * Math.PI / 360) / tan, a = lon * Math.PI / 180 - TURN; return [N / 2 * (1 + r * Math.sin(a)), N / 2 * (1 + r * Math.cos(a))]; } }), { width: fine });
    ctx.strokeStyle = INK; ctx.lineWidth = 1.5 * fine; contours(sample(z, at, ny, nx, G), g.step, ctx, N);
    ctx.restore();
    ctx.strokeStyle = "#8a8a8a"; ctx.lineWidth = 1.5 * fine; ctx.beginPath(); ctx.arc(N / 2, N / 2, N / 2 - 1, 0, 7); ctx.stroke();
    pace += 0.3 * ((performance.now() - began) / (N * N / 1000) - pace);
  }
  function coast(R) {                                     // on a map from -1 to 1 each way
    if (R.coast) return R.coast;
    R.coast = new Path2D();
    R.doc.coast.forEach(function (s) { s.forEach(function (p, k) { R.coast[k ? "lineTo" : "moveTo"](p[0] * COS + p[1] * SIN, p[0] * SIN - p[1] * COS); }); });
    return R.coast;
  }
  var RGB = FILL.map(function (h) { return [1, 3, 5].map(function (i) { return parseInt(h.slice(i, i + 2), 16); }); });

  // ── the charts ───────────────────────────────────────────────────────────────────────────────────────────
  function fmt(t, hour) {
    var d = new Date(t), s = d.getUTCDate() + " " + "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ")[d.getUTCMonth()];
    return hour ? "Sun Mon Tue Wed Thu Fri Sat".split(" ")[d.getUTCDay()] + " " + s + " " + ("0" + d.getUTCHours()).slice(-2) + "Z" : s;
  }
  function chart(R, S, el, title, unit) {
    var W = Math.max(320, Math.min(560, el.clientWidth || 560)), H = 250, L = 48, B = 30, T = 34, X1 = W - 8, mine = S && S.by[R.doc.names[member]];
    if (!S || !mine) { el.innerHTML = '<p class="mv-none">' + title + ": " + (S ? "not available for this member." : "this run's values are not published yet.") + "</p>"; return; }
    var t0 = Math.min(R.times[0], S.t[0]), t1 = Math.max(R.times[R.times.length - 1], S.t[S.t.length - 1]), lo = 0, hi = 0;
    S.names.forEach(function (n) { S.by[n].forEach(function (v) { if (v !== null) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }); });
    var st = [1, 2, 5, 10, 20, 50, 100].filter(function (s) { return (hi - lo) / s <= 6; })[0] || 200;
    lo = Math.floor(lo / st) * st; hi = Math.ceil(hi / st) * st;
    function x(t) { return L + (t - t0) / (t1 - t0) * (X1 - L); }
    function y(v) { return T + (hi - v) / (hi - lo) * (H - B - T); }
    function path(row) { var up = true; return row.map(function (v, k) { if (v === null) { up = true; return ""; } var c = (up ? "M" : "L") + x(S.t[k]).toFixed(1) + " " + y(v).toFixed(1); up = false; return c; }).join(""); }
    var s = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + title + '"><text x="' + L + '" y="18" class="mv-t">' + title + (unit ? ", " + unit : "") + "</text>";
    for (var v = lo; v <= hi + 1e-6; v += st) s += '<line x1="' + L + '" x2="' + X1 + '" y1="' + y(v) + '" y2="' + y(v) + '" stroke="' + (v === 0 ? "#8a8680" : "#e6e3dc") + '" stroke-width="' + (v === 0 ? 1.5 : 1) + '"/><text x="' + (L - 7) + '" y="' + (y(v) + 5) + '" text-anchor="end">' + String(v).replace("-", "\u2212") + "</text>";
    var days = Math.round((t1 - t0) / DAY), every = (days > 20 ? 7 : 3) * (W < 430 ? 2 : 1);
    for (var d = 0; d <= days; d += every) { var td = t0 + d * DAY; s += '<text x="' + Math.max(L + 14, Math.min(X1 - 20, x(td))) + '" y="' + (H - 8) + '" text-anchor="middle">' + fmt(td) + "</text>"; }
    s += '<path d="' + S.names.map(function (n) { return path(S.by[n]); }).join("") + '" fill="none" stroke="' + OTHER + '" stroke-width="0.8" opacity="0.4"/>';
    if (member) s += '<path d="' + path(S.by.Mean) + '" fill="none" stroke="' + INK + '" stroke-width="2" stroke-dasharray="6 4"/>';
    s += '<path d="' + path(mine) + '" fill="none" stroke="' + R.M.colour + '" stroke-width="3.2"/>';
    s += '<line class="mv-now" x1="0" x2="0" y1="' + T + '" y2="' + (H - B) + '" stroke="' + INK + '" stroke-width="1.4"/></svg>';
    el.innerHTML = s; el._x = x; seek(R, el, W, function (px) { return t0 + (px - L) / (X1 - L) * (t1 - t0); });
  }
  function drip(R, el) {                                  // time across, pressure down on a log scale; shaded every 0.3 sd
    var D = R.drip, z = D && D.by[R.doc.names[member]], title = "Dripping paint: " + (el.clientWidth < 600 ? "" : "polar-cap ") + "height, 65\u201390\u00b0N";
    if (!z) { el.innerHTML = '<p class="mv-none">' + title + ": " + (D ? "not available for this member." : "this run's values are not published yet.") + "</p>"; return; }
    var W = Math.max(320, Math.min(1180, el.clientWidth || 1180)), H = W < 600 ? 300 : 340, L = 58, B = 30, T = 34, X1 = W - 8, w = Math.round(X1 - L), h = H - B - T;
    var t0 = D.t[0], t1 = D.t[D.t.length - 1], P = D.levels.map(Math.log), n = P.length, top = P[n - 1], cv = document.createElement("canvas"), ctx = cv.getContext("2d");
    function x(t) { return L + (t - t0) / (t1 - t0) * (X1 - L); }
    function y(p) { return T + (Math.log(p) - top) / (P[0] - top) * h; }
    cv.width = w; cv.height = h;
    var im = ctx.createImageData(w, h);
    for (var i = 0, k = 0; i < w; i++) {
      var t = t0 + (i + 0.5) / w * (t1 - t0); while (k < D.t.length - 2 && D.t[k + 1] < t) k++;
      var a = (t - D.t[k]) / (D.t[k + 1] - D.t[k]);
      for (var j = 0, l = n - 2; j < h; j++) {
        var q = top + (j + 0.5) / h * (P[0] - top); while (l > 0 && P[l] < q) l--;
        var b = (P[l] - q) / (P[l] - P[l + 1]), v = [z[k][l], z[k + 1][l], z[k][l + 1], z[k + 1][l + 1]];
        if (v.indexOf(null) >= 0) continue;
        var s = ((1 - b) * ((1 - a) * v[0] + a * v[1]) + b * ((1 - a) * v[2] + a * v[3])) / 100;
        var c = RGB[Math.max(0, Math.min(21, Math.floor(s / 0.3) + 11))], o = 4 * (j * w + i);
        im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255;
      }
    }
    ctx.putImageData(im, 0, 0);
    var g = '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + title + '"><text x="' + L + '" y="18" class="mv-t">' + title + "</text>" +
      '<image x="' + L + '" y="' + T + '" width="' + (X1 - L) + '" height="' + h + '" preserveAspectRatio="none" href="' + cv.toDataURL() + '"/>';
    [925, 500, 200, 100, 50, 20, 10, 5, 2, 1].forEach(function (p) { if (Math.log(p) >= top - 1e-6) g += '<line x1="' + (L - 5) + '" x2="' + L + '" y1="' + y(p) + '" y2="' + y(p) + '" stroke="' + MUTED + '"/><text x="' + (L - 9) + '" y="' + (y(p) + 5) + '" text-anchor="end">' + p + "</text>"; });
    var days = Math.round((t1 - t0) / DAY), every = W < 600 ? (days > 50 ? 21 : 14) : 7;
    for (var d = 0; d <= days; d += every) g += '<text x="' + Math.max(L + 14, Math.min(X1 - 20, x(t0 + d * DAY))) + '" y="' + (H - 8) + '" text-anchor="middle">' + fmt(t0 + d * DAY) + "</text>";
    g += '<line x1="' + x(D.start) + '" x2="' + x(D.start) + '" y1="' + T + '" y2="' + (H - B) + '" stroke="' + INK + '" stroke-width="2.2"/>' +
      '<text class="mv-on" x="' + (x(D.start) - 7) + '" y="' + (T + 18) + '" text-anchor="end">observed</text><text class="mv-on" x="' + (x(D.start) + 7) + '" y="' + (T + 18) + '">forecast</text>' +
      '<line class="mv-now" x1="0" x2="0" y1="' + T + '" y2="' + (H - B) + '" stroke="' + INK + '" stroke-width="1.6" stroke-dasharray="5 4"/></svg>';
    el.innerHTML = g; el._x = x; seek(R, el, W, function (px) { return t0 + (px - L) / (X1 - L) * (t1 - t0); });
  }
  function seek(R, el, W, at) {                           // a click on a chart moves the maps to the day nearest it
    el.firstChild.onclick = function (ev) {
      var r = this.getBoundingClientRect(), t = at((ev.clientX - r.left) / r.width * W), best = 0;
      R.times.forEach(function (u, k) { if (Math.abs(u - t) < Math.abs(R.times[best] - t)) best = k; });
      stop(); lead = best; paint();
    };
  }
  function value(S, name, t) {                            // a series' value nearest the map's time, within half a day
    if (!S || !S.by[name]) return null;
    var k = 0; S.t.forEach(function (u, i) { if (Math.abs(u - t) < Math.abs(S.t[k] - t)) k = i; });
    return Math.abs(S.t[k] - t) <= DAY / 2 ? S.by[name][k] : null;
  }

  // ── the block ────────────────────────────────────────────────────────────────────────────────────────────────
  function $(q) { return box.querySelector(q); }
  function build() {
    box.innerHTML = '<div class="mv-bar"><select class="mv-m" aria-label="Member"></select><button type="button" class="mv-prev" aria-label="Previous member">\u2190</button><button type="button" class="mv-next" aria-label="Next member">\u2192</button>' +
      '<button type="button" class="mv-play">Play</button><input type="range" class="mv-day" min="0" value="0" aria-label="Day of the forecast"><b class="mv-when"></b></div>' +
      '<p class="mv-now-text"></p><div class="mv-maps">' + LEVELS.map(function (l) {
        return '<figure class="mv-map' + l[0] + '"><b>' + l[1] + '</b><button type="button" class="mv-open" data-level="' + l[0] + '"><canvas class="mv-' + l[0] + '" width="' + SMALL + '" height="' + SMALL + '" role="img"></canvas></button><figcaption class="mv-key"><span></span><i></i><span></span></figcaption></figure>'; }).join("") + "</div>" +
      '<div class="mv-drip"></div><p class="mv-key mv-dkey"><span>\u22123</span><i></i><span>+3 standard deviations; red, a weak vortex</span></p>' +
      '<div class="mv-charts"><div class="mv-u"></div><div class="mv-f"></div><div class="mv-a"></div><div class="mv-n"></div><div class="mv-c"></div></div><p class="mv-legend"><i style="border-top:3px solid" class="mv-c1"></i><span class="mv-name"></span><i style="border-top:2px dashed ' + INK + '" class="mv-mean"></i><span class="mv-mean">ensemble mean</span><i style="border-top:1px solid ' + OTHER + '"></i>other members</p>';
    box.querySelectorAll(".mv-key i").forEach(function (e) { e.style.background = "linear-gradient(90deg," + FILL.map(function (c, i) { return c + " " + 100 * i / 22 + "% " + 100 * (i + 1) / 22 + "%"; }).join(",") + ")"; });
    box.querySelectorAll(".mv-open").forEach(function (b) { b.onclick = function () { enlarge(b.dataset.level === big ? null : b.dataset.level); }; });
    $(".mv-m").onchange = function () { pick(+this.value); };
    $(".mv-prev").onclick = function () { pick((member + run.doc.names.length - 1) % run.doc.names.length); };
    $(".mv-next").onclick = function () { pick((member + 1) % run.doc.names.length); };
    $(".mv-day").oninput = function () {                  // one drawing a frame at most, sharpened once the slider rests
      stop(); lead = +this.value; clearTimeout(resting); resting = setTimeout(paint, 160);
      if (!asked) asked = requestAnimationFrame(function () { asked = 0; paint(30); });
    };
    $(".mv-play").onclick = function () {
      if (timer) { stop(); return; }
      this.textContent = "Pause";
      timer = setInterval(function () { if (!box.offsetParent) { stop(); return; } lead = (lead + 1) % run.times.length; paint(200); }, 450);
    };
  }
  function enlarge(level) {                               // one map at the size of the window, the others under it; null: all alike
    big = level; layout(); paint();
    if (level) $(PHONE.matches ? ".mv-maps" : ".mv-bar").scrollIntoView({ block: "start" });
  }
  function layout() {
    $(".mv-maps").classList.toggle("mv-one", !!big);
    box.querySelectorAll(".mv-open").forEach(function (b) {
      var on = b.dataset.level === big; b.closest("figure").classList.toggle("mv-big", on);
      b.setAttribute("aria-expanded", on ? "true" : "false"); b.title = on ? "Back to the small map" : "Enlarge";
    });
  }
  box.addEventListener("keydown", function (e) { if (e.key === "Escape" && big) { e.stopPropagation(); enlarge(null); } });
  function stop() { if (timer) { clearTimeout(resting); resting = setTimeout(paint, 160); } clearInterval(timer); timer = null; var b = $(".mv-play"); if (b) b.textContent = "Play"; }
  function title(i) { var n = run.doc.names[i]; return i === 0 ? "Ensemble mean" : n === "Control" ? "Control" : "Member " + n; }
  function pick(i) {
    member = i; $(".mv-m").value = i;
    history.replaceState(null, "", location.hash.replace(/(\/one)(\/.*)?$/, "$1/" + encodeURIComponent(run.doc.names[i])));
    drip(run, $(".mv-drip")); $(".mv-dkey").hidden = !$(".mv-drip svg");
    chart(run, run.wind, $(".mv-u"), "Zonal wind, 60\u00b0N, 10 hPa", "m/s");
    chart(run, run.flux, $(".mv-f"), "Heat flux, 45\u201375\u00b0N, 100 hPa", "K m/s");
    chart(run, run.ao, $(".mv-a"), "Arctic Oscillation", "sd");
    chart(run, run.nao, $(".mv-n"), "North Atlantic Oscillation", "sd");
    chart(run, run.cap, $(".mv-c"), "Polar-cap height, 700 hPa (high: \u2212AO)", "sd");
    $(".mv-c1").style.color = run.M.colour; $(".mv-name").textContent = title(i);
    box.querySelectorAll(".mv-mean").forEach(function (e) { e.hidden = i === 0; });
    paint();
  }
  function seen(level) { var b = $(".mv-" + level).getBoundingClientRect(); return b.bottom > 0 && b.top < window.innerHeight; }
  function paint(budget) {                                // budget: ms for the maps in sight, drawn as large as it allows; none: every map in full, one after the other
    var R = run, i = member, my = ++token, name = R.doc.names[i], t = R.times[lead];
    $(".mv-day").value = lead;
    $(".mv-when").textContent = fmt(t, R.M.rid !== "z10m35_gefs") + ", day " + Math.max(Math.round((t - time(R.init + ":00")) / DAY) + (R.M.rid === "z10m35_gefs" ? 1 : 0), 0);
    var u = value(R.wind, name, t), f = value(R.flux, name, t), ao = value(R.ao, name, t), nao = value(R.nao, name, t), cap = value(R.cap, name, t), shape = R.doc.shapes[i] && R.doc.shapes[i][lead];
    function n(v, d) { return v.toFixed(d).replace("-", "\u2212"); }
    $(".mv-now-text").innerHTML = "<b>" + R.M.label + ", " + title(i).toLowerCase() + "</b>" + (shape ? " \u00b7 " + shape : "") + (u === null ? "" : " \u00b7 wind " + n(u, 0) + " m/s") + (f === null ? "" : " \u00b7 heat flux " + n(f, 0) + " K m/s") + (ao === null ? "" : " \u00b7 AO " + (ao > 0 ? "+" : "") + n(ao, 1)) + (nao === null ? "" : " \u00b7 NAO " + (nao > 0 ? "+" : "") + n(nao, 1)) + (cap === null ? "" : " \u00b7 700 hPa cap " + (cap > 0 ? "+" : "") + n(cap, 1));
    box.querySelectorAll(".mv-drip, .mv-u, .mv-f, .mv-a, .mv-n, .mv-c").forEach(function (el) { var l = el.querySelector(".mv-now"); if (l) { l.setAttribute("x1", el._x(t)); l.setAttribute("x2", el._x(t)); } });
    var shown = LEVELS.filter(function (l) { return R.doc.levels[l[0]]; }), sight = shown.filter(function (l) { return seen(l[0]); });
    function size(level) {
      var full = level === big && !PHONE.matches ? LARGE : SMALL;
      return !budget ? full : SIZES.filter(function (N) { return N <= full && N * N / 1000 * pace * sight.length <= budget; })[0] || SIZES[SIZES.length - 1];
    }
    (budget ? sight : sight.concat(shown.filter(function (l) { return sight.indexOf(l) < 0; }))).forEach(function (l) {
      var level = l[0];
      $(".mv-" + level).setAttribute("aria-label", title(i) + ", " + l[1] + ", " + fmt(t, true));
      Promise.all([heights(R, level, i), heights(R, level, "normal")]).then(function (z) {
        function draw() { if (my === token) drawMap(R, level, z[0], z[1], size(level)); }
        if (budget) draw(); else setTimeout(draw);
      },
        function () { if (my === token) $(".mv-now-text").textContent = "This member's maps could not be loaded; try again in a minute."; });
    });
  }
  var wide = 0, later = null;                             // the charts are drawn to the width they have
  window.addEventListener("resize", function () {
    clearTimeout(later);
    later = setTimeout(function () { if (key && box.offsetParent && member !== null && box.clientWidth !== wide) { wide = box.clientWidth; pick(member); } }, 200);
  });
  function modelKey(a, b) { return (a || "aifs") + (b === "35" && (a === "gefs" || a === "geps") ? "35" : ""); }

  window.MemberView = {
    // the stage shows the product: load the run (a click on a stamp needs its layout), and draw it when it is the view
    show: function (a, b, one) {
      var k = modelKey(a, b); stop();
      if (one && key !== k) { box.innerHTML = '<p class="mv-none">Loading\u2026</p>'; key = null; }
      load(k).then(function (R) {
        if (!one) return;
        if (key !== k) { build(); key = k; run = R; if (lead >= R.times.length) lead = 0;
          $(".mv-day").max = R.times.length - 1;
          LEVELS.forEach(function (l) {                   // a run without a level shows the other maps
            var g = R.doc.levels[l[0]], fig = $(".mv-map" + l[0]), end = g && fig.querySelectorAll(".mv-key span"); fig.hidden = !g; if (!g) return;
            end[0].textContent = "\u2212" + 10 * g.shade; end[1].textContent = "+" + 10 * g.shade + " " + (g.unit || "m");
          });
          if (big && !R.doc.levels[big]) big = null;
          layout();
          $(".mv-m").innerHTML = R.doc.names.map(function (n, i) { return '<option value="' + i + '">' + title(i) + "</option>"; }).join(""); }
        var want = decodeURIComponent((/\/one\/([^/]+)$/.exec(location.hash) || [])[1] || ""), i = R.doc.names.indexOf(want);
        pick(i >= 0 ? i : 1);
      }).catch(function () { if (one) box.innerHTML = '<p class="mv-none">This run\u2019s members are not published yet; they appear after the next run.</p>'; });
    },
    // a click on a stamp: true when it opened that member
    pick: function (a, b, x, y, frame) {
      var k = modelKey(a, b); if (!runs[k] || !(x >= 0)) return false;
      runs[k].then(function (r) { var c = r.doc.cells, i = Math.floor((y - c.y) / c.h) * c.cols + Math.floor((x - c.x) / c.w);
        if (y < c.y || x < c.x || x >= c.x + c.cols * c.w || !r.doc.names[i]) return;
        lead = Math.min(frame || 0, r.times.length - 1);
        location.hash = "#z10m/" + (a || "aifs") + "/" + (a === "gefs" || a === "geps" ? b || "15" : "") + "/one/" + encodeURIComponent(r.doc.names[i]); });
      return true;
    }
  };
})();
