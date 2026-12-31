// Forecast soundings at a station: the HRRR's columns over the lower 48 and southern Canada, the IFS control's and the
// GDPS's over South America. They are the tiles models.html and samerica-models.html open on a double-click
// (scripts/ecape/to_soundings.py: every 3rd or 4th grid column, all steps of a tile in one file behind a head of stream
// lengths), read here with Range requests for the one column and the steps asked for.
//
//   Forecast.at(la, lo) -> Promise<[run]>   the models whose area holds the point, newest run each; [] outside them all
//   run  = { name: "HRRR", init: Date, items: [{ fxx, t: Date, load() -> Promise<{P, H, T, D, U, V}> }] }
"use strict";
const Forecast = (() => {
  const D2R = Math.PI / 180;
  const MODELS = [
    { name: "HRRR", man: "/assets/models/hrrr.json", dir: "assets/models/data/hrrr/", box: [20, -135, 54, -60] },
    { name: "IFS control", man: "/assets/models/sa_ifs.json", dir: "assets/models/data/sa/ifs/", box: [-60, -95, 15, -30] },
    { name: "GDPS", man: "/assets/models/sa_gdps.json", dir: "assets/models/data/sa/gdps/", box: [-60, -95, 15, -30] },
  ];
  const manifests = {};                                     // url -> {at, p}: asked again after 10 minutes
  function manifest(url) {
    const have = manifests[url];
    if (have && Date.now() - have.at < 6e5) return have.p;
    const p = fetch(`${url}?v=${Math.floor(Date.now() / 6e5)}`).then(r => { if (!r.ok) throw new Error("http " + r.status); return r.json(); });
    manifests[url] = { at: Date.now(), p };
    p.catch(() => { delete manifests[url]; });
    return p;
  }
  // grid index of a point: the HRRR's Lambert conformal grid (one standard parallel, a sphere) or a latitude-longitude one
  function gridIJ(g, la, lo) {
    if (g.type !== "lcc") return [(((lo - g.lo1) % 360 + 540) % 360 - 180) / g.di, (la - g.la1) / g.dj];
    const n = Math.sin(g.lat1 * D2R), tan = a => Math.tan(Math.PI / 4 + a * D2R / 2);
    const RF = g.R * Math.cos(g.lat1 * D2R) * Math.pow(tan(g.lat1), n) / n;
    const xy = (a, b) => {
      const rho = RF / Math.pow(tan(a), n), th = n * (((b - g.lon0) % 360 + 540) % 360 - 180) * D2R;
      return [rho * Math.sin(th), -rho * Math.cos(th)];
    };
    const [x, y] = xy(la, lo), [x0, y0] = xy(g.la1, g.lo1);
    return [(x - x0) / g.dx, (y - y0) / g.dy];
  }
  function bytes(rel, sha, a, b) {
    return window.frameFetch(rel, sha, { init: { headers: { Range: `bytes=${a}-${b - 1}` } } }).then(async r => {
      const buf = await r.arrayBuffer();
      if (r.status !== 206) { if (buf.byteLength < b) throw new Error("short file"); return buf.slice(a, b); }
      if (buf.byteLength !== b - a) throw new Error("short range");
      return buf;
    });
  }
  const inflate = buf => new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer();
  // one column of a step's stream: residuals from the left neighbour (the first column's from the row above), low bytes
  // first and then the high ones, modulo 2^16
  function codes(raw, np, th, tw, jl, il) {
    const b = new Uint8Array(raw), n = b.length / 2, pl = th * tw, out = new Array(np);
    if (n !== np * pl) throw new Error("bad step");
    const at = k => b[k] | (b[n + k] << 8);
    for (let p = 0; p < np; p++) {
      let v = 0;
      for (let k = 0; k <= jl; k++) v += at(p * pl + k * tw);
      for (let k = 1; k <= il; k++) v += at(p * pl + jl * tw + k);
      v &= 65535;
      out[p] = p === 0 || v < 32768 ? v : v - 65536;        // the surface pressure is unsigned
    }
    return out;
  }
  // the codes as a profile: the surface, then the levels above it; heights from the virtual temperature, with the
  // file's own correction per level
  function profile(s, c, h) {
    const cf = (s.coef && s.coef[h]) || s, sc = s.sfc_scale, lv = s.lev_scale, ps = c[0] * sc[0];
    const o = { P: [ps], H: [c[1] * sc[1]], T: [c[2] * sc[2]], D: [c[3] * sc[3]], U: [c[4] * sc[4]], V: [c[5] * sc[5]] }, zc = [0];
    for (let k = 0; k < s.nlev - 1; k++) {
      const b = 6 + 5 * k, p = cf.A[k] + cf.B[k] * ps + c[b] * lv[0];
      if (!(p < o.P[o.P.length - 1])) continue;              // a level under the ground
      o.P.push(p); o.T.push(c[b + 1] * lv[1]); o.D.push(c[b + 2] * lv[2]); o.U.push(c[b + 3] * lv[3]); o.V.push(c[b + 4] * lv[4]);
      zc.push(cf.zc[k]);
    }
    const tv = i => {
      const e = 611.2 * Math.exp(17.67 * (o.D[i] - 273.15) / (o.D[i] - 29.65)), q = 0.622 * e / (o.P[i] - 0.378 * e);
      return o.T[i] * (1 + 0.608 * q);
    };
    let z = o.H[0];
    for (let i = 1; i < o.P.length; i++) {
      z += 287.04 * 0.5 * (tv(i) + tv(i - 1)) / 9.80665 * Math.log(o.P[i - 1] / o.P[i]);
      o.H.push(Math.max(z + zc[i], o.H[i - 1] + 0.5));
    }
    o.D = o.D.map((d, i) => Math.min(d, o.T[i]));
    return o;
  }
  async function run(m, la, lo) {
    const d = await manifest(m.man);
    const sndOf = c => c.snd || (d.ecape && d.ecape[c.cycle] && d.ecape[c.cycle].snd);
    const c = [...d.cycles].sort((a, b) => a.cycle < b.cycle ? 1 : -1).find(sndOf);
    if (!c) return null;                                     // a new HRRR run's soundings come about an hour after its maps
    const s = sndOf(c), [x, y] = gridIJ(c.grids.main, la, lo), i = Math.round(x / s.D), j = Math.round(y / s.D);
    if (!(i >= 0 && j >= 0 && i < s.nx && j < s.ny)) return null;
    const ty = Math.floor(j / s.ts), tx = Math.floor(i / s.ts), n = s.hours.length, init = new Date(c.init);
    const th = Math.min(s.ts, s.ny - ty * s.ts), tw = Math.min(s.ts, s.nx - tx * s.ts);
    const rel = `${m.dir}${c.cycle}/snd/${ty}_${tx}.bin`, first = 8 + 4 * n;
    let head = null;
    const offsets = () => head || (head = bytes(rel, s.sha, 0, first).then(buf => {
      const v = new DataView(buf), off = [first];
      if (v.getUint32(0) !== 0x534e4431 || v.getUint16(4, true) !== n) throw new Error("bad tile");   // "SND1"
      for (let h = 0; h < n; h++) off.push(off[h] + v.getUint32(8 + 4 * h, true));
      return off;
    }).catch(e => { head = null; throw e; }));
    const items = s.hours.map((fxx, h) => {
      let got = null;
      const load = () => got || (got = offsets().then(off => bytes(rel, s.sha, off[h], off[h + 1])).then(inflate)
        .then(raw => profile(s, codes(raw, 6 + 5 * (s.nlev - 1), th, tw, j - ty * s.ts, i - tx * s.ts), h))
        .catch(e => { got = null; throw e; }));
      return { fxx, t: new Date(+init + fxx * 3600e3), load };
    });
    return { name: m.name, init, items };
  }
  function at(la, lo) {
    const near = MODELS.filter(({ box: b }) => la >= b[0] && lo >= b[1] && la <= b[2] && lo <= b[3]);
    return Promise.all(near.map(m => run(m, la, lo).catch(e => { console.warn(m.name, e); return null; }))).then(r => r.filter(Boolean));
  }
  return { at };
})();
