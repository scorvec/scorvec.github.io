/* seas5-cards.js — the SEAS5 member-index card of seasonal.html: indexCard() draws the teleconnections from
   assets/sst/data/seas5_tele.json.
   Every card function takes its element ids as arguments.
   The charts are still figures (scripts/sst/stills_seasonal.py): window.still(host, key, alt) puts the one a
   logical key names into a host element, from the manifest assets/sst/data/seasonal_charts.json. */
(function () {
  "use strict";
  var MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  function $(id) { return document.getElementById(id); }
  function mmm(ym) { return MON[parseInt(ym.slice(5), 10) - 1] + " " + ym.slice(0, 4); }
  function fmt(v, d) { return v == null ? "—" : (v >= 0 ? "+" : "") + v.toFixed(d == null ? 2 : d); }
  function pills(elId, keys, cur, onpick) {
    var el = $(elId); el.innerHTML = "";
    keys.forEach(function (k) {
      var b = document.createElement("button"); b.className = "pill" + (k.key === cur ? " on" : ""); b.textContent = k.label;
      b.addEventListener("click", function () { onpick(k.key); Array.prototype.forEach.call(el.children, function (c) { c.classList.toggle("on", c === b); }); });
      el.appendChild(b);
    });
  }

  // the still charts: key -> URL from the manifest, fetched once
  var stills = null;
  function still(host, key, alt) {
    var el = typeof host === "string" ? $(host) : host;
    if (!el) return;
    if (!stills) stills = fetch("/assets/sst/data/seasonal_charts.json").then(function (r) { return r.ok ? r.json() : {}; }).catch(function () { return {}; }).then(function (M) {
      var by = {};
      Object.keys(M.sets || {}).forEach(function (s) {
        var S = M.sets[s];
        Object.keys(S.files || {}).forEach(function (k) { by[k] = "/assets/sst/charts/" + S.files[k] + "?v=" + S.v; });
      });
      return by;
    });
    stills.then(function (by) {
      if (el.dataset.still === key) return;
      el.dataset.still = key;
      var src = by[key];
      el.innerHTML = src ? '<figure><a href="' + src + '" target="_blank" rel="noopener"><img src="' + src + '" alt="' + String(alt || "").replace(/"/g, "&quot;") + '"></a></figure>'
                         : '<p class="note">This chart has not been drawn yet.</p>';
    });
  }
  window.still = still;

  // member-index card for the teleconnection / stratosphere JSON
  var IDX_MODE = { cal: true };   // calibrated view first where the hindcast regression exists
  function hasCal(e) { return !!(e.cal && e.cal.some(function (c) { return c && c.mu != null && c.s != null && !c.no_skill; })); }
  function idxTable(T, key) {
    var e = T.indices[key], pe = T.previous_indices && T.previous_indices[key];
    var thr = T.thr || 0.5, hasCal = !!(e.cal && e.cal.some(function (c) { return c && c.p_neg != null; }));
    var head = '<tr><th>Month</th><th>Mean</th><th>P10–P90</th>' + (e.p_neg05 ? '<th>Members ≤ −' + thr + 'σ / ≥ +' + thr + 'σ</th>' : '<th>P(+)</th><th>P(−)</th>') + (hasCal ? '<th>Calibrated ≤ −' + thr + 'σ / ≥ +' + thr + 'σ</th>' : '') + (pe ? '<th>' + issueLabel(T.previous) + ' mean</th>' : '') + '<th>Skill r</th></tr>';
    var rows = e.valid.map(function (v, i) {
      if (e.mean[i] == null) return '<tr><td>' + mmm(v) + '</td><td colspan="7" class="flat">not defined by CPC in this month</td></tr>';
      var pv = pe ? pe.valid.indexOf(v) : -1, sk = e.skill && e.skill[i] != null ? e.skill[i].toFixed(2) : "—", c = e.cal ? e.cal[i] : null;
      var skc = e.skill && e.skill[i] != null && c && !c.no_skill ? (e.skill[i] >= 0.5 ? "up" : "") : "flat";
      var pct = function (x) { return x == null ? "—" : Math.round(x * 100) + "%"; };
      return '<tr><td>' + mmm(v) + '</td><td>' + fmt(e.mean[i], 2) + '</td><td>' + fmt(e.p10[i], 2) + ' … ' + fmt(e.p90[i], 2) + '</td>' +
        (e.p_neg05 ? '<td>' + pct(e.p_neg05[i]) + ' / ' + pct(e.p_pos05[i]) + '</td>' : '<td>' + pct(e.p_pos[i]) + '</td><td>' + pct(e.p_neg[i]) + '</td>') +
        (hasCal ? '<td class="' + (c && c.no_skill ? "flat" : "") + '">' + (c && c.p_neg != null ? pct(c.p_neg) + ' / ' + pct(c.p_pos) + (c.no_skill ? (c.q ? " (no skill: climatology)" : " (no skill)") : "") : "—") + '</td>' : '') +
        (pe ? '<td>' + (pv >= 0 && pe.mean[pv] != null ? fmt(pe.mean[pv], 2) : "—") + '</td>' : '') + '<td class="' + skc + '">' + sk + '</td></tr>';
    }).join("");
    return head + rows;
  }
  // the NAO's other definitions and the Greenland Blocking Index (group "nao"): a row under the NAO pill
  var FLAV_SHORT = { nao: "CPC", nao_hurrell: "Hurrell stations", nao_pc: "Hurrell PC", nao_jones: "Jones", gbi: "Greenland blocking" };
  function indexCard(T, group, pillsId, noteId, chartId, tableId, updId, first) {
    var keys = T.groups[group]; if (!keys || !keys.length) { $(chartId).closest(".card").hidden = true; return; }
    var cur = first && keys.indexOf(first) >= 0 ? first : keys[0];
    var modeId = pillsId + "Mode", modeEl = $(modeId);
    if (!modeEl) { modeEl = document.createElement("div"); modeEl.className = "controls"; modeEl.id = modeId; modeEl.dataset.l = "Show"; $(pillsId).insertAdjacentElement("afterend", modeEl); }
    var flav = keys.indexOf("nao") >= 0 && T.groups.nao && T.groups.nao.length ? ["nao"].concat(T.groups.nao) : null, nao = "nao";
    var flavEl = flav ? $(pillsId + "Flav") : null;
    if (flav && !flavEl) { flavEl = document.createElement("div"); flavEl.className = "controls"; flavEl.id = pillsId + "Flav"; flavEl.dataset.l = "Definition"; $(pillsId).insertAdjacentElement("afterend", flavEl); }
    function pick(k) {
      if (flavEl) {
        flavEl.hidden = k !== "nao";
        flavEl.innerHTML = flavEl.hidden ? "" : flav.map(function (f) { return '<button class="pill' + (f === nao ? " on" : "") + '" data-k="' + f + '">' + (FLAV_SHORT[f] || T.indices[f].label) + "</button>"; }).join("");
        flavEl.onclick = function (ev) { var b = ev.target.closest("button"); if (!b) return; nao = b.dataset.k; pick("nao"); };
      }
      draw(k === "nao" && flav ? nao : k);
    }
    function draw(k) {
      var e = T.indices[k];
      $(noteId).textContent = e.note + (T.skill_note ? "  Skill r: " + T.skill_note + "." : "") + (hasCal(e) && IDX_MODE.cal ? "  Calibrated view: the observed index regressed on the hindcast ensemble mean for this month and lead (24 years); mean and spread from that fit" + (e.obs_source === "CPC" ? ", against CPC's published index." : ".") : "");
      var calOn = hasCal(e) && IDX_MODE.cal;
      still(chartId, "s5tele/" + k + "/" + (calOn ? "cal" : "raw"), "SEAS5 " + e.label + (calOn ? ", calibrated to observations" : ", members") + ": fan, mean and hindcast spread by month");
      $(tableId).innerHTML = idxTable(T, k);
      modeEl.hidden = !hasCal(e);
      modeEl.innerHTML = modeEl.hidden ? "" : '<button class="pill' + (IDX_MODE.cal ? " on" : "") + '" data-mode="cal">Calibrated to observations</button><button class="pill' + (!IDX_MODE.cal ? " on" : "") + '" data-mode="raw">Raw model members</button>';
      modeEl.onclick = function (ev) { var b = ev.target.closest("button"); if (!b) return; IDX_MODE.cal = b.dataset.mode === "cal"; draw(k); };
    }
    pills(pillsId, keys.map(function (k) { return {key: k, label: T.indices[k].label}; }), cur, pick);
    pick(cur);
    $(updId).textContent = "built " + T.generated;
  }
  function fig(file, v, alt, cap) { return '<figure><a href="assets/sst/' + file + v + '" target="_blank" rel="noopener"><img src="assets/sst/' + file + v + '" alt="' + alt + '" loading="lazy"></a><figcaption>' + cap + '</figcaption></figure>'; }
  function figs(T) { return { F: T.figures || {}, v: "?v=" + encodeURIComponent(T.generated) }; }
  // the teleconnection figure (seasonal.html)
  function teleFigs(T, hostId) {
    var f = figs(T), F = f.F, t = "";
    if (F.tele_probs) t += fig(F.tele_probs, f.v, "SEAS5: chance of each teleconnection phase by month", "<b>Chance of each phase by month</b>, calibrated on the hindcast. Hatched: no significant hindcast skill.");
    $(hostId).innerHTML = t;
  }
  window.SEAS5Cards = { still: still, indexCard: indexCard, teleFigs: teleFigs };
})();
