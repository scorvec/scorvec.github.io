/* stage.js — the GEPS-page viewer, shared between pages. A page defines window.STAGE = {groups, products}
   and includes the .ss-layout markup (rail, crumb, opts-a/b/c, stage, cap, about); this script
   builds the rail, the option rows and the one figure on stage. Products:
     label, fit (false = natural height), a/b/c option groups {label, items:[[v,label],…], def (the item pressed
     when the hash names none; else the first)} or a function of the earlier choices, and ONE of
       img(a,b,c)   -> image url            frame(a,b,c) -> iframe url (sst_anim embed), ratio(a,b,c)
       dom(a,b,c)   -> id of a hidden element to mount (interactive blocks, widgets)
     cap(a,b,c) -> caption text; about -> id of a <template> whose HTML goes under the caption
     (the vetted explanatory text and sources, collapsed); with STAGE.guide (the url of the page's guide) the template
     holds the sources only, which scripts/site/guides.py prints in the guide, and the one link under the figure,
     "Methods", opens the guide at #<about id without "about-">, or #<product id> for a product without one;
     bust:"hourly" appends an hour cache key; frames:true -> img
     returns a path in the frames store (assets/...), loaded through the hosts of frames_root.js (which the page loads).
     STAGE.version() -> the run's key (or null), appended to every other still as ?v= so a new run's figures, which keep
       their file names, never come from a browser cache; the page calls STAGE.refresh() when its key arrives.
     An option row of more than MANY choices is one menu (a <select>) on narrow screens instead of a wall of pills;
     STAGE.many = n sets that number for the page, and STAGE.menuOver = n makes it one at any width past n choices.
     STAGE.cardMenus = true gives the option rows inside a mounted card (.controls[data-l]) the same treatment: they
     share lines while they fit, and a long one is a menu that presses the card's own buttons.
     gated:true (dom) -> the block's own script shows/hides it and a hidden one leaves the rail;
     ownHash:true (dom) -> the block keeps its own state after "#id/" in the hash and the stage leaves it; a function of
       (a,b,c) does so for the views it is true for, after "#id/a/" (a product whose parts mount different blocks).
     pick(a,b,c,x,y,frame) (frame) -> takes a click on the loop's picture (x, y as fractions of it) instead of the
       enlarged view when it returns true.
   STAGE.aliases maps old ids (or a product's old view, "product/a") to products, or to a product and its options ("product/a"); an old link's own state after
   the id (#oldid/x/y) follows it (#product/a/x/y). An alias to a URL ("/page.html#view") sends the old link to the
   page the product moved to. STAGE.onRender(sel) runs after each render. An optional #stage-stamp element shows the
   stamp the figure on stage reports for itself.
   For readers new to a long page, two options: STAGE.start = [[product id or "/page.html", label], ...] lists a few
   shortcuts under "Start here" above the groups (not steps in prev/next), and a list of twelve plots or more has a box that
   filters the list of plots by each item's label, note, group and an optional fourth element of search words.
   A list item may stand for several products that belong together (a family): its fifth element is their option
   row {label, items: [[product id, pill label], ...]}, the item's own product first. The list then has one entry, a
   row above the product's own rows switches between the members (their shared choices carry over), and each member
   keeps its own id in the hash, so links to it stay as they were. A member may be a view of another page ("/page.html#view").
   STAGE.oneList = true: pages that share one list step through all of it, from page to page.
   Selection lives in the hash (#product/a/b/c); with the focus in the viewer ← → step the deepest option row and,
   in the list of plots, ↑ ↓ the product. */
(function () {
  "use strict";
  var S = window.STAGE; if (!S) return;
  var P = S.products, GROUPS = S.groups;
  var AL = S.aliases || {};              // old product ids -> live ones ("id" or "id/a/b"), so old deep links land on a view
  // an entry whose id is a path ("/page.html#view") is a link to another page's view: the pages of one subject share
  // one list (STAGE.open: the groups that stay open beside the selected one's)
  function away(id) { return id.charAt(0) === "/"; }
  var KEEP = S.open || [];
  // (STAGE.oneList: the pages step through that list as one, so its links count and are stepped to as well)
  var ORDER = []; GROUPS.forEach(function (g) { g.items.forEach(function (p) { if (S.oneList || !away(p[0])) ORDER.push(p[0]); }); });
  var FIND = GROUPS.reduce(function (n, g) { return n + g.items.length; }, 0) >= 12;
  // families: member product id -> its list item's id and option row; ALL = every product of this page behind the list
  var FAM = {}, ALL = [];
  GROUPS.forEach(function (g) { g.items.forEach(function (p) {
    (p[4] ? p[4].items : [p]).forEach(function (m) {
      if (away(m[0])) return;
      if (p[4]) FAM[m[0]] = { lead: p[0], row: p[4] };
      ALL.push(m[0]);
    });
  }); });
  function lead(id) { return FAM[id] ? FAM[id].lead : id; }
  function members(id) { return FAM[id] ? FAM[id].row.items.map(function (m) { return m[0]; }) : [id]; }
  var sel = { p: ALL[0], a: null, b: null, c: null };
  var $ = function (id) { return document.getElementById(id); };
  var mounted = null, mountedHome = null, mountedShown = false, pinMax = 0, wanted = null, deferHash = null;
  addEventListener("load", function () {
    if (deferHash && !location.hash) history.replaceState(null, "", deferHash);
    deferHash = null;
  });

  // "Start here" and the find box (STAGE.start, STAGE.find). A search matches every word typed, anywhere in an item's
  // label, note, search words, group or product label, from the start of a word, ignoring case, accents and dashes.
  var START = S.start || [], HAY = {};
  function norm(s) { return String(s).toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[\u2010-\u2015\-\u2032\u2019'.,:;()[\]/]+/g, " "); }
  GROUPS.forEach(function (g) {
    g.items.forEach(function (p) { HAY[p[0]] = " " + norm([p[1], p[2] || "", p[3] || "", g.label].concat(members(p[0]).map(function (m) { return (P[m] || {}).label || ""; }), p[4] ? p[4].items.map(function (m) { return m[1]; }) : []).join(" ")); });
  });
  function hits(id, terms) { return terms.every(function (t) { return HAY[id].indexOf(" " + t) >= 0; }); }
  function startItem(p) {
    return p[0].charAt(0) === "/" ? '<a class="ss-go" href="' + p[0] + '">' + p[1] + '</a>' : '<button type="button" data-s="' + p[0] + '">' + p[1] + '</button>';
  }
  function findBox(cls) {
    return '<div class="' + cls + '"><input type="search" placeholder="Find a plot" aria-label="Find a plot" autocomplete="off" spellcheck="false"></div>';
  }
  // filter one list: hide the items that miss and the groups left empty; the count of what is left goes to a live region
  function filterList(root, q, groupSel) {
    var terms = norm(q).split(/\s+/).filter(Boolean), n = 0;
    root.classList.toggle("finding", terms.length > 0);
    Array.prototype.forEach.call(root.querySelectorAll(groupSel), function (d) {
      var k = 0;
      Array.prototype.forEach.call(d.querySelectorAll("button[data-p]"), function (b) {
        var hit = !terms.length || hits(b.dataset.p, terms); b.classList.toggle("miss", !hit); if (hit && !b.hidden) k++;
      });
      d.classList.toggle("found", terms.length > 0 && k > 0); d.classList.toggle("none", terms.length > 0 && !k); n += k;
    });
    var msg = root.querySelector(".ss-none"); if (msg) msg.hidden = !terms.length || n > 0;
    if (live) live.textContent = terms.length ? n + (n === 1 ? " plot" : " plots") + " found" : "";
    return root.querySelector(groupSel + ".found button[data-p]:not(.miss):not([hidden])");
  }
  function wireFind(input, root, groupSel, onPick) {
    input.addEventListener("input", function () { root.scrollTop = 0; filterList(root, input.value, groupSel); });
    input.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && input.value) { e.preventDefault(); e.stopPropagation(); input.value = ""; filterList(root, "", groupSel); }
      else if (e.key === "Enter") { var b = filterList(root, input.value, groupSel); if (b) { e.preventDefault(); onPick(b.dataset.p); } }
      else if (e.key === "ArrowDown") { var f = root.querySelector(groupSel + ":not(.none) button[data-p]:not(.miss):not([hidden])"); if (f && input.value) { e.preventDefault(); f.focus(); } }
    });
  }
  function buildRail() {
    var host = $("rail"); host.innerHTML = "";
    if (FIND) {
      host.insertAdjacentHTML("beforeend", findBox("rail-find") + '<p class="ss-none" hidden>No plot matches; try fewer words.</p>');
      wireFind(host.querySelector(".rail-find input"), host, ".rail-group", choose);
    }
    if (START.length) host.insertAdjacentHTML("beforeend", '<div class="rail-start"><div class="rail-start-h">Start here</div>' + START.map(startItem).join("") + "</div>");
    Array.prototype.forEach.call(host.querySelectorAll(".rail-start [data-s]"), function (b) { b.onclick = function () { choose(b.dataset.s); }; });
    // accordion: only the group holding the selected figure is expanded, the others show their
    // title and count, so the rail fits without scrolling
    GROUPS.forEach(function (g) {
      var d = document.createElement("div"); d.className = "rail-group"; d.dataset.g = g.label;
      var t = document.createElement("button"); t.type = "button"; t.className = "rail-title"; t.setAttribute("aria-expanded", "false");
      t.innerHTML = '<span class="car" aria-hidden="true"></span>' + (g.ico ? '<span class="ico" aria-hidden="true">' + g.ico + '</span>' : "") + '<span class="lbl">' + g.label + '</span><span class="n">' + g.items.length + '</span>';
      t.onclick = function () { t.setAttribute("aria-expanded", d.classList.toggle("open") ? "true" : "false"); }; d.appendChild(t);
      g.items.forEach(function (p) {
        var b = document.createElement("button"); b.type = "button"; b.dataset.p = p[0];
        b.innerHTML = (g.ico ? '<span class="ico" aria-hidden="true">' + g.ico + '</span>' : "") + '<span>' + p[1] + (p[2] ? '<small>' + p[2] + '</small>' : "") + '</span>';
        b.onclick = function () { choose(p[0]); };
        d.appendChild(b);
      });
      host.appendChild(d);
    });
    buildPicker(host);
  }
  // Pick a product. A new figure is a new history entry (back returns to the previous one); option
  // changes within a figure only replace the entry.
  var pushNext = false;
  function choose(id) { if (away(id)) { location.href = id; return; } if (!P[id]) return; if (!available(id)) id = members(id).filter(available)[0] || id; wanted = null; sel = { p: id, a: null, b: null, c: null }; pushNext = true; render(); }   // a click outranks a view still loading

  // ── Phones and narrow windows. Below 1000 px the rail's wall of pills gives way to one compact bar: previous /
  // "Choose a plot: <current>" / next, which opens a grouped list in a sheet. The figure sits right under it,
  // and a clear horizontal swipe on the figure steps to the previous / next plot. ──
  var pick = null, sheet = null, sheetReturn = null, live = null;
  function narrow() { return window.matchMedia && window.matchMedia("(max-width: 1000px)").matches; }
  function buildPicker(host) {
    pick = document.createElement("div"); pick.className = "ss-pick";
    pick.innerHTML =
      '<button type="button" class="ss-pick-step" data-d="-1" aria-label="Previous plot"><span aria-hidden="true">\u2039</span></button>' +
      '<button type="button" class="ss-pick-btn" aria-haspopup="dialog" aria-expanded="false">' +
        '<span class="ss-pick-k">Choose a plot</span><span class="ss-pick-t"></span><span class="ss-pick-n"></span></button>' +
      '<button type="button" class="ss-pick-step" data-d="1" aria-label="Next plot"><span aria-hidden="true">\u203a</span></button>' +
      '<span class="ss-sr" aria-live="polite"></span>';
    host.insertBefore(pick, host.firstChild);
    live = pick.querySelector(".ss-sr");
    pick.querySelector(".ss-pick-btn").onclick = openSheet;
    Array.prototype.forEach.call(pick.querySelectorAll(".ss-pick-step"), function (b) {
      b.onclick = function () { stepProduct(+b.dataset.d); };
    });
  }
  function shown(id) { return away(id) || members(id).some(available); }   // a list item: any of its products
  function availableOrder() { return ORDER.filter(shown); }
  function updatePicker(g) {
    if (!pick) return;
    var av = availableOrder(), i = av.indexOf(lead(sel.p));
    pick.querySelector(".ss-pick-t").textContent = g[1];
    pick.querySelector(".ss-pick-n").textContent = (i + 1) + " / " + av.length;
    pick.querySelector(".ss-pick-btn").setAttribute("aria-label", "Choose a plot. Showing " + g[1] + ", " + (i + 1) + " of " + av.length + ", in " + g[0]);
  }
  function buildSheet() {
    sheet = document.createElement("div"); sheet.className = "ss-sheet"; sheet.hidden = true;
    sheet.innerHTML = '<div class="ss-sheet-scrim" data-close></div>' +
      '<div class="ss-sheet-box" role="dialog" aria-modal="true" aria-labelledby="ss-sheet-h">' +
      '<div class="ss-sheet-top"><h2 id="ss-sheet-h">Choose a plot</h2><button type="button" class="ss-sheet-x" data-close>Close</button></div>' +
      (FIND ? findBox("ss-sheet-find") : "") + '<div class="ss-sheet-list"></div></div>';
    document.body.appendChild(sheet);
    if (FIND) wireFind(sheet.querySelector(".ss-sheet-find input"), sheet.querySelector(".ss-sheet-list"), ".ss-sheet-g", function (id) { closeSheet(); choose(id); });
    sheet.addEventListener("click", function (e) {
      if (e.target.closest("[data-close]")) { closeSheet(); return; }
      var t = e.target.closest(".ss-sheet-t");
      if (t) { t.setAttribute("aria-expanded", t.closest(".ss-sheet-g").classList.toggle("open") ? "true" : "false"); return; }
      var b = e.target.closest("button[data-p], button[data-s]"); if (b) { closeSheet(); choose(b.dataset.p || b.dataset.s); }
    });
    sheet.addEventListener("keydown", function (e) {
      if (e.key === "Escape") { e.preventDefault(); closeSheet(); return; }
      if (e.key === "Tab") {                                   // keep focus inside the sheet
        var f = Array.prototype.slice.call(sheet.querySelectorAll("button, a[href], input")).filter(function (x) { return x.offsetParent; });
        var i = f.indexOf(document.activeElement); e.preventDefault();
        f[(i + (e.shiftKey ? -1 : 1) + f.length) % f.length].focus();
      }
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {      // move through the list
        var items = Array.prototype.slice.call(sheet.querySelectorAll(".ss-sheet-list button")).filter(function (x) { return x.offsetParent; });
        var k = items.indexOf(document.activeElement); if (k < 0) return;
        e.preventDefault(); items[Math.max(0, Math.min(items.length - 1, k + (e.key === "ArrowDown" ? 1 : -1)))].focus();
      }
    });
  }
  // Figure first on narrow screens: the long introduction above the stage (the page-header's .sub, notes, a lede)
  // is cut to a few lines with a "More" button, so the plot is on the first screen. Wide screens are unchanged.
  function clampIntro() {
    var lay = document.querySelector(".ss-layout"); if (!lay) return;
    // the layout's container reorders on narrow screens (stage.css .ss-host): title, the headline chips, then the
    // picker and the figure, then the introduction and the rest
    lay.parentElement.classList.add("ss-host");
    var sel2 = ".page-header > .sub, main > header > .sub, main > .lede, main > p.lede, .wrap > .page-header .lede";
    Array.prototype.forEach.call(document.querySelectorAll(sel2), function (el, i) {
      if (!(el.compareDocumentPosition(lay) & Node.DOCUMENT_POSITION_FOLLOWING) || el.classList.contains("ss-clamp")) return;
      el.classList.add("ss-clamp"); if (!el.id) el.id = "ss-intro-" + i;
      var b = document.createElement("button"); b.type = "button"; b.className = "ss-more";
      b.setAttribute("aria-expanded", "false"); b.setAttribute("aria-controls", el.id); b.textContent = "More";
      b.onclick = function () { var o = el.classList.toggle("ss-open"); b.setAttribute("aria-expanded", o ? "true" : "false"); b.textContent = o ? "Less" : "More"; };
      el.parentNode.insertBefore(b, el.nextSibling);
      // an introduction that fits inside the clamp has nothing to open (checked again when its text is filled in)
      var fit = function () { if (!el.classList.contains("ss-open")) b.style.display = el.scrollHeight > el.clientHeight + 1 ? "" : "none"; };
      fit(); addEventListener("resize", fit); if (document.fonts) document.fonts.ready.then(fit);
      new MutationObserver(fit).observe(el, { childList: true, characterData: true, subtree: true });
    });
  }
  // the stage's credits (sources and the figure's date) close its card; on narrow screens, where the introduction
  // follows the figure (stage.css .ss-host), they would sit above it, so there they move to the end of the page, and
  // back under the stage on wide screens
  var credits = null, creditsHome = null, NARROW = matchMedia("(max-width: 1000px)");
  function placeCredits() {
    var lay = document.querySelector(".ss-layout");
    if (!credits) {
      credits = lay && lay.querySelector(".ss-main > .chart-card-footer");
      if (!credits) return;
      // sources and licences fold under one line
      var fold = document.createElement("details"), sum = document.createElement("summary");
      fold.className = "ss-credits"; sum.textContent = "Data sources and licences"; fold.appendChild(sum);
      while (credits.firstChild) fold.appendChild(credits.firstChild);
      credits.appendChild(fold);
      creditsHome = { parent: credits.parentNode, next: credits.nextSibling };
    }
    var out = credits.classList.contains("ss-credits-out");
    if (NARROW.matches && !out) { credits.classList.add("ss-credits-out"); lay.parentElement.appendChild(credits); }
    else if (!NARROW.matches && out) { credits.classList.remove("ss-credits-out"); creditsHome.parent.insertBefore(credits, creditsHome.next); }
  }
  function openSheet() {
    if (!sheet) buildSheet();
    var list = sheet.querySelector(".ss-sheet-list"), html = "", find = sheet.querySelector(".ss-sheet-find input");
    if (START.length) html += '<div class="ss-start"><h3>Start here</h3>' + START.map(startItem).join("") + "</div>";
    GROUPS.forEach(function (g) {
      var its = g.items.filter(function (p) { return shown(p[0]); }); if (!its.length) return;
      // the rail's accordion: the group holding the plot on show (and STAGE.open's) open, the rest a title and a count
      var open = KEEP.indexOf(g.label) >= 0 || its.some(function (p) { return p[0] === lead(sel.p); });
      html += '<div class="ss-sheet-g' + (open ? " open" : "") + '"><h3><button type="button" class="ss-sheet-t" aria-expanded="' + open + '">' +
        '<span class="car" aria-hidden="true"></span>' + (g.ico ? '<span aria-hidden="true">' + g.ico + '</span> ' : "") +
        '<span class="lbl">' + g.label + '</span><span class="n">' + its.length + '</span></button></h3>';
      its.forEach(function (p) {
        html += '<button type="button" data-p="' + p[0] + '"' + (p[0] === lead(sel.p) ? ' aria-current="true"' : "") + '>' +
          '<span>' + p[1] + '</span>' + (p[2] ? '<small>' + p[2] + '</small>' : "") + '</button>';
      });
      html += "</div>";
    });
    list.innerHTML = html + (FIND ? '<p class="ss-none" hidden>No plot matches; try fewer words.</p>' : "");
    if (find) find.value = "";
    sheetReturn = pick.querySelector(".ss-pick-btn");   // focus goes back to the picker (iOS does not focus a tapped button)
    sheet.hidden = false; document.documentElement.classList.add("ss-lock");
    pick.querySelector(".ss-pick-btn").setAttribute("aria-expanded", "true");
    var cur = list.querySelector('[aria-current="true"]') || list.querySelector("button");
    list.scrollTop = 0;   // from the top ("Start here") unless the current plot is further down
    if (cur) { if (cur.getBoundingClientRect().bottom > list.getBoundingClientRect().bottom) cur.scrollIntoView({ block: "center" }); cur.focus({ preventScroll: true }); }
  }
  function closeSheet() {
    if (!sheet || sheet.hidden) return;
    sheet.hidden = true; document.documentElement.classList.remove("ss-lock");
    pick.querySelector(".ss-pick-btn").setAttribute("aria-expanded", "false");
    if (sheetReturn && sheetReturn.focus) sheetReturn.focus({ preventScroll: true });
  }
  // A clear horizontal swipe on the figure steps the plot. Vertical scrolling and pinch-zoom are left alone:
  // one finger only, mostly sideways (|dx| > 2|dy|), far enough (60 px) and quick (< 700 ms), and never on
  // something that scrolls sideways or pans by itself (option rows, wide tables, Plotly charts, sliders).
  // Animator sliders: a phone grabs a range thumb from a touch that lands just beside the thin input, so the target
  // is the row, not the input. A touch within a finger's reach of any slider is never a swipe, and a gesture that
  // moved a slider is dropped.
  function nearSlider(root, x, y) {
    var rs = root.querySelectorAll('input[type="range"]');
    for (var i = 0; i < rs.length; i++) {
      var r = rs[i].getBoundingClientRect();
      if (r.width && x > r.left - 24 && x < r.right + 24 && y > r.top - 32 && y < r.bottom + 32) return true;
    }
    return false;
  }
  function swipeable(t, root, x, y) {
    if (nearSlider(root, x, y)) return false;
    for (var el = t; el && el !== root; el = el.parentElement) {
      if (el.matches && el.matches("input, select, textarea, .js-plotly-plot, .controls, [data-noswipe]")) return false;
      if (el.scrollWidth > el.clientWidth + 2) { var ox = getComputedStyle(el).overflowX; if (ox === "auto" || ox === "scroll") return false; }
    }
    // a view holding a table wider than the screen: a sideways drag anywhere on it is meant for the table, and one
    // that starts a little above or below it would otherwise change the plot
    var tb = root.querySelectorAll("table");
    for (var i = 0; i < tb.length; i++) {
      var w = tb[i].parentElement;
      if (w && w.offsetParent && w.scrollWidth > w.clientWidth + 2) return false;
    }
    return true;
  }
  // Never while the page is pinch-zoomed: a one-finger sideways drag is then a pan around the enlarged figure, not a
  // request for the next plot. Also dropped when the zoom changed during the gesture (a pinch whose fingers landed
  // one after the other).
  function zoom() { return window.visualViewport ? window.visualViewport.scale : 1; }
  function wireSwipe() {
    var st = $("stage"), t0 = null;
    st.addEventListener("touchstart", function (e) {
      var p = e.touches[0];
      t0 = (e.touches.length === 1 && zoom() < 1.02 && swipeable(e.target, st, p.clientX, p.clientY)) ? { x: p.clientX, y: p.clientY, t: Date.now(), z: zoom() } : null;
    }, { passive: true });
    st.addEventListener("input", function (e) { if (e.target && e.target.type === "range") t0 = null; }, true);
    st.addEventListener("touchmove", function (e) { if (e.touches.length > 1) t0 = null; }, { passive: true });
    st.addEventListener("touchend", function (e) {
      if (!t0 || !e.changedTouches.length) return;
      if (e.touches.length || Math.abs(zoom() - t0.z) > 0.01 || zoom() >= 1.02) { t0 = null; return; }
      var dx = e.changedTouches[0].clientX - t0.x, dy = e.changedTouches[0].clientY - t0.y, dt = Date.now() - t0.t; t0 = null;
      if (Math.abs(dx) > 60 && Math.abs(dx) > 2 * Math.abs(dy) && dt < 700) stepProduct(dx < 0 ? 1 : -1);
    }, { passive: true });
  }
  // keep the selected option in view in a row that scrolls sideways, and show which edges have more
  function settleRow(host) {
    var on = host.querySelector(".pill.on");
    if (on && host.scrollWidth > host.clientWidth) host.scrollLeft = Math.max(0, on.offsetLeft - (host.clientWidth - on.offsetWidth) / 2);
    edges(host);
  }
  function edges(host) {
    var more = host.scrollWidth > host.clientWidth + 2;
    host.classList.toggle("more-l", more && host.scrollLeft > 2);
    host.classList.toggle("more-r", more && host.scrollLeft + host.clientWidth < host.scrollWidth - 2);
  }
  var MANY = S.many || 6;   // a longer option row is one menu on narrow screens (seventeen pills filled a phone's screen)
  // Three options for a page whose products share option rows, each keyed by the rows' labels:
  //   STAGE.rows   = ["Model", "View", ...]   the rows are laid out in this order whatever their place in the hash
  //   STAGE.sticky = ["Model", ...]           a row with no choice in the hash opens on the reader's last choice there
  //   STAGE.fold   = {label: "Model", items: ["hres", ...], name: "Single runs"}   those items of that row sit behind
  //                                           one pill until it is pressed or one of them is the choice
  var ROWS = S.rows || [], STICKY = S.sticky || [], FOLD = S.fold || null, LAST = {}, unfolded = false;
  function keep(group, v) { if (STICKY.indexOf(group.label) >= 0) LAST[group.label] = v; }
  // a row of many choices is one menu: past MANY on a narrow screen, and at any width past the page's STAGE.menuOver
  function asMenu(n) { return (NARROW.matches && n > MANY) || n > (S.menuOver || Infinity); }
  // STAGE.cardMenus: the rows of a mounted card. The card's script keeps writing its buttons; the menu mirrors them.
  function cardRow(row) {
    var old = row.querySelector(".opt-menu"), pills = Array.prototype.filter.call(row.children, function (b) { return b.classList.contains("pill"); });
    var on = asMenu(pills.length) && !row.querySelector("input");
    row.classList.toggle("as-menu", on);
    if (!on) { if (old) old.remove(); return; }
    var names = pills.map(function (b) { return b.textContent; }), at = pills.findIndex(function (b) { return b.classList.contains("on"); });
    if (!old || old.dataset.names !== names.join("|")) {
      if (old) old.remove();
      old = document.createElement("select"); old.className = "opt-menu"; old.dataset.names = names.join("|"); old.setAttribute("aria-label", row.dataset.l);
      names.forEach(function (n, i) { old.add(new Option(n, i)); });
      old.onchange = function () {
        var again = document.activeElement === this, b = row.querySelectorAll(":scope > .pill")[+this.value];
        if (b) b.click();
        if (again) setTimeout(function () { var m = row.querySelector(".opt-menu"); if (m) m.focus(); }, 0);
      };
      row.insertBefore(old, row.firstChild);
    }
    if (old.selectedIndex !== at) old.selectedIndex = at;
  }
  function cardMenus() {
    var cards = document.querySelectorAll(".dom-holder > .card");
    function rows(c) { return c.querySelectorAll(".controls[data-l]"); }
    Array.prototype.forEach.call(cards, function (c) {
      var first = c.querySelector(":scope > .controls[data-l]");
      if (!first) return;
      var box = document.createElement("div"); box.className = "card-rows";
      c.insertBefore(box, first);
      Array.prototype.forEach.call(c.querySelectorAll(":scope > .controls[data-l]"), function (r) { box.appendChild(r); });
      Array.prototype.forEach.call(rows(c), cardRow);
      new MutationObserver(function (list) {
        var seen = [];
        list.forEach(function (m) { var r = m.target.closest && m.target.closest(".controls[data-l]"); if (r && seen.indexOf(r) < 0) seen.push(r); });
        seen.forEach(cardRow);
      }).observe(box, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] });
    });
    NARROW.addEventListener("change", function () { Array.prototype.forEach.call(cards, function (c) { Array.prototype.forEach.call(rows(c), cardRow); }); });
  }
  if (S.cardMenus) cardMenus();
  function buttons(host, group, key) {
    host.innerHTML = ""; host.removeAttribute("role"); host.removeAttribute("aria-labelledby");
    host.style.order = "";
    if (!group) { sel[key] = null; return null; }
    if (ROWS.length) { var rank = ROWS.indexOf(group.label); host.style.order = String(rank < 0 ? ROWS.length : rank); }
    host.setAttribute("role", "group");                  // a row of pills, one pressed: its label names the group
    if (group.label) { var l = document.createElement("span"); l.className = "seg-label"; l.textContent = group.label; l.id = host.id + "-l"; host.appendChild(l); host.setAttribute("aria-labelledby", l.id); }
    var valid = group.items.some(function (it) { return it[0] === sel[key]; });
    // with no valid choice the group's `def` is pressed (when it names an item), else its first item
    var dflt = group.items.some(function (it) { return it[0] === group.def; }) ? group.def : group.items[0][0];
    if (!valid && group.items.some(function (it) { return it[0] === LAST[group.label]; })) dflt = LAST[group.label];
    if (asMenu(group.items.length)) {
      var m = document.createElement("select"); m.className = "opt-menu";
      if (group.label) m.setAttribute("aria-labelledby", host.id + "-l");
      group.items.forEach(function (it) { var o = document.createElement("option"); o.value = it[0]; o.textContent = it[1]; m.appendChild(o); });
      m.value = valid ? sel[key] : dflt; sel[key] = m.value;
      m.onchange = function () { sel[key] = m.value; keep(group, m.value); render(); };
      host.appendChild(m);
      return sel[key];
    }
    var chosen = valid ? sel[key] : dflt;
    var folded = FOLD && FOLD.label === group.label ? group.items.filter(function (it) { return FOLD.items.indexOf(it[0]) >= 0; }) : [];
    var fold = folded.length > 1 && folded.length < group.items.length && !unfolded && FOLD.items.indexOf(chosen) < 0;
    group.items.forEach(function (it) {
      if (fold && FOLD.items.indexOf(it[0]) >= 0) return;
      var b = document.createElement("button"); b.className = "pill"; b.type = "button"; b.textContent = it[1]; b.dataset.v = it[0];
      var on = chosen === it[0];
      if (on) { b.classList.add("on"); sel[key] = it[0]; }
      b.setAttribute("aria-pressed", on ? "true" : "false");
      b.onclick = function () { sel[key] = it[0]; keep(group, it[0]); render(); };
      host.appendChild(b);
    });
    if (fold) {
      var more = document.createElement("button"); more.className = "pill pill-more"; more.type = "button"; more.textContent = FOLD.name + " \u203a";
      more.setAttribute("aria-expanded", "false");
      more.onclick = function () { unfolded = true; render(); };
      host.appendChild(more);
    }
    if (!host._edges) { host._edges = true; host.addEventListener("scroll", function () { edges(host); }, { passive: true }); }
    setTimeout(function () { settleRow(host); }, 0);
    return sel[key];
  }
  // The family's row, above the product's own: its members as pills (a menu when there are many on a narrow screen).
  // Switching member keeps the choices the next one also offers (the same model, the same hemisphere).
  function familyRow(host) {
    var fam = FAM[sel.p]; host.innerHTML = ""; host.removeAttribute("role"); host.removeAttribute("aria-labelledby");
    var items = fam ? fam.row.items.filter(function (m) { return available(m[0]); }) : [];
    if (items.length < 2) return null;
    host.setAttribute("role", "group");
    var l = document.createElement("span"); l.className = "seg-label"; l.textContent = fam.row.label || "Show"; l.id = host.id + "-l"; host.appendChild(l); host.setAttribute("aria-labelledby", l.id);
    function go(id) { if (away(id)) { location.href = id; return; } wanted = null; sel = { p: id, a: sel.a, b: sel.b, c: sel.c }; render(); }
    if (asMenu(items.length)) {
      var m = document.createElement("select"); m.className = "opt-menu"; m.setAttribute("aria-labelledby", l.id);
      items.forEach(function (it) { var o = document.createElement("option"); o.value = it[0]; o.textContent = it[1]; m.appendChild(o); });
      m.value = sel.p; m.onchange = function () { go(m.value); }; host.appendChild(m);
      return fam;
    }
    items.forEach(function (it) {
      var b = document.createElement("button"); b.className = "pill"; b.type = "button"; b.textContent = it[1]; b.dataset.v = it[0];
      var on = it[0] === sel.p; if (on) b.classList.add("on"); b.setAttribute("aria-pressed", on ? "true" : "false");
      b.onclick = function () { go(it[0]); }; host.appendChild(b);
    });
    if (!host._edges) { host._edges = true; host.addEventListener("scroll", function () { edges(host); }, { passive: true }); }
    setTimeout(function () { settleRow(host); }, 0);
    return fam;
  }
  // SIZING. The width leads: a figure is drawn at the full stage width unless that would make it
  // taller than tallCap(), and only then is it scaled down. Capping every figure at the
  // first-screen height and letting object-fit letterbox the rest would turn a portrait panel
  // (e.g. the 1312x1025 SST loop) into a 307 px thumbnail in a 975 px stage.
  function stageWidth() {
    var st = $("stage"), cs = getComputedStyle(st);
    return st.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
  }
  // height that fits on the first screen: the viewport minus what sits above the figure once the
  // panel is scrolled to the top (site header 74 px + crumb + option rows) and the caption below it
  function stageCap() {
    var st = $("stage"), main = document.querySelector(".ss-main");
    var above = st.getBoundingClientRect().top - main.getBoundingClientRect().top + 74;
    var avail = window.innerHeight - above - Math.max($("cap").offsetHeight, 40) - 30;
    return Math.round(Math.max(360, avail));
  }
  // …and the height a figure may take before it is shrunk at all: a full viewport. A tall panel is
  // then whole on the screen after one scroll — much larger than a first-screen cap would allow,
  // without ever being taller than the window.
  // a tall figure may use the window less the sticky site header (74 px, as stageCap allows) and a margin: at 98 % of
  // the window a 4:5 Hovmöller lost its colour bar under the fold on 850 px screens
  function tallCap() { return Math.round(Math.max(stageCap(), window.innerHeight - 90)); }
  var READABLE = 0.55, SCROLL = 1.4;
  function fitStage() {
    // the stage's own still or embed only: a mounted block's pictures size themselves (stage.css)
    var st = $("stage"), img = st.querySelector(":scope > .ss-zoom > img"), fr = st.querySelector(":scope > iframe");
    if (!img && !fr) return;
    var w = stageWidth();
    if (img) {
      // span the stage; only a figure that would then be taller than the budget is narrowed, and it
      // is narrowed by width (so the box always equals the picture — nothing is letterboxed)
      img.style.width = "100%"; img.style.maxHeight = "";
      if (img.naturalWidth && img.naturalHeight) {
        var full = w * img.naturalHeight / img.naturalWidth;      // height at 100% of the stage width
        var lim = w < 700 ? Infinity : tallCap();   // phones: width is the scarce axis — never narrow
        // a stack of panels narrowed to fit would be too small to read: it keeps READABLE of its drawn width, as long
        // as it is no taller than SCROLL windows
        if (full > lim) {
          var fits = lim * img.naturalWidth / img.naturalHeight;
          img.style.width = Math.round(Math.min(w, Math.max(fits, Math.min(READABLE * img.naturalWidth, SCROLL * fits)))) + "px";
        }
      }
    }
    if (fr) {                                     // placeholder box, before the embed posts its size
      var m = /^\s*([\d.]+)\s*\/\s*([\d.]+)/.exec(fr.style.aspectRatio || "");
      if (m) {
        var fullf = w * parseFloat(m[2]) / parseFloat(m[1]);
        fr.style.maxWidth = (w >= 700 && fullf > tallCap()) ? Math.round(tallCap() * parseFloat(m[1]) / parseFloat(m[2])) + "px" : "";
      }
    }
  }
  addEventListener("resize", fitStage);
  function groupOf(p) { p = lead(p); for (var i = 0; i < GROUPS.length; i++) for (var j = 0; j < GROUPS[i].items.length; j++) if (GROUPS[i].items[j][0] === p) return [GROUPS[i].label, GROUPS[i].items[j][1]]; return ["", p]; }
  function labelOf(group, v) { if (!group) return null; for (var i = 0; i < group.items.length; i++) if (group.items[i][0] === v) return group.items[i][1]; return null; }
  function hourKey() { return new Date().toISOString().slice(0, 13); }
  function unmount() {
    if (mounted) {
      mountedHome.parent.insertBefore(mounted, mountedHome.next && mountedHome.parent.contains(mountedHome.next) ? mountedHome.next : null);
      // hide again what the mount showed: circulation.html's storm picker and shear dashboard live outside the
      // hidden .dom-holder, so once visited they would stay on the page under every other product
      if (mountedShown) mounted.hidden = true;
      mounted = null; mountedShown = false;
    }
  }
  var PAGE_NAME = ((document.querySelector("main h1") || {}).textContent || "").trim() || document.title.replace(/ · Shawn Corvec$/, "");
  var titled = !!location.hash.replace(/^#/, "");
  // gated products: a page whose cards hide themselves when their data is missing
  // (seasonal.html) marks them gated; a hidden one drops out of the rail and is never put on the stage
  // STAGE.allow(id): a page whose products depend on a choice made on it (the model, on subseasonal.html)
  function available(id) { if (away(id)) return true; var q = P[id]; if (q && S.allow && !S.allow(id)) return false; if (!q || !q.gated || !q.dom) return !!q; var el = $(q.dom()); return !!el && !el.hidden; }
  function firstAvailable() { for (var i = 0; i < ALL.length; i++) if (available(ALL[i])) return ALL[i]; return ALL[0]; }
  // The control that had the focus is rebuilt by a render (the option pills, the figure); the focus goes to its
  // successor (the pressed pill of the same row, the selected plot in the list, the new figure), so a keyboard user
  // keeps their place and the next arrow key still reaches the viewer.
  function focusSpot() {
    var a = document.activeElement; if (!a || !a.closest) return null;
    if (a.closest("#rail button[data-p], #rail .rail-title")) return "rail";
    var row = a.closest("#opts-a, #opts-b, #opts-c"); if (row) return row.id;
    if (a.closest("#stage > .ss-zoom")) return "zoom";
    return null;
  }
  function refocus(spot) {
    var el = spot === "rail" ? document.querySelector('#rail button[data-p="' + sel.p + '"]')
      : spot === "zoom" ? document.querySelector("#stage > .ss-zoom")
      : spot ? (document.querySelector("#" + spot + " .pill.on") || document.querySelector("#" + spot + " .pill, #" + spot + " .opt-menu")) : null;
    if (el && el.offsetParent !== null) el.focus({ preventScroll: true });
  }
  function render() {
    var spot = focusSpot();
    if (!available(sel.p)) sel = { p: firstAvailable(), a: null, b: null, c: null };
    var p = P[sel.p];
    Array.prototype.forEach.call(document.querySelectorAll("#rail button[data-p]"), function (b) {
      var on = b.dataset.p === lead(sel.p); b.classList.toggle("on", on);
      if (on) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current");
    });
    Array.prototype.forEach.call(document.querySelectorAll("#rail [data-s]"), function (b) { b.classList.toggle("on", b.dataset.s === sel.p); });
    Array.prototype.forEach.call(document.querySelectorAll("#rail .rail-group"), function (d) {
      var mine = !!d.querySelector('button[data-p="' + lead(sel.p) + '"]'); d.classList.toggle("has", mine);
      var open = mine || KEEP.indexOf(d.dataset.g) >= 0; d.classList.toggle("open", open);
      var t = d.querySelector(".rail-title"); if (t) t.setAttribute("aria-expanded", open ? "true" : "false");
    });
    var fam = familyRow($("opts-f"));
    var ga = typeof p.a === "function" ? p.a() : (p.a || null); buttons($("opts-a"), ga, "a");
    var gb = typeof p.b === "function" ? p.b(sel.a) : (p.b || null); buttons($("opts-b"), gb, "b");
    var gc = typeof p.c === "function" ? p.c(sel.a, sel.b) : (p.c || null); buttons($("opts-c"), gc, "c");
    var st = $("stage"); unmount(); st.innerHTML = ""; pinMax = 0;
    // A page's stage footer stamp (#stage-stamp) belongs to the figure on stage: blank until that figure says when it
    // was made (a loop embed posts its manifest's run or build time), never a date that belongs to another product.
    var stamp = $("stage-stamp"); if (stamp) stamp.textContent = "";
    var domId = p.dom && p.dom(sel.a, sel.b, sel.c);   // dom() may return null for an option that is a still
    if (domId) {
      var el = $(domId);
      // a gated block's own script decides whether it has anything to show (its hidden attribute); others are shown
      if (el) { mountedHome = { parent: el.parentNode, next: el.nextSibling }; mounted = el; st.appendChild(el); mountedShown = !p.gated; if (!p.gated) el.hidden = false;
        if (window.Plotly) Array.prototype.forEach.call(el.querySelectorAll(".js-plotly-plot"), function (g) { try { window.Plotly.Plots.resize(g); } catch (e) {} }); }
    } else if (p.frame && p.frame(sel.a, sel.b, sel.c)) {          // frame() may return null for an option that is a still
      var f = document.createElement("iframe"); f.title = p.label; f.loading = "lazy";
      var fsrc = p.frame(sel.a, sel.b, sel.c); f.src = fsrc + (fsrc.indexOf("?") < 0 ? "?" : "&") + "maxh=" + (stageWidth() < 700 ? 4000 : tallCap());  // the embed caps its picture to the same budget
      f.style.aspectRatio = (p.ratio ? p.ratio(sel.a, sel.b, sel.c) : "1259/700"); st.appendChild(f); fitStage();
    } else {
      var src = p.img(sel.a, sel.b, sel.c), key = p.bust === "hourly" ? hourKey() : (S.version ? S.version() : null);
      if (key) src += (src.indexOf("?") < 0 ? "?" : "&") + "v=" + encodeURIComponent(key);
      var im = document.createElement("img"); im.alt = p.label;
      // the still is a button that enlarges it (keyboard and screen readers reach it like any control)
      var zb = document.createElement("button"); zb.type = "button"; zb.className = "ss-zoom"; zb.setAttribute("aria-label", "Enlarge: " + p.label);
      zb.style.cssText = "display:block;width:100%;padding:0;margin:0;border:0;background:none;font:inherit;color:inherit;cursor:zoom-in";
      // a figure whose first build has not been published yet (new product) 404s: say so instead of a broken icon
      var missing = function () {
        var m = document.createElement("p"); m.className = "stage-missing";
        m.textContent = "This chart has not been published yet - it appears after the next update of this product (usually within a few hours).";
        m.style.cssText = "padding:2.5rem 1rem;text-align:center;color:#6f6b64;font-size:1.05rem;border:1px dashed #cfcac2;border-radius:8px;margin:0.5rem 0";
        if (zb.parentNode) zb.parentNode.replaceChild(m, zb);
      };
      var load = function (url, fail) {
        var qs = url.indexOf("?");
        if (p.frames && window.frameLoad) window.frameLoad(im, qs < 0 ? url : url.slice(0, qs), qs < 0 ? "" : url.slice(qs), null, fail);
        else { im.onerror = fail; im.src = url; }
      };
      // tall (or tall(a, b, c)): the product has a one-column <name>_tall.webp for phones; until that is published, the wide one
      if ((typeof p.tall === "function" ? p.tall(sel.a, sel.b, sel.c) : p.tall) && stageWidth() < 700) load(src.replace(".webp", "_tall.webp"), function () { load(src, missing); });
      else load(src, missing);
      zb.appendChild(im); st.appendChild(zb);
      im.onload = fitStage; zb.onclick = function () { lbOpen(im.src, im.alt, zb); };
    }
    $("cap").innerHTML = p.cap ? p.cap(sel.a, sel.b, sel.c) : "";
    // a page's own extras that follow the selection (the GEPS/GEFS number tables)
    if (S.onRender) { try { S.onRender({ p: sel.p, a: sel.a, b: sel.b, c: sel.c }); } catch (e) {} }
    var ab = $("about"); ab.innerHTML = "";
    var aboutId = typeof p.about === "function" ? p.about(sel.a, sel.b, sel.c) : p.about;
    if (S.guide && p.about !== false) {
      // the page has a guide (STAGE.guide), and this is the page's one link to it: the guide's section for this
      // figure, keyed by its about id without "about-" or else by the product id (about: false = a block that
      // carries its own explanation, so no link). The figure's sources (its template) are printed in the guide
      var gl = document.createElement("div"); gl.className = "about about--guide";
      gl.innerHTML = '<a href="' + S.guide + "#" + (aboutId ? aboutId.replace(/^about-/, "") : sel.p) + '">Methods</a>';
      ab.appendChild(gl);
    } else if (aboutId && $(aboutId)) {
      var d = document.createElement("details"); d.className = "about";
      d.innerHTML = "<summary>About this figure and its sources</summary>" + $(aboutId).innerHTML; ab.appendChild(d);
      if (window.renderMathInElement) { try { window.renderMathInElement(d, { delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }] }); } catch (e) {} }
    }
    var g = groupOf(sel.p), parts = [g[0], g[1]];
    if (fam) parts.push(labelOf(fam.row, sel.p));
    [[ga, sel.a], [gb, sel.b], [gc, sel.c]].forEach(function (x) { var l = labelOf(x[0], x[1]); if (l && x[0].items.length > 1) parts.push(l); });
    $("crumb").innerHTML = parts.map(function (t) { return "<b>" + t + "</b>"; }).join("<span>›</span>");
    // Name the tab after the figure so bookmarks, history and shared links say what they are.
    // Not on a hash-less first load: that is how a search crawler sees the page, and it must keep the page's
    // own <title> rather than the first product's.
    if (titled) document.title = g[1] + " · " + PAGE_NAME + " · Shawn Corvec";
    titled = true;
    updatePicker(g);
    if (pushNext && live) live.textContent = g[1];
    fitStage();
    var h = hashOf(sel);
    if (wanted && Date.now() > wanted.until) wanted = null;
    // ownHash: a mounted block that keeps its own state in the hash after the product id and its options
    // (mjo.html's #mi/f/d/m/l/v; circulation.html's #tc/shear/<storm>/...): left alone only while it is that view's
    var own = owns(p, sel) && location.hash.indexOf(h + "/") === 0;
    if (location.hash !== h && !wanted && !own) {                                   // a link still waiting keeps its hash
      if (pushNext) history.pushState(null, "", h);
      // A page opened without a hash gets its hash only once it has loaded: the browser scrolls to the URL's fragment
      // when loading finishes, and a product whose id is also an element id (a mounted card) would pull the page
      // down to the figure, past the title and the picker.
      else if (!location.hash && document.readyState !== "complete") deferHash = h;
      else history.replaceState(null, "", h);
    }
    pushNext = false;
    refocus(spot);
    window.dispatchEvent(new Event("resize"));
  }

  // The enlarged still: the page's #lightbox, made a modal dialog here. It takes the focus (its Close button), closes
  // on Esc, a click beside the picture or Close, keeps Tab inside, and gives the focus back to the figure that opened
  // it. The picture zooms: the wheel, a pinch, + and - (keys or buttons), a click for 2.5 times and back; a drag or the
  // arrow keys move it.
  var lb = $("lightbox"), lbReturn = null, lbView = { k: 1, x: 0, y: 0 };
  function lbIsOpen() { return !!lb && lb.classList.contains("on"); }
  // zoom to k times the fitted size, keeping the point (cx, cy) of the screen (else its middle) where it is
  function lbZoom(k, cx, cy) {
    var pic = lb.querySelector("img"), v = lbView, was = v.k;
    k = Math.min(8, Math.max(1, k));
    var dx = cx === undefined ? 0 : cx - innerWidth / 2, dy = cy === undefined ? 0 : cy - innerHeight / 2;
    v.x = dx - (dx - v.x) * k / was; v.y = dy - (dy - v.y) * k / was; v.k = k;
    lbMove(0, 0);
    pic.style.cursor = k > 1 ? "grab" : "zoom-in";
    lb.querySelector(".lb-out").disabled = k <= 1; lb.querySelector(".lb-in").disabled = k >= 8;
  }
  function lbMove(dx, dy) {                    // no further than the picture's own edges
    var pic = lb.querySelector("img"), v = lbView;
    var mx = Math.max(0, (pic.offsetWidth * v.k - innerWidth) / 2 + 24), my = Math.max(0, (pic.offsetHeight * v.k - innerHeight) / 2 + 24);
    if (v.k === 1) mx = my = 0;
    v.x = Math.min(mx, Math.max(-mx, v.x + dx)); v.y = Math.min(my, Math.max(-my, v.y + dy));
    pic.style.transform = "translate(" + v.x + "px," + v.y + "px) scale(" + v.k + ")";
  }
  function lbBuild() {
    lb._dialog = true;
    lb.setAttribute("role", "dialog"); lb.setAttribute("aria-modal", "true"); lb.setAttribute("aria-label", "Enlarged figure");
    var bar = document.createElement("div"); bar.className = "lb-bar";
    bar.innerHTML = '<button type="button" class="lb-out" aria-label="Zoom out">&minus;</button><button type="button" class="lb-in" aria-label="Zoom in">+</button><button type="button" class="lb-close">Close</button>';
    lb.appendChild(bar);
    var pic = lb.querySelector("img"), on = {}, moved = false, gap = 0;
    pic.draggable = false;
    bar.querySelector(".lb-out").onclick = function () { lbZoom(lbView.k / 1.5); };
    bar.querySelector(".lb-in").onclick = function () { lbZoom(lbView.k * 1.5); };
    bar.querySelector(".lb-close").onclick = lbClose;
    lb.addEventListener("click", function (e) { if (e.target === lb && !moved) lbClose(); });
    lb.addEventListener("wheel", function (e) { e.preventDefault(); lbZoom(lbView.k * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.002)), e.clientX, e.clientY); }, { passive: false });
    lb.addEventListener("pointerdown", function (e) {
      if (bar.contains(e.target)) return;
      if (!Object.keys(on).length) moved = false;
      on[e.pointerId] = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY }; gap = 0;
      if (e.target === pic) pic.setPointerCapture(e.pointerId);
    });
    lb.addEventListener("pointermove", function (e) {
      var p = on[e.pointerId]; if (!p) return;
      var dx = e.clientX - p.x, dy = e.clientY - p.y, ids = Object.keys(on);
      if (Math.abs(e.clientX - p.x0) + Math.abs(e.clientY - p.y0) > 6) moved = true;
      p.x = e.clientX; p.y = e.clientY;
      if (ids.length === 1) { if (moved) lbMove(dx, dy); return; }
      var a = on[ids[0]], b = on[ids[1]], d = Math.hypot(a.x - b.x, a.y - b.y);
      moved = true; lbMove(dx / 2, dy / 2);
      if (gap) lbZoom(lbView.k * d / gap, (a.x + b.x) / 2, (a.y + b.y) / 2);
      gap = d;
    });
    ["pointerup", "pointercancel"].forEach(function (ev) {
      lb.addEventListener(ev, function (e) {
        if (!on[e.pointerId]) return;
        delete on[e.pointerId]; gap = 0;
        if (ev === "pointerup" && !moved && e.target === pic) lbZoom(lbView.k > 1 ? 1 : 2.5, e.clientX, e.clientY);
      });
    });
    lb.addEventListener("keydown", function (e) {
      var go = { ArrowLeft: [80, 0], ArrowRight: [-80, 0], ArrowUp: [0, 80], ArrowDown: [0, -80] }[e.key];
      if (e.key === "Escape") { e.preventDefault(); lbClose(); }
      else if (go) { e.preventDefault(); lbMove(go[0], go[1]); }
      else if (e.key === "+" || e.key === "=") lbZoom(lbView.k * 1.5);
      else if (e.key === "-") lbZoom(lbView.k / 1.5);
      else if (e.key === "0") lbZoom(1);
      else if (e.key === "Tab") {              // round the dialog's own buttons
        e.preventDefault();
        var bs = Array.prototype.filter.call(bar.querySelectorAll("button"), function (x) { return !x.disabled; });
        bs[(bs.indexOf(document.activeElement) + (e.shiftKey ? -1 : 1) + bs.length) % bs.length].focus();
      }
    });
    addEventListener("resize", function () { if (lbIsOpen()) lbZoom(1); });
  }
  function lbOpen(src, alt, from) {
    if (!lb) return;
    if (!lb._dialog) lbBuild();
    var pic = lb.querySelector("img"); pic.src = src; pic.alt = alt || "";
    lbReturn = from || null;
    lb.classList.add("on");
    lbZoom(1);
    lb.querySelector(".lb-close").focus({ preventScroll: true });
  }
  function lbClose() {
    if (!lbIsOpen()) return;
    lb.classList.remove("on");
    if (lbReturn && document.contains(lbReturn)) lbReturn.focus({ preventScroll: true });
    lbReturn = null;
  }

  function lastRow() { var rows = ["c", "b", "a", "f"]; for (var i = 0; i < rows.length; i++) { var bs = document.querySelectorAll("#opts-" + rows[i] + " button"); if (bs.length > 1) return bs; } return null; }
  function step(dir) { var bs = lastRow(); if (!bs) return stepProduct(dir); var i = -1; for (var k = 0; k < bs.length; k++) if (bs[k].classList.contains("on")) i = k;
    var j = i + dir; if (j < 0 || j >= bs.length) return stepPlot(dir);
    bs[j].click(); }
  function stepProduct(dir) {
    var i = ORDER.indexOf(lead(sel.p));
    for (var k = 1; k <= ORDER.length; k++) { var q = ORDER[(i + dir * k + ORDER.length * k) % ORDER.length]; if (shown(q)) { choose(q); return; } }
    render();
  }
  function stepPlot(dir) {                 // past a row's end: the entry's next plot (its family), then the next entry
    var ms = members(sel.p).filter(available), q = ms[ms.indexOf(sel.p) + dir];
    if (q) choose(q); else stepProduct(dir);
  }
  function syncRail() {
    Array.prototype.forEach.call(document.querySelectorAll("#rail button[data-p]"), function (b) { b.hidden = !shown(b.dataset.p); });
    Array.prototype.forEach.call(document.querySelectorAll("#rail .rail-group"), function (d) {
      var n = d.querySelectorAll("button[data-p]:not([hidden])").length; d.hidden = !n;
      var c = d.querySelector(".rail-title .n"); if (c) c.textContent = n;
    });
    updatePicker(groupOf(sel.p));   // the phone picker counts the same views
  }
  $("prevBtn").onclick = function () { step(-1); }; $("nextBtn").onclick = function () { step(1); };
  $("prevBtn").textContent = "\u2190 Previous plot"; $("nextBtn").textContent = "Next plot \u2192";   // (one wording for every page)
  // "Full width": hides the rail so the figure takes the whole content width; desktop only (phones already use it all),
  // remembered in this browser
  (function () {
    var nav = $("prevBtn").parentNode, lay = document.querySelector(".ss-layout"); if (!nav || !lay) return;
    var b = document.createElement("button"); b.type = "button"; b.className = "ss-widen";
    function set(on) {
      lay.classList.toggle("ss-wide", on); b.textContent = on ? "Show the list of plots" : "\u2922 Full width";
      b.title = on ? "Bring back the list of plots" : "Hide the list of plots and use the full width"; b.setAttribute("aria-pressed", on ? "true" : "false");
      try { localStorage.setItem("ss-wide", on ? "1" : "0"); } catch (e) {}
      fitStage(); setTimeout(fitStage, 60);
    }
    b.onclick = function () { set(!lay.classList.contains("ss-wide")); };
    nav.insertBefore(b, nav.firstChild);
    var saved = null; try { saved = localStorage.getItem("ss-wide"); } catch (e) {}
    if (saved === "1") set(true);
    else { b.textContent = "\u2922 Full width"; b.title = "Hide the list of plots and use the full width"; b.setAttribute("aria-pressed", "false"); }
  })();
  // Keys work the viewer only where the reader is working it: ← → step the deepest option row while the focus is on
  // the list of plots, the option pills, the prev/next bar or the figure; ↑ ↓ move through the list while the focus is
  // in it, and otherwise scroll the page as usual. Never with a modifier (Alt+← is Back) or from a form control.
  addEventListener("keydown", function (e) {
    if (lbIsOpen()) { if (e.key === "Escape") { e.preventDefault(); lbClose(); } return; }
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    if (sheet && !sheet.hidden) return;
    var t = e.target; if (!t || !t.closest || /INPUT|SELECT|TEXTAREA/.test(t.tagName) || t.isContentEditable) return;
    var inList = !!t.closest("#rail") && !t.closest(".ss-pick"), inBar = !!t.closest(".ss-layout .crumb, .ss-layout .opts, #stage > .ss-zoom, .ss-pick");
    if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && (inList || inBar)) { step(e.key === "ArrowRight" ? 1 : -1); e.preventDefault(); }
    else if ((e.key === "ArrowDown" || e.key === "ArrowUp") && inList) { stepProduct(e.key === "ArrowDown" ? 1 : -1); e.preventDefault(); }
  });
  // A stamp more than STALE_K update intervals old says so. The loops with a footer stamp (the circulation and
  // stratosphere pages) are rebuilt each 00/12Z cycle, every CADENCE_H hours.
  var STALE_K = 3, CADENCE_H = 12;
  function stampText(x) {
    var t = String(x.text || ""), at = +x.at;
    var cad = CADENCE_H, age = Date.now() - at;
    if (!t || !(at > 0) || age <= STALE_K * cad * 3600e3) return t;
    var h = Math.floor(age / 3600e3);
    return t + " · " + (h >= 48 ? Math.floor(h / 24) + " days" : h + " h") + " old; this product normally updates every " + cad + " h";
  }
  addEventListener("message", function (e) {
    var x = e.data; if (!x) return;
    var f = document.querySelector("#stage iframe");
    if (x.type === "sstAnimStamp") {               // the loop on stage names its own run (sst_anim.html postStamp)
      var ss = $("stage-stamp");
      if (ss && f && f.contentWindow === e.source && e.origin === location.origin) ss.textContent = stampText(x);
      return;
    }
    // the loop on stage asks for its frame enlarged (sst_anim.html): the stage's own lightbox, unless the page runs
    // lightbox.js, which answers the same message
    if (x.type === "lb-show") {
      // a product may take a click on its loop for itself: pick(a, b, c, x, y, frame), x and y as fractions of the picture
      if (f && f.contentWindow === e.source && e.origin === location.origin && P[sel.p].pick && typeof x.x === "number" && P[sel.p].pick(sel.a, sel.b, sel.c, x.x, x.y, x.frame)) return;
      if (!window.LB_show && f && f.contentWindow === e.source && e.origin === location.origin && typeof x.src === "string")
        lbOpen(x.src, P[sel.p].label + (typeof x.caption === "string" && x.caption ? ", " + x.caption : ""), f);
      return;
    }
    if (x.type !== "sstAnimHeight") return;
    if (f && f.contentWindow === e.source) {
      f.style.height = x.h + "px"; f.style.aspectRatio = "auto";
      // pin the iframe to the picture's width only when that is close to the stage width (a portrait
      // loop hugging its figure). A much narrower ask means the embed shrank itself, and honouring it
      // would wrap its region bar and shrink it again — leave the frame full width and let it re-measure.
      var sw = stageWidth();
      // Only ever widen the pin within one render: honouring a smaller ask can wrap the embed's
      // region bar, which shrinks its picture, which posts a smaller width again — a downward
      // ratchet that can leave a 1312x1025 loop 307 px wide. An ask under half the stage is that
      // pathology, not a portrait figure, so it is ignored outright.
      if (x.w > pinMax) pinMax = x.w;
      // A landscape figure always spans the stage. The pin exists for a portrait
      // loop that hugs its own picture; honouring it for a wide map would leave a
      // 3.6:1 flux chart at half the stage width on a smaller screen, with the rest of
      // the row empty. Aspect decides, not width alone.
      var wide = x.h > 0 && x.w / x.h > 1.4;
      f.style.maxWidth = (!wide && sw >= 700 && pinMax > sw * 0.5 && pinMax < sw * 0.98) ? pinMax + "px" : "";
    }
  });
  // The hash is positional, #product/a/b/c. An option row a product does not have is written as an empty slot when a
  // later one follows (#pacjet/axis//ifs) and trailing empty slots are dropped. Dropping middle ones too (the writer
  // before 2026-10-16) shifted the next value into the wrong row, so #pacjet/axis/ifs
  // reloaded as AIFS. The reader takes both forms: a slot is consumed only by a row the product has (an empty slot
  // where it has none is skipped), so the earlier links still land on their view.
  function hashOf(s) {
    var parts = [s.p, s.a, s.b, s.c].map(function (x) { return x == null ? "" : String(x); });
    while (parts.length > 1 && parts[parts.length - 1] === "") parts.pop();
    return "#" + parts.join("/");
  }
  function row(p, key, n) {           // the product's option group for a / b / c given the earlier choices, or null
    var g = p[key];
    try { return typeof g === "function" ? (key === "a" ? g() : key === "b" ? g(n.a) : g(n.a, n.b)) : (g || null); }
    catch (e) { return null; }
  }
  function fromHash(h) {
    var p = P[h[0]], n = { p: h[0], a: null, b: null, c: null }, k = 1;
    ["a", "b", "c"].forEach(function (key) {
      if (row(p, key, n)) n[key] = h[k++] || null;
      else if (h[k] === "") k++;
    });
    return n;
  }
  function owns(p, s) { return typeof p.ownHash === "function" ? !!p.ownHash(s.a, s.b, s.c) : !!p.ownHash; }
  // an old id is read as its new place; with its own state (#tcshear/<storm>/...) the hash is rewritten once to the new
  // place followed by that state, so the mounted block finds it there
  function hashParts() {
    var h = location.hash.replace(/^#/, "").split("/"), moved = null;
    [3, 2].forEach(function (k) {   // a view that moved within its product, with the choices after it
      if (moved || h.length < k || !P[h[0]] || !AL[h.slice(0, k).join("/")]) return;
      moved = AL[h.slice(0, k).join("/")].split("/").concat(h.slice(k).filter(Boolean));
      history.replaceState(null, "", "#" + moved.join("/"));
    });
    if (moved) return moved;
    if (!(h[0] && !P[h[0]] && AL[h[0]])) return h;
    // a view moved to another page: its own state (#kelvin/hov) follows it when the new place is a bare view
    // ("/page.html#view", not a page or a view with a state of its own)
    var to = AL[h[0]], at = to.indexOf("#");
    if (to.charAt(0) === "/") { location.replace(to + (h.length > 1 && at > 0 && to.indexOf("/", at) < 0 ? "/" + h.slice(1).join("/") : "")); return [ALL[0]]; }
    var n = AL[h[0]].split("/");
    if (h.length > 1) { n = n.concat(h.slice(1)); history.replaceState(null, "", "#" + n.join("/")); }
    return n;
  }
  function follow() {
    var h = hashParts(); if (!(h[0] && P[h[0]])) return;
    var n = fromHash(h);
    if (n.p === sel.p && n.a === sel.a && n.b === sel.b && n.c === sel.c) return;
    // a block that keeps its own state in the hash handles its own changes; rebuilding the stage on each of them
    // would remount it twice per click and close an open "About"
    if (n.p === sel.p && P[n.p] && owns(P[n.p], sel) && n.a === sel.a) return;
    sel = n; closeSheet(); render();
  }
  addEventListener("hashchange", follow);
  addEventListener("popstate", follow);
  // a page whose products depend on data it loads after the first paint (a new run's key) redraws with this
  S.refresh = function () { closeSheet(); syncRail(); render(); };
  (function () {   // the family row's host, above the page's own option rows
    var oa = $("opts-a"); if (!oa || $("opts-f")) return;
    var hf = document.createElement("div"); hf.className = oa.className; hf.id = "opts-f"; oa.parentNode.insertBefore(hf, oa);
  })();
  buildRail();
  wireSwipe();
  clampIntro();
  // a link to a folded section (the method note) opens it
  function unfold() {
    var t = location.hash.length > 1 && document.getElementById(location.hash.slice(1));
    var d = t && t.querySelector(":scope > details.built");
    if (d) d.open = true;
  }
  addEventListener("hashchange", unfold); unfold();
  placeCredits(); NARROW.addEventListener("change", function () { placeCredits(); render(); });   // pills <-> menus
  // watch the gated blocks: a card that shows or hides itself updates the rail, and leaves the stage if it hid
  var gatedEls = ALL.filter(function (id) { return P[id].gated && P[id].dom; }).map(function (id) { return $(P[id].dom()); }).filter(Boolean);
  if (gatedEls.length && window.MutationObserver) {
    var mo = new MutationObserver(function () {
      syncRail();
      // a deep link to a gated card that was still loading its data when the page opened: show it once it appears
      if (wanted && Date.now() <= wanted.until && available(wanted.p)) { sel = { p: wanted.p, a: wanted.a, b: wanted.b, c: wanted.c }; wanted = null; render(); return; }
      if (!available(sel.p)) render();
    });
    gatedEls.forEach(function (el) { mo.observe(el, { attributes: true, attributeFilter: ["hidden"] }); });
  }
  syncRail();
  var h = hashParts();
  if (h[0] && P[h[0]]) {
    sel = fromHash(h);
    if (!available(h[0])) wanted = { p: h[0], a: sel.a, b: sel.b, c: sel.c, until: Date.now() + 12000 };
  } else if (!available(ALL[0])) wanted = { p: ALL[0], a: null, b: null, c: null, until: Date.now() + 12000 };
  // (no link: a first view that is a gated card still loading its data is opened once it shows, as a deep link is)
  render();
})();
