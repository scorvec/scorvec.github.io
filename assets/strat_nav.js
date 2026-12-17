/* The stratosphere pages' one list of plots (stratosphere.html, ssw.html and strat-record.html): the same names and
   order on each. An entry is a view of the page it is on where that page has it, and a link to its own page where it
   does not; a page names each of the other two once where it can (the hub: the outlook and the record; the record:
   the hub and the outlook), and the outlook page lists every chart. A fifth element makes an entry a family: one line
   in the list, a "Show" row between its products. */
(function () {
  var OUTLOOK = {label: "Sudden-warming outlook", items: [
    ["ssw", "Chance of a sudden warming, every ensemble", "", "ssw sudden stratospheric warming odds chance probability"],
    ["checklist", "Precursor index", "", "precursors ingredients checklist index wave signals"],
    ["clock", "Timing of surface coupling", "", "downward coupling clock timing surface"],
    ["weeks35", "Weeks 3–5: GEFS and GEPS members", "", "extended range weak vortex"]]};
  var HUB = [
    {label: "Polar vortex", items: [
      ["vortex","Vortex wind, height and temperature","","ssw sudden stratospheric warming polar vortex forecast u60 zonal wind weeks 3-5 verification skill error strength",
        {label: "Show", items: [["vortex","Days 1–15"],["vortex35","Days 1–35"],["verify","Verification of recent runs"]]}],
      ["t10","Maps: temperature, wind and height","","map maps temperature warming loop geopotential 1 hpa stratopause mesosphere",
        {label: "Show", items: [["t10","10 hPa temperature"],["vwinds","Winds, days 1–15"],["vloop35","Winds, days 1–35"],["z100","100 hPa height"],["upperstrat","Upper stratosphere"]]}],
      ["z10m","10 hPa height, every member","","members stamps postage 10 hpa height anomaly ensemble"],
      ["vshape","Vortex split or displaced, by member","","split displacement displaced shape"]]},
    {label: "Wave driving", items: [
      ["heatflux","100 hPa eddy heat flux","","vt eddy heat flux warning meter wave driving record",
        {label: "Show", items: [["heatflux","Days 1–15"],["heatflux35","Days 1–35"],["fluxrec","Percentile in the record"]]}],
      ["waves","Planetary waves 1 and 2","","wave1 wave2 planetary compass",
        {label: "Show", items: [["waves","Maps"],["compass","Wave phase and heat flux"]]}],
      ["epflux","E–P flux and momentum budget","","ep flux eliassen palm waveguide reflection refractive torque momentum budget",
        {label: "Show", items: [["epflux","E–P flux"],["refract","Refractive index"],["reflect","Reflection index"],["mbudget","Momentum budget"]]}]]},
    {label: "Coupling to the surface", items: [
      ["fdrip15","Polar-cap height, 1000–10 hPa","","dripping paint descent downward coupling polar cap height",
        {label: "Show", items: [["fdrip15","Days 1–15"],["fdrip","Days 1–35"]]}],
      ["descent","Downward propagation and descent","","downward coupling surface imprint residual tem descent watch",
        {label: "Show", items: [["descent","Surface imprint index"],["dwatch","Members with anomalies down to 500 hPa"],["pdescent","Vertical motion over the polar cap"]]}],
      ["telecon","AO, NAO and polar-cap pressure","","ao nao arctic oscillation north atlantic oscillation surface sea level pressure arctic high blocking",
        {label: "Show", items: [["telecon","AO and NAO"],["polarcap","Polar cap: sea level and 500 hPa"]]}]]},
    {label: "Seasonal forecasts", items: [
      ["c3svortex","December vortex, C3S multi-model","","seasonal",
        {label: "Show", items: [["c3svortex","Monthly mean"],["c3svdaily","Daily"]]}],
      ["s5vortex","SEAS5 vortex, QBO and sudden-warming risk","","seasonal ssw annular mode",
        {label: "Show", items: [["s5vortex","Vortex, QBO, annular mode"],["s5ssw","Sudden-warming risk"]]}]]}
  ];
  var RECORD = {label: "Observations and history", items: [
      ["qbo","QBO","","quasi biennial oscillation radiosondes zero wind line",
        {label: "Show", items: [["qbo","Radiosonde winds"],["qbozl","Zero-wind line"]]}],
      ["bdc","Brewer–Dobson circulation","","upwelling water vapor vapour tape recorder mls age of air",
        {label: "Show", items: [["bdc","Circulation"],["tape","Water vapour (tape recorder)"],["aoa","Age of air"]]}],
      ["shwinters","Winters and sudden warmings since 1980","","history ssw list catalogue catalog major warmings",
        {label: "Show", items: [["shwinters","Every winter"],["shssw","Sudden warmings"]]}],
      ["shdrip","Composites of past sudden warmings","","dripping paint impacts surface ao nao temperature cold lead lag precursors",
        {label: "Show", items: [["shdrip","Polar-cap height"],["shfollow","Surface weather after"],["shtiming","Lead and lag of each signal"],["shmbudget","Momentum budget"]]}],
      ["shqbo","Sudden-warming odds by QBO and ENSO","","el nino enso la nina odds this winter",
        {label: "Show", items: [["shqbo","QBO"],["shenso","El Niño"],["shseason","This winter"]]}]]};
  function words(g) { return g.items.map(function (p) { return p[1] + " " + p[3]; }).join(" "); }
  function linked(g, page) {              // a group as links to the page that holds its charts
    return {label: g.label, items: g.items.map(function (p) { return [page + "#" + p[0], p[1], p[2], p[3]]; })};
  }
  // the hub's entries that the outlook page shows itself, under its own view ids
  var OWN = {heatflux: "kind", epflux: "reflect", descent: "surface"};
  window.STRAT_NAV = {
    open: ["Sudden-warming outlook", "Polar vortex", "Wave driving", "Coupling to the surface", "Seasonal forecasts", "Observations and history", "Forecasts"],
    groups: function (page) {
      var outlook = ["/ssw.html", "Sudden-warming outlook: summary page", "", words(OUTLOOK)];
      if (page === "record")
        return [RECORD, {label: "Forecasts", items: [
          ["/stratosphere.html", "Polar vortex forecasts, every model", "", HUB.map(words).join(" ")], outlook]}];
      if (page === "hub") {
        var groups = HUB.map(function (g) { return {label: g.label, items: g.items.slice()}; });
        groups[0].items.unshift(outlook);
        groups.push({label: RECORD.label, items: [
          ["/strat-record.html", "QBO, Brewer–Dobson circulation, past winters", "", words(RECORD)]]});
        return groups;
      }
      // the outlook page: its own views, then every chart of the other two as links
      return [{label: OUTLOOK.label, items: OUTLOOK.items}].concat(HUB.map(function (g) {
        return {label: g.label, items: g.items.map(function (p) {
          return [OWN[p[0]] || "/stratosphere.html#" + p[0], p[1], p[2], p[3]];
        })};
      }), [linked(RECORD, "/strat-record.html")]);
    }
  };
})();
