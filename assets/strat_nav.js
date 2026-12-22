/* The stratosphere pages' one list of plots. stratosphere.html and ssw.html show the SAME list (the outlook's views,
   then every forecast chart, then one link to the record), each page opening its own entries and linking to the
   other's; strat-record.html lists its own charts and links to those two. A fifth element makes an entry a family: one
   line in the list, a "Show" row between its products. */
(function () {
  var OUTLOOK = {label: "Sudden-warming outlook", items: [
    ["ssw", "Chance of a sudden warming, every ensemble", "", "ssw sudden stratospheric warming odds chance probability summary"],
    ["checklist", "Precursor index", "", "precursors ingredients checklist index wave signals"],
    ["kind", "Event type: wave-1 or wave-2, bottom-up or top-down", "", "kind wave driving direction"],
    ["reflect", "Wave reflection or absorption", "", "reflecting absorbing reflection"],
    ["surface", "Chance of a surface response", "", "surface imprint downward coupling ao nao"]]};
  // listed with the outlook, drawn on the hub page
  var DRIP = ["fdrip15","Polar-cap height by level (dripping paint)","","dripping paint descent downward coupling polar cap height",
    {label: "Show", items: [["fdrip15","Days 1–15"],["fdrip","Extended range"]]}];
  var HUB = [
    {label: "Polar vortex", items: [
      ["vortex","Vortex wind, height and temperature","","ssw sudden stratospheric warming polar vortex forecast u60 zonal wind weeks 3-5 verification skill error strength",
        {label: "Show", items: [["vortex","Days 1–15"],["vortex35","Extended range"],["verify","Verification of recent runs"]]}],
      ["t10","Maps: temperature, wind and height","","map maps temperature warming loop geopotential 1 hpa stratopause mesosphere",
        {label: "Show", items: [["t10","10 hPa temperature"],["vwinds","Winds, days 1–15"],["vloop35","Winds, days 1–35"],["z100","100 hPa height"],["upperstrat","Upper stratosphere"]]}],
      ["z10m","10 hPa height, every member","","members stamps postage 10 hpa height anomaly ensemble"],
      ["vshape","Vortex split or displaced, by member","","split displacement displaced shape"]]},
    {label: "Wave driving", items: [
      ["heatflux","100 hPa eddy heat flux","","vt eddy heat flux warning meter wave driving record",
        {label: "Show", items: [["heatflux","Days 1–15"],["heatflux35","Extended range"],["fluxrec","Percentile in the record"]]}],
      ["waves","Planetary waves 1 and 2","","wave1 wave2 planetary compass",
        {label: "Show", items: [["waves","Maps"],["compass","Wave phase and heat flux"]]}],
      ["epflux","E–P flux and momentum budget","","ep flux eliassen palm waveguide reflection refractive torque momentum budget",
        {label: "Show", items: [["epflux","E–P flux"],["refract","Refractive index"],["reflect","Reflection index"],["mbudget","Momentum budget"]]}]]},
    {label: "Coupling to the surface", items: [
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
  window.STRAT_NAV = {
    groups: function (page) {
      if (page === "record")
        return [RECORD, {label: "Forecasts", items: [
          ["/ssw.html", "Sudden-warming outlook and polar vortex forecasts", "", words(OUTLOOK) + " " + words({items: [DRIP]}) + " " + HUB.map(words).join(" ")]]}];
      var record = {label: RECORD.label, items: [
        ["/strat-record.html", "QBO, Brewer–Dobson circulation, past winters", "", words(RECORD)]]};
      var there = linked({items: [DRIP]}, "/stratosphere.html").items;
      if (page === "hub")
        return [{label: OUTLOOK.label, items: linked(OUTLOOK, "/ssw.html").items.concat([DRIP])}].concat(HUB, [record]);
      return [{label: OUTLOOK.label, items: OUTLOOK.items.concat(there)}]
        .concat(HUB.map(function (g) { return linked(g, "/stratosphere.html"); }), [record]);
    }
  };
})();
