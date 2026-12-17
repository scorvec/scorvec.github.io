/* The stratosphere pages' one list of plots (stratosphere.html, ssw.html and strat-record.html): the same names and
   order on each. An entry is a view of the page it is on where that page has it, and a link to its own page where it
   does not; a page names each of the other two once where it can (the hub: the outlook and the record; the record:
   the hub and the outlook), and the outlook page lists every chart. A fifth element makes an entry a family: one line
   in the list, a "Show" row between its products. */
(function () {
  var OUTLOOK = {label: "Sudden-warming outlook", items: [
    ["ssw", "Sudden-warming odds", "every ensemble, run by run", "ssw sudden stratospheric warming chance probability"],
    ["checklist", "Precursor index", "four wave signals in one number", "precursors ingredients checklist index"],
    ["clock", "Coupling clock", "when a warming could reach the surface", "downward coupling timing"],
    ["weeks35", "Weeks 3–5", "every GEFS and GEPS member’s week", "extended range weak vortex"]]};
  var HUB = [
    {label: "The vortex", ico: "❄", items: [
      ["vortex","Strength, every model","wind, height and temperature, to day 15 and day 35","ssw sudden stratospheric warming polar vortex forecast u60 zonal wind weeks 3-5 verification skill error",
        {label: "Show", items: [["vortex","Days 1–15"],["vortex35","Days 1–35"],["verify","How recent runs verified"]]}],
      ["t10","Maps","temperature, winds and heights, to 1 hPa","map maps temperature warming loop geopotential 1 hpa stratopause mesosphere",
        {label: "Show", items: [["t10","10 hPa temperature"],["vwinds","Winds, days 1–15"],["vloop35","Winds, days 1–35"],["z100","100 hPa height"],["upperstrat","Upper stratosphere"]]}],
      ["z10m","Every member","each member’s 10 hPa height and anomaly","members stamps postage 10 hpa height anomaly ensemble"],
      ["vshape","Split or displaced","the vortex’s shape, member by member","split displacement displaced shape"]]},
    {label: "What is driving it", ico: "\u{1F30A}", items: [
      ["heatflux","Heat flux, 100 hPa","with the SSW warning meter","vt eddy heat flux warning meter wave driving record",
        {label: "Show", items: [["heatflux","Days 1–15"],["heatflux35","Days 1–35"],["fluxrec","Against the record"]]}],
      ["waves","Planetary waves 1 and 2","maps at 500, 100 and 10 hPa","wave1 wave2 planetary compass",
        {label: "Show", items: [["waves","Maps"],["compass","Wave compass"]]}],
      ["epflux","E–P flux and the waveguide","GEFS to 1 hPa; reflection; the momentum budget","ep flux eliassen palm waveguide reflection refractive torque momentum budget",
        {label: "Show", items: [["epflux","E–P flux"],["refract","Refractive index"],["reflect","Regional reflection"],["mbudget","Momentum budget"]]}]]},
    {label: "Is it reaching the surface", ico: "\u{1F30E}", items: [
      ["fdrip15","Dripping paint","the polar cap, ground to 10 hPa","descent downward coupling polar cap height",
        {label: "Show", items: [["fdrip15","Days 1–15"],["fdrip","Days 1–35"]]}],
      ["descent","Downward coupling","is it reaching the troposphere?","downward coupling surface imprint residual tem descent",
        {label: "Show", items: [["descent","Propagation monitor"],["dwatch","Descent watch"],["pdescent","Descent over the cap"]]}],
      ["telecon","AO, NAO and the polar cap","at the surface and 500 hPa","ao nao arctic oscillation north atlantic oscillation surface sea level pressure arctic high blocking",
        {label: "Show", items: [["telecon","AO and NAO"],["polarcap","Polar cap: sea level and 500 hPa"]]}]]},
    {label: "The season ahead", ico: "\u{1F5D3}", items: [
      ["c3svortex","December vortex: C3S multi-model","calibrated on the 1993–2016 hindcast","seasonal",
        {label: "Show", items: [["c3svortex","The month"],["c3svdaily","Day by day"]]}],
      ["s5vortex","SEAS5, seven months ahead","vortex, QBO, annular mode, waves","seasonal ssw",
        {label: "Show", items: [["s5vortex","Vortex, QBO, annular mode"],["s5ssw","Sudden-warming risk"]]}]]}
  ];
  var RECORD = {label: "Record and background", ico: "⌛", items: [
      ["qbo","QBO","radiosondes and the zero-wind line","quasi biennial oscillation",
        {label: "Show", items: [["qbo","From radiosondes"],["qbozl","Zero-wind line"]]}],
      ["bdc","Brewer–Dobson circulation","upwelling, tape recorder, age of air","upwelling water vapor mls age of air",
        {label: "Show", items: [["bdc","Circulation"],["tape","Water-vapour tape recorder"],["aoa","Age of air"]]}],
      ["shwinters","Past winters and warmings","every winter since 1980","history ssw list catalogue catalog major warmings",
        {label: "Show", items: [["shwinters","Every winter"],["shssw","Sudden warmings"]]}],
      ["shdrip","How a warming unfolds","down to the surface, and what moves first","impacts surface ao nao temperature cold",
        {label: "Show", items: [["shdrip","Dripping paint"],["shfollow","What usually follows"],["shtiming","Who moves first"],["shmbudget","Momentum budget"]]}],
      ["shqbo","What sets the odds","the QBO and El Niño","el nino enso la nina odds this winter",
        {label: "Show", items: [["shqbo","The QBO"],["shenso","El Niño"],["shseason","This winter’s odds"]]}]]};
  function words(g) { return g.items.map(function (p) { return p[1] + " " + p[3]; }).join(" "); }
  function linked(g, page) {              // a group as links to the page that holds its charts
    return {label: g.label, ico: g.ico, items: g.items.map(function (p) { return [page + "#" + p[0], p[1], p[2], p[3]]; })};
  }
  // the hub's entries that the outlook page shows itself, under its own view ids
  var OWN = {heatflux: "kind", epflux: "reflect", descent: "surface"};
  window.STRAT_NAV = {
    open: ["Sudden-warming outlook", "The vortex", "What is driving it", "Is it reaching the surface"],
    groups: function (page) {
      var outlook = ["/ssw.html", OUTLOOK.label, "odds, precursor index, coupling clock, weeks 3–5", words(OUTLOOK)];
      if (page === "record")
        return [RECORD, {label: "Forecasts", ico: "❄", items: [
          ["/stratosphere.html", "The polar vortex, every model", "its strength, what is driving it, the surface",
            HUB.map(words).join(" ")], outlook]}];
      if (page === "hub") {
        var groups = HUB.map(function (g) { return {label: g.label, ico: g.ico, items: g.items.slice()}; });
        groups[0].items.unshift(outlook);
        groups.push({label: RECORD.label, ico: RECORD.ico, items: [
          ["/strat-record.html", "The QBO, the circulation and past winters", "every winter and warming since 1980", words(RECORD)]]});
        return groups;
      }
      // the outlook page: its own views, then every chart of the other two as links
      return [{label: OUTLOOK.label, items: OUTLOOK.items}].concat(HUB.map(function (g) {
        return {label: g.label, ico: g.ico, items: g.items.map(function (p) {
          return [OWN[p[0]] || "/stratosphere.html#" + p[0], p[1], p[2], p[3]];
        })};
      }), [linked(RECORD, "/strat-record.html")]);
    }
  };
})();
