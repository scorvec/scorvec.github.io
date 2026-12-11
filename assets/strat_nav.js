/* The stratosphere pages' one list of plots (stratosphere.html and ssw.html): the same groups, names and order on
   both. An entry is a view of the page it is on where that page has it, and a link to the other page where it does
   not. A fifth element makes an entry a family: one line in the list, a "Show" row between its products. */
(function () {
  var OUTLOOK = {label: "Sudden-warming outlook", items: [
    ["ssw", "Sudden-warming odds", "every ensemble, run by run", "ssw sudden stratospheric warming chance probability"],
    ["checklist", "Warming checklist", "the ingredients past warmings had", "precursors ingredients"],
    ["clock", "Coupling clock", "when a warming could reach the surface", "downward coupling timing"],
    ["weeks35", "Weeks 3–5", "every GEFS and GEPS member’s week", "extended range weak vortex"]]};
  var HUB = [
    {label: "The vortex", ico: "❄", items: [
      ["vortex","Vortex strength, every model","wind, height and temperature, to day 15 and day 35","ssw sudden stratospheric warming polar vortex forecast u60 zonal wind split displacement displaced weeks 3-5",
        {label: "Show", items: [["vortex","Days 1–15"],["vshape","Split or displaced"],["vortex35","Days 1–35"]]}],
      ["t10","Maps of the vortex","temperature, winds and heights, to 1 hPa","map maps temperature warming loop geopotential 1 hpa stratopause mesosphere",
        {label: "Show", items: [["t10","10 hPa temperature"],["vwinds","Winds, days 1–15"],["vloop35","Winds, days 1–35"],["z100","100 hPa height"],["upperstrat","Upper stratosphere"]]}],
      ["fdrip15","Dripping paint","the polar cap, ground to 10 hPa","descent downward coupling polar cap height",
        {label: "Show", items: [["fdrip15","Days 1–15"],["fdrip","Days 1–35"]]}],
      ["verify","How the recent runs verified","the last two weeks against the analysis","verification skill error"]]},
    {label: "Waves and heat flux", ico: "\u{1F30A}", items: [
      ["heatflux","Eddy heat flux, 100 hPa","with the SSW warning meter","vt heat flux warning meter wave driving record",
        {label: "Show", items: [["heatflux","Days 1–15"],["heatflux35","Days 1–35"],["fluxrec","Against the record"]]}],
      ["waves","Planetary waves 1 and 2","maps at 500, 100 and 10 hPa","wave1 wave2 planetary",
        {label: "Show", items: [["waves","Maps"],["compass","Wave compass"]]}],
      ["epflux","E–P flux and the waveguide","GEFS to 1 hPa; reflection, every ensemble","ep flux eliassen palm waveguide reflection",
        {label: "Show", items: [["epflux","E–P flux"],["refract","Refractive index"],["reflect","Regional reflection"]]}],
      ["mbudget","Momentum budget","what drives the vortex today","torque"]]},
    {label: "Down to the surface", ico: "\u{1F30E}", items: [
      ["descent","Downward coupling","is it reaching the troposphere?","downward coupling surface imprint residual tem descent",
        {label: "Show", items: [["descent","Propagation monitor"],["dwatch","Descent watch"],["pdescent","Descent over the cap"]]}],
      ["telecon","At the surface","AO, NAO and the polar cap","ao nao arctic oscillation north atlantic oscillation surface sea level pressure arctic high blocking",
        {label: "Show", items: [["telecon","AO and NAO"],["polarcap","Polar cap: sea level and 500 hPa"]]}]]},
    {label: "The season ahead", ico: "\u{1F5D3}", items: [
      ["c3svortex","December vortex: C3S multi-model","calibrated on the 1993–2016 hindcast","seasonal",
        {label: "Show", items: [["c3svortex","The month"],["c3svdaily","Day by day"]]}],
      ["s5vortex","SEAS5, seven months ahead","vortex, QBO, annular mode, polar cap","seasonal ssw",
        {label: "Show", items: [["s5vortex","Vortex, QBO, annular mode"],["s5ssw","Sudden-warming risk"],["s5cap","Polar-cap heights"]]}],
      ["shseason","This winter's odds","QBO and ENSO, model-based"]]},
    {label: "The QBO and today's analyses", ico: "\u{1F6F0}", items: [
      ["qbo","QBO","radiosondes and the zero-wind line","quasi biennial oscillation",
        {label: "Show", items: [["qbo","From radiosondes"],["qbozl","Zero-wind line"]]}],
      ["bdc","Brewer–Dobson circulation","upwelling, tape recorder, age of air","upwelling water vapor mls age of air",
        {label: "Show", items: [["bdc","Circulation"],["tape","Water-vapour tape recorder"],["aoa","Age of air"]]}]]},
    {label: "History and studies", ico: "⌛", items: [
      ["shwinters","Past winters and warmings","every winter since 1980","history ssw list catalogue catalog major warmings",
        {label: "Show", items: [["shwinters","Every winter"],["shssw","Sudden warmings"]]}],
      ["shdrip","How a warming unfolds","down to the surface, and what moves first","impacts surface ao nao temperature cold",
        {label: "Show", items: [["shdrip","Dripping paint"],["shfollow","What usually follows"],["shtiming","Who moves first"],["shmbudget","Momentum budget"]]}],
      ["shqbo","What sets the odds","the QBO and El Niño","el nino enso la nina",
        {label: "Show", items: [["shqbo","The QBO"],["shenso","El Niño"]]}]]}
  ];
  // the hub's entries that the outlook page shows itself, under its own view ids
  var OWN = {vortex: "vortex", heatflux: "kind", epflux: "reflect", descent: "surface"};
  window.STRAT_NAV = {
    open: ["Sudden-warming outlook", "The vortex", "Waves and heat flux"],
    groups: function (page) {
      var hub = page === "hub";
      var outlook = {label: OUTLOOK.label, items: OUTLOOK.items.map(function (p) {
        return hub ? ["/ssw.html#" + p[0]].concat(p.slice(1)) : p;
      })};
      return [outlook].concat(HUB.map(function (g) {
        return {label: g.label, ico: g.ico, items: g.items.map(function (p) {
          return hub ? p : [OWN[p[0]] || "/stratosphere.html#" + p[0], p[1], p[2], p[3]];
        })};
      }));
    }
  };
})();
