/* The stratosphere pages' one list of plots, the same on ssw.html, reflection.html, stratosphere.html and strat-record.html
   (STAGE.oneList): an entry is a question, a "Show" row switches between its charts, and a chart that another page
   holds is a link to it. Entry: [name, search words, [[page, product id, name in the Show row], ...]]. */
(function () {
  var PAGE = {outlook: "/ssw.html", hub: "/stratosphere.html", record: "/strat-record.html", reflection: "/reflection.html"};
  var LIST = [
    {label: "Forecasts", items: [
      ["Is a sudden warming coming?", "ssw sudden stratospheric warming odds chance probability summary precursors ingredients checklist index kind wave-1 wave-2 bottom-up top-down direction", [
        ["outlook","ssw","Chance, every ensemble"],["outlook","checklist","Precursor index"],["outlook","kind","Event type"]]],
      ["How strong is the vortex?", "polar vortex wind height temperature u60 zonal wind weeks 3-5 strength verification skill error run to run", [
        ["hub","vortex","Days 1–15"],["hub","vortex35","Extended range"],["hub","verify","How recent runs did"]]],
      ["Every member", "members stamps postage 10 hpa height anomaly ensemble split displacement displaced shape", [
        ["hub","z10m","Maps"],["hub","vshape","Split or displaced"]]],
      ["What is driving it?", "vt eddy heat flux warning meter wave driving wave1 wave2 planetary waves ep flux eliassen palm waveguide", [
        ["hub","heatflux","Heat flux, days 1–15"],["hub","heatflux35","Heat flux, extended range"],["hub","waves","Waves 1 and 2"],["hub","epflux","E–P flux"]]],
      ["Are waves being reflected?", "reflection index siberia canada alaska ridge hudson bay north america messori downward wave events surface pressure", [
        ["reflection","chance","Chance of an event"],["reflection","vortex","Each member's vortex"],["reflection","index","Every ensemble"],["reflection","members","What its members do next"],["reflection","after","After past events, observed"],["reflection","model","After past events, in the model"],["reflection","events","Past events"]]],
      ["Will it reach the surface?", "dripping paint descent downward coupling polar cap height surface imprint ao nao arctic north atlantic oscillation sea level pressure arctic high blocking", [
        ["hub","fdrip15","Dripping paint, days 1–15"],["hub","fdrip","Dripping paint, extended range"],["outlook","surface","Chance of a response"],["hub","telecon","AO and NAO"],["hub","polarcap","Polar-cap pressure"]]],
      ["The season ahead", "seasonal ssw chance odds winter c3s ecmwf seas5 meteo-france dwd cmcc eccc ukmo jma monthly date timing", [
        ["hub","season","Vortex and warming chance"]]]]},
    {label: "Maps", items: [
      ["Ensemble map loops", "map temperature warming loop geopotential winds", [
        ["hub","t10","10 hPa temperature"],["hub","vwinds","Winds, days 1–15"],["hub","vloop35","Winds, days 1–35"],["hub","z100","100 hPa height"]]],
      ["Upper stratosphere", "stratopause mesosphere 1 hpa 2 hpa 5 hpa temperature isentropes potential temperature sinking descent vertical motion", [
        ["hub","upperstrat","Upper stratosphere"]]],
      ["Zoomable model maps", "gfs gdps aifs geos potential vorticity pv level isentropic", "/strat-models.html"]]},
    {label: "Technical diagnostics", items: [
      ["Wave driving in detail", "percentile record compass wave phase torque momentum budget geos", [
        ["hub","fluxrec","Heat flux against the record"],["hub","compass","Wave phase"],["hub","mbudget","Momentum budget"]]],
      ["Downward propagation in detail", "surface imprint residual tem descent watch vertical motion", [
        ["hub","descent","Surface imprint index"],["hub","dwatch","Members reaching 500 hPa"],["hub","pdescent","Vertical motion over the cap"]]]]},
    {label: "QBO and history", items: [
      ["The QBO", "quasi biennial oscillation radiosondes zero wind line", [
        ["record","qbo","Radiosonde winds"],["record","qbozl","Zero-wind line"]]],
      ["Past winters and warmings", "history ssw catalogue catalog major warmings composites dripping paint impacts surface ao nao temperature cold lead lag precursors el nino enso la nina odds this winter momentum budget", [
        ["record","shwinters","Every winter since 1980"],["record","shssw","Every sudden warming"],["record","shdrip","Average warming, height by level"],["record","shfollow","Surface weather after"],["record","shtiming","Lead and lag of each signal"],["record","shmbudget","Momentum budget"],["record","shqbo","Odds by QBO"],["record","shenso","Odds by El Niño"],["record","shseason","This winter's odds"]]],
      ["Brewer–Dobson circulation", "upwelling water vapor vapour tape recorder mls age of air", [
        ["record","bdc","Circulation"],["record","tape","Water vapour (tape recorder)"],["record","aoa","Age of air"]]]]}
  ];
  window.STRAT_NAV = {
    groups: function (page) {
      return LIST.map(function (g) { return {label: g.label, items: g.items.map(function (e) {
        if (typeof e[2] === "string") return [e[2], e[0], "", e[1]];
        var row = e[2].map(function (m) { return [m[0] === page ? m[1] : PAGE[m[0]] + "#" + m[1], m[2]]; });
        return [row[0][0], e[0], "", e[1], {label: "Show", items: row}];
      })}; });
    }
  };
})();
