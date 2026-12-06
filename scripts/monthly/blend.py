"""Blend Claude's statistical forecast with the dynamical models: the C3S seasonal systems at every lead, then, for
next month, the whole 35-day GEFS and GEPS runs.

Stage 1, C3S (apply_c3s). The multi-system mean of the C3S issue published two days before the outlook (c3s_em.py:
seven systems from six centres, CanSIPS's two components pooled, each group weighing the same), over the target's
months, is a second predictor beside the statistical forecast:

    forecast = a(x) * statistical + b(x) * C3S,     a, b >= 0

with the weights at each point from the non-negative regression of the statistical consolidation (normal equations
smoothed over ~2500 km, ridge-damped toward zero), fitted on the 24 hindcast years 1993-2016 against the statistical
forecast's cross-validated hindcast. C3S anomalies are against each system's own 1993-2016 hindcast; the observed
1993-2016 mean anomaly moves them to 1991-2020. In that hindcast (September and October issues, every target to
lead 6) the C3S mean beat the statistical forecast for 2 m temperature (e.g. December-February ACC 0.39 against
0.19), precipitation and 500 hPa height, and the free blend matched or beat C3S alone; an anchored blend (the
statistical weight pulled toward 1, as for GEFS) scored worse, so the weights here are free.

Stage 2, GEFS and GEPS (apply_models, next month only). The GEFS run of the 15th (gefs_guide.py) and the newest GEPS
run on or before it (geps_guide.py, Mondays and Thursdays) reach the 15th-19th of the target month. Averaged, they
give two predictors: their mean over the target month's days they reach, and over their days before the month (the
lead-in: the state the month starts from). The blend is

    forecast = a(x) * stage-1 forecast + b(x) * models in the month + c(x) * models' lead-in,     a, b, c >= 0

fitted on the years the reforecasts share (GEFS 2000-2019, GEPS 2001-2020) against the stage-1 forecast's
cross-validated hindcast (2001-2016 when C3S entered). Beside the statistical forecast over 2001-2019 GEPS alone beat
GEFS alone for all three variables and the two averaged did best (twelve-month mean ACC 500 hPa 0.18, 2 m
temperature 0.34, precipitation 0.18, against GEFS's 0.15, 0.30, 0.15; separate weights for the two scored the same,
with more to fit). Either model alone stands in when the other has no run. The stage-1 forecast is already calibrated on its own
hindcast, so a is pulled toward 1 (a ridge penalty as strong as the years' own data, PRIOR) rather than toward 0:
refitted freely on 20 years the statistical weight fell to ~0.3, damping the whole forecast for a sampling accident
of those years. b and c are damped toward 0. The lead-in enters for temperature only (gefs_guide.LEAD).

Each stage is cross-validated (each year's weights fitted without that year) and issued for a variable only where it
beats the forecast before it in that comparison (hemispheric mean-square error); otherwise that forecast stands, and
the page says so. When issued, its probabilities take the statistical forecast's 1981-onward error spread scaled by
the stage's mean-square-error ratio on the shared years, and its skill mask is the statistical forecast's, plus the
points where the stage's own hindcast is significant.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c3s_em as CE
import forecast as F
import gefs_guide as GG
import geps_guide as PG
import mo_method as M

PRIOR = 1.0  # ridge pulling the stage-1 weight toward 1, in units of its own smoothed sum of squares
MODELS = (GG, PG)  # the month's 35-day runs: GEFS and GEPS
MIN_YEARS = 15


def anchored_weights(X: np.ndarray, Y: np.ndarray, K: np.ndarray) -> np.ndarray:
    """X (n, k, P) [base forecast, model predictors...], Y (n, P) -> (P, k) >= 0 from the smoothed normal equations,
    the base forecast's weight ridge-pulled toward 1 (PRIOR) and the others toward 0 (the consolidation ridge)."""
    A = np.einsum("qp,pij->qij", K, np.einsum("nip,njp->pij", X, X))
    b = K @ np.einsum("nip,np->pi", X, Y)
    lam = np.zeros_like(A)
    for i in range(A.shape[1]):
        lam[:, i, i] = (PRIOR if i == 0 else M.CONS_RIDGE) * A[:, i, i]
    b[:, 0] += PRIOR * A[:, 0, 0]
    return M.nnls_batched(A + lam, b)


def obs_clim(A: M.Archive, v: str, month: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The target month's anomalies over 1991-2020 (m, P) and its tercile bounds (an update's whole month)."""
    x = M.month_series(A.cal[v], A.years, month, int(A.years[0]))[:, M.nh_rows(v)].reshape(len(A.years), -1)
    a = M.clim_anom(x, A.years)
    c = (A.years >= M.CLIM[0]) & (A.years <= M.CLIM[1]) & np.isfinite(a).all(1)
    lo, hi = np.percentile(a[c], [100 / 3, 200 / 3], axis=0)
    return a[c], lo, hi


def scores(cv: np.ndarray, Y: np.ndarray, clim: np.ndarray, lo, hi, w) -> dict:
    """Cross-validated scores of a hindcast cv (n, P) against Y: mean hemispheric ACC, mean point correlation, MSE
    and RPSS of tercile probabilities (equal chances where the leave-one-out skill is not significant)."""
    n = len(cv)
    err = Y - cv
    pb, pa = np.zeros_like(cv), np.zeros_like(cv)
    for j in range(n):
        keep = np.arange(n) != j
        sk = F.bh_mask(F.skill_p(cv[keep], Y[keep]), 0.10)
        b_, a_ = F.terciles(cv[j], err[keep], lo, hi, clim)
        pb[j], pa[j] = np.where(sk, b_, 1 / 3), np.where(sk, a_, 1 / 3)
    cat = np.greater_equal(Y, lo).astype(int) + np.greater(Y, hi)
    rps = ((pb - (cat == 0)) ** 2 + ((1 - pa) - (cat <= 1)) ** 2).sum(0)
    ref = ((1 / 3 - (cat == 0)) ** 2 + (2 / 3 - (cat <= 1)) ** 2).sum(0)
    r = F.corr(cv, Y)
    return {
        "acc": float(np.mean([F.acc(cv[j], Y[j], w) for j in range(n)])),
        "r": float((w * r).sum() / w.sum()),
        "mse": float((w * (err**2).mean(0)).sum() / w.sum()),
        "rpss": float(1 - (w * rps).sum() / (w * ref).sum()),
        "r_map": r,
    }


def base(res: dict, o: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(years, cross-validated hindcast, observed, error scale) of the forecast a stage builds on: the statistical
    forecast's, or an earlier stage's when that was issued."""
    if "base_cv" in o:
        return o["base_years"], o["base_cv"], o["base_obs"], o["err_scale"]
    return np.array(res["hindcast_years"]), o["hind_cv"], o["hind_obs"], 1.0


def stage(o: dict, years: np.ndarray, Xh: np.ndarray, Y: np.ndarray, live: list | None, names: list[str],
          free: bool, scale0: float, carry=None) -> dict:  # fmt: skip
    """Fit, cross-validate and (if it wins) issue one stage. Xh (n, k, P): [base hindcast, predictors...] on `years`,
    live: the k live inputs (or None for a skill-only run). carry (k,): the share of the years' observed mean anomaly
    each column has added (a model's base moved onto 1991-2020); cross-validation takes that mean without the held-out
    year, so the year never informs its own forecast. Switches o's issued forecast when the stage beats the base;
    returns the stage's record."""
    K = M.sphere_kernel()
    w = F.hemi_weights()
    fit = M.consolidation_weights if free else anchored_weights
    n = len(years)
    carry = np.zeros(Xh.shape[1]) if carry is None else np.asarray(carry, float)
    d = (Y.mean(0) - Y) / (n - 1)  # each year's leave-one-out observed mean minus the all-years mean
    cv = np.zeros_like(Y)
    for j in range(n):
        keep = np.arange(n) != j
        Xj = Xh + carry[None, :, None] * d[j][None, None, :]
        cv[j] = np.einsum("pk,kp->p", fit(Xj[keep], Y[keep], K), Xj[j])
    beta = fit(Xh, Y, K)
    clim, lo, hi = o["clim_anoms"], o["tlo"], o["thi"]
    Xloo = Xh + carry[None, :, None] * d[:, None, :]
    sc = {nm: scores(Xloo[:, i], Y, clim, lo, hi, w) for i, nm in enumerate(names)}
    sc["blend"] = scores(cv, Y, clim, lo, hi, w)
    win = sc["blend"]["mse"] < sc[names[0]]["mse"]
    rec = {
        "years": [int(years[0]), int(years[-1])],
        "n": n,
        "scores": {k: {kk: round(vv, 3) for kk, vv in d.items() if kk != "r_map"} for k, d in sc.items()},
        "weight_nh": {nm: round(float((w * beta[:, i]).sum() / w.sum()), 3) for i, nm in enumerate(names)},
        "issued": False,
    }
    if live is None or "fc" not in o:
        return rec
    fc_b = np.einsum("pk,kp->p", beta, np.stack(live))
    o[f"{names[1]}_beta"] = beta.astype(np.float32)
    o[f"{names[1]}_blend_fc"] = fc_b.astype(np.float32)
    if win:
        # the issued forecast becomes the blend: the statistical forecast's long-hindcast error spread, scaled by
        # the stage's mean-square-error ratio on the shared years, and its skill mask widened by the points where
        # the stage's own hindcast is significant. The stage was chosen because its ratio is under 1, on 15 to 24
        # years, so the ratio flatters it: the spread is narrowed by the ratio's 90th percentile over resampled years
        # (never widened), and the masks' tests are held to one false-discovery rate together (F.bh_union).
        ratio = sc["blend"]["mse"] / sc[names[0]]["mse"]
        eb, e0 = ((w * (Y - x) ** 2).sum(1) for x in (cv, Xh[:, 0]))
        pick = np.random.default_rng(20261116).integers(0, n, (2000, n))
        used = min(1.0, float(np.percentile(eb[pick].sum(1) / e0[pick].sum(1), 90)))
        scale = scale0 * np.sqrt(used)
        err = (o["hind_obs"] - o["hind_cv"]) * scale
        r = sc["blend"]["r_map"]
        o["sig_p"] = [*o["sig_p"], F.skill_p(cv, Y)]
        sig = F.bh_union(o["sig_p"], 0.10)
        b_, a_ = F.terciles(fc_b, err, lo, hi, clim)
        if "stat_fc" not in o:  # the statistical forecast, kept for the page and the record
            for key in ("fc", "p_below", "p_above", "p_below_raw", "p_above_raw", "sig"):
                o[f"stat_{key}"] = o[key]
        o["fc"] = fc_b
        o["p_below_raw"], o["p_above_raw"] = b_, a_
        o["p_below"], o["p_above"] = np.where(sig, b_, 1 / 3), np.where(sig, a_, 1 / 3)
        o["sig"] = sig
        o["issued_r"] = r
        o["base_years"], o["base_cv"], o["base_obs"], o["err_scale"] = years, cv, Y, scale
        rec["issued"] = True
        rec["mse_ratio"] = round(float(ratio), 3)
        rec["mse_ratio_used"] = round(used, 3)
    return rec


def apply_c3s(res: dict, issue: str, month: int, span: int, realtime: bool = True) -> dict:
    """Stage 1: res['c3s'][v] holds the comparison; where the blend wins, res['vars'][v] is switched to it (the C3S
    multi-system mean kept under c3s_fc, on the 1991-2020 base)."""
    res["c3s"] = {}
    for v, o in res["vars"].items():
        t = CE.target(issue, v, month, span, live=realtime)
        if t is None:
            continue
        hy, hcv, hobs, scale0 = base(res, o)
        use = [y for y in t["years"] if y in hy]
        if len(use) < MIN_YEARS:
            continue
        ih = [int(np.where(hy == y)[0][0]) for y in use]
        ic = [int(np.where(t["years"] == y)[0][0]) for y in use]
        Y = hobs[ih]
        shift = Y.mean(0)  # observed 1993-2016 mean anomaly: the C3S base (1993-2016) onto 1991-2020
        Xh = np.stack([hcv[ih], t["hind"][ic] + shift], 1)
        live = None
        if realtime and t.get("live") is not None:
            o["c3s_fc"] = (t["live"] + shift).astype(np.float32)
            live = [o["fc"], o["c3s_fc"]]
        rec = stage(o, np.array(use), Xh, Y, live, ["stat", "c3s"], free=True, scale0=scale0, carry=[0.0, 1.0])
        rec["systems"] = t["systems"]
        rec["issue"] = issue
        res["c3s"][v] = rec
    return res


def mean_of(parts: dict, shift: dict) -> np.ndarray:
    """The models' mean of one predictor, each on 1991-2020 (shift: what a model's table needs added)."""
    return np.mean([x + shift[k] for k, x in parts.items()], 0)


def apply_models(res: dict, target_year: int, month: int, realtime: bool = True) -> dict:
    """Stage 2 (next month): the 35-day GEFS and GEPS runs (gefs_guide, geps_guide), their target-window and lead-in
    anomalies averaged into one predictor each, either model alone when only one has a run for the issue.
    res['blend'][v] holds the comparison; where the blend wins, res['vars'][v] is switched to it (the models' two
    predictors kept under models_fc and lead_fc). GEPS's tables hold anomalies about their own 2001-2020 mean; the
    observed mean anomaly of the years puts them on 1991-2020 beside GEFS's."""
    res["blend"] = {}
    lives = {mod.NAME: mod.live(target_year, month) for mod in MODELS} if realtime else {}
    lives = {k: g for k, g in lives.items() if g is not None}
    if realtime and not lives:
        print("no GEFS or GEPS run for this issue: the forecast stands without them", flush=True)
        return res
    names_used = [mod.NAME for mod in MODELS if not realtime or mod.NAME in lives]
    for v, o in res["vars"].items():
        tabs = {mod.NAME: mod.hindcast(month, v) for mod in MODELS if mod.NAME in names_used}
        tabs = {k: t for k, t in tabs.items() if t is not None}
        if not tabs:
            continue
        hy, hcv, hobs, scale0 = base(res, o)
        use = [y for y in hy if all(y in t[0] for t in tabs.values())]
        if len(use) < MIN_YEARS:
            continue
        ih = [int(np.where(hy == y)[0][0]) for y in use]
        Y = hobs[ih]
        shift = {k: Y.mean(0) if k == PG.NAME else 0.0 for k in tabs}
        uses_lead = v in GG.LEAD and all(t[2] is not None for t in tabs.values())
        rows = {k: [int(np.where(t[0] == y)[0][0]) for y in use] for k, t in tabs.items()}
        cols = [hcv[ih], mean_of({k: t[1][rows[k]] for k, t in tabs.items()}, shift)]
        if uses_lead:
            cols.append(mean_of({k: t[2][rows[k]] for k, t in tabs.items()}, shift))
        names = ["base", "models", "lead"] if uses_lead else ["base", "models"]
        live = None
        if realtime and "fc" in o:
            o["models_fc"] = mean_of({k: lives[k][v] for k in tabs}, shift).astype(np.float32)
            live = [o["fc"], o["models_fc"].astype(np.float64)]
            if uses_lead:
                o["lead_fc"] = mean_of({k: lives[k][f"{v}_lead"] for k in tabs}, shift).astype(np.float32)
                live.append(o["lead_fc"].astype(np.float64))
        share = (PG.NAME in tabs) / len(tabs)  # GEPS's part of the models' mean carries the observed mean
        carry = [0.0] + [share] * (len(cols) - 1)
        rec = stage(o, np.array(use), np.stack(cols, 1), Y, live, names, free=False, scale0=scale0, carry=carry)
        rec["models"] = list(tabs)
        if live is not None:
            rec["runs"] = {k: {"init": lives[k]["init"], "days": [1, int(lives[k]["ndays"])]} for k in tabs}
        res["blend"][v] = rec
    return res
