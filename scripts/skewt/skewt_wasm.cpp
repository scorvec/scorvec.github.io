// SHARPlib → WASM wrapper for the client-side Skew-T explorer.
// Inputs are parallel float arrays (SI units: Pa, m MSL, K, m/s), surface first,
// strictly decreasing pressure. Outputs: a 40-float parameter block plus three
// parcel virtual-temperature traces (SB / 100-hPa ML / MU) for drawing.
//
// Native test:  clang++ -std=c++17 -O2 -DTEST_MAIN -Iinclude skewt_wasm.cpp \
//                 src/SHARPlib/*.cpp src/SHARPlib/params/*.cpp -o /tmp/skewt_test
// WASM build:   see build_wasm.sh
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <cstddef>
#include <vector>

#include <SHARPlib/constants.h>
#include <SHARPlib/params/winter.h>
#include <SHARPlib/interp.h>
#include <SHARPlib/layer.h>
#include <SHARPlib/parcel.h>
#include <SHARPlib/params/convective.h>
#include <SHARPlib/thermo.h>
#include <SHARPlib/winds.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define KEEP EMSCRIPTEN_KEEPALIVE
#else
#define KEEP
#endif

using namespace sharp;

// out[] layout (all floats; MISSING = -9999):
//  0 sb_cape   1 sb_cinh   2 sb_lcl_p   3 sb_lfc_p   4 sb_el_p
//  5 ml_cape   6 ml_cinh   7 ml_lcl_p   8 ml_lfc_p   9 ml_el_p
// 10 mu_cape  11 mu_cinh  12 mu_lcl_p  13 mu_lfc_p  14 mu_el_p
// 15 pwat_mm  16 lr_0_3km 17 lr_3_6km
// 18 shr6_u   19 shr6_v   20 shr1_u    21 shr1_v
// 22 bunkR_u  23 bunkR_v  24 bunkL_u   25 bunkL_v
// 26 srh1_R   27 srh3_R   28 eff_bot_p 29 eff_top_p
// 30 eff_srh_R 31 eff_shear_mag 32 scp 33 stp
// 34 mu_lpl_p 35 sb_lcl_hght_agl
// 36 sb_li500 37 ml_li500 38 mu_li500  (K, vs env virtual temp)
// 39 dcape    40 sb_cape_0_3km         41 mu_ncape (J/kg per m)
// 42 ecape_mu 43 ship 44 ecape_sb 45 ecape_ml 46 pbl_top (Pa)
// 47-48 eff-layer bunkers RM  49-50 corfidi upshear  51-52 corfidi downshear
// 53-54 dendritic growth zone (Pa)  55 snow squall parameter

// The C++ and the JS must agree on how many floats compute_sounding() writes.
// They have silently drifted twice (JS malloc'd 48 while C++ wrote 56 -> heap
// overflow, "memory access out of bounds"). OUT_N is now the ONLY definition,
// a static_assert catches an overflow at compile time, and JS asks for the size
// rather than hardcoding it — so the two can no longer disagree.
constexpr int OUT_N = 64;

extern "C" {

KEEP int out_size() { return OUT_N; }

static int compute_sounding_impl(const float* pres, const float* hght,
                                 const float* tmpk, const float* dwpk,
                                 const float* uwin, const float* vwin, const int N,
                                 float* out, float* sb_vt, float* ml_vt, float* mu_vt);

// A SHARPlib throw is an unrecoverable abort in WASM — it kills the whole
// module and the page shows "Aborted(undefined)". Catch everything here so one
// pathological sounding degrades to an error code instead of taking the app down.
KEEP int compute_sounding(const float* pres, const float* hght,
                          const float* tmpk, const float* dwpk,
                          const float* uwin, const float* vwin, const int N,
                          float* out, float* sb_vt, float* ml_vt, float* mu_vt) {
    try {
        return compute_sounding_impl(pres, hght, tmpk, dwpk, uwin, vwin, N,
                                     out, sb_vt, ml_vt, mu_vt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "compute_sounding: %s\n", e.what());
        return 2;
    } catch (...) {
        return 2;
    }
}

// ECAPE is given only for a parcel with this much CAPE (J/kg, the effective-inflow layer's own bar). Under it the
// result is the storm-relative inflow's kinetic energy alone: a parcel with 16 J/kg of CAPE under a 60 m/s jet came
// out at 500 J/kg, and ranked in its station's top 1 %.
static const float ECAPE_MIN_CAPE = 100.0f;

// compute_ecape4: the HRRR ECAPE grid (scripts/ecape/ecape_grid.cpp) needs only ML/MU CAPE and ML/MU ECAPE on 1.9
// million columns an hour, not the whole explorer analysis of compute_sounding() (SB parcel and its ECAPE, DCAPE,
// kinematics, composites, winter, PBL, SHIP). This is exactly the code path of compute_sounding_impl for those four
// numbers (same ML parcel, same effective-inflow MU search and fallbacks, same MSE profile and ECAPE calls), stopping
// there. Writes out[5], out[10], out[42], out[45] like compute_sounding.
// Stable-column screen: a parcel can be positively buoyant above its source only where its theta-e exceeds the
// environment's saturated theta-e. If every candidate source level in the
// lowest 400 hPa (the MU search depth) and the 100-hPa mixed-layer parcel stay at least `g_screen_k` below the minimum
// saturated theta-e above them, no parcel has CAPE: ML/MU CAPE are 0 and ECAPE is not computed - exactly what the full
// path returns for such a column. The margin absorbs the lifter-vs-formula difference and the virtual-temperature effect.
// Measured on two full HRRR hours (7.6 M values each): mismatches vs the unscreened kernel
// 3,334 / 1,110 at 1 K, 202 / 12 at 2 K, 6 / 0 at 2.5 K, none at 3 K and 4 K. 4 K keeps a full kelvin of headroom and is
// still exact; kernel time 54.8 s (full analysis) -> 48.7 s (lean) -> 43.5 s (lean + screen). < 0 = off.
static float g_screen_k = 4.0f;
extern "C" KEEP void set_ecape_screen(float k) { g_screen_k = k; }

static int compute_ecape4_impl(const float* pres, const float* hght, const float* tmpk, const float* dwpk,
                               const float* uwin, const float* vwin, const int N, float* out, float* ml_vt, float* mu_vt) {
    if (N < 5) return 1;
    out[5] = out[10] = out[42] = out[45] = MISSING;
    std::vector<float> mixr(N), vtmp(N), thta(N), buoy(N), scratch(N);
    for (int i = 0; i < N; ++i) {
        mixr[i] = mixratio(pres[i], dwpk[i]);
        vtmp[i] = virtual_temperature(tmpk[i], mixr[i]);
        thta[i] = theta(pres[i], tmpk[i], THETA_REF_PRESSURE);
    }
    if (g_screen_k >= 0.0f) {
        std::vector<float> minabove(N);                       // min saturated theta-e strictly above level k
        float m = 1e9f;
        for (int k = N - 1; k >= 0; --k) { minabove[k] = m; m = std::min(m, thetae(pres[k], tmpk[k], tmpk[k])); }
        bool can = false;
        for (int k = 0; k < N - 1 && pres[0] - pres[k] <= 40000.0f && !can; ++k)
            can = thetae(pres[k], tmpk[k], dwpk[k]) + g_screen_k >= minabove[k];
        if (!can) {
            PressureLayer mix0(pres[0], pres[0] - 10000.0f);
            Parcel ml0 = Parcel::mixed_layer_parcel(mix0, pres, hght, thta.data(), mixr.data(), N);
            can = thetae(ml0.pres, ml0.tmpk, ml0.dwpk) + g_screen_k >= minabove[0];
        }
        if (!can) { out[5] = 0.0f; out[10] = 0.0f; return 0; }   // no parcel can be buoyant: CAPE 0, no ECAPE
    }
    lifter_wobus lifter;
    std::fill(ml_vt, ml_vt + N, MISSING);
    std::fill(mu_vt, mu_vt + N, MISSING);
    PressureLayer mix_lyr(pres[0], pres[0] - 10000.0f);
    Parcel ml = Parcel::mixed_layer_parcel(mix_lyr, pres, hght, thta.data(), mixr.data(), N);
    ml.lift_parcel(lifter, pres, ml_vt, N);
    buoyancy(ml_vt, vtmp.data(), buoy.data(), N);
    ml.cape_cinh(pres, hght, buoy.data(), N);
    Parcel mu;
    PressureLayer eff = effective_inflow_layer(lifter, pres, hght, tmpk, dwpk, vtmp.data(), scratch.data(),
                                               buoy.data(), N, 100.0f, -250.0f, &mu);
    if (mu.pres == MISSING || eff.bottom == MISSING) {
        PressureLayer mu_lyr(pres[0], pres[0] - 40000.0f);
        mu = Parcel::most_unstable_parcel(mu_lyr, lifter, pres, hght, tmpk, vtmp.data(), dwpk, mu_vt, buoy.data(), N);
    }
    if (mu.pres == MISSING) {
        int kbest = 0;
        float tebest = -1e9f;
        for (int i = 0; i < N && pres[0] - pres[i] <= 40000.0f; ++i) {
            const float te = thetae(pres[i], tmpk[i], dwpk[i]);
            if (te > tebest) { tebest = te; kbest = i; }
        }
        mu = Parcel(pres[kbest], tmpk[kbest], dwpk[kbest], LPL::MU);
    }
    std::fill(mu_vt, mu_vt + N, MISSING);
    mu.lift_parcel(lifter, pres, mu_vt, N);
    buoyancy(mu_vt, vtmp.data(), buoy.data(), N);
    mu.cape_cinh(pres, hght, buoy.data(), N);
    out[5] = ml.cape; out[10] = mu.cape;
    if (mu.cape >= ECAPE_MIN_CAPE || ml.cape >= ECAPE_MIN_CAPE) {
        const float sfc = hght[0];
        std::vector<float> mse(N);
        for (int i = 0; i < N; ++i) {
            const float q = mixr[i] / (1.0f + mixr[i]);
            mse[i] = moist_static_energy(hght[i] - sfc, tmpk[i], q);
        }
        if (mu.cape >= ECAPE_MIN_CAPE) out[42] = entrainment_cape(pres, hght, tmpk, mse.data(), uwin, vwin, N, &mu);
        if (ml.cape >= ECAPE_MIN_CAPE) out[45] = entrainment_cape(pres, hght, tmpk, mse.data(), uwin, vwin, N, &ml);
    }
    return 0;
}

extern "C" KEEP int compute_ecape4(const float* pres, const float* hght, const float* tmpk, const float* dwpk,
                                   const float* uwin, const float* vwin, const int N, float* out, float* ml_vt, float* mu_vt) {
    try {
        return compute_ecape4_impl(pres, hght, tmpk, dwpk, uwin, vwin, N, out, ml_vt, mu_vt);
    } catch (...) {
        return 2;
    }
}

static int compute_sounding_impl(const float* pres, const float* hght,
                                 const float* tmpk, const float* dwpk,
                                 const float* uwin, const float* vwin, const int N,
                                 float* out, float* sb_vt, float* ml_vt, float* mu_vt) {
    if (N < 5) return 1;
    for (int i = 0; i < OUT_N; ++i) out[i] = MISSING;
    std::vector<float> mixr(N), vtmp(N), thta(N), buoy(N), scratch(N);
    for (int i = 0; i < N; ++i) {
        mixr[i] = mixratio(pres[i], dwpk[i]);
        vtmp[i] = virtual_temperature(tmpk[i], mixr[i]);
        thta[i] = theta(pres[i], tmpk[i], THETA_REF_PRESSURE);
    }
    lifter_wobus lifter;
    std::fill(sb_vt, sb_vt + N, MISSING);
    std::fill(ml_vt, ml_vt + N, MISSING);
    std::fill(mu_vt, mu_vt + N, MISSING);

    // --- parcels -----------------------------------------------------------
    Parcel sb = Parcel::surface_parcel(pres[0], tmpk[0], dwpk[0]);
    sb.lift_parcel(lifter, pres, sb_vt, N);
    buoyancy(sb_vt, vtmp.data(), buoy.data(), N);
    sb.cape_cinh(pres, hght, buoy.data(), N);

    PressureLayer mix_lyr(pres[0], pres[0] - 10000.0f);
    Parcel ml = Parcel::mixed_layer_parcel(mix_lyr, pres, hght, thta.data(),
                                           mixr.data(), N);
    ml.lift_parcel(lifter, pres, ml_vt, N);
    buoyancy(ml_vt, vtmp.data(), buoy.data(), N);
    ml.cape_cinh(pres, hght, buoy.data(), N);

    // effective inflow layer + its most-unstable parcel (SPC convention)
    Parcel mu;
    PressureLayer eff = effective_inflow_layer(
        lifter, pres, hght, tmpk, dwpk, vtmp.data(), scratch.data(),
        buoy.data(), N, 100.0f, -250.0f, &mu);
    if (mu.pres == MISSING || eff.bottom == MISSING) {
        // no effective inflow layer (e.g. strongly capped) — plain MU search
        PressureLayer mu_lyr(pres[0], pres[0] - 40000.0f);
        mu = Parcel::most_unstable_parcel(mu_lyr, lifter, pres, hght, tmpk,
                                          vtmp.data(), dwpk, mu_vt,
                                          buoy.data(), N);
    }
    if (mu.pres == MISSING) {
        // fully capped: zero CAPE everywhere, so the MU search returns its
        // default parcel — use the max-thetae parcel so the row stays honest
        int kbest = 0;
        float tebest = -1e9f;
        for (int i = 0; i < N && pres[0] - pres[i] <= 40000.0f; ++i) {
            const float te = thetae(pres[i], tmpk[i], dwpk[i]);
            if (te > tebest) { tebest = te; kbest = i; }
        }
        mu = Parcel(pres[kbest], tmpk[kbest], dwpk[kbest], LPL::MU);
    }
    // re-lift the winning MU parcel so its trace is in mu_vt
    std::fill(mu_vt, mu_vt + N, MISSING);
    mu.lift_parcel(lifter, pres, mu_vt, N);
    buoyancy(mu_vt, vtmp.data(), buoy.data(), N);
    mu.cape_cinh(pres, hght, buoy.data(), N);

    // --- thermo ------------------------------------------------------------
    const float pwat = precipitable_water(PressureLayer(pres[0], pres[N - 1]),
                                          pres, mixr.data(), N);
    const float lr03 = lapse_rate(HeightLayer(0.0f, 3000.0f), hght, tmpk, N);
    const float lr36 = lapse_rate(HeightLayer(3000.0f, 6000.0f), hght, tmpk, N);

    // --- kinematics (MSL height layers; coord = MSL heights) ---------------
    const float sfc = hght[0];
    // SHARPlib HeightLayers are AGL (it adds height[0] itself): passing MSL
    // layers double-counted station elevation in every shear/SRH.
    WindComponents shr6 = wind_shear(HeightLayer(0.0f, 6000.0f), hght,
                                     uwin, vwin, N);
    WindComponents shr1 = wind_shear(HeightLayer(0.0f, 1000.0f), hght,
                                     uwin, vwin, N);
    WindComponents bunkR = storm_motion_bunkers(pres, hght, uwin, vwin, N,
                                                HeightLayer(0.0f, 6000.0f),
                                                HeightLayer(0.0f, 6000.0f),
                                                false, false);
    WindComponents bunkL = storm_motion_bunkers(pres, hght, uwin, vwin, N,
                                                HeightLayer(0.0f, 6000.0f),
                                                HeightLayer(0.0f, 6000.0f),
                                                true, false);
    const float srh1 = helicity(HeightLayer(0.0f, 1000.0f), bunkR, hght,
                                uwin, vwin, N);
    const float srh3 = helicity(HeightLayer(0.0f, 3000.0f), bunkR, hght,
                                uwin, vwin, N);

    float eff_srh = MISSING, eff_shear_mag = MISSING;
    float scp = MISSING, stp = MISSING;
    if (eff.bottom != MISSING && eff.top != MISSING && mu.eql_pressure != MISSING) {
        eff_srh = helicity(eff, bunkR, pres, uwin, vwin, N);
        // effective bulk shear: EIL bottom → 50% of the MU parcel EL height.
        // SHARPlib THROWS if the layer is degenerate/inverted (and a throw is a
        // hard abort in WASM), so validate the bounds before constructing it.
        const float eil_bot_hght = interp_pressure(eff.bottom, pres, hght, N);
        const float el_hght = interp_pressure(mu.eql_pressure, pres, hght, N);
        const bool layer_ok = (eil_bot_hght != MISSING) && (el_hght != MISSING) &&
                              std::isfinite(eil_bot_hght) && std::isfinite(el_hght) &&
                              (el_hght > eil_bot_hght + 1.0f);
        WindComponents eshr{MISSING, MISSING};
        if (layer_ok) {
            const float half_hght = eil_bot_hght + 0.5f * (el_hght - eil_bot_hght);
            if (half_hght > eil_bot_hght)
                eshr = wind_shear(HeightLayer(eil_bot_hght - sfc, half_hght - sfc),
                                  hght, uwin, vwin, N);
        }
        if (eshr.u != MISSING) {
            eff_shear_mag = std::sqrt(eshr.u * eshr.u + eshr.v * eshr.v);
            scp = supercell_composite_parameter(mu.cape, eff_srh, eff_shear_mag);
            const float ml_lcl_agl = (ml.lcl_pressure != MISSING)
                ? interp_pressure(ml.lcl_pressure, pres, hght, N) - sfc : MISSING;
            stp = significant_tornado_parameter(ml, ml_lcl_agl, eff_srh,
                                                eff_shear_mag);
        }
    }

    const float sb_lcl_agl = (sb.lcl_pressure != MISSING)
        ? interp_pressure(sb.lcl_pressure, pres, hght, N) - sfc : MISSING;

    // 500-hPa lifted index per parcel (env virtual temp vs parcel trace);
    // only meaningful when the parcel lifted (valid LCL) and 500 mb is in range
    auto li_of = [&](Parcel& pcl, float* trace) -> float {
        if (pcl.pres == MISSING || pcl.lcl_pressure == MISSING ||
            pres[N - 1] > 50000.0f)
            return MISSING;
        return pcl.lifted_index(50000.0f, pres, vtmp.data(), trace, N);
    };
    const float sb_li = li_of(sb, sb_vt);
    const float ml_li = li_of(ml, ml_vt);
    const float mu_li = li_of(mu, mu_vt);

    // DCAPE: min-thetae parcel in the lowest 400 hPa, wet-bulbed and brought
    // down moist-adiabatically to the surface; integrate its buoyancy deficit.
    float dcape = MISSING;
    {
        int kmin = -1;
        float temin = 1e9f;
        for (int i = 0; i < N && pres[0] - pres[i] <= 40000.0f; ++i) {
            const float te = thetae(pres[i], tmpk[i], dwpk[i]);
            if (te < temin) { temin = te; kmin = i; }
        }
        if (kmin > 0) {
            const float twb = wetbulb(lifter, pres[kmin], tmpk[kmin], dwpk[kmin]);
            double acc = 0.0;
            for (int i = kmin; i >= 1; --i) {
                const float tp_hi = (i == kmin) ? twb
                    : wetlift(pres[kmin], twb, pres[i]);
                const float tp_lo = wetlift(pres[kmin], twb, pres[i - 1]);
                // the saturated parcel's virtual temperature against the environment's
                const float tv_hi = virtual_temperature(tp_hi, mixratio(pres[i], tp_hi));
                const float tv_lo = virtual_temperature(tp_lo, mixratio(pres[i - 1], tp_lo));
                const float b_hi = (tv_hi - vtmp[i]) / vtmp[i];
                const float b_lo = (tv_lo - vtmp[i - 1]) / vtmp[i - 1];
                acc += 9.80665 * 0.5 * (b_hi + b_lo) * (hght[i] - hght[i - 1]);
            }
            dcape = acc < 0.0 ? (float)(-acc) : 0.0f;
        }
    }

    // low-level (0-3 km AGL) positive buoyancy of the SB parcel
    double c3 = 0.0;
    {
        const float htop = sfc + 3000.0f;
        for (int i = 1; i < N && hght[i - 1] < htop; ++i) {
            const float b0 = (sb_vt[i - 1] - vtmp[i - 1]) / vtmp[i - 1];
            const float b1 = (sb_vt[i] - vtmp[i]) / vtmp[i];
            if (b0 > 0.0f || b1 > 0.0f) {
                const float dz = std::min(hght[i], htop) - hght[i - 1];
                c3 += 9.80665 * 0.5 * (std::max(b0, 0.0f) + std::max(b1, 0.0f)) * dz;
            }
        }
    }

    float mu_ncape = MISSING;
    if (mu.lfc_pressure != MISSING && mu.eql_pressure != MISSING && mu.cape > 0) {
        const float dz = interp_pressure(mu.eql_pressure, pres, hght, N) -
                         interp_pressure(mu.lfc_pressure, pres, hght, N);
        if (dz > 0) mu_ncape = mu.cape / dz;
    }

    // --- ECAPE: Peters et al. (2023) entraining CAPE for the MU parcel ------
    std::vector<float> mse(N);
    for (int i = 0; i < N; ++i) {
        const float q = mixr[i] / (1.0f + mixr[i]);        // specific humidity
        mse[i] = moist_static_energy(hght[i] - sfc, tmpk[i], q);
    }
    float ecape = MISSING, ecape_sb = MISSING, ecape_ml = MISSING;
    if (mu.cape >= ECAPE_MIN_CAPE)
        ecape = entrainment_cape(pres, hght, tmpk, mse.data(), uwin, vwin, N, &mu);
    if (sb.cape >= ECAPE_MIN_CAPE)
        ecape_sb = entrainment_cape(pres, hght, tmpk, mse.data(), uwin, vwin, N, &sb);
    if (ml.cape >= ECAPE_MIN_CAPE)
        ecape_ml = entrainment_cape(pres, hght, tmpk, mse.data(), uwin, vwin, N, &ml);

    // --- effective-layer Bunkers + Corfidi MCS vectors -----------------------
    // SPC uses the EFFECTIVE inflow layer for storm motion, not a fixed 0-6 km —
    // it matters for elevated storms, where the fixed layer is simply wrong.
    WindComponents eff_bunkR{MISSING, MISSING};
    if (eff.bottom != MISSING && eff.top != MISSING && mu.pres != MISSING) {
        eff_bunkR = storm_motion_bunkers(pres, hght, uwin, vwin, N, eff, mu, false);
    }
    // Corfidi upshear/downshear: MCS propagation vectors
    WindComponents corf_up{MISSING, MISSING}, corf_dn{MISSING, MISSING};
    {
        auto c = mcs_motion_corfidi(pres, hght, uwin, vwin, N);
        corf_up = c.first;
        corf_dn = c.second;
    }

    // --- winter parameters ---------------------------------------------------
    // Dendritic growth zone: the -12 to -18 C layer where dendritic snow crystals
    // grow fastest. A deep, SATURATED DGZ is what produces big fluffy aggregates
    // and high snow-to-liquid ratios; a dry DGZ gives poor, dense snow.
    PressureLayer dgz = dendritic_layer(pres, tmpk, N);
    const float dgz_bot = dgz.bottom, dgz_top = dgz.top;

    // Snow squall parameter (SHARPlib): needs 2 m wet-bulb, 0-2 km mean RH,
    // 0-2 km theta-e change, and 0-2 km mean wind.
    float ssp = MISSING;
    {
        const float wb2m = wetbulb(lifter, pres[0], tmpk[0], dwpk[0]);
        float rh_sum = 0.0f, wsp_sum = 0.0f;
        int cnt = 0;
        float te_top = MISSING;
        const float z2 = hght[0] + 2000.0f;
        for (int i = 0; i < N; ++i) {
            if (hght[i] > z2) break;
            rh_sum += relative_humidity(pres[i], tmpk[i], dwpk[i]);
            wsp_sum += std::sqrt(uwin[i] * uwin[i] + vwin[i] * vwin[i]);
            te_top = thetae(pres[i], tmpk[i], dwpk[i]);
            ++cnt;
        }
        if (cnt > 1 && te_top != MISSING) {
            const float mean_rh = rh_sum / cnt;
            const float mean_wsp = wsp_sum / cnt;
            const float dte = te_top - thetae(pres[0], tmpk[0], dwpk[0]);
            ssp = snow_squall_parameter(wb2m, mean_rh, dte, mean_wsp);
        }
    }

    // --- PBL top (mixing depth) ---------------------------------------------
    // pbl_top scans theta-v for the first level exceeding the surface value by
    // `offset` K — i.e. the top of the well-mixed layer. Returns pressure (Pa).
    std::vector<float> thetav(N);
    for (int i = 0; i < N; ++i)
        thetav[i] = theta(pres[i], vtmp[i], THETA_REF_PRESSURE);
    const float pbl_p = pbl_top(pres, thetav.data(), N, 0.5f);

    // --- SHIP: significant hail parameter -----------------------------------
    const float lr75 = lapse_rate(PressureLayer(70000.0f, 50000.0f), pres, hght, tmpk, N);
    const float t500k = interp_pressure(50000.0f, pres, tmpk, N);
    float fzl_agl = MISSING;
    for (int i = 1; i < N; ++i) {
        if (tmpk[i - 1] >= 273.15f && tmpk[i] < 273.15f) {
            const float f = (273.15f - tmpk[i - 1]) / (tmpk[i] - tmpk[i - 1]);
            fzl_agl = hght[i - 1] + f * (hght[i] - hght[i - 1]) - sfc; break;
        }
    }
    const float shr6_mag = (shr6.u != MISSING)
        ? std::sqrt(shr6.u * shr6.u + shr6.v * shr6.v) : MISSING;
    float ship = MISSING;
    if (mu.cape > 0 && fzl_agl != MISSING && shr6_mag != MISSING && t500k != MISSING)
        ship = significant_hail_parameter(mu, lr75, t500k, fzl_agl, shr6_mag);

    const float o[] = {
        sb.cape, sb.cinh, sb.lcl_pressure, sb.lfc_pressure, sb.eql_pressure,
        ml.cape, ml.cinh, ml.lcl_pressure, ml.lfc_pressure, ml.eql_pressure,
        mu.cape, mu.cinh, mu.lcl_pressure, mu.lfc_pressure, mu.eql_pressure,
        pwat, lr03, lr36,
        shr6.u, shr6.v, shr1.u, shr1.v,
        bunkR.u, bunkR.v, bunkL.u, bunkL.v,
        srh1, srh3, eff.bottom, eff.top,
        eff_srh, eff_shear_mag, scp, stp,
        mu.pres, sb_lcl_agl,
        sb_li, ml_li, mu_li, dcape, (float)c3, mu_ncape,
        ecape, ship, ecape_sb, ecape_ml, pbl_p,
        eff_bunkR.u, eff_bunkR.v,                 // 47 48
        corf_up.u, corf_up.v, corf_dn.u, corf_dn.v,   // 49-52
        dgz_bot, dgz_top, ssp,                        // 53 54 55
    };
    static_assert(sizeof(o) / sizeof(float) <= OUT_N,
                  "compute_sounding writes more floats than OUT_N — grow OUT_N");
    for (size_t i = 0; i < sizeof(o) / sizeof(float); ++i) out[i] = o[i];
    return 0;
}

// moist + dry adiabat tracer for background lines: lift a parcel from
// (start_pres, start_tmpk) and fill tmpk at each pressure in pres[].
KEEP void trace_adiabat(const float start_pres, const float start_tmpk,
                        const float start_dwpk, const float* pres,
                        float* out_tmpk, const int N) {
    lifter_wobus lifter;
    float plcl, tlcl;
    drylift(start_pres, start_tmpk, start_dwpk, plcl, tlcl);
    for (int i = 0; i < N; ++i) {
        if (pres[i] >= plcl) {
            out_tmpk[i] = theta(start_pres, start_tmpk, pres[i]);
        } else {
            out_tmpk[i] = lifter(plcl, tlcl, pres[i]);
        }
    }
}
}  // extern "C"

#ifdef TEST_MAIN
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
int main(int argc, char** argv) {
    // read the mirror CSV format (header + rows)
    std::ifstream f(argv[1]);
    std::string line;
    std::getline(f, line);  // header
    std::vector<float> P, H, T, D, U, V;
    float last_p = 1e9f;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> c;
        while (std::getline(ss, tok, ',')) c.push_back(tok);
        if (c.size() < 13) continue;
        try {
            float p = std::stof(c[3]) * 100.0f;         // hPa → Pa
            float h = std::stof(c[4]);
            float t = std::stof(c[5]) + 273.15f;        // C → K
            float d = std::stof(c[6]) + 273.15f;
            float wd = std::stof(c[11]), ws = std::stof(c[12]);
            if (p >= last_p || p < 2000.0f) continue;
            last_p = p;
            P.push_back(p); H.push_back(h); T.push_back(t); D.push_back(d);
            U.push_back(-ws * std::sin(wd * 3.14159265f / 180.0f));
            V.push_back(-ws * std::cos(wd * 3.14159265f / 180.0f));
        } catch (...) { continue; }
    }
    const int N = (int)P.size();
    std::vector<float> out(64), sbv(N), mlv(N), muv(N);
    int rc = compute_sounding(P.data(), H.data(), T.data(), D.data(), U.data(),
                              V.data(), N, out.data(), sbv.data(), mlv.data(),
                              muv.data());
    printf("rc=%d N=%d\n", rc, N);
    printf("SB: CAPE %.0f CINH %.0f LCL %.0f hPa LFC %.0f EL %.0f\n",
           out[0], out[1], out[2] / 100, out[3] / 100, out[4] / 100);
    printf("ML: CAPE %.0f CINH %.0f LCL %.0f\n", out[5], out[6], out[7] / 100);
    printf("MU: CAPE %.0f CINH %.0f (LPL %.0f hPa)\n", out[10], out[11], out[34] / 100);
    printf("PWAT %.1f mm  LR 0-3 %.1f  3-6 %.1f K/km\n", out[15], out[16], out[17]);
    printf("shear6 %.1f m/s  SRH1 %.0f SRH3 %.0f  effSRH %.0f effShr %.1f\n",
           std::hypot(out[18], out[19]), out[26], out[27], out[30], out[31]);
    printf("SCP %.1f STP %.1f  bunkersR (%.1f,%.1f)\n", out[32], out[33], out[22], out[23]);
    return 0;
}
#endif
