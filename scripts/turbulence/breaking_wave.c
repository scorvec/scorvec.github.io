/* The time steps of breaking_wave.py's Slice, the same sums in the same order, for speed. Built and called by
   fast_wave.py, which also compares the two. Fields are [level][column], round along the slice; `nz` layers, w on
   nz + 1 faces. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef REAL real;

typedef struct {
    int nz, nx, n_short;
    real dx, dz, dt, g, cp, mix, prandtl, off, damp;
    const real *jac, *jac_u, *tilt_w, *tilt_u, *hold, *hold_w, *th0, *thw0, *u0, *v0, *rtw, *rtu, *stiff;
    const real *low[3], *gam[3], *inv[3];
    real *u, *v, *w, *th, *pi, *edr;
} slice_t;

#define ROW(a, k) ((a) + (size_t)(k) * nx)
#define FOR(i) for (int i = 0; i < nx; i++)
#define L(i) ((i) ? (i) - 1 : nx - 1)
#define R(i) ((i) < nx - 1 ? (i) + 1 : 0)

/* a row with three columns added at each end */
static void wrap(const real *q, real *p, int nx) {
    memcpy(p + 3, q, nx * sizeof(real));
    for (int j = 0; j < 3; j++) p[j] = q[nx - 3 + j], p[nx + 3 + j] = q[j];
}

static void left(const real *q, real *o, int nx) {
    o[0] = (real)0.5 * (q[0] + q[nx - 1]);
    for (int i = 1; i < nx; i++) o[i] = (real)0.5 * (q[i] + q[i - 1]);
}

static void right(const real *q, real *o, int nx) {
    for (int i = 0; i < nx - 1; i++) o[i] = (real)0.5 * (q[i] + q[i + 1]);
    o[nx - 1] = (real)0.5 * (q[nx - 1] + q[0]);
}

/* o = -u dq/dx - s dq/dzeta, 5th-order upwind along and 3rd-order in the vertical */
static void carried(const real *q, const real *u, const real *s, real *o, int n, int nx, real dx, real dz, real *pad,
                    real *ends) {
    const real cx = 1 / (60 * dx), cz = 1 / (12 * dz);
    real *b1 = ends, *b2 = ends + nx, *t1 = ends + 2 * nx, *t2 = ends + 3 * nx;
    FOR(i) {
        b1[i] = 2 * q[i] - ROW(q, 1)[i];
        b2[i] = 2 * b1[i] - q[i];
        t1[i] = 2 * ROW(q, n - 1)[i] - ROW(q, n - 2)[i];
        t2[i] = 2 * t1[i] - ROW(q, n - 1)[i];
    }
    for (int k = 0; k < n; k++) {
        const real *m = ROW(q, k), *uu = ROW(u, k), *ss = ROW(s, k);
        const real *l = k > 0 ? ROW(q, k - 1) : b1, *ll = k > 1 ? ROW(q, k - 2) : k == 1 ? b1 : b2;
        const real *r = k < n - 1 ? ROW(q, k + 1) : t1, *rr = k < n - 2 ? ROW(q, k + 2) : k == n - 2 ? t1 : t2;
        real *out = ROW(o, k);
        wrap(m, pad, nx);
        const real *c = pad + 3;
        FOR(i) {
            real a = -uu[i] * (45 * (c[i + 1] - c[i - 1]) - 9 * (c[i + 2] - c[i - 2]) + (c[i + 3] - c[i - 3])) +
                     (real)fabs(uu[i]) * (c[i + 3] + c[i - 3] - 6 * (c[i + 2] + c[i - 2]) + 15 * (c[i + 1] + c[i - 1]) - 20 * c[i]);
            real b = -ss[i] * (8 * (r[i] - l[i]) - (rr[i] - ll[i])) -
                     (real)fabs(ss[i]) * (rr[i] + ll[i] - 4 * (r[i] + l[i]) + 6 * m[i]);
            out[i] = a * cx + b * cz;
        }
    }
}

/* d/dz over the jacobian, one-sided at the ends */
static void rise(const real *q, const real *jac, real *o, int k, int nz, int nx, real dz) {
    int a = k ? k - 1 : 0, b = k < nz - 1 ? k + 1 : k;
    real c = 1 / ((b - a) * dz);
    const real *lo = ROW(q, a), *hi = ROW(q, b);
    FOR(i) o[i] = (hi[i] - lo[i]) * c / jac[i];
}

static void mixed(const slice_t *s, const real *q, const real *kk, real share, const real *q0, real *o, real *t) {
    const int nz = s->nz, nx = s->nx;
    const real cx = 1 / s->dx;
    real *below = t, *side = t + nx, *kl = t + 2 * nx;
    memset(below, 0, nx * sizeof(real));
    for (int k = 0; k < nz; k++) {
        const real *a = ROW(q, k), *ka = ROW(kk, k), *z = q0 ? ROW(q0, k) : NULL;
        real *out = ROW(o, k);
        left(ka, kl, nx);
        FOR(i) {
            int l = L(i);
            real d = a[i] - a[l];
            if (z) d -= z[i] - z[l];
            side[i] = share * kl[i] * d * cx;
        }
        FOR(i) {
            real dz = s->dz * s->jac[i], up = 0;
            if (k < nz - 1) up = share * (real)0.5 * (ROW(kk, k + 1)[i] + ka[i]) * (ROW(q, k + 1)[i] - a[i]) / dz;
            out[i] = (up - below[i]) / dz + (side[R(i)] - side[i]) * cx;
            below[i] = up;
        }
    }
}

static void push(const slice_t *s, const real *pi, real *o, real *t) {
    const int nz = s->nz, nx = s->nx;
    const real cx = 1 / s->dx;
    for (int k = 0; k < nz; k++) {
        int a = k ? k - 1 : 0, b = k < nz - 1 ? k + 1 : k;
        const real c = (real)0.5 / ((b - a) * s->dz), *lo = ROW(pi, a), *hi = ROW(pi, b), *p = ROW(pi, k);
        const real *tu = ROW(s->tilt_u, k);
        real *out = ROW(o, k);
        FOR(i) t[i] = hi[i] - lo[i];
        out[0] = (p[0] - p[nx - 1]) * cx - tu[0] * (t[0] + t[nx - 1]) * c / s->jac_u[0];
        for (int i = 1; i < nx; i++) out[i] = (p[i] - p[i - 1]) * cx - tu[i] * (t[i] + t[i - 1]) * c / s->jac_u[i];
    }
}

/* returns 0, or 1 when the air blew up */
int steps(slice_t *s, int count) {
    const int nz = s->nz, nx = s->nx;
    const size_t n = (size_t)nz * nx, nf = n + nx;
    enum { FIELDS = 26 };
    real *mem = malloc((FIELDS * nf + 12 * (size_t)(nx + 8)) * sizeof(real));
    if (!mem) return 1;
    real *f[FIELDS], *t = mem + FIELDS * nf;
    for (int i = 0; i < FIELDS; i++) f[i] = mem + i * nf;
    real *uc = f[0], *wc = f[1], *kk = f[2], *m0 = f[3], *m1 = f[4], *m2 = f[5], *m3 = f[6], *u0c = f[7];
    real *su = f[8], *at = f[9], *sc = f[10], *scl = f[11], *fu = f[12], *fv = f[13], *fw = f[14], *ft = f[15];
    real *un = f[16], *vn = f[17], *wn = f[18], *tn = f[19], *pn = f[20], *work = f[21], *grad = f[22], *thu = f[23];
    real *pa = f[24], *pb = f[25];
    for (int k = 0; k < nz; k++) right(ROW(s->u0, k), ROW(u0c, k), nx), left(ROW(s->th0, k), ROW(thu, k), nx);
    const real cx = 1 / s->dx;
    for (int step = 0; step < count; step++) {
        /* what the eddies do */
        for (int k = 0; k < nz; k++) {
            right(ROW(s->u, k), ROW(uc, k), nx);
            const real *a = ROW(s->w, k), *b = ROW(s->w, k + 1);
            real *o = ROW(wc, k);
            FOR(i) o[i] = (real)0.5 * (a[i] + b[i]);
        }
        for (int k = 0; k < nz; k++) {
            real *ru = t, *rv = t + nx, *rt = t + 2 * nx;
            rise(uc, s->jac, ru, k, nz, nx, s->dz);
            rise(s->v, s->jac, rv, k, nz, nx, s->dz);
            rise(s->th, s->jac, rt, k, nz, nx, s->dz);
            const real *c = ROW(uc, k), *e = ROW(wc, k), *a = ROW(s->w, k), *b = ROW(s->w, k + 1), *z = ROW(s->th0, k);
            FOR(i) {
                int l = L(i), r = R(i);
                real dz = s->dz * s->jac[i], xw = (e[r] - e[l]) * (real)0.5 * cx, xu = (c[r] - c[l]) * (real)0.5 * cx;
                real zw = (b[i] - a[i]) / dz, p = ru[i] + xw;
                real shear = p * p + rv[i] * rv[i] + 2 * xu * xu + 2 * zw * zw;
                real source = shear - s->g * rt[i] / z[i] / s->prandtl;
                source = source > 0 ? source : 0;
                real root = (real)sqrt(source), size = s->mix * s->mix * s->dx * dz, k0 = size * root;
                real most = (real)0.1 * dz * dz / s->dt;
                ROW(kk, k)[i] = k0 < most ? k0 : most;
                ROW(s->edr, k)[i] = size * source * root;
            }
        }
        if (step == count - 1)
            for (size_t i = 0; i < n; i++) s->edr[i] = (real)cbrt(s->edr[i]);
        mixed(s, uc, kk, 1, u0c, work, t);
        for (int k = 0; k < nz; k++) left(ROW(work, k), ROW(m0, k), nx);
        mixed(s, s->v, kk, 1, s->v0, m1, t);
        mixed(s, wc, kk, 1, NULL, m2, t);
        mixed(s, s->th, kk, 1 / s->prandtl, s->th0, m3, t);
        memcpy(un, s->u, n * sizeof(real));
        memcpy(vn, s->v, n * sizeof(real));
        memcpy(wn, s->w, nf * sizeof(real));
        memcpy(tn, s->th, n * sizeof(real));
        memcpy(pn, s->pi, n * sizeof(real));
        for (int stage = 0; stage < 3; stage++) {
            /* the slow changes */
            for (int k = 0; k < nz; k++) right(ROW(un, k), ROW(uc, k), nx);
            for (int k = 0; k <= nz; k++) {
                const real *a = ROW(uc, k ? k - 1 : 0), *b = ROW(uc, k < nz ? k : nz - 1);
                const real *w = ROW(wn, k), *tw = ROW(s->tilt_w, k);
                real *o = ROW(at, k), *q = ROW(su, k), in = k > 0 && k < nz;
                FOR(i) {
                    o[i] = (real)0.5 * (a[i] + b[i]);
                    q[i] = in * (w[i] - tw[i] * o[i]) / s->jac[i];
                }
            }
            for (int k = 0; k < nz; k++) {
                const real *a = ROW(su, k), *b = ROW(su, k + 1);
                real *o = ROW(sc, k);
                FOR(i) o[i] = (real)0.5 * (a[i] + b[i]);
                left(o, ROW(scl, k), nx);
            }
            real *pad = t, *ends = t + nx + 8;
            carried(un, un, scl, fu, nz, nx, s->dx, s->dz, pad, ends);
            carried(vn, uc, sc, fv, nz, nx, s->dx, s->dz, pad, ends);
            carried(tn, uc, sc, ft, nz, nx, s->dx, s->dz, pad, ends);
            carried(wn, at, su, fw, nz + 1, nx, s->dx, s->dz, pad, ends);
            push(s, pn, grad, t);
            for (int k = 0; k < nz; k++) {
                const real *h = ROW(s->hold, k), *z = ROW(s->th0, k), *th = ROW(tn, k);
                real *d = t + nx, *dl = t + 2 * nx, *hl = t;
                FOR(i) d[i] = th[i] - z[i];
                left(d, dl, nx);
                left(h, hl, nx);
                size_t j = (size_t)k * nx;
                FOR(i) {
                    fu[j + i] += m0[j + i] - hl[i] * (un[j + i] - s->u0[j + i]) - s->cp * dl[i] * grad[j + i];
                    fv[j + i] += m1[j + i] - h[i] * (vn[j + i] - s->v0[j + i]);
                    ft[j + i] += m3[j + i] - h[i] * d[i];
                }
            }
            for (int k = 0; k <= nz; k++) {
                size_t j = (size_t)k * nx;
                FOR(i) fw[j + i] -= s->hold_w[j + i] * wn[j + i];
                if (k == 0 || k == nz) continue;
                size_t l = j - nx;
                FOR(i) {
                    real d = (real)0.5 * ((tn[j + i] - s->th0[j + i]) + (tn[l + i] - s->th0[l + i]));
                    real gap = s->cp * (pn[j + i] - pn[l + i]) / (s->jac[i] * s->dz);
                    fw[j + i] += s->g * d / s->thw0[j + i] - d * gap + (real)0.5 * (m2[j + i] + m2[l + i]);
                }
            }
            /* sound, in short steps from the start of the step */
            const int ns = stage == 0 ? 1 : stage == 1 ? s->n_short / 2 : s->n_short;
            const real dt = s->dt / (3 - stage), dts = dt / ns, off = s->off, rest = 1 - s->off, cz = 1 / s->dz;
            const real *low = s->low[stage], *gam = s->gam[stage], *inv = s->inv[stage];
            memcpy(un, s->u, n * sizeof(real));
            memcpy(wn, s->w, nf * sizeof(real));
            memcpy(pn, s->pi, n * sizeof(real));
            memcpy(pa, s->pi, n * sizeof(real));
            for (int q = 0; q < ns; q++) {
                for (size_t i = 0; i < n; i++) work[i] = pn[i] + s->damp * (pn[i] - pa[i]);
                push(s, work, grad, t);
                for (size_t i = 0; i < n; i++) un[i] += dts * (fu[i] - s->cp * thu[i] * grad[i]);
                memcpy(pa, pn, n * sizeof(real));
                for (int k = 0; k < nz; k++) right(ROW(un, k), ROW(uc, k), nx);
                real *below = t, *above = t + nx, *flow = t + 2 * nx;
                FOR(i) below[i] = 0;
                for (int k = 0; k < nz; k++) {
                    size_t j = (size_t)k * nx, h = j + nx;
                    if (k < nz - 1) {
                        FOR(i) above[i] = s->rtw[h + i] * (rest * wn[h + i] - s->tilt_w[h + i] * (real)0.5 * (uc[j + i] + uc[h + i]));
                    } else {
                        FOR(i) above[i] = 0;
                    }
                    FOR(i) flow[i] = s->rtu[j + i] * un[j + i];
                    for (int i = 0; i < nx - 1; i++) pb[j + i] = (flow[i + 1] - flow[i]) * cx + (above[i] - below[i]) * cz;
                    pb[j + nx - 1] = (flow[0] - flow[nx - 1]) * cx + (above[nx - 1] - below[nx - 1]) * cz;
                    FOR(i) pb[j + i] = pn[j + i] - dts * s->stiff[j + i] / s->jac[i] * pb[j + i];
                    real *swap = below;
                    below = above, above = swap;
                }
                for (int k = 1; k < nz; k++) {
                    size_t j = (size_t)k * nx, l = j - nx;
                    const real *lo = low + l, *iv = inv + l;
                    FOR(i) {
                        real b = dts * s->cp * s->thw0[j + i] / (s->jac[i] * s->dz);
                        wn[j + i] += dts * fw[j + i] - b * (rest * (pn[j + i] - pn[l + i]) + off * (pb[j + i] - pb[l + i]));
                    }
                    if (k == 1) {
                        FOR(i) wn[j + i] *= iv[i];
                    } else {
                        FOR(i) wn[j + i] = (wn[j + i] - lo[i] * wn[l + i]) * iv[i];
                    }
                }
                for (int k = nz - 2; k > 0; k--) {
                    size_t j = (size_t)k * nx;
                    const real *ga = gam + j; /* of the row above: rows start at the first face inside */
                    FOR(i) wn[j + i] -= ga[i] * wn[j + nx + i];
                }
                FOR(i) wn[i] = s->tilt_w[i] * uc[i];
                for (int k = 0; k < nz; k++) {
                    size_t j = (size_t)k * nx, h = j + nx;
                    const real a = k > 0 ? off : 0, b = k < nz - 1 ? off : 0;
                    FOR(i) pn[j + i] = pb[j + i] - dts * s->stiff[j + i] / s->jac[i] * (b * s->rtw[h + i] * wn[h + i] - a * s->rtw[j + i] * wn[j + i]) * cz;
                }
            }
            for (size_t i = 0; i < n; i++) vn[i] = s->v[i] + dt * fv[i], tn[i] = s->th[i] + dt * ft[i];
        }
        memcpy(s->u, un, n * sizeof(real));
        memcpy(s->v, vn, n * sizeof(real));
        memcpy(s->w, wn, nf * sizeof(real));
        memcpy(s->th, tn, n * sizeof(real));
        memcpy(s->pi, pn, n * sizeof(real));
    }
    real sum = 0;
    for (size_t i = 0; i < nf; i++) sum += s->w[i] * s->w[i];
    free(mem);
    return !(sum < 1e12);
}
