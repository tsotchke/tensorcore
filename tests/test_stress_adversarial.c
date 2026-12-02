/*
 * tensorcore — adversarial mathematical, physical, and kernel stress suite.
 *
 * Exercises extreme boundary conditions across:
 *   1. Poincare ball (near-boundary c in [1e-4, 1e4], exp/log, Mobius add, PT isometry)
 *   2. Lorentz hyperboloid (extreme boosts ||v||~180, 2000-step walk, PT orthogonality)
 *   3. Sphere & Lie groups SO(3) / SU(2) (antipodal points, theta -> 0 and theta -> pi)
 *   4. Quantum state-vector (1000-gate 8q unitarity) & Lindblad CPTP positivity/purity/trace
 *   5. Metric inverse (singular rejection, ill-conditioned SPD) & 500-step Riemannian Adam
 *   6. GPU kernels (prime/ragged GEMM shapes, extreme-value softmax, ragged high-logit FA2)
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "tensorcore/tensorcore.h"
#include "tensorcore/poincare.h"
#include "tensorcore/lorentz.h"
#include "tensorcore/sphere.h"
#include "tensorcore/torus.h"
#include "tensorcore/lie_groups.h"
#include "tensorcore/quantum_gates.h"
#include "tensorcore/density_matrix.h"
#include "tensorcore/riemannian_adam.h"
#include "tensorcore/geodesic.h"
#include "tensorcore/metric.h"
#include "tensorcore/training.h"

static int g_fails = 0;
static int g_checks = 0;

static void check(int cond, const char* domain, const char* msg, double val) {
    g_checks++;
    if (!cond) {
        g_fails++;
        fprintf(stderr, "[FAIL] %-14s | %-60s | val=%.6e\n", domain, msg, val);
    }
}

static int is_finite_arr(const float* a, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!isfinite(a[i])) return 0;
    return 1;
}

static uint16_t f32_to_f16(float x) {
    union { float f; uint32_t u; } v = {x};
    uint32_t f = v.u, sign = (f >> 16) & 0x8000u;
    int32_t exp = (int32_t)((f >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = f & 0x7FFFFF;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000) >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    int32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t out;
    if (exp == 0) out = sign;
    else if (exp == 31) out = sign | 0x7F800000 | (mant << 13);
    else out = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    union { uint32_t u; float f; } v = {out};
    return v.f;
}

static void stress_poincare(tc_context* ctx) {
    const float curvatures[] = {1e-4f, 1.0f, 100.0f, 1e4f};
    const int D = 16;
    tc_buffer *bX, *bY, *bV, *bOut, *bOut2, *bLam;
    tc_buffer_alloc(ctx, D * sizeof(float), &bX);
    tc_buffer_alloc(ctx, D * sizeof(float), &bY);
    tc_buffer_alloc(ctx, D * sizeof(float), &bV);
    tc_buffer_alloc(ctx, D * sizeof(float), &bOut);
    tc_buffer_alloc(ctx, D * sizeof(float), &bOut2);
    tc_buffer_alloc(ctx, sizeof(float), &bLam);
    float *x, *y, *v, *out, *out2, *lam;
    tc_buffer_map(bX, (void**)&x); tc_buffer_map(bY, (void**)&y);
    tc_buffer_map(bV, (void**)&v); tc_buffer_map(bOut, (void**)&out);
    tc_buffer_map(bOut2, (void**)&out2); tc_buffer_map(bLam, (void**)&lam);

    for (int ci = 0; ci < 4; ++ci) {
        float c = curvatures[ci], R = 1.0f / sqrtf(c);
        memset(x, 0, D * sizeof(float)); memset(y, 0, D * sizeof(float));
        x[0] = 0.999f * R; y[0] = -0.999f * R; y[1] = 0.01f * R;

        memset(v, 0, D * sizeof(float));
        tc_poincare_exp_map(ctx, bX, bV, bOut, c, 1, D);
        float err = 0.0f;
        for (int i = 0; i < D; ++i) err = fmaxf(err, fabsf(out[i] - x[i]));
        check(is_finite_arr(out, D) && err < 1e-4f * R, "poincare", "exp_map(near_boundary, 0) == x", err / R);

        tc_poincare_log_map(ctx, bX, bX, bOut, c, 1, D);
        err = 0.0f;
        for (int i = 0; i < D; ++i) err = fmaxf(err, fabsf(out[i]));
        check(is_finite_arr(out, D) && err < 1e-4f, "poincare", "log_map(near_boundary, x) == 0 (no cancellation)", err);

        for (int i = 0; i < D; ++i) v[i] = 100.0f * R * ((i % 2) ? 1.0f : -1.0f);
        tc_poincare_exp_map(ctx, bX, bV, bOut, c, 1, D);
        float nrm = 0.0f;
        for (int i = 0; i < D; ++i) nrm += out[i] * out[i];
        nrm = sqrtf(nrm);
        check(is_finite_arr(out, D) && nrm < R, "poincare", "exp_map(extreme_v) stays strictly inside ball", nrm / R);

        tc_poincare_mobius_add(ctx, bX, bX, bOut, c, 1, D);
        nrm = 0.0f;
        for (int i = 0; i < D; ++i) nrm += out[i] * out[i];
        nrm = sqrtf(nrm);
        check(is_finite_arr(out, D) && nrm < R, "poincare", "mobius_add(0.999R, 0.999R) strictly inside ball", nrm / R);

        /* Note arg order: (ctx, V, X, Y, out, c, N, D) */
        memset(x, 0, D * sizeof(float)); memset(y, 0, D * sizeof(float)); memset(v, 0, D * sizeof(float));
        x[0] = 0.5f * R; x[1] = 0.2f * R; y[0] = -0.3f * R; y[2] = 0.6f * R;
        v[0] = 0.1f; v[3] = -0.2f; v[5] = 0.15f;
        tc_poincare_parallel_transport(ctx, bV, bX, bY, bOut, c, 1, D);
        tc_poincare_conformal_factor(ctx, bX, bLam, c, 1, D); float lx = lam[0];
        tc_poincare_conformal_factor(ctx, bY, bLam, c, 1, D); float ly = lam[0];
        float nv = 0, npt = 0;
        for (int i = 0; i < D; ++i) { nv += v[i] * v[i]; npt += out[i] * out[i]; }
        float r_before = lx * sqrtf(nv), r_after = ly * sqrtf(npt);
        float rel = fabsf(r_after - r_before) / (r_before + 1e-9f);
        check(is_finite_arr(out, D) && rel < 1e-4f, "poincare", "parallel_transport preserves Riemannian norm", rel);

        tc_poincare_log_map(ctx, bX, bY, bOut, c, 1, D);
        tc_poincare_exp_map(ctx, bX, bOut, bOut2, c, 1, D);
        err = 0.0f;
        for (int i = 0; i < D; ++i) err = fmaxf(err, fabsf(out2[i] - y[i]));
        check(is_finite_arr(out2, D) && err < 1e-4f * R, "poincare", "exp_map(x, log_map(x, y)) == y", err / R);
    }
    tc_buffer_free(ctx, bX); tc_buffer_free(ctx, bY); tc_buffer_free(ctx, bV);
    tc_buffer_free(ctx, bOut); tc_buffer_free(ctx, bOut2); tc_buffer_free(ctx, bLam);
}

static void stress_lorentz(void) {
    const size_t N = 16;
    const float curvatures[] = {1e-3f, 1.0f, 100.0f};
    for (int ci = 0; ci < 3; ++ci) {
        float c = curvatures[ci], inv_c = 1.0f / c;
        float p[16] = {0}, q[16] = {0}, v[16] = {0}, out[16], pt[16];
        p[1] = 2.0f; p[2] = -1.5f;
        tc_lorentz_project(p, N, c);

        for (size_t i = 1; i < N; ++i) v[i] = 15.0f * ((i % 2) ? 1.0f : -1.0f);
        tc_lorentz_tangent_project(p, v, N);
        tc_lorentz_exp(p, v, out, N, c);
        check(is_finite_arr(out, N) && out[0] > 0.0f, "lorentz", "exp_map(extreme_boost ||v||~50) finite & upper sheet", out[0]);

        for (size_t i = 1; i < N; ++i) v[i] = 50.0f * ((i % 2) ? 1.0f : -1.0f);
        tc_lorentz_tangent_project(p, v, N);
        tc_lorentz_exp(p, v, out, N, c);
        check(is_finite_arr(out, N) && out[0] > 0.0f, "lorentz", "exp_map(overflow_boost ||v||~180) no Inf/NaN", out[0]);

        tc_lorentz_log(p, p, out, N, c);
        float maxv = 0.0f;
        for (size_t i = 0; i < N; ++i) maxv = fmaxf(maxv, fabsf(out[i]));
        check(is_finite_arr(out, N) && maxv < 1e-4f, "lorentz", "log_map(p, p) == 0", maxv);

        q[1] = -3.0f; q[3] = 4.0f;
        tc_lorentz_project(q, N, c);
        memset(v, 0, sizeof(v)); v[1] = 0.3f; v[2] = -0.4f; v[4] = 0.5f;
        tc_lorentz_tangent_project(p, v, N);
        tc_lorentz_parallel_transport(p, q, v, pt, N, c);
        float ortho = fabsf(tc_lorentz_minkowski(q, pt, N));
        float n1 = tc_lorentz_inner_product(p, v, v, N);
        float n2 = tc_lorentz_inner_product(q, pt, pt, N);
        float nrel = fabsf(n2 - n1) / (fabsf(n1) + 1e-9f);
        check(is_finite_arr(pt, N) && ortho < 1e-3f && nrel < 1e-3f, "lorentz", "parallel_transport preserves <q,pt>_L=0 & norm", fmaxf(ortho, nrel));

        memcpy(out, p, sizeof(p));
        for (int step = 0; step < 2000; ++step) {
            for (size_t i = 1; i < N; ++i) v[i] = 0.02f * sinf((float)(step * 7 + i));
            tc_lorentz_tangent_project(out, v, N);
            tc_lorentz_exp(out, v, q, N, c);
            memcpy(out, q, sizeof(out));
        }
        float m = tc_lorentz_minkowski(out, out, N);
        double scale_ref = (double)out[0] * (double)out[0] + (double)inv_c;
        double rel = fabs((double)m + (double)inv_c) / scale_ref;
        check(is_finite_arr(out, N) && out[0] > 0.0f && rel < 1e-5, "lorentz", "2000-step geodesic walk stays on hyperboloid", rel);
    }
}

static void stress_sphere_and_lie(void) {
    float p[8] = {1,0,0,0,0,0,0,0}, q[8] = {-1,0,0,0,0,0,0,0}, out[8];
    tc_sphere_log(p, q, out, 8, 1.0f);
    check(is_finite_arr(out, 8), "sphere", "log(p, -p) antipodal finite", out[0]);
    tc_sphere_log(p, p, out, 8, 1.0f);
    check(is_finite_arr(out, 8) && fabsf(out[0]) < 1e-6f, "sphere", "log(p, p) == 0", out[0]);
    float d0 = tc_sphere_distance(p, p, 8, 1.0f);
    check(isfinite(d0) && d0 < 1e-5f, "sphere", "distance(p, p) == 0", d0);

    const float angles[] = {0.0f, 1e-7f, 1e-4f, 1.5707963f, 3.1415926f - 1e-5f, 3.14159265f};
    for (int ai = 0; ai < 6; ++ai) {
        float th = angles[ai];
        float R[9], R2[9], wx, wy, wz;
        float ax = th * 0.57735027f, ay = -th * 0.57735027f, az = th * 0.57735027f;
        tc_so3_exp(ax, ay, az, R);
        float orth_err = 0.0f;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                float s = 0.0f;
                for (int k = 0; k < 3; ++k) s += R[k*3+i] * R[k*3+j];
                orth_err = fmaxf(orth_err, fabsf(s - (i == j ? 1.0f : 0.0f)));
            }
        check(is_finite_arr(R, 9) && orth_err < 1e-5f, "so3", "exp(theta) R^T R == I", orth_err);
        tc_so3_log(R, &wx, &wy, &wz);
        tc_so3_exp(wx, wy, wz, R2);
        float rt_err = 0.0f;
        for (int i = 0; i < 9; ++i) rt_err = fmaxf(rt_err, fabsf(R2[i] - R[i]));
        char buf[64];
        snprintf(buf, sizeof(buf), "exp(log(R)) == R at theta=%.6f", th);
        check(isfinite(wx) && isfinite(wy) && isfinite(wz) && rt_err < 1e-4f, "so3", buf, rt_err);
    }

    const float su_angles[] = {0.0f, 1e-7f, 1.5707963f, 3.14159265f - 1e-5f, 3.14159265f};
    for (int ai = 0; ai < 5; ++ai) {
        float th = su_angles[ai];
        float U[8], U2[8], a, b, c;
        tc_su2_exp(th * 0.6f, th * 0.8f, 0.0f, U);
        tc_su2_log(U, &a, &b, &c);
        tc_su2_exp(a, b, c, U2);
        float rt_err = 0.0f;
        for (int i = 0; i < 8; ++i) rt_err = fmaxf(rt_err, fabsf(U2[i] - U[i]));
        char buf[64];
        snprintf(buf, sizeof(buf), "exp(log(U)) == U at theta=%.6f", th);
        check(isfinite(a) && isfinite(b) && isfinite(c) && rt_err < 1e-4f, "su2", buf, rt_err);
    }
}

static void stress_quantum(void) {
    float rho[8];
    tc_dmstate_zero(rho, 1);
    float X[8] = {0,0, 1,0, 1,0, 0,0};
    tc_dmstate_apply_1q_unitary(rho, 1, 0, X);

    float gamma = 2.0f, sg = sqrtf(gamma);
    float L[8] = {0,0, sg,0, 0,0, 0,0};
    int jq[1] = {0};

    float rho_large[8];
    memcpy(rho_large, rho, sizeof(rho));
    tc_dmstate_lindblad_step(rho_large, 1, NULL, 0, L, jq, 1, 0.8f, 1);
    float tr_re, tr_im;
    tc_dmstate_trace(rho_large, 1, &tr_re, &tr_im);
    float pur = tc_dmstate_purity(rho_large, 1);
    float a = rho_large[0], d = rho_large[6];
    float det = a * d - (rho_large[2]*rho_large[2] + rho_large[3]*rho_large[3]);
    check(a >= -1e-6f && d >= -1e-6f && det >= -1e-6f, "lindblad", "large-dt Lindblad preserves positivity (min_eig >= 0)", fminf(fminf(a, d), det));
    check(fabsf(tr_re - 1.0f) < 1e-5f && fabsf(tr_im) < 1e-5f, "lindblad", "large-dt Lindblad preserves Tr(rho) == 1", fabsf(tr_re - 1.0f));
    check(pur >= 0.5f - 1e-5f && pur <= 1.0f + 1e-5f, "lindblad", "large-dt Lindblad preserves purity in [0.5, 1.0]", pur);

    int32_t ax0[1] = {TC_GATE_X}, qb0[1] = {0};
    tc_pauli_term_t H = {1, ax0, qb0, 1.5f};
    float rho_long[8];
    memcpy(rho_long, rho, sizeof(rho));
    tc_dmstate_lindblad_step(rho_long, 1, &H, 1, L, jq, 1, 10.0f, 500);
    tc_dmstate_trace(rho_long, 1, &tr_re, &tr_im);
    pur = tc_dmstate_purity(rho_long, 1);
    a = rho_long[0]; d = rho_long[6];
    det = a * d - (rho_long[2]*rho_long[2] + rho_long[3]*rho_long[3]);
    float herm_err = fabsf(rho_long[1]) + fabsf(rho_long[7]) +
                     fabsf(rho_long[2] - rho_long[4]) + fabsf(rho_long[3] + rho_long[5]);
    check(herm_err < 1e-5f, "lindblad", "500-step Lindblad preserves Hermiticity", herm_err);
    check(fabsf(tr_re - 1.0f) < 1e-4f, "lindblad", "500-step Lindblad preserves Tr(rho) == 1", fabsf(tr_re - 1.0f));
    check(a >= -1e-5f && d >= -1e-5f && det >= -1e-5f && pur <= 1.0f + 1e-5f, "lindblad", "500-step Lindblad preserves positivity & purity <= 1", pur);

    const int nq = 8;
    const size_t dim = (size_t)1 << nq;
    float* psi = (float*)calloc(2 * dim, sizeof(float));
    tc_qstate_zero(psi, nq);
    for (int g = 0; g < 1000; ++g) {
        int q0 = g % nq, q1 = (g + 1) % nq;
        int pair[2] = {q0, q1};
        float ang = 0.37f * (g + 1);
        tc_qstate_apply_gate(psi, nq, TC_GATE_H, &q0, NULL);
        tc_qstate_apply_gate(psi, nq, TC_GATE_RZ, &q0, &ang);
        tc_qstate_apply_gate(psi, nq, TC_GATE_CNOT, pair, NULL);
    }
    float nsq = tc_qstate_norm_sq(psi, nq);
    check(fabsf(nsq - 1.0f) < 1e-4f, "qstate", "1000-gate 8q circuit preserves ||psi||^2 == 1", fabsf(nsq - 1.0f));
    free(psi);
}

static void stress_metric_and_adam(tc_context* ctx) {
    float sing[16] = {1,2,3,4, 2,4,6,8, 0,0,1,0, 0,0,0,1};
    float inv[16] = {0};
    int rc = tc_metric_inverse(sing, 4, inv);
    check(rc != 0, "metric", "singular matrix rejected cleanly", (double)rc);

    float spd[16] = {1e5f,0,0,0, 0,1e3f,0,0, 0,0,10.0f,0, 0,0,0,1.0f};
    rc = tc_metric_inverse(spd, 4, inv);
    float err = fabsf(inv[0] - 1e-5f) + fabsf(inv[15] - 1.0f);
    check(rc == 0 && err < 1e-6f, "metric", "ill-conditioned SPD inverse accurate", err);

    const int D = 16;
    tc_buffer *bP, *bG, *bM, *bV;
    tc_buffer_alloc(ctx, D * sizeof(float), &bP); tc_buffer_alloc(ctx, D * sizeof(float), &bG);
    tc_buffer_alloc(ctx, D * sizeof(float), &bM); tc_buffer_alloc(ctx, D * sizeof(float), &bV);
    float *params, *grad, *m, *v;
    tc_buffer_map(bP, (void**)&params); tc_buffer_map(bG, (void**)&grad);
    tc_buffer_map(bM, (void**)&m); tc_buffer_map(bV, (void**)&v);

    memset(m, 0, D * sizeof(float)); memset(v, 0, D * sizeof(float));
    for (int i = 0; i < D; ++i) params[i] = 0.1f * ((i % 3) - 1);
    for (int s = 1; s <= 500; ++s) {
        for (int i = 0; i < D; ++i) grad[i] = 50.0f * sinf((float)(s * 13 + i));
        float bc1 = 1.0f - powf(0.9f, (float)s), bc2 = 1.0f - powf(0.999f, (float)s);
        tc_riemannian_adam_step_poincare(ctx, bP, bG, bM, bV, 1, D, 1.0f, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.0f, bc1, bc2);
    }
    float nrm = 0.0f;
    for (int i = 0; i < D; ++i) nrm += params[i] * params[i];
    nrm = sqrtf(nrm);
    check(is_finite_arr(params, D) && nrm < 1.0f, "riem_adam", "500-step Poincare Adam (grad=50) stays in ball", nrm);

    /* Lorentz Adam 500 steps (implicit-time spatial parameterization x_s in R^D) */
    memset(m, 0, D * sizeof(float)); memset(v, 0, D * sizeof(float));
    for (int i = 0; i < D; ++i) params[i] = 0.2f * ((i % 3) - 1);
    for (int s = 1; s <= 500; ++s) {
        for (int i = 0; i < D; ++i) grad[i] = 50.0f * cosf((float)(s * 11 + i));
        float bc1 = 1.0f - powf(0.9f, (float)s), bc2 = 1.0f - powf(0.999f, (float)s);
        tc_riemannian_adam_step_lorentz(ctx, bP, bG, bM, bV, 1, D, 1.0f, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.0f, 1.0f, bc1, bc2);
    }
    double x2 = 0.0;
    for (int i = 0; i < D; ++i) x2 += (double)params[i] * (double)params[i];
    double xt = sqrt(x2 + 1.0);
    check(is_finite_arr(params, D) && isfinite(xt) && xt >= 1.0, "riem_adam", "500-step Lorentz Adam (grad=50) finite & bounded", xt);

    /* Stiefel Adam 200 steps (4x4 orthonormal frame: X^T X == I) */
    memset(m, 0, D * sizeof(float)); memset(v, 0, D * sizeof(float));
    memset(params, 0, D * sizeof(float));
    for (int i = 0; i < 4; ++i) params[i * 4 + i] = 1.0f;
    for (int s = 1; s <= 200; ++s) {
        for (int i = 0; i < 16; ++i) grad[i] = 20.0f * sinf((float)(s * 7 + i));
        float bc1 = 1.0f - powf(0.9f, (float)s), bc2 = 1.0f - powf(0.999f, (float)s);
        tc_riemannian_adam_step_stiefel(ctx, bP, bG, bM, bV, 4, 4, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.0f, bc1, bc2);
    }
    double orth_err = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double dot = 0.0;
            for (int r = 0; r < 4; ++r) dot += (double)params[r * 4 + i] * (double)params[r * 4 + j];
            orth_err = fmax(orth_err, fabs(dot - (i == j ? 1.0 : 0.0)));
        }
    check(is_finite_arr(params, 16) && orth_err < 1e-4, "riem_adam", "200-step Stiefel Adam (grad=20) preserves X^T X == I", orth_err);

    tc_buffer_free(ctx, bP); tc_buffer_free(ctx, bG); tc_buffer_free(ctx, bM); tc_buffer_free(ctx, bV);
}

static void stress_gpu_kernels(tc_context* ctx) {
    const int shapes[][3] = {{1,1,1}, {3,5,7}, {13,17,19}, {63,65,67}, {1,129,33}, {129,1,33}};
    for (int si = 0; si < 6; ++si) {
        int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
        tc_buffer *A, *B, *C;
        tc_buffer_alloc(ctx, (size_t)M*K*sizeof(float), &A);
        tc_buffer_alloc(ctx, (size_t)K*N*sizeof(float), &B);
        tc_buffer_alloc(ctx, (size_t)M*N*sizeof(float), &C);
        float *Ap, *Bp, *Cp;
        tc_buffer_map(A, (void**)&Ap); tc_buffer_map(B, (void**)&Bp); tc_buffer_map(C, (void**)&Cp);
        for (int i = 0; i < M*K; ++i) Ap[i] = ((i % 11) - 5) * 0.1f;
        for (int i = 0; i < K*N; ++i) Bp[i] = ((i % 13) - 6) * 0.1f;
        memset(Cp, 0, (size_t)M*N*sizeof(float));

        tc_gemm_desc d = {0};
        d.M = M; d.N = N; d.K = K;
        d.a_dtype = TC_DTYPE_F32; d.b_dtype = TC_DTYPE_F32; d.c_dtype = TC_DTYPE_F32; d.accum_dtype = TC_DTYPE_F32;
        d.alpha = 1.5f; d.beta = 0.0f;
        tc_status_t s = tc_gemm(ctx, &d, A, B, C);
        double max_err = 0.0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double)Ap[m*K+k] * (double)Bp[k*N+n];
                max_err = fmax(max_err, fabs((double)Cp[m*N+n] - 1.5 * acc));
            }
        char buf[64];
        snprintf(buf, sizeof(buf), "prime f32 GEMM %dx%dx%d alpha=1.5", M, N, K);
        check(s == TC_OK && is_finite_arr(Cp, (size_t)M*N) && max_err < 1e-4, "gpu_gemm", buf, max_err);
        tc_buffer_free(ctx, A); tc_buffer_free(ctx, B); tc_buffer_free(ctx, C);
    }

    {
        tc_buffer *X, *Y;
        tc_buffer_alloc(ctx, 128 * 2, &X); tc_buffer_alloc(ctx, 128 * 2, &Y);
        uint16_t *Xp, *Yp;
        tc_buffer_map(X, (void**)&Xp); tc_buffer_map(Y, (void**)&Yp);
        for (int i = 0; i < 128; ++i) Xp[i] = f32_to_f16(-50000.0f + (float)(i % 5));
        tc_status_t s = tc_softmax_forward(ctx, X, Y, 1, 128);
        float sum = 0.0f; int bad = 0;
        for (int i = 0; i < 128; ++i) {
            float v = f16_to_f32(Yp[i]);
            if (!isfinite(v)) bad++;
            sum += v;
        }
        check(s == TC_OK && bad == 0 && fabsf(sum - 1.0f) < 2e-2f, "gpu_softmax", "softmax_f16(-50000..+4) sums to 1 (no NaN)", fabsf(sum - 1.0f));
        tc_buffer_free(ctx, X); tc_buffer_free(ctx, Y);
    }

    {
        int Sq = 65, Sk = 33, D = 64, H = 2;
        size_t qbytes = (size_t)H * Sq * D * 2, kbytes = (size_t)H * Sk * D * 2;
        tc_buffer *Q, *K, *V, *O;
        tc_buffer_alloc(ctx, qbytes, &Q); tc_buffer_alloc(ctx, kbytes, &K);
        tc_buffer_alloc(ctx, kbytes, &V); tc_buffer_alloc(ctx, qbytes, &O);
        uint16_t *Qp, *Kp, *Vp, *Op;
        tc_buffer_map(Q, (void**)&Qp); tc_buffer_map(K, (void**)&Kp);
        tc_buffer_map(V, (void**)&Vp); tc_buffer_map(O, (void**)&Op);
        for (size_t i = 0; i < qbytes/2; ++i) Qp[i] = 0x3C00;
        for (size_t i = 0; i < kbytes/2; ++i) { Kp[i] = 0x3C00; Vp[i] = 0x3C00; }
        memset(Op, 0, qbytes);
        tc_attention_desc ad = {0};
        ad.batch = 1; ad.heads = H; ad.kv_heads = H; ad.seq_q = Sq; ad.seq_kv = Sk; ad.head_dim = D;
        ad.io_dtype = TC_DTYPE_F16; ad.accum_dtype = TC_DTYPE_F32;
        ad.causal = 1; ad.softmax_scale = 1.0f;
        tc_status_t s = tc_attention_forward(ctx, &ad, Q, K, V, O, NULL);
        int bad = 0;
        for (size_t i = 0; i < qbytes/2; ++i) if ((Op[i] & 0x7C00) == 0x7C00) bad++;
        check(s == TC_OK && bad == 0, "gpu_fa2", "FA2 Sq=65>Sk=33 high-logit causal has 0 NaN/Inf", (double)bad);
        tc_buffer_free(ctx, Q); tc_buffer_free(ctx, K); tc_buffer_free(ctx, V); tc_buffer_free(ctx, O);
    }
}

int main(void) {
    tc_context* ctx = NULL;
    if (tc_init(&ctx) != TC_OK) { fprintf(stderr, "tc_init failed\n"); return 1; }
    stress_poincare(ctx);
    stress_lorentz();
    stress_sphere_and_lie();
    stress_quantum();
    stress_metric_and_adam(ctx);
    stress_gpu_kernels(ctx);
    tc_shutdown(ctx);
    printf("stress_adversarial: %d/%d checks passed (%d failed)\n",
           g_checks - g_fails, g_checks, g_fails);
    return g_fails ? 1 : 0;
}
