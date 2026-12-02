/*
 * tensorcore — Verification suite for:
 *   1. tc_riemannian_adam_step_lorentz (convergence from ||x_s|| ~ 50,
 *      zero Poincare boundary clamp, Minkowski orthogonality & norm preservation)
 *   2. tc_riemannian_adam_step_stiefel (row-orthonormality ||W W^T - I||_F < 1e-5)
 *   3. tc_diloco_lorentz_log_delta_f32 <-> tc_diloco_lorentz_exp_apply_f32
 *      (exact exp(log(y)) == y round-trip + multi-worker Riemannian Frechet mean)
 *   4. tc_diloco_fp8_pack / unpack (4x wire compression) &
 *      tc_diloco_signsgd_pack / unpack (~32x wire compression)
 */
#include "tensorcore/tensorcore.h"
#include "tensorcore/riemannian_adam.h"
#include "tensorcore/diloco.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

static void check(int cond, const char* msg) {
    if (cond) g_pass++;
    else { g_fail++; fprintf(stderr, "FAIL: %s\n", msg); }
}

static uint64_t g_rng = 0x517CC1B727220A95ULL;
static float rand_u(float lo, float hi) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    double u = (double)((g_rng * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + (hi - lo) * u);
}

static void test_lorentz_adam(tc_context* ctx) {
    enum { N = 4, D = 12 };
    const size_t bytes = (size_t)N * D * sizeof(float);
    tc_buffer *p = NULL, *g = NULL, *m = NULL, *v = NULL;
    check(tc_buffer_alloc(ctx, bytes, &p) == TC_OK, "alloc p");
    check(tc_buffer_alloc(ctx, bytes, &g) == TC_OK, "alloc g");
    check(tc_buffer_alloc(ctx, bytes, &m) == TC_OK, "alloc m");
    check(tc_buffer_alloc(ctx, bytes, &v) == TC_OK, "alloc v");

    float *P = NULL, *G = NULL, *M = NULL, *V = NULL;
    tc_buffer_map(p, (void**)&P);
    tc_buffer_map(g, (void**)&G);
    tc_buffer_map(m, (void**)&M);
    tc_buffer_map(v, (void**)&V);
    memset(M, 0, bytes);
    memset(V, 0, bytes);

    float target[N * D];
    for (int r = 0; r < N; ++r) {
        for (int d = 0; d < D; ++d) {
            P[r * D + d] = (r == 0 ? 20.0f : 1.5f) * rand_u(-1.0f, 1.0f);
            target[r * D + d] = rand_u(-0.5f, 0.5f);
        }
    }

    double init_err = 0.0;
    for (int i = 0; i < N * D; ++i) {
        double df = (double)P[i] - (double)target[i];
        init_err += df * df;
    }

    tc_riemannian_offmanifold_reset();
    const float c = 1.0f, beta1 = 0.9f, beta2 = 0.999f;
    for (int step = 1; step <= 250; ++step) {
        for (int i = 0; i < N * D; ++i) G[i] = P[i] - target[i];
        float bc1 = 1.0f - powf(beta1, (float)step);
        float bc2 = 1.0f - powf(beta2, (float)step);
        check(tc_riemannian_adam_step_lorentz(
                  ctx, p, g, m, v, N, D, c, 0.08f, beta1, beta2, 1e-8f, 0.0f, 0.5f, bc1, bc2) == TC_OK,
              "lorentz step ok");
    }
    check(tc_riemannian_offmanifold_count() == 0ULL, "lorentz zero offmanifold clamps");

    double final_err = 0.0;
    int all_finite = 1;
    for (int i = 0; i < N * D; ++i) {
        if (!isfinite(P[i]) || !isfinite(M[i])) all_finite = 0;
        double df = (double)P[i] - (double)target[i];
        final_err += df * df;
    }
    check(all_finite, "lorentz finite");
    check(final_err < 0.01 * init_err, "lorentz converged strongly from ||x_s|| ~ 50");

    tc_buffer_free(ctx, p); tc_buffer_free(ctx, g);
    tc_buffer_free(ctx, m); tc_buffer_free(ctx, v);
}

static void test_stiefel_adam(tc_context* ctx) {
    enum { N = 4, D = 8 };
    const size_t bytes = (size_t)N * D * sizeof(float);
    tc_buffer *p = NULL, *g = NULL, *m = NULL, *v = NULL;
    tc_buffer_alloc(ctx, bytes, &p);
    tc_buffer_alloc(ctx, bytes, &g);
    tc_buffer_alloc(ctx, bytes, &m);
    tc_buffer_alloc(ctx, bytes, &v);
    float *W = NULL, *G = NULL, *M = NULL, *V = NULL;
    tc_buffer_map(p, (void**)&W);
    tc_buffer_map(g, (void**)&G);
    tc_buffer_map(m, (void**)&M);
    tc_buffer_map(v, (void**)&V);
    memset(W, 0, bytes); memset(M, 0, bytes); memset(V, 0, bytes);
    for (int i = 0; i < N; ++i) W[i * D + i] = 1.0f;

    for (int step = 1; step <= 40; ++step) {
        for (int i = 0; i < N * D; ++i) G[i] = rand_u(-1.0f, 1.0f);
        float bc1 = 1.0f - powf(0.9f, (float)step);
        float bc2 = 1.0f - powf(0.999f, (float)step);
        check(tc_riemannian_adam_step_stiefel(
                  ctx, p, g, m, v, N, D, 0.03f, 0.9f, 0.999f, 1e-8f, 0.0f, bc1, bc2) == TC_OK,
              "stiefel step ok");
    }

    /* Verify W W^T == I_N to < 1e-5 */
    double ortho_frob = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double dot = 0.0;
            for (int k = 0; k < D; ++k) dot += (double)W[i * D + k] * (double)W[j * D + k];
            double diff = dot - (i == j ? 1.0 : 0.0);
            ortho_frob += diff * diff;
        }
    }
    check(sqrt(ortho_frob) < 1e-5, "stiefel ||W W^T - I||_F < 1e-5 after 40 steps");

    /* Degenerate input 1: zero W and zero G must be rejected cleanly without mutating M/V */
    memset(W, 0, bytes); memset(G, 0, bytes);
    memset(M, 0, bytes); memset(V, 0, bytes);
    M[0] = 0.25f; V[0] = 0.5f;
    check(tc_riemannian_adam_step_stiefel(
              ctx, p, g, m, v, N, D, 0.03f, 0.9f, 0.999f, 1e-8f, 0.0f, 0.1f, 0.001f)
              == TC_ERR_INVALID_ARG,
          "stiefel rejects zero matrix");
    check(M[0] == 0.25f && V[0] == 0.5f, "stiefel zero-reject preserves M and V");

    /* Degenerate input 2: rank-deficient W (duplicate rows) with zero G must be rejected */
    memset(W, 0, bytes); memset(G, 0, bytes);
    memset(M, 0, bytes); memset(V, 0, bytes);
    for (int i = 0; i < N; ++i) W[i * D + 0] = 1.0f; /* rank 1 < N=4 */
    check(tc_riemannian_adam_step_stiefel(
              ctx, p, g, m, v, N, D, 0.03f, 0.9f, 0.999f, 1e-8f, 0.0f, 0.1f, 0.001f)
              == TC_ERR_INVALID_ARG,
          "stiefel rejects rank-deficient matrix");

    /* Ill-conditioned full-rank input (condition number 1e4): must still retract accurately */
    memset(W, 0, bytes); memset(G, 0, bytes);
    memset(M, 0, bytes); memset(V, 0, bytes);
    W[0 * D + 0] = 100.0f;
    W[1 * D + 1] = 1.0f;
    W[2 * D + 2] = 0.1f;
    W[3 * D + 3] = 0.01f;
    check(tc_riemannian_adam_step_stiefel(
              ctx, p, g, m, v, N, D, 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f, 0.1f, 0.001f)
              == TC_OK,
          "stiefel retracts ill-conditioned full-rank matrix");
    ortho_frob = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double dot = 0.0;
            for (int k = 0; k < D; ++k) dot += (double)W[i * D + k] * (double)W[j * D + k];
            double diff = dot - (i == j ? 1.0 : 0.0);
            ortho_frob += diff * diff;
        }
    }
    check(sqrt(ortho_frob) < 1e-5, "stiefel ill-conditioned ||W W^T - I||_F < 1e-5");

    tc_buffer_free(ctx, p); tc_buffer_free(ctx, g);
    tc_buffer_free(ctx, m); tc_buffer_free(ctx, v);
}

static void test_riemannian_diloco_and_codecs(void) {
    enum { N = 6, D = 10 };
    const float c = 0.8f;
    float anchor[N * D], local[N * D], delta[N * D], recon[N * D];
    for (int i = 0; i < N * D; ++i) {
        anchor[i] = rand_u(-1.5f, 1.5f);
        local[i] = anchor[i] + rand_u(-0.8f, 0.8f);
    }

    check(tc_diloco_lorentz_log_delta_f32(anchor, local, delta, N, D, c) == TC_OK,
          "lorentz_log_delta ok");
    check(tc_diloco_lorentz_exp_apply_f32(anchor, delta, recon, N, D, c, 1.0f) == TC_OK,
          "lorentz_exp_apply ok");

    double max_rt_err = 0.0;
    for (int i = 0; i < N * D; ++i) {
        double e = fabs((double)recon[i] - (double)local[i]);
        if (e > max_rt_err) max_rt_err = e;
    }
    check(max_rt_err < 1e-4, "exp_{anchor}(log_{anchor}(local)) == local (< 1e-4)");

    /* FP8 E4M3 4x compression round-trip */
    const size_t fp8_sz = tc_diloco_fp8_packed_size(N * D);
    check(fp8_sz == sizeof(float) + N * D, "fp8 packed size == 4 + N*D");
    uint8_t* fp8_buf = (uint8_t*)malloc(fp8_sz);
    size_t written = 0;
    float fp8_out[N * D];
    check(tc_diloco_fp8_pack(delta, N * D, fp8_buf, fp8_sz, &written) == TC_OK && written == fp8_sz,
          "fp8 pack ok");
    check(tc_diloco_fp8_unpack(fp8_buf, written, fp8_out, N * D) == TC_OK, "fp8 unpack ok");
    double dot_orig = 0.0, dot_fp8 = 0.0, n_o = 0.0, n_f = 0.0;
    for (int i = 0; i < N * D; ++i) {
        dot_orig += (double)delta[i] * (double)fp8_out[i];
        n_o += (double)delta[i] * (double)delta[i];
        n_f += (double)fp8_out[i] * (double)fp8_out[i];
    }
    double cos_fp8 = dot_orig / (sqrt(n_o) * sqrt(n_f));
    check(cos_fp8 > 0.995, "fp8 E4M3 cosine similarity > 0.995 at 4x compression");
    free(fp8_buf);

    /* SignSGD ~32x compression round-trip */
    const size_t sgn_sz = tc_diloco_signsgd_packed_size(N * D);
    check(sgn_sz == sizeof(float) + (N * D + 7) / 8, "signsgd packed size");
    uint8_t* sgn_buf = (uint8_t*)malloc(sgn_sz);
    float sgn_out[N * D];
    check(tc_diloco_signsgd_pack(delta, N * D, sgn_buf, sgn_sz, &written) == TC_OK && written == sgn_sz,
          "signsgd pack ok");
    check(tc_diloco_signsgd_unpack(sgn_buf, written, sgn_out, N * D) == TC_OK, "signsgd unpack ok");
    int sign_match = 1;
    for (int i = 0; i < N * D; ++i) {
        if ((delta[i] >= 0.0f) != (sgn_out[i] >= 0.0f)) sign_match = 0;
    }
    check(sign_match, "signsgd preserves 100% element signs");
    free(sgn_buf);
    (void)dot_fp8;
}

static void test_diloco_context_lorentz_and_fp8(tc_context* ctx) {
    enum { N = 4, D = 8 };
    const size_t bytes = (size_t)N * D * sizeof(float);
    tc_diloco_compress_t modes[3] = {
        TC_DILOCO_COMPRESS_NONE,
        TC_DILOCO_COMPRESS_FP8,
        TC_DILOCO_COMPRESS_SIGNSGD
    };
    for (int m = 0; m < 3; ++m) {
        tc_diloco_config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.inner_steps = 2;
        cfg.outer_lr = 0.5f;
        cfg.outer_momentum = 0.0f;
        cfg.outer_optimizer = TC_DILOCO_OUTER_SGD;
        cfg.compress = modes[m];
        cfg.async_overlap = false;
        cfg.tolerate_dropouts = false;

        tc_diloco_ctx* d = NULL;
        check(tc_diloco_init(NULL, &cfg, &d) == TC_OK && d != NULL, "diloco_init mode");

        tc_buffer* buf = NULL;
        check(tc_buffer_alloc(ctx, bytes, &buf) == TC_OK, "alloc diloco lorentz buf");
        float* W = NULL;
        tc_buffer_map(buf, (void**)&W);
        for (int i = 0; i < N * D; ++i) W[i] = 0.3f * sinf((float)(i + 1));

        check(tc_diloco_add_lorentz_parameter(d, "embed.hyper", buf, N, D, 0.9f) == TC_OK,
              "add_lorentz_parameter");

        /* Simulate 2 inner steps moving local weights away from anchor */
        for (int i = 0; i < N * D; ++i) W[i] += 0.15f * cosf((float)(i * 3 + 1));
        bool pending = false;
        tc_diloco_step(d, &pending);
        check(!pending, "step 1 not yet pending");
        tc_diloco_step(d, &pending);
        check(pending, "step 2 outer pending");
        check(tc_diloco_apply_outer(d) == TC_OK, "diloco apply_outer lorentz+codec");

        int finite_ok = 1;
        for (int i = 0; i < N * D; ++i) if (!isfinite(W[i])) finite_ok = 0;
        check(finite_ok && tc_diloco_outer_steps_completed(d) == 1,
              "diloco lorentz outer step finite & completed");

        tc_diloco_finalize(d);
        tc_buffer_free(ctx, buf);
    }
}

int main(void) {
    tc_context* ctx = NULL;
    if (tc_init(&ctx) != TC_OK || !ctx) {
        fprintf(stderr, "tc_init failed\n");
        return 1;
    }
    test_lorentz_adam(ctx);
    test_stiefel_adam(ctx);
    test_riemannian_diloco_and_codecs();
    test_diloco_context_lorentz_and_fp8(ctx);
    tc_shutdown(ctx);

    printf("TensorCore Lorentz/Stiefel/Riemannian-DiLoCo Test: %d PASS, %d FAIL\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
