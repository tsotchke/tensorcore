/*
 * tensorcore — Adversarial Differential & Fuzz Test Suite
 *
 * Follows the Eshkol adversarial differential & fuzz testing methodology:
 *   - Deterministic seeded SplitMix64 PRNG (override via TC_FUZZ_SEED / TC_FUZZ_SCALE)
 *   - Compares GPU/accelerated TensorCore kernels against independent FP64 CPU references
 *   - Covers extreme/prime/ragged shapes, boundary values, all transpose combos,
 *     FlashAttention-2 fwd+bwd (causal, GQA, sliding window, ALiBi), Q4_0/Q8_0 GEMV,
 *     fused RMSNorm/LayerNorm+GEMV, training ops (RMSNorm, LayerNorm, RoPE, SwiGLU,
 *     Softmax, AdamW), Conv2D fwd+bwd, Sparse 2:4, Quantum gates/Trotter/QGT,
 *     Geodesic energy conservation, and SU(2) Holonomic gates.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tensorcore/tensorcore.h"
#include "tensorcore/gemm.h"
#include "tensorcore/attention.h"
#include "tensorcore/quantized.h"
#include "tensorcore/training.h"
#include "tensorcore/conv.h"
#include "tensorcore/sparse_gemm.h"
#include "tensorcore/quantum_gates.h"
#include "tensorcore/metric.h"
#include "tensorcore/geodesic.h"
#include "tensorcore/holonomic.h"

/* ---------- Harness & SplitMix64 PRNG ---------- */

static int g_pass = 0;
static int g_fail = 0;
static uint64_t g_rng_state = 0x9E3779B97F4A7C15ULL;

static uint64_t rng_u64(void) {
    uint64_t z = (g_rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_u01(void) {
    return (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
}

static float rng_range(float lo, float hi) {
    return lo + (float)(rng_u01() * (double)(hi - lo));
}

static int rng_int(int lo, int hi) {
    if (hi <= lo) return lo;
    return lo + (int)(rng_u64() % (uint64_t)(hi - lo + 1));
}

#define FUZZ_CHECK(cond, fmt, ...)                                      \
    do {                                                                \
        if (cond) {                                                     \
            g_pass++;                                                   \
        } else {                                                        \
            g_fail++;                                                   \
            fprintf(stderr, "  FAIL [%s:%d]: " fmt "\n",                \
                    __FILE__, __LINE__, ##__VA_ARGS__);                 \
        }                                                               \
    } while (0)

/* ---------- IEEE-754 FP16 / BF16 conversion helpers ---------- */

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t frac = (mant + round_bit) >> shift;
        return (uint16_t)(sign | frac);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t frac = (mant + 0x00001000u) >> 13;
    if (frac >= 0x0400u) {
        frac = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | frac);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return (uint16_t)(x >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t x = (uint32_t)b << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static void buf_upload(tc_buffer* buf, const void* src, size_t bytes) {
    void* p = NULL;
    tc_buffer_map(buf, &p);
    memcpy(p, src, bytes);
}

static void buf_download(const tc_buffer* buf, void* dst, size_t bytes) {
    void* p = NULL;
    tc_buffer_map((tc_buffer*)buf, &p);
    memcpy(dst, p, bytes);
}

static void upload_as_dtype(tc_context* ctx, tc_buffer* buf,
                            const float* src, size_t n, tc_dtype_t dt) {
    (void)ctx;
    if (dt == TC_DTYPE_F32) {
        buf_upload(buf, src, n * sizeof(float));
    } else {
        uint16_t* tmp = (uint16_t*)malloc(n * sizeof(uint16_t));
        for (size_t i = 0; i < n; i++)
            tmp[i] = (dt == TC_DTYPE_F16) ? f32_to_f16(src[i]) : f32_to_bf16(src[i]);
        buf_upload(buf, tmp, n * sizeof(uint16_t));
        free(tmp);
    }
}

static void download_as_f32(tc_context* ctx, const tc_buffer* buf,
                            float* dst, size_t n, tc_dtype_t dt) {
    (void)ctx;
    if (dt == TC_DTYPE_F32) {
        buf_download(buf, dst, n * sizeof(float));
    } else {
        uint16_t* tmp = (uint16_t*)malloc(n * sizeof(uint16_t));
        buf_download(buf, tmp, n * sizeof(uint16_t));
        for (size_t i = 0; i < n; i++)
            dst[i] = (dt == TC_DTYPE_F16) ? f16_to_f32(tmp[i]) : bf16_to_f32(tmp[i]);
        free(tmp);
    }
}

static void quantize_roundtrip_f32(float* arr, size_t n, tc_dtype_t dt) {
    if (dt == TC_DTYPE_F16) {
        for (size_t i = 0; i < n; i++) arr[i] = f16_to_f32(f32_to_f16(arr[i]));
    } else if (dt == TC_DTYPE_BF16) {
        for (size_t i = 0; i < n; i++) arr[i] = bf16_to_f32(f32_to_bf16(arr[i]));
    }
}

/* =========================================================================
 * 1. Differential GEMM Fuzzing (F32 / F16 / BF16, NN/NT/TN/TT, alpha/beta)
 * ========================================================================= */
static void fuzz_gemm(tc_context* ctx, int n_trials) {
    printf("[1/7] Fuzzing GEMM (GPU vs FP64 ref, %d trials)...\n", n_trials);
    tc_device_info info;
    tc_device_info_get(ctx, &info);
    int has_bf16 = info.supports_bf16_simdgroup ? 1 : 0;

    static const int adv_dims[] = {
        1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 97, 127, 128, 129, 193
    };
    const int n_adv = (int)(sizeof(adv_dims) / sizeof(adv_dims[0]));

    int worst_fail = 0;
    double max_rel_f32 = 0.0, max_rel_f16 = 0.0, max_rel_bf16 = 0.0;

    for (int t = 0; t < n_trials; t++) {
        int M = adv_dims[rng_int(0, n_adv - 1)];
        int N = adv_dims[rng_int(0, n_adv - 1)];
        int K = adv_dims[rng_int(0, n_adv - 1)];
        int trans_a = rng_int(0, 1);
        int trans_b = rng_int(0, 1);
        int dt_pick = rng_int(0, has_bf16 ? 2 : 1);
        tc_dtype_t dt = (dt_pick == 0) ? TC_DTYPE_F32
                      : (dt_pick == 1) ? TC_DTYPE_F16 : TC_DTYPE_BF16;

        float alpha = (t % 5 == 0) ? 1.0f : rng_range(-2.0f, 2.0f);
        float beta  = (t % 3 == 0) ? 0.0f : rng_range(-1.5f, 1.5f);

        size_t szA = (size_t)M * (size_t)K;
        size_t szB = (size_t)K * (size_t)N;
        size_t szC = (size_t)M * (size_t)N;
        size_t esz = (dt == TC_DTYPE_F32) ? 4 : 2;

        float* hA = (float*)malloc(szA * sizeof(float));
        float* hB = (float*)malloc(szB * sizeof(float));
        float* hC0 = (float*)malloc(szC * sizeof(float));
        float* hC_out = (float*)malloc(szC * sizeof(float));

        for (size_t i = 0; i < szA; i++) hA[i] = rng_range(-1.0f, 1.0f);
        for (size_t i = 0; i < szB; i++) hB[i] = rng_range(-1.0f, 1.0f);
        for (size_t i = 0; i < szC; i++) hC0[i] = rng_range(-1.0f, 1.0f);

        quantize_roundtrip_f32(hA, szA, dt);
        quantize_roundtrip_f32(hB, szB, dt);
        quantize_roundtrip_f32(hC0, szC, dt);

        tc_buffer *bA = NULL, *bB = NULL, *bC = NULL;
        tc_buffer_alloc(ctx, szA * esz, &bA);
        tc_buffer_alloc(ctx, szB * esz, &bB);
        tc_buffer_alloc(ctx, szC * esz, &bC);
        upload_as_dtype(ctx, bA, hA, szA, dt);
        upload_as_dtype(ctx, bB, hB, szB, dt);
        upload_as_dtype(ctx, bC, hC0, szC, dt);

        tc_gemm_desc d;
        memset(&d, 0, sizeof(d));
        d.M = M; d.N = N; d.K = K;
        d.a_dtype = dt; d.b_dtype = dt; d.c_dtype = dt; d.accum_dtype = TC_DTYPE_F32;
        d.transpose_a = trans_a != 0;
        d.transpose_b = trans_b != 0;
        d.alpha = alpha; d.beta = beta;

        tc_status_t st = tc_gemm(ctx, &d, bA, bB, bC);
        if (st != TC_OK) {
            FUZZ_CHECK(0, "gemm trial=%d M=%d N=%d K=%d dt=%d tA=%d tB=%d status=%d",
                       t, M, N, K, (int)dt, trans_a, trans_b, (int)st);
            worst_fail++;
        } else {
            download_as_f32(ctx, bC, hC_out, szC, dt);
            double worst_err = 0.0;
            double ref_scale = 1.0;
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    double acc = 0.0;
                    for (int k = 0; k < K; k++) {
                        double a_val = trans_a ? (double)hA[(size_t)k * M + i]
                                               : (double)hA[(size_t)i * K + k];
                        double b_val = trans_b ? (double)hB[(size_t)j * K + k]
                                               : (double)hB[(size_t)k * N + j];
                        acc += a_val * b_val;
                    }
                    double ref = (double)alpha * acc + (double)beta * (double)hC0[(size_t)i * N + j];
                    double got = (double)hC_out[(size_t)i * N + j];
                    if (!isfinite(got)) { worst_err = 1e9; break; }
                    double err = fabs(got - ref);
                    if (err > worst_err) worst_err = err;
                    if (fabs(ref) > ref_scale) ref_scale = fabs(ref);
                }
            }
            double rel = worst_err / (ref_scale + 1.0);
            double tol = (dt == TC_DTYPE_F32) ? 1e-4
                       : (dt == TC_DTYPE_F16) ? 1.5e-2 : 4.5e-2;
            if (dt == TC_DTYPE_F32 && rel > max_rel_f32) max_rel_f32 = rel;
            if (dt == TC_DTYPE_F16 && rel > max_rel_f16) max_rel_f16 = rel;
            if (dt == TC_DTYPE_BF16 && rel > max_rel_bf16) max_rel_bf16 = rel;
            if (rel > tol) {
                FUZZ_CHECK(0, "gemm mismatch trial=%d M=%d N=%d K=%d dt=%d tA=%d tB=%d alpha=%.2f beta=%.2f rel=%.3e > %.3e",
                           t, M, N, K, (int)dt, trans_a, trans_b, alpha, beta, rel, tol);
                worst_fail++;
            } else {
                g_pass++;
            }
        }

        tc_buffer_free(ctx, bA); tc_buffer_free(ctx, bB); tc_buffer_free(ctx, bC);
        free(hA); free(hB); free(hC0); free(hC_out);
    }
    printf("  GEMM worst rel err: F32=%.2e F16=%.2e BF16=%.2e (fails=%d)\n",
           max_rel_f32, max_rel_f16, max_rel_bf16, worst_fail);
}

/* =========================================================================
 * 2. Differential FlashAttention-2 Forward & Backward Fuzzing
 * ========================================================================= */
static void ref_attention_fwd_fp64(const float* Q, const float* K, const float* V,
                                   double* O_ref, double* LSE_ref,
                                   int B, int H, int kvH, int Sq, int Sk, int D,
                                   double scale, int causal, int window,
                                   const float* alibi_slopes) {
    int group = H / kvH;
    double* scores = (double*)malloc((size_t)Sk * sizeof(double));
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            int kvh = h / group;
            double slope = alibi_slopes ? (double)alibi_slopes[h] : 0.0;
            for (int i = 0; i < Sq; i++) {
                double m = -1e300;
                for (int j = 0; j < Sk; j++) {
                    int masked = 0;
                    if (causal && j > i) masked = 1;
                    if (window > 0 && (i - j) > window) masked = 1;
                    if (window > 0 && !causal && (j - i) > window) masked = 1;
                    if (masked) {
                        scores[j] = -1e300;
                    } else {
                        double dot = 0.0;
                        const float* qrow = Q + (((size_t)b * H + h) * Sq + i) * D;
                        const float* krow = K + (((size_t)b * kvH + kvh) * Sk + j) * D;
                        for (int d = 0; d < D; d++) dot += (double)qrow[d] * (double)krow[d];
                        double s = dot * scale - slope * (double)(i - j);
                        scores[j] = s;
                        if (s > m) m = s;
                    }
                }
                double sum = 0.0;
                for (int j = 0; j < Sk; j++) {
                    scores[j] = (scores[j] < -1e200) ? 0.0 : exp(scores[j] - m);
                    sum += scores[j];
                }
                double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
                if (LSE_ref) {
                    LSE_ref[((size_t)b * H + h) * Sq + i] = (sum > 0.0) ? (m + log(sum)) : -1e30;
                }
                double* orow = O_ref + (((size_t)b * H + h) * Sq + i) * D;
                for (int d = 0; d < D; d++) orow[d] = 0.0;
                for (int j = 0; j < Sk; j++) {
                    double p = scores[j] * inv;
                    if (p == 0.0) continue;
                    const float* vrow = V + (((size_t)b * kvH + kvh) * Sk + j) * D;
                    for (int d = 0; d < D; d++) orow[d] += p * (double)vrow[d];
                }
            }
        }
    }
    free(scores);
}

static void fuzz_attention(tc_context* ctx, int n_trials) {
    printf("[2/7] Fuzzing FlashAttention-2 fwd+bwd (%d trials)...\n", n_trials);
    double max_fwd_err = 0.0, max_bwd_err = 0.0;

    for (int t = 0; t < n_trials; t++) {
        int B = rng_int(1, 2);
        int H = (t % 3 == 0) ? 4 : 2;
        int kvH = (t % 4 == 0 && H == 4) ? 2 : H;
        int D = (t % 2 == 0) ? 64 : 128;
        int causal = rng_int(0, 1);
        int Sq = rng_int(17, 131);
        int Sk = causal ? Sq : rng_int(17, 131);
        int use_window = (causal && (t % 5 == 0)) ? 1 : 0;
        int window = use_window ? rng_int(8, 32) : 0;
        int use_alibi = (t % 6 == 0) ? 1 : 0;
        float slopes[8];
        for (int h = 0; h < H; h++) slopes[h] = 0.02f * (float)(h + 1);

        size_t nQ = (size_t)B * H * Sq * D;
        size_t nKV = (size_t)B * kvH * Sk * D;
        size_t nLSE = (size_t)B * H * Sq;

        float* hQ = (float*)malloc(nQ * sizeof(float));
        float* hK = (float*)malloc(nKV * sizeof(float));
        float* hV = (float*)malloc(nKV * sizeof(float));
        float* hO = (float*)malloc(nQ * sizeof(float));
        float* hLSE = (float*)malloc(nLSE * sizeof(float));
        double* refO = (double*)malloc(nQ * sizeof(double));
        double* refLSE = (double*)malloc(nLSE * sizeof(double));

        for (size_t i = 0; i < nQ; i++) hQ[i] = rng_range(-0.8f, 0.8f);
        for (size_t i = 0; i < nKV; i++) hK[i] = rng_range(-0.8f, 0.8f);
        for (size_t i = 0; i < nKV; i++) hV[i] = rng_range(-0.8f, 0.8f);
        quantize_roundtrip_f32(hQ, nQ, TC_DTYPE_F16);
        quantize_roundtrip_f32(hK, nKV, TC_DTYPE_F16);
        quantize_roundtrip_f32(hV, nKV, TC_DTYPE_F16);

        tc_buffer *bQ = NULL, *bK = NULL, *bV = NULL, *bO = NULL, *bLSE = NULL;
        tc_buffer_alloc(ctx, nQ * 2, &bQ);
        tc_buffer_alloc(ctx, nKV * 2, &bK);
        tc_buffer_alloc(ctx, nKV * 2, &bV);
        tc_buffer_alloc(ctx, nQ * 2, &bO);
        tc_buffer_alloc(ctx, nLSE * 4, &bLSE);
        upload_as_dtype(ctx, bQ, hQ, nQ, TC_DTYPE_F16);
        upload_as_dtype(ctx, bK, hK, nKV, TC_DTYPE_F16);
        upload_as_dtype(ctx, bV, hV, nKV, TC_DTYPE_F16);

        tc_attention_desc desc;
        memset(&desc, 0, sizeof(desc));
        desc.batch = B; desc.heads = H; desc.kv_heads = kvH;
        desc.seq_q = Sq; desc.seq_kv = Sk; desc.head_dim = D;
        desc.io_dtype = TC_DTYPE_F16; desc.accum_dtype = TC_DTYPE_F32;
        desc.softmax_scale = 1.0f / sqrtf((float)D);
        desc.causal = causal != 0;
        desc.return_lse = true;
        desc.window_size = window;
        desc.alibi_slopes = use_alibi ? slopes : NULL;

        tc_status_t st = tc_attention_forward(ctx, &desc, bQ, bK, bV, bO, bLSE);
        if (st != TC_OK) {
            FUZZ_CHECK(0, "attn_fwd trial=%d B=%d H=%d/%d Sq=%d Sk=%d D=%d causal=%d win=%d alibi=%d status=%d",
                       t, B, H, kvH, Sq, Sk, D, causal, window, use_alibi, (int)st);
        } else {
            download_as_f32(ctx, bO, hO, nQ, TC_DTYPE_F16);
            buf_download(bLSE, hLSE, nLSE * 4);
            ref_attention_fwd_fp64(hQ, hK, hV, refO, refLSE,
                                   B, H, kvH, Sq, Sk, D,
                                   (double)desc.softmax_scale, causal, window,
                                   desc.alibi_slopes);
            double err = 0.0;
            for (size_t i = 0; i < nQ; i++) {
                if (!isfinite(hO[i])) { err = 1e9; break; }
                double e = fabs((double)hO[i] - refO[i]);
                if (e > err) err = e;
            }
            if (err > max_fwd_err) max_fwd_err = err;
            FUZZ_CHECK(err < 1.5e-2, "attn_fwd err=%.3e trial=%d H=%d/%d Sq=%d Sk=%d D=%d causal=%d win=%d alibi=%d",
                       err, t, H, kvH, Sq, Sk, D, causal, window, use_alibi);

            /* Also test backward on standard (non-GQA, non-window, non-alibi, Sq==Sk) trials */
            if (kvH == H && window == 0 && !use_alibi && Sq == Sk && Sq <= 64 && t < 8) {
                float* hdO = (float*)malloc(nQ * sizeof(float));
                for (size_t i = 0; i < nQ; i++) hdO[i] = rng_range(-0.5f, 0.5f);
                quantize_roundtrip_f32(hdO, nQ, TC_DTYPE_F16);
                tc_buffer *bdO = NULL, *bdQ = NULL, *bdK = NULL, *bdV = NULL;
                tc_buffer_alloc(ctx, nQ * 2, &bdO);
                tc_buffer_alloc(ctx, nQ * 2, &bdQ);
                tc_buffer_alloc(ctx, nKV * 2, &bdK);
                tc_buffer_alloc(ctx, nKV * 2, &bdV);
                upload_as_dtype(ctx, bdO, hdO, nQ, TC_DTYPE_F16);

                tc_status_t bst = tc_attention_backward(ctx, &desc, bQ, bK, bV, bO, bdO, bLSE, bdQ, bdK, bdV);
                if (bst == TC_OK) {
                    float* hdQ = (float*)malloc(nQ * sizeof(float));
                    float* hdK = (float*)malloc(nKV * sizeof(float));
                    float* hdV = (float*)malloc(nKV * sizeof(float));
                    download_as_f32(ctx, bdQ, hdQ, nQ, TC_DTYPE_F16);
                    download_as_f32(ctx, bdK, hdK, nKV, TC_DTYPE_F16);
                    download_as_f32(ctx, bdV, hdV, nKV, TC_DTYPE_F16);

                    /* Spot-check 6 random directional derivatives via FP64 central difference */
                    double eps_fd = 1e-3;
                    double bwd_err = 0.0;
                    for (int s = 0; s < 6; s++) {
                        size_t idx = (size_t)rng_int(0, (int)nQ - 1);
                        float orig = hQ[idx];
                        double* Op = (double*)malloc(nQ * sizeof(double));
                        double* Om = (double*)malloc(nQ * sizeof(double));
                        hQ[idx] = orig + (float)eps_fd;
                        ref_attention_fwd_fp64(hQ, hK, hV, Op, NULL, B, H, kvH, Sq, Sk, D,
                                               (double)desc.softmax_scale, causal, 0, NULL);
                        hQ[idx] = orig - (float)eps_fd;
                        ref_attention_fwd_fp64(hQ, hK, hV, Om, NULL, B, H, kvH, Sq, Sk, D,
                                               (double)desc.softmax_scale, causal, 0, NULL);
                        hQ[idx] = orig;
                        double num_g = 0.0;
                        for (size_t k = 0; k < nQ; k++) num_g += (Op[k] - Om[k]) * (double)hdO[k];
                        num_g /= (2.0 * eps_fd);
                        double e = fabs((double)hdQ[idx] - num_g);
                        if (e > bwd_err) bwd_err = e;
                        free(Op); free(Om);
                    }
                    if (bwd_err > max_bwd_err) max_bwd_err = bwd_err;
                    FUZZ_CHECK(bwd_err < 3e-2, "attn_bwd dQ fd err=%.3e trial=%d D=%d causal=%d",
                               bwd_err, t, D, causal);
                    free(hdQ); free(hdK); free(hdV);
                } else {
                    FUZZ_CHECK(0, "attn_bwd failed status=%d trial=%d", (int)bst, t);
                }
                tc_buffer_free(ctx, bdO); tc_buffer_free(ctx, bdQ); tc_buffer_free(ctx, bdK); tc_buffer_free(ctx, bdV);
                free(hdO);
            }
        }

        tc_buffer_free(ctx, bQ); tc_buffer_free(ctx, bK); tc_buffer_free(ctx, bV);
        tc_buffer_free(ctx, bO); tc_buffer_free(ctx, bLSE);
        free(hQ); free(hK); free(hV); free(hO); free(hLSE);
        free(refO); free(refLSE);
    }
    printf("  FlashAttention max fwd err=%.2e, max bwd dQ fd err=%.2e\n", max_fwd_err, max_bwd_err);
}

/* =========================================================================
 * 3. Differential Quantized Q4_0 / Q8_0 GEMV + Fused RMSNorm+QGEMV
 * ========================================================================= */
static void dequantize_ref(const uint8_t* wq, tc_quant_t fmt, int N, int K, double* out) {
    int nb = K / 32;
    size_t bsz = (fmt == TC_QUANT_Q4_0) ? 18 : 34;
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            const uint8_t* blk = wq + ((size_t)n * nb + b) * bsz;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            double d = (double)f16_to_f32(dh);
            if (fmt == TC_QUANT_Q4_0) {
                for (int i = 0; i < 16; i++) {
                    int q0 = (int)(blk[2 + i] & 0x0Fu) - 8;
                    int q1 = (int)(blk[2 + i] >> 4) - 8;
                    out[(size_t)n * K + b * 32 + i]      = d * (double)q0;
                    out[(size_t)n * K + b * 32 + i + 16] = d * (double)q1;
                }
            } else {
                for (int i = 0; i < 32; i++) {
                    int8_t q = (int8_t)blk[2 + i];
                    out[(size_t)n * K + b * 32 + i] = d * (double)q;
                }
            }
        }
    }
}

static void fuzz_quantized(tc_context* ctx, int n_trials) {
    printf("[3/7] Fuzzing Q4_0/Q8_0 GEMV & Fused RMSNorm+QGEMV (%d trials)...\n", n_trials);
    double max_q_err = 0.0, max_fused_err = 0.0;

    for (int t = 0; t < n_trials; t++) {
        tc_quant_t fmt = (t % 2 == 0) ? TC_QUANT_Q4_0 : TC_QUANT_Q8_0;
        int M = rng_int(1, 4);
        int N = rng_int(17, 193);
        int K = rng_int(1, 8) * 32;

        float* hX = (float*)malloc((size_t)M * K * sizeof(float));
        float* hW = (float*)malloc((size_t)N * K * sizeof(float));
        float* hG = (float*)malloc((size_t)K * sizeof(float));
        float* hY = (float*)malloc((size_t)M * N * sizeof(float));

        for (int i = 0; i < M * K; i++) hX[i] = rng_range(-1.5f, 1.5f);
        for (int i = 0; i < K; i++) hG[i] = rng_range(0.5f, 1.5f);
        for (int i = 0; i < N * K; i++) {
            /* Adversarial: occasional all-zero blocks or spikes */
            if (t == 0 && (i / 32) % 3 == 0) hW[i] = 0.0f;
            else if (t == 1 && (i % 32) == 0) hW[i] = 12.0f;
            else hW[i] = rng_range(-1.0f, 1.0f);
        }
        quantize_roundtrip_f32(hX, (size_t)M * K, TC_DTYPE_F16);
        quantize_roundtrip_f32(hW, (size_t)N * K, TC_DTYPE_F16);
        quantize_roundtrip_f32(hG, (size_t)K, TC_DTYPE_F16);

        size_t qbytes = tc_quantized_size(fmt, N, K);
        tc_buffer *bX = NULL, *bW = NULL, *bWq = NULL, *bY = NULL, *bG = NULL;
        tc_buffer_alloc(ctx, (size_t)M * K * 2, &bX);
        tc_buffer_alloc(ctx, (size_t)N * K * 2, &bW);
        tc_buffer_alloc(ctx, qbytes, &bWq);
        tc_buffer_alloc(ctx, (size_t)M * N * 2, &bY);
        tc_buffer_alloc(ctx, (size_t)K * 2, &bG);

        upload_as_dtype(ctx, bX, hX, (size_t)M * K, TC_DTYPE_F16);
        upload_as_dtype(ctx, bW, hW, (size_t)N * K, TC_DTYPE_F16);
        upload_as_dtype(ctx, bG, hG, (size_t)K, TC_DTYPE_F16);

        FUZZ_CHECK(tc_quantize_weights(ctx, bW, bWq, fmt, N, K) == TC_OK, "quantize_weights trial=%d", t);
        uint8_t* hWq = (uint8_t*)malloc(qbytes);
        buf_download(bWq, hWq, qbytes);
        double* refW = (double*)malloc((size_t)N * K * sizeof(double));
        dequantize_ref(hWq, fmt, N, K, refW);

        FUZZ_CHECK(tc_gemv_quantized(ctx, bX, bWq, bY, fmt, M, N, K) == TC_OK, "gemv_quantized trial=%d", t);
        download_as_f32(ctx, bY, hY, (size_t)M * N, TC_DTYPE_F16);

        double worst = 0.0, scale = 1.0;
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                double acc = 0.0;
                for (int k = 0; k < K; k++) acc += (double)hX[(size_t)m * K + k] * refW[(size_t)n * K + k];
                double e = fabs((double)hY[(size_t)m * N + n] - acc);
                if (e > worst) worst = e;
                if (fabs(acc) > scale) scale = fabs(acc);
            }
        }
        double rel = worst / (scale + 1.0);
        if (rel > max_q_err) max_q_err = rel;
        FUZZ_CHECK(rel < 1.5e-2, "gemv_quantized mismatch trial=%d fmt=%d M=%d N=%d K=%d rel=%.3e",
                   t, (int)fmt, M, N, K, rel);

        /* Fused RMSNorm + quantized GEMV */
        float eps = 1e-5f;
        FUZZ_CHECK(tc_fused_rmsnorm_gemv_quantized(ctx, bX, bG, bWq, bY, fmt, M, N, K, eps) == TC_OK,
                   "fused_rmsnorm_gemv_quantized trial=%d", t);
        download_as_f32(ctx, bY, hY, (size_t)M * N, TC_DTYPE_F16);
        double fw = 0.0, fs = 1.0;
        for (int m = 0; m < M; m++) {
            double ss = 0.0;
            for (int k = 0; k < K; k++) ss += (double)hX[(size_t)m * K + k] * (double)hX[(size_t)m * K + k];
            double rstd = 1.0 / sqrt(ss / (double)K + (double)eps);
            for (int n = 0; n < N; n++) {
                double acc = 0.0;
                for (int k = 0; k < K; k++) {
                    double xn = (double)hX[(size_t)m * K + k] * rstd * (double)hG[k];
                    acc += xn * refW[(size_t)n * K + k];
                }
                double e = fabs((double)hY[(size_t)m * N + n] - acc);
                if (e > fw) fw = e;
                if (fabs(acc) > fs) fs = fabs(acc);
            }
        }
        double frel = fw / (fs + 1.0);
        if (frel > max_fused_err) max_fused_err = frel;
        FUZZ_CHECK(frel < 2e-2, "fused_rmsnorm_qgemv mismatch trial=%d rel=%.3e", t, frel);

        tc_buffer_free(ctx, bX); tc_buffer_free(ctx, bW); tc_buffer_free(ctx, bWq);
        tc_buffer_free(ctx, bY); tc_buffer_free(ctx, bG);
        free(hX); free(hW); free(hG); free(hY); free(hWq); free(refW);
    }
    printf("  Quantized GEMV max rel=%.2e, Fused RMSNorm+QGEMV max rel=%.2e\n", max_q_err, max_fused_err);
}

/* =========================================================================
 * 4. Differential Training Kernels (RMSNorm, LayerNorm, RoPE, SwiGLU, Softmax, AdamW)
 * ========================================================================= */
static void fuzz_training_ops(tc_context* ctx, int n_trials) {
    printf("[4/7] Fuzzing Training Ops (RMSNorm/LayerNorm/RoPE/SwiGLU/Softmax/AdamW, %d trials)...\n", n_trials);
    for (int t = 0; t < n_trials; t++) {
        int N = rng_int(3, 37);
        int D = rng_int(16, 192);
        if (D % 2 != 0) D++;
        float eps = 1e-5f;

        /* --- RMSNorm fwd + bwd --- */
        {
            float* hX = (float*)malloc((size_t)N * D * sizeof(float));
            float* hG = (float*)malloc((size_t)D * sizeof(float));
            float* hdY = (float*)malloc((size_t)N * D * sizeof(float));
            float* hY = (float*)malloc((size_t)N * D * sizeof(float));
            float* hR = (float*)malloc((size_t)N * sizeof(float));
            float* hdX = (float*)malloc((size_t)N * D * sizeof(float));
            float* hdG = (float*)malloc((size_t)D * sizeof(float));
            for (int i = 0; i < N * D; i++) {
                hX[i] = (t == 0 && i < D) ? 0.0f : rng_range(-2.0f, 2.0f);
                hdY[i] = rng_range(-1.0f, 1.0f);
            }
            for (int i = 0; i < D; i++) hG[i] = rng_range(0.5f, 1.5f);
            quantize_roundtrip_f32(hX, (size_t)N * D, TC_DTYPE_F16);
            quantize_roundtrip_f32(hG, (size_t)D, TC_DTYPE_F16);
            quantize_roundtrip_f32(hdY, (size_t)N * D, TC_DTYPE_F16);

            tc_buffer *bX, *bG, *bY, *bR, *bdY, *bdX, *bdG;
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bX);
            tc_buffer_alloc(ctx, (size_t)D * 2, &bG);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bY);
            tc_buffer_alloc(ctx, (size_t)N * 4, &bR);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bdY);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bdX);
            tc_buffer_alloc(ctx, (size_t)D * 4, &bdG);
            upload_as_dtype(ctx, bX, hX, (size_t)N * D, TC_DTYPE_F16);
            upload_as_dtype(ctx, bG, hG, (size_t)D, TC_DTYPE_F16);
            upload_as_dtype(ctx, bdY, hdY, (size_t)N * D, TC_DTYPE_F16);

            FUZZ_CHECK(tc_rmsnorm_forward(ctx, bX, bG, bY, bR, N, D, eps) == TC_OK, "rmsnorm_fwd");
            FUZZ_CHECK(tc_rmsnorm_backward(ctx, bX, bG, bdY, bR, bdX, bdG, N, D) == TC_OK, "rmsnorm_bwd");
            download_as_f32(ctx, bY, hY, (size_t)N * D, TC_DTYPE_F16);
            buf_download(bR, hR, (size_t)N * 4);
            download_as_f32(ctx, bdX, hdX, (size_t)N * D, TC_DTYPE_F16);

            double max_y = 0.0, max_dx = 0.0;
            for (int r = 0; r < N; r++) {
                double ss = 0.0;
                for (int c = 0; c < D; c++) ss += (double)hX[r * D + c] * (double)hX[r * D + c];
                double rstd = 1.0 / sqrt(ss / (double)D + (double)eps);
                double dot = 0.0;
                for (int c = 0; c < D; c++) {
                    double yref = (double)hX[r * D + c] * rstd * (double)hG[c];
                    double ey = fabs((double)hY[r * D + c] - yref);
                    if (ey > max_y) max_y = ey;
                    dot += (double)hdY[r * D + c] * (double)hG[c] * (double)hX[r * D + c];
                }
                for (int c = 0; c < D; c++) {
                    double dxref = rstd * ((double)hdY[r * D + c] * (double)hG[c]
                                           - (double)hX[r * D + c] * rstd * rstd * dot / (double)D);
                    double edx = fabs((double)hdX[r * D + c] - dxref) / (fabs(dxref) + 1.0);
                    if (edx > max_dx) max_dx = edx;
                }
            }
            FUZZ_CHECK(max_y < 1e-2 && max_dx < 2e-2, "rmsnorm trial=%d max_y=%.3e max_dx=%.3e", t, max_y, max_dx);
            tc_buffer_free(ctx, bX); tc_buffer_free(ctx, bG); tc_buffer_free(ctx, bY); tc_buffer_free(ctx, bR);
            tc_buffer_free(ctx, bdY); tc_buffer_free(ctx, bdX); tc_buffer_free(ctx, bdG);
            free(hX); free(hG); free(hdY); free(hY); free(hR); free(hdX); free(hdG);
        }

        /* --- LayerNorm fwd + bwd (including constant-row variance=0!) --- */
        {
            float* hX = (float*)malloc((size_t)N * D * sizeof(float));
            float* hG = (float*)malloc((size_t)D * sizeof(float));
            float* hB = (float*)malloc((size_t)D * sizeof(float));
            float* hdY = (float*)malloc((size_t)N * D * sizeof(float));
            float* hY = (float*)malloc((size_t)N * D * sizeof(float));
            float* hdX = (float*)malloc((size_t)N * D * sizeof(float));
            for (int i = 0; i < N * D; i++) {
                hX[i] = (t == 0 && i < D) ? 3.5f : rng_range(-2.0f, 2.0f);
                hdY[i] = rng_range(-1.0f, 1.0f);
            }
            for (int i = 0; i < D; i++) { hG[i] = rng_range(0.5f, 1.5f); hB[i] = rng_range(-0.5f, 0.5f); }
            quantize_roundtrip_f32(hX, (size_t)N * D, TC_DTYPE_F16);
            quantize_roundtrip_f32(hG, (size_t)D, TC_DTYPE_F16);
            quantize_roundtrip_f32(hB, (size_t)D, TC_DTYPE_F16);
            quantize_roundtrip_f32(hdY, (size_t)N * D, TC_DTYPE_F16);

            tc_buffer *bX, *bG, *bB, *bY, *bM, *bR, *bdY, *bdX;
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bX);
            tc_buffer_alloc(ctx, (size_t)D * 2, &bG);
            tc_buffer_alloc(ctx, (size_t)D * 2, &bB);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bY);
            tc_buffer_alloc(ctx, (size_t)N * 4, &bM);
            tc_buffer_alloc(ctx, (size_t)N * 4, &bR);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bdY);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bdX);
            upload_as_dtype(ctx, bX, hX, (size_t)N * D, TC_DTYPE_F16);
            upload_as_dtype(ctx, bG, hG, (size_t)D, TC_DTYPE_F16);
            upload_as_dtype(ctx, bB, hB, (size_t)D, TC_DTYPE_F16);
            upload_as_dtype(ctx, bdY, hdY, (size_t)N * D, TC_DTYPE_F16);

            FUZZ_CHECK(tc_layernorm_forward(ctx, bX, bG, bB, bY, bM, bR, N, D, eps) == TC_OK, "layernorm_fwd");
            FUZZ_CHECK(tc_layernorm_backward(ctx, bX, bG, bdY, bM, bR, bdX, N, D) == TC_OK, "layernorm_bwd");
            download_as_f32(ctx, bY, hY, (size_t)N * D, TC_DTYPE_F16);
            download_as_f32(ctx, bdX, hdX, (size_t)N * D, TC_DTYPE_F16);

            double max_y = 0.0;
            int all_fin = 1;
            for (int r = 0; r < N; r++) {
                double mean = 0.0;
                for (int c = 0; c < D; c++) mean += (double)hX[r * D + c];
                mean /= (double)D;
                double var = 0.0;
                for (int c = 0; c < D; c++) { double d = (double)hX[r * D + c] - mean; var += d * d; }
                double rstd = 1.0 / sqrt(var / (double)D + (double)eps);
                for (int c = 0; c < D; c++) {
                    double yref = ((double)hX[r * D + c] - mean) * rstd * (double)hG[c] + (double)hB[c];
                    double e = fabs((double)hY[r * D + c] - yref);
                    if (e > max_y) max_y = e;
                    if (!isfinite(hdX[r * D + c])) all_fin = 0;
                }
            }
            FUZZ_CHECK(max_y < 1.5e-2 && all_fin, "layernorm trial=%d max_y=%.3e fin=%d", t, max_y, all_fin);
            tc_buffer_free(ctx, bX); tc_buffer_free(ctx, bG); tc_buffer_free(ctx, bB); tc_buffer_free(ctx, bY);
            tc_buffer_free(ctx, bM); tc_buffer_free(ctx, bR); tc_buffer_free(ctx, bdY); tc_buffer_free(ctx, bdX);
            free(hX); free(hG); free(hB); free(hdY); free(hY); free(hdX);
        }

        /* --- RoPE exact orthogonality: bwd(fwd(x)) == x --- */
        {
            int B = 2, H = 3, S = 11, HD = 32;
            size_t tot = (size_t)B * H * S * HD;
            float* hX0 = (float*)malloc(tot * sizeof(float));
            float* hX1 = (float*)malloc(tot * sizeof(float));
            float* hCos = (float*)malloc((size_t)S * (HD / 2) * sizeof(float));
            float* hSin = (float*)malloc((size_t)S * (HD / 2) * sizeof(float));
            for (size_t i = 0; i < tot; i++) hX0[i] = rng_range(-2.0f, 2.0f);
            quantize_roundtrip_f32(hX0, tot, TC_DTYPE_F16);
            for (int s = 0; s < S; s++) {
                for (int d = 0; d < HD / 2; d++) {
                    double ang = (double)s / pow(10000.0, (double)(2 * d) / (double)HD);
                    hCos[s * (HD / 2) + d] = (float)cos(ang);
                    hSin[s * (HD / 2) + d] = (float)sin(ang);
                }
            }
            tc_buffer *bX, *bC, *bS;
            tc_buffer_alloc(ctx, tot * 2, &bX);
            tc_buffer_alloc(ctx, (size_t)S * (HD / 2) * 4, &bC);
            tc_buffer_alloc(ctx, (size_t)S * (HD / 2) * 4, &bS);
            upload_as_dtype(ctx, bX, hX0, tot, TC_DTYPE_F16);
            buf_upload(bC, hCos, (size_t)S * (HD / 2) * 4);
            buf_upload(bS, hSin, (size_t)S * (HD / 2) * 4);
            FUZZ_CHECK(tc_rope_forward(ctx, bX, bC, bS, B, H, S, HD) == TC_OK, "rope_fwd");
            FUZZ_CHECK(tc_rope_backward(ctx, bX, bC, bS, B, H, S, HD) == TC_OK, "rope_bwd");
            download_as_f32(ctx, bX, hX1, tot, TC_DTYPE_F16);
            double err = 0.0;
            for (size_t i = 0; i < tot; i++) {
                double e = fabs((double)hX1[i] - (double)hX0[i]);
                if (e > err) err = e;
            }
            FUZZ_CHECK(err < 1e-2, "rope roundtrip err=%.3e", err);
            tc_buffer_free(ctx, bX); tc_buffer_free(ctx, bC); tc_buffer_free(ctx, bS);
            free(hX0); free(hX1); free(hCos); free(hSin);
        }

        /* --- SwiGLU fwd + bwd (with extreme logits ±20) --- */
        {
            int n = N * D;
            float* hGate = (float*)malloc((size_t)n * sizeof(float));
            float* hUp   = (float*)malloc((size_t)n * sizeof(float));
            float* hOut  = (float*)malloc((size_t)n * sizeof(float));
            float* hdOut = (float*)malloc((size_t)n * sizeof(float));
            float* hdG   = (float*)malloc((size_t)n * sizeof(float));
            float* hdU   = (float*)malloc((size_t)n * sizeof(float));
            for (int i = 0; i < n; i++) {
                hGate[i] = (t == 0 && i < 8) ? (i % 2 ? 20.0f : -20.0f) : rng_range(-4.0f, 4.0f);
                hUp[i]   = rng_range(-2.0f, 2.0f);
                hdOut[i] = rng_range(-1.0f, 1.0f);
            }
            quantize_roundtrip_f32(hGate, (size_t)n, TC_DTYPE_F16);
            quantize_roundtrip_f32(hUp, (size_t)n, TC_DTYPE_F16);
            quantize_roundtrip_f32(hdOut, (size_t)n, TC_DTYPE_F16);

            tc_buffer *bG, *bU, *bO, *bdO, *bdG, *bdU;
            tc_buffer_alloc(ctx, (size_t)n * 2, &bG);
            tc_buffer_alloc(ctx, (size_t)n * 2, &bU);
            tc_buffer_alloc(ctx, (size_t)n * 2, &bO);
            tc_buffer_alloc(ctx, (size_t)n * 2, &bdO);
            tc_buffer_alloc(ctx, (size_t)n * 2, &bdG);
            tc_buffer_alloc(ctx, (size_t)n * 2, &bdU);
            upload_as_dtype(ctx, bG, hGate, (size_t)n, TC_DTYPE_F16);
            upload_as_dtype(ctx, bU, hUp, (size_t)n, TC_DTYPE_F16);
            upload_as_dtype(ctx, bdO, hdOut, (size_t)n, TC_DTYPE_F16);

            FUZZ_CHECK(tc_swiglu_forward(ctx, bG, bU, bO, n) == TC_OK, "swiglu_fwd");
            FUZZ_CHECK(tc_swiglu_backward(ctx, bG, bU, bdO, bdG, bdU, n) == TC_OK, "swiglu_bwd");
            download_as_f32(ctx, bO, hOut, (size_t)n, TC_DTYPE_F16);
            download_as_f32(ctx, bdG, hdG, (size_t)n, TC_DTYPE_F16);
            download_as_f32(ctx, bdU, hdU, (size_t)n, TC_DTYPE_F16);

            double max_e = 0.0;
            int fin = 1;
            for (int i = 0; i < n; i++) {
                double g = hGate[i], u = hUp[i], dout = hdOut[i];
                double sig = 1.0 / (1.0 + exp(-g));
                double silu = g * sig;
                double yref = silu * u;
                double dsilu = sig * (1.0 + g * (1.0 - sig));
                double dgref = dout * u * dsilu;
                double duref = dout * silu;
                if (!isfinite(hOut[i]) || !isfinite(hdG[i]) || !isfinite(hdU[i])) { fin = 0; break; }
                double e = fabs((double)hOut[i] - yref) / (fabs(yref) + 1.0);
                double eg = fabs((double)hdG[i] - dgref) / (fabs(dgref) + 1.0);
                double eu = fabs((double)hdU[i] - duref) / (fabs(duref) + 1.0);
                if (e > max_e) max_e = e;
                if (eg > max_e) max_e = eg;
                if (eu > max_e) max_e = eu;
            }
            FUZZ_CHECK(fin && max_e < 2e-2, "swiglu trial=%d fin=%d max_e=%.3e", t, fin, max_e);
            tc_buffer_free(ctx, bG); tc_buffer_free(ctx, bU); tc_buffer_free(ctx, bO);
            tc_buffer_free(ctx, bdO); tc_buffer_free(ctx, bdG); tc_buffer_free(ctx, bdU);
            free(hGate); free(hUp); free(hOut); free(hdOut); free(hdG); free(hdU);
        }

        /* --- Softmax fwd + bwd (extreme logits ±30) --- */
        {
            float* hX = (float*)malloc((size_t)N * D * sizeof(float));
            float* hY = (float*)malloc((size_t)N * D * sizeof(float));
            float* hdY = (float*)malloc((size_t)N * D * sizeof(float));
            float* hdX = (float*)malloc((size_t)N * D * sizeof(float));
            for (int i = 0; i < N * D; i++) {
                hX[i] = (t == 0) ? rng_range(-30.0f, 30.0f) : rng_range(-5.0f, 5.0f);
                hdY[i] = rng_range(-1.0f, 1.0f);
            }
            quantize_roundtrip_f32(hX, (size_t)N * D, TC_DTYPE_F16);
            quantize_roundtrip_f32(hdY, (size_t)N * D, TC_DTYPE_F16);

            tc_buffer *bX, *bY, *bdY, *bdX;
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bX);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bY);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bdY);
            tc_buffer_alloc(ctx, (size_t)N * D * 2, &bdX);
            upload_as_dtype(ctx, bX, hX, (size_t)N * D, TC_DTYPE_F16);
            upload_as_dtype(ctx, bdY, hdY, (size_t)N * D, TC_DTYPE_F16);

            FUZZ_CHECK(tc_softmax_forward(ctx, bX, bY, N, D) == TC_OK, "softmax_fwd");
            FUZZ_CHECK(tc_softmax_backward(ctx, bY, bdY, bdX, N, D) == TC_OK, "softmax_bwd");
            download_as_f32(ctx, bY, hY, (size_t)N * D, TC_DTYPE_F16);
            download_as_f32(ctx, bdX, hdX, (size_t)N * D, TC_DTYPE_F16);

            double max_e = 0.0;
            int ok = 1;
            for (int r = 0; r < N; r++) {
                double sum = 0.0;
                double m = -1e300;
                for (int c = 0; c < D; c++) if (hX[r * D + c] > m) m = hX[r * D + c];
                double rsum = 0.0;
                for (int c = 0; c < D; c++) rsum += exp((double)hX[r * D + c] - m);
                for (int c = 0; c < D; c++) {
                    double y = (double)hY[r * D + c];
                    double yref = exp((double)hX[r * D + c] - m) / rsum;
                    if (!isfinite(y) || y < 0.0 || !isfinite(hdX[r * D + c])) ok = 0;
                    sum += y;
                    double e = fabs(y - yref);
                    if (e > max_e) max_e = e;
                }
                if (fabs(sum - 1.0) > 2e-2) ok = 0;
            }
            FUZZ_CHECK(ok && max_e < 1e-2, "softmax trial=%d ok=%d max_e=%.3e", t, ok, max_e);
            tc_buffer_free(ctx, bX); tc_buffer_free(ctx, bY); tc_buffer_free(ctx, bdY); tc_buffer_free(ctx, bdX);
            free(hX); free(hY); free(hdY); free(hdX);
        }

        /* --- AdamW step (F32 & F16 grads) --- */
        {
            int n = N * D;
            tc_dtype_t gdt = (t % 2 == 0) ? TC_DTYPE_F32 : TC_DTYPE_F16;
            float* hp = (float*)malloc((size_t)n * sizeof(float));
            float* hm = (float*)malloc((size_t)n * sizeof(float));
            float* hv = (float*)malloc((size_t)n * sizeof(float));
            float* hg = (float*)malloc((size_t)n * sizeof(float));
            float* hp_out = (float*)malloc((size_t)n * sizeof(float));
            for (int i = 0; i < n; i++) {
                hp[i] = rng_range(-2.0f, 2.0f);
                hm[i] = rng_range(-0.1f, 0.1f);
                hv[i] = rng_range(0.0f, 0.2f);
                hg[i] = rng_range(-1.0f, 1.0f);
            }
            quantize_roundtrip_f32(hg, (size_t)n, gdt);
            float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, wd = 0.01f;
            float bc1 = 1.0f - powf(b1, (float)(t + 1));
            float bc2 = 1.0f - powf(b2, (float)(t + 1));

            tc_buffer *bp, *bm, *bv, *bg;
            tc_buffer_alloc(ctx, (size_t)n * 4, &bp);
            tc_buffer_alloc(ctx, (size_t)n * 4, &bm);
            tc_buffer_alloc(ctx, (size_t)n * 4, &bv);
            tc_buffer_alloc(ctx, (size_t)n * (gdt == TC_DTYPE_F32 ? 4 : 2), &bg);
            buf_upload(bp, hp, (size_t)n * 4);
            buf_upload(bm, hm, (size_t)n * 4);
            buf_upload(bv, hv, (size_t)n * 4);
            upload_as_dtype(ctx, bg, hg, (size_t)n, gdt);

            FUZZ_CHECK(tc_adamw_step(ctx, bp, bm, bv, bg, gdt, n, lr, b1, b2, 1e-8f, wd, bc1, bc2) == TC_OK,
                       "adamw_step");
            buf_download(bp, hp_out, (size_t)n * 4);
            double max_e = 0.0;
            for (int i = 0; i < n; i++) {
                double m = (double)b1 * hm[i] + (1.0 - b1) * hg[i];
                double v = (double)b2 * hv[i] + (1.0 - b2) * hg[i] * hg[i];
                double mh = m / bc1;
                double vh = v / bc2;
                double pref = (double)hp[i] * (1.0 - (double)lr * wd) - (double)lr * mh / (sqrt(vh) + 1e-8);
                double e = fabs((double)hp_out[i] - pref);
                if (e > max_e) max_e = e;
            }
            FUZZ_CHECK(max_e < 1e-4, "adamw trial=%d gdt=%d max_e=%.3e", t, (int)gdt, max_e);
            tc_buffer_free(ctx, bp); tc_buffer_free(ctx, bm); tc_buffer_free(ctx, bv); tc_buffer_free(ctx, bg);
            free(hp); free(hm); free(hv); free(hg); free(hp_out);
        }
    }
}

/* =========================================================================
 * 5. Differential Conv2D Forward & Backward (Input & Weight)
 * ========================================================================= */
static void fuzz_conv2d(tc_context* ctx, int n_trials) {
    printf("[5/7] Fuzzing Conv2D fwd+bwd (%d trials)...\n", n_trials);
    for (int t = 0; t < n_trials; t++) {
        int B = rng_int(1, 2);
        int Cin = rng_int(2, 6);
        int Cout = rng_int(2, 6);
        int H = rng_int(5, 11), W = rng_int(5, 11);
        int kH = (t % 2 == 0) ? 3 : 1;
        int kW = (t % 3 == 0) ? 3 : 2;
        int pad_h = (kH > 1) ? rng_int(0, 1) : 0;
        int pad_w = (kW > 1) ? rng_int(0, 1) : 0;
        int stride_h = rng_int(1, 2), stride_w = rng_int(1, 2);
        int out_H = (H + 2 * pad_h - kH) / stride_h + 1;
        int out_W = (W + 2 * pad_w - kW) / stride_w + 1;
        if (out_H <= 0 || out_W <= 0) continue;

        size_t nX = (size_t)B * Cin * H * W;
        size_t nW = (size_t)Cout * Cin * kH * kW;
        size_t nY = (size_t)B * Cout * out_H * out_W;
        size_t nCol = (size_t)B * (Cin * kH * kW) * out_H * out_W;

        float* hX = (float*)malloc(nX * sizeof(float));
        float* hW = (float*)malloc(nW * sizeof(float));
        float* hBias = (float*)malloc((size_t)Cout * sizeof(float));
        float* hY = (float*)malloc(nY * sizeof(float));
        float* hdY = (float*)malloc(nY * sizeof(float));
        float* hdX = (float*)malloc(nX * sizeof(float));
        float* hdW = (float*)malloc(nW * sizeof(float));

        for (size_t i = 0; i < nX; i++) hX[i] = rng_range(-1.0f, 1.0f);
        for (size_t i = 0; i < nW; i++) hW[i] = rng_range(-1.0f, 1.0f);
        for (int i = 0; i < Cout; i++) hBias[i] = rng_range(-0.5f, 0.5f);
        for (size_t i = 0; i < nY; i++) hdY[i] = rng_range(-1.0f, 1.0f);
        quantize_roundtrip_f32(hX, nX, TC_DTYPE_F16);
        quantize_roundtrip_f32(hW, nW, TC_DTYPE_F16);
        quantize_roundtrip_f32(hBias, (size_t)Cout, TC_DTYPE_F16);
        quantize_roundtrip_f32(hdY, nY, TC_DTYPE_F16);

        tc_buffer *bX, *bW, *bBias, *bY, *bCol, *bdY, *bdX, *bdW, *bScratchF32;
        tc_buffer_alloc(ctx, nX * 2, &bX);
        tc_buffer_alloc(ctx, nW * 2, &bW);
        tc_buffer_alloc(ctx, (size_t)Cout * 2, &bBias);
        tc_buffer_alloc(ctx, nY * 2, &bY);
        tc_buffer_alloc(ctx, nCol * 2, &bCol);
        tc_buffer_alloc(ctx, nY * 2, &bdY);
        tc_buffer_alloc(ctx, nX * 2, &bdX);
        tc_buffer_alloc(ctx, nW * 2, &bdW);
        tc_buffer_alloc(ctx, nX * 4, &bScratchF32);

        upload_as_dtype(ctx, bX, hX, nX, TC_DTYPE_F16);
        upload_as_dtype(ctx, bW, hW, nW, TC_DTYPE_F16);
        upload_as_dtype(ctx, bBias, hBias, (size_t)Cout, TC_DTYPE_F16);
        upload_as_dtype(ctx, bdY, hdY, nY, TC_DTYPE_F16);
        float* zeros = (float*)calloc(nX, sizeof(float));
        buf_upload(bScratchF32, zeros, nX * 4);
        free(zeros);

        FUZZ_CHECK(tc_conv2d_forward(ctx, bX, bW, bBias, bY, bCol,
                                     B, Cin, Cout, H, W, kH, kW,
                                     pad_h, pad_w, stride_h, stride_w, out_H, out_W) == TC_OK,
                   "conv2d_fwd trial=%d", t);
        download_as_f32(ctx, bY, hY, nY, TC_DTYPE_F16);

        double max_y = 0.0;
        for (int b = 0; b < B; b++)
            for (int oc = 0; oc < Cout; oc++)
                for (int oh = 0; oh < out_H; oh++)
                    for (int ow = 0; ow < out_W; ow++) {
                        double acc = hBias[oc];
                        for (int ic = 0; ic < Cin; ic++)
                            for (int kh = 0; kh < kH; kh++)
                                for (int kw = 0; kw < kW; kw++) {
                                    int ih = oh * stride_h - pad_h + kh;
                                    int iw = ow * stride_w - pad_w + kw;
                                    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                        size_t xi = (((size_t)b * Cin + ic) * H + ih) * W + iw;
                                        size_t wi = (((size_t)oc * Cin + ic) * kH + kh) * kW + kw;
                                        acc += (double)hX[xi] * (double)hW[wi];
                                    }
                                }
                        size_t yi = (((size_t)b * Cout + oc) * out_H + oh) * out_W + ow;
                        double e = fabs((double)hY[yi] - acc);
                        if (e > max_y) max_y = e;
                    }
        FUZZ_CHECK(max_y < 2e-2, "conv2d_fwd err=%.3e trial=%d", max_y, t);

        FUZZ_CHECK(tc_conv2d_backward_input(ctx, bdY, bW, bdX, bCol, bScratchF32,
                                            B, Cin, Cout, H, W, kH, kW,
                                            pad_h, pad_w, stride_h, stride_w, out_H, out_W) == TC_OK,
                   "conv2d_bwd_in trial=%d", t);
        FUZZ_CHECK(tc_conv2d_backward_weight(ctx, bX, bdY, bdW, bCol,
                                             B, Cin, Cout, H, W, kH, kW,
                                             pad_h, pad_w, stride_h, stride_w, out_H, out_W) == TC_OK,
                   "conv2d_bwd_wt trial=%d", t);
        download_as_f32(ctx, bdX, hdX, nX, TC_DTYPE_F16);
        download_as_f32(ctx, bdW, hdW, nW, TC_DTYPE_F16);

        /* Adjoint identity: <dY, Conv(X, W_no_bias)> == <dX, X> and == <dW, W> */
        double lhs = 0.0, rhs_x = 0.0, rhs_w = 0.0;
        for (int b = 0; b < B; b++)
            for (int oc = 0; oc < Cout; oc++)
                for (int oh = 0; oh < out_H; oh++)
                    for (int ow = 0; ow < out_W; ow++) {
                        size_t yi = (((size_t)b * Cout + oc) * out_H + oh) * out_W + ow;
                        lhs += (double)hdY[yi] * ((double)hY[yi] - (double)hBias[oc]);
                    }
        for (size_t i = 0; i < nX; i++) rhs_x += (double)hdX[i] * (double)hX[i];
        for (size_t i = 0; i < nW; i++) rhs_w += (double)hdW[i] * (double)hW[i];
        double tol_adj = 5e-2 * (fabs(lhs) + 1.0);
        FUZZ_CHECK(fabs(lhs - rhs_x) < tol_adj && fabs(lhs - rhs_w) < tol_adj,
                   "conv2d adjoint trial=%d lhs=%.4f rhs_x=%.4f rhs_w=%.4f", t, lhs, rhs_x, rhs_w);

        tc_buffer_free(ctx, bX); tc_buffer_free(ctx, bW); tc_buffer_free(ctx, bBias); tc_buffer_free(ctx, bY);
        tc_buffer_free(ctx, bCol); tc_buffer_free(ctx, bdY); tc_buffer_free(ctx, bdX); tc_buffer_free(ctx, bdW);
        tc_buffer_free(ctx, bScratchF32);
        free(hX); free(hW); free(hBias); free(hY); free(hdY); free(hdX); free(hdW);
    }
}

/* =========================================================================
 * 6. Differential Sparse 2:4 Prune / Check / GEMM
 * ========================================================================= */
static void fuzz_sparse24(tc_context* ctx, int n_trials) {
    printf("[6/7] Fuzzing Sparse 2:4 prune+check+GEMM (%d trials)...\n", n_trials);
    for (int t = 0; t < n_trials; t++) {
        int M = rng_int(5, 49);
        int N = rng_int(5, 49);
        int K = rng_int(1, 16) * 4;
        tc_dtype_t dt = (t % 2 == 0) ? TC_DTYPE_F16 : TC_DTYPE_F32;
        size_t esz = (dt == TC_DTYPE_F32) ? 4 : 2;

        float* hA = (float*)malloc((size_t)M * K * sizeof(float));
        float* hB = (float*)malloc((size_t)K * N * sizeof(float));
        float* hC = (float*)malloc((size_t)M * N * sizeof(float));
        for (int i = 0; i < M * K; i++) hA[i] = rng_range(-1.0f, 1.0f);
        for (int i = 0; i < K * N; i++) hB[i] = rng_range(-1.0f, 1.0f);
        quantize_roundtrip_f32(hA, (size_t)M * K, dt);
        quantize_roundtrip_f32(hB, (size_t)K * N, dt);

        tc_buffer *bA, *bB, *bC;
        tc_buffer_alloc(ctx, (size_t)M * K * esz, &bA);
        tc_buffer_alloc(ctx, (size_t)K * N * esz, &bB);
        tc_buffer_alloc(ctx, (size_t)M * N * esz, &bC);
        upload_as_dtype(ctx, bA, hA, (size_t)M * K, dt);
        upload_as_dtype(ctx, bB, hB, (size_t)K * N, dt);

        /* Prune B (rows=N, cols=K? Wait: prune operates along cols in blocks of 4;
         * here check cols % 4 == 0 so pass rows=M_pr=N if B is [N,K], or if B is [K,N] make N%4==0) */
        int N4 = (N + 3) & ~3;
        tc_buffer_free(ctx, bB); tc_buffer_free(ctx, bC);
        free(hB); free(hC);
        hB = (float*)malloc((size_t)K * N4 * sizeof(float));
        hC = (float*)malloc((size_t)M * N4 * sizeof(float));
        for (int i = 0; i < K * N4; i++) hB[i] = rng_range(-1.0f, 1.0f);
        quantize_roundtrip_f32(hB, (size_t)K * N4, dt);
        tc_buffer_alloc(ctx, (size_t)K * N4 * esz, &bB);
        tc_buffer_alloc(ctx, (size_t)M * N4 * esz, &bC);
        upload_as_dtype(ctx, bB, hB, (size_t)K * N4, dt);

        FUZZ_CHECK(tc_sparse_24_prune(ctx, bB, dt, K, N4) == TC_OK, "sparse_24_prune");
        FUZZ_CHECK(tc_sparse_24_check(ctx, bB, dt, K, N4) == TC_OK, "sparse_24_check");
        download_as_f32(ctx, bB, hB, (size_t)K * N4, dt);

        FUZZ_CHECK(tc_sparse_24_gemm(ctx, bA, bB, bC, M, N4, K, dt, dt, dt, 1.0f, 0.0f) == TC_OK,
                   "sparse_24_gemm");
        download_as_f32(ctx, bC, hC, (size_t)M * N4, dt);

        double worst = 0.0;
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N4; j++) {
                double acc = 0.0;
                for (int k = 0; k < K; k++) acc += (double)hA[(size_t)i * K + k] * (double)hB[(size_t)k * N4 + j];
                double e = fabs((double)hC[(size_t)i * N4 + j] - acc);
                if (e > worst) worst = e;
            }
        FUZZ_CHECK(worst < (dt == TC_DTYPE_F32 ? 1e-3 : 2e-2), "sparse_24_gemm err=%.3e", worst);

        tc_buffer_free(ctx, bA); tc_buffer_free(ctx, bB); tc_buffer_free(ctx, bC);
        free(hA); free(hB); free(hC);
    }
}

/* =========================================================================
 * 7. Differential Quantum Circuits, Trotter, QGT, Geodesics & Holonomy
 * ========================================================================= */
static void fuzz_quantum_and_geometry(int n_trials) {
    printf("[7/7] Fuzzing Quantum Gates/Trotter/QGT + Geodesics + Holonomy (%d trials)...\n", n_trials);

    static const tc_gate_type_t gates_1q[] = {
        TC_GATE_I, TC_GATE_X, TC_GATE_Y, TC_GATE_Z, TC_GATE_H, TC_GATE_S, TC_GATE_T,
        TC_GATE_RX, TC_GATE_RY, TC_GATE_RZ, TC_GATE_U1, TC_GATE_U2, TC_GATE_U3,
        TC_GATE_PHASE, TC_GATE_SDG, TC_GATE_TDG, TC_GATE_SX
    };
    static const tc_gate_type_t gates_2q[] = {
        TC_GATE_CNOT, TC_GATE_CY, TC_GATE_CZ, TC_GATE_SWAP, TC_GATE_ISWAP,
        TC_GATE_CRX, TC_GATE_CRY, TC_GATE_CRZ, TC_GATE_CH, TC_GATE_ECR,
        TC_GATE_XX, TC_GATE_YY, TC_GATE_ZZ
    };
    static const tc_gate_type_t gates_3q[] = { TC_GATE_CCX, TC_GATE_CSWAP };

    for (int t = 0; t < n_trials; t++) {
        /* 7a. Random quantum circuit unitarity & probability conservation */
        int nq = rng_int(3, 7);
        size_t sz = tc_qstate_size(nq);
        float* psi = (float*)malloc(sz * sizeof(float));
        tc_qstate_zero(psi, nq);
        for (int g = 0; g < 24; g++) {
            int kind = rng_int(0, 2);
            float params[3] = { rng_range(-3.14f, 3.14f), rng_range(-3.14f, 3.14f), rng_range(-3.14f, 3.14f) };
            if (kind == 0) {
                int q = rng_int(0, nq - 1);
                tc_gate_type_t gt = gates_1q[rng_int(0, (int)(sizeof(gates_1q)/sizeof(gates_1q[0])) - 1)];
                tc_qstate_apply_gate(psi, nq, gt, &q, params);
            } else if (kind == 1) {
                int q0 = rng_int(0, nq - 1);
                int q1 = (q0 + rng_int(1, nq - 1)) % nq;
                int qs[2] = { q0, q1 };
                tc_gate_type_t gt = gates_2q[rng_int(0, (int)(sizeof(gates_2q)/sizeof(gates_2q[0])) - 1)];
                tc_qstate_apply_gate(psi, nq, gt, qs, params);
            } else {
                int q0 = rng_int(0, nq - 1);
                int q1 = (q0 + 1) % nq;
                int q2 = (q0 + 2) % nq;
                int qs[3] = { q0, q1, q2 };
                tc_gate_type_t gt = gates_3q[rng_int(0, 1)];
                tc_qstate_apply_gate(psi, nq, gt, qs, params);
            }
        }
        float nsq = tc_qstate_norm_sq(psi, nq);
        float p1  = tc_qstate_prob_one(psi, nq, rng_int(0, nq - 1));
        FUZZ_CHECK(fabsf(nsq - 1.0f) < 1e-4f && p1 >= -1e-6f && p1 <= 1.0f + 1e-6f,
                   "qcircuit unitarity nq=%d norm_sq=%.6f p1=%.6f", nq, nsq, p1);

        /* 7b. Random Trotter evolution unitarity */
        int32_t axes0[2] = { TC_GATE_X, TC_GATE_Z };
        int32_t q0s[2]   = { 0, 1 };
        int32_t axes1[2] = { TC_GATE_Y, TC_GATE_Y };
        int32_t q1s[2]   = { 1, 2 };
        tc_pauli_term_t terms[2] = {
            { 2, axes0, q0s, rng_range(-1.0f, 1.0f) },
            { 2, axes1, q1s, rng_range(-1.0f, 1.0f) }
        };
        tc_qstate_trotter_step(psi, nq, terms, 2, rng_range(0.05f, 0.5f), 4);
        float nsq_t = tc_qstate_norm_sq(psi, nq);
        FUZZ_CHECK(fabsf(nsq_t - 1.0f) < 2e-4f, "trotter unitarity norm_sq=%.6f", nsq_t);

        /* 7c. QGT Hermiticity & PSD */
        int np = 3;
        float* dpsi_buf[3];
        const float* dpsi_ptrs[3];
        for (int p = 0; p < np; p++) {
            dpsi_buf[p] = (float*)malloc(sz * sizeof(float));
            for (size_t i = 0; i < sz; i++) dpsi_buf[p][i] = rng_range(-1.0f, 1.0f);
            dpsi_ptrs[p] = dpsi_buf[p];
        }
        float G[18]; /* 3x3 complex */
        tc_quantum_geometric_tensor(psi, dpsi_ptrs, nq, np, G);
        float herm_err = 0.0f;
        for (int i = 0; i < np; i++) {
            for (int j = 0; j < np; j++) {
                float re_ij = G[2 * (i * np + j) + 0], im_ij = G[2 * (i * np + j) + 1];
                float re_ji = G[2 * (j * np + i) + 0], im_ji = G[2 * (j * np + i) + 1];
                float e = fabsf(re_ij - re_ji) + fabsf(im_ij + im_ji);
                if (e > herm_err) herm_err = e;
            }
        }
        /* Random quadratic form v^H G v >= 0 */
        float vr[3], vi[3];
        for (int i = 0; i < np; i++) { vr[i] = rng_range(-1.0f, 1.0f); vi[i] = rng_range(-1.0f, 1.0f); }
        double qre = 0.0;
        for (int i = 0; i < np; i++)
            for (int j = 0; j < np; j++) {
                double gr = G[2 * (i * np + j) + 0], gi = G[2 * (i * np + j) + 1];
                /* (vr[i] - i vi[i]) * (gr + i gi) * (vr[j] + i vi[j]) */
                double tr = gr * vr[j] - gi * vi[j];
                double ti = gr * vi[j] + gi * vr[j];
                qre += vr[i] * tr + vi[i] * ti;
            }
        FUZZ_CHECK(herm_err < 1e-4f && qre >= -1e-4, "QGT herm_err=%.3e vHGv=%.3e", herm_err, qre);
        for (int p = 0; p < np; p++) free(dpsi_buf[p]);
        free(psi);

        /* 7d. Geodesic energy conservation on Poincare & Sphere stereographic */
        {
            int dim = rng_int(2, 4);
            float param = (t % 2 == 0) ? 1.0f : 2.0f;
            tc_metric_fn mfn = (t % 2 == 0) ? tc_metric_poincare : tc_metric_sphere_stereographic;
            float pos[4], vel[4], pos_out[4], vel_out[4];
            for (int d = 0; d < dim; d++) {
                pos[d] = rng_range(-0.25f, 0.25f);
                vel[d] = rng_range(-0.2f, 0.2f);
            }
            float E0 = 0.5f * tc_metric_apply(mfn, &param, pos, dim, vel, vel);
            int rc = tc_geodesic_integrate(mfn, &param, dim, 0.01f, 50, 1e-3f, pos, vel, pos_out, vel_out);
            float E1 = 0.5f * tc_metric_apply(mfn, &param, pos_out, dim, vel_out, vel_out);
            double relE = fabs((double)E1 - (double)E0) / (fabs((double)E0) + 1e-4);
            FUZZ_CHECK(rc == 0 && relE < 1e-2, "geodesic energy drift rc=%d E0=%.5f E1=%.5f rel=%.3e", rc, E0, E1, relE);
        }

        /* 7e. Holonomic SU(2) composition unitarity & det == 1 */
        {
            int nseg = rng_int(4, 16);
            float* gens = (float*)malloc((size_t)nseg * 3 * sizeof(float));
            for (int i = 0; i < nseg * 3; i++) gens[i] = rng_range(-1.5f, 1.5f);
            float U[8];
            int rc = tc_holonomic_compose_su2(gens, nseg, U);
            /* det(U) = U00*U11 - U01*U10 */
            float d_re = (U[0]*U[6] - U[1]*U[7]) - (U[2]*U[4] - U[3]*U[5]);
            float d_im = (U[0]*U[7] + U[1]*U[6]) - (U[2]*U[5] + U[3]*U[4]);
            float phase = 0.0f;
            tc_holonomic_berry_phase(U, &phase);
            FUZZ_CHECK(rc == 0 && fabsf(d_re - 1.0f) < 1e-4f && fabsf(d_im) < 1e-4f && isfinite(phase),
                       "holonomic SU(2) rc=%d det=(%.5f,%.5f) phase=%.4f", rc, d_re, d_im, phase);
            free(gens);
        }
    }
}

int main(void) {
    const char* seed_env = getenv("TC_FUZZ_SEED");
    if (seed_env && *seed_env) g_rng_state = strtoull(seed_env, NULL, 0);
    int scale = 1;
    const char* scale_env = getenv("TC_FUZZ_SCALE");
    if (scale_env && *scale_env) {
        int s = atoi(scale_env);
        if (s > 0) scale = s;
    }

    printf("=== TensorCore Adversarial Differential & Fuzz Suite (seed=0x%llx, scale=%dx) ===\n",
           (unsigned long long)g_rng_state, scale);

    tc_context* ctx = NULL;
    if (tc_init(&ctx) != TC_OK || !ctx) {
        fprintf(stderr, "FATAL: tc_init failed\n");
        return 1;
    }

    fuzz_gemm(ctx, 80 * scale);
    fuzz_attention(ctx, 20 * scale);
    fuzz_quantized(ctx, 24 * scale);
    fuzz_training_ops(ctx, 16 * scale);
    fuzz_conv2d(ctx, 12 * scale);
    fuzz_sparse24(ctx, 16 * scale);
    fuzz_quantum_and_geometry(25 * scale);

    tc_shutdown(ctx);

    printf("\n=== Fuzz Differential Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
