/*
 * Gates for tc_attention_decode_splitk (bitwise GeoRefine contract).
 *
 *   G0  primitives: backend probe == CPU reference, bitwise (exp, div, fma,
 *       add, mul, sub, fmax, bf16 RNE), random + edge + denormal inputs
 *   G1  backend == CPU reference, bitwise, every row of every M = 1..Mmax call
 *   G2  M-invariance: row i of an M-row call == the M=1 call for row i
 *   G3  paging invariance: shuffled pages, other block sizes, head-major and
 *       padded strides give the same bits
 *   G4  tolerance vs a straightforward FP64 softmax reference (report only;
 *       pass bound: 1 bf16 ulp of the output scale)
 *   G5  q8_0 KV: backend == CPU reference, and == the bf16 kernel on the
 *       dequantized cache, bitwise
 *   G6  batched sequences: rows alternating between two block-table rows
 *       (two physical copies of the KV under different page permutations)
 *       == the single-sequence call and == the CPU reference, bitwise
 *   G7  f16 KV (the native qLLM engine's cache): backend == CPU reference,
 *       and, on a cache whose values are all bf16-representable, == the bf16
 *       kernel on the same values, bitwise; f16 subnormals included
 *   GE  encoder entry point (tc_attention_decode_splitk_encode from a
 *       caller-owned command queue, into a command buffer or into an open
 *       encoder, no commit inside) == synchronous call, bitwise, every call
 *   GG  gated / f32-output / f32-Q calls (encoder path) == CPU reference
 *       (counted inside G1/G5a/G7a too; GG is their subtotal)
 *   NC  negative controls that must FAIL: a flipped K bit changes the output;
 *       a different split size changes the output (so an M- or
 *       occupancy-dependent split choice would be caught); NC3 the legacy
 *       xor-butterfly score order changes the output (the order is part of
 *       the certified arithmetic)
 *
 * Environment:
 *   TC_AD_GATE_LEVEL = quick (CTest default) | full (all context lengths,
 *                      including 65536)
 *   TC_AD_EXTRA_CTX  = N: also run bf16 Hq=24 and q8_0 Hq=16 cases at context N
 *                      (G1/G2/G5 only; ~2.2 KB of host memory per token)
 *   TC_AD_RECEIPT    = path of a JSON receipt to write
 *   TC_AD_RPT / TC_AD_HPT (read by the library) regroup rows / heads per
 *                      threadgroup; results must not change
 */
#include <math.h>
#if !defined(_WIN32)
#include <pthread.h>
#endif
#include "../lib/ops/attention_decode_internal.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tensorcore/tensorcore.h"
#include "tensorcore/attention_decode.h"
#include "../kernels/metal/tc_georefine_common.h"
#include "attention_decode_encode_helper.h"

/* ------------------------------------------------------------------ rng */
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint64_t rng_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double rng_unif(void) { return (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0); }
static double rng_norm(void) {
    double u1 = rng_unif(), u2 = rng_unif();
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
static uint16_t bf16_of(double x) { return tcgr_f32_to_bf16_rne((float)x); }

/* ------------------------------------------------------------- tallies */
typedef struct { long cases, elems, diff; } tally_t;
static tally_t T_G0, T_G1, T_G2, T_G3, T_G5a, T_G5b, T_G6, T_G7a, T_G7b, T_GE, T_GG,
               T_NC1, T_NC2, T_NC3;
static int g_path = 2;   /* TC_AD_PATH: 0 sync, 1 encode, 2 both (compare) */
static long g_calls = 0;
/* G4 per regime (rand, cancel, peaked, denorm) */
static double g4_max_abs[4], g4_max_rel[4], g4_max_ulp_scaled[4];
static long g4_elems[4];
static int g_fail = 0;
static tc_context* g_ctx = NULL;

/* elements of size esz (2 or 4 bytes) that differ in any bit */
static long count_diff(const void* a, const void* b, size_t n, int esz) {
    long d = 0;
    const uint8_t* x = (const uint8_t*)a;
    const uint8_t* y = (const uint8_t*)b;
    for (size_t i = 0; i < n; ++i) d += memcmp(x + i * esz, y + i * esz, esz) != 0;
    return d;
}

/* ---------------------------------------------------------------- case */
enum { REG_RAND = 0, REG_CANCEL = 1, REG_PEAKED = 2, REG_DENORM = 3 };
static const char* reg_name[] = {"rand", "cancel", "peaked", "denorm"};

typedef struct {
    int Hq, Hkv, D, bs, S, L0, Mmax, regime;
    tc_kv_format_t fmt;
    int qf, of, gated, order, bf16exact;  /* 0 defaults: bf16 Q/O, no gate, certified order */
} case_t;

typedef struct {
    case_t c;
    int Ltot, rowb, npages, nphys;
    uint8_t* Klog;   /* [Ltot][Hkv][rowb] logical rows */
    uint8_t* Vlog;
    void* Q;         /* [Mmax][Hq][D] bf16 bits or f32 (c.qf) */
    float* Gate;     /* [Mmax][Hq][D] or NULL */
    int qesz, oesz;
} data_t;

typedef struct {        /* one physical layout of a data_t */
    int bs, npages, nphys;
    uint64_t sblk, stok, shead;
    size_t bytes;
    int32_t* bt;
    uint8_t* K;
    uint8_t* V;
} layout_t;

static uint16_t f16_bits_of(float x) {   /* portable IEEE-754 binary16 RNE */
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t frac = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (frac != 0u) return (uint16_t)(sign | 0x7E00u | (frac >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        uint32_t mant = frac | 0x800000u;
        int shift = 14 - new_exp;
        uint32_t half = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t res = mant >> shift;
        if (rem > half || (rem == half && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t rem = frac & 0x1FFFu;
    uint32_t res = ((uint32_t)new_exp << 10) | (frac >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
    return (uint16_t)(sign | res);
}

static void gen_row(uint8_t* row, int D, tc_kv_format_t fmt, int regime, int is_v, int j, int bf16exact) {
    if (fmt == TC_KV_F16) {
        uint16_t* r = (uint16_t*)row;
        for (int i = 0; i < D; ++i) {
            double x;
            if (regime == REG_CANCEL && is_v) x = ((j + i) & 1 ? 8.0 : -8.0) + 0.01 * rng_norm();
            else x = rng_norm();
            if (regime == REG_DENORM && (rng_u64() & 1)) {
                /* f16 subnormal: exponent 0, random mantissa and sign */
                r[i] = (uint16_t)((rng_u64() & 0x3FFu) | ((rng_u64() & 1u) << 15));
                continue;
            }
            if (bf16exact) x = tcgr_bf16_to_f32(bf16_of(x));   /* then exact in f16 */
            r[i] = f16_bits_of((float)x);
        }
        return;
    }
    if (fmt == TC_KV_BF16) {
        uint16_t* r = (uint16_t*)row;
        for (int i = 0; i < D; ++i) {
            double x;
            if (regime == REG_CANCEL && is_v) x = ((j + i) & 1 ? 8.0 : -8.0) + 0.01 * rng_norm();
            else if (regime == REG_DENORM && is_v) x = 3e-37 * rng_norm();
            else x = rng_norm();
            r[i] = bf16_of(x);
        }
    } else {
        for (int b = 0; b < D / 32; ++b) {
            uint8_t* blk = row + 34 * b;
            uint16_t dbits = (uint16_t)(0x1C00u + (uint16_t)(rng_u64() % 0x0C00u)); /* 2^-8..2^-5 */
            memcpy(blk, &dbits, 2);
            for (int e = 0; e < 32; ++e) {
                int q = (int)(rng_u64() % 255u) - 127;
                if (regime == REG_CANCEL && is_v) q = ((j + b * 32 + e) & 1 ? 120 : -120) + (int)(rng_u64() % 3u) - 1;
                blk[2 + e] = (uint8_t)(int8_t)q;
            }
        }
    }
}

static void data_make(data_t* d, const case_t* c, uint64_t seed) {
    memset(d, 0, sizeof(*d));
    d->c = *c;
    g_rng = seed;
    d->Ltot = c->L0 + c->Mmax - 1;
    tc_attention_decode_desc tmp = {0};
    tmp.head_dim = c->D; tmp.kv_format = c->fmt;
    d->rowb = (int)tc_attention_decode_kv_row_bytes(&tmp);
    const size_t n = (size_t)d->Ltot * c->Hkv * d->rowb;
    d->Klog = (uint8_t*)malloc(n);
    d->Vlog = (uint8_t*)malloc(n);
    for (int j = 0; j < d->Ltot; ++j)
        for (int g = 0; g < c->Hkv; ++g) {
            const size_t off = ((size_t)j * c->Hkv + g) * d->rowb;
            gen_row(d->Klog + off, c->D, c->fmt, c->regime, 0, j, c->bf16exact);
            gen_row(d->Vlog + off, c->D, c->fmt, c->regime, 1, j, c->bf16exact);
        }
    const double qs = c->regime == REG_CANCEL ? 0.05 : c->regime == REG_PEAKED ? 8.0 : 2.5;
    const size_t nq = (size_t)c->Mmax * c->Hq * c->D;
    d->qesz = c->qf ? 4 : 2;
    d->oesz = c->of ? 4 : 2;
    d->Q = malloc(nq * d->qesz);
    for (size_t i = 0; i < nq; ++i) {
        if (c->qf) ((float*)d->Q)[i] = (float)(qs * rng_norm());   /* full binary32 */
        else ((uint16_t*)d->Q)[i] = bf16_of(qs * rng_norm());
    }
    d->Gate = NULL;
    if (c->gated) {
        d->Gate = (float*)malloc(nq * sizeof(float));
        for (size_t i = 0; i < nq; ++i) {
            const uint64_t k = rng_u64() % 64u;   /* saturating ends of the sigmoid too */
            d->Gate[i] = k == 0 ? -100.0f : k == 1 ? 100.0f : k == 2 ? -87.5f : (float)(3.0 * rng_norm());
        }
    }
}

static void data_free(data_t* d) { free(d->Klog); free(d->Vlog); free(d->Q); free(d->Gate); }

/* kind: 0 dense identity, 1 shuffled pages, 2 head-major strides,
 *       3 shuffled + padded page stride */
static void layout_make(layout_t* l, const data_t* d, int bs, int kind) {
    memset(l, 0, sizeof(*l));
    const int Hkv = d->c.Hkv, rowb = d->rowb;
    l->bs = bs;
    l->npages = (d->Ltot + bs - 1) / bs;
    l->nphys = l->npages + 3;
    if (kind == 2) {
        l->shead = (uint64_t)bs * rowb; l->stok = rowb; l->sblk = (uint64_t)Hkv * bs * rowb;
    } else {
        l->shead = rowb; l->stok = (uint64_t)Hkv * rowb; l->sblk = (uint64_t)Hkv * bs * rowb;
        if (kind == 3) l->sblk += 64;
    }
    l->bytes = (size_t)l->nphys * l->sblk;
    l->K = (uint8_t*)malloc(l->bytes);
    l->V = (uint8_t*)malloc(l->bytes);
    for (size_t i = 0; i < l->bytes; ++i) { l->K[i] = (uint8_t)rng_u64(); l->V[i] = (uint8_t)rng_u64(); }
    l->bt = (int32_t*)malloc(sizeof(int32_t) * l->npages);
    int32_t* perm = (int32_t*)malloc(sizeof(int32_t) * l->nphys);
    for (int i = 0; i < l->nphys; ++i) perm[i] = i;
    if (kind == 1 || kind == 3)
        for (int i = l->nphys - 1; i > 0; --i) {
            int k = (int)(rng_u64() % (uint64_t)(i + 1));
            int32_t t = perm[i]; perm[i] = perm[k]; perm[k] = t;
        }
    for (int b = 0; b < l->npages; ++b) l->bt[b] = perm[b];
    free(perm);
    for (int j = 0; j < d->Ltot; ++j)
        for (int g = 0; g < Hkv; ++g) {
            const size_t src = ((size_t)j * Hkv + g) * rowb;
            const size_t dst = (size_t)l->bt[j / bs] * l->sblk + (size_t)(j % bs) * l->stok + (size_t)g * l->shead;
            memcpy(l->K + dst, d->Klog + src, rowb);
            memcpy(l->V + dst, d->Vlog + src, rowb);
        }
}

static void layout_free(layout_t* l) { free(l->K); free(l->V); free(l->bt); }

static tc_attention_decode_desc desc_for(const data_t* d, const layout_t* l, int M, int max_ctx) {
    tc_attention_decode_desc x;
    memset(&x, 0, sizeof(x));
    x.num_rows = M; x.num_q_heads = d->c.Hq; x.num_kv_heads = d->c.Hkv; x.head_dim = d->c.D;
    x.block_size = l->bs; x.max_blocks_per_seq = l->npages; x.split_tokens = d->c.S;
    x.max_ctx_len = max_ctx; x.kv_format = d->c.fmt;
    x.softmax_scale = 1.0f / sqrtf((float)d->c.D);
    x.kv_block_stride_bytes = l->sblk; x.kv_token_stride_bytes = l->stok; x.kv_head_stride_bytes = l->shead;
    x.q_format = d->c.qf ? TC_ATTN_IO_F32 : TC_ATTN_IO_BF16;
    x.o_format = d->c.of ? TC_ATTN_IO_F32 : TC_ATTN_IO_BF16;
    x.score_order = d->c.order ? TC_ATTN_SCORE_XOR_BUTTERFLY : TC_ATTN_SCORE_LANE_PER_KEY;
    return x;
}

/* --------------------------------------------------------- backend call */
typedef struct { tc_buffer *K, *V, *bt; } dev_layout_t;

static tc_buffer* buf_from(const void* src, size_t n) {
    tc_buffer* b = NULL;
    if (tc_buffer_alloc(g_ctx, n, &b) != TC_OK) { fprintf(stderr, "alloc %zu failed\n", n); exit(2); }
    if (src) { void* p = NULL; tc_buffer_map(b, &p); memcpy(p, src, n); }
    return b;
}

static void dev_layout_make(dev_layout_t* dl, const layout_t* l) {
    dl->K = buf_from(l->K, l->bytes);
    dl->V = buf_from(l->V, l->bytes);
    dl->bt = buf_from(l->bt, sizeof(int32_t) * l->npages);
}
static void dev_layout_free(dev_layout_t* dl) {
    tc_buffer_free(g_ctx, dl->K); tc_buffer_free(g_ctx, dl->V); tc_buffer_free(g_ctx, dl->bt);
}

/* One backend call through the path(s) TC_AD_PATH selects. Gated calls
 * exist only on the encoder path. With both paths the encoder result must
 * equal the synchronous one bitwise (gate GE). Result in out (host). */
static void backend_call(const tc_attention_decode_desc* x, tc_buffer* Qb, const tc_buffer* K,
                         const tc_buffer* V, const tc_buffer* bt, const tc_buffer* rs,
                         const tc_buffer* cl, const tc_buffer* gate, size_t nout, int oesz,
                         void* out) {
    const size_t ob = nout * (size_t)oesz;
    tc_buffer* Ob = buf_from(NULL, ob);
    void* p = NULL;
    const int use_sync = !gate && g_path != 1;
    const int use_enc = gate || g_path != 0;
    if (use_sync) {
        tc_status_t s = tc_attention_decode_splitk(g_ctx, x, Qb, K, V, bt, rs, cl, Ob, NULL);
        if (s != TC_OK) { fprintf(stderr, "tc_attention_decode_splitk: %s\n", tc_status_string(s)); exit(2); }
        tc_buffer_map(Ob, &p); memcpy(out, p, ob);
    }
    if (use_enc) {
        tc_status_t s = tcad_test_encode_call(g_ctx, x, Qb, K, V, bt, rs, cl, gate, Ob, (int)(g_calls & 1));
        if (s == TC_ERR_UNSUPPORTED_FAMILY) {
            /* portable build: no command buffers; gated calls use the reference */
            if (gate) {
                void *q, *k, *v, *b, *c, *r = NULL;
                tc_buffer_map(Qb, &q); tc_buffer_map((tc_buffer*)K, &k); tc_buffer_map((tc_buffer*)V, &v);
                tc_buffer_map((tc_buffer*)bt, &b); tc_buffer_map((tc_buffer*)cl, &c);
                if (rs) tc_buffer_map((tc_buffer*)rs, &r);
                void* gp = NULL; tc_buffer_map((tc_buffer*)gate, &gp);
                s = tc_attention_decode_splitk_ref_ex(x, q, k, v, (const int32_t*)b, (const int32_t*)r,
                                                      (const int32_t*)c, (const float*)gp, out);
                if (s != TC_OK) { fprintf(stderr, "ref: %s\n", tc_status_string(s)); exit(2); }
            }
        } else if (s != TC_OK) {
            fprintf(stderr, "tc_attention_decode_splitk_encode: %s\n", tc_status_string(s)); exit(2);
        } else {
            tc_buffer_map(Ob, &p);
            if (use_sync) {
                const long dd = count_diff(p, out, nout, oesz);
                T_GE.cases++; T_GE.elems += (long)nout; T_GE.diff += dd;
                if (dd) { g_fail = 1; printf("  GE encode != sync: %ld\n", dd); }
            } else {
                memcpy(out, p, ob);
            }
        }
    }
    ++g_calls;
    tc_buffer_free(g_ctx, Ob);
}

/* rows r0..r0+M-1 of d->Q with ctx L0+r; out [M][Hq][D] */
static void run_backend_ex(const data_t* d, const layout_t* l, const dev_layout_t* dl,
                           int r0, int M, int S_override, int order_override, void* out) {
    const int Hq = d->c.Hq, D = d->c.D;
    const size_t qn = (size_t)M * Hq * D;
    tc_buffer* Qb = buf_from((const uint8_t*)d->Q + (size_t)r0 * Hq * D * d->qesz, qn * d->qesz);
    tc_buffer* Gb = d->Gate ? buf_from(d->Gate + (size_t)r0 * Hq * D, qn * 4) : NULL;
    int32_t cl[64];
    for (int i = 0; i < M; ++i) cl[i] = d->c.L0 + r0 + i;
    tc_buffer* Cb = buf_from(cl, sizeof(int32_t) * M);
    tc_attention_decode_desc x = desc_for(d, l, M, d->c.L0 + r0 + M - 1);
    if (S_override) x.split_tokens = S_override;
    if (order_override >= 0) x.score_order = (tc_attn_score_order_t)order_override;
    backend_call(&x, Qb, dl->K, dl->V, dl->bt, NULL, Cb, Gb, qn, d->oesz, out);
    tc_buffer_free(g_ctx, Qb); tc_buffer_free(g_ctx, Cb);
    if (Gb) tc_buffer_free(g_ctx, Gb);
}
static void run_backend(const data_t* d, const layout_t* l, const dev_layout_t* dl,
                        int r0, int M, int S_override, void* out) {
    run_backend_ex(d, l, dl, r0, M, S_override, -1, out);
}

/* ------------------------------------------------ CPU reference, threaded */
typedef struct { const data_t* d; const layout_t* l; int row; void* out; tc_status_t st; } refjob_t;
static void* ref_thread(void* a) {
    refjob_t* j = (refjob_t*)a;
    const size_t rown = (size_t)j->d->c.Hq * j->d->c.D;
    tc_attention_decode_desc x = desc_for(j->d, j->l, 1, j->d->c.L0 + j->row);
    int32_t cl = j->d->c.L0 + j->row;
    j->st = tc_attention_decode_splitk_ref_ex(&x, (const uint8_t*)j->d->Q + (size_t)j->row * rown * j->d->qesz,
                                              j->l->K, j->l->V, j->l->bt, NULL, &cl,
                                              j->d->Gate ? j->d->Gate + (size_t)j->row * rown : NULL, j->out);
    return NULL;
}
static void run_ref_rows(const data_t* d, const layout_t* l, void* out /* [Mmax][Hq][D] */) {
    const int Mmax = d->c.Mmax, n = d->c.Hq * d->c.D;
    refjob_t jobs[64];
#if defined(_WIN32)
    for (int r = 0; r < Mmax; ++r) {
        jobs[r] = (refjob_t){d, l, r, (uint8_t*)out + (size_t)r * n * d->oesz, TC_OK};
        ref_thread(&jobs[r]);
        if (jobs[r].st != TC_OK) { fprintf(stderr, "ref failed: %s\n", tc_status_string(jobs[r].st)); exit(2); }
    }
#else
    pthread_t th[64];
    for (int r = 0; r < Mmax; ++r) {
        jobs[r] = (refjob_t){d, l, r, (uint8_t*)out + (size_t)r * n * d->oesz, TC_OK};
        pthread_create(&th[r], NULL, ref_thread, &jobs[r]);
    }
    for (int r = 0; r < Mmax; ++r) {
        pthread_join(th[r], NULL);
        if (jobs[r].st != TC_OK) { fprintf(stderr, "ref failed: %s\n", tc_status_string(jobs[r].st)); exit(2); }
    }
#endif
}

/* ------------------------------------------------------ FP64 reference */
static double kv_val(const uint8_t* row, int i, tc_kv_format_t fmt) {
    if (fmt == TC_KV_BF16) { uint16_t b; memcpy(&b, row + 2 * i, 2); return tcgr_bf16_to_f32(b); }
    if (fmt == TC_KV_F16) { uint16_t b; memcpy(&b, row + 2 * i, 2); return tcgr_half_bits_to_f32(b); }
    const uint8_t* blk = row + 34 * (i / 32);
    uint16_t db; memcpy(&db, blk, 2);
    return (double)tcgr_q8_0_dequant(db, (int)(int8_t)blk[2 + i % 32]);
}
static double q_val(const data_t* d, size_t i) {
    return d->c.qf ? (double)((const float*)d->Q)[i] : (double)tcgr_bf16_to_f32(((const uint16_t*)d->Q)[i]);
}
static double o_val(const data_t* d, const void* out, size_t i) {
    return d->c.of ? (double)((const float*)out)[i] : (double)tcgr_bf16_to_f32(((const uint16_t*)out)[i]);
}
static void g4_check(const data_t* d, const void* out /* [Mmax][Hq][D] */) {
    const int R = d->c.regime;
    const int Hq = d->c.Hq, D = d->c.D, G = Hq / d->c.Hkv;
    const double scale = 1.0 / sqrt((double)D);
    for (int r = 0; r < d->c.Mmax; ++r) {
        const int L = d->c.L0 + r;
        double* sc = (double*)malloc(sizeof(double) * L);
        double* o = (double*)malloc(sizeof(double) * D);
        for (int h = 0; h < Hq; ++h) {
            const int g = h / G;
            const size_t qo = ((size_t)r * Hq + h) * D;
            double mx = -INFINITY;
            for (int j = 0; j < L; ++j) {
                const uint8_t* k = d->Klog + ((size_t)j * d->c.Hkv + g) * d->rowb;
                double s = 0;
                for (int i = 0; i < D; ++i) s += q_val(d, qo + i) * kv_val(k, i, d->c.fmt);
                sc[j] = s * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            double den = 0;
            for (int j = 0; j < L; ++j) { sc[j] = exp(sc[j] - mx); den += sc[j]; }
            double omax = 0;
            for (int i = 0; i < D; ++i) o[i] = 0;
            for (int j = 0; j < L; ++j) {
                const uint8_t* v = d->Vlog + ((size_t)j * d->c.Hkv + g) * d->rowb;
                for (int i = 0; i < D; ++i) o[i] += sc[j] * kv_val(v, i, d->c.fmt);
            }
            for (int i = 0; i < D; ++i) {
                o[i] /= den;
                if (d->Gate) o[i] *= 1.0 / (1.0 + exp(-(double)d->Gate[qo + i]));
                if (fabs(o[i]) > omax) omax = fabs(o[i]);
            }
            for (int i = 0; i < D; ++i) {
                const double gv = o_val(d, out, qo + i);
                const double ae = fabs(gv - o[i]);
                if (ae > g4_max_abs[R]) g4_max_abs[R] = ae;
                if (fabs(o[i]) > 1e-3 * omax && omax > 0) {
                    const double re = ae / fabs(o[i]);
                    if (re > g4_max_rel[R]) g4_max_rel[R] = re;
                }
                /* error in units of one bf16 ulp at the row's output scale */
                if (omax > 0) {
                    const double ulp = ldexp(1.0, (int)floor(log2(omax)) - 7);
                    if (ae / ulp > g4_max_ulp_scaled[R]) g4_max_ulp_scaled[R] = ae / ulp;
                }
                ++g4_elems[R];
            }
        }
        free(sc); free(o);
    }
}

/* ------------------------------------------------------------------ G0 */
static void gate_g0(void) {
    const int n = 1 << 20;
    float* a = (float*)malloc(sizeof(float) * n);
    float* b = (float*)malloc(sizeof(float) * n);
    float* c = (float*)malloc(sizeof(float) * n);
    float* og = (float*)malloc(sizeof(float) * 8 * (size_t)n);
    float* oc = (float*)malloc(sizeof(float) * 8 * (size_t)n);
    g_rng = 0xC0FFEEull;
    for (int i = 0; i < n; ++i) {
        const int kind = i % 8;
        if (kind == 0) { a[i] = (float)(-90.0 * rng_unif()); b[i] = (float)(0.5 + rng_unif()); }      /* exp domain */
        else if (kind == 1) { a[i] = (float)(rng_norm() * 100); b[i] = (float)(rng_norm() * 100); }
        else if (kind == 2) { a[i] = tcgr_as_float((uint32_t)rng_u64()); b[i] = tcgr_as_float((uint32_t)rng_u64()); }
        else if (kind == 3) { a[i] = (float)(ldexp(rng_norm(), -60)); b[i] = (float)(ldexp(rng_norm(), -70)); } /* subnormal products */
        else if (kind == 4) { a[i] = tcgr_as_float((uint32_t)(rng_u64() & 0x807FFFFFu)); b[i] = (float)rng_norm(); } /* subnormal inputs */
        else if (kind == 5) { a[i] = (float)(-86.5 + rng_unif()); b[i] = 1.0f; }                        /* exp clamp edge */
        else if (kind == 6 && (i / 8) % 4 == 0) { a[i] = (i & 64) ? -0.0f : 0.0f; b[i] = (i & 128) ? -0.0f : 0.0f; } /* signed zeros */
        else if (kind == 7 && (i / 8) % 8 == 0) {       /* NaN / inf operands */
            const uint32_t sp[6] = {0x7FC00000u, 0xFFC00001u, 0x7F800001u, 0x7F800000u, 0xFF800000u, 0x3F800000u};
            a[i] = tcgr_as_float(sp[rng_u64() % 6]); b[i] = tcgr_as_float(sp[rng_u64() % 6]);
        }
        else { a[i] = (float)rng_norm(); b[i] = (float)rng_norm(); }
        c[i] = (kind == 3) ? (float)ldexp(rng_norm(), -128) : (float)rng_norm();
    }
    tc_status_t s = tc_georefine_primitive_probe(g_ctx, a, b, c, og, n);
    if (s != TC_OK) { fprintf(stderr, "probe: %s\n", tc_status_string(s)); exit(2); }
    tc_georefine_primitive_ref(a, b, c, oc, n);
    long per_op[8] = {0}, per_op_sub[8] = {0};
    for (size_t i = 0; i < 8 * (size_t)n; ++i) {
        const uint32_t x = tcgr_as_uint(og[i]), y = tcgr_as_uint(oc[i]);
        if (x != y) {   /* strict: NaN payloads included */
            per_op[i % 8]++;
            const uint32_t e = (y >> 23) & 0xFF;
            if (e == 0) per_op_sub[i % 8]++;
        }
    }
    const char* names[8] = {"exp", "div", "fma", "add", "mul", "sub", "fmax", "bf16rne"};
    long tot = 0;
    for (int k = 0; k < 8; ++k) {
        printf("G0 %-8s diff=%ld (of which cpu result zero/subnormal %ld) of %d\n", names[k], per_op[k], per_op_sub[k], n);
        tot += per_op[k];
    }
    /* exp accuracy vs libm (double) on [-86, 0] */
    double max_ulp = 0;
    for (int i = 0; i < n; i += 8) {
        const double ref = exp((double)a[i]);
        if (ref < 1e-37) continue;
        const float got = oc[8 * (size_t)i];
        const double ulp = ldexp(1.0, (int)floor(log2(ref)) - 23);
        const double e = fabs((double)got - ref) / ulp;
        if (e > max_ulp) max_ulp = e;
    }
    printf("G0 exp accuracy vs libm double on [-86,0]: max %.3f ulp\n", max_ulp);
    T_G0.cases = 8; T_G0.elems = 8L * n; T_G0.diff = tot;
    free(a); free(b); free(c); free(og); free(oc);
}

/* ------------------------------------------------------------ one case */
static const char* fmt_name(tc_kv_format_t f) {
    return f == TC_KV_Q8_0 ? "q8_0" : f == TC_KV_F16 ? "f16" : "bf16";
}

static void run_case(const case_t* c, uint64_t seed, int do_g3, int do_g4, int do_nc) {
    data_t d;
    data_make(&d, c, seed);
    layout_t base;
    layout_make(&base, &d, c->bs, 1);
    dev_layout_t dbase;
    dev_layout_make(&dbase, &base);
    const size_t rown = (size_t)c->Hq * c->D;
    const int oesz = d.oesz;
    void* ref = malloc(oesz * rown * c->Mmax);
    void* m1 = malloc(oesz * rown * c->Mmax);
    void* gm = malloc(oesz * rown * c->Mmax);
    void* alt = malloc(oesz * rown * c->Mmax);

    const clock_t t0 = clock();
    run_ref_rows(&d, &base, ref);
    const double tref = (double)(clock() - t0) / CLOCKS_PER_SEC;

    tally_t* g1 = c->fmt == TC_KV_Q8_0 ? &T_G5a : c->fmt == TC_KV_F16 ? &T_G7a : &T_G1;
    const int special = c->qf || c->of || c->gated;
    for (int r = 0; r < c->Mmax; ++r) run_backend(&d, &base, &dbase, r, 1, 0, (uint8_t*)m1 + (size_t)r * rown * oesz);
    long d1 = 0, d2 = 0;
    for (int M = 1; M <= c->Mmax; ++M) {
        run_backend(&d, &base, &dbase, 0, M, 0, gm);
        const long a = count_diff(gm, ref, rown * M, oesz);
        const long b = count_diff(gm, m1, rown * M, oesz);
        g1->cases++; g1->elems += (long)(rown * M); g1->diff += a;
        if (special) { T_GG.cases++; T_GG.elems += (long)(rown * M); T_GG.diff += a; }
        T_G2.cases++; T_G2.elems += (long)(rown * M); T_G2.diff += b;
        d1 += a; d2 += b;
    }
    printf("case Hq=%d Hkv=%d D=%d kv=%s q=%s o=%s gate=%d order=%s L0=%d M=1..%d bs=%d S=%d reg=%s%s: vs_ref_diff=%ld m_inv_diff=%ld (ref cpu %.1fs)\n",
           c->Hq, c->Hkv, c->D, fmt_name(c->fmt), c->qf ? "f32" : "bf16", c->of ? "f32" : "bf16",
           c->gated, c->order ? "xor" : "lane/key", c->L0, c->Mmax, c->bs, c->S, reg_name[c->regime],
           c->bf16exact ? " bf16exact" : "", d1, d2, tref);
    fflush(stdout);
    if (d1 || d2) g_fail = 1;
    /* gm now holds the M = Mmax call */

    if (do_g3) {
        /* bs -1 = one page holding the whole context, head-major: the native
         * engine's contiguous [kv_head][max_seq][head_dim] cache */
        const int alts[][2] = {{c->bs, 0}, {c->bs, 2}, {c->bs, 3}, {1, 1}, {7, 1}, {32, 3}, {256, 0}, {-1, 2}};
        for (size_t k = 0; k < sizeof(alts) / sizeof(alts[0]); ++k) {
            layout_t l; dev_layout_t dl;
            layout_make(&l, &d, alts[k][0] < 0 ? d.Ltot : alts[k][0], alts[k][1]);
            dev_layout_make(&dl, &l);
            run_backend(&d, &l, &dl, 0, c->Mmax, 0, alt);
            const long x = count_diff(alt, gm, rown * c->Mmax, oesz);
            T_G3.cases++; T_G3.elems += (long)(rown * c->Mmax); T_G3.diff += x;
            if (x) { g_fail = 1; printf("  G3 layout bs=%d kind=%d diff=%ld\n", alts[k][0], alts[k][1], x); }
            dev_layout_free(&dl); layout_free(&l);
        }
    }
    if (do_g3) {
        /* G6: two sequences in one cache; row i uses sequence i % 2 */
        layout_t A, B;
        layout_make(&A, &d, c->bs, 1);
        layout_make(&B, &d, c->bs, 1);
        layout_t U = A;
        U.bytes = A.bytes + B.bytes;
        U.K = (uint8_t*)malloc(U.bytes); U.V = (uint8_t*)malloc(U.bytes);
        memcpy(U.K, A.K, A.bytes); memcpy(U.K + A.bytes, B.K, B.bytes);
        memcpy(U.V, A.V, A.bytes); memcpy(U.V + A.bytes, B.V, B.bytes);
        U.bt = (int32_t*)malloc(sizeof(int32_t) * 2 * A.npages);
        for (int b = 0; b < A.npages; ++b) {
            U.bt[b] = A.bt[b];
            U.bt[A.npages + b] = B.bt[b] + A.nphys;   /* same strides, pages after A's */
        }
        dev_layout_t du;
        du.K = buf_from(U.K, U.bytes); du.V = buf_from(U.V, U.bytes);
        du.bt = buf_from(U.bt, sizeof(int32_t) * 2 * A.npages);
        const int M = c->Mmax;
        int32_t rs[64], cl[64];
        for (int i = 0; i < M; ++i) { rs[i] = i % 2; cl[i] = c->L0 + i; }
        tc_buffer* Qb = buf_from(d.Q, rown * M * d.qesz);
        tc_buffer* Gb = d.Gate ? buf_from(d.Gate, rown * M * 4) : NULL;
        tc_buffer* Rb = buf_from(rs, sizeof(int32_t) * M);
        tc_buffer* Cb = buf_from(cl, sizeof(int32_t) * M);
        tc_attention_decode_desc x = desc_for(&d, &U, M, c->L0 + M - 1);
        backend_call(&x, Qb, du.K, du.V, du.bt, Rb, Cb, Gb, rown * M, oesz, alt);
        void* cref = malloc(oesz * rown * M);
        tc_status_t st = tc_attention_decode_splitk_ref_ex(&x, d.Q, U.K, U.V, U.bt, rs, cl, d.Gate, cref);
        if (st != TC_OK) { fprintf(stderr, "G6 ref: %s\n", tc_status_string(st)); exit(2); }
        const long x1 = count_diff(alt, gm, rown * M, oesz);
        const long x2 = count_diff(cref, gm, rown * M, oesz);
        T_G6.cases++; T_G6.elems += (long)(2 * rown * M); T_G6.diff += x1 + x2;
        if (x1 || x2) { g_fail = 1; printf("  G6 batched-seq diff backend=%ld ref=%ld\n", x1, x2); }
        free(cref);
        tc_buffer_free(g_ctx, Qb); tc_buffer_free(g_ctx, Rb); tc_buffer_free(g_ctx, Cb);
        if (Gb) tc_buffer_free(g_ctx, Gb);
        dev_layout_free(&du);
        free(U.K); free(U.V); free(U.bt);
        layout_free(&A); layout_free(&B);
    }
    if (do_g4) g4_check(&d, gm);

    if (c->fmt == TC_KV_Q8_0 || (c->fmt == TC_KV_F16 && c->bf16exact)) {
        /* G5b / G7b: the bf16 kernel on the same values (dequantized q8_0, or
         * an f16 cache whose values are bf16-representable) gives the same bits */
        data_t db = d;
        db.c.fmt = TC_KV_BF16;
        db.rowb = c->D * 2;
        const size_t nrows = (size_t)d.Ltot * c->Hkv;
        db.Klog = (uint8_t*)malloc(nrows * db.rowb);
        db.Vlog = (uint8_t*)malloc(nrows * db.rowb);
        long inexact = 0;
        for (size_t r = 0; r < nrows; ++r)
            for (int i = 0; i < c->D; ++i) {
                const float kf = (float)kv_val(d.Klog + r * d.rowb, i, c->fmt);
                const float vf = (float)kv_val(d.Vlog + r * d.rowb, i, c->fmt);
                uint16_t kb = tcgr_f32_to_bf16_rne(kf);
                uint16_t vb = tcgr_f32_to_bf16_rne(vf);
                inexact += (tcgr_bf16_to_f32(kb) != kf) + (tcgr_bf16_to_f32(vb) != vf);
                memcpy(db.Klog + r * db.rowb + 2 * i, &kb, 2);
                memcpy(db.Vlog + r * db.rowb + 2 * i, &vb, 2);
            }
        if (inexact) { g_fail = 1; printf("  G5b/G7b: %ld values not bf16-exact\n", inexact); }
        layout_t l; dev_layout_t dl;
        layout_make(&l, &db, c->bs, 0);
        dev_layout_make(&dl, &l);
        run_backend(&db, &l, &dl, 0, c->Mmax, 0, alt);
        const long x = count_diff(alt, gm, rown * c->Mmax, oesz);
        tally_t* t = c->fmt == TC_KV_Q8_0 ? &T_G5b : &T_G7b;
        t->cases++; t->elems += (long)(rown * c->Mmax); t->diff += x;
        if (x) { g_fail = 1; printf("  %s vs bf16 on the same values diff=%ld\n", c->fmt == TC_KV_Q8_0 ? "G5b" : "G7b", x); }
        dev_layout_free(&dl); layout_free(&l);
        free(db.Klog); free(db.Vlog);
    }

    if (do_nc) {
        /* NC1: flip the sign bit of K(token 0, head 0, elem 0) (q8_0: bit 7 of q[0]) -> must differ */
        layout_t l; dev_layout_t dl;
        layout_make(&l, &d, c->bs, 1);
        l.K[(size_t)l.bt[0] * l.sblk + (c->fmt == TC_KV_Q8_0 ? 2 : 1)] ^= 0x80;
        dev_layout_make(&dl, &l);
        run_backend(&d, &l, &dl, 0, c->Mmax, 0, alt);
        const long x = count_diff(alt, gm, rown * c->Mmax, oesz);
        T_NC1.cases++; T_NC1.elems += (long)(rown * c->Mmax); T_NC1.diff += x;
        if (x == 0) { g_fail = 1; printf("  NC1 did not fail\n"); }
        dev_layout_free(&dl); layout_free(&l);
        /* NC2: a different split size must change some bits */
        run_backend(&d, &base, &dbase, 0, c->Mmax, c->S == 256 ? 128 : 256, alt);
        const long y = count_diff(alt, gm, rown * c->Mmax, oesz);
        T_NC2.cases++; T_NC2.elems += (long)(rown * c->Mmax); T_NC2.diff += y;
        printf("  NC1 flipped-bit diff=%ld  NC2 other-split diff=%ld", x, y);
        if (y == 0) { g_fail = 1; printf("  NC2 did not fail"); }
        /* NC3: the other score order must change some bits (where it exists) */
        if (!c->qf && c->fmt != TC_KV_F16) {
            run_backend_ex(&d, &base, &dbase, 0, c->Mmax, 0, c->order ? 0 : 1, alt);
            const long z = count_diff(alt, gm, rown * c->Mmax, oesz);
            T_NC3.cases++; T_NC3.elems += (long)(rown * c->Mmax); T_NC3.diff += z;
            printf("  NC3 other-order diff=%ld of %zu", z, rown * c->Mmax);
            if (z == 0) { g_fail = 1; printf("  NC3 did not fail"); }
        }
        printf("\n");
    }

    free(ref); free(m1); free(gm); free(alt);
    dev_layout_free(&dbase); layout_free(&base); data_free(&d);
}

static void print_tally(FILE* f, const char* name, const tally_t* t, int want_diff_zero, int json_last) {
    const int pass = want_diff_zero ? (t->diff == 0) : (t->cases > 0);
    if (!f) { printf("%s cases=%ld elems=%ld diff=%ld %s\n", name, t->cases, t->elems, t->diff, pass ? "PASS" : "FAIL"); return; }
    fprintf(f, "  \"%s\": {\"cases\": %ld, \"elems\": %ld, \"diff\": %ld, \"pass\": %s}%s\n",
            name, t->cases, t->elems, t->diff, pass ? "true" : "false", json_last ? "" : ",");
}

/* Exercise the pure range check without dispatching a kernel or accessing a KV cache. */
static int check_page_extents(void) {
    tc_attention_decode_desc d = {0};
    d.head_dim = 128;
    d.kv_format = TC_KV_F16;
    d.num_rows = d.num_kv_heads = 1;
    d.max_ctx_len = d.block_size = 8;
    d.max_blocks_per_seq = 1;
    const int32_t length = 8;
    const int32_t page = 1;
    const size_t two_pages = 2u * 8u * 128u * sizeof(uint16_t);
    if (tc_attention_decode_check_pages(&d, &page, 1, NULL, &length, two_pages) != TC_OK ||
        tc_attention_decode_check_pages(&d, &page, 1, NULL, &length, two_pages - 1) != TC_ERR_INVALID_SHAPE ||
        tc_attention_decode_check_pages(&d, &page, 0, NULL, &length, two_pages) != TC_ERR_INVALID_SHAPE)
        return 1;
    d.kv_block_stride_bytes = UINT64_MAX;
    return tc_attention_decode_check_pages(&d, &page, 1, NULL, &length, two_pages) != TC_ERR_INVALID_SHAPE;
}

int main(void) {
    if (check_page_extents()) { fputs("KV page extent checks failed\n", stderr); return 1; }
    tc_status_t s = tc_init(&g_ctx);
    if (s != TC_OK && s != TC_ERR_ALREADY_INITIALIZED) {
        fprintf(stderr, "tc_init failed: %s\n", tc_status_string(s));
        return 1;
    }
    const char* lvl = getenv("TC_AD_GATE_LEVEL");
    const int full = lvl && strcmp(lvl, "full") == 0;
    const char* path = getenv("TC_AD_PATH");
    if (path && strcmp(path, "sync") == 0) g_path = 0;
    else if (path && strcmp(path, "encode") == 0) g_path = 1;
    printf("path=%s\n", g_path == 0 ? "sync" : g_path == 1 ? "encode" : "both (GE compares)");

    gate_g0();

    const int shapes[][2] = {{16, 2}, {24, 2}};
    const int Ls_full[] = {1, 7, 255, 256, 257, 4096, 65536};
    const int Ls_quick[] = {1, 7, 255, 256, 257, 1024};
    const int* Ls = full ? Ls_full : Ls_quick;
    const int nL = full ? 7 : 6;
    const int bss[] = {16, 32, 1, 7, 256};
    uint64_t seed = 1;
    for (int sh = 0; sh < 2; ++sh)
        for (int li = 0; li < nL; ++li) {
            case_t c = {shapes[sh][0], shapes[sh][1], 256, bss[(li + sh) % 5], 256, Ls[li], 8, REG_RAND, TC_KV_BF16, 0, 0, 0, 0, 0};
            const int big = Ls[li] > 4096;
            run_case(&c, seed++, /*g3*/ !big, /*g4*/ Ls[li] <= 4096, /*nc*/ Ls[li] == 257 || Ls[li] == 4096);
        }
    /* regimes, small splits, D=128 */
    {
        case_t cs[] = {
            {16, 2, 256, 16, 256, 1024, 8, REG_CANCEL, TC_KV_BF16, 0, 0, 0, 0, 0},
            {24, 2, 256, 16, 256, 4096, 8, REG_CANCEL, TC_KV_BF16, 0, 0, 0, 0, 0},
            {24, 2, 256, 16, 256, 300, 8, REG_PEAKED, TC_KV_BF16, 0, 0, 0, 0, 0},
            {16, 2, 256, 16, 64, 257, 8, REG_RAND, TC_KV_BF16, 0, 0, 0, 0, 0},
            {24, 2, 256, 5, 1, 40, 8, REG_RAND, TC_KV_BF16, 0, 0, 0, 0, 0},
            {8, 1, 128, 16, 256, 700, 8, REG_RAND, TC_KV_BF16, 0, 0, 0, 0, 0},
            {16, 2, 256, 16, 256, 520, 8, REG_DENORM, TC_KV_BF16, 0, 0, 0, 0, 0},
        };
        for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); ++i)
            run_case(&cs[i], seed++, 1, 1, cs[i].regime == REG_CANCEL);
    }
    /* q8_0 KV */
    {
        const int Lq_full[] = {1, 257, 4096, 65536};
        const int Lq_quick[] = {1, 257, 1024};
        const int* Lq = full ? Lq_full : Lq_quick;
        const int nq = full ? 4 : 3;
        for (int sh = 0; sh < 2; ++sh)
            for (int li = 0; li < nq; ++li) {
                case_t c = {shapes[sh][0], shapes[sh][1], 256, 16, 256, Lq[li], 8, REG_RAND, TC_KV_Q8_0, 0, 0, 0, 0, 0};
                run_case(&c, seed++, Lq[li] <= 4096, Lq[li] <= 4096, Lq[li] == 257);
            }
        case_t cc = {24, 2, 256, 32, 256, 2048, 8, REG_CANCEL, TC_KV_Q8_0, 0, 0, 0, 0, 0};
        run_case(&cc, seed++, 1, 1, 1);
    }
    /* f16 KV, f32 Q, f32 O, fused gate: the native qLLM engine's decode
     * attention (Qwen3.6-35B-A3B: 16 q / 2 kv heads x 256) */
    {
        const int Lf_full[] = {1, 7, 255, 256, 257, 1024, 4096, 65536};
        const int Lf_quick[] = {1, 7, 255, 256, 257, 1024};
        const int* Lf = full ? Lf_full : Lf_quick;
        const int nf = full ? 8 : 6;
        for (int li = 0; li < nf; ++li) {
            case_t c = {16, 2, 256, bss[li % 5], 256, Lf[li], 8, REG_RAND, TC_KV_F16, 1, 1, 1, 0, 0};
            run_case(&c, seed++, Lf[li] <= 4096, Lf[li] <= 4096, Lf[li] == 257 || Lf[li] == 4096);
        }
        case_t cs[] = {
            /* f16, bf16 Q/O, bf16-representable cache: == the bf16 kernel (G7b) */
            {16, 2, 256, 16, 256, 257, 8, REG_RAND, TC_KV_F16, 0, 0, 0, 0, 1},
            {24, 2, 256, 32, 256, 1024, 8, REG_RAND, TC_KV_F16, 0, 0, 0, 0, 1},
            /* f16 subnormals in K and V */
            {16, 2, 256, 16, 256, 520, 8, REG_DENORM, TC_KV_F16, 1, 1, 1, 0, 0},
            {16, 2, 256, 16, 256, 300, 8, REG_DENORM, TC_KV_F16, 0, 0, 0, 0, 0},
            {16, 2, 256, 16, 256, 1024, 8, REG_CANCEL, TC_KV_F16, 1, 1, 1, 0, 0},
            {16, 2, 256, 16, 256, 300, 8, REG_PEAKED, TC_KV_F16, 1, 1, 0, 0, 0},
            {8, 1, 128, 16, 256, 700, 8, REG_RAND, TC_KV_F16, 1, 1, 1, 0, 0},
            /* the other formats across the other KV types */
            {16, 2, 256, 16, 256, 700, 8, REG_RAND, TC_KV_BF16, 1, 0, 0, 0, 0},
            {24, 2, 256, 16, 256, 700, 8, REG_RAND, TC_KV_BF16, 0, 1, 1, 0, 0},
            {16, 2, 256, 16, 256, 700, 8, REG_RAND, TC_KV_Q8_0, 1, 1, 1, 0, 0},
            /* the legacy score order, still bitwise against its own reference */
            {16, 2, 256, 16, 256, 1024, 8, REG_RAND, TC_KV_BF16, 0, 0, 0, 1, 0},
            {24, 2, 256, 16, 256, 257, 8, REG_RAND, TC_KV_Q8_0, 0, 0, 0, 1, 0},
        };
        for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); ++i)
            run_case(&cs[i], seed++, 1, 1, cs[i].L0 == 257 || cs[i].order);
    }

    /* G4 bound: <= 1 bf16 ulp of the row's output scale in the rand and peaked
     * regimes; cancel and denorm are reported (they are built to expose
     * reduction order and flushing, not to meet a bound). */
    const char* ex = getenv("TC_AD_EXTRA_CTX");
    if (ex && atoi(ex) > 0) {
        case_t c1 = {24, 2, 256, 16, 256, atoi(ex), 8, REG_RAND, TC_KV_BF16, 0, 0, 0, 0, 0};
        run_case(&c1, seed++, 0, 0, 0);
        case_t c2 = {16, 2, 256, 32, 256, atoi(ex), 8, REG_RAND, TC_KV_Q8_0, 0, 0, 0, 0, 0};
        run_case(&c2, seed++, 0, 0, 0);
    }

    const int g4_pass = g4_max_ulp_scaled[REG_RAND] <= 1.0 && g4_max_ulp_scaled[REG_PEAKED] <= 1.0;
    print_tally(NULL, "G0_primitives", &T_G0, 1, 0);
    print_tally(NULL, "G1_bitwise_vs_cpu_bf16", &T_G1, 1, 0);
    print_tally(NULL, "G2_m_invariance", &T_G2, 1, 0);
    print_tally(NULL, "G3_paging_invariance", &T_G3, 1, 0);
    for (int r = 0; r < 4; ++r)
        printf("G4_tolerance_fp64[%s] elems=%ld max_abs=%.3e max_rel(|ref|>1e-3*rowmax)=%.3e max_err_bf16_ulps_of_row_scale=%.3f\n",
               reg_name[r], g4_elems[r], g4_max_abs[r], g4_max_rel[r], g4_max_ulp_scaled[r]);
    printf("G4 (rand, peaked <= 1 ulp) %s\n", g4_pass ? "PASS" : "FAIL");
    print_tally(NULL, "G5a_q8_0_bitwise_vs_cpu", &T_G5a, 1, 0);
    print_tally(NULL, "G5b_q8_0_eq_bf16_on_dequant", &T_G5b, 1, 0);
    print_tally(NULL, "G6_batched_sequences", &T_G6, 1, 0);
    print_tally(NULL, "G7a_f16_bitwise_vs_cpu", &T_G7a, 1, 0);
    print_tally(NULL, "G7b_f16_eq_bf16_on_same_values", &T_G7b, 1, 0);
    print_tally(NULL, "GE_encode_eq_sync", &T_GE, 1, 0);
    print_tally(NULL, "GG_gated_f32io_vs_cpu", &T_GG, 1, 0);
    printf("NC3_other_score_order cases=%ld diff=%ld (must be >0 in every case) %s\n", T_NC3.cases, T_NC3.diff, T_NC3.diff > 0 ? "FAILS-AS-REQUIRED" : "DID-NOT-FAIL");
    printf("NC1_flipped_bit cases=%ld diff=%ld (must be >0 in every case) %s\n", T_NC1.cases, T_NC1.diff, T_NC1.diff > 0 ? "FAILS-AS-REQUIRED" : "DID-NOT-FAIL");
    printf("NC2_other_split cases=%ld diff=%ld (must be >0 in every case) %s\n", T_NC2.cases, T_NC2.diff, T_NC2.diff > 0 ? "FAILS-AS-REQUIRED" : "DID-NOT-FAIL");
    if (T_G0.diff || T_G1.diff || T_G2.diff || T_G3.diff || T_G5a.diff || T_G5b.diff || T_G6.diff ||
        T_G7a.diff || T_G7b.diff || T_GE.diff || T_GG.diff || !g4_pass) g_fail = 1;
    if (T_G6.cases == 0 || T_NC1.cases == 0 || T_NC2.cases == 0 || T_NC3.cases == 0 ||
        T_G7a.cases == 0 || T_G7b.cases == 0) g_fail = 1;
    if (g_path == 2 && T_GE.cases == 0 && tc_last_backend() == TC_BACKEND_METAL_COMPUTE) g_fail = 1;

    const char* rp = getenv("TC_AD_RECEIPT");
    if (rp) {
        FILE* f = fopen(rp, "w");
        if (f) {
            fprintf(f, "{\n  \"op\": \"tc_attention_decode_splitk\",\n  \"level\": \"%s\",\n  \"backend\": \"%s\",\n",
                    full ? "full" : "quick", tc_backend_name(tc_last_backend()));
            fprintf(f, "  \"path\": \"%s\", \"score_order_default\": \"lane_per_key\",\n",
                    g_path == 0 ? "sync" : g_path == 1 ? "encode" : "both");
            fprintf(f, "  \"extra_ctx\": %d, \"rpt_env\": \"%s\", \"hpt_env\": \"%s\",\n",
                    ex ? atoi(ex) : 0, getenv("TC_AD_RPT") ? getenv("TC_AD_RPT") : "",
                    getenv("TC_AD_HPT") ? getenv("TC_AD_HPT") : "");
            print_tally(f, "G0_primitives", &T_G0, 1, 0);
            print_tally(f, "G1_bitwise_vs_cpu_bf16", &T_G1, 1, 0);
            print_tally(f, "G2_m_invariance", &T_G2, 1, 0);
            print_tally(f, "G3_paging_invariance", &T_G3, 1, 0);
            print_tally(f, "G5a_q8_0_bitwise_vs_cpu", &T_G5a, 1, 0);
            print_tally(f, "G5b_q8_0_eq_bf16_on_dequant", &T_G5b, 1, 0);
            print_tally(f, "G6_batched_sequences", &T_G6, 1, 0);
            print_tally(f, "G7a_f16_bitwise_vs_cpu", &T_G7a, 1, 0);
            print_tally(f, "G7b_f16_eq_bf16_on_same_values", &T_G7b, 1, 0);
            print_tally(f, "GE_encode_eq_sync", &T_GE, 1, 0);
            print_tally(f, "GG_gated_f32io_vs_cpu", &T_GG, 1, 0);
            print_tally(f, "NC3_other_score_order", &T_NC3, 0, 0);
            print_tally(f, "NC1_flipped_bit", &T_NC1, 0, 0);
            print_tally(f, "NC2_other_split", &T_NC2, 0, 0);
            fprintf(f, "  \"G4_tolerance_fp64\": {");
            for (int r = 0; r < 4; ++r)
                fprintf(f, "\"%s\": {\"elems\": %ld, \"max_abs\": %.6e, \"max_rel\": %.6e, \"max_bf16_ulps_row_scale\": %.4f}, ",
                        reg_name[r], g4_elems[r], g4_max_abs[r], g4_max_rel[r], g4_max_ulp_scaled[r]);
            fprintf(f, "\"pass\": %s},\n", g4_pass ? "true" : "false");
            fprintf(f, "  \"all_pass\": %s\n}\n", g_fail ? "false" : "true");
            fclose(f);
        }
    }
    printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
