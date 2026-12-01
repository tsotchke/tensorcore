/*
 * tensorcore - CPU reference for tc_attention_decode_splitk.
 *
 * This file is the arbiter of the bitwise gates. It performs, for every
 * output element, exactly the binary32 operation sequence of
 * kernels/metal/attention_decode_splitk.metal: the score order the
 * descriptor selects (one thread per key, or the legacy lane walk + xor
 * butterfly), the xor butterflies (16,8,4,2,1) of the split max and sum, and
 * the threadgroup tree used by the combine max. All arithmetic helpers come from the same header the Metal
 * kernel includes (kernels/metal/tc_georefine_common.h).
 *
 * MUST be compiled with -fno-fast-math -ffp-contract=off (CMakeLists.txt sets
 * this per source): a contracted a*b+c here would silently diverge from the
 * GPU. The bitwise gate against the Metal kernel detects it.
 */

#include "tensorcore/attention_decode.h"
#include "../../kernels/metal/tc_georefine_common.h"
#include "attention_decode_internal.h"

#include <stdlib.h>
#include <string.h>

#if defined(__FAST_MATH__)
#error "attention_decode_ref.c must be built without fast math"
#endif

void tc_georefine_primitive_ref(const float* a, const float* b,
                                const float* c, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        float* o = out + 8 * (size_t)i;
        o[0] = tcgr_exp(a[i]);
        o[1] = tcgr_div(a[i], b[i]);
        o[2] = tcgr_fma(a[i], b[i], c[i]);
        o[3] = tcgr_add(a[i], b[i]);
        o[4] = tcgr_mul(a[i], b[i]);
        o[5] = tcgr_sub(a[i], b[i]);
        o[6] = tcgr_fmax(a[i], b[i]);
        o[7] = tcgr_bf16_to_f32(tcgr_f32_to_bf16_rne(tcgr_mul(a[i], b[i])));
    }
}

TC_ATTN_DECODE_INTERNAL int tc_attn_decode_split_tokens(const tc_attention_decode_desc* d) {
    return d->split_tokens == 0 ? TC_ATTN_DECODE_MAX_SPLIT_TOKENS : d->split_tokens;
}

size_t tc_attention_decode_kv_row_bytes(const tc_attention_decode_desc* d) {
    if (!d || d->head_dim <= 0) return 0;
    if (d->kv_format == TC_KV_BF16 || d->kv_format == TC_KV_F16) return (size_t)d->head_dim * 2u;
    if (d->kv_format == TC_KV_Q8_0) {
        if (d->head_dim % 32 != 0) return 0;
        return (size_t)(d->head_dim / 32) * 34u;
    }
    return 0;
}

/* Shared descriptor validation (used by every backend). */
TC_ATTN_DECODE_INTERNAL tc_status_t tc_attention_decode_validate_desc(const tc_attention_decode_desc* d) {
    if (!d) return TC_ERR_INVALID_ARG;
    if (d->num_rows < 1 || d->num_q_heads < 1 || d->num_kv_heads < 1) return TC_ERR_INVALID_ARG;
    if (d->num_q_heads % d->num_kv_heads != 0) return TC_ERR_INVALID_ARG;
    if (d->num_q_heads / d->num_kv_heads > TC_ATTN_DECODE_MAX_GQA_GROUP) return TC_ERR_INVALID_SHAPE;
    if (d->head_dim != 128 && d->head_dim != 256) return TC_ERR_INVALID_SHAPE;
    if (d->block_size < 1 || d->max_blocks_per_seq < 1) return TC_ERR_INVALID_ARG;
    const int S = tc_attn_decode_split_tokens(d);
    if (S < 1 || S > TC_ATTN_DECODE_MAX_SPLIT_TOKENS) return TC_ERR_INVALID_ARG;
    if (d->max_ctx_len < 1) return TC_ERR_INVALID_ARG;
    if ((int64_t)d->max_ctx_len > (int64_t)d->max_blocks_per_seq * d->block_size) return TC_ERR_INVALID_ARG;
    if (d->kv_format != TC_KV_BF16 && d->kv_format != TC_KV_Q8_0 && d->kv_format != TC_KV_F16)
        return TC_ERR_UNSUPPORTED_DTYPE;
    if (d->q_format != TC_ATTN_IO_BF16 && d->q_format != TC_ATTN_IO_F32) return TC_ERR_UNSUPPORTED_DTYPE;
    if (d->o_format != TC_ATTN_IO_BF16 && d->o_format != TC_ATTN_IO_F32) return TC_ERR_UNSUPPORTED_DTYPE;
    if (d->score_order != TC_ATTN_SCORE_LANE_PER_KEY && d->score_order != TC_ATTN_SCORE_XOR_BUTTERFLY)
        return TC_ERR_INVALID_ARG;
    /* the legacy order exists for comparison with the first gates only */
    if (d->score_order == TC_ATTN_SCORE_XOR_BUTTERFLY &&
        (d->q_format != TC_ATTN_IO_BF16 || d->kv_format == TC_KV_F16))
        return TC_ERR_UNSUPPORTED_DTYPE;
    if (d->reserved0 != 0) return TC_ERR_INVALID_ARG;
    if (tc_attention_decode_kv_row_bytes(d) == 0) return TC_ERR_INVALID_ARG;
    /* Check dimensions before any backend forms byte counts. */
    const size_t head_rows_limit = SIZE_MAX / sizeof(float) / (size_t)d->head_dim;
    if ((size_t)d->num_rows > head_rows_limit / (size_t)d->num_q_heads) return TC_ERR_INVALID_SHAPE;
    const size_t splits = 1u + (size_t)(d->max_ctx_len - 1) / (size_t)S;
    const size_t ws_limit = SIZE_MAX / sizeof(float) / ((size_t)d->head_dim + 2u) / splits;
    if ((size_t)d->num_rows > ws_limit / (size_t)d->num_q_heads) return TC_ERR_INVALID_SHAPE;
    if (!(d->softmax_scale == d->softmax_scale)) return TC_ERR_INVALID_ARG;
    return TC_OK;
}

/* Resolved byte strides (dense default when zero). */
TC_ATTN_DECODE_INTERNAL void tc_attention_decode_strides(const tc_attention_decode_desc* d,
                                 uint64_t* blk, uint64_t* tok, uint64_t* head) {
    const uint64_t row = (uint64_t)tc_attention_decode_kv_row_bytes(d);
    *head = d->kv_head_stride_bytes ? d->kv_head_stride_bytes : row;
    *tok  = d->kv_token_stride_bytes ? d->kv_token_stride_bytes : row * (uint64_t)d->num_kv_heads;
    *blk  = d->kv_block_stride_bytes ? d->kv_block_stride_bytes
                                     : row * (uint64_t)d->num_kv_heads * (uint64_t)d->block_size;
}

tc_status_t tc_attention_decode_check_pages(const tc_attention_decode_desc* d,
                                           const int32_t* table, size_t entries,
                                           const int32_t* sequences, const int32_t* lengths,
                                           size_t kv_bytes) {
    if (!table || !lengths) return TC_ERR_INVALID_ARG;
    uint64_t block, token, head;
    tc_attention_decode_strides(d, &block, &token, &head);
    const uint64_t row = tc_attention_decode_kv_row_bytes(d);
    if (!d->kv_block_stride_bytes &&
        row * (uint64_t)d->num_kv_heads > UINT64_MAX / (uint64_t)d->block_size)
        return TC_ERR_INVALID_SHAPE;
    if (kv_bytes < row || !block || !token || !head) return TC_ERR_INVALID_SHAPE;
    uint64_t remaining = kv_bytes - row;
    const uint64_t last_token = (uint64_t)(d->block_size - 1);
    const uint64_t last_head = (uint64_t)(d->num_kv_heads - 1);
    if (last_token > remaining / token) return TC_ERR_INVALID_SHAPE;
    remaining -= last_token * token;
    if (last_head > remaining / head) return TC_ERR_INVALID_SHAPE;
    const uint64_t max_page = (remaining - last_head * head) / block;
    for (int m = 0; m < d->num_rows; ++m) {
        const int32_t length = lengths[m];
        const int32_t seq = sequences ? sequences[m] : 0;
        if (length < 1 || length > d->max_ctx_len || seq < 0) return TC_ERR_INVALID_ARG;
        const uint64_t first = (uint64_t)seq * (uint64_t)d->max_blocks_per_seq;
        const size_t blocks = 1u + (size_t)(length - 1) / (size_t)d->block_size;
        if (first > entries || blocks > entries - (size_t)first) return TC_ERR_INVALID_SHAPE;
        for (size_t b = 0; b < blocks; ++b) {
            const int32_t page = table[(size_t)first + b];
            if (page < 0) return TC_ERR_INVALID_ARG;
            if ((uint64_t)page > max_page) return TC_ERR_INVALID_SHAPE;
        }
    }
    return TC_OK;
}

size_t tc_attention_decode_splitk_workspace_bytes(const tc_attention_decode_desc* d) {
    if (tc_attention_decode_validate_desc(d) != TC_OK) return 0;
    const int S = tc_attn_decode_split_tokens(d);
    const size_t ns = 1u + (size_t)(d->max_ctx_len - 1) / (size_t)S;
    return (size_t)d->num_rows * (size_t)d->num_q_heads * ns * ((size_t)d->head_dim + 2u) * 4u;
}

/* Load element i of a K/V row as the f32 value the kernel uses. */
static inline float kv_elem(const uint8_t* row, int i, tc_kv_format_t fmt) {
    if (fmt == TC_KV_BF16) {
        tcgr_u16 b;
        memcpy(&b, row + 2 * (size_t)i, 2);
        return tcgr_bf16_to_f32(b);
    }
    if (fmt == TC_KV_F16) {
        tcgr_u16 h;
        memcpy(&h, row + 2 * (size_t)i, 2);
        return tcgr_half_bits_to_f32(h);
    }
    const uint8_t* blk = row + (size_t)(i >> 5) * 34u;
    tcgr_u16 dbits;
    memcpy(&dbits, blk, 2);
    const int q = (int)(int8_t)blk[2 + (i & 31)];
    return tcgr_q8_0_dequant(dbits, q);
}

tc_status_t tc_attention_decode_splitk_ref(const tc_attention_decode_desc* d,
                                           const uint16_t* Q,
                                           const void*     K_cache,
                                           const void*     V_cache,
                                           const int32_t*  block_table,
                                           const int32_t*  row_seq,
                                           const int32_t*  ctx_lens,
                                           uint16_t*       O) {
    return tc_attention_decode_splitk_ref_ex(d, Q, K_cache, V_cache, block_table, row_seq,
                                             ctx_lens, NULL, O);
}

tc_status_t tc_attention_decode_splitk_ref_ex(const tc_attention_decode_desc* d,
                                              const void*     Q,
                                              const void*     K_cache,
                                              const void*     V_cache,
                                              const int32_t*  block_table,
                                              const int32_t*  row_seq,
                                              const int32_t*  ctx_lens,
                                              const float*    gate,
                                              void*           O) {
    tc_status_t st = tc_attention_decode_validate_desc(d);
    if (st != TC_OK) return st;
    if (!Q || !K_cache || !V_cache || !block_table || !ctx_lens || !O) return TC_ERR_INVALID_ARG;

    const int M = d->num_rows, Hq = d->num_q_heads, Hkv = d->num_kv_heads;
    const int D = d->head_dim, G = Hq / Hkv, S = tc_attn_decode_split_tokens(d);
    const int NV = D / 8;                 /* 8-element vectors per row */
    const int NT = D;                     /* combine threads per (row, head) */
    uint64_t sblk, stok, shead;
    tc_attention_decode_strides(d, &sblk, &stok, &shead);
    const uint8_t* Kb = (const uint8_t*)K_cache;
    const uint8_t* Vb = (const uint8_t*)V_cache;

    for (int m = 0; m < M; ++m) {
        const int L = ctx_lens[m];
        if (L < 1 || L > d->max_ctx_len) return TC_ERR_INVALID_ARG;
    }

    const int ns_max = (1 + (d->max_ctx_len - 1) / S);
    float* pm  = (float*)malloc(sizeof(float) * (size_t)ns_max);
    float* pl  = (float*)malloc(sizeof(float) * (size_t)ns_max);
    float* pa  = (float*)malloc(sizeof(float) * (size_t)ns_max * (size_t)D);
    float* sc  = (float*)malloc(sizeof(float) * (size_t)S);
    const uint8_t** krow = (const uint8_t**)malloc(sizeof(void*) * (size_t)S);
    const uint8_t** vrow = (const uint8_t**)malloc(sizeof(void*) * (size_t)S);
    float* qf  = (float*)malloc(sizeof(float) * (size_t)D);
    if (!pm || !pl || !pa || !sc || !krow || !vrow || !qf) {
        free(pm); free(pl); free(pa); free(sc); free(krow); free(vrow); free(qf);
        return TC_ERR_ALLOC;
    }

    for (int m = 0; m < M; ++m) {
        const int L = ctx_lens[m];
        const int seq = row_seq ? row_seq[m] : 0;
        const int32_t* bt = block_table + (size_t)seq * (size_t)d->max_blocks_per_seq;
        const int ns = (1 + (L - 1) / S);
        for (int h = 0; h < Hq; ++h) {
            const int g = h / G;
            const size_t qo = ((size_t)m * Hq + h) * (size_t)D;
            if (d->q_format == TC_ATTN_IO_F32)
                memcpy(qf, (const float*)Q + qo, sizeof(float) * (size_t)D);
            else
                for (int i = 0; i < D; ++i) qf[i] = tcgr_bf16_to_f32(((const uint16_t*)Q)[qo + (size_t)i]);

            for (int s = 0; s < ns; ++s) {
                const int j0 = s * S;
                const int n = (L - j0) < S ? (L - j0) : S;
                for (int jj = 0; jj < n; ++jj) {
                    const int j = j0 + jj;
                    const uint64_t page = (uint64_t)(uint32_t)bt[j / d->block_size];
                    const uint64_t off = page * sblk + (uint64_t)(j % d->block_size) * stok
                                       + (uint64_t)g * shead;
                    krow[jj] = Kb + off;
                    vrow[jj] = Vb + off;
                }
                /* scores, certified order: one fma chain over i = 0..D-1 */
                if (d->score_order == TC_ATTN_SCORE_LANE_PER_KEY)
                for (int jj = 0; jj < n; ++jj) {
                    float acc = 0.0f;
                    for (int i = 0; i < D; ++i)
                        acc = tcgr_fma(qf[i], kv_elem(krow[jj], i, d->kv_format), acc);
                    sc[jj] = tcgr_mul(acc, d->softmax_scale);
                }
                /* scores, legacy order: lane walk + butterfly, then * scale */
                else
                for (int jj = 0; jj < n; ++jj) {
                    float lanes[32];
                    for (int l = 0; l < 32; ++l) {
                        float acc = 0.0f;
                        for (int v = l; v < NV; v += 32)
                            for (int e = 0; e < 8; ++e)
                                acc = tcgr_fma(qf[8 * v + e], kv_elem(krow[jj], 8 * v + e, d->kv_format), acc);
                        lanes[l] = acc;
                    }
                    sc[jj] = tcgr_mul(tcgr_ref_butterfly_add(lanes), d->softmax_scale);
                }
                /* split max: lane-strided fmax from -inf, butterfly max */
                float lanes[32];
                for (int l = 0; l < 32; ++l) {
                    float mx = tcgr_as_float(0xFF800000u);
                    for (int jj = l; jj < n; jj += 32) mx = tcgr_fmax(mx, sc[jj]);
                    lanes[l] = mx;
                }
                const float ms = tcgr_ref_butterfly_max(lanes);
                for (int jj = 0; jj < n; ++jj) sc[jj] = tcgr_exp(tcgr_sub(sc[jj], ms));
                /* split sum: lane-strided adds from +0, butterfly add */
                for (int l = 0; l < 32; ++l) {
                    float sum = 0.0f;
                    for (int jj = l; jj < n; jj += 32) sum = tcgr_add(sum, sc[jj]);
                    lanes[l] = sum;
                }
                pm[s] = ms;
                pl[s] = tcgr_ref_butterfly_add(lanes);
                /* P.V in key order */
                float* a = pa + (size_t)s * (size_t)D;
                for (int dd = 0; dd < D; ++dd) {
                    float acc = 0.0f;
                    for (int jj = 0; jj < n; ++jj)
                        acc = tcgr_fma(sc[jj], kv_elem(vrow[jj], dd, d->kv_format), acc);
                    a[dd] = acc;
                }
            }

            /* combine max: thread-strided fmax (NT threads) -> per-simdgroup
             * butterfly max -> sequential over simdgroups. */
            float mx = tcgr_as_float(0xFF800000u);
            for (int sg = 0; sg < NT / 32; ++sg) {
                float lanes[32];
                for (int l = 0; l < 32; ++l) {
                    const int t = sg * 32 + l;
                    float v = tcgr_as_float(0xFF800000u);
                    for (int s = t; s < ns; s += NT) v = tcgr_fmax(v, pm[s]);
                    lanes[l] = v;
                }
                mx = tcgr_fmax(mx, tcgr_ref_butterfly_max(lanes));
            }
            float den = 0.0f;
            const size_t ob = ((size_t)m * Hq + h) * (size_t)D;
            for (int dd = 0; dd < D; ++dd) {
                float num = 0.0f;
                den = 0.0f;
                for (int s = 0; s < ns; ++s) {
                    const float e = tcgr_exp(tcgr_sub(pm[s], mx));
                    den = tcgr_fma(e, pl[s], den);
                    num = tcgr_fma(e, pa[(size_t)s * (size_t)D + dd], num);
                }
                float y = tcgr_div(num, den);
                if (gate) y = tcgr_mul(y, tcgr_sigmoid(gate[ob + (size_t)dd]));
                if (d->o_format == TC_ATTN_IO_F32) ((float*)O)[ob + (size_t)dd] = y;
                else ((uint16_t*)O)[ob + (size_t)dd] = tcgr_f32_to_bf16_rne(y);
            }
        }
    }
    free(pm); free(pl); free(pa); free(sc); free(krow); free(vrow); free(qf);
    return TC_OK;
}
