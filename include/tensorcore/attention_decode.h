#ifndef TENSORCORE_ATTENTION_DECODE_H
#define TENSORCORE_ATTENTION_DECODE_H

/*
 * Paged split-K decode attention with a bitwise, M-invariant contract.
 *
 * First op of the GeoRefine/MoThRA fixed-order kernel family. For each query
 * row m (1..M, e.g. the k+1 rows of a speculative verify pass) and query head
 * h (GQA group g = h / (num_q_heads / num_kv_heads)):
 *
 *   L      = ctx_lens[m]            keys 0..L-1 of sequence row_seq[m]
 *   splits = ceil(L / split_tokens) fixed-size key splits, split s covers
 *                                   keys [s*S, min(s*S+S, L))
 *   per split s:
 *     sc_j  = butterfly_add( lane partials ) * softmax_scale
 *             lane l (0..31) walks the 8-element vectors v = l, l+32, ... of
 *             head_dim in order, acc = fma(q[8v+e], k_j[8v+e], acc), e = 0..7
 *     m_s   = max_j sc_j
 *     p_j   = tcgr_exp(sc_j - m_s)
 *     l_s   = butterfly_add( lane l: sum of p_j, j = l, l+32, ... in order )
 *     a_s,d = sum_j fma(p_j, v_j,d, .) in key order, from +0
 *   combine (split order):
 *     mx    = max_s m_s
 *     e_s   = tcgr_exp(m_s - mx)
 *     den   = fma(e_s, l_s, den),  num_d = fma(e_s, a_s,d, num_d)
 *     O_d   = bf16_rne(num_d / den)            (the only rounding to bf16)
 *
 * Inputs are bf16 (Q, and K/V for TC_KV_BF16). For TC_KV_Q8_0 each K/V element
 * is bf16_rne(f32(d) * q) of a GGML block_q8_0 {fp16 d; int8 q[32]} along
 * head_dim, then the same arithmetic: the q8_0 result equals the bf16 result
 * on the dequantized cache, bit for bit.
 *
 * Invariances (all gated in tests/test_attention_decode_splitk.c):
 *   - the operation sequence of an output element depends only on
 *     (head_dim, split_tokens, L, the key values): never on M, on the other
 *     rows of the call, on the page layout, or on the GPU grid;
 *   - split_tokens is a deployment constant (default 256), never chosen from
 *     M or occupancy;
 *   - the Metal kernel and tc_attention_decode_splitk_ref are bitwise equal.
 *
 * Paged KV: key j of sequence s lives in physical page
 * block_table[s * max_blocks_per_seq + j / block_size] at slot j % block_size.
 * Byte address of (page, slot, kv head) = page * kv_block_stride_bytes +
 * slot * kv_token_stride_bytes + kv_head * kv_head_stride_bytes. Zero strides
 * select the dense default [page][slot][kv_head][row], where a row is
 * head_dim * 2 bytes (bf16) or head_dim / 32 * 34 bytes (q8_0).
 */

#include <stddef.h>
#include <stdint.h>
#include "tensorcore/status.h"
#include "tensorcore/device.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TC_KV_BF16 = 0,   /* K/V rows are head_dim bf16 values               */
    TC_KV_Q8_0 = 1,   /* K/V rows are head_dim/32 GGML block_q8_0 (34 B) */
} tc_kv_format_t;

#define TC_ATTN_DECODE_MAX_SPLIT_TOKENS 256
#define TC_ATTN_DECODE_MAX_GQA_GROUP    16

typedef struct {
    int32_t num_rows;            /* M >= 1 query rows in this call          */
    int32_t num_q_heads;         /* e.g. 16 (35B-A3B) or 24 (Flash-Next)    */
    int32_t num_kv_heads;        /* divides num_q_heads; group <= 16        */
    int32_t head_dim;            /* 128 or 256                              */
    int32_t block_size;          /* tokens per KV page, >= 1                */
    int32_t max_blocks_per_seq;  /* row stride of block_table               */
    int32_t split_tokens;        /* keys per split, 1..256; 0 selects 256   */
    int32_t max_ctx_len;         /* host upper bound of ctx_lens[] (grid)   */
    tc_kv_format_t kv_format;
    float   softmax_scale;       /* 1/sqrt(head_dim) = 0.0625 for 256       */
    uint64_t kv_block_stride_bytes;  /* 0 = dense default                   */
    uint64_t kv_token_stride_bytes;  /* 0 = dense default                   */
    uint64_t kv_head_stride_bytes;   /* 0 = dense default                   */
} tc_attention_decode_desc;

/*
 * Q:           [M][num_q_heads][head_dim] bf16
 * K_cache,
 * V_cache:     paged caches (see layout above), same format and strides
 * block_table: int32 [num_seqs][max_blocks_per_seq]
 * row_seq:     int32 [M] sequence index of each row, or NULL (all rows use
 *              block_table row 0: the speculative-verify case)
 * ctx_lens:    int32 [M], 1 <= ctx_lens[m] <= max_ctx_len (read on device, so
 *              a pre-encoded command buffer can advance positions)
 * O:           [M][num_q_heads][head_dim] bf16
 * workspace:   >= tc_attention_decode_splitk_workspace_bytes(desc) bytes, or
 *              NULL to allocate per call
 */
tc_status_t tc_attention_decode_splitk(tc_context* ctx,
                                       const tc_attention_decode_desc* desc,
                                       const tc_buffer* Q,
                                       const tc_buffer* K_cache,
                                       const tc_buffer* V_cache,
                                       const tc_buffer* block_table,
                                       const tc_buffer* row_seq,
                                       const tc_buffer* ctx_lens,
                                       tc_buffer*       O,
                                       tc_buffer*       workspace);

/* Workspace bytes for the split partials: M * Hq * ceil(max_ctx_len/S) *
 * (head_dim + 2) * 4. Returns 0 for an invalid descriptor. */
size_t tc_attention_decode_splitk_workspace_bytes(const tc_attention_decode_desc* desc);

/* Bytes of one K or V row (one token, one kv head) in the descriptor's format. */
size_t tc_attention_decode_kv_row_bytes(const tc_attention_decode_desc* desc);

/* CPU reference, host pointers, identical operation sequence to the Metal
 * kernel (built with -fno-fast-math -ffp-contract=off). Available in every
 * build; it is the arbiter of the bitwise gates and the CPU backend. */
tc_status_t tc_attention_decode_splitk_ref(const tc_attention_decode_desc* desc,
                                           const uint16_t* Q,
                                           const void*     K_cache,
                                           const void*     V_cache,
                                           const int32_t*  block_table,
                                           const int32_t*  row_seq,
                                           const int32_t*  ctx_lens,
                                           uint16_t*       O);

/* Arithmetic conformance probe for the GeoRefine helper set
 * (kernels/metal/tc_georefine_common.h). For i < n, with a=a[i], b=b[i], c=c[i]:
 *   out[8i+0] = exp(a)      out[8i+1] = a / b     out[8i+2] = fma(a, b, c)
 *   out[8i+3] = a + b       out[8i+4] = a * b     out[8i+5] = a - b
 *   out[8i+6] = fmax(a, b)  out[8i+7] = f32(bf16_rne(a * b))
 * tc_georefine_primitive_probe runs them on the context's backend (the GPU
 * on Metal builds); tc_georefine_primitive_ref runs the CPU reference. A
 * backend conforms iff the two agree bitwise, denormals included. */
tc_status_t tc_georefine_primitive_probe(tc_context* ctx,
                                         const float* a, const float* b,
                                         const float* c, float* out, int n);
void tc_georefine_primitive_ref(const float* a, const float* b,
                                const float* c, float* out, int n);

#ifdef __cplusplus
}
#endif
#endif /* TENSORCORE_ATTENTION_DECODE_H */
