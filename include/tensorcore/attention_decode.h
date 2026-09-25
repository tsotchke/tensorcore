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
 *     sc_j  = fma_chain(q, k_j) * softmax_scale
 *             score order TC_ATTN_SCORE_LANE_PER_KEY (0, the default and the
 *             certified order): ONE thread per key walks the head dimension
 *             in element order, acc = +0; for i = 0..D-1:
 *             acc = fma(q[i], k_j[i], acc).  No cross-lane reduction.
 *             score order TC_ATTN_SCORE_XOR_BUTTERFLY (1, the first order,
 *             kept for comparison only): lane l (0..31) walks the 8-element
 *             vectors v = l, l+32, ... of head_dim, fma in element order,
 *             then an xor butterfly 16,8,4,2,1 over the 32 lane partials.
 *     m_s   = max_j sc_j   (lane-strided fmax from -inf, xor butterfly max)
 *     p_j   = tcgr_exp(sc_j - m_s)
 *     l_s   = butterfly_add( lane l: sum of p_j, j = l, l+32, ... in order )
 *     a_s,d = sum_j fma(p_j, v_j,d, .) in key order, from +0
 *   combine (split order):
 *     mx    = max_s m_s
 *     e_s   = tcgr_exp(m_s - mx)
 *     den   = fma(e_s, l_s, den),  num_d = fma(e_s, a_s,d, num_d)
 *     y_d   = num_d / den
 *     gated:   y_d = y_d * (1 / (1 + tcgr_exp(-gate_d)))   (optional, f32 gate)
 *     O_d   = bf16_rne(y_d) (o_format BF16: the only rounding to bf16)
 *             or y_d itself  (o_format F32)
 *
 * Q is bf16 (q_format BF16) or f32 (q_format F32, read as is). K/V elements
 * are bf16 (TC_KV_BF16), IEEE binary16 widened exactly (TC_KV_F16), or for
 * TC_KV_Q8_0 bf16_rne(f32(d) * q) of a GGML block_q8_0 {fp16 d; int8 q[32]}
 * along head_dim, then the same arithmetic: the q8_0 result equals the bf16
 * result on the dequantized cache, bit for bit, and an f16 cache whose values
 * are all bf16-representable gives the bf16 result bit for bit.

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
 * head_dim * 2 bytes (bf16, f16) or head_dim / 32 * 34 bytes (q8_0).
 * A contiguous per-head cache [kv_head][max_seq][head_dim] (the native qLLM
 * engine's) is block_size = max_seq, max_blocks_per_seq = 1, block_table =
 * {0}, kv_token_stride = row, kv_head_stride = max_seq * row.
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
    TC_KV_F16  = 2,   /* K/V rows are head_dim IEEE binary16 values      */
} tc_kv_format_t;

/* Q input / O output element format. */
typedef enum {
    TC_ATTN_IO_BF16 = 0,
    TC_ATTN_IO_F32  = 1,
} tc_attn_io_format_t;

/* Score (q.k) reduction order; part of the certified arithmetic. */
typedef enum {
    TC_ATTN_SCORE_LANE_PER_KEY   = 0,   /* certified (2026-09-25, 93fa0bcd)    */
    TC_ATTN_SCORE_XOR_BUTTERFLY  = 1,   /* first order; comparison only,
                                           bf16/q8_0 KV and bf16 Q only       */
} tc_attn_score_order_t;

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
    tc_attn_io_format_t   q_format;  /* 0 = bf16                             */
    tc_attn_io_format_t   o_format;  /* 0 = bf16                             */
    tc_attn_score_order_t score_order; /* 0 = lane per key (certified)      */
    int32_t reserved0;               /* must be 0                           */
} tc_attention_decode_desc;

/*
 * Q:           [M][num_q_heads][head_dim] in q_format
 * K_cache,
 * V_cache:     paged caches (see layout above), same format and strides
 * block_table: int32 [num_seqs][max_blocks_per_seq]
 * row_seq:     int32 [M] sequence index of each row, or NULL (all rows use
 *              block_table row 0: the speculative-verify case)
 * ctx_lens:    int32 [M], 1 <= ctx_lens[m] <= max_ctx_len (read on device, so
 *              a pre-encoded command buffer can advance positions)
 * O:           [M][num_q_heads][head_dim] in o_format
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

/*
 * Encoder-level entry point: encodes the same two dispatches (split, then
 * combine) into a caller-owned Metal command buffer, or into a caller-owned
 * compute command encoder, and returns without commit or wait.  The result is
 * bitwise identical to tc_attention_decode_splitk on the same inputs.
 *
 * Exactly one of mtl_command_buffer (id<MTLCommandBuffer>) and
 * mtl_compute_encoder (id<MTLComputeCommandEncoder>) is non-NULL; pass them
 * with (__bridge void*).  With a command buffer, the op opens one compute
 * encoder and ends it.  With an encoder, the op binds its own pipelines and
 * buffers on it and leaves it open; the encoder must use the default serial
 * dispatch type (split must finish before combine starts), and the caller
 * rebinds its own state afterwards.  Either must belong to ctx's MTLDevice.
 *
 * Buffers are tc_buffer handles; tc_buffer_wrap_mtl wraps a caller-owned
 * id<MTLBuffer> without a copy.  `workspace` is required here (engine-owned,
 * >= tc_attention_decode_splitk_workspace_bytes).  `gate` is NULL or f32
 * [M][num_q_heads][head_dim]: the output is multiplied by the fixed sigmoid
 * of the header comment (the Qwen3.5/3.6 attention output gate).
 *
 * Unlike the synchronous call, nothing here reads block_table, row_seq or
 * ctx_lens on the host (their contents may be written by earlier work in the
 * same command buffer).  The caller guarantees 1 <= ctx_lens[m] <=
 * max_ctx_len and that every page the rows touch lies inside K/V; that check
 * belongs at cache-append time.  TC_AD_ENCODE_CHECK=1 runs the synchronous
 * path's host page check anyway (debug only; reads the tables as they are at
 * encode time).
 *
 * Returns TC_ERR_UNSUPPORTED_FAMILY on builds without Metal.
 */
tc_status_t tc_attention_decode_splitk_encode(tc_context* ctx,
                                              void* mtl_command_buffer,
                                              void* mtl_compute_encoder,
                                              const tc_attention_decode_desc* desc,
                                              const tc_buffer* Q,
                                              const tc_buffer* K_cache,
                                              const tc_buffer* V_cache,
                                              const tc_buffer* block_table,
                                              const tc_buffer* row_seq,
                                              const tc_buffer* ctx_lens,
                                              const tc_buffer* gate,
                                              tc_buffer*       O,
                                              tc_buffer*       workspace);

/* Zero-copy wrap of a caller-owned id<MTLBuffer> (pass (__bridge void*)).
 * The wrapper retains the buffer; tc_buffer_free releases the wrapper and
 * that retain only.  The buffer must belong to ctx's device.
 * TC_ERR_UNSUPPORTED_FAMILY on builds without Metal. */
tc_status_t tc_buffer_wrap_mtl(tc_context* ctx, void* mtl_buffer, tc_buffer** out);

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

/* The same reference with every format of the descriptor: Q is uint16 bf16
 * or float per q_format, O likewise per o_format, gate NULL or f32. */
tc_status_t tc_attention_decode_splitk_ref_ex(const tc_attention_decode_desc* desc,
                                              const void*     Q,
                                              const void*     K_cache,
                                              const void*     V_cache,
                                              const int32_t*  block_table,
                                              const int32_t*  row_seq,
                                              const int32_t*  ctx_lens,
                                              const float*    gate,
                                              void*           O);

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
