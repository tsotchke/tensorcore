#ifndef TENSORCORE_GLC_KV_DECODE_H
#define TENSORCORE_GLC_KV_DECODE_H

/*
 * Bitwise M-invariant Split-K paged decode attention over heterogeneous
 * mixed-precision GLC-UNI1 KV pages (FP32, Q8_0, TQ4, TQ3, TQ2P5) with
 * asymmetric RoPE/non-RoPE key split, optional QK-norm, optional output gate,
 * and async in-VRAM GPU page compaction (zero CPU bounce).
 *
 * Binary layout of tc_glc_kv_page_desc_t matches qllm_glc_kv_page_desc_t
 * (semiclassical_qllm/glc_uni_qllm_bridge.h) field-for-field.
 */

#include <stddef.h>
#include <stdint.h>
#include "tensorcore/status.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum tc_glc_kv_fmt {
    TC_GLC_KV_FP32  = 0,
    TC_GLC_KV_Q8_0  = 1,
    TC_GLC_KV_TQ4   = 2,
    TC_GLC_KV_TQ3   = 3,
    TC_GLC_KV_TQ2P5 = 4
} tc_glc_kv_fmt_t;

typedef struct tc_glc_kv_page_desc {
    int32_t         physical_block_id;
    uint32_t        n_tokens;
    uint32_t        page_size;
    uint32_t        n_kv_heads;
    uint32_t        k_rope_dim;
    uint32_t        k_nope_dim;
    uint32_t        v_dim;
    tc_glc_kv_fmt_t fmt_k_rope;
    tc_glc_kv_fmt_t fmt_k_nope;
    tc_glc_kv_fmt_t fmt_v;
    uint32_t        age_steps;
    uint32_t        is_sink;
    double          attn_entropy;
    uint8_t*        k_rope_data;
    float*          k_rope_scales;
    uint8_t*        k_nope_data;
    float*          k_nope_scales;
    uint8_t*        v_data;
    float*          v_scales;
    size_t          bytes_allocated;
} tc_glc_kv_page_desc_t;

typedef struct tc_glc_kv_decode_desc {
    int32_t num_rows;           /* M >= 1 query rows */
    int32_t num_q_heads;        /* e.g. 24 */
    int32_t num_kv_heads;       /* e.g. 4; divides num_q_heads */
    int32_t k_rope_dim;         /* e.g. 64 */
    int32_t k_nope_dim;         /* e.g. 192 */
    int32_t v_dim;              /* e.g. 256 */
    int32_t page_size;          /* tokens per page >= 1 */
    int32_t max_blocks_per_seq; /* stride of block_table */
    int32_t split_tokens;       /* keys per split (0 -> default 256); never depends on M */
    int32_t max_ctx_len;        /* upper bound of ctx_lens[] */
    float   softmax_scale;      /* e.g. 1 / sqrt(k_rope_dim + k_nope_dim) */
    float   qk_norm_eps;        /* RMSNorm epsilon (0 -> 1e-6f) */
    int32_t apply_qk_norm;      /* 0 = off, 1 = apply RMSNorm to Q and K */
    int32_t reserved0;          /* must be 0 */
} tc_glc_kv_decode_desc_t;

/* Packed payload bytes for a single vector of length dim in format fmt. */
size_t tc_glc_kv_vec_payload_bytes(tc_glc_kv_fmt_t fmt, size_t dim);

/* Workspace bytes for split-K partials: M * Hq * num_splits * (v_dim + 2) * 4. */
size_t tc_glc_kv_decode_workspace_bytes(const tc_glc_kv_decode_desc_t* desc);

/*
 * Bitwise M-invariant Split-K paged decode attention over heterogeneous KV pages.
 *
 * When on_device != 0:
 *   - Requires a CUDA-enabled build (returns TC_ERR_UNSUPPORTED_FAMILY otherwise).
 *   - q_f32, pages (array of tc_glc_kv_page_desc_t with device payload/scale ptrs),
 *     block_table, row_seq (or NULL), ctx_lens, q_norm_weight (or NULL),
 *     k_norm_weight (or NULL), gate_f32 (or NULL), workspace (required), out_f32
 *     must all be device pointers accessible on cuda_stream (cudaStream_t or NULL).
 * When on_device == 0:
 *   - Executes the exact matching fixed-order CPU reference (workspace optional).
 */
tc_status_t tc_glc_kv_decode_splitk(
    const tc_glc_kv_decode_desc_t* desc,
    const float*                   q_f32,
    const tc_glc_kv_page_desc_t*   pages,
    const int32_t*                 block_table,
    const int32_t*                 row_seq,
    const int32_t*                 ctx_lens,
    const float*                   q_norm_weight,
    const float*                   k_norm_weight,
    const float*                   gate_f32,
    float*                         workspace,
    float*                         out_f32,
    void*                          cuda_stream,
    int                            on_device);

/*
 * Async in-VRAM page compaction (e.g. Q8_0 -> TQ4 -> TQ3 -> TQ2P5, zero CPU bounce).
 *
 * src_page and dst_page are host-side descriptors whose data/scale pointers
 * reside in device memory (when on_device != 0) or host memory (when on_device == 0).
 * dst_page must have pre-allocated buffers sized for (dst_fmt_k_rope, dst_fmt_k_nope,
 * dst_fmt_v) and src_page->page_size * src_page->n_kv_heads vectors.
 */
tc_status_t tc_glc_kv_compact_page(
    const tc_glc_kv_page_desc_t* src_page,
    tc_glc_kv_page_desc_t*       dst_page,
    tc_glc_kv_fmt_t              dst_fmt_k_rope,
    tc_glc_kv_fmt_t              dst_fmt_k_nope,
    tc_glc_kv_fmt_t              dst_fmt_v,
    void*                        cuda_stream,
    int                          on_device);

#ifdef __cplusplus
}
#endif

#endif /* TENSORCORE_GLC_KV_DECODE_H */
