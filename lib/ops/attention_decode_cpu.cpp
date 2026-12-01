/*
 * tensorcore - portable CPU backend for tc_attention_decode_splitk: the
 * bitwise reference itself (lib/ops/attention_decode_ref.c) over mapped
 * buffers.
 */

#include "tensorcore/tensorcore.h"
#include "tensorcore/attention_decode.h"
#include "../core/internal.h"
#include "attention_decode_internal.h"

extern "C" tc_status_t tc_attention_decode_splitk(tc_context* ctx,
                                                  const tc_attention_decode_desc* d,
                                                  const tc_buffer* Q,
                                                  const tc_buffer* K_cache,
                                                  const tc_buffer* V_cache,
                                                  const tc_buffer* block_table,
                                                  const tc_buffer* row_seq,
                                                  const tc_buffer* ctx_lens,
                                                  tc_buffer*       O,
                                                  tc_buffer*       workspace) {
    (void)workspace;
    if (!ctx) return TC_ERR_INVALID_ARG;
    tc_status_t st = tc_attention_decode_validate_desc(d);
    if (st != TC_OK) return st;
    if (!Q || !K_cache || !V_cache || !block_table || !ctx_lens || !O) return TC_ERR_INVALID_ARG;
    const size_t el = (size_t)d->num_rows * d->num_q_heads * d->head_dim;
    if ((st = tc_buffer_validate(ctx, Q, el * (d->q_format == TC_ATTN_IO_F32 ? 4u : 2u))) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, O, el * (d->o_format == TC_ATTN_IO_F32 ? 4u : 2u))) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, ctx_lens, (size_t)d->num_rows * 4u)) != TC_OK) return st;
    if (row_seq && (st = tc_buffer_validate(ctx, row_seq, (size_t)d->num_rows * 4u)) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, block_table, (size_t)d->max_blocks_per_seq * sizeof(int32_t))) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, K_cache, 1)) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, V_cache, 1)) != TC_OK) return st;
    void *q = nullptr, *k = nullptr, *v = nullptr, *bt = nullptr, *rs = nullptr, *cl = nullptr, *o = nullptr;
    if (tc_buffer_map(const_cast<tc_buffer*>(Q), &q) != TC_OK ||
        tc_buffer_map(const_cast<tc_buffer*>(K_cache), &k) != TC_OK ||
        tc_buffer_map(const_cast<tc_buffer*>(V_cache), &v) != TC_OK ||
        tc_buffer_map(const_cast<tc_buffer*>(block_table), &bt) != TC_OK ||
        tc_buffer_map(const_cast<tc_buffer*>(ctx_lens), &cl) != TC_OK ||
        tc_buffer_map(O, &o) != TC_OK)
        return TC_ERR_INVALID_ARG;
    if (row_seq && tc_buffer_map(const_cast<tc_buffer*>(row_seq), &rs) != TC_OK)
        return TC_ERR_INVALID_ARG;
    const size_t k_bytes = tc_buffer_size(K_cache), v_bytes = tc_buffer_size(V_cache);
    st = tc_attention_decode_check_pages(d, (const int32_t*)bt, tc_buffer_size(block_table) / sizeof(int32_t),
                                         (const int32_t*)rs, (const int32_t*)cl,
                                         k_bytes < v_bytes ? k_bytes : v_bytes);
    if (st != TC_OK) return st;
    st = tc_attention_decode_splitk_ref(d, (const uint16_t*)q, k, v, (const int32_t*)bt,
                                        (const int32_t*)rs, (const int32_t*)cl, (uint16_t*)o);
    return tc_record_dispatch("tc_attention_decode_splitk", TC_BACKEND_PORTABLE_CPU, st);
}

/* No command buffers on the portable backend. */
extern "C" tc_status_t tc_attention_decode_splitk_encode(tc_context*, void*, void*,
                                                         const tc_attention_decode_desc*,
                                                         const tc_buffer*, const tc_buffer*,
                                                         const tc_buffer*, const tc_buffer*,
                                                         const tc_buffer*, const tc_buffer*,
                                                         const tc_buffer*, tc_buffer*, tc_buffer*) {
    return TC_ERR_UNSUPPORTED_FAMILY;
}

extern "C" tc_status_t tc_buffer_wrap_mtl(tc_context*, void*, tc_buffer** out) {
    if (out) *out = nullptr;
    return TC_ERR_UNSUPPORTED_FAMILY;
}

extern "C" tc_status_t tc_georefine_primitive_probe(tc_context* ctx,
                                                    const float* a, const float* b,
                                                    const float* c, float* out, int n) {
    if (!ctx || !a || !b || !c || !out || n <= 0) return TC_ERR_INVALID_ARG;
    tc_georefine_primitive_ref(a, b, c, out, n);
    return tc_record_dispatch("tc_georefine_primitive_probe", TC_BACKEND_PORTABLE_CPU, TC_OK);
}
