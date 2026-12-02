/*
 * tensorcore - Portable CPU reference and dispatch for bitwise M-invariant
 * GLC-UNI1 mixed-precision paged Split-K decode attention and page compaction.
 *
 * Compiled with -fno-fast-math -ffp-contract=off (or /fp:strict on MSVC) so
 * every float operation matches the CUDA (--fmad=false --prec-div=true
 * --prec-sqrt=true) kernel in exact reduction order.
 */

#include "tensorcore/glc_kv_decode.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef TC_ENABLE_CUDA
/* Implemented in lib/cuda/glc_kv_decode.cu */
tc_status_t tc_glc_kv_decode_splitk_cuda(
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
    void*                          cuda_stream);

tc_status_t tc_glc_kv_compact_page_cuda(
    const tc_glc_kv_page_desc_t* src_page,
    tc_glc_kv_page_desc_t*       dst_page,
    tc_glc_kv_fmt_t              dst_fmt_k_rope,
    tc_glc_kv_fmt_t              dst_fmt_k_nope,
    tc_glc_kv_fmt_t              dst_fmt_v,
    void*                        cuda_stream);
#endif

static int glc_fmt_valid(tc_glc_kv_fmt_t fmt) {
    return fmt >= TC_GLC_KV_FP32 && fmt <= TC_GLC_KV_TQ2P5;
}

size_t tc_glc_kv_vec_payload_bytes(tc_glc_kv_fmt_t fmt, size_t dim) {
    switch (fmt) {
        case TC_GLC_KV_FP32:  return dim * sizeof(float);
        case TC_GLC_KV_Q8_0:  return dim;
        case TC_GLC_KV_TQ4:   return (dim + 1u) / 2u;
        case TC_GLC_KV_TQ3:   return (dim * 3u + 7u) / 8u;
        case TC_GLC_KV_TQ2P5: return (dim * 5u + 15u) / 16u;
        default:              return 0u;
    }
}

static int glc_validate_decode_desc(const tc_glc_kv_decode_desc_t* d, int32_t* out_split_tokens, int32_t* out_num_splits) {
    if (!d) return 0;
    if (d->reserved0 != 0) return 0;
    if (d->num_rows <= 0 || d->num_q_heads <= 0 || d->num_kv_heads <= 0) return 0;
    if ((d->num_q_heads % d->num_kv_heads) != 0) return 0;
    if (d->k_rope_dim < 0 || d->k_nope_dim < 0 || (d->k_rope_dim + d->k_nope_dim) <= 0) return 0;
    if (d->v_dim <= 0) return 0;
    if (d->page_size <= 0 || d->max_blocks_per_seq <= 0 || d->max_ctx_len <= 0) return 0;
    int32_t st = (d->split_tokens == 0) ? 256 : d->split_tokens;
    if (st <= 0) return 0;
    int32_t ns = (d->max_ctx_len + st - 1) / st;
    if (ns <= 0) return 0;
    if (out_split_tokens) *out_split_tokens = st;
    if (out_num_splits) *out_num_splits = ns;
    return 1;
}

size_t tc_glc_kv_decode_workspace_bytes(const tc_glc_kv_decode_desc_t* desc) {
    int32_t st = 0, ns = 0;
    if (!glc_validate_decode_desc(desc, &st, &ns)) return 0u;
    size_t per_split = (size_t)desc->v_dim + 2u;
    return (size_t)desc->num_rows * (size_t)desc->num_q_heads * (size_t)ns * per_split * sizeof(float);
}

static float glc_dequant_elem(tc_glc_kv_fmt_t fmt, const uint8_t* src, float scale, size_t idx) {
    if (fmt == TC_GLC_KV_FP32) {
        float val;
        memcpy(&val, src + idx * sizeof(float), sizeof(float));
        return val;
    }
    if (fmt == TC_GLC_KV_Q8_0) {
        return (float)(int8_t)src[idx] * scale;
    }
    if (fmt == TC_GLC_KV_TQ4) {
        uint8_t b = src[idx >> 1];
        uint8_t u = ((idx & 1u) == 0u) ? (b & 0x0fu) : (uint8_t)(b >> 4);
        return (float)((int)u - 7) * scale;
    }
    if (fmt == TC_GLC_KV_TQ3) {
        size_t bit_pos = idx * 3u;
        size_t byte_idx = bit_pos >> 3;
        uint32_t bit_off = (uint32_t)(bit_pos & 7u);
        uint32_t u = (uint32_t)(src[byte_idx] >> bit_off);
        if (bit_off > 5u) {
            u |= ((uint32_t)src[byte_idx + 1u] << (8u - bit_off));
        }
        u &= 0x7u;
        return (float)((int)u - 3) * scale;
    }
    /* TC_GLC_KV_TQ2P5: 2 elements per 5-bit code in [0..24] */
    size_t pair = idx >> 1;
    size_t bit_pos = pair * 5u;
    size_t byte_idx = bit_pos >> 3;
    uint32_t bit_off = (uint32_t)(bit_pos & 7u);
    uint32_t code = (uint32_t)(src[byte_idx] >> bit_off);
    if (bit_off > 3u) {
        code |= ((uint32_t)src[byte_idx + 1u] << (8u - bit_off));
    }
    code &= 0x1fu;
    int q = ((idx & 1u) == 0u) ? ((int)(code / 5u) - 2) : ((int)(code % 5u) - 2);
    return (float)q * scale;
}

static void glc_quantize_vec(
    tc_glc_kv_fmt_t fmt,
    const float*    src,
    size_t          dim,
    uint8_t*        dst,
    float*          scale_out) {
    if (fmt == TC_GLC_KV_FP32) {
        memcpy(dst, src, dim * sizeof(float));
        *scale_out = 1.0f;
        return;
    }
    float amax = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    const size_t nbytes = tc_glc_kv_vec_payload_bytes(fmt, dim);
    if (amax < 1e-12f) {
        *scale_out = 1.0f;
        memset(dst, 0, nbytes);
        return;
    }
    if (fmt == TC_GLC_KV_Q8_0) {
        const float scale = amax / 127.0f;
        const float inv = 127.0f / amax;
        *scale_out = scale;
        for (size_t i = 0; i < dim; ++i) {
            int q = (int)rintf(src[i] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            dst[i] = (uint8_t)(int8_t)q;
        }
    } else if (fmt == TC_GLC_KV_TQ4) {
        const float scale = amax / 7.0f;
        const float inv = 7.0f / amax;
        *scale_out = scale;
        memset(dst, 0, nbytes);
        for (size_t i = 0; i < dim; ++i) {
            int q = (int)rintf(src[i] * inv);
            if (q < -7) q = -7;
            if (q > 7) q = 7;
            uint8_t u = (uint8_t)(q + 7);
            if ((i & 1u) == 0u) dst[i >> 1] |= u;
            else dst[i >> 1] |= (uint8_t)(u << 4);
        }
    } else if (fmt == TC_GLC_KV_TQ3) {
        const float scale = amax / 3.0f;
        const float inv = 3.0f / amax;
        *scale_out = scale;
        memset(dst, 0, nbytes);
        for (size_t i = 0; i < dim; ++i) {
            int q = (int)rintf(src[i] * inv);
            if (q < -3) q = -3;
            if (q > 3) q = 3;
            uint32_t u = (uint32_t)(q + 3);
            size_t bit_pos = i * 3u;
            size_t byte_idx = bit_pos >> 3;
            uint32_t bit_off = (uint32_t)(bit_pos & 7u);
            dst[byte_idx] |= (uint8_t)((u << bit_off) & 0xffu);
            if (bit_off > 5u) {
                dst[byte_idx + 1u] |= (uint8_t)(u >> (8u - bit_off));
            }
        }
    } else {
        const float scale = amax / 2.0f;
        const float inv = 2.0f / amax;
        *scale_out = scale;
        memset(dst, 0, nbytes);
        for (size_t pair = 0; pair * 2u < dim; ++pair) {
            int q0 = (int)rintf(src[pair * 2u] * inv);
            if (q0 < -2) q0 = -2;
            if (q0 > 2) q0 = 2;
            int q1 = 0;
            if (pair * 2u + 1u < dim) {
                q1 = (int)rintf(src[pair * 2u + 1u] * inv);
                if (q1 < -2) q1 = -2;
                if (q1 > 2) q1 = 2;
            }
            uint32_t code = (uint32_t)((q0 + 2) * 5 + (q1 + 2));
            size_t bit_pos = pair * 5u;
            size_t byte_idx = bit_pos >> 3;
            uint32_t bit_off = (uint32_t)(bit_pos & 7u);
            dst[byte_idx] |= (uint8_t)((code << bit_off) & 0xffu);
            if (bit_off > 3u) {
                dst[byte_idx + 1u] |= (uint8_t)(code >> (8u - bit_off));
            }
        }
    }
}

static void glc_rmsnorm_inplace(float* vec, const float* weight, size_t dim, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        ss = ss + (vec[i] * vec[i]);
    }
    float inv_rms = 1.0f / sqrtf((ss / (float)dim) + eps);
    for (size_t i = 0; i < dim; ++i) {
        float w = weight ? weight[i] : 1.0f;
        vec[i] = (vec[i] * inv_rms) * w;
    }
}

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
    int                            on_device) {
    int32_t split_tokens = 0;
    int32_t num_splits = 0;
    if (!glc_validate_decode_desc(desc, &split_tokens, &num_splits)) {
        return TC_ERR_INVALID_ARG;
    }
    if (!q_f32 || !pages || !block_table || !ctx_lens || !out_f32) {
        return TC_ERR_INVALID_ARG;
    }

    if (on_device) {
#ifdef TC_ENABLE_CUDA
        if (!workspace) return TC_ERR_INVALID_ARG;
        return tc_glc_kv_decode_splitk_cuda(
            desc, q_f32, pages, block_table, row_seq, ctx_lens,
            q_norm_weight, k_norm_weight, gate_f32, workspace, out_f32, cuda_stream);
#else
        (void)cuda_stream;
        return TC_ERR_UNSUPPORTED_FAMILY;
#endif
    }
    (void)cuda_stream;

    const int32_t M = desc->num_rows;
    const int32_t Hq = desc->num_q_heads;
    const int32_t Hkv = desc->num_kv_heads;
    const int32_t gqa = Hq / Hkv;
    const size_t kr_dim = (size_t)desc->k_rope_dim;
    const size_t kn_dim = (size_t)desc->k_nope_dim;
    const size_t k_dim = kr_dim + kn_dim;
    const size_t v_dim = (size_t)desc->v_dim;
    const float eps = (desc->qk_norm_eps > 0.0f) ? desc->qk_norm_eps : 1e-6f;
    const size_t per_split = v_dim + 2u;

    int owned_ws = 0;
    float* ws = workspace;
    if (!ws) {
        size_t ws_bytes = tc_glc_kv_decode_workspace_bytes(desc);
        ws = (float*)malloc(ws_bytes);
        if (!ws) return TC_ERR_ALLOC;
        owned_ws = 1;
    }

    float* q_buf = (float*)malloc(k_dim * sizeof(float));
    float* k_buf = (float*)malloc(k_dim * sizeof(float));
    if (!q_buf || !k_buf) {
        free(q_buf);
        free(k_buf);
        if (owned_ws) free(ws);
        return TC_ERR_ALLOC;
    }

    /* Phase 1: Per-(row m, head h, split sp) fixed-order reduction */
    for (int32_t m = 0; m < M; ++m) {
        const int32_t seq = row_seq ? row_seq[m] : 0;
        const int32_t L = ctx_lens[m];
        if (L <= 0 || L > desc->max_ctx_len) {
            free(q_buf);
            free(k_buf);
            if (owned_ws) free(ws);
            return TC_ERR_INVALID_ARG;
        }
        const int32_t* bt = block_table + (size_t)seq * (size_t)desc->max_blocks_per_seq;

        for (int32_t h = 0; h < Hq; ++h) {
            const int32_t kvh = h / gqa;
            const float* q_src = q_f32 + ((size_t)m * (size_t)Hq + (size_t)h) * k_dim;
            memcpy(q_buf, q_src, k_dim * sizeof(float));
            if (desc->apply_qk_norm) {
                glc_rmsnorm_inplace(q_buf, q_norm_weight, k_dim, eps);
            }

            for (int32_t sp = 0; sp < num_splits; ++sp) {
                float* part = ws + (((size_t)m * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)sp) * per_split;
                const int32_t t_start = sp * split_tokens;
                int32_t t_end = t_start + split_tokens;
                if (t_end > L) t_end = L;

                if (t_start >= L) {
                    part[0] = -FLT_MAX;
                    part[1] = 0.0f;
                    for (size_t d = 0; d < v_dim; ++d) part[2u + d] = 0.0f;
                    continue;
                }

                /* Pass 1a: compute scores in strict key order, find m_loc */
                float m_loc = -FLT_MAX;
                for (int32_t pos = t_start; pos < t_end; ++pos) {
                    const int32_t lb = pos / desc->page_size;
                    const int32_t slot = pos % desc->page_size;
                    const tc_glc_kv_page_desc_t* p = &pages[bt[lb]];
                    const size_t vec_idx = (size_t)slot * (size_t)Hkv + (size_t)kvh;
                    const size_t kr_s = tc_glc_kv_vec_payload_bytes(p->fmt_k_rope, kr_dim);
                    const size_t kn_s = tc_glc_kv_vec_payload_bytes(p->fmt_k_nope, kn_dim);

                    for (size_t d = 0; d < kr_dim; ++d) {
                        k_buf[d] = glc_dequant_elem(p->fmt_k_rope, p->k_rope_data + vec_idx * kr_s, p->k_rope_scales[vec_idx], d);
                    }
                    for (size_t d = 0; d < kn_dim; ++d) {
                        k_buf[kr_dim + d] = glc_dequant_elem(p->fmt_k_nope, p->k_nope_data + vec_idx * kn_s, p->k_nope_scales[vec_idx], d);
                    }
                    if (desc->apply_qk_norm) {
                        glc_rmsnorm_inplace(k_buf, k_norm_weight, k_dim, eps);
                    }
                    float dot = 0.0f;
                    for (size_t d = 0; d < k_dim; ++d) {
                        dot = dot + (q_buf[d] * k_buf[d]);
                    }
                    float score = dot * desc->softmax_scale;
                    if (score > m_loc) m_loc = score;
                }

                /* Pass 1b: accumulate l_loc and a_loc[d] in strict key order */
                float l_loc = 0.0f;
                for (size_t d = 0; d < v_dim; ++d) part[2u + d] = 0.0f;

                for (int32_t pos = t_start; pos < t_end; ++pos) {
                    const int32_t lb = pos / desc->page_size;
                    const int32_t slot = pos % desc->page_size;
                    const tc_glc_kv_page_desc_t* p = &pages[bt[lb]];
                    const size_t vec_idx = (size_t)slot * (size_t)Hkv + (size_t)kvh;
                    const size_t kr_s = tc_glc_kv_vec_payload_bytes(p->fmt_k_rope, kr_dim);
                    const size_t kn_s = tc_glc_kv_vec_payload_bytes(p->fmt_k_nope, kn_dim);
                    const size_t v_s  = tc_glc_kv_vec_payload_bytes(p->fmt_v, v_dim);

                    for (size_t d = 0; d < kr_dim; ++d) {
                        k_buf[d] = glc_dequant_elem(p->fmt_k_rope, p->k_rope_data + vec_idx * kr_s, p->k_rope_scales[vec_idx], d);
                    }
                    for (size_t d = 0; d < kn_dim; ++d) {
                        k_buf[kr_dim + d] = glc_dequant_elem(p->fmt_k_nope, p->k_nope_data + vec_idx * kn_s, p->k_nope_scales[vec_idx], d);
                    }
                    if (desc->apply_qk_norm) {
                        glc_rmsnorm_inplace(k_buf, k_norm_weight, k_dim, eps);
                    }
                    float dot = 0.0f;
                    for (size_t d = 0; d < k_dim; ++d) {
                        dot = dot + (q_buf[d] * k_buf[d]);
                    }
                    float score = dot * desc->softmax_scale;
                    float w = expf(score - m_loc);
                    l_loc = l_loc + w;
                    for (size_t d = 0; d < v_dim; ++d) {
                        float vd = glc_dequant_elem(p->fmt_v, p->v_data + vec_idx * v_s, p->v_scales[vec_idx], d);
                        part[2u + d] = part[2u + d] + (w * vd);
                    }
                }
                part[0] = m_loc;
                part[1] = l_loc;
            }
        }
    }

    /* Phase 2: Fixed-order combine across splits sp = 0 .. num_splits - 1 */
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t h = 0; h < Hq; ++h) {
            const float* base = ws + ((size_t)m * (size_t)Hq + (size_t)h) * (size_t)num_splits * per_split;
            float mx = -FLT_MAX;
            for (int32_t sp = 0; sp < num_splits; ++sp) {
                const float* part = base + (size_t)sp * per_split;
                if (part[1] > 0.0f && part[0] > mx) mx = part[0];
            }
            float den = 0.0f;
            for (int32_t sp = 0; sp < num_splits; ++sp) {
                const float* part = base + (size_t)sp * per_split;
                if (part[1] > 0.0f) {
                    den = den + (expf(part[0] - mx) * part[1]);
                }
            }
            float* out_vec = out_f32 + ((size_t)m * (size_t)Hq + (size_t)h) * v_dim;
            const float* gate_vec = gate_f32 ? (gate_f32 + ((size_t)m * (size_t)Hq + (size_t)h) * v_dim) : NULL;
            for (size_t d = 0; d < v_dim; ++d) {
                float num = 0.0f;
                for (int32_t sp = 0; sp < num_splits; ++sp) {
                    const float* part = base + (size_t)sp * per_split;
                    if (part[1] > 0.0f) {
                        num = num + (expf(part[0] - mx) * part[2u + d]);
                    }
                }
                float y = (den > 0.0f) ? (num / den) : 0.0f;
                if (gate_vec) {
                    float g = 1.0f / (1.0f + expf(-gate_vec[d]));
                    y = y * g;
                }
                out_vec[d] = y;
            }
        }
    }

    free(q_buf);
    free(k_buf);
    if (owned_ws) free(ws);
    return TC_OK;
}

static void glc_compact_slice_cpu(
    tc_glc_kv_fmt_t src_fmt,
    const uint8_t*  src_data,
    const float*    src_scales,
    tc_glc_kv_fmt_t dst_fmt,
    uint8_t*        dst_data,
    float*          dst_scales,
    size_t          n_vecs,
    size_t          dim,
    float*          scratch) {
    if (dim == 0u || n_vecs == 0u) return;
    const size_t src_stride = tc_glc_kv_vec_payload_bytes(src_fmt, dim);
    const size_t dst_stride = tc_glc_kv_vec_payload_bytes(dst_fmt, dim);
    for (size_t v = 0; v < n_vecs; ++v) {
        const uint8_t* sptr = src_data + v * src_stride;
        float sscale = src_scales[v];
        for (size_t d = 0; d < dim; ++d) {
            scratch[d] = glc_dequant_elem(src_fmt, sptr, sscale, d);
        }
        glc_quantize_vec(dst_fmt, scratch, dim, dst_data + v * dst_stride, &dst_scales[v]);
    }
}

tc_status_t tc_glc_kv_compact_page(
    const tc_glc_kv_page_desc_t* src_page,
    tc_glc_kv_page_desc_t*       dst_page,
    tc_glc_kv_fmt_t              dst_fmt_k_rope,
    tc_glc_kv_fmt_t              dst_fmt_k_nope,
    tc_glc_kv_fmt_t              dst_fmt_v,
    void*                        cuda_stream,
    int                          on_device) {
    if (!src_page || !dst_page) return TC_ERR_INVALID_ARG;
    if (!glc_fmt_valid(src_page->fmt_k_rope) || !glc_fmt_valid(src_page->fmt_k_nope) || !glc_fmt_valid(src_page->fmt_v)) {
        return TC_ERR_INVALID_ARG;
    }
    if (!glc_fmt_valid(dst_fmt_k_rope) || !glc_fmt_valid(dst_fmt_k_nope) || !glc_fmt_valid(dst_fmt_v)) {
        return TC_ERR_INVALID_ARG;
    }
    if (src_page->page_size == 0u || src_page->n_kv_heads == 0u || src_page->n_tokens > src_page->page_size) {
        return TC_ERR_INVALID_ARG;
    }

    if (on_device) {
#ifdef TC_ENABLE_CUDA
        return tc_glc_kv_compact_page_cuda(
            src_page, dst_page, dst_fmt_k_rope, dst_fmt_k_nope, dst_fmt_v, cuda_stream);
#else
        (void)cuda_stream;
        return TC_ERR_UNSUPPORTED_FAMILY;
#endif
    }
    (void)cuda_stream;

    const size_t n_vecs = (size_t)src_page->n_tokens * (size_t)src_page->n_kv_heads;
    size_t max_dim = src_page->k_rope_dim;
    if (src_page->k_nope_dim > max_dim) max_dim = src_page->k_nope_dim;
    if (src_page->v_dim > max_dim) max_dim = src_page->v_dim;
    float* scratch = (float*)malloc((max_dim > 0u ? max_dim : 1u) * sizeof(float));
    if (!scratch) return TC_ERR_ALLOC;

    glc_compact_slice_cpu(src_page->fmt_k_rope, src_page->k_rope_data, src_page->k_rope_scales,
                          dst_fmt_k_rope, dst_page->k_rope_data, dst_page->k_rope_scales,
                          n_vecs, src_page->k_rope_dim, scratch);
    glc_compact_slice_cpu(src_page->fmt_k_nope, src_page->k_nope_data, src_page->k_nope_scales,
                          dst_fmt_k_nope, dst_page->k_nope_data, dst_page->k_nope_scales,
                          n_vecs, src_page->k_nope_dim, scratch);
    glc_compact_slice_cpu(src_page->fmt_v, src_page->v_data, src_page->v_scales,
                          dst_fmt_v, dst_page->v_data, dst_page->v_scales,
                          n_vecs, src_page->v_dim, scratch);

    dst_page->physical_block_id = src_page->physical_block_id;
    dst_page->n_tokens = src_page->n_tokens;
    dst_page->page_size = src_page->page_size;
    dst_page->n_kv_heads = src_page->n_kv_heads;
    dst_page->k_rope_dim = src_page->k_rope_dim;
    dst_page->k_nope_dim = src_page->k_nope_dim;
    dst_page->v_dim = src_page->v_dim;
    dst_page->fmt_k_rope = dst_fmt_k_rope;
    dst_page->fmt_k_nope = dst_fmt_k_nope;
    dst_page->fmt_v = dst_fmt_v;
    dst_page->age_steps = src_page->age_steps;
    dst_page->is_sink = src_page->is_sink;
    dst_page->attn_entropy = src_page->attn_entropy;

    free(scratch);
    return TC_OK;
}
