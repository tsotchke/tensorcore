/*
 * tensorcore - CUDA sm_86/sm_90/sm_120 bitwise M-invariant Split-K paged
 * decode attention over heterogeneous GLC-UNI1 KV pages (FP32, Q8_0, TQ4,
 * TQ3, TQ2P5) + async GPU in-VRAM page-compaction kernel (zero CPU bounce).
 *
 * Compiled with --fmad=false --prec-div=true --prec-sqrt=true so every
 * binary32 operation matches lib/ops/glc_kv_decode_cpu.c in exact order.
 */

#include "tensorcore/glc_kv_decode.h"

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#define TC_GLC_MAX_SPLIT_TOKENS 256
#define TC_GLC_MAX_DIM          512

__device__ __forceinline__ size_t dev_glc_vec_payload_bytes(tc_glc_kv_fmt_t fmt, size_t dim) {
    switch (fmt) {
        case TC_GLC_KV_FP32:  return dim * sizeof(float);
        case TC_GLC_KV_Q8_0:  return dim;
        case TC_GLC_KV_TQ4:   return (dim + 1u) / 2u;
        case TC_GLC_KV_TQ3:   return (dim * 3u + 7u) / 8u;
        case TC_GLC_KV_TQ2P5: return (dim * 5u + 15u) / 16u;
        default:              return 0u;
    }
}

__device__ __forceinline__ float dev_glc_dequant_elem(
    tc_glc_kv_fmt_t fmt, const uint8_t* src, float scale, size_t idx) {
    if (fmt == TC_GLC_KV_FP32) {
        const uint8_t* p = src + idx * 4u;
        uint32_t bits = (uint32_t)p[0]
                      | ((uint32_t)p[1] << 8)
                      | ((uint32_t)p[2] << 16)
                      | ((uint32_t)p[3] << 24);
        return __uint_as_float(bits);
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

/*
 * Phase 1: Split-K partial kernel.
 * Grid:  (num_splits, num_q_heads, num_rows)
 * Block: 256 threads (1 thread per key in Pass 1a, 1 thread per v_dim in Pass 1b).
 * Zero atomics; strict element and key ordering for bitwise M-invariance.
 */
__global__ void glc_kv_decode_split_kernel(
    tc_glc_kv_decode_desc_t      desc,
    int32_t                      split_tokens,
    int32_t                      num_splits,
    const float* __restrict__    q_f32,
    const tc_glc_kv_page_desc_t* pages,
    const int32_t* __restrict__  block_table,
    const int32_t* __restrict__  row_seq,
    const int32_t* __restrict__  ctx_lens,
    const float* __restrict__    q_norm_weight,
    const float* __restrict__    k_norm_weight,
    float* __restrict__          workspace) {
    const int32_t sp = (int32_t)blockIdx.x;
    const int32_t h  = (int32_t)blockIdx.y;
    const int32_t m  = (int32_t)blockIdx.z;
    const int32_t tid = (int32_t)threadIdx.x;

    const int32_t Hq  = desc.num_q_heads;
    const int32_t Hkv = desc.num_kv_heads;
    const int32_t gqa = Hq / Hkv;
    const int32_t kvh = h / gqa;
    const size_t kr_dim = (size_t)desc.k_rope_dim;
    const size_t kn_dim = (size_t)desc.k_nope_dim;
    const size_t k_dim  = kr_dim + kn_dim;
    const size_t v_dim  = (size_t)desc.v_dim;
    const size_t per_split = v_dim + 2u;

    float* part = workspace + (((size_t)m * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)sp) * per_split;

    const int32_t L = ctx_lens[m];
    const int32_t t_start = sp * split_tokens;
    if (t_start >= L) {
        if (tid == 0) {
            part[0] = -FLT_MAX;
            part[1] = 0.0f;
        }
        for (size_t d = (size_t)tid; d < v_dim; d += (size_t)blockDim.x) {
            part[2u + d] = 0.0f;
        }
        return;
    }

    int32_t t_end = t_start + split_tokens;
    if (t_end > L) t_end = L;
    const int32_t count = t_end - t_start;
    const int32_t seq = row_seq ? row_seq[m] : 0;
    const int32_t* bt = block_table + (size_t)seq * (size_t)desc.max_blocks_per_seq;
    const float eps = (desc.qk_norm_eps > 0.0f) ? desc.qk_norm_eps : 1e-6f;

    __shared__ float s_q[TC_GLC_MAX_DIM];
    __shared__ float s_scores[TC_GLC_MAX_SPLIT_TOKENS];
    __shared__ float s_weights[TC_GLC_MAX_SPLIT_TOKENS];
    __shared__ float s_q_inv_rms;

    /* Load Q into shared memory */
    const float* q_src = q_f32 + ((size_t)m * (size_t)Hq + (size_t)h) * k_dim;
    for (size_t d = (size_t)tid; d < k_dim; d += (size_t)blockDim.x) {
        s_q[d] = q_src[d];
    }
    __syncthreads();

    if (desc.apply_qk_norm) {
        if (tid == 0) {
            float ss = 0.0f;
            for (size_t d = 0; d < k_dim; ++d) {
                ss = ss + (s_q[d] * s_q[d]);
            }
            s_q_inv_rms = 1.0f / sqrtf((ss / (float)k_dim) + eps);
        }
        __syncthreads();
        float inv_rms = s_q_inv_rms;
        for (size_t d = (size_t)tid; d < k_dim; d += (size_t)blockDim.x) {
            float w = q_norm_weight ? q_norm_weight[d] : 1.0f;
            s_q[d] = (s_q[d] * inv_rms) * w;
        }
        __syncthreads();
    }

    /* Pass 1a: 1 thread per key in [t_start, t_end), strict d = 0..k_dim-1 order */
    for (int32_t idx = tid; idx < count; idx += (int32_t)blockDim.x) {
        const int32_t pos = t_start + idx;
        const int32_t lb = pos / desc.page_size;
        const int32_t slot = pos % desc.page_size;
        const tc_glc_kv_page_desc_t p = pages[bt[lb]];
        const size_t vec_idx = (size_t)slot * (size_t)Hkv + (size_t)kvh;
        const size_t kr_s = dev_glc_vec_payload_bytes(p.fmt_k_rope, kr_dim);
        const size_t kn_s = dev_glc_vec_payload_bytes(p.fmt_k_nope, kn_dim);
        const uint8_t* kr_ptr = p.k_rope_data + vec_idx * kr_s;
        const uint8_t* kn_ptr = p.k_nope_data + vec_idx * kn_s;
        const float kr_scale = (kr_dim > 0u) ? p.k_rope_scales[vec_idx] : 1.0f;
        const float kn_scale = (kn_dim > 0u) ? p.k_nope_scales[vec_idx] : 1.0f;

        float k_inv_rms = 1.0f;
        if (desc.apply_qk_norm) {
            float ss = 0.0f;
            for (size_t d = 0; d < kr_dim; ++d) {
                float kd = dev_glc_dequant_elem(p.fmt_k_rope, kr_ptr, kr_scale, d);
                ss = ss + (kd * kd);
            }
            for (size_t d = 0; d < kn_dim; ++d) {
                float kd = dev_glc_dequant_elem(p.fmt_k_nope, kn_ptr, kn_scale, d);
                ss = ss + (kd * kd);
            }
            k_inv_rms = 1.0f / sqrtf((ss / (float)k_dim) + eps);
        }

        float dot = 0.0f;
        for (size_t d = 0; d < kr_dim; ++d) {
            float kd = dev_glc_dequant_elem(p.fmt_k_rope, kr_ptr, kr_scale, d);
            if (desc.apply_qk_norm) {
                float kw = k_norm_weight ? k_norm_weight[d] : 1.0f;
                kd = (kd * k_inv_rms) * kw;
            }
            dot = dot + (s_q[d] * kd);
        }
        for (size_t d = 0; d < kn_dim; ++d) {
            float kd = dev_glc_dequant_elem(p.fmt_k_nope, kn_ptr, kn_scale, d);
            if (desc.apply_qk_norm) {
                float kw = k_norm_weight ? k_norm_weight[kr_dim + d] : 1.0f;
                kd = (kd * k_inv_rms) * kw;
            }
            dot = dot + (s_q[kr_dim + d] * kd);
        }
        s_scores[idx] = dot * desc.softmax_scale;
    }
    __syncthreads();

    /* Exact sequential m_loc and l_loc in strict key order */
    if (tid == 0) {
        float m_loc = -FLT_MAX;
        for (int32_t idx = 0; idx < count; ++idx) {
            if (s_scores[idx] > m_loc) m_loc = s_scores[idx];
        }
        float l_loc = 0.0f;
        for (int32_t idx = 0; idx < count; ++idx) {
            float w = expf(s_scores[idx] - m_loc);
            s_weights[idx] = w;
            l_loc = l_loc + w;
        }
        part[0] = m_loc;
        part[1] = l_loc;
    }
    __syncthreads();

    /* Pass 1b: 1 thread per v_dim, strict key order idx = 0..count-1 */
    for (size_t d = (size_t)tid; d < v_dim; d += (size_t)blockDim.x) {
        float acc = 0.0f;
        for (int32_t idx = 0; idx < count; ++idx) {
            const int32_t pos = t_start + idx;
            const int32_t lb = pos / desc.page_size;
            const int32_t slot = pos % desc.page_size;
            const tc_glc_kv_page_desc_t p = pages[bt[lb]];
            const size_t vec_idx = (size_t)slot * (size_t)Hkv + (size_t)kvh;
            const size_t v_s = dev_glc_vec_payload_bytes(p.fmt_v, v_dim);
            float vd = dev_glc_dequant_elem(p.fmt_v, p.v_data + vec_idx * v_s, p.v_scales[vec_idx], d);
            acc = acc + (s_weights[idx] * vd);
        }
        part[2u + d] = acc;
    }
}

/*
 * Phase 2: Fixed-order combine kernel across splits sp = 0 .. num_splits - 1.
 * Grid:  (num_q_heads, num_rows)
 * Block: 256 threads (1 thread per v_dim).
 */
__global__ void glc_kv_decode_combine_kernel(
    tc_glc_kv_decode_desc_t   desc,
    int32_t                   num_splits,
    const float* __restrict__ workspace,
    const float* __restrict__ gate_f32,
    float* __restrict__       out_f32) {
    const int32_t h   = (int32_t)blockIdx.x;
    const int32_t m   = (int32_t)blockIdx.y;
    const int32_t tid = (int32_t)threadIdx.x;

    const int32_t Hq = desc.num_q_heads;
    const size_t v_dim = (size_t)desc.v_dim;
    const size_t per_split = v_dim + 2u;
    const float* base = workspace + ((size_t)m * (size_t)Hq + (size_t)h) * (size_t)num_splits * per_split;

    __shared__ float s_mx;
    __shared__ float s_den;

    if (tid == 0) {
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
        s_mx = mx;
        s_den = den;
    }
    __syncthreads();

    const float mx  = s_mx;
    const float den = s_den;
    float* out_vec = out_f32 + ((size_t)m * (size_t)Hq + (size_t)h) * v_dim;
    const float* gate_vec = gate_f32 ? (gate_f32 + ((size_t)m * (size_t)Hq + (size_t)h) * v_dim) : NULL;

    for (size_t d = (size_t)tid; d < v_dim; d += (size_t)blockDim.x) {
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

/*
 * Async in-VRAM page-compaction kernel (Q8_0 -> TQ4 -> TQ3/TQ2P5, zero CPU bounce).
 * 1 block per (token slot, kv_head) vector.
 */
__global__ void glc_kv_compact_slice_kernel(
    tc_glc_kv_fmt_t           src_fmt,
    const uint8_t* __restrict__ src_data,
    const float* __restrict__ src_scales,
    tc_glc_kv_fmt_t           dst_fmt,
    uint8_t* __restrict__     dst_data,
    float* __restrict__       dst_scales,
    size_t                    n_vecs,
    size_t                    dim) {
    const size_t v = (size_t)blockIdx.x;
    if (v >= n_vecs || dim == 0u || dim > TC_GLC_MAX_DIM) return;
    const size_t tid = (size_t)threadIdx.x;

    __shared__ float s_vec[TC_GLC_MAX_DIM];

    const size_t src_stride = dev_glc_vec_payload_bytes(src_fmt, dim);
    const size_t dst_stride = dev_glc_vec_payload_bytes(dst_fmt, dim);
    const uint8_t* sptr = src_data + v * src_stride;
    const float sscale = src_scales[v];

    for (size_t d = tid; d < dim; d += (size_t)blockDim.x) {
        s_vec[d] = dev_glc_dequant_elem(src_fmt, sptr, sscale, d);
    }
    __syncthreads();

    if (tid != 0u) return;

    uint8_t* dptr = dst_data + v * dst_stride;
    if (dst_fmt == TC_GLC_KV_FP32) {
        for (size_t d = 0; d < dim; ++d) {
            uint32_t bits = __float_as_uint(s_vec[d]);
            dptr[d * 4u + 0u] = (uint8_t)(bits & 0xffu);
            dptr[d * 4u + 1u] = (uint8_t)((bits >> 8) & 0xffu);
            dptr[d * 4u + 2u] = (uint8_t)((bits >> 16) & 0xffu);
            dptr[d * 4u + 3u] = (uint8_t)((bits >> 24) & 0xffu);
        }
        dst_scales[v] = 1.0f;
        return;
    }

    float amax = 0.0f;
    for (size_t d = 0; d < dim; ++d) {
        float a = fabsf(s_vec[d]);
        if (a > amax) amax = a;
    }
    if (amax < 1e-12f) {
        dst_scales[v] = 1.0f;
        for (size_t b = 0; b < dst_stride; ++b) dptr[b] = 0u;
        return;
    }

    if (dst_fmt == TC_GLC_KV_Q8_0) {
        const float scale = amax / 127.0f;
        const float inv = 127.0f / amax;
        dst_scales[v] = scale;
        for (size_t d = 0; d < dim; ++d) {
            int q = (int)rintf(s_vec[d] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            dptr[d] = (uint8_t)(int8_t)q;
        }
    } else if (dst_fmt == TC_GLC_KV_TQ4) {
        const float scale = amax / 7.0f;
        const float inv = 7.0f / amax;
        dst_scales[v] = scale;
        for (size_t b = 0; b < dst_stride; ++b) dptr[b] = 0u;
        for (size_t d = 0; d < dim; ++d) {
            int q = (int)rintf(s_vec[d] * inv);
            if (q < -7) q = -7;
            if (q > 7) q = 7;
            uint8_t u = (uint8_t)(q + 7);
            if ((d & 1u) == 0u) dptr[d >> 1] |= u;
            else dptr[d >> 1] |= (uint8_t)(u << 4);
        }
    } else if (dst_fmt == TC_GLC_KV_TQ3) {
        const float scale = amax / 3.0f;
        const float inv = 3.0f / amax;
        dst_scales[v] = scale;
        for (size_t b = 0; b < dst_stride; ++b) dptr[b] = 0u;
        for (size_t d = 0; d < dim; ++d) {
            int q = (int)rintf(s_vec[d] * inv);
            if (q < -3) q = -3;
            if (q > 3) q = 3;
            uint32_t u = (uint32_t)(q + 3);
            size_t bit_pos = d * 3u;
            size_t byte_idx = bit_pos >> 3;
            uint32_t bit_off = (uint32_t)(bit_pos & 7u);
            dptr[byte_idx] |= (uint8_t)((u << bit_off) & 0xffu);
            if (bit_off > 5u) {
                dptr[byte_idx + 1u] |= (uint8_t)(u >> (8u - bit_off));
            }
        }
    } else {
        const float scale = amax / 2.0f;
        const float inv = 2.0f / amax;
        dst_scales[v] = scale;
        for (size_t b = 0; b < dst_stride; ++b) dptr[b] = 0u;
        for (size_t pair = 0; pair * 2u < dim; ++pair) {
            int q0 = (int)rintf(s_vec[pair * 2u] * inv);
            if (q0 < -2) q0 = -2;
            if (q0 > 2) q0 = 2;
            int q1 = 0;
            if (pair * 2u + 1u < dim) {
                q1 = (int)rintf(s_vec[pair * 2u + 1u] * inv);
                if (q1 < -2) q1 = -2;
                if (q1 > 2) q1 = 2;
            }
            uint32_t code = (uint32_t)((q0 + 2) * 5 + (q1 + 2));
            size_t bit_pos = pair * 5u;
            size_t byte_idx = bit_pos >> 3;
            uint32_t bit_off = (uint32_t)(bit_pos & 7u);
            dptr[byte_idx] |= (uint8_t)((code << bit_off) & 0xffu);
            if (bit_off > 3u) {
                dptr[byte_idx + 1u] |= (uint8_t)(code >> (8u - bit_off));
            }
        }
    }
}

extern "C" tc_status_t tc_glc_kv_decode_splitk_cuda(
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
    void*                          cuda_stream) {
    if (!desc || !q_f32 || !pages || !block_table || !ctx_lens || !workspace || !out_f32) {
        return TC_ERR_INVALID_ARG;
    }
    const int32_t split_tokens = (desc->split_tokens == 0) ? 256 : desc->split_tokens;
    if (split_tokens <= 0 || split_tokens > TC_GLC_MAX_SPLIT_TOKENS) {
        return TC_ERR_INVALID_ARG;
    }
    if ((desc->k_rope_dim + desc->k_nope_dim) > TC_GLC_MAX_DIM || desc->v_dim > TC_GLC_MAX_DIM) {
        return TC_ERR_INVALID_ARG;
    }
    const int32_t num_splits = (desc->max_ctx_len + split_tokens - 1) / split_tokens;
    cudaStream_t stream = (cudaStream_t)cuda_stream;

    dim3 grid_split((unsigned int)num_splits, (unsigned int)desc->num_q_heads, (unsigned int)desc->num_rows);
    dim3 block_split(256u);
    glc_kv_decode_split_kernel<<<grid_split, block_split, 0, stream>>>(
        *desc, split_tokens, num_splits,
        q_f32, pages, block_table, row_seq, ctx_lens,
        q_norm_weight, k_norm_weight, workspace);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return TC_ERR_DISPATCH;

    dim3 grid_combine((unsigned int)desc->num_q_heads, (unsigned int)desc->num_rows);
    dim3 block_combine(256u);
    glc_kv_decode_combine_kernel<<<grid_combine, block_combine, 0, stream>>>(
        *desc, num_splits, workspace, gate_f32, out_f32);

    err = cudaGetLastError();
    return (err == cudaSuccess) ? TC_OK : TC_ERR_DISPATCH;
}

extern "C" tc_status_t tc_glc_kv_compact_page_cuda(
    const tc_glc_kv_page_desc_t* src_page,
    tc_glc_kv_page_desc_t*       dst_page,
    tc_glc_kv_fmt_t              dst_fmt_k_rope,
    tc_glc_kv_fmt_t              dst_fmt_k_nope,
    tc_glc_kv_fmt_t              dst_fmt_v,
    void*                        cuda_stream) {
    if (!src_page || !dst_page) return TC_ERR_INVALID_ARG;
    const size_t n_vecs = (size_t)src_page->n_tokens * (size_t)src_page->n_kv_heads;
    cudaStream_t stream = (cudaStream_t)cuda_stream;

    if (n_vecs > 0u) {
        if (src_page->k_rope_dim > 0u) {
            if (src_page->k_rope_dim > TC_GLC_MAX_DIM) return TC_ERR_INVALID_ARG;
            glc_kv_compact_slice_kernel<<<(unsigned int)n_vecs, 64u, 0, stream>>>(
                src_page->fmt_k_rope, src_page->k_rope_data, src_page->k_rope_scales,
                dst_fmt_k_rope, dst_page->k_rope_data, dst_page->k_rope_scales,
                n_vecs, src_page->k_rope_dim);
        }
        if (src_page->k_nope_dim > 0u) {
            if (src_page->k_nope_dim > TC_GLC_MAX_DIM) return TC_ERR_INVALID_ARG;
            glc_kv_compact_slice_kernel<<<(unsigned int)n_vecs, 64u, 0, stream>>>(
                src_page->fmt_k_nope, src_page->k_nope_data, src_page->k_nope_scales,
                dst_fmt_k_nope, dst_page->k_nope_data, dst_page->k_nope_scales,
                n_vecs, src_page->k_nope_dim);
        }
        if (src_page->v_dim > 0u) {
            if (src_page->v_dim > TC_GLC_MAX_DIM) return TC_ERR_INVALID_ARG;
            glc_kv_compact_slice_kernel<<<(unsigned int)n_vecs, 64u, 0, stream>>>(
                src_page->fmt_v, src_page->v_data, src_page->v_scales,
                dst_fmt_v, dst_page->v_data, dst_page->v_scales,
                n_vecs, src_page->v_dim);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return TC_ERR_DISPATCH;
    }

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
    return TC_OK;
}
