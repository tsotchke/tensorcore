/*
 * tensorcore — fused FlashAttention-2 forward, head_dim = 64, Apple Silicon.
 *
 * v0.2 Apple7/8+ high-occupancy layout (15.4 KB <= 16 KB TG memory -> 2 TG/core):
 *   - Br = Bc = 32, WM = 4, WN = 1 -> 4 simdgroups = 128 threads
 *   - Each simdgroup owns 8 query rows end-to-end (TN_S = 4, TN_O = 8):
 *     only 8 O_acc fragments/sg -> zero register spilling.
 *   - Overlaps simdgroup_async_copy of V into aliased sKV with fused SIMD
 *     online softmax (simd_max/simd_sum + exp2) and in-register diag(alpha) rescale.
 */

#include "metal_simdgroup_event.h"
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

constant constexpr uint FA_BR      = 32;
constant constexpr uint FA_BC      = 32;
constant constexpr uint FA_D       = 64;
constant constexpr uint FA_WM      = 4;
constant constexpr uint FA_WN      = 1;
constant constexpr uint FA_THREADS = FA_WM * FA_WN * 32;   /* 128 */

constant constexpr uint FA_TN_S    = FA_BC / FA_WN / 8;    /* 4 */
constant constexpr uint FA_TN_O    = FA_D  / FA_WN / 8;    /* 8 */

constant bool g_causal     [[function_constant(0)]];
constant bool g_return_lse [[function_constant(1)]];
constant bool g_use_window [[function_constant(2)]];
constant bool g_use_alibi  [[function_constant(3)]];

inline void coop_load_d64_h4(threadgroup half* dst,
                             device const half* src,
                             uint row0,
                             uint row_limit,
                             uint tid)
{
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
    device const half4* src4 = reinterpret_cast<device const half4*>(src);
    for (uint idx = tid; idx < 32 * 16; idx += FA_THREADS) {
        const uint r  = idx >> 4;
        const uint c4 = idx & 15;
        const uint gr = row0 + r;
        dst4[idx] = (gr < row_limit) ? src4[gr * 16 + c4] : half4(0.0h);
    }
}

kernel void tc_flash_attention_f16_d64(
    device const half*  Q         [[buffer(0)]],
    device const half*  K         [[buffer(1)]],
    device const half*  V         [[buffer(2)]],
    device       half*  O         [[buffer(3)]],
    device       float* LSE       [[buffer(4), function_constant(g_return_lse)]],
    constant uint& batch          [[buffer(5)]],
    constant uint& heads          [[buffer(6)]],
    constant uint& kv_heads       [[buffer(7)]],
    constant uint& seq_q          [[buffer(8)]],
    constant uint& seq_kv         [[buffer(9)]],
    constant float& softmax_scale [[buffer(10)]],
    constant uint& window_size    [[buffer(11), function_constant(g_use_window)]],
    constant float* alibi_slopes  [[buffer(12), function_constant(g_use_alibi)]],
    uint3 group_id                [[threadgroup_position_in_grid]],
    uint  sgid                    [[simdgroup_index_in_threadgroup]],
    uint  slid                    [[thread_index_in_simdgroup]])
{
    constexpr uint D = FA_D;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

    const uint q_block_idx = group_id.x;
    const uint head_idx    = group_id.y;
    const uint batch_idx   = group_id.z;
    const uint kv_head_idx = (kv_heads > 0 && kv_heads != heads)
                             ? (head_idx * kv_heads / heads) : head_idx;

    const uint row0 = q_block_idx * FA_BR;
    if (row0 >= seq_q) return;

    const uint q_base   = ((batch_idx * heads    + head_idx)    * seq_q)  * D;
    const uint k_base   = ((batch_idx * kv_heads + kv_head_idx) * seq_kv) * D;
    const uint v_base   = ((batch_idx * kv_heads + kv_head_idx) * seq_kv) * D;
    const uint o_base   = ((batch_idx * heads    + head_idx)    * seq_q)  * D;
    const uint lse_base = ((batch_idx * heads    + head_idx)    * seq_q);

    const uint tid     = sgid * 32 + slid;
    const uint sg_row0 = sgid * 8;

    const float scale_log2 = softmax_scale * LOG2E;
    const float alibi_log2 = g_use_alibi ? (alibi_slopes[head_idx] * LOG2E) : 0.0f;

    threadgroup half  sQ[FA_BR * D];
    threadgroup half  sKV[FA_BC * D];
    threadgroup float sS[FA_BR * FA_BC];
    threadgroup half  sP[FA_BR * FA_BC];
    threadgroup float m_row[FA_BR];
    threadgroup float l_row[FA_BR];
    threadgroup float alpha_row[FA_BR];
    threadgroup float sg_scratch[FA_WM * FA_WN * 64];

    coop_load_d64_h4(sQ, Q + q_base, row0, seq_q, tid);
    if (tid < FA_BR) {
        m_row[tid] = -INFINITY;
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> O_acc[FA_TN_O];
    for (uint j = 0; j < FA_TN_O; ++j) {
        O_acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup float* my_scratch = sg_scratch + sgid * 64;

    const uint Tc = (seq_kv + FA_BC - 1) / FA_BC;
    uint first_block = 0;
    if (g_use_window && row0 > window_size) {
        first_block = (row0 - window_size) / FA_BC;
    }

    for (uint jblk = first_block; jblk < Tc; ++jblk) {
        const uint kv_col0 = jblk * FA_BC;
        if (g_causal && (kv_col0 > row0 + FA_BR - 1)) break;

        const bool full_kv = (kv_col0 + FA_BC <= seq_kv);
        if (full_kv) {
            if (sgid == 0) {
                tc::simdgroup_event ev_k;
                ev_k.async_copy<half>(sKV, D, ushort2(D, FA_BC),
                                      K + k_base + kv_col0 * D, D, ushort2(D, FA_BC));
                tc::simdgroup_event::wait(1, &ev_k);
            }
        } else {
            coop_load_d64_h4(sKV, K + k_base, kv_col0, seq_kv, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ----- S = Q @ K^T (8x32 per simdgroup, fp32 accum) ----- */
        simdgroup_matrix<float, 8, 8> S_acc[FA_TN_S];
        for (uint j = 0; j < FA_TN_S; ++j) {
            S_acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint kk = 0; kk < D; kk += 8) {
            simdgroup_matrix<half, 8, 8> q_frag;
            simdgroup_load(q_frag, sQ + sg_row0 * D + kk, D);
            for (uint j = 0; j < FA_TN_S; ++j) {
                simdgroup_matrix<half, 8, 8> k_frag;
                simdgroup_load(k_frag, sKV + (j * 8) * D + kk, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_acc[j], q_frag, k_frag, S_acc[j]);
            }
        }

        for (uint j = 0; j < FA_TN_S; ++j) {
            simdgroup_store(S_acc[j], sS + sg_row0 * FA_BC + j * 8, FA_BC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ----- Overlap async DMA of V with fused SIMD softmax + rescale ----- */
        tc::simdgroup_event ev_v;
        if (full_kv) {
            if (sgid == 0) {
                ev_v.async_copy<half>(sKV, D, ushort2(D, FA_BC),
                                      V + v_base + kv_col0 * D, D, ushort2(D, FA_BC));
            }
        } else {
            coop_load_d64_h4(sKV, V + v_base, kv_col0, seq_kv, tid);
        }

        const uint gk = kv_col0 + slid;
        const bool col_valid = (gk < seq_kv);
        bool any_rescale = false;

        for (uint dr = 0; dr < 8; ++dr) {
            const uint r  = sg_row0 + dr;
            const uint gq = row0 + r;

            float v = sS[r * FA_BC + slid] * scale_log2;
            if (!col_valid || (g_causal && gk > gq) ||
                (g_use_window && gq > gk + window_size)) {
                v = -INFINITY;
            } else if (g_use_alibi) {
                v += alibi_log2 * (float)((int)gk - (int)gq);
            }

            const float m_prev  = m_row[r];
            const float row_max = simd_max(v);
            const float m_new   = max(m_prev, row_max);

            const float p = (v > -1e30f) ? exp2(v - m_new) : 0.0f;
            const float l_partial = simd_sum(p);
            sP[r * FA_BC + slid] = (half)p;

            const float alpha = (m_prev > -1e30f) ? exp2(m_prev - m_new) : 0.0f;
            if (alpha != 1.0f) any_rescale = true;
            if (slid == 0) {
                m_row[r]     = m_new;
                l_row[r]     = alpha * l_row[r] + l_partial;
                alpha_row[r] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (jblk > first_block && any_rescale) {
            const uint r0 = slid >> 3;
            const uint c0 = slid & 7;
            const uint r1 = (slid + 32) >> 3;
            const uint c1 = (slid + 32) & 7;
            my_scratch[slid]      = (r0 == c0) ? alpha_row[sg_row0 + r0] : 0.0f;
            my_scratch[slid + 32] = (r1 == c1) ? alpha_row[sg_row0 + r1] : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> diag_frag;
            simdgroup_load(diag_frag, my_scratch, 8);
            for (uint j = 0; j < FA_TN_O; ++j) {
                simdgroup_matrix<float, 8, 8> rescaled;
                simdgroup_multiply(rescaled, diag_frag, O_acc[j]);
                O_acc[j] = rescaled;
            }
        }

        if (full_kv && sgid == 0) {
            tc::simdgroup_event::wait(1, &ev_v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ----- O_acc += P @ V ----- */
        for (uint kk = 0; kk < FA_BC; kk += 8) {
            simdgroup_matrix<half, 8, 8> p_frag;
            simdgroup_load(p_frag, sP + sg_row0 * FA_BC + kk, FA_BC);
            for (uint j = 0; j < FA_TN_O; ++j) {
                simdgroup_matrix<half, 8, 8> v_frag;
                simdgroup_load(v_frag, sKV + kk * D + j * 8, D);
                simdgroup_multiply_accumulate(O_acc[j], p_frag, v_frag, O_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* ----- Final: O <- O / l ; store fp16 ; optional LSE ----- */
    const uint lr0 = slid >> 3;
    const uint lc0 = slid & 7;
    const uint lr1 = (slid + 32) >> 3;
    const uint lc1 = (slid + 32) & 7;
    const uint gr0 = row0 + sg_row0 + lr0;
    const uint gr1 = row0 + sg_row0 + lr1;
    const float inv_l0 = 1.0f / (l_row[sg_row0 + lr0] + 1e-30f);
    const float inv_l1 = 1.0f / (l_row[sg_row0 + lr1] + 1e-30f);

    for (uint j = 0; j < FA_TN_O; ++j) {
        simdgroup_store(O_acc[j], my_scratch, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint sc = j * 8;
        if (gr0 < seq_q) {
            O[o_base + gr0 * D + sc + lc0] = (half)(my_scratch[slid] * inv_l0);
        }
        if (gr1 < seq_q) {
            O[o_base + gr1 * D + sc + lc1] = (half)(my_scratch[slid + 32] * inv_l1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (g_return_lse && tid < FA_BR) {
        const uint gr = row0 + tid;
        if (gr < seq_q) {
            LSE[lse_base + gr] = m_row[tid] * LN2 + log(max(l_row[tid], 1e-30f));
        }
    }
}
