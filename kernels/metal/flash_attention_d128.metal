/*
 * tensorcore — fused FlashAttention-2 forward, head_dim = 128, Apple Silicon.
 *
 * v0.2 Apple7/8+ high-occupancy zero-spill layout (24.4 KB < 32 KB TG memory):
 *   - Br = Bc = 32, WM = 4, WN = 2 -> 8 simdgroups = 256 threads per threadgroup
 *   - Each simdgroup owns ONLY 8x16 of S (2 fragments) and 8x64 of O (8 fragments):
 *     matches D=64's 8-fragment zero-spill register budget while doubling warp
 *     occupancy (256 threads) and cutting K/V loads 2x vs v0.1 16x16.
 *   - Softmax uses all 8 simdgroups (4 rows per simdgroup, 32 lanes = 32 cols)
 *     with hardware simd_max / simd_sum / exp2, and in-register diag(alpha) rescale.
 */

#include "metal_simdgroup_event.h"
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

constant constexpr uint FA128_BR      = 32;
constant constexpr uint FA128_BC      = 32;
constant constexpr uint FA128_D       = 128;
constant constexpr uint FA128_WM      = 4;
constant constexpr uint FA128_WN      = 2;
constant constexpr uint FA128_THREADS = FA128_WM * FA128_WN * 32;   /* 256 */

constant constexpr uint FA128_TN_S    = FA128_BC / FA128_WN / 8;    /* 2 */
constant constexpr uint FA128_TN_O    = FA128_D  / FA128_WN / 8;    /* 8 */

constant bool g128_causal     [[function_constant(0)]];
constant bool g128_return_lse [[function_constant(1)]];
constant bool g128_use_window [[function_constant(2)]];
constant bool g128_use_alibi  [[function_constant(3)]];

inline void coop_load_d128_h4(threadgroup half* dst,
                              device const half* src,
                              uint row0,
                              uint row_limit,
                              uint tid)
{
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
    device const half4* src4 = reinterpret_cast<device const half4*>(src);
    for (uint idx = tid; idx < 32 * 32; idx += FA128_THREADS) {
        const uint r  = idx >> 5;
        const uint c4 = idx & 31;
        const uint gr = row0 + r;
        dst4[idx] = (gr < row_limit) ? src4[gr * 32 + c4] : half4(0.0h);
    }
}

kernel void tc_flash_attention_f16_d128(
    device const half*  Q         [[buffer(0)]],
    device const half*  K         [[buffer(1)]],
    device const half*  V         [[buffer(2)]],
    device       half*  O         [[buffer(3)]],
    device       float* LSE       [[buffer(4), function_constant(g128_return_lse)]],
    constant uint& batch          [[buffer(5)]],
    constant uint& heads          [[buffer(6)]],
    constant uint& kv_heads       [[buffer(7)]],
    constant uint& seq_q          [[buffer(8)]],
    constant uint& seq_kv         [[buffer(9)]],
    constant float& softmax_scale [[buffer(10)]],
    constant uint& window_size    [[buffer(11), function_constant(g128_use_window)]],
    constant float* alibi_slopes  [[buffer(12), function_constant(g128_use_alibi)]],
    uint3 group_id                [[threadgroup_position_in_grid]],
    uint  sgid                    [[simdgroup_index_in_threadgroup]],
    uint  slid                    [[thread_index_in_simdgroup]])
{
    constexpr uint D = FA128_D;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

    const uint q_block_idx = group_id.x;
    const uint head_idx    = group_id.y;
    const uint batch_idx   = group_id.z;
    const uint kv_head_idx = (kv_heads > 0 && kv_heads != heads)
                             ? (head_idx * kv_heads / heads) : head_idx;

    const uint row0 = q_block_idx * FA128_BR;
    if (row0 >= seq_q) return;

    const uint q_base   = ((batch_idx * heads    + head_idx)    * seq_q)  * D;
    const uint k_base   = ((batch_idx * kv_heads + kv_head_idx) * seq_kv) * D;
    const uint v_base   = ((batch_idx * kv_heads + kv_head_idx) * seq_kv) * D;
    const uint o_base   = ((batch_idx * heads    + head_idx)    * seq_q)  * D;
    const uint lse_base = ((batch_idx * heads    + head_idx)    * seq_q);

    const uint tid       = sgid * 32 + slid;
    const uint sg_row    = sgid >> 1;      /* 0..3 (each owns 8 rows) */
    const uint sg_col    = sgid & 1;       /* 0..1 */
    const uint sg_row0   = sg_row * 8;
    const uint sg_s_col0 = sg_col * 16;
    const uint sg_o_col0 = sg_col * 64;
    const uint sm_row0   = sgid * 4;       /* Softmax: 8 simdgroups x 4 rows = 32 rows */

    const float scale_log2 = softmax_scale * LOG2E;
    const float alibi_log2 = g128_use_alibi ? (alibi_slopes[head_idx] * LOG2E) : 0.0f;

    threadgroup half  sQ[FA128_BR * D];
    threadgroup half  sKV[FA128_BC * D];
    threadgroup float sS[FA128_BR * FA128_BC];
    threadgroup half  sP[FA128_BR * FA128_BC];
    threadgroup float m_row[FA128_BR];
    threadgroup float l_row[FA128_BR];
    threadgroup float alpha_row[FA128_BR];
    threadgroup float sg_scratch[FA128_WM * FA128_WN * 64];

    coop_load_d128_h4(sQ, Q + q_base, row0, seq_q, tid);
    if (tid < FA128_BR) {
        m_row[tid] = -INFINITY;
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> O_acc[FA128_TN_O];
    for (uint j = 0; j < FA128_TN_O; ++j) {
        O_acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup float* my_scratch = sg_scratch + sgid * 64;

    const uint Tc = (seq_kv + FA128_BC - 1) / FA128_BC;
    uint first_block = 0;
    if (g128_use_window && row0 > window_size) {
        first_block = (row0 - window_size) / FA128_BC;
    }

    for (uint jblk = first_block; jblk < Tc; ++jblk) {
        const uint kv_col0 = jblk * FA128_BC;
        if (g128_causal && (kv_col0 > row0 + FA128_BR - 1)) break;

        const bool full_kv = (kv_col0 + FA128_BC <= seq_kv);
        if (full_kv) {
            if (sgid < 2) {
                const uint col_off = sgid * 64;
                tc::simdgroup_event ev_k;
                ev_k.async_copy<half>(sKV + col_off, D, ushort2(64, FA128_BC),
                                      K + k_base + kv_col0 * D + col_off, D, ushort2(64, FA128_BC));
                tc::simdgroup_event::wait(1, &ev_k);
            }
        } else {
            coop_load_d128_h4(sKV, K + k_base, kv_col0, seq_kv, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ----- S = Q @ K^T (8x16 per simdgroup, fp32 accum) ----- */
        simdgroup_matrix<float, 8, 8> S_acc[FA128_TN_S];
        for (uint j = 0; j < FA128_TN_S; ++j) {
            S_acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint kk = 0; kk < D; kk += 8) {
            simdgroup_matrix<half, 8, 8> q_frag;
            simdgroup_load(q_frag, sQ + sg_row0 * D + kk, D);
            for (uint j = 0; j < FA128_TN_S; ++j) {
                simdgroup_matrix<half, 8, 8> k_frag;
                simdgroup_load(k_frag, sKV + (sg_s_col0 + j * 8) * D + kk, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_acc[j], q_frag, k_frag, S_acc[j]);
            }
        }

        for (uint j = 0; j < FA128_TN_S; ++j) {
            simdgroup_store(S_acc[j], sS + sg_row0 * FA128_BC + sg_s_col0 + j * 8, FA128_BC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ----- Overlap async DMA of V (sgid 0 & 1) with fused SIMD softmax ----- */
        tc::simdgroup_event ev_v;
        if (full_kv) {
            if (sgid < 2) {
                const uint col_off = sgid * 64;
                ev_v.async_copy<half>(sKV + col_off, D, ushort2(64, FA128_BC),
                                      V + v_base + kv_col0 * D + col_off, D, ushort2(64, FA128_BC));
            }
        } else {
            coop_load_d128_h4(sKV, V + v_base, kv_col0, seq_kv, tid);
        }

        /* ----- Fused SIMD online softmax (8 simdgroups x 4 rows = 32 rows) ----- */
        const uint gk = kv_col0 + slid;
        const bool col_valid = (gk < seq_kv);
        for (uint dr = 0; dr < 4; ++dr) {
            const uint r  = sm_row0 + dr;
            const uint gq = row0 + r;

            float v = sS[r * FA128_BC + slid] * scale_log2;
            if (!col_valid || (g128_causal && gk > gq) ||
                (g128_use_window && gq > gk + window_size)) {
                v = -INFINITY;
            } else if (g128_use_alibi) {
                v += alibi_log2 * (float)((int)gk - (int)gq);
            }

            const float m_prev  = m_row[r];
            const float row_max = simd_max(v);
            const float m_new   = max(m_prev, row_max);

            const float p = (v > -1e30f) ? exp2(v - m_new) : 0.0f;
            const float l_partial = simd_sum(p);
            sP[r * FA128_BC + slid] = (half)p;

            const float alpha = (m_prev > -1e30f) ? exp2(m_prev - m_new) : 0.0f;
            if (slid == 0) {
                m_row[r]     = m_new;
                l_row[r]     = alpha * l_row[r] + l_partial;
                alpha_row[r] = alpha;
            }
        }
        if (full_kv && sgid < 2) {
            tc::simdgroup_event::wait(1, &ev_v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (jblk > first_block) {
            bool any_r = false;
            for (uint dr = 0; dr < 8; ++dr) {
                if (alpha_row[sg_row0 + dr] != 1.0f) any_r = true;
            }
            if (any_r) {
                const uint r0 = slid >> 3;
                const uint c0 = slid & 7;
                const uint r1 = (slid + 32) >> 3;
                const uint c1 = (slid + 32) & 7;
                my_scratch[slid]      = (r0 == c0) ? alpha_row[sg_row0 + r0] : 0.0f;
                my_scratch[slid + 32] = (r1 == c1) ? alpha_row[sg_row0 + r1] : 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_matrix<float, 8, 8> diag_frag;
                simdgroup_load(diag_frag, my_scratch, 8);
                for (uint j = 0; j < FA128_TN_O; ++j) {
                    simdgroup_matrix<float, 8, 8> rescaled;
                    simdgroup_multiply(rescaled, diag_frag, O_acc[j]);
                    O_acc[j] = rescaled;
                }
            }
        }

        /* ----- O_acc += P @ V (8x64 per simdgroup) ----- */
        for (uint kk = 0; kk < FA128_BC; kk += 8) {
            simdgroup_matrix<half, 8, 8> p_frag;
            simdgroup_load(p_frag, sP + sg_row0 * FA128_BC + kk, FA128_BC);
            for (uint j = 0; j < FA128_TN_O; ++j) {
                simdgroup_matrix<half, 8, 8> v_frag;
                simdgroup_load(v_frag, sKV + kk * D + sg_o_col0 + j * 8, D);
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

    for (uint j = 0; j < FA128_TN_O; ++j) {
        simdgroup_store(O_acc[j], my_scratch, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint sc = sg_o_col0 + j * 8;
        if (gr0 < seq_q) {
            O[o_base + gr0 * D + sc + lc0] = (half)(my_scratch[slid] * inv_l0);
        }
        if (gr1 < seq_q) {
            O[o_base + gr1 * D + sc + lc1] = (half)(my_scratch[slid + 32] * inv_l1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (g128_return_lse && tid < FA128_BR) {
        const uint gr = row0 + tid;
        if (gr < seq_q) {
            LSE[lse_base + gr] = m_row[tid] * LN2 + log(max(l_row[tid], 1e-30f));
        }
    }
}
