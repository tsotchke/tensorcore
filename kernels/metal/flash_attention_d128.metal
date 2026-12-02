/*
 * tensorcore — fused FlashAttention-2 forward, head_dim = 128, Apple Silicon.
 *
 * v0.2.1 Apple7/8+ fully-pipelined Q-in-registers zero-spill layout (24.4 KB < 32 KB):
 *   - Br = Bc = 32, WM = 4, WN = 2 -> 8 simdgroups = 256 threads
 *   - Q (8x128 per sg = 16 half 8x8 fragments) is held in registers for the entire
 *     KV loop, freeing its 8 KB TG slot as sV so sK (8 KB) and sV (8 KB) are separate.
 *   - Full dual-DMA pipelining via sgid 0 & 1 (64-col halves):
 *       * V[j]   async DMA overlaps with QK^T + fused SIMD softmax
 *       * K[j+1] async DMA overlaps with PV
 *   - Branchless interior softmax fast path (99%+ of causal tiles) + #pragma unroll.
 */

#ifdef TC_HAVE_ASYNC_COPY
#include "metal_simdgroup_event.h"
#endif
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
constant constexpr uint FA128_DK      = FA128_D / 8;                /* 16 */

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
    const uint sg_row    = sgid >> 1;      /* 0..3 */
    const uint sg_col    = sgid & 1;       /* 0..1 */
    const uint sg_row0   = sg_row * 8;
    const uint sg_s_col0 = sg_col * 16;
    const uint sg_o_col0 = sg_col * 64;
    const uint sm_row0   = sgid * 4;       /* Softmax: 8 simdgroups x 4 rows = 32 rows */

    const float scale_log2 = softmax_scale * LOG2E;
    const float alibi_log2 = g128_use_alibi ? (alibi_slopes[head_idx] * LOG2E) : 0.0f;

    /* sV holds Q briefly during prologue, then acts as sV for the entire KV loop. */
    threadgroup half  sV[FA128_BC * D];
    threadgroup half  sK[FA128_BC * D];
    threadgroup float sS[FA128_BR * FA128_BC];
    threadgroup half  sP[FA128_BR * FA128_BC];
    threadgroup float m_row[FA128_BR];
    threadgroup float l_row[FA128_BR];
    threadgroup float alpha_row[FA128_BR];
    threadgroup float sg_scratch[FA128_WM * FA128_WN * 64];

    const uint Tc_all = (seq_kv + FA128_BC - 1) / FA128_BC;
    uint first_block = 0;
    if (g128_use_window && row0 > window_size) {
        first_block = (row0 - window_size) / FA128_BC;
    }
    uint last_block = Tc_all;
    if (g128_causal) {
        const uint max_kv_blk = (row0 + FA128_BR - 1) / FA128_BC + 1;
        last_block = min(Tc_all, max_kv_blk);
    }

    coop_load_d128_h4(sV, Q + q_base, row0, seq_q, tid);
    if (tid < FA128_BR) {
        m_row[tid] = -INFINITY;
        l_row[tid] = 0.0f;
    }
    if (first_block < last_block) {
        const uint kv_col0 = first_block * FA128_BC;
#ifdef TC_HAVE_ASYNC_COPY
        if (kv_col0 + FA128_BC <= seq_kv) {
            if (sgid < 2) {
                const uint col_off = sgid * 64;
                tc::simdgroup_event ev_k0;
                ev_k0.async_copy<half>(sK + col_off, D, ushort2(64, FA128_BC),
                                       K + k_base + kv_col0 * D + col_off, D, ushort2(64, FA128_BC));
                tc::simdgroup_event::wait(1, &ev_k0);
            }
        } else {
            coop_load_d128_h4(sK, K + k_base, kv_col0, seq_kv, tid);
        }
#else
        coop_load_d128_h4(sK, K + k_base, kv_col0, seq_kv, tid);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Hoist Q (8x128 per simdgroup) permanently into registers; sV is now free! */
    simdgroup_matrix<half, 8, 8> q_frag[FA128_DK];
    #pragma unroll
    for (uint kk = 0; kk < FA128_DK; ++kk) {
        simdgroup_load(q_frag[kk], sV + sg_row0 * D + kk * 8, D);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> O_acc[FA128_TN_O];
    #pragma unroll
    for (uint j = 0; j < FA128_TN_O; ++j) {
        O_acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup float* my_scratch = sg_scratch + sgid * 64;

    for (uint jblk = first_block; jblk < last_block; ++jblk) {
        const uint kv_col0 = jblk * FA128_BC;
        const bool full_kv = (kv_col0 + FA128_BC <= seq_kv);

        /* ----- Stage 1: Load V[jblk] into sV while running QK^T ----- */
#ifdef TC_HAVE_ASYNC_COPY
        tc::simdgroup_event ev_v;
        if (full_kv) {
            if (sgid < 2) {
                const uint col_off = sgid * 64;
                ev_v.async_copy<half>(sV + col_off, D, ushort2(64, FA128_BC),
                                      V + v_base + kv_col0 * D + col_off, D, ushort2(64, FA128_BC));
            }
        } else {
            coop_load_d128_h4(sV, V + v_base, kv_col0, seq_kv, tid);
        }
#else
        coop_load_d128_h4(sV, V + v_base, kv_col0, seq_kv, tid);
#endif

        /* ----- S = Q_reg @ sK^T (8x16 per simdgroup, zero sQ TG loads!) ----- */
        simdgroup_matrix<float, 8, 8> S_acc[FA128_TN_S];
        #pragma unroll
        for (uint j = 0; j < FA128_TN_S; ++j) {
            S_acc[j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

        #pragma unroll
        for (uint kk = 0; kk < FA128_DK; ++kk) {
            #pragma unroll
            for (uint j = 0; j < FA128_TN_S; ++j) {
                simdgroup_matrix<half, 8, 8> k_frag;
                simdgroup_load(k_frag, sK + (sg_s_col0 + j * 8) * D + kk * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_acc[j], q_frag[kk], k_frag, S_acc[j]);
            }
        }

        #pragma unroll
        for (uint j = 0; j < FA128_TN_S; ++j) {
            simdgroup_store(S_acc[j], sS + sg_row0 * FA128_BC + sg_s_col0 + j * 8, FA128_BC);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ----- Fused SIMD online softmax (branchless interior fast path) ----- */
        const bool interior = full_kv && !g128_use_window && !g128_use_alibi &&
                              (!g128_causal || (kv_col0 + FA128_BC <= row0));
        if (interior) {
            #pragma unroll
            for (uint dr = 0; dr < 4; ++dr) {
                const uint r = sm_row0 + dr;
                const float v = sS[r * FA128_BC + slid] * scale_log2;
                const float m_prev  = m_row[r];
                const float row_max = simd_max(v);
                const float m_new   = max(m_prev, row_max);

                const float p = exp2(v - m_new);
                const float l_partial = simd_sum(p);
                sP[r * FA128_BC + slid] = (half)p;

                const float alpha = (m_prev > -1e30f) ? exp2(m_prev - m_new) : 0.0f;
                if (slid == 0) {
                    m_row[r]     = m_new;
                    l_row[r]     = alpha * l_row[r] + l_partial;
                    alpha_row[r] = alpha;
                }
            }
        } else {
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
        }

        /* Wait for V[jblk] load + sync sP/alpha_row writes across all 8 simdgroups. */
#ifdef TC_HAVE_ASYNC_COPY
        if (full_kv && sgid < 2) {
            tc::simdgroup_event::wait(1, &ev_v);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* ----- Stage 2: Load K[jblk+1] into sK while running rescale + PV ----- */
        const uint next_blk = jblk + 1;
        const bool has_next = (next_blk < last_block);
        const uint next_col0 = next_blk * FA128_BC;
#ifdef TC_HAVE_ASYNC_COPY
        const bool next_full = has_next && (next_col0 + FA128_BC <= seq_kv);
        tc::simdgroup_event ev_k;
        if (has_next) {
            if (next_full) {
                if (sgid < 2) {
                    const uint col_off = sgid * 64;
                    ev_k.async_copy<half>(sK + col_off, D, ushort2(64, FA128_BC),
                                          K + k_base + next_col0 * D + col_off, D, ushort2(64, FA128_BC));
                }
            } else {
                coop_load_d128_h4(sK, K + k_base, next_col0, seq_kv, tid);
            }
        }
#else
        if (has_next) {
            coop_load_d128_h4(sK, K + k_base, next_col0, seq_kv, tid);
        }
#endif

        if (jblk > first_block) {
            bool any_r = false;
            #pragma unroll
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
                #pragma unroll
                for (uint j = 0; j < FA128_TN_O; ++j) {
                    simdgroup_matrix<float, 8, 8> rescaled;
                    simdgroup_multiply(rescaled, diag_frag, O_acc[j]);
                    O_acc[j] = rescaled;
                }
            }
        }

        /* ----- O_acc += sP @ sV (8x64 per simdgroup) ----- */
        #pragma unroll
        for (uint kk = 0; kk < FA128_BC; kk += 8) {
            simdgroup_matrix<half, 8, 8> p_frag;
            simdgroup_load(p_frag, sP + sg_row0 * FA128_BC + kk, FA128_BC);
            #pragma unroll
            for (uint j = 0; j < FA128_TN_O; ++j) {
                simdgroup_matrix<half, 8, 8> v_frag;
                simdgroup_load(v_frag, sV + kk * D + sg_o_col0 + j * 8, D);
                simdgroup_multiply_accumulate(O_acc[j], p_frag, v_frag, O_acc[j]);
            }
        }

#ifdef TC_HAVE_ASYNC_COPY
        if (next_full && sgid < 2) {
            tc::simdgroup_event::wait(1, &ev_k);
        }
#endif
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
