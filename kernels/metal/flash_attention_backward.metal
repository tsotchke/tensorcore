/*
 * tensorcore — FlashAttention-2 backward pass, head_dim = 64, Apple Silicon.
 *
 * v0.2.1 optimized layout (~22 KB TG mem, down from 31 KB):
 *   - Eliminates sO (4 KB) by computing D_i = rowsum(dO * O) directly with
 *     128-thread half2 + simd_sum reductions.
 *   - Aliases sdP and epilogue scratch onto sS (saves 5 KB TG mem).
 *   - Vectorized half4 cooperative loads (zero integer / or %), hardware exp2,
 *     #pragma unroll inner MMA loops, and simdgroup_barrier epilogues.
 */

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

constant constexpr uint BR = 32;
constant constexpr uint BC = 32;
constant constexpr uint D  = 64;
constant constexpr uint WM = 2;
constant constexpr uint WN = 2;
constant constexpr uint THREADS = WM * WN * 32;     /* 128 */

constant constexpr uint TM_S = BR / WM / 8;          /* 2  */
constant constexpr uint TN_S = BC / WN / 8;          /* 2  */
constant constexpr uint TM_O = BR / WM / 8;          /* 2  */
constant constexpr uint TN_O = D  / WN / 8;          /* 4  */
constant constexpr uint TM_K = BC / WM / 8;          /* 2  */
constant constexpr uint TN_K = D  / WN / 8;          /* 4  */

constant bool g_bw_causal [[function_constant(0)]];

inline void coop_load_bwd64_h4(threadgroup half* dst,
                               device const half* src,
                               uint row0,
                               uint row_limit,
                               uint tid)
{
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
    device const half4* src4 = reinterpret_cast<device const half4*>(src);
    for (uint idx = tid; idx < 32 * 16; idx += THREADS) {
        const uint r  = idx >> 4;
        const uint c4 = idx & 15;
        const uint gr = row0 + r;
        dst4[idx] = (gr < row_limit) ? src4[gr * 16 + c4] : half4(0.0h);
    }
}

/* Compute D_i = sum_d (dO[row0+r, d] * O[row0+r, d]) across all 128 threads
 * (4 simdgroups x 8 rows, each lane sums 2 elements via half2 + simd_sum). */
inline void compute_di_d64(threadgroup float* sD_i,
                           device const half* O,
                           device const half* dO,
                           uint row0, uint seq_q,
                           uint sgid, uint slid)
{
    device const half2* O2  = reinterpret_cast<device const half2*>(O);
    device const half2* dO2 = reinterpret_cast<device const half2*>(dO);
    const uint r_base = sgid * 8;
    #pragma unroll
    for (uint dr = 0; dr < 8; ++dr) {
        const uint r = r_base + dr;
        const uint gr = row0 + r;
        float acc = 0.0f;
        if (gr < seq_q) {
            const half2 o_v  = O2[gr * 32 + slid];
            const half2 do_v = dO2[gr * 32 + slid];
            acc = (float)o_v.x * (float)do_v.x + (float)o_v.y * (float)do_v.y;
        }
        const float tot = simd_sum(acc);
        if (slid == 0) sD_i[r] = tot;
    }
}

/* ========================================================================== *
 *  Kernel A: dQ                                                               *
 * ========================================================================== */
kernel void tc_flash_attention_backward_dq(
    device const half*  Q              [[buffer(0)]],
    device const half*  K              [[buffer(1)]],
    device const half*  V              [[buffer(2)]],
    device const half*  O              [[buffer(3)]],
    device const half*  dO             [[buffer(4)]],
    device const float* LSE            [[buffer(5)]],
    device       half*  dQ             [[buffer(6)]],
    constant uint& batch               [[buffer(7)]],
    constant uint& heads               [[buffer(8)]],
    constant uint& kv_heads            [[buffer(9)]],
    constant uint& seq_q               [[buffer(10)]],
    constant uint& seq_kv              [[buffer(11)]],
    constant float& softmax_scale      [[buffer(12)]],
    uint3 group_id                     [[threadgroup_position_in_grid]],
    uint  sgid                         [[simdgroup_index_in_threadgroup]],
    uint  slid                         [[thread_index_in_simdgroup]])
{
    constexpr float LOG2E = 1.4426950408889634f;
    const uint q_block_idx = group_id.x;
    const uint head_idx    = group_id.y;
    const uint batch_idx   = group_id.z;
    const uint kv_head_idx = (kv_heads > 0 && kv_heads != heads)
                             ? (head_idx * kv_heads / heads) : head_idx;

    const uint row0 = q_block_idx * BR;
    if (row0 >= seq_q) return;

    const uint q_off    = ((batch_idx * heads    + head_idx)    * seq_q)  * D;
    const uint kv_kbase = ((batch_idx * kv_heads + kv_head_idx) * seq_kv) * D;
    const uint lse_off  = ((batch_idx * heads    + head_idx)    * seq_q);

    const uint tid = sgid * 32 + slid;
    const uint sg_row = sgid / WN;
    const uint sg_col = sgid % WN;
    const float scale_log2 = softmax_scale * LOG2E;

    /* ~22 KB total TG mem: sS aliases sdP and epilogue scratch; no sO needed. */
    threadgroup half  sQ [BR * D];
    threadgroup half  sdO[BR * D];
    threadgroup half  sK [BC * D];
    threadgroup half  sV [BC * D];
    threadgroup float sS [BR * BC];
    threadgroup half  sP [BR * BC];
    threadgroup float sLSE_log2[BR];
    threadgroup float sD_i[BR];

    coop_load_bwd64_h4(sQ,  Q  + q_off, row0, seq_q, tid);
    coop_load_bwd64_h4(sdO, dO + q_off, row0, seq_q, tid);
    compute_di_d64(sD_i, O + q_off, dO + q_off, row0, seq_q, sgid, slid);
    if (tid < BR) {
        const uint gr = row0 + tid;
        sLSE_log2[tid] = (gr < seq_q) ? (LSE[lse_off + gr] * LOG2E) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> dQ_acc[TM_O][TN_O];
    #pragma unroll
    for (uint i = 0; i < TM_O; ++i)
        #pragma unroll
        for (uint j = 0; j < TN_O; ++j)
            dQ_acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

    const uint Tc = (seq_kv + BC - 1) / BC;
    for (uint j = 0; j < Tc; ++j) {
        const uint kv_col0 = j * BC;
        if (g_bw_causal && (kv_col0 > row0 + BR - 1)) break;

        coop_load_bwd64_h4(sK, K + kv_kbase, kv_col0, seq_kv, tid);
        coop_load_bwd64_h4(sV, V + kv_kbase, kv_col0, seq_kv, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* S = Q @ K^T (Br x Bc). */
        simdgroup_matrix<float, 8, 8> S_acc[TM_S][TN_S];
        #pragma unroll
        for (uint i = 0; i < TM_S; ++i)
            #pragma unroll
            for (uint jj = 0; jj < TN_S; ++jj)
                S_acc[i][jj] = simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint kk = 0; kk < D; kk += 8) {
            simdgroup_matrix<half, 8, 8> q_frag[TM_S];
            simdgroup_matrix<half, 8, 8> k_frag[TN_S];
            #pragma unroll
            for (uint i = 0; i < TM_S; ++i) {
                simdgroup_load(q_frag[i], sQ + (sg_row * (TM_S * 8) + i * 8) * D + kk, D);
            }
            #pragma unroll
            for (uint jj = 0; jj < TN_S; ++jj) {
                simdgroup_load(k_frag[jj], sK + (sg_col * (TN_S * 8) + jj * 8) * D + kk, D, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < TM_S; ++i)
                #pragma unroll
                for (uint jj = 0; jj < TN_S; ++jj)
                    simdgroup_multiply_accumulate(S_acc[i][jj], q_frag[i], k_frag[jj], S_acc[i][jj]);
        }
        #pragma unroll
        for (uint i = 0; i < TM_S; ++i) {
            #pragma unroll
            for (uint jj = 0; jj < TN_S; ++jj) {
                simdgroup_store(S_acc[i][jj],
                                sS + (sg_row * (TM_S * 8) + i * 8) * BC + (sg_col * (TN_S * 8) + jj * 8),
                                BC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* P = exp2(S * scale_log2 - LSE_log2), causal. */
        const bool interior = (!g_bw_causal || (kv_col0 + BC <= row0)) && (kv_col0 + BC <= seq_kv);
        if (interior) {
            for (uint idx = tid; idx < BR * BC; idx += THREADS) {
                const uint r = idx >> 5;
                sP[idx] = (half)exp2(sS[idx] * scale_log2 - sLSE_log2[r]);
            }
        } else {
            for (uint idx = tid; idx < BR * BC; idx += THREADS) {
                const uint r = idx >> 5;
                const uint c = idx & 31;
                const uint gq = row0 + r;
                const uint gk = kv_col0 + c;
                const bool masked = (gk >= seq_kv) || (g_bw_causal && gk > gq);
                sP[idx] = masked ? half(0.0h) : (half)exp2(sS[idx] * scale_log2 - sLSE_log2[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* dP = dO @ V^T (Br x Bc), stored into aliased sS. */
        simdgroup_matrix<float, 8, 8> dP_acc[TM_S][TN_S];
        #pragma unroll
        for (uint i = 0; i < TM_S; ++i)
            #pragma unroll
            for (uint jj = 0; jj < TN_S; ++jj)
                dP_acc[i][jj] = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0; kk < D; kk += 8) {
            simdgroup_matrix<half, 8, 8> dO_frag[TM_S];
            simdgroup_matrix<half, 8, 8> v_frag[TN_S];
            #pragma unroll
            for (uint i = 0; i < TM_S; ++i) {
                simdgroup_load(dO_frag[i], sdO + (sg_row * (TM_S * 8) + i * 8) * D + kk, D);
            }
            #pragma unroll
            for (uint jj = 0; jj < TN_S; ++jj) {
                simdgroup_load(v_frag[jj], sV + (sg_col * (TN_S * 8) + jj * 8) * D + kk, D, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < TM_S; ++i)
                #pragma unroll
                for (uint jj = 0; jj < TN_S; ++jj)
                    simdgroup_multiply_accumulate(dP_acc[i][jj], dO_frag[i], v_frag[jj], dP_acc[i][jj]);
        }
        #pragma unroll
        for (uint i = 0; i < TM_S; ++i) {
            #pragma unroll
            for (uint jj = 0; jj < TN_S; ++jj) {
                simdgroup_store(dP_acc[i][jj],
                                sS + (sg_row * (TM_S * 8) + i * 8) * BC + (sg_col * (TN_S * 8) + jj * 8),
                                BC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* dS = P * (dP - D_i) * softmax_scale -> sP. */
        for (uint idx = tid; idx < BR * BC; idx += THREADS) {
            const uint r = idx >> 5;
            sP[idx] = (half)((float)sP[idx] * (sS[idx] - sD_i[r]) * softmax_scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* dQ += dS @ K. */
        #pragma unroll
        for (uint kk = 0; kk < BC; kk += 8) {
            simdgroup_matrix<half, 8, 8> ds_frag[TM_O];
            simdgroup_matrix<half, 8, 8> k_frag [TN_O];
            #pragma unroll
            for (uint i = 0; i < TM_O; ++i) {
                simdgroup_load(ds_frag[i], sP + (sg_row * (TM_O * 8) + i * 8) * BC + kk, BC);
            }
            #pragma unroll
            for (uint jj = 0; jj < TN_O; ++jj) {
                simdgroup_load(k_frag[jj], sK + kk * D + (sg_col * (TN_O * 8) + jj * 8), D);
            }
            #pragma unroll
            for (uint i = 0; i < TM_O; ++i)
                #pragma unroll
                for (uint jj = 0; jj < TN_O; ++jj)
                    simdgroup_multiply_accumulate(dQ_acc[i][jj], ds_frag[i], k_frag[jj], dQ_acc[i][jj]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Write dQ block via aliased sS scratch with simdgroup_barrier only. */
    threadgroup float* my = sS + sgid * 64;
    const uint lr0 = slid >> 3, lc0 = slid & 7;
    const uint lr1 = (slid + 32) >> 3, lc1 = (slid + 32) & 7;
    for (uint i = 0; i < TM_O; ++i) {
        const uint sr = sg_row * (TM_O * 8) + i * 8;
        const uint gr0 = row0 + sr + lr0;
        const uint gr1 = row0 + sr + lr1;
        for (uint jj = 0; jj < TN_O; ++jj) {
            simdgroup_store(dQ_acc[i][jj], my, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint sc = sg_col * (TN_O * 8) + jj * 8;
            if (gr0 < seq_q) dQ[q_off + gr0 * D + sc + lc0] = (half)my[slid];
            if (gr1 < seq_q) dQ[q_off + gr1 * D + sc + lc1] = (half)my[slid + 32];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* ========================================================================== *
 *  Kernel B: dK, dV                                                           *
 * ========================================================================== */
kernel void tc_flash_attention_backward_dk_dv(
    device const half*  Q              [[buffer(0)]],
    device const half*  K              [[buffer(1)]],
    device const half*  V              [[buffer(2)]],
    device const half*  O              [[buffer(3)]],
    device const half*  dO             [[buffer(4)]],
    device const float* LSE            [[buffer(5)]],
    device       half*  dK             [[buffer(6)]],
    device       half*  dV             [[buffer(7)]],
    constant uint& batch               [[buffer(8)]],
    constant uint& heads               [[buffer(9)]],
    constant uint& kv_heads            [[buffer(10)]],
    constant uint& seq_q               [[buffer(11)]],
    constant uint& seq_kv              [[buffer(12)]],
    constant float& softmax_scale      [[buffer(13)]],
    uint3 group_id                     [[threadgroup_position_in_grid]],
    uint  sgid                         [[simdgroup_index_in_threadgroup]],
    uint  slid                         [[thread_index_in_simdgroup]])
{
    constexpr float LOG2E = 1.4426950408889634f;
    const uint kv_block_idx = group_id.x;
    const uint head_idx     = group_id.y;
    const uint batch_idx    = group_id.z;
    const uint kv_head_idx  = (kv_heads > 0 && kv_heads != heads)
                              ? (head_idx * kv_heads / heads) : head_idx;

    const uint col0 = kv_block_idx * BC;
    if (col0 >= seq_kv) return;

    const uint q_off    = ((batch_idx * heads    + head_idx)    * seq_q)  * D;
    const uint kv_kbase = ((batch_idx * kv_heads + kv_head_idx) * seq_kv) * D;
    const uint lse_off  = ((batch_idx * heads    + head_idx)    * seq_q);

    const uint tid = sgid * 32 + slid;
    const uint sg_row = sgid / WN;
    const uint sg_col = sgid % WN;
    const float scale_log2 = softmax_scale * LOG2E;

    threadgroup half  sK [BC * D];
    threadgroup half  sV [BC * D];
    threadgroup half  sQ [BR * D];
    threadgroup half  sdO[BR * D];
    threadgroup float sS [BR * BC];
    threadgroup half  sP [BR * BC];
    threadgroup float sLSE_log2[BR];
    threadgroup float sD_i[BR];

    coop_load_bwd64_h4(sK, K + kv_kbase, col0, seq_kv, tid);
    coop_load_bwd64_h4(sV, V + kv_kbase, col0, seq_kv, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> dK_acc[TM_K][TN_K];
    simdgroup_matrix<float, 8, 8> dV_acc[TM_K][TN_K];
    #pragma unroll
    for (uint i = 0; i < TM_K; ++i)
        #pragma unroll
        for (uint j = 0; j < TN_K; ++j) {
            dK_acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            dV_acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
        }

    const uint Tr = (seq_q + BR - 1) / BR;
    const uint first_q = g_bw_causal ? (col0 / BR) : 0;
    for (uint i_blk = first_q; i_blk < Tr; ++i_blk) {
        const uint row0 = i_blk * BR;

        coop_load_bwd64_h4(sQ,  Q  + q_off, row0, seq_q, tid);
        coop_load_bwd64_h4(sdO, dO + q_off, row0, seq_q, tid);
        compute_di_d64(sD_i, O + q_off, dO + q_off, row0, seq_q, sgid, slid);
        if (tid < BR) {
            const uint gr = row0 + tid;
            sLSE_log2[tid] = (gr < seq_q) ? (LSE[lse_off + gr] * LOG2E) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* S = Q @ K^T. */
        simdgroup_matrix<float, 8, 8> S_acc[TM_S][TN_S];
        #pragma unroll
        for (uint a = 0; a < TM_S; ++a)
            #pragma unroll
            for (uint b = 0; b < TN_S; ++b)
                S_acc[a][b] = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0; kk < D; kk += 8) {
            simdgroup_matrix<half, 8, 8> q_frag[TM_S];
            simdgroup_matrix<half, 8, 8> k_frag[TN_S];
            #pragma unroll
            for (uint a = 0; a < TM_S; ++a) {
                simdgroup_load(q_frag[a], sQ + (sg_row * (TM_S * 8) + a * 8) * D + kk, D);
            }
            #pragma unroll
            for (uint b = 0; b < TN_S; ++b) {
                simdgroup_load(k_frag[b], sK + (sg_col * (TN_S * 8) + b * 8) * D + kk, D, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint a = 0; a < TM_S; ++a)
                #pragma unroll
                for (uint b = 0; b < TN_S; ++b)
                    simdgroup_multiply_accumulate(S_acc[a][b], q_frag[a], k_frag[b], S_acc[a][b]);
        }
        #pragma unroll
        for (uint a = 0; a < TM_S; ++a) {
            #pragma unroll
            for (uint b = 0; b < TN_S; ++b) {
                simdgroup_store(S_acc[a][b],
                                sS + (sg_row * (TM_S * 8) + a * 8) * BC + (sg_col * (TN_S * 8) + b * 8),
                                BC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* P = exp2(S * scale_log2 - LSE_log2), causal. */
        const bool interior = (!g_bw_causal || (col0 + BC <= row0)) && (row0 + BR <= seq_q) && (col0 + BC <= seq_kv);
        if (interior) {
            for (uint idx = tid; idx < BR * BC; idx += THREADS) {
                const uint r = idx >> 5;
                sP[idx] = (half)exp2(sS[idx] * scale_log2 - sLSE_log2[r]);
            }
        } else {
            for (uint idx = tid; idx < BR * BC; idx += THREADS) {
                const uint r = idx >> 5;
                const uint c = idx & 31;
                const uint gq = row0 + r;
                const uint gk = col0 + c;
                const bool masked = (gq >= seq_q) || (gk >= seq_kv) || (g_bw_causal && gk > gq);
                sP[idx] = masked ? half(0.0h) : (half)exp2(sS[idx] * scale_log2 - sLSE_log2[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* dV_j += P^T @ dO. */
        #pragma unroll
        for (uint kk = 0; kk < BR; kk += 8) {
            simdgroup_matrix<half, 8, 8> p_t_frag[TM_K];
            simdgroup_matrix<half, 8, 8> do_frag [TN_K];
            #pragma unroll
            for (uint a = 0; a < TM_K; ++a) {
                simdgroup_load(p_t_frag[a], sP + kk * BC + (sg_row * (TM_K * 8) + a * 8), BC, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint b = 0; b < TN_K; ++b) {
                simdgroup_load(do_frag[b], sdO + kk * D + (sg_col * (TN_K * 8) + b * 8), D);
            }
            #pragma unroll
            for (uint a = 0; a < TM_K; ++a)
                #pragma unroll
                for (uint b = 0; b < TN_K; ++b)
                    simdgroup_multiply_accumulate(dV_acc[a][b], p_t_frag[a], do_frag[b], dV_acc[a][b]);
        }

        /* dP = dO @ V^T, stored into aliased sS. */
        simdgroup_matrix<float, 8, 8> dP_acc[TM_S][TN_S];
        #pragma unroll
        for (uint a = 0; a < TM_S; ++a)
            #pragma unroll
            for (uint b = 0; b < TN_S; ++b)
                dP_acc[a][b] = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0; kk < D; kk += 8) {
            simdgroup_matrix<half, 8, 8> do_frag[TM_S];
            simdgroup_matrix<half, 8, 8> v_frag [TN_S];
            #pragma unroll
            for (uint a = 0; a < TM_S; ++a) {
                simdgroup_load(do_frag[a], sdO + (sg_row * (TM_S * 8) + a * 8) * D + kk, D);
            }
            #pragma unroll
            for (uint b = 0; b < TN_S; ++b) {
                simdgroup_load(v_frag[b], sV + (sg_col * (TN_S * 8) + b * 8) * D + kk, D, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint a = 0; a < TM_S; ++a)
                #pragma unroll
                for (uint b = 0; b < TN_S; ++b)
                    simdgroup_multiply_accumulate(dP_acc[a][b], do_frag[a], v_frag[b], dP_acc[a][b]);
        }
        #pragma unroll
        for (uint a = 0; a < TM_S; ++a) {
            #pragma unroll
            for (uint b = 0; b < TN_S; ++b) {
                simdgroup_store(dP_acc[a][b],
                                sS + (sg_row * (TM_S * 8) + a * 8) * BC + (sg_col * (TN_S * 8) + b * 8),
                                BC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* dS = P * (dP - D_i) * scale -> sP. */
        for (uint idx = tid; idx < BR * BC; idx += THREADS) {
            const uint r = idx >> 5;
            sP[idx] = (half)((float)sP[idx] * (sS[idx] - sD_i[r]) * softmax_scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* dK_j += dS^T @ Q. */
        #pragma unroll
        for (uint kk = 0; kk < BR; kk += 8) {
            simdgroup_matrix<half, 8, 8> ds_t_frag[TM_K];
            simdgroup_matrix<half, 8, 8> q_frag   [TN_K];
            #pragma unroll
            for (uint a = 0; a < TM_K; ++a) {
                simdgroup_load(ds_t_frag[a], sP + kk * BC + (sg_row * (TM_K * 8) + a * 8), BC, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint b = 0; b < TN_K; ++b) {
                simdgroup_load(q_frag[b], sQ + kk * D + (sg_col * (TN_K * 8) + b * 8), D);
            }
            #pragma unroll
            for (uint a = 0; a < TM_K; ++a)
                #pragma unroll
                for (uint b = 0; b < TN_K; ++b)
                    simdgroup_multiply_accumulate(dK_acc[a][b], ds_t_frag[a], q_frag[b], dK_acc[a][b]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Write dK and dV via aliased sS scratch with simdgroup_barrier only. */
    threadgroup float* my = sS + sgid * 64;
    const uint lr0 = slid >> 3, lc0 = slid & 7;
    const uint lr1 = (slid + 32) >> 3, lc1 = (slid + 32) & 7;

    for (uint i = 0; i < TM_K; ++i) {
        const uint sr = sg_row * (TM_K * 8) + i * 8;
        const uint gr0 = col0 + sr + lr0;
        const uint gr1 = col0 + sr + lr1;
        for (uint j = 0; j < TN_K; ++j) {
            simdgroup_store(dK_acc[i][j], my, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint sc = sg_col * (TN_K * 8) + j * 8;
            if (gr0 < seq_kv) dK[kv_kbase + gr0 * D + sc + lc0] = (half)my[slid];
            if (gr1 < seq_kv) dK[kv_kbase + gr1 * D + sc + lc1] = (half)my[slid + 32];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = 0; i < TM_K; ++i) {
        const uint sr = sg_row * (TM_K * 8) + i * 8;
        const uint gr0 = col0 + sr + lr0;
        const uint gr1 = col0 + sr + lr1;
        for (uint j = 0; j < TN_K; ++j) {
            simdgroup_store(dV_acc[i][j], my, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint sc = sg_col * (TN_K * 8) + j * 8;
            if (gr0 < seq_kv) dV[kv_kbase + gr0 * D + sc + lc0] = (half)my[slid];
            if (gr1 < seq_kv) dV[kv_kbase + gr1 * D + sc + lc1] = (half)my[slid + 32];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
