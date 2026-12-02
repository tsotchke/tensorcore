/*
 * tensorcore — Metal 4 FlashAttention-2 forward via mpp::tensor_ops (M5+).
 *
 * Uses Apple's `mpp::tensor_ops::matmul2d` to drive M5's dedicated Neural
 * Accelerators for both S = Q @ K^T and O += P @ V, holding the FP32 output
 * accumulator O_acc permanently in registers as a cooperative tensor while
 * staging only sS (16 KB) and sP (8 KB) in threadgroup memory (24 KB total).
 *
 * Layout:
 *   - One threadgroup per (batch, head, query-block)
 *   - Br = Bc = 64 query/kv block size, 4 simdgroups (128 threads)
 *   - D = head_dim, supported via tc4_flash_attention_f16_d64 and _d128
 *   - Supports GQA (kv_heads <= heads), causal/non-causal, and optional LSE.
 *
 * Requires Xcode 26.0+ SDK (gated at CMake time).
 */

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TC4_FA_BR = 64;
constant constexpr int TC4_FA_BC = 64;
constant constexpr int TC4_FA_SG = 4;

constant bool g_tc4_causal     [[function_constant(0)]];
constant bool g_tc4_return_lse [[function_constant(1)]];

/* ====================================================================== *
 * Template body — instantiated per head_dim (D=64, D=128).               *
 * ====================================================================== */
template <int D>
inline void flash_attention_tensorops_impl(
    device half*       Q,
    device half*       K,
    device half*       V,
    device half*       O,
    device float*      LSE,
    threadgroup float* sS,
    threadgroup half*  sP,
    threadgroup float* m_row,
    threadgroup float* l_row,
    threadgroup float* alpha_row,
    uint batch, uint heads, uint kv_heads, uint seq_q, uint seq_kv,
    float softmax_scale,
    uint3 group_id, uint sgid, uint slid)
{
    (void)batch;
    const uint q_block_idx = group_id.x;
    const uint head_idx    = group_id.y;
    const uint batch_idx   = group_id.z;
    const uint kv_head_idx = (kv_heads > 0 && kv_heads != heads)
                             ? (head_idx * kv_heads / heads) : head_idx;

    const uint row0 = q_block_idx * TC4_FA_BR;
    if (row0 >= seq_q) return;

    const uint q_base   = ((batch_idx * heads    + head_idx)    * seq_q)  * D;
    const uint k_base   = ((batch_idx * kv_heads + kv_head_idx) * seq_kv) * D;
    const uint v_base   = k_base;
    const uint o_base   = q_base;
    const uint lse_base = ((batch_idx * heads    + head_idx)    * seq_q);

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float scale_log2 = softmax_scale * LOG2E;

    const uint tid = sgid * 32 + slid;
    if (tid < TC4_FA_BR) {
        m_row[tid]     = -INFINITY;
        l_row[tid]     = 0.0f;
        alpha_row[tid] = 1.0f;
    }

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Q + q_base, dextents<int32_t, 2>(D, int32_t(seq_q)));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        K + k_base, dextents<int32_t, 2>(D, int32_t(seq_kv)));
    auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        V + v_base, dextents<int32_t, 2>(D, int32_t(seq_kv)));
    auto tS = tensor<threadgroup float, extents<int32_t, TC4_FA_BC, TC4_FA_BR>, tensor_inline>(
        sS, extents<int32_t, TC4_FA_BC, TC4_FA_BR>());
    auto tP = tensor<threadgroup half, extents<int32_t, TC4_FA_BC, TC4_FA_BR>, tensor_inline>(
        sP, extents<int32_t, TC4_FA_BC, TC4_FA_BR>());

    constexpr auto md_qk = matmul2d_descriptor(
        TC4_FA_BR, TC4_FA_BC, D, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<md_qk, execution_simdgroups<TC4_FA_SG>> mm_qk;

    constexpr auto md_pv = matmul2d_descriptor(
        TC4_FA_BR, D, TC4_FA_BC, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<md_pv, execution_simdgroups<TC4_FA_SG>> mm_pv;

    auto qSlice  = tQ.slice(0, int32_t(row0));
    auto k0Slice = tK.slice(0, 0);
    auto v0Slice = tV.slice(0, 0);
    auto S_ct  = mm_qk.template get_destination_cooperative_tensor<decltype(qSlice), decltype(k0Slice), float>();
    auto O_acc = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(v0Slice), float>();

    #pragma clang loop unroll(full)
    for (uint i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) O_acc[i] = 0.0f;
    }

    uint last_block = (seq_kv + TC4_FA_BC - 1) / TC4_FA_BC;
    if (g_tc4_causal) {
        const uint max_blk = (row0 + TC4_FA_BR - 1) / TC4_FA_BC + 1;
        if (max_blk < last_block) last_block = max_blk;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint jblk = 0; jblk < last_block; ++jblk) {
        const uint kv_col0 = jblk * TC4_FA_BC;
        auto kSlice = tK.slice(0, int32_t(kv_col0));
        mm_qk.run(qSlice, kSlice, S_ct);
        S_ct.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool interior = (!g_tc4_causal || (kv_col0 + TC4_FA_BC <= row0)) &&
                              (kv_col0 + TC4_FA_BC <= seq_kv);
        const uint sg_row0 = sgid * 16;
        if (interior) {
            #pragma unroll
            for (uint dr = 0; dr < 16; ++dr) {
                const uint r = sg_row0 + dr;
                const float v0 = sS[r * TC4_FA_BC + slid]      * scale_log2;
                const float v1 = sS[r * TC4_FA_BC + slid + 32] * scale_log2;
                const float m_prev  = m_row[r];
                const float row_max = simd_max(max(v0, v1));
                const float m_new   = max(m_prev, row_max);
                const float p0 = exp2(v0 - m_new);
                const float p1 = exp2(v1 - m_new);
                const float l_part = simd_sum(p0 + p1);
                sP[r * TC4_FA_BC + slid]      = (half)p0;
                sP[r * TC4_FA_BC + slid + 32] = (half)p1;
                const float alpha = (m_prev > -1e30f) ? exp2(m_prev - m_new) : 0.0f;
                if (slid == 0) {
                    m_row[r]     = m_new;
                    l_row[r]     = alpha * l_row[r] + l_part;
                    alpha_row[r] = alpha;
                }
            }
        } else {
            const uint gk0 = kv_col0 + slid;
            const uint gk1 = kv_col0 + slid + 32;
            const bool c0 = (gk0 < seq_kv);
            const bool c1 = (gk1 < seq_kv);
            for (uint dr = 0; dr < 16; ++dr) {
                const uint r  = sg_row0 + dr;
                const uint gq = row0 + r;
                float v0 = sS[r * TC4_FA_BC + slid]      * scale_log2;
                float v1 = sS[r * TC4_FA_BC + slid + 32] * scale_log2;
                if (!c0 || (g_tc4_causal && gk0 > gq)) v0 = -INFINITY;
                if (!c1 || (g_tc4_causal && gk1 > gq)) v1 = -INFINITY;
                const float m_prev  = m_row[r];
                const float row_max = simd_max(max(v0, v1));
                const float m_new   = max(m_prev, row_max);
                const float p0 = (v0 > -1e30f) ? exp2(v0 - m_new) : 0.0f;
                const float p1 = (v1 > -1e30f) ? exp2(v1 - m_new) : 0.0f;
                const float l_part = simd_sum(p0 + p1);
                sP[r * TC4_FA_BC + slid]      = (half)p0;
                sP[r * TC4_FA_BC + slid + 32] = (half)p1;
                const float alpha = (m_prev > -1e30f) ? exp2(m_prev - m_new) : 0.0f;
                if (slid == 0) {
                    m_row[r]     = m_new;
                    l_row[r]     = alpha * l_row[r] + l_part;
                    alpha_row[r] = alpha;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (jblk > 0) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < O_acc.get_capacity(); ++i) {
                if (O_acc.is_valid_element(i)) {
                    const uint r = (uint)O_acc.get_multidimensional_index(i)[1];
                    O_acc[i] *= alpha_row[r];
                }
            }
        }

        auto vSlice = tV.slice(0, int32_t(kv_col0));
        mm_pv.run(tP, vSlice, O_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0; i < O_acc.get_capacity(); ++i) {
        if (O_acc.is_valid_element(i)) {
            const auto idx = O_acc.get_multidimensional_index(i);
            const uint c = (uint)idx[0];
            const uint r = (uint)idx[1];
            if (row0 + r < seq_q) {
                O[o_base + (row0 + r) * D + c] = (half)(O_acc[i] / (l_row[r] + 1e-30f));
            }
        }
    }

    if (g_tc4_return_lse && tid < TC4_FA_BR) {
        const uint gr = row0 + tid;
        if (gr < seq_q) {
            LSE[lse_base + gr] = m_row[tid] * LN2 + log(l_row[tid] + 1e-30f);
        }
    }
}

/* ====================================================================== *
 * Kernel entry points                                                    *
 * ====================================================================== */

kernel void tc4_flash_attention_f16_d64(
    device       half*  Q         [[buffer(0)]],
    device       half*  K         [[buffer(1)]],
    device       half*  V         [[buffer(2)]],
    device       half*  O         [[buffer(3)]],
    device       float* LSE       [[buffer(4), function_constant(g_tc4_return_lse)]],
    constant uint& batch          [[buffer(5)]],
    constant uint& heads          [[buffer(6)]],
    constant uint& kv_heads       [[buffer(7)]],
    constant uint& seq_q          [[buffer(8)]],
    constant uint& seq_kv         [[buffer(9)]],
    constant float& softmax_scale [[buffer(10)]],
    uint3 group_id                [[threadgroup_position_in_grid]],
    uint  sgid                    [[simdgroup_index_in_threadgroup]],
    uint  slid                    [[thread_index_in_simdgroup]])
{
    threadgroup float sS[TC4_FA_BR * TC4_FA_BC];
    threadgroup half  sP[TC4_FA_BR * TC4_FA_BC];
    threadgroup float m_row[TC4_FA_BR];
    threadgroup float l_row[TC4_FA_BR];
    threadgroup float alpha_row[TC4_FA_BR];
    flash_attention_tensorops_impl<64>(
        Q, K, V, O, LSE, sS, sP, m_row, l_row, alpha_row,
        batch, heads, kv_heads, seq_q, seq_kv, softmax_scale,
        group_id, sgid, slid);
}

kernel void tc4_flash_attention_f16_d128(
    device       half*  Q         [[buffer(0)]],
    device       half*  K         [[buffer(1)]],
    device       half*  V         [[buffer(2)]],
    device       half*  O         [[buffer(3)]],
    device       float* LSE       [[buffer(4), function_constant(g_tc4_return_lse)]],
    constant uint& batch          [[buffer(5)]],
    constant uint& heads          [[buffer(6)]],
    constant uint& kv_heads       [[buffer(7)]],
    constant uint& seq_q          [[buffer(8)]],
    constant uint& seq_kv         [[buffer(9)]],
    constant float& softmax_scale [[buffer(10)]],
    uint3 group_id                [[threadgroup_position_in_grid]],
    uint  sgid                    [[simdgroup_index_in_threadgroup]],
    uint  slid                    [[thread_index_in_simdgroup]])
{
    threadgroup float sS[TC4_FA_BR * TC4_FA_BC];
    threadgroup half  sP[TC4_FA_BR * TC4_FA_BC];
    threadgroup float m_row[TC4_FA_BR];
    threadgroup float l_row[TC4_FA_BR];
    threadgroup float alpha_row[TC4_FA_BR];
    flash_attention_tensorops_impl<128>(
        Q, K, V, O, LSE, sS, sP, m_row, l_row, alpha_row,
        batch, heads, kv_heads, seq_q, seq_kv, softmax_scale,
        group_id, sgid, slid);
}
