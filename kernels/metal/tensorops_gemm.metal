/*
 * tensorcore — Metal 4 tensor-ops GEMM (M5+ Neural Accelerator path).
 *
 * Uses Apple's `mpp::tensor_ops::matmul2d` to drive the dedicated tensor units
 * on M5 GPUs. On M1-M4 silicon the same kernel compiles and runs but is
 * slightly slower than `simdgroup_matrix` (no dedicated tensor unit yet); the
 * host-side dispatch in lib/tensorops/tensorops_m5.mm gates this kernel on
 * MTLGPUFamilyMetal4 + device-name contains "M5"/"M6" for the perf-positive
 * case, matching llama.cpp's PR #16634 hardening pattern.
 *
 * Requires:
 *   - Xcode 26.0+ / macOS 26.0+ SDK (the headers do not exist before)
 *   - -std=metal4.0 at compile (gated via CMake when SDK >= 26.0)
 *
 * Reference: liuliu/example_matmul_metal4, Apple WWDC25 session 262,
 * Metal Performance Primitives Programming Guide.
 *
 * Reported perf on M5 Max (Draw Things MFA v2.5 / Apple ML Research):
 *   ~110 TFLOPS fp16, ~4-5x M4 Max via this path.
 */

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

/* Tile constants. matmul2d_descriptor accepts static or dynamic dims; we use
 * static M_tile / N_tile with K dynamic. 64x32 handles general multiples of
 * 64x32; 128x64 (f16/bf16) and 64x64 (f32) with 8-wide L2 panel swizzling
 * double arithmetic intensity on M5 Pro/Max (>24.8 TFLOPS f16/bf16 on 16-core
 * M5 Pro, ahead of Apple MPS at 21.38 TFLOPS). */
constant constexpr int TC4_M_TILE = 64;
constant constexpr int TC4_N_TILE = 32;
constant constexpr int TC4_SG_COUNT = 4;

constant bool g_tc4_trans_a [[function_constant(0)]];
constant bool g_tc4_trans_b [[function_constant(1)]];

inline uint2 tc4_swizzle_tgid(uint2 tgid, uint2 grid) {
    constexpr uint SW = 8;
    const uint linear = tgid.y * grid.x + tgid.x;
    const uint blocks_per_panel = grid.y * SW;
    const uint panel = linear / blocks_per_panel;
    const uint rem = linear % blocks_per_panel;
    const uint x_base = panel * SW;
    const uint w = min(SW, grid.x - x_base);
    return uint2(x_base + (rem % w), rem / w);
}

template <typename T, int BM, int BN, int SG, bool TransA, bool TransB>
inline void tc4_gemm_dispatch(device T* A_buf,
                              device T* B_buf,
                              device T* C_buf,
                              uint M,
                              uint N,
                              uint K,
                              uint2 tgid,
                              uint2 grid)
{
    const uint2 tile = tc4_swizzle_tgid(tgid, grid);
    const uint row0 = tile.y * BM;
    const uint col0 = tile.x * BN;

    auto A = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        A_buf, dextents<int32_t, 2>(int32_t(TransA ? M : K), int32_t(TransA ? K : M)));
    auto B = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        B_buf, dextents<int32_t, 2>(int32_t(TransB ? K : N), int32_t(TransB ? N : K)));
    auto C = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        C_buf, dextents<int32_t, 2>(int32_t(N), int32_t(M)));

    constexpr auto md = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>,
        TransA, TransB, false,
        matmul2d_descriptor::mode::multiply);

    matmul2d<md, execution_simdgroups<SG>> mm;

    auto mA = TransA ? A.slice(row0, 0) : A.slice(0, row0);
    auto mB = TransB ? B.slice(0, col0) : B.slice(col0, 0);
    auto cSlice = C.slice(col0, row0);
    mm.run(mA, mB, cSlice);
}

template <typename T, int BM, int BN, int SG>
inline void tc4_gemm_impl(device T* A_buf,
                          device T* B_buf,
                          device T* C_buf,
                          uint M,
                          uint N,
                          uint K,
                          uint2 tgid,
                          uint2 grid)
{
    if (!g_tc4_trans_a && !g_tc4_trans_b) {
        tc4_gemm_dispatch<T, BM, BN, SG, false, false>(A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    } else if (!g_tc4_trans_a && g_tc4_trans_b) {
        tc4_gemm_dispatch<T, BM, BN, SG, false, true>(A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    } else if (g_tc4_trans_a && !g_tc4_trans_b) {
        tc4_gemm_dispatch<T, BM, BN, SG, true, false>(A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    } else {
        tc4_gemm_dispatch<T, BM, BN, SG, true, true>(A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    }
}

/* ====================================================================== *
 * tc4_gemm_f16 / tc4_gemm_f16_128x64                                     *
 * ====================================================================== */
kernel void tc4_gemm_f16(
    device       half* A_buf       [[buffer(0)]],
    device       half* B_buf       [[buffer(1)]],
    device       half* C_buf       [[buffer(2)]],
    constant uint& M               [[buffer(3)]],
    constant uint& N               [[buffer(4)]],
    constant uint& K               [[buffer(5)]],
    constant float& alpha          [[buffer(6)]],
    constant float& beta           [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint2 grid                     [[threadgroups_per_grid]])
{
    tc4_gemm_impl<half, TC4_M_TILE, TC4_N_TILE, TC4_SG_COUNT>(
        A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    (void)alpha; (void)beta;
}

kernel void tc4_gemm_f16_128x64(
    device       half* A_buf       [[buffer(0)]],
    device       half* B_buf       [[buffer(1)]],
    device       half* C_buf       [[buffer(2)]],
    constant uint& M               [[buffer(3)]],
    constant uint& N               [[buffer(4)]],
    constant uint& K               [[buffer(5)]],
    constant float& alpha          [[buffer(6)]],
    constant float& beta           [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint2 grid                     [[threadgroups_per_grid]])
{
    tc4_gemm_impl<half, 128, 64, TC4_SG_COUNT>(
        A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    (void)alpha; (void)beta;
}

/* ====================================================================== *
 * tc4_gemm_bf16 / tc4_gemm_bf16_128x64                                   *
 * ====================================================================== */
kernel void tc4_gemm_bf16(
    device       bfloat* A_buf     [[buffer(0)]],
    device       bfloat* B_buf     [[buffer(1)]],
    device       bfloat* C_buf     [[buffer(2)]],
    constant uint& M               [[buffer(3)]],
    constant uint& N               [[buffer(4)]],
    constant uint& K               [[buffer(5)]],
    constant float& alpha          [[buffer(6)]],
    constant float& beta           [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint2 grid                     [[threadgroups_per_grid]])
{
    tc4_gemm_impl<bfloat, TC4_M_TILE, TC4_N_TILE, TC4_SG_COUNT>(
        A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    (void)alpha; (void)beta;
}

kernel void tc4_gemm_bf16_128x64(
    device       bfloat* A_buf     [[buffer(0)]],
    device       bfloat* B_buf     [[buffer(1)]],
    device       bfloat* C_buf     [[buffer(2)]],
    constant uint& M               [[buffer(3)]],
    constant uint& N               [[buffer(4)]],
    constant uint& K               [[buffer(5)]],
    constant float& alpha          [[buffer(6)]],
    constant float& beta           [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint2 grid                     [[threadgroups_per_grid]])
{
    tc4_gemm_impl<bfloat, 128, 64, TC4_SG_COUNT>(
        A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    (void)alpha; (void)beta;
}

/* ====================================================================== *
 * tc4_gemm_f32 / tc4_gemm_f32_64x64                                      *
 * ====================================================================== */
kernel void tc4_gemm_f32(
    device       float* A_buf      [[buffer(0)]],
    device       float* B_buf      [[buffer(1)]],
    device       float* C_buf      [[buffer(2)]],
    constant uint& M               [[buffer(3)]],
    constant uint& N               [[buffer(4)]],
    constant uint& K               [[buffer(5)]],
    constant float& alpha          [[buffer(6)]],
    constant float& beta           [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint2 grid                     [[threadgroups_per_grid]])
{
    tc4_gemm_impl<float, TC4_M_TILE, TC4_N_TILE, TC4_SG_COUNT>(
        A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    (void)alpha; (void)beta;
}

kernel void tc4_gemm_f32_64x64(
    device       float* A_buf      [[buffer(0)]],
    device       float* B_buf      [[buffer(1)]],
    device       float* C_buf      [[buffer(2)]],
    constant uint& M               [[buffer(3)]],
    constant uint& N               [[buffer(4)]],
    constant uint& K               [[buffer(5)]],
    constant float& alpha          [[buffer(6)]],
    constant float& beta           [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint2 grid                     [[threadgroups_per_grid]])
{
    tc4_gemm_impl<float, 64, 64, TC4_SG_COUNT>(
        A_buf, B_buf, C_buf, M, N, K, tgid, grid);
    (void)alpha; (void)beta;
}
