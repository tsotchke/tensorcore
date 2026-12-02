/*
 * tensorcore — coalesced fused RMSnorm / LayerNorm + GEMV (inference path).
 *
 *   Y[m, n] = sum_k norm(X[m, k]) * W[k, n]
 *
 * v0.2.1 64-column coalesced layout (256 threads = 4 K-slices x 64 columns):
 *   - Each threadgroup computes 64 contiguous output columns [n0 .. n0+63],
 *     making W[k * N + n0 + col] 100% coalesced across adjacent lanes.
 *   - Row statistics (rstd / mean) are computed once per 64 columns with
 *     vectorized half4 loads instead of once per single column (64x less work).
 *   - Normalized X*rstd*gamma (+ beta) is staged in 256-element threadgroup
 *     tiles and reused across all 64 output columns.
 */

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

constant constexpr uint FNG_COLS    = 64;
constant constexpr uint FNG_KSLICES = 4;
constant constexpr uint FNG_THREADS = FNG_COLS * FNG_KSLICES;   /* 256 */
constant constexpr uint FNG_KTILE   = 256;

inline float tg_sum256(float local, threadgroup float* scratch, uint tid) {
    const float sg = simd_sum(local);
    const uint sgid = tid >> 5;
    const uint lane = tid & 31;
    if (lane == 0) scratch[sgid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = (tid < 8) ? scratch[tid] : 0.0f;
    v = simd_sum(v);
    if (tid == 0) scratch[0] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float result = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

kernel void tc_fused_rmsnorm_gemv_f16(
    device const half*  X       [[buffer(0)]],   /* [M, K] */
    device const half*  gamma   [[buffer(1)]],   /* [K]    */
    device const half*  W       [[buffer(2)]],   /* [K, N] */
    device       half*  Y       [[buffer(3)]],   /* [M, N] */
    constant uint& M            [[buffer(4)]],
    constant uint& N            [[buffer(5)]],
    constant uint& K            [[buffer(6)]],
    constant float& eps         [[buffer(7)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint3 tid_v                 [[thread_position_in_threadgroup]])
{
    const uint n0  = tgid.x * FNG_COLS;
    const uint m   = tgid.y;
    const uint tid = tid_v.x;
    if (n0 >= N || m >= M) return;

    device const half* x_row = X + (size_t)m * K;

    /* Pass 1: vectorized half4 rstd reduction across all 256 threads. */
    threadgroup float scratch[8];
    float ss = 0.0f;
    const uint k4 = K >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
    for (uint i = tid; i < k4; i += FNG_THREADS) {
        const float4 xv = float4(x4[i]);
        ss += dot(xv, xv);
    }
    for (uint k = (k4 << 2) + tid; k < K; k += FNG_THREADS) {
        const float x = (float)x_row[k];
        ss += x * x;
    }
    const float total = tg_sum256(ss, scratch, tid);
    const float rstd = rsqrt(total / (float)K + eps);

    /* Pass 2: tile normalized X in TG memory (256 floats) & stream coalesced W. */
    threadgroup float sXnorm[FNG_KTILE];
    const uint col     = tid & (FNG_COLS - 1);      /* 0..63 */
    const uint k_slice = tid >> 6;                  /* 0..3  */
    const uint gn      = n0 + col;
    const bool col_ok  = (gn < N);

    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += FNG_KTILE) {
        const uint k_load = k0 + tid;
        sXnorm[tid] = (k_load < K) ? ((float)x_row[k_load] * rstd * (float)gamma[k_load]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tile_k = min(FNG_KTILE, K - k0);
        if (col_ok) {
            for (uint kk = k_slice; kk < tile_k; kk += FNG_KSLICES) {
                acc = fma(sXnorm[kk], (float)W[(size_t)(k0 + kk) * N + gn], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Reduce the 4 K-slices per column via 1 KB TG buffer. */
    threadgroup float col_partials[FNG_KSLICES][FNG_COLS];
    col_partials[k_slice][col] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_slice == 0 && col_ok) {
        const float y = col_partials[0][col] + col_partials[1][col] +
                        col_partials[2][col] + col_partials[3][col];
        Y[(size_t)m * N + gn] = (half)y;
    }
}

kernel void tc_fused_layernorm_gemv_f16(
    device const half*  X       [[buffer(0)]],   /* [M, K] */
    device const half*  gamma   [[buffer(1)]],   /* [K]    */
    device const half*  beta    [[buffer(2)]],   /* [K]    */
    device const half*  W       [[buffer(3)]],   /* [K, N] */
    device       half*  Y       [[buffer(4)]],   /* [M, N] */
    constant uint& M            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant float& eps         [[buffer(8)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint3 tid_v                 [[thread_position_in_threadgroup]])
{
    const uint n0  = tgid.x * FNG_COLS;
    const uint m   = tgid.y;
    const uint tid = tid_v.x;
    if (n0 >= N || m >= M) return;

    device const half* x_row = X + (size_t)m * K;

    threadgroup float scratch[8];
    float sum = 0.0f;
    float ss  = 0.0f;
    const uint k4 = K >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x_row);
    for (uint i = tid; i < k4; i += FNG_THREADS) {
        const float4 xv = float4(x4[i]);
        sum += xv.x + xv.y + xv.z + xv.w;
        ss  += dot(xv, xv);
    }
    for (uint k = (k4 << 2) + tid; k < K; k += FNG_THREADS) {
        const float x = (float)x_row[k];
        sum += x;
        ss  += x * x;
    }
    const float total    = tg_sum256(sum, scratch, tid);
    const float total_ss = tg_sum256(ss,  scratch, tid);
    const float mean     = total / (float)K;
    const float var      = max(total_ss / (float)K - mean * mean, 0.0f);
    const float rstd     = rsqrt(var + eps);

    threadgroup float sXnorm[FNG_KTILE];
    const uint col     = tid & (FNG_COLS - 1);
    const uint k_slice = tid >> 6;
    const uint gn      = n0 + col;
    const bool col_ok  = (gn < N);

    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += FNG_KTILE) {
        const uint k_load = k0 + tid;
        sXnorm[tid] = (k_load < K)
            ? (((float)x_row[k_load] - mean) * rstd * (float)gamma[k_load] + (float)beta[k_load])
            : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tile_k = min(FNG_KTILE, K - k0);
        if (col_ok) {
            for (uint kk = k_slice; kk < tile_k; kk += FNG_KSLICES) {
                acc = fma(sXnorm[kk], (float)W[(size_t)(k0 + kk) * N + gn], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float col_partials[FNG_KSLICES][FNG_COLS];
    col_partials[k_slice][col] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_slice == 0 && col_ok) {
        const float y = col_partials[0][col] + col_partials[1][col] +
                        col_partials[2][col] + col_partials[3][col];
        Y[(size_t)m * N + gn] = (half)y;
    }
}
