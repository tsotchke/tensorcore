/*
 * tensorcore — GEMM with simdgroup_async_copy (MFA-style).
 *
 * MFA reports 10-30% end-to-end win on attention; raw GEMM win is in the
 * 8-15% range vs sync vec4 loads. Pattern: ONE simdgroup (sidx==0) issues
 * async DMAs for A and B blocks, all simdgroups wait on a threadgroup_barrier,
 * compute proceeds. Compiler reorders compute instructions ahead of wait when
 * register pressure allows, giving the latency hiding.
 *
 * Single-buffered (matches MFA's actual production kernel). Threadgroup mem:
 *   BM=64, BN=64, BK=32, fp16 → 64*32*2 + 32*64*2 = 8 KB total. Comfortable.
 *
 * Compatibility: __asm("air.simdgroup_async_copy_2d.…") is supported by
 * Xcode 16.x. Newer Xcode rejects the __asm form; the kernel is gated by
 * CMake to skip on macOS 26+ until we ship the AIR-IR fallback.
 */

#include "metal_simdgroup_event.h"
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

constant constexpr uint ABM = 64;
constant constexpr uint ABN = 64;
constant constexpr uint ABK = 32;    /* ABK=64 was tried (2× arithmetic intensity)
                                       but reduced occupancy via larger threadgroup
                                       memory: 16.91 vs 19.37 TFLOPS. Kept at 32. */
constant constexpr uint AWM = 2;
constant constexpr uint AWN = 2;
constant constexpr uint ATM = 4;
constant constexpr uint ATN = 4;
constant constexpr uint ATHREADS = AWM * AWN * 32;   /* 128 */

/* Double-buffered async variant: BK=16 keeps both ping-pong banks inside
 * 8.0 KB total threadgroup memory (with aliased epilogue scratch), preserving
 * 4 TG/core occupancy on Apple8 while overlapping async DMA with 32 MMAs/sg
 * and cutting synchronization to a single threadgroup_barrier per K-block. */
constant constexpr uint DBABM = 64;
constant constexpr uint DBABN = 64;
constant constexpr uint DBABK = 16;
constant constexpr uint DBAWM = 2;
constant constexpr uint DBAWN = 2;
constant constexpr uint DBATM = 4;
constant constexpr uint DBATN = 4;
constant constexpr uint DBATHREADS = DBAWM * DBAWN * 32;   /* 128 */

/* Common kernel body templated on IO dtype. Apple7+ for half; Apple9+ for
 * bfloat (M3+). The math is identical — bf16 just has a different fp16-like
 * encoding. */
template <typename IO_T>
inline void tc_gemm_async_impl(
    device const IO_T*  A,
    device const IO_T*  B,
    device       IO_T*  C,
    uint M, uint N, uint K,
    float alpha, float beta,
    uint lda, uint ldb, uint ldc,
    uint2 group_id, uint sgid, uint slid,
    threadgroup IO_T* sA, threadgroup IO_T* sB,
    threadgroup float* scratch)
{
    const uint baseRow = group_id.y * ABM;
    const uint baseCol = group_id.x * ABN;
    const uint sg_row = sgid / AWN;
    const uint sg_col = sgid % AWN;
    const uint tid = sgid * 32 + slid;

    simdgroup_matrix<float, 8, 8> acc[ATM][ATN];
    for (uint i = 0; i < ATM; ++i)
        for (uint j = 0; j < ATN; ++j)
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

    const bool full_tile_m = (baseRow + ABM <= M);
    const bool full_tile_n = (baseCol + ABN <= N);

    for (uint kBlock = 0; kBlock < K; kBlock += ABK) {
        const bool full_k = (kBlock + ABK <= K);
        const bool full_a = (full_tile_m && full_k);
        const bool full_b = (full_tile_n && full_k);

        if (sgid == 0) {
            tc::simdgroup_event ev[2];
            if (full_a) {
                ev[0].async_copy<IO_T>(
                    sA, ABK, ushort2(ABK, ABM),
                    A + baseRow * lda + kBlock, lda, ushort2(ABK, ABM));
            }
            if (full_b) {
                ev[1].async_copy<IO_T>(
                    sB, ABN, ushort2(ABN, ABK),
                    B + kBlock * ldb + baseCol, ldb, ushort2(ABN, ABK));
            }
            tc::simdgroup_event::wait(
                (full_a && full_b) ? 2 : (full_a || full_b) ? 1 : 0, ev);
        }

        if (!full_a || !full_b) {
            for (uint idx = tid; idx < ABM * ABK; idx += ATHREADS) {
                const uint row = idx / ABK;
                const uint col = idx % ABK;
                const uint gr = baseRow + row;
                const uint gc = kBlock + col;
                sA[row * ABK + col] = (gr < M && gc < K) ? A[gr * lda + gc] : IO_T(0);
            }
            for (uint idx = tid; idx < ABK * ABN; idx += ATHREADS) {
                const uint row = idx / ABN;
                const uint col = idx % ABN;
                const uint gr = kBlock + row;
                const uint gc = baseCol + col;
                sB[row * ABN + col] = (gr < K && gc < N) ? B[gr * ldb + gc] : IO_T(0);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < ABK; kk += 8) {
            simdgroup_matrix<IO_T, 8, 8> a_frag[ATM];
            simdgroup_matrix<IO_T, 8, 8> b_frag[ATN];
            for (uint i = 0; i < ATM; ++i) {
                const uint row = sg_row * (ATM * 8) + i * 8;
                simdgroup_load(a_frag[i], sA + row * ABK + kk, ABK);
            }
            for (uint j = 0; j < ATN; ++j) {
                const uint col = sg_col * (ATN * 8) + j * 8;
                simdgroup_load(b_frag[j], sB + kk * ABN + col, ABN);
            }
            for (uint i = 0; i < ATM; ++i)
                for (uint j = 0; j < ATN; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* slot = scratch + sgid * 64;
    for (uint i = 0; i < ATM; ++i) {
        for (uint j = 0; j < ATN; ++j) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(acc[i][j], slot, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint gRow = baseRow + sg_row * (ATM * 8) + i * 8;
            const uint gCol = baseCol + sg_col * (ATN * 8) + j * 8;
            for (uint k = 0; k < 64; k += 32) {
                const uint idx = k + slid;
                if (idx < 64) {
                    const uint r = idx >> 3;
                    const uint c = idx & 7;
                    const uint Gr = gRow + r;
                    const uint Gc = gCol + c;
                    if (Gr < M && Gc < N) {
                        float s = slot[r * 8 + c] * alpha;
                        if (beta != 0.0f) s += (float)C[Gr * ldc + Gc] * beta;
                        C[Gr * ldc + Gc] = (IO_T)s;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* Bf16 async kernel — Apple9+ (M3+). Same arithmetic as fp16 path,
 * bfloat encoding instead. Currently dispatched only when bf16
 * simdgroup_matrix is reported supported by the device. */
kernel void tc_gemm_bf16_f32_async(
    device const bfloat* A    [[buffer(0)]],
    device const bfloat* B    [[buffer(1)]],
    device       bfloat* C    [[buffer(2)]],
    constant uint& M          [[buffer(3)]],
    constant uint& N          [[buffer(4)]],
    constant uint& K          [[buffer(5)]],
    constant float& alpha     [[buffer(6)]],
    constant float& beta      [[buffer(7)]],
    constant uint& lda        [[buffer(8)]],
    constant uint& ldb        [[buffer(9)]],
    constant uint& ldc        [[buffer(10)]],
    uint2 group_id            [[threadgroup_position_in_grid]],
    uint  sgid                [[simdgroup_index_in_threadgroup]],
    uint  slid                [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sA[ABM * ABK];
    threadgroup bfloat sB[ABK * ABN];
    threadgroup float scratch[AWM * AWN * 64];
    tc_gemm_async_impl<bfloat>(
        A, B, C, M, N, K, alpha, beta, lda, ldb, ldc,
        group_id, sgid, slid, sA, sB, scratch);
}

kernel void tc_gemm_f16_f32_async(
    device const half*  A     [[buffer(0)]],
    device const half*  B     [[buffer(1)]],
    device       half*  C     [[buffer(2)]],
    constant uint& M          [[buffer(3)]],
    constant uint& N          [[buffer(4)]],
    constant uint& K          [[buffer(5)]],
    constant float& alpha     [[buffer(6)]],
    constant float& beta      [[buffer(7)]],
    constant uint& lda        [[buffer(8)]],
    constant uint& ldb        [[buffer(9)]],
    constant uint& ldc        [[buffer(10)]],
    uint2 group_id            [[threadgroup_position_in_grid]],
    uint  sgid                [[simdgroup_index_in_threadgroup]],
    uint  slid                [[thread_index_in_simdgroup]])
{
    const uint baseRow = group_id.y * ABM;
    const uint baseCol = group_id.x * ABN;
    const uint sg_row = sgid / AWN;
    const uint sg_col = sgid % AWN;
    const uint tid = sgid * 32 + slid;

    threadgroup half sA[ABM * ABK];
    threadgroup half sB[ABK * ABN];

    simdgroup_matrix<float, 8, 8> acc[ATM][ATN];
    #pragma unroll
    for (uint i = 0; i < ATM; ++i)
        #pragma unroll
        for (uint j = 0; j < ATN; ++j)
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

    const bool full_tile_m = (baseRow + ABM <= M);
    const bool full_tile_n = (baseCol + ABN <= N);
    const uint sg_r0 = sg_row * (ATM * 8);
    const uint sg_c0 = sg_col * (ATN * 8);

    if (full_tile_m && full_tile_n && (K & (ABK - 1)) == 0) {
        /* Branchless interior fast path (covers 100% of aligned tiles). */
        device const half* a_ptr = A + baseRow * lda;
        device const half* b_ptr = B + baseCol;
        for (uint kBlock = 0; kBlock < K; kBlock += ABK) {
            if (sgid == 0) {
                tc::simdgroup_event ev[2];
                ev[0].async_copy<half>(sA, ABK, ushort2(ABK, ABM),
                                       a_ptr + kBlock, lda, ushort2(ABK, ABM));
                ev[1].async_copy<half>(sB, ABN, ushort2(ABN, ABK),
                                       b_ptr + kBlock * ldb, ldb, ushort2(ABN, ABK));
                tc::simdgroup_event::wait(2, ev);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < ABK; kk += 8) {
                simdgroup_matrix<half, 8, 8> a_frag[ATM];
                simdgroup_matrix<half, 8, 8> b_frag[ATN];
                #pragma unroll
                for (uint i = 0; i < ATM; ++i) {
                    simdgroup_load(a_frag[i], sA + (sg_r0 + i * 8) * ABK + kk, ABK);
                }
                #pragma unroll
                for (uint j = 0; j < ATN; ++j) {
                    simdgroup_load(b_frag[j], sB + kk * ABN + sg_c0 + j * 8, ABN);
                }
                #pragma unroll
                for (uint i = 0; i < ATM; ++i)
                    #pragma unroll
                    for (uint j = 0; j < ATN; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint kBlock = 0; kBlock < K; kBlock += ABK) {
            const bool full_k = (kBlock + ABK <= K);
            const bool full_a = (full_tile_m && full_k);
            const bool full_b = (full_tile_n && full_k);

            if (sgid == 0) {
                tc::simdgroup_event ev[2];
                if (full_a) {
                    ev[0].async_copy<half>(
                        sA, ABK, ushort2(ABK, ABM),
                        A + baseRow * lda + kBlock, lda, ushort2(ABK, ABM));
                }
                if (full_b) {
                    ev[1].async_copy<half>(
                        sB, ABN, ushort2(ABN, ABK),
                        B + kBlock * ldb + baseCol, ldb, ushort2(ABN, ABK));
                }
                tc::simdgroup_event::wait((full_a && full_b) ? 2 : (full_a || full_b) ? 1 : 0, ev);
            }

            if (!full_a || !full_b) {
                if (!full_a) {
                    for (uint idx = tid; idx < ABM * ABK; idx += ATHREADS) {
                        const uint row = idx / ABK;
                        const uint col = idx % ABK;
                        const uint gr = baseRow + row;
                        const uint gc = kBlock + col;
                        sA[row * ABK + col] = (gr < M && gc < K) ? A[gr * lda + gc] : half(0);
                    }
                }
                if (!full_b) {
                    for (uint idx = tid; idx < ABK * ABN; idx += ATHREADS) {
                        const uint row = idx / ABN;
                        const uint col = idx % ABN;
                        const uint gr = kBlock + row;
                        const uint gc = baseCol + col;
                        sB[row * ABN + col] = (gr < K && gc < N) ? B[gr * ldb + gc] : half(0);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < ABK; kk += 8) {
                simdgroup_matrix<half, 8, 8> a_frag[ATM];
                simdgroup_matrix<half, 8, 8> b_frag[ATN];
                #pragma unroll
                for (uint i = 0; i < ATM; ++i) {
                    simdgroup_load(a_frag[i], sA + (sg_r0 + i * 8) * ABK + kk, ABK);
                }
                #pragma unroll
                for (uint j = 0; j < ATN; ++j) {
                    simdgroup_load(b_frag[j], sB + kk * ABN + sg_c0 + j * 8, ABN);
                }
                #pragma unroll
                for (uint i = 0; i < ATM; ++i)
                    #pragma unroll
                    for (uint j = 0; j < ATN; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float scratch[AWM * AWN * 64];
    threadgroup float* slot = scratch + sgid * 64;
    const uint r0 = slid >> 3;
    const uint c0 = slid & 7;
    const uint r1 = (slid + 32) >> 3;
    const uint c1 = (slid + 32) & 7;
    for (uint i = 0; i < ATM; ++i) {
        for (uint j = 0; j < ATN; ++j) {
            simdgroup_store(acc[i][j], slot, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint gRow = baseRow + sg_r0 + i * 8;
            const uint gCol = baseCol + sg_c0 + j * 8;
            const uint Gr0 = gRow + r0;
            const uint Gc0 = gCol + c0;
            if (Gr0 < M && Gc0 < N) {
                float s = slot[slid] * alpha;
                if (beta != 0.0f) s += (float)C[Gr0 * ldc + Gc0] * beta;
                C[Gr0 * ldc + Gc0] = (half)s;
            }
            const uint Gr1 = gRow + r1;
            const uint Gc1 = gCol + c1;
            if (Gr1 < M && Gc1 < N) {
                float s = slot[slid + 32] * alpha;
                if (beta != 0.0f) s += (float)C[Gr1 * ldc + Gc1] * beta;
                C[Gr1 * ldc + Gc1] = (half)s;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* ---------------------------------------------------------------------- *
 * True overlapped double-buffered async kernel:
 *   Issues async DMA for K[k] into next_bank BEFORE computing K[k-1] from
 *   bank, and waits on the DMA event AFTER compute completes!
 * ---------------------------------------------------------------------- */
kernel void tc_gemm_f16_f32_async_db(
    device const half*  A     [[buffer(0)]],
    device const half*  B     [[buffer(1)]],
    device       half*  C     [[buffer(2)]],
    constant uint& M          [[buffer(3)]],
    constant uint& N          [[buffer(4)]],
    constant uint& K          [[buffer(5)]],
    constant float& alpha     [[buffer(6)]],
    constant float& beta      [[buffer(7)]],
    constant uint& lda        [[buffer(8)]],
    constant uint& ldb        [[buffer(9)]],
    constant uint& ldc        [[buffer(10)]],
    uint2 group_id            [[threadgroup_position_in_grid]],
    uint  sgid                [[simdgroup_index_in_threadgroup]],
    uint  slid                [[thread_index_in_simdgroup]])
{
    const uint baseRow = group_id.y * DBABM;
    const uint baseCol = group_id.x * DBABN;
    const uint sg_row = sgid / DBAWN;
    const uint sg_col = sgid % DBAWN;
    const uint tid = sgid * 32 + slid;
    const uint sg_r0 = sg_row * (DBATM * 8);
    const uint sg_c0 = sg_col * (DBATN * 8);

    /* Exactly 8.0 KB total TG memory (sA: 4 KB, sB: 4 KB); epilogue scratch
     * aliases sA[0] after the K-loop finishes so occupancy stays at 4 TG/core. */
    threadgroup half sA[2][DBABM * DBABK];
    threadgroup half sB[2][DBABK * DBABN];

    simdgroup_matrix<float, 8, 8> acc[DBATM][DBATN];
    #pragma unroll
    for (uint i = 0; i < DBATM; ++i)
        #pragma unroll
        for (uint j = 0; j < DBATN; ++j)
            acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

    const bool full_tile_m = (baseRow + DBABM <= M);
    const bool full_tile_n = (baseCol + DBABN <= N);
    const uint n_k_blocks = (K + DBABK - 1) / DBABK;

#define DB_COMPUTE_BLOCK(bank) do {                                               \
        _Pragma("unroll")                                                         \
        for (uint _kk = 0; _kk < DBABK; _kk += 8) {                               \
            simdgroup_matrix<half, 8, 8> _a_frag[DBATM];                          \
            simdgroup_matrix<half, 8, 8> _b_frag[DBATN];                          \
            _Pragma("unroll")                                                     \
            for (uint _i = 0; _i < DBATM; ++_i) {                                 \
                simdgroup_load(_a_frag[_i], sA[bank] + (sg_r0 + _i * 8) * DBABK + _kk, DBABK); \
            }                                                                     \
            _Pragma("unroll")                                                     \
            for (uint _j = 0; _j < DBATN; ++_j) {                                 \
                simdgroup_load(_b_frag[_j], sB[bank] + _kk * DBABN + sg_c0 + _j * 8, DBABN); \
            }                                                                     \
            _Pragma("unroll")                                                     \
            for (uint _i = 0; _i < DBATM; ++_i)                                   \
                _Pragma("unroll")                                                 \
                for (uint _j = 0; _j < DBATN; ++_j)                               \
                    simdgroup_multiply_accumulate(acc[_i][_j], _a_frag[_i], _b_frag[_j], acc[_i][_j]); \
        }                                                                         \
    } while (0)

    if (full_tile_m && full_tile_n && (K & (DBABK - 1)) == 0) {
        /* Branchless interior double-buffered fast path: 1 barrier per K-block. */
        device const half* a_ptr = A + baseRow * lda;
        device const half* b_ptr = B + baseCol;
        if (sgid == 0) {
            tc::simdgroup_event ev0[2];
            ev0[0].async_copy<half>(sA[0], DBABK, ushort2(DBABK, DBABM),
                                    a_ptr, lda, ushort2(DBABK, DBABM));
            ev0[1].async_copy<half>(sB[0], DBABN, ushort2(DBABN, DBABK),
                                    b_ptr, ldb, ushort2(DBABN, DBABK));
            tc::simdgroup_event::wait(2, ev0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint bank = 0;
        for (uint k = 1; k < n_k_blocks; ++k) {
            const uint next_bank = 1 - bank;
            const uint kBlock = k * DBABK;
            tc::simdgroup_event ev[2];
            if (sgid == 0) {
                ev[0].async_copy<half>(sA[next_bank], DBABK, ushort2(DBABK, DBABM),
                                       a_ptr + kBlock, lda, ushort2(DBABK, DBABM));
                ev[1].async_copy<half>(sB[next_bank], DBABN, ushort2(DBABN, DBABK),
                                       b_ptr + kBlock * ldb, ldb, ushort2(DBABN, DBABK));
            }
            DB_COMPUTE_BLOCK(bank);
            if (sgid == 0) {
                tc::simdgroup_event::wait(2, ev);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bank = next_bank;
        }
        DB_COMPUTE_BLOCK(bank);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
#define DB_ISSUE_BLOCK(kBlock, bank, ev, nEv) do {                                \
            const bool _full_k = ((kBlock) + DBABK <= K);                         \
            const bool _full_a = (full_tile_m && _full_k);                        \
            const bool _full_b = (full_tile_n && _full_k);                        \
            (nEv) = 0;                                                            \
            if (sgid == 0) {                                                      \
                if (_full_a) {                                                    \
                    (ev)[(nEv)++].async_copy<half>(                               \
                        sA[bank], DBABK, ushort2(DBABK, DBABM),                   \
                        A + baseRow * lda + (kBlock), lda, ushort2(DBABK, DBABM));\
                }                                                                 \
                if (_full_b) {                                                    \
                    (ev)[(nEv)++].async_copy<half>(                               \
                        sB[bank], DBABN, ushort2(DBABN, DBABK),                   \
                        B + (kBlock) * ldb + baseCol, ldb, ushort2(DBABN, DBABK));\
                }                                                                 \
            }                                                                     \
            if (!_full_a) {                                                       \
                for (uint _idx = tid; _idx < DBABM * DBABK; _idx += DBATHREADS) { \
                    const uint _row = _idx / DBABK;                               \
                    const uint _col = _idx % DBABK;                               \
                    const uint _gr = baseRow + _row;                              \
                    const uint _gc = (kBlock) + _col;                             \
                    sA[bank][_row * DBABK + _col] = (_gr < M && _gc < K) ? A[_gr * lda + _gc] : half(0); \
                }                                                                 \
            }                                                                     \
            if (!_full_b) {                                                       \
                for (uint _idx = tid; _idx < DBABK * DBABN; _idx += DBATHREADS) { \
                    const uint _row = _idx / DBABN;                               \
                    const uint _col = _idx % DBABN;                               \
                    const uint _gr = (kBlock) + _row;                             \
                    const uint _gc = baseCol + _col;                              \
                    sB[bank][_row * DBABN + _col] = (_gr < K && _gc < N) ? B[_gr * ldb + _gc] : half(0); \
                }                                                                 \
            }                                                                     \
        } while (0)

        tc::simdgroup_event ev[2];
        int n_ev = 0;
        DB_ISSUE_BLOCK(0, 0, ev, n_ev);
        if (sgid == 0 && n_ev > 0) tc::simdgroup_event::wait(n_ev, ev);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint bank = 0;
        for (uint k = 1; k < n_k_blocks; ++k) {
            const uint next_bank = 1 - bank;
            DB_ISSUE_BLOCK(k * DBABK, next_bank, ev, n_ev);
            DB_COMPUTE_BLOCK(bank);
            if (sgid == 0 && n_ev > 0) tc::simdgroup_event::wait(n_ev, ev);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bank = next_bank;
        }
        DB_COMPUTE_BLOCK(bank);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#undef DB_ISSUE_BLOCK
    }

#undef DB_COMPUTE_BLOCK

    /* Alias epilogue scratch onto sA[0] (1024 B <= 4096 B). */
    threadgroup float* scratch = reinterpret_cast<threadgroup float*>(sA[0]);
    threadgroup float* slot = scratch + sgid * 64;
    const uint r0 = slid >> 3;
    const uint c0 = slid & 7;
    const uint r1 = (slid + 32) >> 3;
    const uint c1 = (slid + 32) & 7;
    for (uint i = 0; i < DBATM; ++i) {
        for (uint j = 0; j < DBATN; ++j) {
            simdgroup_store(acc[i][j], slot, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint gRow = baseRow + sg_r0 + i * 8;
            const uint gCol = baseCol + sg_c0 + j * 8;
            const uint Gr0 = gRow + r0;
            const uint Gc0 = gCol + c0;
            if (Gr0 < M && Gc0 < N) {
                float s = slot[slid] * alpha;
                if (beta != 0.0f) s += (float)C[Gr0 * ldc + Gc0] * beta;
                C[Gr0 * ldc + Gc0] = (half)s;
            }
            const uint Gr1 = gRow + r1;
            const uint Gc1 = gCol + c1;
            if (Gr1 < M && Gc1 < N) {
                float s = slot[slid + 32] * alpha;
                if (beta != 0.0f) s += (float)C[Gr1 * ldc + Gc1] * beta;
                C[Gr1 * ldc + Gc1] = (half)s;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
