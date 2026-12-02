# GEMM

`tc_gemm` is tensorcore's workhorse: matrix multiply with optional
alpha/beta scaling, optional transpose flags, sync / async / batched
variants, and a dispatch that picks among hand-written Metal kernels
(`simdgroup_matrix` and async-DMA), the M5 Metal 4 TensorOps path, Apple
MPS, cuBLAS / cuSPARSELt on NVIDIA, hipBLAS on AMD, and a portable CPU
ladder (Accelerate / OpenBLAS / MKL, AMX, NEON, AVX2) based on
dtype × family × shape.

The headline v0.2.0 result: **21.22 TFLOPS (6.48 ms) FP16 at 4096³ on an
Apple M2 Ultra (Apple8)** from the 8.0 KB `BK=16` double-buffered
overlapped async-DMA kernel — ahead of Apple's own MPS FP32 GEMM on the
same machine (20.66 TFLOPS, 6.65 ms). See
[§ v0.2.0 Apple8 FP16 breakthrough](#the-v020-apple8-fp16-breakthrough).

## Surface

See [api_reference.md § GEMM](api_reference.md#gemm-gemmh) for the exact
signatures. The descriptor is:

```c
typedef struct {
    int32_t   M, N, K;
    tc_dtype_t a_dtype, b_dtype, c_dtype, accum_dtype;
    bool       transpose_a, transpose_b;
    float      alpha, beta;
    int32_t    lda, ldb, ldc;
} tc_gemm_desc;
```

Layout matches BLAS row-major. `C[M, N] = alpha * A[M, K] @ B[K, N] +
beta * C[M, N]`. Leading dims default to row-major contiguous when 0
(`lda = K`, `ldb = N`, `ldc = N`, adjusted for transposes).

The fp32 accumulator path is unconditional on every Metal kernel — we
never run with fp16 accumulation in production. fp32 accumulation is
*the* difference between "valid training kernel" and "broken kernel" at
K > 2048. (On CUDA, fp16 accumulation is available but strictly opt-in;
see [§ Knobs](#knobs).)

## Kernel variants

| Kernel source | Tile | dtype | When used |
|---|---|---|---|
| `gemm_async.metal` → `tc_gemm_f16_f32_async_db` | 64×64, **BK=16, double-buffered** | fp16 | **default for large shapes** (≥ 3072×3072, K ≥ 64) on Apple7/8 |
| `gemm_async.metal` → `tc_gemm_f16_f32_async` | 64×64, BK=32, single-buffer async | fp16 | default for medium shapes on Apple7/8 |
| `gemm_async.metal` → `tc_gemm_bf16_f32_async` | 64×64, BK=32, single-buffer async | bf16 | Apple9+ bf16 with `TC_USE_MPS_GEMM=0` |
| `gemm_async_128.metal` | 128×128 with async_copy | fp16 | opt-in via `TC_USE_ASYNC_128=1` (M, N ≥ 1024, K ≥ 256) |
| `gemm_simdgroup.metal` | 64×64, BK=32 | fp16, bf16, fp32 | sync `simdgroup_matrix` path (`TC_USE_ASYNC=0`, or transposed operands) |
| `gemm_simdgroup_128.metal` | 128×128, BK=32 | fp16, fp32 | opt-in via `TC_USE_128_TILE=1` |
| `tensorops_gemm.metal` | tile from `mpp::tensor_ops` | fp16, bf16, fp32 | M5 / Apple10 + SDK 26.0+ + `TC_ENABLE_TENSOROPS=ON` |
| `gemm_quantized_v2.metal` | M ≤ 4 GEMV | Q4_0 → fp16 | `tc_gemv_quantized` default |
| `gemm_quantized.metal` | M ≤ 4 GEMV | Q4_0/Q8_0 → fp16 | `tc_gemv_quantized` fallback (`TC_Q4_USE_V1=1`) |

The async kernels use `simdgroup_async_copy` through
`kernels/metal/metal_simdgroup_event.h`. On Xcode 16.x this is the
private `__asm("air.simdgroup_async_copy_2d.…")` form; newer toolchains
reject that spelling, so CMake gates the async sources out on macOS 26+
SDKs. The host dispatch probes the metallib with
`newFunctionWithName:` before selecting an async kernel and silently
falls through to the sync `simdgroup_matrix` path when it is absent — so
a build without the async kernels is always correct, just slower.

## The 64×64 tile

All of the Apple8-class kernels share the same output-tile geometry:

- Tile shape: 64 rows of A × 64 cols of B, drained in K-blocks.
- **4 simdgroups per threadgroup** (32 threads × 4 = 128 threads),
  arranged WM=2 × WN=2.
- Each simdgroup owns a 32×32 subtile of the 64×64 output (TM=4, TN=4 of
  8×8 `simdgroup_matrix` fragments — 16 fp32 accumulator fragments per
  simdgroup).
- K-loop: stage the A-block and B-block into threadgroup memory, then
  `simdgroup_multiply_accumulate` across the block.

Three things differ between the variants: how the block is staged
(cooperative vec4 loads vs. async DMA), how deep the K-block is
(`BK=32` vs. `BK=16`), and whether staging overlaps compute
(single-buffer vs. ping-pong double-buffer).

### Why 64×64 and not 128×128

The 32 KB threadgroup-memory budget per core on M-series caps the
working set that can be staged. The 128×128 tile is built, dispatches,
and produces correct results, but it needs 16 accumulator fragments per
simdgroup at a larger register footprint and regresses on Apple7/8
(~10 TFLOPS at 4096³ vs. 21.22 for the 64×64 async-db kernel) through
register spills. It remains opt-in rather than removed, because it is
the right starting point for cores with a bigger register file.

## The v0.2.0 Apple8 FP16 breakthrough

`tc_gemm_f16_f32_async_db` is the v0.2.0 headline kernel. Measured on
Apple M2 Ultra (76-core GPU, `family=Apple8`) at 4096×4096×4096 FP16:

| Path | Time | TFLOPS |
|---|---:|---:|
| **`tc_gemm_f16_f32_async_db` (FP16, `BK=16` double-buffered)** | **6.48 ms** | **21.22** |
| Apple MPS `MPSMatrixMultiplication` (FP32) | 6.65 ms | 20.66 |
| `tc_gemm_f16_f32_async` (FP16, `BK=32` single-buffer) | ~7.1 ms | ~19.37 |
| `tc_gemm_f16_f32` (FP16, sync vec4 loads) | ~7.9 ms | ~17.33 |
| `BK=64` async variant (tried, rejected) | — | 16.91 |

Four design decisions produce that number.

**1. True overlap, not just async staging.** The single-buffer async
kernel issues the DMA for K-block *k*, waits on it, then computes on it.
The DMA latency is only partially hidden — by whatever the compiler can
hoist above the wait. The double-buffered kernel instead issues the DMA
for K-block *k+1* into the *idle* bank **before** computing K-block *k*,
and waits on that event **after** the 32 MMAs per simdgroup have been
issued:

```
issue DMA(bank 0, k=0); wait
loop k = 1 .. nblocks-1:
    issue DMA(next_bank, k)        <- in flight
    compute 32 MMAs from bank      <- overlaps the DMA
    wait DMA(next_bank)
    barrier; swap banks
compute last block from bank
```

Only simdgroup 0 issues the DMAs and waits on the events, as in the
metal-flash-attention pattern; the other three simdgroups synchronize on
the threadgroup barrier.

**2. `BK=16`, so that both ping-pong banks fit in 8.0 KB.** This is the
crux. Double-buffering doubles the staging footprint, and threadgroup
memory per core is what sets how many threadgroups the scheduler can
keep resident:

| Config | A banks | B banks | Total TG mem | TG/core | Result |
|---|---:|---:|---:|---:|---|
| `BK=16`, 2 banks | 2 × 64×16×2 B = 4.0 KB | 2 × 16×64×2 B = 4.0 KB | **8.0 KB** | **4** | 21.22 TFLOPS |
| `BK=32`, 2 banks | 2 × 64×32×2 B = 8.0 KB | 2 × 32×64×2 B = 8.0 KB | 16.0 KB + 1.0 KB epilogue ≈ **17 KB** | **1** | occupancy collapse |
| `BK=32`, 1 bank | 4.0 KB | 4.0 KB | 8.0 KB | 4 | 19.37 TFLOPS (no overlap) |
| `BK=64`, 1 bank | 8.0 KB | 8.0 KB | 16.0 KB | 1–2 | 16.91 TFLOPS |

A `BK=32` double-buffered kernel needs ~17 KB and drops to one
threadgroup per core: with a single resident threadgroup there is no
other work to run during a stall, so the overlap it buys is worth less
than the latency hiding that multiple resident threadgroups provide.
`BK=16` keeps 4 TG/core *and* gets the overlap. Shallower K-blocks mean
more DMA issues for the same K, which is exactly what the overlap pays
for.

**3. Aliased epilogue scratch.** The epilogue drains the `simdgroup_matrix`
accumulators through threadgroup memory (4 simdgroups × 64 floats =
1.0 KB). Declaring that as a separate array would push the kernel to
9.0 KB and risk the occupancy cliff, so the epilogue reinterprets
`sA[0]` (4.0 KB, dead once the K-loop ends) as its float scratch:

```c
threadgroup float* scratch = reinterpret_cast<threadgroup float*>(sA[0]);
threadgroup float* slot    = scratch + sgid * 64;
```

Total threadgroup memory therefore stays at exactly 8.0 KB from entry to
exit.

**4. One barrier per K-block.** The interior fast path is taken when the
tile is fully in bounds and `K % BK == 0` — which is every tile of a
square aligned shape. It has no bounds tests in the inner loop, fully
unrolled `simdgroup_load` / `simdgroup_multiply_accumulate`, and exactly
one `threadgroup_barrier` per K-block instead of the two
(pre-compute and post-compute) that the general path needs. The epilogue
uses `simdgroup_barrier`, not `threadgroup_barrier`, since each
simdgroup only reads back its own 64-float slot. Ragged tiles and
unaligned K take the general path, which falls back to cooperative
scalar staging with bounds checks for the blocks the DMA cannot cover —
correctness is never traded for the fast path.

### Auto-selection

The host picks the double-buffered kernel automatically in
`lib/ops/gemm.mm`:

```
fp16 in / fp16 out / fp32 accum, no transposes,
async kernels present in the metallib,
M >= 3072 and N >= 3072 and K >= 256 and K >= 64
    -> tc_gemm_f16_f32_async_db
otherwise (async present)
    -> tc_gemm_f16_f32_async        (BK=32 single-buffer)
```

Override either way with `TC_USE_ASYNC_DB=1` (force) or
`TC_USE_ASYNC_DB=0` (never). The 3072 threshold is where there are
enough threadgroups in flight for the deeper pipeline to pay for its
extra DMA issues; below it the `BK=32` single-buffer kernel is faster.

### Reproduce it

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DTC_BUILD_BENCH=ON
cmake --build build -j

# full sweep, 256..4096, fp16 + fp32, prints backend per cell
./build/bench/bench_gemm

# just the headline cell
TC_BENCH_DTYPES=f16 TC_BENCH_SIZES=4096 ./build/bench/bench_gemm

# A/B the three fp16 paths at 4096^3
TC_BENCH_DTYPES=f16 TC_BENCH_SIZES=4096 TC_USE_ASYNC_DB=1 ./build/bench/bench_gemm
TC_BENCH_DTYPES=f16 TC_BENCH_SIZES=4096 TC_USE_ASYNC_DB=0 ./build/bench/bench_gemm
TC_BENCH_DTYPES=f16 TC_BENCH_SIZES=4096 TC_USE_ASYNC=0    ./build/bench/bench_gemm

# versus Apple MPS on the same shape
TC_BENCH_DTYPES=f16 TC_BENCH_SIZES=4096 TC_USE_MPS_GEMM=1 ./build/bench/bench_gemm

# confirm which kernel was actually selected
TC_TRACE=1 ./build/bench/bench_gemm 2>&1 | grep 'trace op=tc_gemm'
```

`TC_TRACE=1` prints one line per dispatch:

```
[tensorcore] trace op=tc_gemm kernel=tc_gemm_f16_f32_async_db async_copy=yes
```

`tc_last_backend()` reports the backend family (`TC_BACKEND_SIMDGROUP_MATRIX`,
`TC_BACKEND_MPS`, `TC_BACKEND_TENSOROPS_M5`, `TC_BACKEND_CUDA`,
`TC_BACKEND_HIP`, `TC_BACKEND_ACCELERATE_CPU`).

### Measured Apple M2 Ultra sweep

| Shape | dtype | Time | TFLOPS | Path |
|---|---|---:|---:|---|
| 1024³ | F16 | 0.45 ms | 4.80 | `async` (BK=32) |
| 2048³ | F16 | 1.54 ms | 11.19 | `async` (BK=32) |
| **4096³** | **F16** | **6.48 ms** | **21.22** | **`async_db` (BK=16)** |
| 1024³ | F32 | 1.47 ms | 1.46 | MPS |
| 2048³ | F32 | 7.61 ms | 2.26 | MPS |
| 4096³ | F32 | 55.89 ms | 2.46 | MPS |

Full table, methodology, and the ±5% reproduction envelope:
[benchmarks.md](benchmarks.md).

## Medium shapes: BK=32 single-buffer async

`tc_gemm_f16_f32_async` (and the bf16 twin) is the medium-shape default.
Per K-block, simdgroup 0 issues two `async_copy` events — a 64×32 A-block
and a 32×64 B-block, 8.0 KB total — waits on both, and all four
simdgroups then run 4 × (4 `simdgroup_load` of A + 4 of B + 16 MMAs) to
drain BK=32. Like the double-buffered kernel it has a branchless
interior fast path (full tile and `K % 32 == 0`) and a bounds-checked
general path; the fp16 epilogue is the same two-element-per-lane
`simdgroup_barrier` drain.

This path is worth ~12% over the sync vec4 kernel (17.33 → 19.37 TFLOPS
at 4096³) and is enabled by default. `TC_USE_ASYNC=0` reverts to
`gemm_simdgroup.metal` — useful when chasing a regression or on a
toolchain where the async kernels were gated out.

`BK=64` was measured and rejected: it doubles arithmetic intensity but
needs 16 KB of staging, and the occupancy loss costs more than the reuse
gains (16.91 vs. 19.37 TFLOPS). The constant in
`kernels/metal/gemm_async.metal` carries that note so the experiment is
not silently repeated.

## The simdgroup_matrix sync path

`gemm_simdgroup.metal` is the portable baseline: cooperative vec4 loads
into threadgroup memory, a `threadgroup_barrier`, then the same WM=2 ×
WN=2 / TM=4 × TN=4 MMA schedule. It covers fp16, bf16, and fp32, serves
**every transposed call** (the async kernels are selected only when both
transpose flags are clear), and is the fallback whenever the async
kernels are missing from the metallib. It is correct everywhere Apple7+
is correct, and it is what you should benchmark against when adding a
new kernel.

## The TensorOps M5 path

On Apple10 silicon (M5) with SDK 26.0+ and `TC_ENABLE_TENSOROPS=ON`, the
dispatch can route to `mpp::tensor_ops::matmul2d` via
`MTL4MachineLearningCommandEncoder`. Apple reports up to 4× at
small-shape inference on the M5 neural accelerators.

`lib/tensorops/tensorops_m5.mm` is the host glue;
`kernels/metal/tensorops_gemm.metal` is the kernel. The gate is
deliberately narrow: `supports_tensorops_m5` (Apple10 **and** SDK 26.0+
**and** Metal 4 runtime support), `alpha == 1`, `beta == 0`, no
transposes, and default row-major leading dimensions. Anything else
falls through to `simdgroup_matrix` or MPS. The attempt returns
`TC_ERR_UNSUPPORTED_*` rather than failing the call, so a binary built
with SDK 26 runs unchanged on Apple8/Apple9.

`tensorops_flash_attention.metal` is the same encoder path applied to
attention — see [attention.md](attention.md).

Apple-family rules are centralized in
[family_gating.md](family_gating.md). In short: **M4 = Apple9**,
**M5 = Apple10**, **Apple11 is reserved** (retained for ABI
compatibility, no current public Metal family mapping), and **int8 GEMM
goes through MPS on every family** because the public MSL
`simdgroup_matrix` element types are `half`, `bfloat`, and `float` only.

Apple M5 (Apple10 Metal 4 TensorOps) qualification requires a dedicated
run on that hardware and is listed as pending in
[releases/0.2.0.md](releases/0.2.0.md).

## CUDA: cuBLAS and 2:4 structured sparsity

With `-DTC_ENABLE_CUDA=ON`, `tc_gemm` routes to cuBLAS
(`lib/cuda/gemm.cpp`): `cublasSgemm` / `cublasGemmEx` with
`CUBLAS_GEMM_DEFAULT_TENSOR_OP` and `CUBLAS_TENSOR_OP_MATH`. The
row-major C ABI is mapped to column-major cuBLAS with the standard
`C^T = B^T A^T` trick (swap M/N, swap A/B, flip transposes) — no host
transpose pass and no CPU bounce. fp16 inputs accumulate in fp32 by
default; `TC_CUDA_FP16_ACCUM=1` switches the cuBLAS compute type to fp16
for roughly 2× tensor-core throughput on Ampere (~142 vs. ~71 TFLOPS) at
the cost of numerical range. Leave it off for training.

`lib/cuda/sparse_gemm.cpp` adds N:M (2:4) structured-sparse GEMM through
cuSPARSELt, which runs on sparse tensor cores at up to 2× the dense
fp16/bf16 rate. Three public calls
([sparse_gemm.h](../include/tensorcore/sparse_gemm.h)):

| Call | Role |
|---|---|
| `tc_sparse_24_prune` | apply the 2:4 mask in place to a dense fp16/fp32 weight matrix (always available, CPU or GPU) |
| `tc_sparse_24_check` | verify each 4-block along K has ≤ 2 non-zeros, i.e. that cuSPARSELt will accept the operand |
| `tc_sparse_24_gemm` | fp16 / bf16 GEMM with a pre-pruned B |
| `tc_sparse_24_available` | whether the real cuSPARSELt path is compiled in and the handle initialized |

The compute path is: initialize a per-process `cusparseLtHandle_t`,
describe A and C dense and B structured, build the matmul plan, query
`cusparseLtSpMMACompressedSize`, compress B with
`cusparseLtSpMMACompress` into cuSPARSELt's packed format (4 indices +
2 values per block), allocate the workspace, then `cusparseLtMatmul`.
Constraints: K must be a multiple of 4 (the 2:4 pattern needs 4-blocks
along K), and M and N should be multiples of 16 for best performance.

Build gate: `TC_ENABLE_CUDA=ON` **and** `cusparseLt.h` +
`libcusparseLt` discoverable, which defines `TC_ENABLE_CUSPARSELT=1`.
Without cuSPARSELt, `tc_sparse_24_gemm` still runs a dense reference
that ignores the compression, so caller portability tests pass
everywhere; `tc_sparse_24_available()` tells you which you got.

CUDA qualification for v0.2.0 — full Release CTest suite, 45/45 PASS on
each — was run on physical **A100-SXM4-40GB (`sm_80`, CUDA 12.9.41)**,
**GeForce RTX 3090 (`sm_86`, CUDA 12.4.131)**, **H100 80GB HBM3
(`sm_90`, CUDA 12.9.41)**, and **RTX PRO 6000 Blackwell Server Edition
(`sm_120`, CUDA 12.9.41)**. Receipts in
[releases/0.2.0.md](releases/0.2.0.md); cross-backend comparison in
[cuda_comparison.md](cuda_comparison.md).

```sh
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DTC_ENABLE_CUDA=ON \
      -DTC_ENABLE_METAL=OFF -DTC_BUILD_BENCH=ON
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
./build-cuda/bench/bench_gemm
```

AMD ROCm/HIP routes to hipBLAS (`lib/hip/`) on the same dispatch slot;
physical HIP qualification (`scripts/ci_amd_smoke.sh`) is pending a
dedicated host. See [amd_hip_first_run.md](amd_hip_first_run.md).

## Portable CPU backend

With `-DTC_ENABLE_METAL=OFF` (and no CUDA/HIP), GEMM runs on the
portable CPU ladder in `lib/ops/gemm_cpu*.cpp`:

| Path | Source | Availability |
|---|---|---|
| Apple AMX matrix coprocessor | `gemm_cpu_amx.cpp` | Apple Silicon, opt-in `TC_USE_AMX_GEMM=1`, fp32 |
| ARM NEON micro-kernel | `gemm_cpu_neon.cpp` | aarch64 / arm64, opt-in `TC_USE_NEON_GEMM=1`, fp32 |
| x86 AVX2 + FMA micro-kernel | `gemm_cpu_avx2.cpp` | x86_64 with `-mavx2 -mfma` (or `/arch:AVX2`), opt-in `TC_USE_AVX2_GEMM=1`, fp32 |
| CBLAS | `gemm_cpu.cpp` | default when `TC_HAS_CBLAS` — Accelerate on macOS, Intel MKL if installed, else OpenBLAS / Netlib via `find_package(BLAS)`; covers fp32, and fp16 / bf16 by up-convert through `cblas_sgemm` |
| Triple-loop reference | `gemm_cpu.cpp` | always; correctness-first, ~1 GFLOPS |

The SIMD micro-kernels are opt-in and *advisory*: each exposes an
`_available()` probe and returns non-zero if it declines the shape, in
which case the dispatcher falls through to the next rung. So
`TC_USE_AMX_GEMM=1` on a shape AMX will not take quietly becomes a NEON
or CBLAS call rather than an error.

CMake reports which rung you got at configure time:

```
-- tensorcore: CBLAS via Accelerate                      (macOS)
-- tensorcore: CBLAS via Intel MKL (/usr/lib/.../libmkl_rt.so)
-- tensorcore: CBLAS via system BLAS (OpenBLAS ...)      (Linux)
-- tensorcore: no CBLAS found; CPU GEMM uses the triple-loop reference (<=1 GFLOPS)
```

Reproduce:

```sh
cmake -B build-cpu -DTC_ENABLE_METAL=OFF -DTC_BUILD_BENCH=ON \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j
OPENBLAS_NUM_THREADS=44 TC_BENCH_DTYPES=f32 TC_BENCH_SIZES=1024,2048,4096 \
  TC_BENCH_WARMUP=1 TC_BENCH_ITERS=3 ./build-cpu/bench/bench_gemm
```

Measured CPU numbers (including the dual-socket 88-core Xeon E5-2699 v4
OpenBLAS sweep: 1.34 TFLOPS fp32 at 4096³ on 44 threads, 1455× the
reference at 1024³) live in
[benchmarks.md § Portable CPU backend](benchmarks.md#portable-cpu-backend).
Native Windows 11 (MSYS2 UCRT64 GCC/Ninja) passes 41/41 Release CTest on
this backend.

## Async, batched, and streams

```c
tc_stream* s; tc_stream_create(ctx, &s);
tc_gemm_async(ctx, &d, A, B, C, s);
tc_gemm_async(ctx, &d, A, B, D, s);     /* pipelined */
tc_stream_sync(s);
```

The stream holds a pending `MTLCommandBuffer` across dispatches; only
`tc_stream_sync` commits and waits. For inference this saves the
command-buffer round trip between layers — the bench's async-batched
Q4_0 GEMV path on the synthetic 7B decode shape reaches **186 tok/s at
632 GB/s effective bandwidth (~79% of LPDDR5 peak)** on M2 Ultra. See
[benchmarks.md](benchmarks.md) and [quantized.md](quantized.md).

For batched same-shape GEMM with elementwise strides, use
`tc_gemm_batched`:

```c
tc_gemm_batched_desc bd = { .base = d, .batch = 32,
                            .stride_a = M*K, .stride_b = K*N, .stride_c = M*N };
tc_gemm_batched(ctx, &bd, A, B, C);
```

Internally this issues 32 dispatches against the same pipeline state
with buffer offsets; the per-batch command-buffer amortization makes it
faster than 32 separate `tc_gemm` calls. PyTorch users get `bmm`,
`addmm`, and `baddbmm` autograd ops over this surface
(`bindings/pytorch/`).

## Dispatch ladder

`tc_gemm` resolves in this order. `tc_last_backend()` reports which row
matched, and `TC_TRACE=1` names the exact kernel.

```
Apple10 (M5) + SDK 26 + TensorOps + alpha=1,beta=0, no transpose, default lds
                        -> mpp::tensor_ops::matmul2d   (TC_BACKEND_TENSOROPS_M5)
any family, fp32        -> MPS                         (TC_BACKEND_MPS)   [3-8x win]
Apple9+ (M3/M4), fp16 or bf16
                        -> MPS                         (TC_BACKEND_MPS)
Apple7/8, fp16, no transpose, M,N >= 3072, K >= 256
                        -> tc_gemm_f16_f32_async_db    (TC_BACKEND_SIMDGROUP_MATRIX)
Apple7/8, fp16, no transpose
                        -> tc_gemm_f16_f32_async       (TC_BACKEND_SIMDGROUP_MATRIX)
Apple7+, fp16/fp32 otherwise, or any transposed call
                        -> gemm_simdgroup.metal        (TC_BACKEND_SIMDGROUP_MATRIX)
Apple9+, bf16 (with TC_USE_MPS_GEMM=0)
                        -> tc_gemm_bf16_f32_async / sync
Apple7/8, bf16          -> fp32-cast fallback via tc_gemm
any family, int8        -> MPS i8->fp32->i32 correctness path (TC_BACKEND_MPS)
unsupported dtype, pipeline build failure, or odd shape
                        -> MPSMatrix                   (TC_BACKEND_MPS)
all GPU paths failed    -> cblas_sgemm / micro-kernels  (TC_BACKEND_ACCELERATE_CPU)
CUDA init success       -> cuBLAS / cuSPARSELt          (TC_BACKEND_CUDA)
HIP init success        -> hipBLAS                      (TC_BACKEND_HIP)
```

Two things are worth calling out. **fp32 always goes to MPS** on Apple
silicon — Apple's fp32 GEMM is 3-8× our simdgroup fp32 kernel, and we
would rather ship their number than ours. And **fp16/bf16 goes to MPS on
Apple9+**, because our kernels are tuned for M2 Ultra's 76 cores and
underperform Apple's blessed tuning on a 10-core M4; the Apple7/8 FP16
kernels are the ones that beat MPS. `TC_USE_MPS_GEMM=0` forces our
kernel on any family for A/B work, and `TC_USE_MPS_GEMM=1` forces MPS.

## Transposes

The transpose flags are honored by reading the operand with swapped
strides inside the kernel — no separate transpose pass. This is a
function constant, and the pipeline cache stores four variants
(NN / NT / TN / TT) per dtype, keyed `name:ta=<0|1>:tb=<0|1>`. The async
kernels are NN-only by construction, so a transposed fp16 call lands on
`gemm_simdgroup.metal`; if you are chasing the 21 TFLOPS number, pass
untransposed operands.

## Numerical guarantees

| dtype | Guarantee | Validated by |
|---|---|---|
| fp32 | bit-exact against `cblas_sgemm` | `tests/test_gemm_f32.c` |
| fp16 | rms_scaled error ≤ 5e-3 vs fp64 reference | `tests/test_gemm_f16.c` |
| bf16 | rms_scaled error ≤ 3e-3 vs fp64 reference (fallback) | `tests/test_gemm_bf16.c` |
| int8 | bit-exact i32 results for the exercised contiguous and padded/transpose matrices | `tests/test_gemm_i8.c` |

`rms_scaled` is `||y - yref|| / (||yref|| + ε)`. Per-cell relative error
isn't meaningful for matmul outputs that can be near zero.

The double-buffered kernel is covered by the same `test_gemm_f16.c`
tolerances, at shapes on both sides of the 3072 auto-selection threshold
and at ragged / unaligned-K shapes that force the general path. Broader
numerics discussion: [numerics.md](numerics.md).

Cross-stack parity for v0.2.0: 3-step PyTorch-MPS mixed-precision
transformer block at `loss rel_rms = 2.66e-5`, and Moonlab's
`quantum_simulator` `tensorcore_bridge` at 0 failures.

## Knobs

Every flag is read from the environment at dispatch time unless marked
CMake.

| Env / flag | Effect |
|---|---|
| `TC_USE_ASYNC=0` | disable the async-DMA kernels; use `gemm_simdgroup.metal` (default: async on) |
| `TC_USE_ASYNC_DB=1` / `=0` | force / forbid the 8.0 KB `BK=16` double-buffered fp16 kernel (default: auto at ≥ 3072×3072, K ≥ 256) |
| `TC_USE_ASYNC_128=1` | use the 128×128 async fp16 kernel when M, N ≥ 1024 and K ≥ 256 |
| `TC_USE_128_TILE=1` | use the 128×128 sync tile (still regresses on Apple7/8 register pressure) |
| `TC_USE_MPS_GEMM=1` / `=0` | force MPS / force our kernel, overriding the family policy |
| `TC_CUDA_FP16_ACCUM=1` | cuBLAS fp16 compute type — ~2× Ampere tensor-core throughput, reduced range. Off by default; do not use for training |
| `TC_USE_AMX_GEMM=1` | try the Apple AMX fp32 CPU micro-kernel first |
| `TC_USE_NEON_GEMM=1` | try the NEON fp32 CPU micro-kernel first |
| `TC_USE_AVX2_GEMM=1` | try the AVX2+FMA fp32 CPU micro-kernel first |
| `TC_TRACE=1` | print `op=`, `kernel=`, `async_copy=` per dispatch to stderr |
| `TC_METALLIB=<path>` | override the metallib search; useful for non-standard install layouts |
| `TC_BENCH_SIZES=<csv>` | bench only these square sizes |
| `TC_BENCH_DTYPES=<csv>` | bench only these dtypes (`f16`, `bf16`, `f32`) |
| `TC_BENCH_WARMUP`, `TC_BENCH_ITERS` | bench warmup / measured iteration counts |
| `TC_ENABLE_TENSOROPS=ON` (CMake) | compile the M5 TensorOps path (default ON; no effect without SDK 26.0+ and Apple10 runtime) |
| `TC_ENABLE_CUDA=ON` (CMake) | compile cuBLAS, and cuSPARSELt when discoverable (`TC_ENABLE_CUSPARSELT=1`) |
| `TC_ENABLE_METAL=OFF` (CMake) | build the portable CPU backend |

### Autotune

There is no persistent offline autotuner in v0.2.0, and the doc does not
claim one. Kernel selection is a deterministic shape/dtype/family
heuristic plus the runtime function probe described above — the same
inputs always select the same kernel, which is what makes the benchmark
table reproducible and a regression bisectable. The M5 TensorOps path is
the one place where a first-call measurement can decide between
`tensor_ops` and `simdgroup_matrix`. If you want to tune for your own
hardware, sweep the flags in the table above with `bench_gemm` and pin
the winner in your application's environment; the thresholds in
`kernel_for()` in `lib/ops/gemm.mm` are the ones to change if you want a
different default.

## Adding a new GEMM kernel

Walkthrough in [CONTRIBUTING.md](../CONTRIBUTING.md) and
[extending.md](extending.md). Short version:

1. Write the `.metal` kernel in `kernels/metal/`. Use `simdgroup_matrix`
   for matmul-shaped work and function constants for static switches.
   Budget threadgroup memory against occupancy *first* — the v0.2.0 win
   came from that arithmetic, not from a cleverer inner loop.
2. Add it to `TC_METAL_SOURCES` in `CMakeLists.txt`, minding the SDK
   gates if you use `simdgroup_async_copy`.
3. Encode the dispatch in `lib/ops/gemm.mm`. Probe the function with
   `newFunctionWithName:` before selecting it, pick a unique
   pipeline-cache key, and call
   `tc_record_dispatch(..., TC_BACKEND_..., status)`.
4. Write a correctness test (`tests/test_gemm_*.c`) against an fp64
   reference. Use `rms_scaled` for fp16/bf16, bit-exact for fp32 and
   int8, and include ragged and unaligned-K shapes so the general path
   is exercised, not just the fast path.
5. Bench it (`bench/bench_gemm.c` — add the shape if needed) and A/B it
   against the current default with an env override rather than by
   editing the heuristic.
6. Update [benchmarks.md](benchmarks.md), this page, and the changelog.
