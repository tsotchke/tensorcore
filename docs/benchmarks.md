# Benchmarks

Reference points come from the public literature, namely Apple's
reported peaks, MLX on equivalent hardware, llama.cpp, and the
metal-flash-attention project.

The numbers below were taken on **Apple M2 Ultra (76-core GPU, 144 GB
working set)** with `[tensorcore] family=Apple8 bf16_sg=no i8_sg=no
tensorops_m5=no`, which is the simdgroup_matrix path without Metal 4.
The library binary is the same one tested by `ctest --test-dir build`,
and the numbers reproduce inside ±5%.

## GEMM, square shapes (`v0.2.0` measured on Apple M2 Ultra)

| Shape | dtype | Time | TFLOPS | Backend |
|---|---|---:|---:|---|
| 256³ | F16 | 0.28 ms | 0.12 | simdgroup_matrix |
| 512³ | F16 | 0.33 ms | 0.82 | simdgroup_matrix |
| 1024³ | F16 | 0.45 ms | 4.80 | simdgroup_matrix |
| 2048³ | F16 | 1.54 ms | 11.19 | simdgroup_matrix |
| **4096³** | **F16** | **6.48 ms** | **21.22** | **async_db (`BK=16`), against Apple MPS FP32 at `20.66 TFLOPS / 6.65 ms` on the same shape** |
| 256³ | F32 | 0.38 ms | 0.09 | simdgroup_matrix |
| 512³ | F32 | 0.48 ms | 0.56 | simdgroup_matrix |
| 1024³ | F32 | 1.47 ms | 1.46 | simdgroup_matrix |
| 2048³ | F32 | 7.61 ms | 2.26 | simdgroup_matrix |
| **4096³** | **F32** | **55.89 ms** | **2.46** | simdgroup_matrix |

## Apple M5 Pro (`Apple10`, Metal 4 `mpp::tensor_ops`)

The measurements below were collected on a bare-metal **Apple M5 Pro (16-core GPU, 24 GB unified memory, 18,186 MB recommended working set, macOS 27.0, Xcode 27.2, Metal Toolchain 27B47)** with `[tensorcore] family=Apple10 bf16_sg=yes i8_sg=no tensorops_m5=yes` on the same release binary that passed `58/58` Metal 4 CTest targets. Reference Apple MPS baselines measured on the same machine at `4096³` are **`21.38 TFLOPS` (`6.43 ms`)** for FP16 and **`5.94 TFLOPS` (`23.14 ms`)** for FP32.

### GEMM on Apple M5 Pro (`tensorops_m5`, L2-swizzled `128×64` F16/BF16 & `64×64` F32)

| Shape | dtype | Time | TFLOPS | Backend |
|---|---|---:|---:|---|
| 1024³ | F16 | 0.96 ms | 2.23 | tensorops_m5 |
| 2048³ | F16 | 2.14 ms | 8.04 | tensorops_m5 |
| **4096³** | **F16** | **5.81 ms** | **23.66** | **tensorops_m5 (`128×64` L2-swizzled, `+10.7%` over Apple MPS FP16 `21.38 TFLOPS`)** |
| 1024³ | BF16 | 0.24 ms | 9.10 | tensorops_m5 |
| 2048³ | BF16 | 1.58 ms | 10.87 | tensorops_m5 |
| **4096³** | **BF16** | **5.48 ms** | **25.10** | **tensorops_m5 (`128×64` L2-swizzled, `+17.4%` over Apple MPS FP16 `21.38 TFLOPS`)** |
| 1024³ | F32 | 0.49 ms | 4.41 | tensorops_m5 |
| 2048³ | F32 | 2.93 ms | 5.86 | tensorops_m5 |
| **4096³** | **F32** | **22.18 ms** | **6.20** | **tensorops_m5 (`64×64` L2-swizzled, ahead of Apple MPS FP32 `5.94 TFLOPS`)** |

### FlashAttention-2 and 7B Q4_0 decode on Apple M5 Pro

- **Metal 4 `tensorops_m5` FlashAttention-2 forward (`F16`, `D=64`, causal, `Br=Bc=64`, register `cooperative_tensor<float>` `O_acc`):** `1 × 16 × 4096 × 64` completed in **`4.19 ms` (`16.38 TFLOPS`)**, and `1 × 32 × 4096 × 64` completed in **`8.03 ms` (`17.11 TFLOPS`)**, a **`2.05×` speedup** over the `simdgroup_matrix` path (`16.47 ms` / `8.35 TFLOPS`) on the same device.
- **7B Q4_0 decode (`32` layers, `3.39 GB` weights, pure GEMV):** `81.8 tok/s` (`12.23 ms/tok`), sustaining **`277.5 GB/s`** of weight bandwidth across 20 tokens × 5 repeats.

## Portable CPU backend

The portable CPU backend delegates fp32 and fp16 GEMM to CBLAS when
available (Accelerate on macOS, OpenBLAS / MKL / Netlib on Linux). With
CBLAS, throughput is comparable to calling the host BLAS directly;
without it, the triple-loop reference still runs at about 1 GFLOPS,
which is correctness-first. The selection is detected at CMake time:

```
-- tensorcore: CBLAS via Accelerate                 (on macOS)
-- tensorcore: CBLAS via system BLAS (OpenBLAS ...)  (on Linux with OpenBLAS)
-- tensorcore: no CBLAS found; CPU GEMM uses the triple-loop reference
```

Build:

```sh
cmake -B build-cpu -DTC_ENABLE_METAL=OFF -DTC_BUILD_BENCH=ON
cmake --build build-cpu -j
OPENBLAS_NUM_THREADS=44 TC_BENCH_DTYPES=f32 TC_BENCH_SIZES=1024,2048,4096 \
  TC_BENCH_WARMUP=1 TC_BENCH_ITERS=3 ./build-cpu/bench/bench_gemm
```

### Measured on a dual-socket 88-core Xeon E5-2699 v4 with OpenBLAS

| Shape | dtype | Threads | Time | Throughput | vs reference |
|---|---|---:|---:|---:|---:|
| 1024³ | F32 | 1 (OpenBLAS) | 28.5 ms | **80 GFLOPS** | 120× |
| 1024³ | F32 | 44 (1 socket) | 2.23 ms | **0.96 TFLOPS** | **1455×** |
| 2048³ | F32 | 44 (1 socket) | 14.26 ms | **1.20 TFLOPS** | — |
| 4096³ | F32 | 44 (1 socket) | 102.75 ms | **1.34 TFLOPS** | — |

For comparison, M2 Ultra GPU fp32 at 4096³ is 2.46 TFLOPS, so the
dual-socket Xeon through tensorcore reaches about 55% of M2 Ultra's fp32
throughput at that shape.

NUMA pinning affects the result, and 44 threads on one socket is the
best configuration measured on these dual-socket Xeon hosts. Running 88
threads across both sockets degrades throughput through cross-socket
cache traffic. Use `OPENBLAS_NUM_THREADS=44` or
`numactl --cpunodebind=0 --membind=0` for strict pinning.

fp16 GEMM currently goes through a dequant -> sgemm -> requant path. The
dequant and requant passes use thread-local fp32 scratch and OpenMP when
available, although the path remains bounded by conversion bandwidth
rather than by the host BLAS peak.

The CPU build reports `family=Apple0` (= `TC_FAMILY_UNKNOWN`) and
`device=portable-cpu`, which is documented behavior rather than a
misfire. See [family_gating.md](family_gating.md).

Reference points:
- MLX on M3 Max: about 13.3 TFLOPS fp16 (philipturner/metal-benchmarks).
- Apple MPS FP32 on M2 Ultra at `4096³`: `20.66 TFLOPS` (`6.65 ms`).
- M2 Ultra fp16 theoretical peak: about 27 TFLOPS at 76 cores × 1.4 GHz.
- H100 fp16 tensor-core peak: about 1500 TFLOPS per chip, not per watt.

In `v0.2.0`, the 8.0 KB `BK=16` double-buffered overlapped async-DMA
kernel (`tc_gemm_f16_f32_async_db`) exceeds the 20 TFLOPS target at
**21.22 TFLOPS (`6.48 ms`)** at 4096³ fp16 on M2 Ultra, which is about
78.6% of the 27 TFLOPS theoretical peak and above the Apple MPS FP32
figure of 20.66 TFLOPS on the same shape.

Small-shape numbers at 256 and 512 are dominated by warmup and dispatch
overhead, so 1024 and above is the load-bearing data. The async batched
stream amortizes small-shape dispatch overhead; see the inference
numbers below.

## FlashAttention-2 forward (`v0.2.0` measured on Apple M2 Ultra)

| Shape (B × H × S × D, causal=1) | dtype | `v0.1` Time | `v0.2.0` Time | Speedup | Accuracy (`mlx_rel_rms`) |
|---|---|---:|---:|---:|---:|
| **1 × 32 × 4096 × 64** | **F16** | 19.70 ms | **7.23 ms** | **2.73×** | `2.60e-4` |
| **1 × 32 × 4096 × 128** | **F16** | 41.00 ms | **12.87 ms** | **3.19×** | `2.62e-4` |

Baseline smaller-shape sweep at `D=64`:

| Shape (B × H × S × D, causal=1) | dtype | Time | TFLOPS | Backend |
|---|---|---:|---:|---|
| 1 × 8 × 512 × 64 | F16 | 0.62 ms | 0.87 | simdgroup_matrix |
| 1 × 8 × 1024 × 64 | F16 | 1.05 ms | 2.04 | simdgroup_matrix |
| 1 × 8 × 2048 × 64 | F16 | 2.25 ms | 3.82 | simdgroup_matrix |
| 1 × 16 × 2048 × 64 | F16 | 3.27 ms | 5.26 | simdgroup_matrix |
| 1 × 16 × 4096 × 64 | F16 | 10.55 ms | 6.51 | simdgroup_matrix |
| **1 × 32 × 4096 × 64** | **F16** | **19.43 ms** | **7.07** | simdgroup_matrix |

Apple's `metal-flash-attention` (MFA) project reports about 9-10 TFLOPS
at the same D=64 shape from a fully hand-tuned kernel. The v0.2 kernel
narrows that gap using their patterns, specifically Br=64 at D=128 via
aliased threadgroup memory and K-block early exit.

D=128 enters `bench/bench_attention.c` once the v0.2 D=128 tile retune
is complete. The D=128 kernel is correctness-validated today, although
the throughput-tuned configuration exists only for D=64.

## Quantized inference, synthetic 7B Q4_0 decode (measured)

```
hidden=4096 heads=32 head_dim=128 mlp_dim=11008 layers=32
Q4_0 weight footprint per token: ~3.39 GB
```

| Mode | tok/s | GB/s effective | % of theoretical bw |
|---|---:|---:|---:|
| **async batched stream** | **186.3** | **632.2** | **~79%** |

llama.cpp on M2 Ultra reports about 55-65 tok/s at the same shape. The
theoretical ceiling on M2 Ultra LPDDR5 at about 800 GB/s is about 220
tok/s, so the async-batched harness at 186.3 tok/s is at about 85% of
that token-rate ceiling and about 79% of the bandwidth ceiling, which is
3 to 3.5× the llama.cpp figure on pure Q4_0 GEMV throughput.

The bench measures Q4_0 GEMV only, excluding attention, softmax, RoPE,
and RMSnorm, so end-to-end inference will land lower. The comparison to
llama.cpp at this scope covers the GEMV core alone, and the rest of the
decode loop is still integration work.

Bench: `bench/bench_inference_7b.c`. It does not load a real model;
instead it allocates random Q4_0 weights at the 7B llama shape
(32 layers × hidden=4096 × mlp=11008) and times the per-token GEMV work
across 20 tokens × 5 repeats.

## How to reproduce

### Build

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### Smoke + correctness

```sh
ctest --test-dir build --output-on-failure
```

31 of 31 should pass on Apple M2 Ultra in roughly 5-15 s. The default
CTest suite is 27 library and package tests plus four executable example
smokes:

```
test_device, test_gemm_f32, test_gemm_f16, test_gemm_bf16, test_gemm_i8
test_attention_correctness, test_attention_backward, test_training_kernels
test_transformer_block, test_e2e_training, test_conv2d
test_distributed_ring, test_quantized, test_fused_norm_gemv
test_distributed_ring_fork, test_gguf, test_tensorops_select
test_tensorops_runtime, test_diloco, test_sparse_compress
test_gloo_fork, test_diloco_gloo_fork, test_diloco_sparse_fork
test_gloo_ring_fork, test_checkpoint, test_buffer_pool, python_basic
example_decode_step, example_training_step, example_mesh_training_demo
example_mesh_training_demo_checkpoint

100% tests passed, 0 tests failed out of 31
```

### GEMM TFLOPS

```sh
./build/bench/bench_gemm
```

Sweeps 256 to 4096 across fp16 and fp32 and prints median throughput
plus backend. GPU-scale results print as TFLOPS, while tiny or CPU-scale
results print as GFLOPS. This reproduces the table above inside ±5%.

Use the same binary for bounded smoke or CPU runs:

```sh
TC_BENCH_DTYPES=f32 TC_BENCH_SIZES=256,512 TC_BENCH_WARMUP=1 TC_BENCH_ITERS=3 \
  ./build/bench/bench_gemm
```

### Attention TFLOPS

```sh
./build/bench/bench_attention
```

Sweeps common transformer shapes at D=64 fp16 with causal masking, batch
of 1, and head counts {8, 16, 32}. Prints median TFLOPS.

### Inference (synthetic Q4_0 7B)

```sh
./build/bench/bench_inference_7b
```

Prints token-rate and effective-bandwidth numbers. The current default
uses the async-batched stream path, and sync-per-call is the fallback
when no stream is supplied.

### The 128×128 tile

```sh
TC_USE_128_TILE=1 ./build/bench/bench_gemm
```

On v0.1 this regresses to about 10 TFLOPS at 4096³ on M2 Ultra, against
about 18 TFLOPS for the 64×64 tile in the same release. v0.2 retunes it.

### The older Q4_0 kernel

```sh
TC_Q4_USE_V1=1 ./build/bench/bench_inference_7b
```

This compares against the v0.1.6+ default
(`gemm_quantized_v2.metal`). The v1 kernel assigns one simdgroup per
output cell; v2 packs more output cells per simdgroup.

## How the numbers are taken

All bench harnesses follow the same pattern.

1. Allocate inputs once and fill with non-zero data. The values do not
   affect timing; the goal is predictable memory traffic.
2. Warmup of 3 calls, which lets the pipeline cache and buffer pool
   stabilize.
3. Measure 10-20 calls timed with `clock_gettime(CLOCK_MONOTONIC)`
   between sync points.
4. Report median time and derive TFLOPS as `2 * M * N * K / time`,
   counting one multiply-add as 2 FLOPs.

The inference bench differs, running 20 tokens × 5 repeats × 32 layers
with all GEMVs batched into a single stream and the sync at the end of
the 20-token sequence. This matches the loop a decode runtime would
execute, excluding attention and norms.

## Per-watt comparison

| Workload | M3 Max | H100 | Ratio |
|---|---|---|---|
| 7B fp16 llama decode | ~50-80 tok/s @ ~30 W | similar tok/s @ ~350 W | **~5-10× tokens / joule** |
| Idle power | ~5 W | ~50-70 W | ~10× |
| Cold start | ~0 ms | seconds (CUDA init, model load) | unbounded |

These ratios follow from the hardware rather than from the software
stack. Unified memory, the integrated NPU, and the absence of PCIe
together give Apple Silicon a higher inference throughput per watt than
the discrete GPUs compared here. The role of tensorcore is to retain
that advantage in the software path, and on the Q4_0 7B GEMV path it
reaches about 3× llama.cpp's published numbers on the same chip.

## Claims not supported by these measurements

- These kernels do not exceed H100 per-chip raw fp16 TFLOPS, and no
  release this year targets that.
- There is no head-to-head training benchmark against an H100 cluster.
  The local GLOO substrate is in place, and the TB5/JACCL distributed
  path is v0.5 work.
- The Q4_0 decode numbers are synthetic, using random weights with no
  real model semantics, so they measure GEMV throughput rather than
  end-to-end generation quality. End-to-end inference adds attention,
  softmax, RoPE, and RMSnorm to the per-token cost, and the comparison
  against llama.cpp on a complete decode loop is a v0.2 task.

## Where to find the harness source

| Bench | Source |
|---|---|
| GEMM TFLOPS | `bench/bench_gemm.c` |
| FlashAttention TFLOPS | `bench/bench_attention.c` |
| 7B Q4_0 decode latency | `bench/bench_inference_7b.c` |

All three are about 150 lines each, depend only on the public C ABI, and
link `libtensorcore.dylib` directly. Adapt freely.

## Per-chip projections

Approximate fp16 TFLOPS ceilings for the v0.2 to v0.3 kernels:

| Chip | Cores | Clock | Theoretical fp16 | v0.2 target (75% of peak) |
|---|---:|---:|---:|---:|
| M1 Max (Apple7) | 32 | 1.3 GHz | ~10 TFLOPS | ~7.5 |
| M2 Max (Apple8) | 38 | 1.4 GHz | ~13 TFLOPS | ~10 |
| **M2 Ultra (Apple8)** | **76** | **1.4 GHz** | **~27 TFLOPS** | **~20 (measured 21.22 at 4096³ fp16)** |
| M3 Max (Apple9) | 40 | 1.4 GHz | ~14 TFLOPS | ~10.5 |
| M4 Max (Apple9) | 40 | 1.5 GHz | ~16 TFLOPS | ~12 |
| M5 Max (Apple10) | 40 | 1.5 GHz | ~80-110 TFLOPS (TensorOps) | depends on measured TensorOps throughput |
| M5 Ultra (Apple10) | 80 | 1.5 GHz | ~160-220 TFLOPS (TensorOps) | pending M5 hardware |

The M5 figures are projections and remain unmeasured. Apple reports a 4×
speedup on small-shape matmul from the neural accelerators, and the
numbers above assume that speedup transfers to the moderate-shape
(4096³) case, which has not been tested.
