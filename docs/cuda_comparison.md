# TensorCore for CUDA developers

`tensorcore` is a single C ABI of **304 exported symbols** that runs the
same source on Apple Silicon GPUs via Metal, on NVIDIA GPUs via CUDA, and
on portable CPUs via Accelerate/BLAS. This page maps the cuBLAS, cuDNN,
CUTLASS, FlashAttention-2, cuSPARSELt and NCCL entry points onto that ABI
and states the v0.2.0 measurements on both vendors' hardware, including the
cases where NVIDIA is ahead and by how much.

## Portability of the CUDA-X software layer

NVIDIA's position in AI compute rests on three components, namely
software-stack maturity, silicon, and interconnect. CUDA-X, comprising
cuBLAS, cuDNN, CUTLASS, cuSPARSELt, NCCL, Triton and TensorRT, is the
software component, and software is portable once the kernels are written
for the target.

`tensorcore` provides those kernels for both targets, in Metal Shading
Language against `simdgroup_matrix` and `mpp::tensor_ops`, and in CUDA C
against `sm_80` through `sm_120`. Both are exposed through the same header
set, so a program written against `tc_gemm` and `tc_attention_forward`
compiles for either vendor without `#ifdef`.

In v0.2.0 the CUDA CTest suite passes 45 of 45 tests on four physical
NVIDIA generations and the Metal CTest suite passes 59 of 59 tests on
Apple Silicon, with a KV-decode kernel whose output is bitwise identical
across decode batch shapes on all five hosts.

---

## 1. CUDA-X → TensorCore C ABI mapping

### 1.1 Runtime, memory, streams

| NVIDIA | TensorCore C ABI | Notes |
|---|---|---|
| `cudaSetDevice` / `cublasCreate` | `tc_init` | Idempotent; second call returns `TC_ERR_ALREADY_INITIALIZED` |
| CUDA Runtime | Metal 3.1 / Metal 4 (wrapped), or CUDA 12.x directly | One ABI, two backends |
| `cudaGetDeviceProperties` | `tc_device_info_get`, `tc_cuda_device_info`, `tc_hip_device_info_get` | Family + recommended working set |
| `cudaGetDeviceCount` / device select | `tc_cuda_device_count`, `tc_cuda_device_at`, `tc_cuda_select_device`, `tc_cuda_is_active` | HIP mirrors: `tc_hip_*` |
| `cudaMalloc` / `cudaFree` | `tc_buffer_alloc` / `tc_buffer_free` | Power-of-2 LIFO pool; no `cudaMallocAsync` needed on UMA |
| `cudaMemcpyAsync` (H↔D) | *not required on Apple*, where `tc_buffer_map` returns a CPU-addressable pointer | On CUDA the buffer layer owns the staging |
| Interop with a foreign allocation | `tc_buffer_wrap_mtl` | Wrap an existing `MTLBuffer` |
| `cudaStreamCreate` / `cudaStreamSynchronize` | `tc_stream_create` / `tc_stream_sync` | `*_async` op variants take a `tc_stream*` |
| Capability query at runtime | `tc_runtime_capabilities_get`, `tc_runtime_capability_available` | Machine-readable feature bits |
| Query of the executed backend | `tc_last_backend`, `tc_cuda_last_kernel_name`, `tc_hip_last_kernel_name` | No equivalent in cuBLAS |

### 1.2 cuBLAS / CUTLASS → GEMM and sparsity

| NVIDIA | TensorCore C ABI |
|---|---|
| `cublasGemmEx`, `cublasLtMatmul` | `tc_gemm` (fp16, bf16, fp32, i8; sync + async + batched) |
| `cublasGemmStridedBatchedEx` | `tc_gemm` with batched descriptor |
| CUTLASS hand-tuned tiles | the kernels in `gemm_simdgroup.metal`, `gemm_async.metal`, `gemm_simdgroup_128.metal`, `lib/cuda/gemm.cpp` |
| `cublasGemv` | `tc_gemv_quantized`, `tc_gemv_quantized_async` |
| **cuSPARSELt** 2:4 structured sparsity | `tc_sparse_24_gemm`, `tc_sparse_24_prune`, `tc_sparse_24_check`, `tc_sparse_24_available` |
| Tensor Cores (`mma.sync`, sm_70+) | `simdgroup_matrix` on Apple7+ (M1+); `mpp::tensor_ops::matmul2d` on Apple10 (M5) |
| TF32 / FP8 transformer engine | bf16 + fp32 accum today; fp8/fp4 emulation is roadmap (see [precision_emulation.md](precision_emulation.md)) |

cuSPARSELt obtains its 2:4 acceleration from dedicated sparse
tensor-core hardware. `tc_sparse_24_*` provides the same API and numerics
contract, and whether it runs faster than the dense path depends on the
backend, which `tc_sparse_24_available` reports at runtime.

### 1.3 cuDNN → attention, convolution, norms, activations

| NVIDIA | TensorCore C ABI |
|---|---|
| cuDNN convolution fwd/bwd | `tc_conv2d_forward`, `tc_conv2d_backward_input`, `tc_conv2d_backward_weight` |
| cuDNN SDPA / **FlashAttention-2** | `tc_attention_forward`, `tc_attention_backward` (D=64, D=128, causal, GQA, sliding window, ALiBi) |
| FlashDecoding / paged decode | `tc_attention_decode_splitk`, `tc_attention_decode_splitk_encode`, `tc_attention_decode_splitk_workspace_bytes`, `tc_attention_decode_kv_row_bytes` |
| *(no CUDA equivalent)* | **`tc_glc_kv_decode_splitk`**, a heterogeneous 5-format paged KV decode; see §1.6 |
| cuDNN normalizations | `tc_rmsnorm_forward/backward`, `tc_layernorm_forward/backward` |
| cuDNN activations | `tc_swiglu_forward/backward`, `tc_softmax_forward/backward` |
| cuDNN fusion plans / `cudaGraph` | kernel-level fusion through `tc_fused_rmsnorm_gemv`, `tc_fused_layernorm_gemv`, `tc_fused_rmsnorm_gemv_quantized` |
| Apex `FusedAdam` | `tc_adamw_step` (fp32 master weights, fp16/fp32 grads, single kernel) |

Reference docs: [attention.md](attention.md), [conv2d.md](conv2d.md),
[training_kernels.md](training_kernels.md), [gemm.md](gemm.md).

### 1.4 NCCL → collectives and DiLoCo

| NVIDIA | TensorCore C ABI |
|---|---|
| `ncclCommInitRank` | `tc_dist_init`, `tc_dist_init_authenticated` |
| `ncclAllReduce` | `tc_allreduce`, `tc_mesh_allreduce`, `tc_mesh_allreduce_tagged` |
| `ncclBroadcast` | `tc_broadcast`, `tc_mesh_broadcast`, `tc_mesh_broadcast_tagged` |
| `ncclAllGather` | `tc_allgather`, `tc_mesh_allgather`, `tc_mesh_allgather_tagged` |
| `ncclGroupStart/End`, barrier | `tc_barrier`, `tc_mesh_group_init`, `tc_mesh_group_shutdown` |
| rank/size | `tc_dist_rank`, `tc_dist_world_size` |
| gradient compression (external, e.g. PowerSGD in DDP hooks) | provided by the library itself; set `TC_DILOCO_COMPRESS_FP8` (E4M3) or `TC_DILOCO_COMPRESS_SIGNSGD` on the DiLoCo config; codecs also exposed directly as `tc_diloco_fp8_pack/unpack/packed_size` and `tc_diloco_signsgd_pack/unpack/packed_size` |
| *(no NCCL equivalent)* | **DiLoCo low-communication training**: `tc_diloco_init_ex`, `tc_diloco_step`, `tc_diloco_apply_outer`, `tc_diloco_async_commit/poll/wait`, `tc_diloco_state_serialize/deserialize` |
| *(no NCCL equivalent)* | **elastic, dropout-tolerant** rounds: `tc_diloco_round_membership_get`, `tc_diloco_membership_lost`, `tc_diloco_round_outcome_t`, `quorum_floor` |

v0.2.0 measured wire reduction on 2-rank fork tests against a 4096 B dense
payload: **FP8 E4M3 → 1028 B (4.0×)**, **SignSGD → 132 B (31.0×)**, wired
through both the regular packed-allreduce and the dropout-tolerant elastic
Gloo TCP paths (both internal to `lib/distributed/`, selected through the
public DiLoCo config rather than by calling the transport directly). ABI note:
`tc_diloco_init` keeps the legacy 32-byte `tc_diloco_config` prefix;
`tc_diloco_init_ex` takes the versioned/sized 36-byte v2 config that adds
`quorum_floor`. See [diloco.md](diloco.md) and
[distributed.md](distributed.md).

Transport today is single-host plus GLOO TCP, optionally authenticated
([transport_auth.md](transport_auth.md)). There is no NVLink or NVSwitch
analogue, and a Thunderbolt-5 ring remains roadmap work. For
interconnect-bound training jobs, NVLink supplies bandwidth that this
software layer cannot substitute for.

### 1.5 Riemannian / geometric optimizers

CUDA-X contains no component for manifold optimization. TensorCore
provides manifold-aware Adam with exact retractions on both CUDA and CPU:

| Manifold | Step | Reference impl (bit-comparable oracle) |
|---|---|---|
| Euclidean | `tc_riemannian_adam_step_euclidean` | `..._euclidean_reference` |
| Hyperbolic (Lorentz) | `tc_riemannian_adam_step_lorentz` | `..._lorentz_reference` |
| Hyperbolic (Poincaré ball) | `tc_riemannian_adam_step_poincare` | `..._poincare_reference` |
| Sphere | `tc_riemannian_adam_step_sphere` | `..._sphere_reference` |
| Stiefel (orthonormal frames) | `tc_riemannian_adam_step_stiefel` | `..._stiefel_reference` |

Off-manifold drift is counted by `tc_riemannian_offmanifold_count`,
`..._counts`, and `..._reset`. Lorentz outer
Adam moments persist across DiLoCo rounds via
`tc_diloco_lorentz_log_delta_f32` / `tc_diloco_lorentz_exp_apply_f32`.

v0.2.0 fixed a multi-warp `vr[0]` race in `riemannian_adam_lorentz_kernel`
for `D > 32` (`lib/cuda/riemannian_adam.cu`), and hardened the Stiefel polar
retraction with Frobenius-norm scaling, convergence-checked Newton–Schulz,
a twice-reorthogonalized modified Gram–Schmidt fallback for ill-conditioned
inputs, and atomic rejection of zero / non-finite / rank-deficient inputs
(`TC_ERR_INVALID_ARG`). See [riemannian_and_quantum.md](riemannian_and_quantum.md).

### 1.6 GLC-UNI1 heterogeneous paged KV decode

`tc_glc_kv_decode_splitk` is a mixed-precision **paged Split-K decode
attention** over a KV cache whose pages may each be in a *different* format:
`FP32`, `Q8_0`, `TQ4`, `TQ3`, `TQ2P5`. Supporting ABI:
`tc_glc_kv_compact_page`, `tc_glc_kv_decode_workspace_bytes`,
`tc_glc_kv_vec_payload_bytes`, with `tc_glc_kv_page_desc_t` layout-compatible
with qLLM's `qllm_glc_kv_page_desc_t`.

Capabilities absent from FlashDecoding:

- asymmetric RoPE / non-RoPE key split (`64 / 192 / 256`; `4 KV / 24 Q` heads)
- optional QK-norm and output gate inside the kernel
- **bitwise M-invariance**: `M=1` vs `M=4` vs `M=16` produce **0 differing
  bits**, achieved with `--fmad=false --prec-div=true --prec-sqrt=true` on
  `sm_86` and no CPU bounce
- **async in-VRAM page compaction** `Q8_0 → TQ4 → TQ3 → TQ2P5`, byte-identical
  to the CPU reference

On CUDA with FMA contraction enabled, changing the decode batch size
changes the floating-point reduction order, so the same prompt yields
different logits at different server loads. `tc_glc_kv_decode_splitk`
holds the reduction order fixed across batch sizes. Details in
[glc_kv_decode.md](glc_kv_decode.md).

### 1.7 ggml / llama.cpp quantization

| ggml | TensorCore C ABI |
|---|---|
| `ggml_vec_dot_q4_0_q8_0` and friends | `tc_gemv_quantized`, `tc_gemv_quantized_async` (Q4_0 / Q8_0) |
| `ggml_quantize_chunk` | `tc_quantize_weights`, `tc_quantized_size` |
| GGUF loader | built-in GGUF v3 reader; mmap the file, point a `tc_buffer` at the bytes, and dispatch with no copy |
| `llm_build_*` graph fusion | `tc_fused_rmsnorm_gemv_quantized` |

See [quantized.md](quantized.md) and [gguf.md](gguf.md).

### 1.8 Triton / kernel authoring, and CUDA source itself

| NVIDIA | TensorCore |
|---|---|
| Triton DSL | the Eshkol bridge, in which `.esk` source is code-generated against the same C ABI ([eshkol_integration.md](eshkol_integration.md)) |
| hand-written `.cu` you already own | **tc-cuda**: a CUDA-source subset compiler that runs CUDA kernels and host API calls on TensorCore backends |
| PyTorch custom ops | opt-in autograd `bmm` / `addmm` / `baddbmm` in `bindings/pytorch/` |

tc-cuda v1 accepts a **55-construct** subset, taken as the union of the
constructs used by `lib/cuda/*.cu` and by a production inference engine,
with a single machine-readable authority (`docs/tc-cuda/subset.v1.json`).
The policy is fail-closed, meaning that any construct outside the subset
is a build error naming the construct in CUDA's own vocabulary with
`file:line`, so no binary is emitted whose kernel compiles to a no-op.
`__ldg` and `__launch_bounds__` are rejected at build time rather than
ignored. See [tc-cuda/README.md](tc-cuda/README.md).

### 1.9 Language bindings parity

All 304 public exports are reachable from C, Python (ctypes FFI), Rust
(`tensorcore-rs 0.2.0`), SwiftPM, and WASM. See [python.md](python.md) and
[api_reference.md](api_reference.md).

---

## 2. Structural differences from CUDA

### Unified memory on Apple Silicon

Apple Silicon draws no host/device distinction. `tc_buffer_alloc` returns
memory addressable by both the GPU and the CPU, and `tc_buffer_map`
returns a `void*`. No `cudaMemcpy`, staging buffer, or pinned-memory
allocation is required.

- GGUF loading is zero-copy: mmap, wrap, dispatch.
- The KV cache stays where it is allocated, with no per-layer transfer cost.
- Python interop is a pointer cast.
- A 192 GB Mac Studio holds a model that would require sharding across
  three 80 GB H100s.

The corresponding cost is that there is no PCIe transfer to overlap
compute with. On CUDA, host-to-device copies overlap with compute and
raise effective throughput. On Apple, pipeline parallelism has to be
designed around unified-memory bandwidth, because no transfer remains to
hide. See [memory_model.md](memory_model.md).

### Runtime family gating across Apple and NVIDIA architectures

The same Metal library binary runs on M1 through M5, with family gating
resolved at runtime rather than at build time:

- **Apple7** (M1), floating-point `simdgroup_matrix`
- **Apple8** (M2), the v0.2.0 primary qualification target
- **Apple9** (M3 **and M4**), where bf16 support begins
- **Apple10** (M5), Metal 4 `mpp::tensor_ops::matmul2d`
- **Apple11**, reserved, with no shipping silicon mapped to it
- **integer (i8) GEMM routes through MPS on every Apple family**, because
  public MSL does not expose integer `simdgroup_matrix` element types

NVIDIA handles multiple architectures with `sm_XX` PTX and JIT
compilation. Apple handles it with `MTLGPUFamily*` checks and
`function_constant`s. TensorCore wraps both, and the CUDA side provides
`sm_80`, `sm_86`, `sm_90` and `sm_120` paths. See
[family_gating.md](family_gating.md).

### Threadgroup memory budget of 32 KB

Apple threadgroup memory is 32 KB per threadgroup, against 228 KB of
shared memory per SM on H100. Every Apple kernel geometry in this library
is shaped by that ceiling, which gives `Br = Bc = 32` for D=64 attention,
`Br = Bc = 16` for D=128, and a 64×64 GEMM tile with 4 simdgroups. A CUDA
kernel written against a large shared-memory budget requires redesign
rather than translation.

Most of the v0.2.0 optimizations follow from that constraint. Holding `Q`
permanently in registers (`q_frag[8]` for D=64, `q_frag[16]` for D=128)
frees `sQ` to serve as a dedicated `sV` buffer, which is what allows full
dual-DMA pipelining to fit, with `V[j]` overlapped against `QK^T` and
softmax and `K[j+1]` overlapped against `PV`.

### The `simdgroup_matrix` matrix-multiply unit

The Metal equivalent of `mma.sync` is a `simdgroup_matrix` load + multiply +
store at 8×8, for public floating-point element types (fp16, bf16, fp32). One
simdgroup (32 threads) cooperatively executes one MMA. The standard tile is
64×64 with 4×4 MMA fragments per simdgroup, 16 fragments per threadgroup.

The 128×128 tile (`gemm_simdgroup_128.metal`) remains opt-in via
`TC_USE_128_TILE=1`; on M2 the auto-selected path for large shapes is now the
`BK=16` double-buffered async-DMA kernel (§3.1).

### Kernel selection by family and dtype

Kernel selection is by `tc_family_t` (Apple7 through Apple10, with
Apple11 reserved) and `tc_dtype_t`, resolved by the dispatch in
`lib/ops/*.mm` and `lib/cuda/*`, rather than by a compute-capability
number. An unavailable path returns `TC_ERR_UNSUPPORTED_FAMILY` or routes
to a documented fallback.

### MPS and Accelerate fallback paths

Older GPUs, unsupported shapes, and kernel-cache misses fall back to
MetalPerformanceShaders on the GPU or Accelerate `cblas_sgemm` on the CPU.
CI exercises the fallback, in which `test_gemm_bf16` on families below
Apple9 bit-casts bf16 to fp32, since bf16 is the high 16 bits of fp32, routes
through Accelerate, and lands within approximately 3e-3 RMS-scaled error
against the fp32 reference.

An unsupported path under CUDA produces a launch failure. Under
TensorCore the op runs on a slower path and `tc_last_backend()` reports
which backend executed it. See [numerics.md](numerics.md).

---

## 3. v0.2.0 physical-hardware qualification

Every number in this section was measured on physical hardware. Targets
that have not yet been measured are listed in § 3.4.

### 3.1 Apple Metal on M2 Ultra (`Apple8`, 76-core GPU, macOS arm64)

| Workload | Result | Against |
|---|---|---|
| `tc_gemm` FP16 `4096³` | **21.22 TFLOPS (6.48 ms)** | Apple MPS FP32 on the same host, 20.66 TFLOPS (6.65 ms) |
| `tc_attention_forward` FP16 D=64, `H=32, S=4096`, causal | **7.23 ms** (from 19.7 ms → **2.73×**) | `mlx_output_rel_rms = 2.60e-4` |
| `tc_attention_forward` FP16 D=128, same shape | **12.87 ms** (from 41.0 ms → **3.19×**) | `mlx_output_rel_rms = 2.62e-4` |
| `tc_attention_backward` D=64 & D=128 | numerically verified | reference + PyTorch-MPS |
| `tc_gemv_quantized` Q4_0 **v2**, 7B decode shape | **607.9 GB/s (179.2 tok/s)**, approximately 76% of the 800 GB/s memory-bandwidth peak | llama.cpp reports approximately 55 to 65 tok/s on this chip |
| Fused norm+GEMV and training kernels | 3-step PyTorch-MPS transformer-block parity, `loss rel_rms = 2.66e-5` | PyTorch-MPS autograd |

The GEMM result comes from an 8.0 KB `BK=16` double-buffered overlapped
async-DMA kernel (`tc_gemm_f16_f32_async_db`) with aliased epilogue scratch,
4 threadgroups/core occupancy and **one** `threadgroup_barrier` per K-block,
auto-selected at `>= 3072×3072`; branchless `#pragma unroll` `BK=32`
single-buffer async for medium shapes. Attention adds in-register
`diag(alpha)` matrix-unit rescaling, a branchless interior-softmax fast path,
fused SIMD online softmax (`simd_max`/`simd_sum` + hardware `exp2`), and a
zero-spill `32×32` (`WM=4, WN=2`, 256 threads) D=128 geometry. Backward
eliminates `sO` via 128-thread `half2`/`half4` `simd_sum` `D_i` reductions and
aliases `sdP` onto `sS`.

Suite results on this host: Metal Release CTest 59 of 59 tests in 27.43 s,
GPU numerical controls 12 of 12, Portable CPU Release CTest passing,
ASan+UBSan CTest 40 of 40 with 0 sanitizer diagnostics, clean-HEAD
`scripts/release_smoke.sh` with `REQUIRE_GPU=1` resolving 304 of 304
exports and reporting 0 privacy findings, Rust 15 of 15 plus the doc-test,
SwiftPM 12 of 12, and WASM 10 of 10.

only** — no attention, softmax, RoPE or RMSNorm — on random weights at the 7B
llama shape. End-to-end decode will land lower. The honest claim is "the GEMV
core is faster than llama.cpp's; the rest of the loop is integration work."

### 3.2 NVIDIA CUDA — four generations, 45/45 PASS each

| GPU | Arch | Host / toolkit | CUDA Release CTest | `test_glc_kv_decode` |
|---|---|---|---|---|
| A100-SXM4-40GB | `sm_80` | Linux x86_64, CUDA 12.9.41 | **45/45 PASS** | M-invariant **0 differing bits**; CPU parity `max_diff = 5.960e-08`; async in-VRAM compaction `Q8_0→TQ4→TQ3→TQ2P5` byte-identical to CPU |
| GeForce RTX 3090 | `sm_86` | Linux x86_64, CUDA 12.4.131 | **45/45 PASS** | 0 differing bits; `max_diff = 5.960e-08`; compaction byte-identical |
| H100 80GB HBM3 | `sm_90` | Linux x86_64, CUDA 12.9.41 | **45/45 PASS** | 0 differing bits; `max_diff = 5.960e-08`; compaction byte-identical |
| RTX PRO 6000 Blackwell Server Edition (97887 MiB) | `sm_120` | Linux x86_64, CUDA 12.9.41 | **45/45 PASS** | 0 differing bits; `max_diff = 5.960e-08`; compaction byte-identical |

Also qualified: **native Windows 11** x86_64 (MSYS2 UCRT64, GCC/Ninja),
Windows Release CTest **41/41 PASS**.

Read that table as the portability claim it is: identical source, identical
`max_diff` to eight significant figures, from Ampere through Blackwell. The
`5.960e-08` is one fp32 ULP at the relevant magnitude — it is the same number
on all four because the kernel is reduction-order-deterministic by
construction, not because the GPUs happen to agree.

### 3.3 Cross-stack consumer integration

Moonlab `quantum_simulator` `tensorcore_bridge`: **0 failures** against
`tensorcore 0.2.0`. PyTorch-MPS mixed-precision transformer block, 3 steps:
`loss rel_rms = 2.66e-5`.

### 3.4 Pending external qualification

- Physical AMD ROCm/HIP (`scripts/ci_amd_smoke.sh`) — the `tc_hip_*` ABI
  exists; a dedicated host run does not yet. See
  [amd_hip_first_run.md](amd_hip_first_run.md).
- **Apple M5 (`Apple10`, Metal 4 TensorOps)** — the dispatch path exists;
  qualification needs M5 hardware.

Have one of these? [hardware_evidence_contribution.md](hardware_evidence_contribution.md)
describes how to submit a receipt, and
[hardware_runner_setup.md](hardware_runner_setup.md) how to set up a runner.

---

## 4. The translation cheat sheet

### Initialize

```cuda
cudaSetDevice(0);
cublasCreate(&handle);
```

```c
tc_context* ctx;
tc_init(&ctx);          /* idempotent; second call returns TC_ERR_ALREADY_INITIALIZED */
```

### Allocate

```cuda
void* d_A;
cudaMalloc(&d_A, bytes);
cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
```

```c
tc_buffer* A;
tc_buffer_alloc(ctx, bytes, &A);
void* p;
tc_buffer_map(A, &p);             /* no copy on Apple — UMA */
memcpy(p, host_data, bytes);
```

### GEMM (fp16 in, fp32 accumulate)

```cuda
cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
             &alpha, B_d, CUDA_R_16F, N,
                     A_d, CUDA_R_16F, K,
             &beta,  C_d, CUDA_R_16F, N,
             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
```

```c
tc_gemm_desc d = {0};
d.M = M; d.N = N; d.K = K;
d.a_dtype = d.b_dtype = d.c_dtype = TC_DTYPE_F16;
d.accum_dtype = TC_DTYPE_F32;
d.alpha = 1.f; d.beta = 0.f;
tc_gemm(ctx, &d, A, B, C);   /* simdgroup_matrix on Apple7+; CUDA path on sm_80+ */
```

### FlashAttention-2 forward (causal, fp16)

```cuda
/* via cuDNN 9 SDPA or the FlashAttention-2 kernels */
flashAttention2Fwd(Q, K, V, O, batch, heads, seq, head_dim,
                   /*causal=*/true, scale);
```

```c
tc_attention_desc d = {0};
d.batch = B; d.heads = H; d.seq_q = d.seq_kv = S; d.head_dim = D;
d.io_dtype = TC_DTYPE_F16; d.accum_dtype = TC_DTYPE_F32;
d.softmax_scale = 1.f / sqrtf((float)D);
d.causal = true;
tc_attention_forward(ctx, &d, Q, K, V, O, NULL);
```

### Paged decode with a heterogeneous KV cache

```cuda
/* No direct equivalent. FlashDecoding assumes one dtype for the whole cache. */
```

```c
/* Size the split-K partial workspace first (never depends on M). */
size_t ws = tc_glc_kv_decode_workspace_bytes(&desc);

tc_glc_kv_decode_splitk(&desc, q_f32, pages, block_table, row_seq, ctx_lens,
                        q_norm_weight, k_norm_weight, gate_f32,
                        workspace, out_f32, cuda_stream, /*on_device=*/1);
/* Each page's k_rope / k_nope / v may be a different format
   (TC_GLC_KV_FP32 / Q8_0 / TQ4 / TQ3 / TQ2P5), mixed, in one call.
   out_f32 is bitwise identical for M = 1, 4, 16.
   on_device = 0 runs the exact matching fixed-order CPU reference. */

/* Async in-VRAM compaction, zero CPU bounce: */
tc_glc_kv_compact_page(&src_page, &dst_page,
                       TC_GLC_KV_TQ3, TC_GLC_KV_TQ3, TC_GLC_KV_TQ3,
                       cuda_stream, /*on_device=*/1);
```

### All-reduce, and all-reduce with compression

```cuda
ncclAllReduce(buf, buf, n, ncclFloat16, ncclSum, comm, stream);
```

```c
tc_allreduce(dist_ctx, buf, n, TC_DTYPE_F16, TC_REDUCE_SUM);
```

For the low-communication path you do not call a compressed collective
directly — you declare the codec and let `tc_diloco_step` own the wire:

```c
tc_diloco_config cfg = {0};                  /* v2 layout, 36 bytes */
cfg.inner_steps       = 64;
cfg.compress          = TC_DILOCO_COMPRESS_FP8;  /* 4.0x wire; _SIGNSGD -> 31.0x */
cfg.tolerate_dropouts = true;
cfg.quorum_floor      = 2;                       /* anchor plus one survivor */

tc_diloco_ctx* dl;
tc_diloco_init_ex(dist_ctx, &cfg, TC_DILOCO_CONFIG_V2_SIZE,
                  TC_DILOCO_CONFIG_ABI_VERSION_2, &dl);

bool outer_pending = false;
tc_diloco_step(dl, &outer_pending);          /* one inner step */
if (outer_pending)
    tc_diloco_apply_outer(dl);               /* Δθ -> compress -> allreduce -> outer Adam */
```

### Async + streams

```cuda
cudaStream_t s;  cudaStreamCreate(&s);
cublasSetStream(handle, s);
cublasGemmEx(...);                /* enqueued on s */
cudaStreamSynchronize(s);
```

```c
tc_stream* s;  tc_stream_create(ctx, &s);
tc_gemm_async(ctx, &d, A, B, C, s);
tc_stream_sync(s);
```

---

## 5. Where the analogy breaks

- **No `cudaGraph` equivalent.** Fusion happens at the kernel level
  (`tc_fused_rmsnorm_gemv`, `tc_fused_layernorm_gemv`,
  `tc_fused_rmsnorm_gemv_quantized`). Graph capture is roadmap.
- **No Triton on Metal.** Eshkol plays that role in our ecosystem; direct
  PyTorch / JAX / MLX lowering to TensorCore is roadmap. The PyTorch
  `bmm`/`addmm`/`baddbmm` autograd ops are an opt-in beachhead, not a backend.
- **No `nvidia-smi` on Apple.** The closest pair is
  `system_profiler SPDisplaysDataType` for the spec and
  `powermetrics --samplers gpu_power` for live wattage. We report family and
  recommended working set via `tc_device_info_get`; see
  [observability.md](observability.md).
- **No compute-vs-graphics queue split.** Apple GPUs run both on the same
  command queues; we ignore the distinction and submit compute.
- **No NVLink/NVSwitch analogue.** GLOO TCP today; a Thunderbolt-5 ring is
  roadmap. Interconnect-bound jobs belong on NVIDIA.
- **No Hopper-class FP8 transformer engine on Apple.** bf16 + fp32 accum
  today; emulation is roadmap ([precision_emulation.md](precision_emulation.md)).

---

## 6. Honest comparison: per-watt, unified memory, software vs silicon

Three separate claims that get conflated constantly. Keeping them apart is
the whole point of this section.

### 6.1 Raw per-chip throughput — NVIDIA wins, decisively

H100's fp16 tensor-core peak is ~1500 TFLOPS. M2 Ultra at 21.22 TFLOPS is
**~70× behind per chip** on dense fp16 GEMM. That gap is silicon: die area
spent on tensor cores and HBM3 bandwidth we do not have. No kernel we write
closes it, this year or any year.

What our 21.22 TFLOPS *does* mean is that we are at ~79% of M2 Ultra's ~27
TFLOPS theoretical fp16 ceiling, and ahead of Apple's own MPS on the same
silicon. That is the only fight software can win: **extracting the chip you
have.**

### 6.2 Per-watt — Apple wins at inference, and it is physics not software

| Workload | Apple Silicon | H100 | Ratio |
|---|---|---|---|
| 7B fp16 llama decode | ~50–80 tok/s @ ~30 W (M3 Max) | similar tok/s @ ~350 W | **~5–10× tokens/joule** |
| Idle power | ~5 W | ~50–70 W | ~10× |
| Cold start | ~0 ms | seconds (CUDA init + model load) | unbounded |

Decode is memory-bandwidth-bound, not FLOP-bound, so the 70× FLOP deficit
barely matters while the power ratio fully does. Integrated memory, no PCIe,
and no 350 W thermal envelope are structural.

**The honest caveats**, which most per-watt claims omit:

- This is **inference**. On *training*, which is FLOP-bound and
  interconnect-bound, the comparison inverts and NVIDIA wins on per-watt too.
- The decode figures are from the published M3 Max / H100 ranges at
  comparable quantization, not from a single-harness head-to-head we ran
  ourselves. Treat them as an order-of-magnitude structural claim.
- Wall power for a Mac Studio is not the GPU's 30 W; compare system to system
  if you are sizing a datacenter.
- We have **no head-to-head training benchmark against an H100 cluster.**
  The GLOO substrate is real and measured; the high-bandwidth ring is not
  shipped.

### 6.3 Unified memory — a different axis, not a speed claim

Per-chip capacity: H100 80 GB, H200 141 GB, Apple Ultra Studios 192 GB. The
Apple advantage is not bandwidth (HBM3 wins outright) and not FLOPs — it is
**sharding threshold**. A model that fits in one 192 GB unified address space
needs no tensor parallelism, no `cudaMemcpy` choreography, and no NVLink
budget. For fine-tunes ≤70B params and for long-context KV caches that spill
on an 80 GB card, that is the difference between a one-box job and a cluster
job.

Cross those thresholds and the advantage evaporates. Below them, it is the
cheapest capacity in the industry per watt.

### 6.4 Software vs silicon — our own scorecard

| Claim | Kind | Status |
|---|---|---|
| Beating Apple MPS FP32 with our FP16 GEMM | software | **done**, 21.22 vs 20.66 TFLOPS |
| 2.73× / 3.19× FlashAttention-2 speedups | software | **done**, same silicon, same v0.1 baseline |
| 607.9 GB/s Q4_0 decode (~76% of peak) | software | **done**; GEMV-only caveat applies |
| Bitwise M-invariant KV decode on 4 NVIDIA arches | software | **done**, 0 differing bits |
| FP8/SignSGD wire compression (4.0× / 31.0×) | software | **done**, 2-rank fork tests |
| Portability of one ABI across Metal + CUDA + CPU + Windows | software | **done**, 304/304 exports, all suites green |
| Closing the 70× per-chip FLOP gap | silicon | **never**; stated as such |
| Winning interconnect-bound training | silicon + ecosystem | **no**; NVIDIA keeps this |
| FP8 transformer-engine parity on Apple | silicon | **no**; emulation is roadmap |
| M5 Metal 4 TensorOps throughput | silicon, untested | **pending hardware** |

The pattern: every software line is done and receipted; every silicon line is
conceded. That division is the point of the document.

See [benchmarks.md](benchmarks.md) for full tables and reproduction commands,
and [ROADMAP.md](../ROADMAP.md) for what is next and why.

---

## 7. What you give up by leaving CUDA

- **The world's best profilers.** `nsys` and `ncu` have no Apple equal.
  Xcode's GPU profiler is good; `MTLCounters` works; neither is parity.
- **A 15-year ecosystem.** Every tutorial, StackOverflow answer, and paper
  artifact assumes CUDA. TensorCore is v0.2.0.
- **NVLink-class interconnect.** See §5.
- **Hopper/Blackwell FP8 and FP4 hardware paths on Apple.** See §5.
- **Per-chip FLOPs.** See §6.1.

## 8. What you get

- One C ABI, 304 symbols, that runs on Apple Silicon M1→M5, NVIDIA
  `sm_80`→`sm_120`, portable CPU, macOS/Linux/Windows 11, and WASM.
- A unified-memory model that deletes an entire class of bug on Apple.
- Determinism as a feature, not an accident: bitwise M-invariant decode and
  reference oracles beside every manifold optimizer.
- Low-communication distributed training (DiLoCo, elastic, packed FP8 /
  SignSGD) as a first-class part of the library rather than a framework hook.
- Geometric optimizers with no CUDA-X counterpart at all.
- Per-watt inference NVIDIA cannot match without changing silicon.
- A roadmap that labels each item silicon-bound or software-bound and
  publishes the receipts for the software ones.

If your model fits in unified memory, or you want the same source to run on
both vendors' GPUs with bit-reproducible decode, TensorCore is built for you.
If your job is a 1024-GPU interconnect-bound pretraining run, it is not.

---

**Related:** [api_reference.md](api_reference.md) ·
[benchmarks.md](benchmarks.md) · [family_gating.md](family_gating.md) ·
[glc_kv_decode.md](glc_kv_decode.md) · [diloco.md](diloco.md) ·
[riemannian_and_quantum.md](riemannian_and_quantum.md) ·
[numerics.md](numerics.md) · [memory_model.md](memory_model.md) ·
[tc-cuda/README.md](tc-cuda/README.md) ·
[releases/0.2.0.md](releases/0.2.0.md) · [ROADMAP.md](../ROADMAP.md)
