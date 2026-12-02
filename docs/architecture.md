# tensorcore — architecture

This document describes how the library is put together: the backends, the
public C ABI, the language bindings, the internal subsystems, and how a single
call travels from a caller's `tc_gemm(...)` down to a GPU kernel and back.

It is the prerequisite for adding kernels, debugging a dispatch that landed on
the wrong backend, or reasoning about a new target.

Version: **v0.2.0**. Scope of the hardware claims in this document is exactly
the qualification scope recorded in
[releases/0.2.0.md](releases/0.2.0.md) — every number below is from a physical
host run, not an estimate.

---

## 1. The shape of the library

tensorcore is a **C11 shared library** (`libtensorcore`) with four backends
behind one ABI. There is no graph, no IR, and no scheduler. It is a collection
of opinionated kernels with a small, visible dispatch layer in front of them,
plus the runtime services those kernels need (device lifecycle, pipeline cache,
buffer pool, autotune, memory tiering, collectives).

```
  +-----------------------------------------------------------------------+
  |  Callers                                                              |
  |  C / C++ | Python (ctypes) | PyTorch | Rust | Swift | WASM | Eshkol    |
  +----------------------------------+------------------------------------+
                                     | tc_gemm(), tc_attention_forward(),
                                     | tc_glc_kv_decode_splitk(), ...
                                     v
  +-----------------------------------------------------------------------+
  |  include/tensorcore/*.h  --  39 public headers, 304 exported symbols  |
  |  opaque handles: tc_context, tc_buffer, tc_stream, tc_dist_ctx        |
  +----------------------------------+------------------------------------+
                                     v
  +-----------------------------------------------------------------------+
  |  Op dispatch (lib/ops/, lib/cuda/, lib/hip/)                          |
  |   - validate descriptor                                              |
  |   - choose kernel from (dtype, family/arch, shape, capability bits)   |
  |   - resolve pipeline / cuBLAS handle, encode buffers, launch          |
  |   - tc_record_dispatch() -> tc_last_backend()                        |
  +--+--------------+---------------+---------------+--------------------++
     |              |               |               |                    |
     v              v               v               v                    v
  +--------+   +---------+    +----------+    +-----------+     +-----------+
  | Apple  |   | NVIDIA  |    | Portable |    | AMD       |     | Fallbacks |
  | Metal  |   | CUDA    |    | CPU      |    | ROCm/HIP  |     | MPS,      |
  |        |   |         |    |          |    | (exp.)    |     | CBLAS     |
  +--------+   +---------+    +----------+    +-----------+     +-----------+
                                     |
  +-----------------------------------------------------------------------+
  |  Runtime services (lib/core/, lib/distributed/, lib/io/)              |
  |  device lifecycle | pipeline cache | buffer pool | autotune | trace   |
  |  memory tiers L0..L4 | checkpoint | GGUF loader                       |
  |  Gloo TCP | DiLoCo v2 | mesh collectives | transport auth             |
  +-----------------------------------------------------------------------+
```

Every public entry point ends in one of exactly three things:

1. a backend launch (`[encoder dispatchThreadgroups:...]`, a CUDA kernel
   launch, a cuBLAS call, or a portable-CPU micro-kernel), followed by
   `tc_record_dispatch(...)`;
2. a fallback call (MPS, CBLAS/Accelerate, reference loop), also recorded; or
3. a `tc_status_t` error before any work is launched.

---

## 2. Backends

### 2.1 Apple Metal (production)

Unified-memory GPU backend for Apple Silicon, built from
`kernels/metal/*.metal` into a single `tensorcore.metallib`.

| Family | Chips | simdgroup fp16/fp32 | simdgroup bf16 | Metal 4 TensorOps |
|---|---|---|---|---|
| `TC_FAMILY_APPLE7` | M1 generation | yes | emulated via fp32 bit-cast | no |
| `TC_FAMILY_APPLE8` | M2 generation | yes | emulated via fp32 bit-cast | no |
| `TC_FAMILY_APPLE9` | M3 generation | yes | native | no |
| `TC_FAMILY_APPLE10` | M4 / M5 class | yes | native | yes, SDK 26.0+ |
| `TC_FAMILY_APPLE11` | — | — | — | **reserved**, not probed |

`Apple11` exists in `tc_family_t` only so that future family detection is an
additive change; nothing dispatches on it in v0.2.0.

`i8` GEMM on Metal does **not** have a simdgroup path: public MSL has no
integer matrix element type, so `supports_i8_simdgroup` is always false and
`TC_DTYPE_I8` is served by the tested **MPS** path (i8 -> fp32 compute ->
i32 accumulate). This is a deliberate, verified route, not a gap.

Qualified on **Apple M2 Ultra (Apple8, macOS arm64)**: Metal Release CTest
59/59, GPU numerical controls 12/12, ASan+UBSan 40/40 with zero diagnostics.
See [family_gating.md](family_gating.md).

Headline measured kernels (M2 Ultra, `H=32, Sq=Sk=4096, causal`):

| Kernel | v0.1.x | v0.2.0 | Speedup | vs MLX (rel RMS) |
|---|---|---|---|---|
| FlashAttention-2 fwd `D=64` | 19.7 ms | **7.23 ms** | 2.73x | 2.60e-4 |
| FlashAttention-2 fwd `D=128` | 41.0 ms | **12.87 ms** | 3.19x | 2.62e-4 |
| FP16 GEMM `4096^3` | — | **21.22 TFLOPS** (6.48 ms) | — | beats MPS FP32 (20.66 TFLOPS) |

### 2.2 NVIDIA CUDA (production)

`-DTC_ENABLE_CUDA=ON`. Direct CUDA/cuBLAS backend in `lib/cuda/`, with
hand-written kernels for the paths cuBLAS does not cover
(`glc_kv_decode.cu`, `riemannian_adam.cu`, `training.cu`).

Verified **45/45 PASS** on the full CUDA Release CTest suite on every one of
these physical devices:

| Device | Arch | Toolkit |
|---|---|---|
| A100-SXM4-40GB | `sm_80` | CUDA 12.9.41 |
| GeForce RTX 3090 | `sm_86` | CUDA 12.4.131 |
| H100 80GB HBM3 | `sm_90` | CUDA 12.9.41 |
| RTX PRO 6000 Blackwell Server Edition | `sm_120` | CUDA 12.9.41 |

GEMM has two routes. If `A`, `B`, and `C` all point into CUDA managed or device
memory, cuBLAS dereferences the user pointers directly (`cublas_sgemm_managed`,
zero copies). Otherwise the backend stages through `cudaMalloc` + H2D/D2H.
`tc_cuda_last_kernel_name()` tells you which one ran. fp16 goes through
`cublasGemmEx` with `CUBLAS_GEMM_DEFAULT_TENSOR_OP`.

See [cuda_comparison.md](cuda_comparison.md) and `include/tensorcore/cuda.h`
(`tc_cuda_init`, `tc_cuda_is_active`, `tc_cuda_device_count`,
`tc_cuda_device_at`, `tc_cuda_select_device`).

### 2.3 Portable CPU (production)

The backend you get with `-DTC_ENABLE_METAL=OFF` and no GPU backend, and the
reference that every other backend is checked against. Pure C/C++ in
`lib/ops/*_cpu.cpp` and `lib/core/device_cpu.cpp` — no GPU dependency, no
Objective-C.

Verified on **macOS arm64** (Portable CPU Release CTest), **Linux x86_64**, and
**native Windows 11 x86_64** (MSYS2 UCRT64 GCC/Ninja, Release CTest
**41/41 PASS**).

fp32 GEMM micro-kernel ladder (`lib/ops/gemm_cpu.cpp`):

```
  x86_64:   AVX2+FMA in-tree kernel   (TC_USE_AVX2_GEMM=1)
               |  unavailable / internal failure
               v
            CBLAS delegate (MKL > OpenBLAS)
               |
               v
            reference triple loop     (correctness only)

  aarch64:  Apple AMX coprocessor     (TC_USE_AMX_GEMM=1)
               |
               v
            NEON in-tree kernel       (TC_USE_NEON_GEMM=1)
               |
               v
            CBLAS delegate (Accelerate on Apple, OpenBLAS on Linux ARM)
               |
               v
            reference triple loop
```

The in-tree SIMD kernels are opt-in in v0.2.0 so they can be A/B'd against the
BLAS delegate; the BLAS delegate is the default. `TC_AVX2_THREADS` and
`TC_AMX_THREADS` size their thread pools.

The portable CPU backend also carries the full Riemannian, quantum, and paged
decode op set, so a CPU-only build is functionally complete rather than a
stub — see `lib/ops/unsupported_cpu.cpp` for the small set of ops that
legitimately report `TC_ERR_UNSUPPORTED` instead of silently degrading.

### 2.4 AMD ROCm / HIP (experimental)

`-DTC_ENABLE_HIP=ON`, requires chipStar / LLVM 19 / SPIR-V. `lib/hip/`
provides device enumeration and GEMM (`hipBLAS`), with
`tc_hip_vendor_t` distinguishing AMD from other HIP-capable vendors.

**Status: experimental, pending external hardware qualification.** No physical
AMD device run is part of the v0.2.0 receipts; `scripts/ci_amd_smoke.sh`
requires a dedicated host. Treat it as a build-verified path, not a qualified
one. See [amd_hip_first_run.md](amd_hip_first_run.md) and `lib/hip/README.md`.

### 2.5 Fallbacks

`lib/fallback/mps_gemm.mm` (MetalPerformanceShaders GEMM: any shape, any chip,
and the i8 route) and `lib/fallback/accelerate_gemm.c` (`cblas_sgemm`, the
bit-exact CPU reference). Both are always compiled on Apple builds.

---

## 3. Public surface: 39 headers, 304 symbols

`scripts/release_smoke.sh` asserts **304/304 exports** on a clean HEAD. The
headers group as follows.

```
include/tensorcore/
  tensorcore.h          umbrella; TENSORCORE_VERSION_{MAJOR,MINOR,PATCH},
                        tc_version()

  -- core runtime -------------------------------------------------------
  status.h              tc_status_t, tc_status_string
  dtype.h               tc_dtype_t (10 dtypes), tc_dtype_size, tc_dtype_name
  device.h              tc_context / tc_buffer / tc_stream opaque handles,
                        tc_family_t, tc_device_info, tc_init / tc_shutdown,
                        tc_buffer_alloc/free/map, tc_stream_*
  capabilities.h        versioned capability bitmask discovery (ABI v1)
  memory_tier.h         tc_memory_tier_t L0..L4, tier hints, promote/demote
  checkpoint.h          activation checkpoint register/discard/realize
  cuda.h                NVIDIA backend introspection and device selection
  hip.h                 AMD/HIP backend introspection (experimental)

  -- dense math ---------------------------------------------------------
  gemm.h                tc_gemm_desc, tc_gemm[/_async/_batched],
                        tc_backend_t, tc_last_backend, tc_backend_name
  sparse_gemm.h         structured/unstructured sparse GEMM
  conv.h                tc_conv2d_forward, tc_conv2d_backward_input/_weight
  quantized.h           tc_quant_t, tc_quantize_weights,
                        tc_gemv_quantized[/_async], tc_quantized_size
  training.h            RMSnorm, LayerNorm, RoPE, SwiGLU, softmax, AdamW,
                        fused RMSnorm/LayerNorm + GEMV

  -- attention ----------------------------------------------------------
  attention.h           tc_attention_desc (GQA, window, ALiBi),
                        tc_attention_forward[/_async], _backward
  attention_decode.h    tc_attention_decode_desc, paged Split-K decode,
                        bitwise-equal CPU reference, encode-into-stream form
  glc_kv_decode.h       GLC-UNI1 heterogeneous-format paged KV decode and
                        async in-VRAM page compaction
  phase_attention.h     phase-coherent attention
  quantum_attention.h   quantum-kernel attention

  -- geometry / Riemannian ---------------------------------------------
  metric.h, geodesic.h, poincare.h, lorentz.h, sphere.h, torus.h,
  product_manifold.h, lie_groups.h, holonomic.h
  riemannian_adam.h     Euclidean / Lorentz / Stiefel / Poincare Adam

  -- quantum ------------------------------------------------------------
  quantum_gates.h       gate application on state vectors
  density_matrix.h      density-matrix evolution and measurement

  -- distributed --------------------------------------------------------
  distributed.h         tc_dist_ctx, tc_dist_backend_t, tc_reduce_op_t,
                        tc_dist_init/finalize, tc_allreduce, tc_broadcast,
                        tc_allgather, tc_barrier
  diloco.h              DiLoCo outer optimizer, compression modes,
                        tc_diloco_init / tc_diloco_init_ex (v2 config)
  mesh_collective.h     tc_mesh_group_t, authenticated mesh collectives
  remote_tensor.h       tensors resident on a peer
  remote_shard.h        sharded parameter residency
  transport_auth.h      identity authentication for transports

  -- io / bridges -------------------------------------------------------
  gguf.h                memory-mapped GGUF v3 reader, bulk load, matrix info
  eshkol_bridge.h       tc_eshkol_* C helpers backing the .esk externs
```

### dtypes

Ten dtypes, numbered so dispatch tables can index by `(uint8_t)dtype`;
**append-only, never renumbered**:

| Enum | Value | Notes |
|---|---|---|
| `TC_DTYPE_F16` | 0 | simdgroup_matrix on Apple7+ |
| `TC_DTYPE_BF16` | 1 | native simdgroup on Apple9+; bit-cast via fp32 below that |
| `TC_DTYPE_F32` | 2 | simdgroup_matrix on Apple7+ |
| `TC_DTYPE_I8` | 3 | MPS / portable / CUDA / HIP paths, i32 accumulate |
| `TC_DTYPE_I32` | 4 | i8 accumulators, indices |
| `TC_DTYPE_F64` | 5 | emulated (SF64) on GPU |
| `TC_DTYPE_SF64` | 6 | SoftFloat-64 storage (`uint2`) |
| `TC_DTYPE_DF64` | 7 | double-float (f32+f32 unevaluated sum) |
| `TC_DTYPE_FP24` | 8 | 24-bit ML format from eshkol-platform |
| `TC_DTYPE_FP53` | 9 | 53-bit format from eshkol-platform |

See [dtypes.md](dtypes.md) and [precision_emulation.md](precision_emulation.md).

### Capability discovery

`capabilities.h` is the **only** supported way to feature-test at runtime. A
capability is usable if and only if its bit appears in **both**
`known_capability_mask` and `available_capability_mask`. Do not infer support
from the package version, do not probe for weak symbols, and do not treat an
unknown bit as available. Bits are append-only within
`TC_RUNTIME_CAPABILITIES_ABI_VERSION_1`.

---

## 4. Language bindings

Six bindings ship with v0.2.0, all at export parity with the C ABI.

| Binding | Path | v0.2.0 verification |
|---|---|---|
| Python (ctypes) | `python/tensorcore/` | CTest `python_basic`; full FFI parity |
| PyTorch autograd | `bindings/pytorch/` | opt-in `bmm`, `addmm`, `baddbmm`; 3-step PyTorch-MPS mixed-precision transformer-block parity, `loss rel_rms = 2.66e-5` |
| Rust | `bindings/rust/tensorcore-rs` | `tensorcore-rs 0.2.0`, 15/15 + doc-test |
| SwiftPM | `bindings/swift/TensorCore` | 12/12 |
| WASM | `bindings/wasm/` | 10/10 |
| Eshkol | `eshkol/*.esk` | bridge smoke via `tensorcore_bridge_smoke.esk` |

The Eshkol bridge is the one with a wrinkle worth stating: `eshkol/tensorcore.esk`
declares `__tc-*` names through Eshkol's `extern` form and links them to the
`tc_eshkol_*` C helpers exported by `libtensorcore`.
`eshkol/bridge/tensorcore_codegen.cpp` remains as an optional raw-ABI
declaration file for compiler-side integrations. Geometry and distributed
surfaces have their own `.esk` modules (`lorentz.esk`, `poincare.esk`,
`sphere.esk`, `product_manifold.esk`, `riemannian_adam.esk`,
`quantum_gates.esk`, `phase_attention.esk`, `sparse_gemm.esk`,
`remote_tensor.esk`). See [eshkol_integration.md](eshkol_integration.md),
[python.md](python.md), and `bindings/wasm/README.md`.

Cross-stack consumers are validated too: Moonlab's `quantum_simulator`
`tensorcore_bridge` runs with 0 failures against `tensorcore 0.2.0`.

---

## 5. Layout, file by file

```
lib/core/                 runtime services
  device.mm               tc_init / tc_shutdown / tc_device_info_get, Metal
                          device + command queue, thread-local last-backend
  device_cpu.cpp          same lifecycle for the portable CPU backend
  apple_family.h          Apple7..Apple10 probing (Apple11 reserved)
  pipeline_cache.mm       name + function-constants -> MTLComputePipelineState
  buffer_pool.mm          power-of-2 LIFO MTLBuffer pool
  autotune.cpp            (family, dtype, M, N, K) -> tile shape; sweep cache
  capabilities.cpp        capability bitmask assembly
  memory_tier.cpp         L0..L4 residency accounting and migration
  checkpoint.cpp          activation checkpoint discard/realize
  trace.cpp               TC_TRACE dispatch tracing
  internal.h, cpu_float.h tc_kernel_kind_t, tc_record_dispatch, pool helpers

lib/ops/                  op dispatch (Metal .mm + portable .cpp pairs)
  gemm.mm / gemm_cpu.cpp  dense GEMM, fallback ladder, batched/async
  gemm_cpu_{amx,avx2,neon}.cpp   in-tree CPU micro-kernels
  attention.mm / attention_cpu.cpp               FlashAttention-2 fwd + bwd
  attention_decode.mm / _cpu.cpp / _ref.c        paged Split-K decode
  glc_kv_decode_cpu.c                            GLC-UNI1 CPU reference
  training.mm / training_cpu.cpp                 norms, RoPE, SwiGLU, AdamW
  conv.mm / conv2d_cpu.cpp                       im2col -> GEMM -> col2im
  quantized.mm / quantized_cpu.cpp               Q4_0 / Q8_0 quantize + GEMV
  sparse_gemm_cpu.cpp                            sparse GEMM
  riemannian_adam_cpu.cpp                        Euclidean/Lorentz/Stiefel Adam
  metric_, geodesic_, poincare_, lorentz_, sphere_, torus_,
  product_manifold_, lie_groups_, holonomic_*_cpu.cpp   manifold ops
  quantum_gates_cpu.cpp, density_matrix_cpu.cpp,
  quantum_attention_cpu.cpp, phase_attention_cpu.cpp    quantum ops
  unsupported_cpu.cpp                            explicit TC_ERR_UNSUPPORTED

lib/cuda/                 NVIDIA backend
  device.cpp, buffer.cpp  device enumeration, managed-memory buffers
  gemm.cpp                cuBLAS routing (managed fast path vs staged)
  sparse_gemm.cpp         sparse GEMM
  glc_kv_decode.cu        GLC-UNI1 decode + async compaction kernels
  riemannian_adam.cu      Lorentz/Stiefel Adam kernels
  training.cu             norms / optimizer kernels

lib/hip/                  AMD backend (experimental)
  device.cpp, gemm.cpp, README.md

lib/distributed/
  distributed.mm / distributed_cpu.cpp   backend-enum dispatch
  ring_local.mm                          single-host ring all-reduce
  gloo_tcp.cpp                           Gloo-compatible TCP transport
  diloco.cpp                             DiLoCo outer optimizer, v2 config
  sparse_compress.cpp                    FP8 E4M3 / SignSGD wire packing
  mesh_collective.cpp, mesh_internal.h   mesh groups and algorithms
  remote_tensor.cpp, remote_shard.cpp    peer-resident tensors
  transport_auth.cpp                     transport identity authentication

lib/fallback/             mps_gemm.mm, accelerate_gemm.c
lib/tensorops/            tensorops_select.c, tensorops_m5.mm (Metal 4)
lib/io/                   gguf.c (memory-mapped GGUF v3)
lib/c_api/                c_api.mm, c_api_cpu.c, eshkol_bridge.c

kernels/metal/
  gemm_simdgroup.metal            64x64 tile, BK=32, vec4 loads, fp32 accum
  gemm_simdgroup_128.metal        128x128 tile (TC_USE_128_TILE=1)
  gemm_async.metal                async-DMA variants incl. BK=16 double buffer
  gemm_async_128.metal            async DMA + 128 tile
  gemm_quantized.metal            Q4_0 / Q8_0 GEMV (M <= 4)
  gemm_quantized_v2.metal         faster Q4_0 GEMV; default
  flash_attention.metal           D=64 fwd; causal/window/ALiBi constants
  flash_attention_d128.metal      D=128 fwd
  flash_attention_backward.metal        D=64 bwd (LSE-saved scheme)
  flash_attention_backward_d128.metal   D=128 bwd
  attention_decode_splitk.metal   paged Split-K decode
  fused_norm_gemv.metal           fused RMSnorm/LayerNorm + GEMV, 64-col tiled
  training_kernels.metal          RMSnorm, LayerNorm, RoPE, SwiGLU, softmax,
                                  AdamW
  conv2d.metal, conv2d_backward.metal   im2col / col2im atomics
  tensorops_gemm.metal                  Metal 4 mpp::tensor_ops GEMM
  tensorops_flash_attention.metal       Metal 4 attention
  metal_simdgroup_event.h, tc_georefine_common.h   shared headers

bindings/   pytorch/ rust/ swift/ wasm/
python/     tensorcore/ (ctypes wrapper), tests/
eshkol/     bridge/, *.esk modules
bench/      bench_gemm.c, bench_attention.c, bench_inference_7b.c
examples/   hello_gemm.c, gguf_inspect.c
```

---

## 6. Internal subsystems

### 6.1 Device lifecycle

**`tc_init`** (`lib/core/device.mm`, `device_cpu.cpp`):

1. Acquire the default `MTLDevice` (Metal builds) or initialize the portable
   CPU context.
2. Classify the device into `tc_family_t` by probing public Apple7 through
   Apple10 family values. Apple11 remains reserved and is never matched.
3. Detect `supports_bf16_simdgroup` (Apple9+) and `supports_tensorops_m5`
   (SDK 26.0+ build **and** M5/Apple10/Metal 4 runtime).
   `supports_i8_simdgroup` is always false — public MSL has no integer matrix
   element type.
4. Build the default `MTLCommandQueue`.
5. Locate and load `tensorcore.metallib` (search order in
   [integrating_tensorcore.md](integrating_tensorcore.md)).
6. On CUDA builds, auto-attempt `tc_cuda_init()`; on HIP builds,
   `tc_hip_init()`. Failure here is non-fatal — the context stays valid and
   dispatch falls through to the remaining backends.
7. Initialize the pipeline cache (lazy: pipelines compile on first use, never
   at init) and the buffer pool (empty: it fills as you allocate).
8. Assemble the capability bitmasks.

The pool is keyed by power-of-2 size class. On allocation:

1. Round the requested size up to the next power-of-2 class.
2. If the bucket has a free buffer, pop the most recent (LIFO; warm).
3. Otherwise, `[device newBufferWithLength: storageMode:Shared]`.
4. Wrap in `tc_buffer*` and return.

`tc_buffer_free` returns the buffer to its bucket; nothing is released back
to Metal until `tc_shutdown`.

Memory is `MTLStorageModeShared` — unified memory, CPU-mappable. Reads and
writes from the CPU are coherent without explicit synchronization on Apple
Silicon (per Apple's documented memory model for `Shared` storage on UMA
parts).

### `tc_gemm` (lib/ops/gemm.mm)

1. Validate shapes (`M, N, K > 0`, leading dims sensible).
2. Decide a kernel based on (dtype, family, shape):
   - fp16/fp32 + Apple7+ → `gemm_simdgroup` 64×64 tile
   - bf16 + Apple9+ → `gemm_simdgroup_bf16` variant
   - bf16 + Apple7..8 → fallback path: bit-cast bf16↔fp32, call fp32 kernel
   - i8 on every Apple family → tested MPS i8→fp32→i32 fallback
   - 128×128 tile if `TC_USE_128_TILE=1` and shape supports it
   - M5 + SDK 26+ + tensorops on → `mpp::tensor_ops::matmul2d` path
   - shape outside kernel coverage → MPS fallback
   - if all GPU paths fail → Accelerate (`cblas_sgemm`)
3. Get the `MTLComputePipelineState` from the cache.
4. Encode buffers, dispatch threadgroups.
5. Commit and wait (sync) or hand the command buffer to the stream's
   pending buffer (async).
6. `tc_record_dispatch(...)` so the caller can introspect and optionally trace.

The same pattern applies to attention, training, conv, and quantized
ops — the kernel lookup and fallback ladder differ, but the structure is
identical.

### `tc_shutdown`

1. Drain pending command buffers on the default stream.
2. Release the pipeline cache (kernels are reclaimed by Metal).
3. Release the buffer pool — Metal frees the underlying memory.
4. Drop the command queue and device.

After `tc_shutdown`, the context handle is invalid. A subsequent `tc_init`
returns a fresh context.

## Autotune

`lib/core/autotune.cpp` is the host-side heuristic that picks GEMM and
attention tile shapes per `(family, dtype, M, N, K)`. The internal
surface:

- `tc_autotune_gemm_tile_for_family(family, dtype, M, N, K)` — returns a
  `tc_gemm_tile` (BM/BN/BK, simdgroup layout) recommended for the input.
- `tc_autotune_attention_tile_for_family(family, head_dim)` — returns a
  `tc_attention_tile` (Br, Bc, K-block size) sized to the threadgroup
  memory budget at that head_dim.
- `tc_autotune_run_sweep(...)`, `tc_autotune_load_cache(...)`,
  `tc_autotune_save_cache(...)` — the per-host sweep that fills the
  cache; persisted in a small JSON file the runtime reads at init.

The autotune surface is **not public** (these symbols live in
`lib/core/autotune.cpp`, not `include/`). External callers should not
depend on it; it exists so `lib/ops/gemm.mm` and `lib/ops/attention.mm`
can make uniform, hardware-aware tile decisions without inlining the
heuristic at every dispatch site.

## The pipeline cache

`lib/core/pipeline_cache.mm` is the key infrastructure for dispatch
performance. Compiling an `MTLComputePipelineState` from a `MTLFunction` is
~5-50 ms — far too slow for per-call. We compile each kernel at most once,
keyed by:

- function name (`@"gemm_f16_64x64"`)
- function constants set (causal flag, transpose flags, dtype constants)

The cache is a dictionary; entries are added on first use and live for the
process lifetime. The `function_constant` mechanism is how we compile one
`.metal` source into many specialized pipelines without `#define` recompiles.

## Function constants — Metal's compile-time switches

A Metal function constant looks like:

```metal
constant bool g_causal      [[function_constant(0)]];
constant bool g_use_lse     [[function_constant(1)]];
constant uint g_head_dim    [[function_constant(2)]];
```

At pipeline-creation time the host passes an `MTLFunctionConstantValues` to
the function, and Metal specializes the SPIR/AIR. The same `.metal` source
becomes a *causal D=64 with LSE* pipeline or *non-causal D=128 without LSE*
pipeline, with no runtime branches and no preprocessor games.

We use function constants for:

- `gemm_simdgroup.metal`: dtype, transpose_a, transpose_b
- `flash_attention.metal`: causal, use_lse, use_window, use_alibi
- `gemm_quantized.metal`: quant format

This is the Metal-native answer to CUDA's `__device__ template` instantiation.

## The fallback ladder

Every op has a backend ordering. For GEMM:

```
simdgroup_matrix  ←  best public floating-point path, M-series Apple7+
   ↓ kernel not available
tensorops_m5       ←  M5 / Apple10 + SDK 26+ specifically
   ↓ shape not handled by kernels
mps                ←  MPSMatrix on the GPU
   ↓ MPS rejected the call
accelerate_cpu     ←  cblas_sgemm; always works; slowest
```

`tc_last_backend()` reports which path served the most recent compute
dispatch on this thread. This is how you
diagnose "why is this slow?": if you see `TC_BACKEND_MPS` or
`TC_BACKEND_ACCELERATE_CPU` on a path you expected
`TC_BACKEND_SIMDGROUP_MATRIX`, you found a kernel-coverage gap.

For attention on Metal builds, only the SIMDGROUP path exists today;
unsupported D values return `TC_ERR_UNSUPPORTED_DTYPE` rather than
falling back. CPU-only builds use the portable attention implementation.

Training, Conv2D, quantized kernels, attention, GEMM, TensorOps, and the
portable CPU implementations all record their serving backend. Metadata,
memory-tier, checkpoint, and distributed-control calls intentionally do
not change it.

## Streams

A `tc_stream` corresponds to an MTLCommandBuffer that stays open across
dispatches. The async API (`tc_gemm_async`, `tc_attention_forward_async`,
`tc_gemv_quantized_async`) encodes into the stream's pending buffer without
committing. `tc_stream_sync` commits and waits.

This matters for inference: the Q4_0 7B decode harness reaches
**186 tok/s @ 632 GB/s** on M2 Ultra when GEMVs are batched into a single
stream — ~85% of theoretical LPDDR5 bandwidth, ~3× llama.cpp's published
numbers on the same chip. Without the stream, the command-buffer round
trip dominates the cheap GEMVs and tokens/sec collapses.

The default stream (NULL passed to a non-async API) commits and waits on
every call; it exists for ergonomics, not performance.

## Distributed

`lib/distributed/distributed.mm` is the dispatch layer; `ring_local.mm` is
the single-host implementation. Backend enum:

- `TC_DIST_SINGLE`: no-op all-reduce. `world_size=1` always succeeds; useful
  for testing the API and exercising the Eshkol bindings without a cluster.
- `TC_DIST_RING`: TB5 ring (phase v0.5, depends on macOS 26.2+ JACCL).
- `TC_DIST_GLOO`: TCP fallback over Ethernet for default Apple and
  portable CPU builds; TB5-class high-throughput transport work remains
  v0.5.

The single-host ring is exercised two ways in tests:

- `tests/test_distributed_ring.c`: threads + shared memory (correctness of
  the algorithm).
- `tests/test_distributed_ring_fork.c`: `fork()` + socketpairs (the real
  topology that the TB5 backend will use; transport swaps from
  socketpair to TB5/RDMA).

Bit-exact validated for 4 ranks × 1024 fp32.

## Eshkol bridge

`eshkol/tensorcore.esk` is the runtime bridge. It declares `__tc-*` names
through Eshkol's `extern` form and links them to the `tc_eshkol_*` C helpers
exported by `libtensorcore`. `eshkol/bridge/tensorcore_codegen.cpp` remains as
an optional raw-ABI declaration file for compiler-side integrations. See
[eshkol_integration.md](eshkol_integration.md) and `eshkol/bridge/INTEGRATION.md`
for the usage steps.

## Build-time gates

Two SDK gates and three CMake options shape the build:

| Knob | Effect |
|---|---|
| `xcrun --show-sdk-version >= 26.0` | compiles `tensorops_*.metal`, defines `TC_HAVE_METAL4_SDK=1`, picks `-std=metal4.0` |
| `xcrun --show-sdk-version <  26.0` | compiles the legacy `gemm_async*.metal` (uses private `__asm` intrinsics that Xcode 17+ rejects) |
| `-DTC_BUILD_TESTS=ON/OFF` | enable/disable correctness suite |
| `-DTC_BUILD_BENCH=ON/OFF` | enable/disable TFLOPS / tok/s harness |
| `-DTC_BUILD_EXAMPLES=ON/OFF` | enable/disable `hello_gemm` and `gguf_inspect` |
| `-DTC_ENABLE_TENSOROPS=ON/OFF` | wire the M5 `mpp::tensor_ops` path into dispatch (defaults ON; takes effect only on M5 + SDK 26+) |
| `-DTC_ENABLE_METAL=ON/OFF` | gate the Apple Metal backend (defaults ON on Apple, OFF elsewhere). OFF builds only the portable CPU backend. |

The build always compiles a single `tensorcore.metallib`; which `.metal`
files are included depends only on the SDK gate, not on what chip the
build host has.

## Runtime gates

The dispatch layer reads `tc_device_info` at op time and skips paths the
chip doesn't support. There is no install-time configuration — one binary,
every M-series.

Environment overrides:

- `TC_METALLIB=<path>` — override `tensorcore.metallib` location.
- `TC_USE_128_TILE=1` — opt into the 128×128 GEMM tile (regresses v0.1).
- `TC_Q4_USE_V1=1` — use the original Q4_0 GEMV kernel for comparison.

These are all read once at dispatch time, by `getenv`; no global init step
is required.

## What this design optimizes for

- **Read-the-code-in-an-afternoon.** Everything is in C / ObjC++ / Metal,
  no codegen, no templates beyond function constants. `tensorcore.h` plus
  `lib/ops/gemm.mm` is enough to understand 80% of the library.
- **One library, every M-series.** Family detection at runtime; SDK
  detection at build time. Don't build different binaries.
- **Visible dispatch.** `tc_last_backend()` tells you which path served
  every call. No black boxes.
- **Fallback gracefully.** Old chips, new chips, weird shapes: you get a
  slower but correct result, not a failure.

## What this design *doesn't* try to do

- **Graph capture / scheduling.** That's the `tc_compile` story on the v0.7
  roadmap, not v0.1.
- **Op fusion at the framework level.** We ship a few hand-fused kernels
  (`tc_fused_rmsnorm_gemv`, `tc_fused_layernorm_gemv`) and call it a day
  for v0.1-v0.3.
- **Multi-tenant scheduling.** One process, one context. If you want N
  processes, run N processes.
- **An IR.** Eshkol has one; we don't.

## Where to go next

- Add a kernel: [CONTRIBUTING.md](../CONTRIBUTING.md) and `kernels/metal/`.
- Trace a dispatch failure: `tc_last_backend()` + [troubleshooting.md](troubleshooting.md).
- Understand a specific op: [gemm.md](gemm.md), [attention.md](attention.md),
  [training_kernels.md](training_kernels.md), [conv2d.md](conv2d.md),
  [quantized.md](quantized.md).
