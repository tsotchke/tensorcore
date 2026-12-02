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

`tc_init` is idempotent — a second call returns `TC_ERR_ALREADY_INITIALIZED` —
and safe from multiple threads; the global context is guarded.

**`tc_shutdown`**: drain pending command buffers on the default stream, release
the pipeline cache, release the buffer pool, drop the command queue and device.
The handle is invalid afterwards; a later `tc_init` yields a fresh context.

### 6.2 Pipeline cache

Compiling an `MTLComputePipelineState` from an `MTLFunction` costs ~5-50 ms,
far too slow per call. `lib/core/pipeline_cache.mm` compiles each kernel at
most once, keyed by:

- function name (e.g. `gemm_f16_64x64`), and
- the **set of function-constant values** bound to it.

Entries live for the process lifetime. Function constants are how one `.metal`
source becomes many specialized pipelines with no runtime branches and no
preprocessor games:

```metal
constant bool g_causal   [[function_constant(0)]];
constant bool g_use_lse  [[function_constant(1)]];
constant uint g_head_dim [[function_constant(2)]];
```

The host binds an `MTLFunctionConstantValues` at pipeline creation and Metal
specializes the AIR. We use this for `gemm_simdgroup.metal` (dtype,
transpose_a, transpose_b), `flash_attention.metal` (causal, use_lse,
use_window, use_alibi), and `gemm_quantized.metal` (quant format). It is the
Metal-native analogue of CUDA template instantiation.

### 6.3 Buffer pool

`lib/core/buffer_pool.mm`, keyed by power-of-2 size class:

1. Round the request up to the next power-of-2 class.
2. If the bucket has a free buffer, pop the most recent (LIFO, so it is warm).
3. Otherwise `[device newBufferWithLength: options:MTLResourceStorageModeShared]`.
4. Wrap in `tc_buffer*`.

`tc_buffer_free` returns the buffer to its bucket; nothing goes back to Metal
until `tc_shutdown`. Storage is `MTLStorageModeShared` — unified memory,
CPU-mappable, coherent without explicit synchronization on Apple Silicon per
Apple's documented memory model for `Shared` storage on UMA parts. CUDA buffers
are managed memory (`lib/cuda/buffer.cpp`) so the same `tc_buffer_map` contract
holds. See [memory_model.md](memory_model.md).

### 6.4 Autotune

`lib/core/autotune.cpp` is the host-side heuristic that picks tile shapes:

- `tc_autotune_gemm_tile_for_family(family, dtype, M, N, K)` -> `tc_gemm_tile`
  (BM/BN/BK plus simdgroup layout).
- `tc_autotune_attention_tile_for_family(family, head_dim)` ->
  `tc_attention_tile` (Br, Bc, K-block) sized to the threadgroup-memory budget
  at that head_dim.
- `tc_autotune_run_sweep(...)`, `tc_autotune_load_cache(...)`,
  `tc_autotune_save_cache(...)` — the per-host sweep, persisted as a small JSON
  file read at init. `TC_AUTOTUNE` controls it at runtime.

**This surface is not public.** These symbols live in `lib/core/autotune.cpp`,
not in `include/`, and are not part of the 304 exports. They exist so
`lib/ops/gemm.mm` and `lib/ops/attention.mm` can make uniform, hardware-aware
tile decisions without inlining the heuristic at every dispatch site.

### 6.5 Memory tiers and checkpointing

`memory_tier.h` describes a five-level residency ladder:

```
  L0  TC_TIER_L0_DEVICE        GPU VRAM, or Apple unified RAM
  L1  TC_TIER_L1_HOST_RAM      system RAM, NUMA-local
  L2  TC_TIER_L2_REMOTE_RAM    peer RAM over RDMA / TCP
  L3  TC_TIER_L3_LOCAL_NVME    local NVMe            (TC_NVME_TIER_DIR)
  L4  TC_TIER_L4_REMOTE_NVME   NVMe-oF / shared FS
```

Callers hint intent (`TC_TIER_HINT_HOT/WARM/COLD/ICE`) rather than naming a
tier; `tc_buffer_promote_async` / `tc_buffer_demote_async` /
`tc_buffer_tier_sync` do the migration, and `tc_memory_tier_usage` reports
per-tier bytes.

Activation checkpointing (`checkpoint.h`) sits on top of this, and in v0.2.0 the
two subsystems are **integrated** rather than independent:

```
  tc_checkpoint_register(buf, recompute_fn, user_data)
        |
        |  tc_checkpoint_discard(id)
        v                                      L0 resident bytes -= size(buf)
  +------------+                               (memory_tier.cpp accounting)
  | discarded  |  tc_checkpoint_is_resident()==0
  +-----+------+
        |  tc_checkpoint_realize(id)  -> recompute_fn(user_data)
        v                                      L0 resident bytes += size(buf)
  +------------+
  | resident   |  tc_checkpoint_is_resident()==1
  +------------+
```

`checkpoint.cpp` calls into `memory_tier.cpp` on every discard and realize, so
`tc_memory_tier_usage(ctx, TC_TIER_L0_DEVICE, ...)` stays truthful under
checkpointing. Counters — `tc_checkpoint_total_bytes_discarded`,
`tc_checkpoint_count_resident`, `tc_checkpoint_count_discarded` — are the
observable side of that contract. See [observability.md](observability.md).

### 6.6 The dispatch ladder

Every op has a backend ordering, and the backend that actually served the call
is always observable. GEMM, in full:

```
  tc_gemm(desc, A, B, C)
      |
      | validate: M,N,K > 0; leading dims consistent; dtypes supported
      v
  +-- CUDA build and tc_cuda_is_active() ------------------------------+
  |   all pointers managed/device?  -> cublas_sgemm_managed (no copy)  |
  |   otherwise                     -> staged cudaMalloc + H2D/D2H     |
  |   fp16                          -> cublasGemmEx TENSOR_OP          |
  |                                       => TC_BACKEND_CUDA           |
  +-- HIP build and tc_hip init ok ------------------------------------+
  |   hipBLAS                             => TC_BACKEND_HIP            |
  +-- Metal build -----------------------------------------------------+
  |   fp16/fp32, Apple7+          -> gemm_simdgroup 64x64              |
  |   bf16, Apple9+               -> native bf16 simdgroup variant     |
  |   bf16, Apple7..8             -> bit-cast bf16<->fp32, fp32 kernel |
  |   large shapes (>= 3072^2)    -> BK=16 double-buffered async DMA   |
  |   TC_USE_128_TILE=1           -> 128x128 tile                      |
  |                                       => TC_BACKEND_SIMDGROUP_MATRIX
  |   M5/Apple10 + SDK 26+ + TensorOps on                              |
  |                               -> mpp::tensor_ops::matmul2d         |
  |                                       => TC_BACKEND_TENSOROPS_M5   |
  |   i8, or shape outside kernel coverage                             |
  |                               -> MPSMatrix  => TC_BACKEND_MPS      |
  +-- CPU -------------------------------------------------------------+
  |   AVX2 / AMX / NEON / CBLAS / reference                            |
  |         => TC_BACKEND_PORTABLE_CPU or TC_BACKEND_ACCELERATE_CPU    |
  +-- extended precision ----------------------------------------------+
      SF64 emulation   => TC_BACKEND_SF64_EMULATED
      Ozaki-II exact   => TC_BACKEND_OZAKI_II
```

`tc_backend_t` enumerates all of these: `NONE`(0), `SIMDGROUP_MATRIX`(1),
`TENSOROPS_M5`(2), `MPS`(3), `ACCELERATE_CPU`(4), `SF64_EMULATED`(5),
`OZAKI_II`(6), `PORTABLE_CPU`(7), `METAL_COMPUTE`(8), `CUDA`(9), `HIP`(10).
`tc_last_backend()` reports which one served the most recent compute dispatch
**on this thread**; `tc_backend_name()` renders it.

This is the first thing to check when something is slower than expected: seeing
`TC_BACKEND_MPS` or `TC_BACKEND_ACCELERATE_CPU` where you expected
`TC_BACKEND_SIMDGROUP_MATRIX` means you found a kernel-coverage gap, not a
tuning problem.

GEMM, attention, training, conv2d, quantized, TensorOps, and the portable CPU
implementations all record their serving backend. Metadata, memory-tier,
checkpoint, and distributed-control calls intentionally leave it unchanged.

Attention has a deliberately shorter ladder: on Metal builds only the simdgroup
path exists, and an unsupported head dimension returns
`TC_ERR_UNSUPPORTED_DTYPE` rather than silently falling back to something
slower. CPU-only builds use the portable attention implementation.

### 6.7 Streams

A `tc_stream` is an `MTLCommandBuffer` that stays open across dispatches. The
async APIs (`tc_gemm_async`, `tc_attention_forward_async`,
`tc_gemv_quantized_async`, `tc_attention_decode_splitk_encode`) encode into the
stream's pending buffer without committing; `tc_stream_sync` commits and waits.

This is decisive for decode. The Q4_0 7B harness reaches **186 tok/s @
632 GB/s** on M2 Ultra when GEMVs are batched into one stream — about 85% of
theoretical LPDDR5 bandwidth. Without the stream, the command-buffer round trip
dominates the cheap GEMVs and tokens/sec collapses. The default stream (passing
`NULL` to a non-async API) commits and waits on every call; it exists for
ergonomics, not performance. See [inference.md](inference.md).

### 6.8 Distributed

```
  +-------------------------------------------------------------+
  |  tc_allreduce / tc_broadcast / tc_allgather / tc_barrier    |
  +------------------------------+------------------------------+
                                 v
  +-------------------------------------------------------------+
  |  distributed.mm / distributed_cpu.cpp  (backend dispatch)   |
  +------+---------------------+----------------------+---------+
         v                     v                      v
  TC_DIST_SINGLE        TC_DIST_RING           TC_DIST_GLOO
  no-op, world=1        single-host ring       TCP over Ethernet
  (API + bindings       (ring_local.mm;        (gloo_tcp.cpp)
   exercise path)        TB5 transport is          |
                         roadmap, not v0.2.0)      v
                                            +-------------------+
                                            | DiLoCo v2         |
                                            | mesh collectives  |
                                            | transport auth    |
                                            +-------------------+
```

**Gloo TCP** (`gloo_tcp.cpp`) is the production multi-host transport in v0.2.0.
`TC_GLOO_RING` / `TC_GLOO_NO_RING` select ring vs. direct,
`TC_GLOO_RING_CONNECT_TIMEOUT_MS` bounds rendezvous,
`TC_GLOO_ADVERTISE_HOST(S)` controls the address a rank publishes, and
`TC_GLOO_TRACE` logs the handshake.

**DiLoCo v2** (`diloco.cpp`, `diloco.h`) is the low-communication outer
optimizer. The config struct grew a `quorum_floor` field in ABI v2; the legacy
32-byte `tc_diloco_config` prefix is preserved so `tc_diloco_init` keeps working
unchanged, and the versioned/sized `tc_diloco_init_ex` takes the 36-byte v2
config. Packed on-wire compression is wired through both the regular
(`tc_gloo_packed_allreduce`) and dropout-tolerant elastic
(`tc_gloo_diloco_elastic_step`) paths:

| Mode | Wire reduction | 2-rank fork-test payload |
|---|---|---|
| dense fp32 | 1.0x | 4096 B |
| `TC_DILOCO_COMPRESS_FP8` (E4M3 + error feedback) | **4.0x** | 1028 B |
| `TC_DILOCO_COMPRESS_SIGNSGD` (1-bit + mean-abs scale + error feedback) | **31.0x** | 132 B |

Elastic quorum tolerates ranks joining and leaving mid-round, floored by
`quorum_floor`. Two correctness fixes define the v0.2.0 behaviour: Euclidean and
Lorentz outer-Adam moments now persist across rounds, and
`stop_elastic_peer` closes a late-write divergence in elastic membership —
covered by a deterministic 3-rank `late-write-drop` two-round survivor
convergence regression. `TC_DILOCO_ROUND_IDLE_TIMEOUT_SEC` bounds a stalled
round.

**Mesh collectives** (`mesh_collective.cpp`) layer group management, tagged
collectives with explicit tag release, and algorithm selection
(`TC_MESH_ALLREDUCE_ALGORITHM` forces centralized, all_to_all, or auto) on top
of the transport. `tc_mesh_group_init_authenticated` binds a transport identity
from `transport_auth.h`.

The single-host ring is exercised two ways:
`tests/test_distributed_ring.c` (threads + shared memory, algorithm
correctness) and `tests/test_distributed_ring_fork.c` (`fork()` +
socketpairs — the real process topology a hardware transport would swap into).
Bit-exact validated for 4 ranks x 1024 fp32.

See [distributed.md](distributed.md), [diloco.md](diloco.md),
[transport_auth.md](transport_auth.md),
[mesh_resource_scheduler.md](mesh_resource_scheduler.md), and
[training_loop.md](training_loop.md).

### 6.9 Riemannian and quantum ops

tensorcore carries first-class non-Euclidean geometry rather than leaving it to
callers. Manifolds: Poincaré ball, Lorentz hyperboloid, sphere, torus, Stiefel,
Lie groups, and arbitrary product manifolds, each with metric tensor, exponential
and logarithmic maps, parallel transport, and geodesic distance. Holonomic ops
cover curvature-aware transport. `riemannian_adam.h` provides the matching
optimizers (Euclidean, Lorentz, Stiefel, Poincaré).

Two v0.2.0 hardening items are worth knowing about if you depend on these:

- The CUDA `riemannian_adam_lorentz_kernel` had a multi-warp `vr[0]` race for
  `D > 32`; it is fixed in `lib/cuda/riemannian_adam.cu`.
- Stiefel polar retraction (`lib/ops/riemannian_adam_cpu.cpp`) now uses
  Frobenius-norm scaling with a convergence-checked Newton-Schulz iteration and
  a twice-reorthogonalized modified Gram-Schmidt fallback for ill-conditioned
  matrices. Zero, non-finite, and rank-deficient inputs are rejected outright
  with `TC_ERR_INVALID_ARG` instead of returning quiet garbage.

Quantum ops cover state-vector gate application (`quantum_gates.h`),
density-matrix evolution and measurement (`density_matrix.h`), and the two
attention variants built on them (`quantum_attention.h`,
`phase_attention.h`). See [riemannian_and_quantum.md](riemannian_and_quantum.md)
and [numerics.md](numerics.md).

### 6.10 GLC-UNI1 heterogeneous KV decode and async compaction

`include/tensorcore/glc_kv_decode.h` is the paged decode path for
heterogeneous-precision KV caches. The binary layout of
`tc_glc_kv_page_desc_t` matches `qllm_glc_kv_page_desc_t`, so a consumer's page
table can be handed over without translation.

Each page carries **independent formats** for its three payloads — RoPE'd keys,
non-RoPE'd keys, and values — drawn from five formats: `FP32`, `Q8_0`, `TQ4`,
`TQ3`, `TQ2P5`. The key split is asymmetric (`64/192/256`, 4 KV heads against
24 Q heads), and QK-norm plus an output gate are optional.

```
  page table (mixed precision, newest pages highest fidelity)
  +---------+---------+---------+---------+---------+
  | page 0  | page 1  | page 2  | page 3  | page 4  |
  | k_rope  | k_rope  | k_rope  | k_rope  | k_rope  |
  |  TQ2P5  |  TQ3    |  TQ4    |  Q8_0   |  FP32   |
  | k_nope  | k_nope  | k_nope  | k_nope  | k_nope  |
  |  TQ2P5  |  TQ3    |  TQ4    |  Q8_0   |  FP32   |
  | v TQ2P5 | v TQ3   | v TQ4   | v Q8_0  | v FP32  |
  +----+----+----+----+----+----+----+----+----+----+
       |         |         |         |         |
       +---------+----+----+---------+---------+
                      v
        tc_glc_kv_decode_splitk(desc, q_f32, pages, ...)
          Split-K over pages, per-format dequant inline,
          fp32 accumulate, no CPU bounce
                      |
                      v
        bitwise M-invariant output: M=1 == M=4 == M=16
                     (0 differing bits)

  background, same VRAM, no host round trip:
        tc_glc_kv_compact_page(src, dst, dst_fmt_k_rope,
                               dst_fmt_k_nope, dst_fmt_v, ...)
          Q8_0 -> TQ4 -> TQ3 -> TQ2P5, byte-identical to the CPU reference
```

Sizing helpers (`tc_glc_kv_decode_workspace_bytes`,
`tc_glc_kv_vec_payload_bytes`) let the caller own all allocation.

The CUDA kernels are built `--fmad=false --prec-div=true --prec-sqrt=true`
precisely so the **bitwise M-invariance** property holds: decoding with a batch
of 1, 4, or 16 produces output with **0 differing bits**. Verified by
`test_glc_kv_decode` on `sm_80`, `sm_86`, `sm_90`, and `sm_120` — CPU parity
`max_diff = 5.960e-08`, and async in-VRAM compaction byte-identical to the CPU
reference across the whole `Q8_0 -> TQ4 -> TQ3 -> TQ2P5` chain.

The adjacent generic path, `attention_decode.h`, holds the same discipline on
Metal: `tc_attention_decode_splitk` and the pure-C
`tc_attention_decode_splitk_ref` are **bitwise equal** on the same inputs, and
CPU/Metal paged-decode bounds validation is unified. See
[glc_kv_decode.md](glc_kv_decode.md) and [attention.md](attention.md).

---

## 7. Build-time gates

| Knob | Effect |
|---|---|
| `xcrun --show-sdk-version >= 26.0` | compiles `tensorops_*.metal`, defines `TC_HAVE_METAL4_SDK=1`, selects `-std=metal4.0` |
| `xcrun --show-sdk-version < 26.0` | compiles the legacy `gemm_async*.metal` (private `__asm` intrinsics that Xcode 17+ rejects) |
| `-DTC_ENABLE_METAL=ON/OFF` | Apple Metal backend; defaults ON on Apple, OFF elsewhere. OFF builds the portable CPU backend only |
| `-DTC_ENABLE_CUDA=ON/OFF` | direct CUDA backend; default OFF, requires the CUDA toolkit |
| `-DTC_ENABLE_HIP=ON/OFF` | chipStar HIP backend; default OFF, requires chipStar / LLVM 19 / SPIR-V |
| `-DTC_ENABLE_TENSOROPS=ON/OFF` | wire the Metal 4 `mpp::tensor_ops` path into dispatch; default ON, takes effect only on M5 + SDK 26+ |
| `-DTC_BUILD_TESTS=ON/OFF` | correctness suite (default ON) |
| `-DTC_BUILD_BENCH=ON/OFF` | TFLOPS / tok/s harnesses (default ON) |
| `-DTC_BUILD_EXAMPLES=ON/OFF` | `hello_gemm`, `gguf_inspect` (default ON) |

A Metal build always produces a single `tensorcore.metallib`; which `.metal`
files go into it depends only on the SDK gate, never on which chip the build
host happens to have.

---

## 8. Runtime gates

The dispatch layer reads `tc_device_info` and the capability masks at op time
and skips paths the hardware doesn't support. There is no install-time
configuration: one binary per backend set, every supported device.

Environment overrides, all read via `getenv` at dispatch time with no init
step:

| Variable | Effect |
|---|---|
| `TC_METALLIB=<path>` | override the `tensorcore.metallib` location |
| `TC_TRACE=1` | emit per-dispatch trace records (`lib/core/trace.cpp`) |
| `TC_AUTOTUNE` | control the autotune sweep / cache |
| `TC_USE_128_TILE=1` | opt into the 128x128 GEMM tile |
| `TC_USE_ASYNC`, `TC_USE_ASYNC_128`, `TC_USE_ASYNC_DB` | select async-DMA GEMM variants |
| `TC_USE_MPS_GEMM=1` | force the MPS GEMM path |
| `TC_Q4_USE_V1=1` | use the original Q4_0 GEMV kernel for comparison |
| `TC_USE_AVX2_GEMM`, `TC_USE_NEON_GEMM`, `TC_USE_AMX_GEMM` | opt into an in-tree CPU micro-kernel |
| `TC_AVX2_THREADS`, `TC_AMX_THREADS` | CPU micro-kernel thread counts |
| `TC_USE_CUDA_GEMM`, `TC_DISABLE_CUDA_GEMM`, `TC_CUDA_GEMM`, `TC_CUDA_FP16_ACCUM` | CUDA GEMM routing and accumulate precision |
| `TC_USE_HIP_GEMM`, `TC_DISABLE_HIP_GEMM`, `TC_HIP_GEMM` | HIP GEMM routing |
| `TC_GLOO_RING`, `TC_GLOO_NO_RING`, `TC_GLOO_RING_CONNECT_TIMEOUT_MS`, `TC_GLOO_ADVERTISE_HOST(S)`, `TC_GLOO_TRACE` | Gloo TCP topology, rendezvous, and logging |
| `TC_DILOCO_ROUND_IDLE_TIMEOUT_SEC` | bound a stalled DiLoCo round |
| `TC_MESH_ALLREDUCE_ALGORITHM`, `TC_MESH_DEBUG` | mesh collective algorithm and logging |
| `TC_TRANSPORT_AUTH_TIMEOUT_MS` | transport identity handshake timeout |
| `TC_NVME_TIER_DIR` | backing directory for `TC_TIER_L3_LOCAL_NVME` |

---

## 9. What this design optimizes for

- **Read-the-code-in-an-afternoon.** C, ObjC++, CUDA C++, and Metal. No
  codegen, no template metaprogramming beyond function constants.
  `tensorcore.h` plus `lib/ops/gemm.mm` is enough to understand most of the
  library.
- **One library per backend set, every device in it.** Family and architecture
  detection at runtime, SDK detection at build time. Don't ship per-chip
  binaries.
- **Visible dispatch.** `tc_last_backend()`, `tc_cuda_last_kernel_name()`, and
  `TC_TRACE` mean you can always name the code that ran. No black boxes.
- **Bitwise reproducibility where it is claimed.** Paged decode is bitwise
  M-invariant, Metal matches its C reference bit for bit, and compaction is
  byte-identical to the CPU path — these are tested properties, not aspirations.
- **Fall back gracefully.** Old chips, new chips, odd shapes: a slower correct
  result, not a failure. Except where silent degradation would be worse than an
  error, in which case you get the error.

## 10. What this design does *not* try to do

- **Graph capture and scheduling.** `tc_compile` is a roadmap item, not a
  v0.2.0 feature.
- **Framework-level op fusion.** We ship a handful of hand-fused kernels
  (`tc_fused_rmsnorm_gemv`, `tc_fused_layernorm_gemv`) and stop there.
- **Multi-tenant scheduling.** One process, one context. Want N, run N.
- **An IR.** Eshkol has one; we don't.

---

## 11. Where to go next

- **Use it:** [api_overview.md](api_overview.md),
  [api_reference.md](api_reference.md),
  [integrating_tensorcore.md](integrating_tensorcore.md),
  [deployment.md](deployment.md)
- **Extend it:** [extending.md](extending.md), [kernels.md](kernels.md),
  [CONTRIBUTING.md](../CONTRIBUTING.md), `kernels/metal/`
- **Diagnose it:** `tc_last_backend()` + [troubleshooting.md](troubleshooting.md),
  [observability.md](observability.md)
- **Per-op detail:** [gemm.md](gemm.md), [attention.md](attention.md),
  [glc_kv_decode.md](glc_kv_decode.md),
  [training_kernels.md](training_kernels.md), [conv2d.md](conv2d.md),
  [quantized.md](quantized.md), [gguf.md](gguf.md),
  [riemannian_and_quantum.md](riemannian_and_quantum.md)
- **Numerics:** [numerics.md](numerics.md), [dtypes.md](dtypes.md),
  [precision_emulation.md](precision_emulation.md),
  [memory_model.md](memory_model.md)
- **Scale out:** [distributed.md](distributed.md), [diloco.md](diloco.md),
  [training_loop.md](training_loop.md), [transport_auth.md](transport_auth.md)
- **Backends:** [family_gating.md](family_gating.md),
  [cuda_comparison.md](cuda_comparison.md),
  [amd_hip_first_run.md](amd_hip_first_run.md)
- **Evidence:** [releases/0.2.0.md](releases/0.2.0.md),
  [benchmarks.md](benchmarks.md), [cross_device_perf.md](cross_device_perf.md),
  [hardware_evidence_contribution.md](hardware_evidence_contribution.md)
