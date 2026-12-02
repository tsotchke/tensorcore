# tensorcore architecture

The library consists of four backends behind one public C ABI, six language
bindings above that ABI, the runtime subsystems the kernels depend on, and a
dispatch layer that routes a call such as `tc_gemm(...)` to a specific backend
kernel.

Version: **v0.2.0**. The hardware claims in this document hold only within the
qualification scope recorded in [releases/0.2.0.md](releases/0.2.0.md), and
every number below was measured on a physical host.

---

## 1. Library structure

tensorcore is a **C11 shared library** (`libtensorcore`) with four backends
behind one ABI. It contains a fixed set of kernels, a dispatch layer in front of
them, and the runtime services those kernels require, namely device lifecycle,
pipeline cache, buffer pool, autotune, memory tiering, and collectives. The
library has no computation graph, no intermediate representation, and no
scheduler.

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

Every public entry point ends in one of the following:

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

`i8` GEMM on Metal has no simdgroup path, because public MSL has no integer
matrix element type. `supports_i8_simdgroup` is therefore always false, and
`TC_DTYPE_I8` is served by the tested **MPS** path (i8 -> fp32 compute ->
i32 accumulate).

Qualification on **Apple M2 Ultra (Apple8, macOS arm64)** recorded Metal Release
CTest 59 of 59 cases passing, GPU numerical controls 12 of 12, and ASan+UBSan
40 of 40 with zero diagnostics. See [family_gating.md](family_gating.md).

Measured kernel timings on M2 Ultra at `H=32, Sq=Sk=4096, causal`:

| Kernel | v0.1.x | v0.2.0 | Speedup | vs MLX (rel RMS) |
|---|---|---|---|---|
| FlashAttention-2 fwd `D=64` | 19.7 ms | **7.23 ms** | 2.73x | 2.60e-4 |
| FlashAttention-2 fwd `D=128` | 41.0 ms | **12.87 ms** | 3.19x | 2.62e-4 |
| FP16 GEMM `4096^3` | — | **21.22 TFLOPS** (6.48 ms) | — | exceeds MPS FP32 (20.66 TFLOPS) |

### 2.2 NVIDIA CUDA (production)

`-DTC_ENABLE_CUDA=ON`. Direct CUDA/cuBLAS backend in `lib/cuda/`, with
hand-written kernels for the paths cuBLAS does not cover
(`glc_kv_decode.cu`, `riemannian_adam.cu`, `training.cu`).

The full CUDA Release CTest suite passes **45 of 45 cases** on each of the
following physical devices:

| Device | Arch | Toolkit |
|---|---|---|
| A100-SXM4-40GB | `sm_80` | CUDA 12.9.41 |
| GeForce RTX 3090 | `sm_86` | CUDA 12.4.131 |
| H100 80GB HBM3 | `sm_90` | CUDA 12.9.41 |
| RTX PRO 6000 Blackwell Server Edition | `sm_120` | CUDA 12.9.41 |

If `A`, `B`, and `C` all point into CUDA managed or device memory, cuBLAS
dereferences the user pointers directly (`cublas_sgemm_managed`, zero copies).
Otherwise the backend stages through `cudaMalloc` plus H2D/D2H copies.
`tc_cuda_last_kernel_name()` indicates which of the two routes ran. fp16 is
routed through `cublasGemmEx` with `CUBLAS_GEMM_DEFAULT_TENSOR_OP`.

See [cuda_comparison.md](cuda_comparison.md) and `include/tensorcore/cuda.h`
(`tc_cuda_init`, `tc_cuda_is_active`, `tc_cuda_device_count`,
`tc_cuda_device_at`, `tc_cuda_select_device`).

### 2.3 Portable CPU (production)

`-DTC_ENABLE_METAL=OFF` with no GPU backend selects the portable CPU backend,
which is also the reference every other backend is checked against. It is
implemented in C and C++ in `lib/ops/*_cpu.cpp` and `lib/core/device_cpu.cpp`,
with no GPU dependency and no Objective-C.

The suite passes on **macOS arm64** (Portable CPU Release CTest),
**Linux x86_64**, and **native Windows 11 x86_64** (MSYS2 UCRT64 GCC/Ninja,
Release CTest **41 of 41 cases**).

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

The in-tree SIMD kernels are opt-in in v0.2.0 so that they can be compared
directly against the BLAS delegate, which remains the default. `TC_AVX2_THREADS` and
`TC_AMX_THREADS` size their thread pools.

The portable CPU backend also implements the full Riemannian, quantum, and
paged decode op set, so a CPU-only build is functionally complete.
`lib/ops/unsupported_cpu.cpp` lists the ops that report `TC_ERR_UNSUPPORTED`
instead of silently degrading.

### 2.4 AMD ROCm / HIP (experimental)

`-DTC_ENABLE_HIP=ON` selects this backend and requires chipStar, LLVM 19, and
SPIR-V. `lib/hip/` provides device enumeration and GEMM (`hipBLAS`), with
`tc_hip_vendor_t` distinguishing AMD from other HIP-capable vendors.

**Status: experimental, pending external hardware qualification.** No physical
AMD device run is part of the v0.2.0 receipts, and `scripts/ci_amd_smoke.sh`
requires a dedicated host. The path is build-verified only. See
[amd_hip_first_run.md](amd_hip_first_run.md) and `lib/hip/README.md`.

### 2.5 Fallbacks

`lib/fallback/mps_gemm.mm` provides a MetalPerformanceShaders GEMM that accepts
any shape on any chip and serves the i8 route, and
`lib/fallback/accelerate_gemm.c` provides `cblas_sgemm` as the bit-exact CPU
reference. Both are compiled into every Apple build.

---

## 3. Public surface (39 headers, 304 symbols)

`scripts/release_smoke.sh` asserts **304 of 304 exports** on a clean HEAD. The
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

Dtype values are numbered so that dispatch tables can index by
`(uint8_t)dtype`, and the numbering is **append-only and never renumbered**.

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

v0.2.0 includes six language bindings, all at export parity with the C ABI.

| Binding | Path | v0.2.0 verification |
|---|---|---|
| Python (ctypes) | `python/tensorcore/` | CTest `python_basic`; full FFI parity |
| PyTorch autograd | `bindings/pytorch/` | opt-in `bmm`, `addmm`, `baddbmm`; 3-step PyTorch-MPS mixed-precision transformer-block parity, `loss rel_rms = 2.66e-5` |
| Rust | `bindings/rust/tensorcore-rs` | `tensorcore-rs 0.2.0`, 15 of 15 tests plus doc-test |
| SwiftPM | `bindings/swift/TensorCore` | 12 of 12 tests |
| WASM | `bindings/wasm/` | 10 of 10 tests |
| Eshkol | `eshkol/*.esk` | bridge smoke via `tensorcore_bridge_smoke.esk` |

In the Eshkol bridge, `eshkol/tensorcore.esk` declares `__tc-*` names through
Eshkol's `extern` form and links them to the `tc_eshkol_*` C helpers exported by
`libtensorcore`.
`eshkol/bridge/tensorcore_codegen.cpp` remains as an optional raw-ABI
declaration file for compiler-side integrations. The geometry and distributed
ops have their own `.esk` modules (`lorentz.esk`, `poincare.esk`,
`sphere.esk`, `product_manifold.esk`, `riemannian_adam.esk`,
`quantum_gates.esk`, `phase_attention.esk`, `sparse_gemm.esk`,
`remote_tensor.esk`). See [eshkol_integration.md](eshkol_integration.md),
[python.md](python.md), and `bindings/wasm/README.md`.

Moonlab's `quantum_simulator` `tensorcore_bridge`, an external consumer, runs
with 0 failures against `tensorcore 0.2.0`.

---

## 5. Source layout by file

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
   `supports_i8_simdgroup` is always false, because public MSL has no integer
   matrix element type.
4. Build the default `MTLCommandQueue`.
5. Locate and load `tensorcore.metallib` (search order in
   [integrating_tensorcore.md](integrating_tensorcore.md)).
6. On CUDA builds, auto-attempt `tc_cuda_init()`; on HIP builds,
   `tc_hip_init()`. Failure at this step is non-fatal, so the context stays
   valid and dispatch falls through to the remaining backends.
7. Initialize the pipeline cache, which is lazy in that pipelines compile on
   first use and never at init, and the buffer pool, which starts empty and
   fills as buffers are allocated.
8. Assemble the capability bitmasks.

`tc_init` is idempotent, meaning that a second call returns
`TC_ERR_ALREADY_INITIALIZED`, and it is safe from multiple threads because the
global context is guarded.

**`tc_shutdown`**: drain pending command buffers on the default stream, release
the pipeline cache, release the buffer pool, drop the command queue and device.
The handle is invalid afterwards; a later `tc_init` yields a fresh context.

### 6.2 Pipeline cache

Compiling an `MTLComputePipelineState` from an `MTLFunction` costs
approximately 5 to 50 ms per kernel, which is prohibitive if repeated on every
call. `lib/core/pipeline_cache.mm` therefore compiles each kernel at most once,
keyed by:

- function name (e.g. `gemm_f16_64x64`), and
- the **set of function-constant values** bound to it.

Entries live for the process lifetime. Function constants allow one `.metal`
source to produce many specialized pipelines without runtime branches and
without preprocessor macros:

```metal
constant bool g_causal   [[function_constant(0)]];
constant bool g_use_lse  [[function_constant(1)]];
constant uint g_head_dim [[function_constant(2)]];
```

The host binds an `MTLFunctionConstantValues` at pipeline creation and Metal
specializes the AIR. This mechanism is used for `gemm_simdgroup.metal` (dtype,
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
until `tc_shutdown`. Storage is `MTLStorageModeShared`, which is unified memory
that is CPU-mappable and coherent without explicit synchronization on Apple
Silicon, per Apple's documented memory model for `Shared` storage on unified
memory architecture parts. CUDA buffers
are managed memory (`lib/cuda/buffer.cpp`) so the same `tc_buffer_map` contract
holds. See [memory_model.md](memory_model.md).

### 6.4 Autotune

`lib/core/autotune.cpp` is the host-side heuristic that picks tile shapes:

- `tc_autotune_gemm_tile_for_family(family, dtype, M, N, K)` -> `tc_gemm_tile`
  (BM/BN/BK plus simdgroup layout).
- `tc_autotune_attention_tile_for_family(family, head_dim)` ->
  `tc_attention_tile` (Br, Bc, K-block) sized to the threadgroup-memory budget
  at that head_dim.
- `tc_autotune_run_sweep(...)`, `tc_autotune_load_cache(...)`, and
  `tc_autotune_save_cache(...)`, which run the per-host sweep and persist it as
  a JSON file read at init. `TC_AUTOTUNE` controls it at runtime.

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

Activation checkpointing (`checkpoint.h`) is built on the tier subsystem, and in
v0.2.0 the two share residency accounting:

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
`tc_memory_tier_usage(ctx, TC_TIER_L0_DEVICE, ...)` remains accurate under
checkpointing. The counters `tc_checkpoint_total_bytes_discarded`,
`tc_checkpoint_count_resident`, and `tc_checkpoint_count_discarded` expose that
contract to callers. See [observability.md](observability.md).

### 6.6 The dispatch ladder

Every op has a backend ordering, and the backend that served a given call is
observable afterwards. The full GEMM ordering is:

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

Check this value first when an op is slower than expected. Observing
`TC_BACKEND_MPS` or `TC_BACKEND_ACCELERATE_CPU` where
`TC_BACKEND_SIMDGROUP_MATRIX` was expected indicates a kernel-coverage gap.

GEMM, attention, training, conv2d, quantized, TensorOps, and the portable CPU
implementations all record their serving backend. Metadata, memory-tier,
checkpoint, and distributed-control calls intentionally leave it unchanged.

Attention has a shorter ladder. On Metal builds only the simdgroup path exists,
and an unsupported head dimension returns `TC_ERR_UNSUPPORTED_DTYPE` instead of
falling back silently. CPU-only builds use the portable attention
implementation.

### 6.7 Streams

A `tc_stream` is an `MTLCommandBuffer` that stays open across dispatches. The
async APIs (`tc_gemm_async`, `tc_attention_forward_async`,
`tc_gemv_quantized_async`, `tc_attention_decode_splitk_encode`) encode into the
stream's pending buffer without committing; `tc_stream_sync` commits and waits.

Stream batching governs decode throughput. The Q4_0 7B inference harness
reaches **186 tokens per second at 632 GB/s** on M2 Ultra when the per-token
GEMVs are batched into one stream. That rate is approximately 85% of the
theoretical LPDDR5 bandwidth of the M2 Ultra. Without the stream, the
command-buffer round trip dominates the per-GEMV cost and throughput falls. The
default stream, selected by passing `NULL` to a non-async API, commits and waits
on every call, so it is an ergonomic convenience. See [inference.md](inference.md).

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
`quorum_floor`. In v0.2.0, Euclidean and Lorentz outer-Adam moments persist
across rounds, and `stop_elastic_peer` closes a late-write divergence in
elastic membership, which is covered by a deterministic 3-rank
`late-write-drop` two-round survivor convergence regression.
`TC_DILOCO_ROUND_IDLE_TIMEOUT_SEC` bounds a stalled round.

**Mesh collectives** (`mesh_collective.cpp`) add group management, tagged
collectives with explicit tag release, and algorithm selection
(`TC_MESH_ALLREDUCE_ALGORITHM` forces centralized, all_to_all, or auto) above
the transport. `tc_mesh_group_init_authenticated` binds a transport identity
from `transport_auth.h`.

The single-host ring is exercised by `tests/test_distributed_ring.c`, which uses
threads and shared memory to check algorithm correctness, and by
`tests/test_distributed_ring_fork.c`, which uses `fork()` and socketpairs to
reproduce the process topology a hardware transport would use. Both are
bit-exact validated for 4 ranks of 1024 fp32 elements each.

See [distributed.md](distributed.md), [diloco.md](diloco.md),
[transport_auth.md](transport_auth.md),
[mesh_resource_scheduler.md](mesh_resource_scheduler.md), and
[training_loop.md](training_loop.md).

### 6.9 Riemannian and quantum ops

tensorcore implements non-Euclidean geometry ops in the library itself. The
supported manifolds are the Poincaré ball, Lorentz hyperboloid, sphere, torus,
Stiefel manifold, Lie groups, and arbitrary product manifolds, each with a
metric tensor, exponential and logarithmic maps, parallel transport, and
geodesic distance. Holonomic ops provide curvature-aware transport, and
`riemannian_adam.h` provides the matching optimizers for Euclidean, Lorentz,
Stiefel, and Poincaré parameters.

The following defects in these paths were corrected in v0.2.0:

- The CUDA `riemannian_adam_lorentz_kernel` had a multi-warp `vr[0]` race for
  `D > 32`; it is fixed in `lib/cuda/riemannian_adam.cu`.
- Stiefel polar retraction (`lib/ops/riemannian_adam_cpu.cpp`) now uses
  Frobenius-norm scaling with a convergence-checked Newton-Schulz iteration and
  a twice-reorthogonalized modified Gram-Schmidt fallback for ill-conditioned
  matrices. Zero, non-finite, and rank-deficient inputs are rejected with
  `TC_ERR_INVALID_ARG` instead of returning unspecified values.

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

Each page carries **independent formats** for its payloads, which are RoPE'd
keys, non-RoPE'd keys, and values. Each payload format is drawn from `FP32`,
`Q8_0`, `TQ4`, `TQ3`, and `TQ2P5`. The key split is asymmetric (`64/192/256`, 4 KV heads against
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

The CUDA kernels are built with `--fmad=false --prec-div=true
--prec-sqrt=true` so that **bitwise M-invariance** holds, meaning that decoding
the same pages with a batch of 1, 4, or 16 produces output with **0 differing
bits**. `test_glc_kv_decode` verifies this on `sm_80`, `sm_86`, `sm_90`, and
`sm_120`, with CPU parity at `max_diff = 5.960e-08` and async in-VRAM
compaction byte-identical to the CPU reference across the full
`Q8_0 -> TQ4 -> TQ3 -> TQ2P5` chain.

The generic path, `attention_decode.h`, provides the equivalent guarantee on
Metal. `tc_attention_decode_splitk` and the pure-C
`tc_attention_decode_splitk_ref` are **bitwise equal** on the same inputs, and
CPU and Metal paged decode share one bounds-validation implementation. See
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
and skips paths the hardware does not support. There is no install-time
configuration, because one binary per backend set serves every supported device.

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

## 9. Design priorities

- **Source readability.** The library is written in C, ObjC++, CUDA C++, and
  Metal, with no code generation and no template metaprogramming beyond
  function constants. `tensorcore.h` and `lib/ops/gemm.mm` together cover most
  of the library's behavior.
- **One library per backend set, covering every device in that set.** Family
  and architecture detection occur at runtime, and SDK detection occurs at
  build time, so no per-chip binaries are produced.
- **Observable dispatch.** `tc_last_backend()`,
  `tc_cuda_last_kernel_name()`, and `TC_TRACE` identify the code path that ran
  for any dispatch.
- **Bitwise reproducibility where it is claimed.** Paged decode is bitwise
  M-invariant, Metal output matches its C reference bit for bit, and compaction
  is byte-identical to the CPU path. Each of these is covered by a test.
- **Graceful fallback.** On older chips, newer chips, and shapes outside kernel
  coverage, a slower correct result is produced. Where silent degradation would
  be worse than a failure, the call returns an error instead.

## 10. Functionality outside the scope of this library

- **Graph capture and scheduling.** `tc_compile` is a roadmap item and is absent
  from v0.2.0.
- **Framework-level op fusion.** The library provides only the hand-fused
  kernels `tc_fused_rmsnorm_gemv` and `tc_fused_layernorm_gemv`.
- **Multi-tenant scheduling.** One process holds one context, so N tenants
  require N processes.
- **An intermediate representation.** Eshkol provides one; tensorcore does not.

---

## 11. Further documentation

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
