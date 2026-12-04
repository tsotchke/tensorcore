# tensorcore

**A cross-platform tensor, geometric, and distributed runtime, with Apple Metal, NVIDIA CUDA, and portable CPU backends at ABI parity.**

`tensorcore` exposes one C11 ABI (`39` public headers, `324` exported symbols) across **Apple Metal**, **NVIDIA CUDA (`sm_80` / `sm_86` / `sm_90` / `sm_120`)**, **WebGPU (WGSL compute)**, **portable Linux / macOS / Windows CPU**, and **experimental AMD ROCm/HIP**, from a single library binary. Seven language/runtime bindings use that ABI, covering **C/C++, Python, PyTorch, Rust, SwiftPM, WebAssembly, and WebGPU**, plus a full **Eshkol `v1.4.0`** FFI bridge.

## Release Status for `v0.2.0`

Each row below records a physical-hardware test run on the `v0.2.0` release tree with **0 failures**. A surface is listed as qualified only where such a run exists, so an implemented code path without a runtime receipt is not listed as supported.

| Surface | Hardware Verified | Qualification Receipt |
|---|---|---|
| **Apple Metal (`Apple8`)** | Apple M2 Ultra (76-core GPU) | **61/61** Metal Release CTest, **12/12** GPU numerical controls, **79/79** adversarial math/physics stress checks, **2,223/2,223** differential fuzz checks (`TC_FUZZ_SCALE=3`), PyTorch-MPS 3-step parity (`loss rel_rms = 2.66e-5`), clean-HEAD `release_smoke.sh` (`REQUIRE_GPU=1`, 324/324 exports, 0 privacy findings) |
| **Apple Metal 4 (`Apple10`)** | Apple M5 Pro (16-core GPU, 24 GB, macOS 27.0, SDK 27.2) | **60/60** Metal 4 Release CTest (including `test_stress_adversarial` & `test_fuzz_differential`), accepted `Apple10` / `mpp::tensor_ops` runtime receipt (`bf16_sg=yes`, `tensorops_m5=yes`), BF16 GEMM **25.46 TFLOPS** (`NT`) / **25.10 TFLOPS** (`NN`) & FP16 **25.33 TFLOPS** (`NT`) / **23.66 TFLOPS** (`NN`) (`4096³`, beating Apple MPS FP16 `21.38 TFLOPS`), Metal 4 FlashAttention-2 **8.03 ms (`17.11 TFLOPS`, `2.05×` over `simdgroup_matrix`)**, 7B Q4_0 **81.8 tok/s (`277.5 GB/s`)** |
| **NVIDIA CUDA (`sm_80`)** | NVIDIA A100-SXM4-40GB (CUDA 12.9) | **45/45** CUDA Release CTest, `test_glc_kv_decode` bitwise M-invariant (`0` differing bits, CPU parity `max_diff = 5.960e-08`, async in-VRAM compaction byte-identical) |
| **NVIDIA CUDA (`sm_86`)** | NVIDIA GeForce RTX 3090 (CUDA 12.4) | **45/45** CUDA Release CTest, `test_glc_kv_decode` bitwise M-invariant (`0` differing bits, `max_diff = 5.960e-08`, zero CPU bounce) |
| **NVIDIA CUDA (`sm_90`)** | NVIDIA H100 80GB HBM3 (CUDA 12.9) | **45/45** CUDA Release CTest, `test_glc_kv_decode` bitwise M-invariant (`0` differing bits, `max_diff = 5.960e-08`) |
| **NVIDIA CUDA (`sm_120`)** | NVIDIA RTX PRO 6000 Blackwell (CUDA 12.9) | **45/45** CUDA Release CTest, `test_glc_kv_decode` bitwise M-invariant (`0` differing bits, `max_diff = 5.960e-08`) |
| **WebGPU (`WGSL`)** | Apple M2 Ultra via Chrome Dawn/Metal + Node v24 & Bun 1.3 | **15/15** real-GPU differential checks (64×64 tiled GEMM `NN/NT/TN/TT`, FlashAttention-2 causal/GQA/window/ALiBi, RMSNorm, LayerNorm, Softmax, SwiGLU, RoPE, Q4_0/Q8_0 GEMV, Poincaré, Quantum 1q gate) + **39/39** Node/Bun CPU-fallback checks |
| **Native Windows 11 (`x86_64`)** | Windows 11 MSYS2 UCRT64 (GCC/Ninja) | **41/41** Windows Release CTest (0 failures) |
| **Portable CPU & Sanitizers** | macOS arm64 / Linux x86_64 | Portable CPU CTest + **ASan+UBSan** CTest & fuzz/stress suites (**79/79** + **742/742**, 0 sanitizer diagnostics) |
| **Distributed DiLoCo v2** | Multi-rank fork & TCP transports | Legacy 32-byte v1 + sized 36-byte v2 ABI (`tc_diloco_init_ex`), packed FP8 E4M3 (`4.0×` against dense FP32) & SignSGD (`31.0×`) wire transport, elastic dropout-tolerant quorum, Euclidean & Lorentz outer Adam |
| **Ecosystem & Bindings** | macOS / Linux / Windows / Browser | Python ctypes + PyTorch autograd (`bmm`/`addmm`/`baddbmm`), Rust `tensorcore-rs 0.2.0` (**15/15 + doc**), SwiftPM (**12/12**), WebAssembly (**10/10**), **WebGPU** (**15/15 GPU + 39/39 CPU**), **Eshkol `v1.4.0`** live JIT GPU smoke, **Moonlab** (`30/30` PASS), **QGTL** SIGKILL checkpoint recovery (`38 ms` PASS) |
| **Pending External Hardware** | Physical AMD ROCm | Physical AMD ROCm/HIP (`scripts/ci_amd_smoke.sh`) remains unqualified until run on dedicated hardware |

See **[docs/releases/0.2.0.md](docs/releases/0.2.0.md)** for the full release notes and **[CHANGELOG.md](CHANGELOG.md)** for version history.

```
                          ┌────────────────────────────────────────┐
                          │               tensorcore               │
                          │  ─ tc_gemm / tc_sparse_24_gemm         │ ← cuBLAS / cuSPARSELt
                          │  ─ tc_attention_* / tc_glc_kv_decode_* │ ← FlashAttention-2 / Paged KV
                          │  ─ tc_conv2d_* / tc_rmsnorm / RoPE     │ ← cuDNN ops & fused norms
                          │  ─ tc_swiglu / softmax / AdamW         │ ← training kernels
                          │  ─ tc_gemv_quantized / tc_gguf_*       │ ← Q4_0 / Q8_0 / GGUF v3
                          │  ─ tc_poincare / lorentz / sphere /    │ ← Riemannian geometry &
                          │    stiefel / lie_groups / quantum_*    │   quantum primitives
                          │  ─ tc_allreduce / tc_diloco_*          │ ← NCCL / Gloo TCP / DiLoCo
                          └───────────────────┬────────────────────┘
                                              │
                ┌─────────────────────────────┼─────────────────────────────┐
                ▼                             ▼                             ▼
    ┌───────────────────────┐     ┌───────────────────────┐     ┌───────────────────────┐
    │  Apple Silicon GPU    │     │  NVIDIA CUDA GPUs     │     │  Portable CPU         │
    │  ─ simdgroup_matrix   │     │  ─ sm_80 / sm_86      │     │  ─ Accelerate / BLAS  │
    │  ─ async_copy DMA     │     │  ─ sm_90 / sm_120     │     │  ─ NEON / AVX2 / AMX  │
    │  ─ Metal 4 (M5+)      │     │  ─ cuBLAS / CUDA-C    │     │  ─ macOS/Linux/Win11  │
    └───────────────────────┘     └───────────────────────┘     └───────────────────────┘
```

## Measured Performance (`v0.2.0` on Apple M2 Ultra)

All Apple Silicon numbers below were measured on **Apple M2 Ultra (76-core GPU, `Apple8`, unified memory)** using the release CMake build (`ctest` 61/61 PASS). Each speedup compares the `v0.2.0` kernel against the pre-`0.2.0` tensorcore kernel on the same shapes and device.

| Component | Implementation | Measured Result |
|---|---|---|
| **`tc_gemm` FP16 (`4096³`)** | 8.0 KB `BK=16` double-buffered overlapped async DMA (`tc_gemm_f16_f32_async_db`, 4 TG/core, 1 barrier/K-block) | **21.22 TFLOPS (`6.48 ms`)**, against Apple MPS FP32 at **20.66 TFLOPS (`6.65 ms`)** on the same device |
| **`tc_attention_forward` FP16 (`D=64`)** | `Q` held permanently in registers, dual-DMA `sK`/`sV` pipeline, `diag(alpha)` rescale, branchless interior softmax (`H=32, S=4096, causal`) | **`7.23 ms`**, against `19.7 ms` for the pre-`0.2.0` kernel (`2.73×`, `mlx_rel_rms = 2.60e-4`) |
| **`tc_attention_forward` FP16 (`D=128`)** | Zero-spill `32×32` (`WM=4, WN=2`, 256 threads), dual-DMA `sK`/`sV` overlap (`H=32, S=4096, causal`) | **`12.87 ms`**, against `41.0 ms` for the pre-`0.2.0` kernel (`3.19×`, `mlx_rel_rms = 2.62e-4`) |
| **`tc_attention_backward` FP16 (`D=64`, `D=128`)** | Eliminated `sO` via 128-thread `half2`/`half4` `simd_sum` `D_i`, aliased `sdP` onto `sS`, hardware `exp2`, `simdgroup_barrier` epilogues | Numerically verified against reference & PyTorch-MPS |
| **`tc_gemv_quantized` (`Q4_0` v2 7B decode)** | Async-stream batched quantized GEMV (~76% of 800 GB/s peak bandwidth) | **`607.9 GB/s` (`179.2 tok/s`)** |
| **Fused Norm+GEMV & Training Kernels** | 64-col coalesced tiled fused RMSNorm/LayerNorm+GEMV, `half4` vectorized RMSNorm/LayerNorm, `exp2` SwiGLU | 3-step PyTorch-MPS transformer parity (`loss rel_rms = 2.66e-5`) |
| **`tc_glc_kv_decode_splitk` & Compaction** | Heterogeneous 5-format paged KV (`FP32/Q8_0/TQ4/TQ3/TQ2P5`), asymmetric RoPE/non-RoPE (`64/192/256`), QK-norm + gate, async in-VRAM compaction | **Bitwise M-invariant (`0` differing bits)** & `max_diff = 5.960e-08` across **A100, RTX 3090, H100, RTX PRO 6000** |
| **DiLoCo Packed Wire Transport** | Packed FP8 E4M3 & SignSGD across regular and elastic dropout-tolerant Gloo TCP allreduce | **`4.0×`** wire reduction for FP8 (`1028 B` per rank) and **`31.0×`** for SignSGD (`132 B`), both against `4096 B` of dense FP32 payload |

For full tables and reproduction commands, see **[docs/benchmarks.md](docs/benchmarks.md)** and **[docs/cuda_comparison.md](docs/cuda_comparison.md)**.

## Build, Test, and Installation

### 1. Build & Test (macOS Apple Silicon / Metal)

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Benchmarks & examples
./build/bench/bench_gemm
./build/bench/bench_attention
./build/bench/bench_inference_7b
./build/examples/hello_gemm
./build/examples/gguf_inspect model.gguf --load-supported
./build/examples/mesh_training_demo --inner 2 --outer 1 --checkpoint
```

### 2. Build & Test (Linux NVIDIA CUDA `sm_80` / `sm_86` / `sm_90` / `sm_120`)

```sh
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DTC_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80;86;90;120"
cmake --build build-cuda -j
ctest --test-dir build-cuda --output-on-failure
```

### 3. Build & Test (Portable CPU on Linux / Intel macOS / Windows 11)

```sh
# Linux / macOS portable CPU
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DTC_ENABLE_METAL=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

```powershell
# Windows 11 (MSVC / PowerShell or MSYS2 UCRT64)
./scripts/ci_windows_cpu.ps1
```

### 4. Install & Link (CMake, `pkg-config`, Python, Rust, Swift, WASM)

```sh
cmake --install build --prefix /usr/local
```

```cmake
find_package(tensorcore CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE tensorcore::tensorcore_shared)
```

```sh
cc main.c $(pkg-config --cflags --libs tensorcore) -o my_app
```

```sh
# Python ctypes + NumPy binding
python3 -m pip install -e . --no-build-isolation
python3 -c 'import tensorcore as tc; print(tc.version())'
```

- **PyTorch autograd ops** (`bmm`, `addmm`, `baddbmm`, FlashAttention, RMSNorm, Riemannian Adam): `bindings/pytorch/`
- **Rust (`tensorcore-rs 0.2.0`)**: **[bindings/rust/tensorcore-rs/README.md](bindings/rust/tensorcore-rs/README.md)**
- **SwiftPM (macOS / iOS / visionOS)**: **[bindings/swift/TensorCore/README.md](bindings/swift/TensorCore/README.md)**
- **WebAssembly (Emscripten)**: **[bindings/wasm/README.md](bindings/wasm/README.md)**
- **Out-of-tree C/C++ integration guide**: **[docs/integrating_tensorcore.md](docs/integrating_tensorcore.md)** and **[examples/native_sdk_consumer](examples/native_sdk_consumer)**

## Public C ABI in `include/tensorcore/*.h` (39 Headers, 304 Symbols)

The ABI is C11 and self-contained, using `extern "C"` linkage, pointer-stable handles, and explicit status codes.

- **Lifecycle & Memory:** `tc_init`, `tc_shutdown`, `tc_device_info_get`, `tc_buffer_alloc`/`_free`/`_map`/`_size`, `tc_stream_create`/`_destroy`/`_sync`, `tc_memory_tier_*`, `tc_checkpoint_*`.
- **Dense & Sparse GEMM:** `tc_gemm`, `tc_gemm_async`, `tc_gemm_batched` (FP16, BF16, FP32, INT8), `tc_sparse_24_gemm`.
- **Attention & Paged Decode:** `tc_attention_forward`/`_async`, `tc_attention_backward` (causal, GQA, sliding window, ALiBi, LSE save), `tc_attention_decode_splitk`/`_encode`, `tc_glc_kv_decode_splitk`, `tc_glc_kv_compact_page`.
- **Training & Fusion:** `tc_rmsnorm_*`, `tc_layernorm_*`, `tc_rope_*`, `tc_swiglu_*`, `tc_softmax_*`, `tc_adamw_step`, `tc_fused_rmsnorm_gemv`, `tc_fused_layernorm_gemv`, `tc_conv2d_*`.
- **Quantized Inference & GGUF:** `tc_quantize_weights`, `tc_gemv_quantized`/`_async`, `tc_gguf_open`/`_close`, `tc_gguf_load_supported_tensors`, `tc_gguf_get_llama_config`.
- **Riemannian Geometry, Lie Groups & Quantum Ops:** `tc_poincare_*`, `tc_lorentz_*`, `tc_sphere_*`, `tc_torus_*`, `tc_product_manifold_*`, `tc_so3_*`, `tc_su2_*`, `tc_metric_*`, `tc_geodesic_*`, `tc_holonomic_*`, `tc_riemannian_adam_*` (Euclidean, Poincaré, Lorentz, Sphere, Stiefel), `tc_qgate_*`, `tc_quantum_attention_*`, `tc_dm_*`, `tc_phase_attention_*`.
- **Distributed & DiLoCo:** `tc_dist_init`/`_finalize`, `tc_allreduce`, `tc_broadcast`, `tc_allgather`, `tc_barrier`, `tc_transport_auth_*`, `tc_remote_tensor_*`, `tc_mesh_collective_*`, `tc_diloco_init`/`_ex`, `tc_diloco_step`, `tc_diloco_apply_outer`, `tc_diloco_state_*`.

The complete symbol reference is **[docs/api_reference.md](docs/api_reference.md)**, with a flat symbol map in **[docs/api_overview.md](docs/api_overview.md)**.

## Apple GPU Family Gating

| Family | Chips | Native MMA dtypes | TensorOps M5 |
|---|---|---|---|
| Apple7 | M1 | fp16, fp32 | — |
| Apple8 | M2 | fp16, fp32 | — |
| Apple9 | M3, M4, A17/A18 | + bf16 | — |
| Apple10 | M5 | fp16, bf16, fp32 | Experimental; SDK 26.0+ and physical M5 evidence required |
| Apple11 | reserved ABI value | — | — |

`bf16` falls back on Apple7..8. Integer GEMM uses the tested MPS path on every Apple family because public MSL exposes no integer `simdgroup_matrix` element type. One library binary; no per-chip builds. See **[docs/family_gating.md](docs/family_gating.md)**.

## Repository Layout

```
tensorcore/
├── include/tensorcore/   ← 39 public C11 ABI headers (304 exported symbols)
├── lib/
│   ├── core/             ← Device init, pipeline cache, buffer pool, autotune, checkpoints, memory tiers
│   ├── ops/              ← Metal (.mm) & portable CPU (.cpp/.c) ops, manifolds, quantum, GLC KV decode
│   ├── cuda/             ← CUDA kernels (GEMM, training, Riemannian Adam, GLC KV decode & compaction)
│   ├── hip/              ← Experimental AMD ROCm/HIP backend
│   ├── fallback/         ← MPS + Accelerate paths
│   ├── tensorops/        ← Metal 4 / M5 TensorOps (SDK-gated)
│   ├── distributed/      ← Single-host ring, authenticated Gloo TCP, remote tensor, DiLoCo v2
│   ├── io/               ← GGUF v3 reader
│   └── c_api/            ← ABI shims & Eshkol FFI bridge
├── kernels/metal/        ← Hand-tuned .metal shaders → tensorcore.metallib
├── bindings/             ← PyTorch, Rust (tensorcore-rs), SwiftPM, WebAssembly
├── python/               ← Full-ABI Python ctypes binding
├── eshkol/               ← .esk bindings + FFI bridge
├── tests/                ← CTest correctness, ABI, fork, sanitizer, and parity suites
├── bench/                ← GEMM TFLOPS, FlashAttention, and 7B Q4_0 decode benchmarks
├── examples/             ← Compilable C/C++ & out-of-tree SDK consumer demos
└── docs/                 ← Architecture, guides, API reference, benchmarks, release notes
```

## Documentation

### Primary References
- **[0.2.0 Release Notes](docs/releases/0.2.0.md)**. Hardware qualification matrix, kernel changes, ABI additions, and upgrade notes.
- **[Documentation Hub](docs/README.md)**. Role-based reading paths and full topic index.
- **[Architecture](docs/architecture.md)**. Device lifecycle, pipeline cache, buffer pool, dispatch ladder, and autotuning.
- **[API Reference](docs/api_reference.md)**. Every public C header, struct, enum, and function.
- **[Benchmarks](docs/benchmarks.md)**. Measured M2 Ultra & cross-device performance and reproduction commands.
- **[Integrating TensorCore](docs/integrating_tensorcore.md)**. CMake, `pkg-config`, Python, and out-of-tree consumer setup.

### Subsystem Guides
- **[GLC-UNI1 Mixed-Precision KV Decode & Async Compaction](docs/glc_kv_decode.md)**. Bitwise M-invariant 5-format paged decode and GPU compaction without a CPU bounce.
- **[Riemannian Geometry, Lie Groups & Quantum Primitives](docs/riemannian_and_quantum.md)**. Poincaré, Lorentz, Sphere, Stiefel, Product Manifold, SO(3)/SU(2), Riemannian Adam, and quantum ops.
- **[GEMM](docs/gemm.md)** · **[FlashAttention-2](docs/attention.md)** · **[Training Kernels](docs/training_kernels.md)** · **[Quantized GEMV](docs/quantized.md)** · **[GGUF v3](docs/gguf.md)**
- **[Distributed & Gloo TCP](docs/distributed.md)** · **[DiLoCo v2](docs/diloco.md)** · **[Transport Auth](docs/transport_auth.md)**
- **[CUDA Comparison](docs/cuda_comparison.md)** · **[AMD ROCm/HIP First Run](docs/amd_hip_first_run.md)** · **[Apple Family Gating](docs/family_gating.md)** · **[Troubleshooting](docs/troubleshooting.md)**

### Project & Governance
- **[ROADMAP.md](ROADMAP.md)** · **[CHANGELOG.md](CHANGELOG.md)** · **[CONTRIBUTING.md](CONTRIBUTING.md)** · **[ONBOARDING.md](ONBOARDING.md)** · **[SECURITY.md](SECURITY.md)**
- **[Public Release Privacy Policy](docs/release_privacy.md)** · **[Full Index](INDEX.md)** · **[Examples](examples/README.md)** · **[Tests](tests/README.md)** · **[Benchmarks Harness](bench/README.md)**

## License

MIT. See [LICENSE](LICENSE).
