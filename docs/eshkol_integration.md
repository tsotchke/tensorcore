# Integrating tensorcore into Eshkol (`v1.4.0`)

`tensorcore` exposes a C11 ABI (`include/tensorcore/tensorcore.h`, `324` exported symbols) paired with a flat Eshkol FFI bridge (`include/tensorcore/eshkol_bridge.h`, `lib/c_api/eshkol_bridge.c`, and `eshkol/tensorcore.esk`) aligned with **Eshkol `v1.4.0`**.

**Status:** Runtime-proven on both **Apple Silicon Metal** (`Apple8` M2 Ultra & `Apple10` M5 Pro) and **portable CPU**. Live native JIT execution via `eshkol-run -L /usr/local/lib -l tensorcore -r` verifies runtime capabilities v1 discovery, DiLoCo v2 capability projections, buffer allocation/sizing, FP32 GEMM, and extended FlashAttention-2 (`GQA + causal + sliding window`).

## Canonical Eshkol `v1.4.0` Adapter vs. Compatibility Bridge

Eshkol `v1.4.0` owns its compiler-side `eshkol_tc_*` adapter (`inc/eshkol/tensorcore_adapter.h`, `lib/bridge/tensorcore_adapter.cpp`) linking against `tensorcore::tensorcore_shared` and `tensorcore/capabilities.h`. TensorCore's `tc_eshkol_*` surface in `include/tensorcore/eshkol_bridge.h` and `eshkol/tensorcore.esk` provides 1:1 parity with the `v1.4.0` surface for direct `-ltensorcore` linking and compatibility through Eshkol `1.4.x`.

## Eshkol `v1.4.0` Surface (`eshkol/tensorcore.esk`)

| Eshkol Export | C Bridge Symbol (`tc_eshkol_*`) | Purpose |
|---|---|---|
| `tc-adapter-available?` / `tc-adapter-status` / `tc-last-status` | `tc_eshkol_adapter_available`, `tc_eshkol_adapter_status`, `tc_eshkol_last_status` | Adapter health & thread-local last status |
| `tc-runtime-capabilities-abi-version` / `tc-runtime-capabilities-status` / `tc-runtime-capabilities` | `tc_eshkol_runtime_capabilities_*`, `tc_eshkol_{known,available}_capability_mask`, `tc_eshkol_{compiled,available}_backend_mask` | Versioned v1 runtime capability & backend discovery |
| `tc-supports-diloco?` / `tc-supports-diloco-capability-query?` / `tc-supports-diloco-state-abi-v2?` | `tc_eshkol_supports_diloco`, `tc_eshkol_supports_diloco_capability_query`, `tc_eshkol_supports_diloco_state_abi_v2` | Eshkol `v1.4.0` DiLoCo v2 capability projections |
| `tc-init` / `tc-shutdown` / `tc-device-info` / `tc-device-name` | `tc_eshkol_init`, `tc_eshkol_shutdown`, `tc_eshkol_device_*` | Context lifecycle & Apple/CUDA/CPU device inspection |
| `tc-buffer-alloc` / `tc-buffer-from-ptr` / `tc-buffer-free` / `tc-buffer-map` / `tc-buffer-size` | `tc_eshkol_buffer_alloc`, `tc_eshkol_buffer_from_ptr`, `tc_eshkol_buffer_free`, `tc_eshkol_buffer_map`, `tc_eshkol_buffer_size` | Unified-memory buffer management & zero-copy external views |
| `tc-dtype-code` (`'f16`, `'bf16`, `'f32`, `'i8`, `'i32`) | `tc_eshkol_dtype_{f16,bf16,f32,i8,i32}` | Dynamic dtype enum accessors compiled from `tensorcore/dtype.h` |
| `tc-gemm`, `tc-gemm-fp16`, `tc-gemm-fp32`, `tc-gemm-bf16` | `tc_eshkol_gemm` | Row-major `alpha * op(A) @ op(B) + beta * C` |
| `tc-attention-forward`, `tc-attention-forward-ex` | `tc_eshkol_attention_forward`, `tc_eshkol_attention_forward_ex` | FlashAttention-2 (explicit dtype, GQA/MQA `kv_heads`, causal, sliding window, ALiBi) |
| `tc-last-backend` / `tc-last-backend-name` / `tc-version` / `tc-status-string` | `tc_eshkol_last_backend_code`, `tc_eshkol_last_backend`, `tc_eshkol_version`, `tc_eshkol_status_string` | Backend diagnostics & status formatting |

Additional domain-specific Eshkol modules live in `eshkol/`:
`poincare.esk`, `lorentz.esk`, `sphere.esk`, `product_manifold.esk`, `riemannian_adam.esk`, `phase_attention.esk`, `quantum_gates.esk`, `sparse_gemm.esk`, `remote_tensor.esk`, and `lorentz_diloco_verifier.esk`.

## Quickstart (Installed `/usr/local` SDK)

```sh
# 1. Build and install TensorCore (libtensorcore.dylib + tensorcore.metallib + headers)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix /usr/local

# 2. Run an Eshkol program directly against libtensorcore on GPU
DYLD_LIBRARY_PATH=/usr/local/lib eshkol-run \
  -I ./eshkol \
  -L /usr/local/lib -l tensorcore \
  -r ./eshkol/hello_tensorcore.esk
```

To build Eshkol itself with its canonical `eshkol_tc_*` adapter enabled against TensorCore:

```sh
cmake -S /path/to/eshkol -B build-eshkol \
  -DESHKOL_TENSORCORE_ENABLED=ON \
  -DCMAKE_PREFIX_PATH=/usr/local
cmake --build build-eshkol -j
```

## Calling Convention

- Opaque handles (`tc_context*`, `tc_buffer*`) cross the FFI as boxed pointers (`ptr`).
- Status codes return as `i32` (`0` = `TC_OK`), with the most recent status recorded in thread-local `tc_eshkol_last_status()`.
- `tc_eshkol_buffer_map` returns a CPU-addressable pointer with zero copy on Apple Silicon unified memory.
- `tc_eshkol_buffer_from_ptr` wraps externally owned page-aligned storage without taking ownership (`tc_eshkol_buffer_free` releases only the wrapper).
- All `tc_eshkol_*` exports are listed in `cmake/tensorcore.exports` and mirrored 1:1 in `python/tensorcore/__init__.py` (enforced by ICC's `INV-public-export-python-keyspace` invariant).

## See Also

- [api_reference.md](api_reference.md) — full C ABI surface (`324` symbols across `39` headers).
- [webgpu.md](webgpu.md) — WebGPU WGSL compute backend (`bindings/webgpu/`).
- [architecture.md](architecture.md) — internal dispatch, pipeline cache, buffer pool, and fallback ladder.
- [releases/0.2.0.md](releases/0.2.0.md) — `v0.2.0` hardware qualification and ecosystem receipts.
