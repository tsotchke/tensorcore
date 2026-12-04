# WebGPU Compute Backend (`bindings/webgpu/`)

`@tsotchke/tensorcore-webgpu` brings TensorCore's compute substrate to WebGPU-capable browsers, Electron, Deno, and Dawn runtimes, with an automatic FP64-accurate JavaScript CPU fallback when `navigator.gpu` is unavailable.

## Architecture

The package (`bindings/webgpu/`) is a zero-dependency ES module (`src/tensorcore_webgpu.js`) paired with strict TypeScript declarations (`src/tensorcore_webgpu.d.ts`) and five WGSL compute shader modules (`shaders/*.wgsl`):

| Shader File | Compute Entry Points | Design |
|---|---|---|
| `shaders/gemm.wgsl` | `tc_gemm_f32` | `16×16` workgroup computing a `64×64` output tile (`4×4` register blocking per thread), `+1` bank-conflict-free shared-memory padding (`As[64×17]`, `Bs[16×65]`), full `NN`/`NT`/`TN`/`TT` transpose flags, arbitrary `alpha`/`beta`, and bounds-checked unaligned tails. |
| `shaders/flash_attention.wgsl` | `tc_flash_attention_f32` | Tiled online-softmax FlashAttention-2 (`BC=16`, `head_dim <= 128`) with causal masking, GQA/MQA (`kv_heads`), inclusive sliding window (`window_size`), and per-head ALiBi slopes. |
| `shaders/norm_and_act.wgsl` | `tc_rmsnorm_f32`, `tc_layernorm_f32`, `tc_softmax_f32`, `tc_swiglu_f32`, `tc_rope_f32`, `tc_adamw_f32` | 256-thread tree workgroup reductions for norms and numerically stable max-shifted softmax, plus vectorized RoPE, SwiGLU, and AdamW. |
| `shaders/quantized_gemv.wgsl` | `tc_gemv_q4_0_f32`, `tc_gemv_q8_0_f32` | GGML-compatible 32-weight block unpacking (`18 B` Q4_0, `34 B` Q8_0) with `unpack2x16float` FP16 scale decoding directly in WGSL. |
| `shaders/geometry_and_quantum.wgsl` | `tc_poincare_mobius_add_f32`, `tc_poincare_distance_f32`, `tc_qstate_apply_1q` | Boundary-clamped hyperbolic Poincaré ball ops and 1-qubit unitary state-vector gate application (`2^n` interleaved complex amplitudes). |

### Resource Management

- **Pipeline Cache:** `GPUShaderModule` and `GPUComputePipeline` instances are lazily compiled and cached by `(shaderKey, entryPoint)`.
- **Power-of-2 Buffer Pool (`GPUBufferPool`):** Storage and uniform buffers are bucketed by `(nextPow2(size), usage)` and recycled across dispatches (up to 16 buffers per bucket) to avoid per-call allocation churn.
- **Automatic Fallback:** Calling `TensorCoreWebGPU.create({ fallbackToCpu: true })` (the default) transparently uses the built-in FP64-accurate CPU path in Node.js, Bun, SSR, or browsers without WebGPU. Pass `fallbackToCpu: false` to fail closed when hardware WebGPU is required.

## Usage

```js
import { TensorCoreWebGPU } from './bindings/webgpu/src/tensorcore_webgpu.js';

const tc = await TensorCoreWebGPU.create({ powerPreference: 'high-performance' });
console.log('Active backend:', tc.backend); // 'webgpu' or 'cpu-fallback'

const C = await tc.gemm(A, B, M, N, K, { transB: true, alpha: 1.0, beta: 0.0 });
const O = await tc.flashAttention(Q, K, V, {
  batch: 1, heads: 8, kvHeads: 2, seqQ: 128, seqKv: 128, headDim: 64,
  causal: true, windowSize: 64,
});
tc.destroy();
```

## Verification

- **Node / Bun (CPU fallback + WGSL structure):**
  ```sh
  node bindings/webgpu/test/test_webgpu.mjs
  bun bindings/webgpu/test/test_webgpu.mjs
  ```
- **Real GPU Hardware (Chrome Dawn → Metal on macOS):**
  ```sh
  node bindings/webgpu/test/verify_chrome_webgpu.mjs
  ```
  Verified on Apple M2 Ultra: **15/15 real-GPU differential checks PASS** (0 WGSL compilation errors, max error `< 2e-4` vs FP64 CPU reference across all 5 shader files) and **39/39 Node/Bun checks PASS**.
