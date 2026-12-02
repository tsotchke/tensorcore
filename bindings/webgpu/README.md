# TensorCore WebGPU (`@tsotchke/tensorcore-webgpu`)

WebGPU compute shader backend for TensorCore with automatic FP64-accurate CPU fallback.

## Compute Shaders (`shaders/*.wgsl`)

| Shader | Entry Points | Features |
|---|---|---|
| `gemm.wgsl` | `tc_gemm_f32` | 64×64 tiled shared-memory GEMM, 4×4 register blocking, bank-conflict-free padding, `NN`/`NT`/`TN`/`TT`, `alpha`/`beta` |
| `flash_attention.wgsl` | `tc_flash_attention_f32` | Online softmax FlashAttention-2, causal mask, GQA, sliding window, ALiBi |
| `norm_and_act.wgsl` | `tc_rmsnorm_f32`, `tc_layernorm_f32`, `tc_softmax_f32`, `tc_swiglu_f32`, `tc_rope_f32`, `tc_adamw_f32` | Workgroup-reduced norms/softmax, RoPE, SwiGLU, AdamW |
| `quantized_gemv.wgsl` | `tc_gemv_q4_0_f32`, `tc_gemv_q8_0_f32` | GGML-compatible `Q4_0` and `Q8_0` block-quantized GEMV |
| `geometry_and_quantum.wgsl` | `tc_poincare_mobius_add_f32`, `tc_poincare_distance_f32`, `tc_qstate_apply_1q` | Hyperbolic Poincaré ball ops + 1-qubit unitary state-vector gate |

## Usage

```js
import { TensorCoreWebGPU } from '@tsotchke/tensorcore-webgpu';

const tc = await TensorCoreWebGPU.create({ powerPreference: 'high-performance' });
const C = await tc.gemm(A, B, M, N, K, { transB: true, alpha: 1.0, beta: 0.0 });
tc.destroy();
```

## Verification

```bash
cd bindings/webgpu
npm test
```
