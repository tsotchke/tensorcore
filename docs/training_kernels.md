# Training kernels

`include/tensorcore/training.h` declares the transformer training
operations, comprising RMSnorm, LayerNorm, RoPE, SwiGLU, softmax, AdamW,
and the fused-norm-GEMV inference primitive. Every op holds to an fp16 IO
and fp32 accumulator contract, every op that requires a gradient has a
`_backward` counterpart, and every op has at least two backends.

| Backend | Source | Selected when |
|---|---|---|
| Metal (Apple Silicon) | `kernels/metal/training_kernels.metal`, `kernels/metal/fused_norm_gemv.metal` | Apple builds, GPU buffers |
| CUDA (managed memory) | `lib/cuda/training.cu` | `TC_ENABLE_CUDA=ON`, CUDA initialized, **all** operands CUDA-managed |
| Portable CPU | `lib/ops/training_cpu.cpp` | everything else, including host-only buffers on a CUDA build |

Dispatch is resolved per call, and the backend that ran is reported by
`tc_last_backend_name()`, which the parity harness in
[§ Verified PyTorch-MPS parity](#verified-pytorch-mps-parity) asserts on.

For the loop around these kernels, covering gradient accumulation, loss
scaling, and checkpointing, see [training_loop.md](training_loop.md). For
Riemannian and manifold optimizers (Lorentz, Stiefel, Poincaré) that
replace AdamW on geometric parameters, see
[riemannian_and_quantum.md](riemannian_and_quantum.md).

## Implementation changes in v0.2.0

The kernel ABI is unchanged; the implementations underneath it were
rewritten for memory coalescing and vector width:

- **Fused norm+GEMV dispatch geometry.** The v0.1 kernel assigned
  one output column per threadgroup, which made every `W` load a strided
  single-`half` fetch and recomputed the row statistic once per column.
  v0.2.0 dispatches 256 threads as 4 K-slices × 64 contiguous columns, so
  `W[k * N + n0 + col]` is coalesced across adjacent lanes and the
  row statistic is computed once per 64 columns, which is a factor of 64
  fewer row reductions than v0.1 at the same `N`.
  See [§ Fused Norm + GEMV](#fused-norm-gemv).
- **half4 vectorized norms.** `tc_rmsnorm_forward`, `tc_rmsnorm_backward`
  and `tc_layernorm_forward` take a `half4` path when `D % 4 == 0`,
  quartering the number of device loads on the hidden dimension.
- **Dead atomic warmups removed** from `tc_rmsnorm_backward`.
- **Hardware `exp2` in SwiGLU.** `tc_swiglu_forward/backward` evaluate the
  sigmoid as `1 / (1 + exp2(g * -log2(e)))`, hitting the hardware
  exponential unit instead of the library `exp`.
- **End-to-end comparison against PyTorch-MPS** over a 3-step
  mixed-precision transformer block on Apple M2 Ultra
  ([§ Verified PyTorch-MPS parity](#verified-pytorch-mps-parity)).

Full release context: [releases/0.2.0.md](releases/0.2.0.md).

## RMSnorm (Llama-style)

```c
tc_status_t tc_rmsnorm_forward (ctx, X, gamma, Y, rstd_out, N, D, eps);
tc_status_t tc_rmsnorm_backward(ctx, X, gamma, dY, rstd, dX, dgamma, N, D);
```

| Buffer | Shape | dtype |
|---|---|---|
| `X` | `[N, D]` | fp16 |
| `gamma` | `[D]` | fp16 |
| `Y` | `[N, D]` | fp16 |
| `rstd_out` | `[N]` | fp32 (saved for backward) |
| `dY` | `[N, D]` | fp16 |
| `dX` | `[N, D]` | fp16 |
| `dgamma` | `[D]` | **fp32** (accumulator dtype, consumed directly by `tc_adamw_step` with `grad_dtype=TC_DTYPE_F32`) |

Math:

```
rms(x) = sqrt(mean(x^2) + eps)
y      = (x / rms) * gamma
```

RMSnorm omits the mean subtraction and the bias that LayerNorm applies.
It is the normalization used by the Llama, Mistral, and Qwen model
families.

**Kernel design (Metal).** One threadgroup per row of `X`. Pass 1 computes
`mean(x²)` with a two-level reduction, applying `simd_sum` inside each
simdgroup, then a threadgroup-memory combine over simdgroup partials, then
a broadcast back to all threads (`tg_sum_broadcast`). `rstd = rsqrt(mean +
eps)` is written once by thread 0. Pass 2 applies `y[i] = x[i] * rstd *
gamma[i]` in fp32 and casts to fp16 on write.

When `D % 4 == 0` both passes run over `half4` views of `X`, `gamma` and
`Y`, so that the reduction becomes `dot(xv, xv)` on a `float4` and the
epilogue is a single `half4` store per 4 elements. The scalar path is
retained verbatim for ragged `D`, so no shape is rejected.

**Backward.** The gradient of `y = x * rstd * gamma` with respect to `x`
needs one row-wise dot product:

```
dot = sum_i dY[i] * gamma[i] * x[i]
dX  = dY * gamma * rstd - x * dot * rstd³ / D
```

This is the same two-level reduction followed by a vectorized
(`half4`-when-aligned) epilogue. `dgamma` is not produced by this
kernel, because accumulating it would require a cross-row atomic. It is
produced by a separate column-parallel kernel,
`tc_rmsnorm_reduce_dgamma`, with one thread per hidden unit:

```
dgamma[d] = sum_n dY[n, d] * X[n, d] * rstd[n]
```

`tc_rmsnorm_backward` sequences both kernels, so the split remains an
implementation detail of the Metal backend and the ABI is unchanged.

## LayerNorm (standard)

```c
tc_status_t tc_layernorm_forward (ctx, X, gamma, beta, Y, mean_out, rstd_out,
                                  N, D, eps);
tc_status_t tc_layernorm_backward(ctx, X, gamma, dY, mean, rstd, dX, N, D);
```

| Buffer | Shape | dtype |
|---|---|---|
| `X` | `[N, D]` | fp16 |
| `gamma`, `beta` | `[D]` | fp16 |
| `Y` | `[N, D]` | fp16 |
| `mean_out`, `rstd_out` | `[N]` | fp32 |
| `dY`, `dX` | `[N, D]` | fp16 |

Math:

```
mean = mean(x)
var  = max(mean(x²) - mean², 0)
y    = (x - mean) * rsqrt(var + eps) * gamma + beta
```

Same per-row threadgroup layout as RMSnorm, with two reductions in pass 1
(`sum(x)` and `sum(x²)`) so both the mean and the inverse standard
deviation can be saved for backward. The variance is computed from the
raw moments and clamped at zero, which is what keeps the fp16-input case
from producing a NaN `rstd` on a near-constant row.

The forward pass takes the `half4` path when `D % 4 == 0` (loading `X`,
`gamma`, `beta` and storing `Y` four at a time). The backward is scalar
and `D`-generic, reloading `X` in the epilogue instead of staging
`x̂` in threadgroup memory, which holds its threadgroup footprint at the
32-float reduction scratch regardless of `D`.

Backward math, with `g = dY * gamma` and `x̂ = (x - mean) * rstd`:

```
dX = (g - mean(g) - x̂ * mean(g * x̂)) * rstd
```

`dgamma`/`dbeta` for LayerNorm follow the same column-reduction shape as
RMSnorm's `dgamma`; if you need them, reduce `dY * x̂` and `dY` over `N`.

## RoPE (rotary position embedding)

```c
tc_status_t tc_rope_forward(ctx, X, cos_t, sin_t, batch, heads, seq, head_dim);
tc_status_t tc_rope_backward(ctx, dX, cos_t, sin_t, batch, heads, seq, head_dim);
```

| Buffer | Shape | dtype | Notes |
|---|---|---|---|
| `X` / `dX` | `[B, H, S, D]` | fp16 | **in-place** |
| `cos_t` | `[S, D/2]` | fp32 | precomputed by host |
| `sin_t` | `[S, D/2]` | fp32 | precomputed by host |

For each `(b, h, s, k)` where `k < D/2`, the kernel rotates the pair
`(X[b, h, s, k], X[b, h, s, k + D/2])` by `(cos_t[s, k], sin_t[s, k])`:

```
x0' =  x0 * cos - x1 * sin
x1' =  x0 * sin + x1 * cos
```

The backward pass applies the inverse rotation (the transpose of a
rotation) to `dX`:

```
dx0 =  dy0 * cos + dy1 * sin
dx1 = -dy0 * sin + dy1 * cos
```

This follows the Llama and Mistral RoPE convention, which groups the
rotation by halves rather than interleaving adjacent elements as some
PyTorch implementations do. Because the rotation is orthogonal, applying
forward and then backward on the same buffer returns the identity up to
fp16 rounding, which provides a self-test.

The Metal kernel is dispatched on a 3-D grid: `x = D/2` pairs,
`y = seq × heads` packed, `z = batch`, one thread per rotated pair, fully
in-place. The CUDA kernel flattens to a 1-D grid over `total_pairs` and
takes an `inverse` flag, so forward and backward share one `rope_kernel`.

Compute `cos_t` and `sin_t` on the host once per sequence length:

```c
for (int s = 0; s < S; ++s) {
    for (int k = 0; k < D/2; ++k) {
        float freq  = powf(rope_base, -2.f * k / D);  /* rope_base = 10000 */
        float angle = (float)s * freq;
        cos_t[s][k] = cosf(angle);
        sin_t[s][k] = sinf(angle);
    }
}
```

`tc_gguf_get_llama_config` returns `rope_freq_base` and `rope_freq_scale`
in case you're loading a model whose RoPE was scaled; multiply `angle` by
`rope_freq_scale` for linear position scaling.

## SwiGLU

```c
tc_status_t tc_swiglu_forward (ctx, gate, up, out, n);
tc_status_t tc_swiglu_backward(ctx, gate, up, dout, dgate, dup, n);
```

| Buffer | Shape | dtype |
|---|---|---|
| `gate`, `up`, `out`, `dout`, `dgate`, `dup` | `[n]` | fp16 |

Math:

```
sigma(z) = 1 / (1 + exp(-z))
silu(z)  = z * sigma(z)
out      = silu(gate) * up
```

Backward, with `s = sigma(gate)`:

```
d_silu = s * (1 + gate * (1 - s))
dgate  = dout * up * d_silu
dup    = dout * silu(gate)
```

Pointwise, with one thread per element. SwiGLU occupies the elementwise
stage of the MLP in Llama-style models
(`o = down(silu(gate(x)) * up(x))`), where the surrounding projections
are `tc_gemm` calls ([gemm.md](gemm.md)).

**v0.2.0 hardware `exp2`.** Both kernels evaluate the sigmoid as

```
sigma(z) = 1 / (1 + exp2(z * -1.4426950408889634))     /* -log2(e) */
```

Metal's `exp2` maps to the GPU's native exponential instruction, whereas
`exp` costs an extra multiply and a less direct library expansion. The
backward kernel now shares a single `s` between `silu_g` and `d_silu`
instead of recomputing the exponential twice. Accuracy is unchanged,
because the multiply by `-log2(e)` is exact in fp32 and the result is
rounded to fp16 on store under either formulation.

## Standalone row-wise softmax

```c
tc_status_t tc_softmax_forward (ctx, X, Y, N, D);
tc_status_t tc_softmax_backward(ctx, Y, dY, dX, N, D);
```

| Buffer | Shape | dtype |
|---|---|---|
| `X`, `Y`, `dY`, `dX` | `[N, D]` | fp16 |

The kernel computes a numerically stable row-wise softmax by per-row max
subtraction, exponentiation, summation, and division, with the max and the
sum each computed in fp32 by a two-level simdgroup→threadgroup reduction
(`tg_max_broadcast`, `tg_sum_broadcast`). The reciprocal is guarded
(`1 / (s + 1e-30)`) so an all `-inf` row yields zeros rather than NaNs.

Backward is the softmax Jacobian-vector product, which needs only one dot
product per row:

```
dot = sum_j dY[j] * Y[j]
dX  = Y * (dY - dot)
```

The backward pass consumes the forward output `Y` rather than `X`, so `Y`
must stay alive across the step.

Outside attention, this entry point serves final logits,
mixture-of-experts routing, and classifier heads. The attention kernel
inlines its own softmax under the FlashAttention online-softmax scheme
(see [attention.md](attention.md)).

## AdamW (fused step)

```c
tc_status_t tc_adamw_step(ctx,
                          params_fp32, m_fp32, v_fp32,
                          grads, grad_dtype,
                          n,
                          lr, beta1, beta2, eps, wd, bc1, bc2);
```

| Buffer | Shape | dtype | Read/Write |
|---|---|---|---|
| `params_fp32` | `[n]` | fp32 | RW (master weights) |
| `m_fp32` | `[n]` | fp32 | RW (1st moment) |
| `v_fp32` | `[n]` | fp32 | RW (2nd moment) |
| `grads` | `[n]` | fp16 or fp32 | R |

Math:

```
m  = β1 * m  + (1 - β1) * g
v  = β2 * v  + (1 - β2) * g²
m̂  = m / bc1     (bc1 = 1 - β1^t passed by host)
v̂  = v / bc2     (bc2 = 1 - β2^t passed by host)
θ  = θ - lr * (m̂ / (√v̂ + eps) + wd * θ)
```

**Precision contract.** The standard mixed-precision recipe retains an
fp32 copy of the parameters while the forward and backward passes produce
fp16 gradients that the optimizer reads. `grad_dtype` selects between two
specializations (`tc_adamw_step_f32`, `tc_adamw_step_f16grad`) that differ
only in the gradient load, and the moments and the update are fp32 in
both.

**Decoupled weight decay.** `wd * θ` is added to the preconditioned step
and not to the gradient, so decay does not enter `m` or `v`. This is the
AdamW formulation, in which the decay term is decoupled from the
gradient.

**Bias corrections passed by host.** The kernel does not track the step
index. Compute `bc1 = 1 - powf(beta1, t)` and `bc2 = 1 - powf(beta2, t)`
on the host and pass them in, which removes one `powf` evaluation per
element per step.

Pointwise, with one thread per element. For parameters that lie on a
manifold, the Riemannian optimizers apply the same mixed-precision
contract with a manifold-correct retraction. See
[riemannian_and_quantum.md § CUDA Lorentz Riemannian
Adam](riemannian_and_quantum.md#cuda-lorentz-riemannian-adam-v020).

## Fused Norm + GEMV

```c
tc_status_t tc_fused_rmsnorm_gemv(ctx, X, gamma, W, Y, M, N, K, eps);
tc_status_t tc_fused_layernorm_gemv(ctx, X, gamma, beta, W, Y, M, N, K, eps);
```

| Buffer | Shape | dtype | Notes |
|---|---|---|---|
| `X` | `[M, K]` | fp16 | typically `M ≤ 4` (inference batch) |
| `gamma` | `[K]` | fp16 | norm scale |
| `beta` | `[K]` | fp16 | LayerNorm shift; only used by `tc_fused_layernorm_gemv` |
| `W` | `[K, N]` | fp16 | projection weight, row-major over `K` |
| `Y` | `[M, N]` | fp16 | `Y = Norm(X, γ[, β]) @ W` |

### Memory traffic in the decode path

The hot path inside an LLM decode step is:

```
x_norm = RMSnorm(x)          # write [hidden]
q      = x_norm @ Wq         # read  [hidden], write [hidden]
k      = x_norm @ Wk
v      = x_norm @ Wv
```

That `x_norm` write and read round trip contributes only memory traffic,
because the normalized vector is consumed three times immediately after
being produced. The fused kernels compute `rstd` inline, apply the
normalization in-register during the matmul accumulation, and skip the
write-back entirely. The LayerNorm variant also computes the row mean and
applies `beta[k]`.

### v0.2.0: 64-column coalesced tiled dispatch

v0.1 assigned **one output column per threadgroup**. On Apple Silicon each
lane then fetched `W[k * N + n]` with stride `N`, so a 64-byte cacheline
served one useful `half`, and the row statistic over all `K` was
recomputed independently for each of the `N` columns.

v0.2.0 uses a fixed 256-thread threadgroup decomposed as
**4 K-slices × 64 contiguous output columns**:

```
FNG_COLS    = 64     /* contiguous output columns per threadgroup */
FNG_KSLICES = 4      /* K-partition per column                   */
FNG_THREADS = 256    /* = FNG_COLS * FNG_KSLICES                 */
FNG_KTILE   = 256    /* staged x_norm elements per iteration     */

col     = tid & 63   /* which output column this lane owns */
k_slice = tid >> 6   /* which quarter of the K tile it walks */
gn      = n0 + col   /* global output column, n0 = tgid.x * 64 */
```

Grid: `tgid.x` over `ceil(N / 64)` column blocks, `tgid.y` over the `M`
rows of `X`.

**Pass 1, row statistics.** All 256 threads cooperate on a `half4` strided
sweep of the row, accumulating `dot(xv, xv)` in fp32, with a scalar tail
loop for `K % 4 != 0`. The threadgroup total comes from `tg_sum256`, which
applies `simd_sum` per simdgroup into an 8-float scratch, then one
`simd_sum` over those 8 partials, broadcast via `scratch[0]` with barriers
on both sides so the scratch can be reused by the second reduction. Then
`rstd = rsqrt(total / K + eps)`. Amortizing this statistic over 64 columns
is the source of the factor-of-64 reduction in row-reduction work, and the
`half4` loads reduce the number of device loads in the sweep itself by a
factor of four.

**Pass 2, threadgroup-staged `x_norm` with coalesced `W` reads.** `K` is
walked in tiles of 256. Each iteration, lane `tid` stages one normalized
element into threadgroup memory:

```
sXnorm[tid] = x_row[k0 + tid] * rstd * gamma[k0 + tid]
```

This performs one `half` load per element per tile instead of one per
column, so `x` and `gamma` are read once for all 64 columns. After a
barrier, each lane
accumulates its own output column over its K-slice:

```
for (kk = k_slice; kk < tile_k; kk += 4)
    acc = fma(sXnorm[kk], W[(k0 + kk) * N + gn], acc);
```

Within one `kk`, the 64 lanes of a column group read
`W[(k0+kk) * N + n0 .. n0+63]`, which is 64 adjacent `half`s, or 128
contiguous bytes, in a fully coalesced access.

**Epilogue.** The 4 K-slice partials per column are combined through a
1 KB `col_partials[4][64]` threadgroup buffer, and the `k_slice == 0` lane
sums the four and performs the single fp16 store to `Y[m * N + gn]`.
The threadgroup footprint is 8 floats of reduction scratch, 1 KB of
`x_norm` staging, and 1 KB of partials, for roughly 2.0 KB per
threadgroup.

**LayerNorm variant.** The structure is identical, with two differences.
Pass 1 accumulates `sum(x)` alongside `sum(x²)` (two `tg_sum256` calls,
which is the reason for the barrier discipline in that helper) and derives
`mean`, `var = max(sum_sq/K - mean², 0)`, and `rstd = rsqrt(var + eps)`.
The staged value becomes `(x[k] - mean) * rstd * gamma[k] + beta[k]`.

### Caveats

- **Tuned for `M ≤ 4`.** For training shapes (`M ≥ 32`), use the separate
  norm-forward and `tc_gemm` path, because the per-row statistic recompute
  and the GEMV-shaped `W` traversal are both slower than a tiled GEMM at
  larger `M`.
- **No saved statistics.** The fused kernels do not expose `rstd_out` or
  `mean_out`, so a backward pass that needs them requires the separate
  path. The fused path supports inference only.
- **Bounds.** `N` need not be a multiple of 64 and `K` need not be a
  multiple of 4 or 256; the kernels mask columns (`col_ok`) and clamp
  tiles (`tile_k = min(256, K - k0)`). Ragged shapes are correct but give
  up some of the coalescing benefit in the final column block.

Validated by `tests/test_fused_norm_gemv.c` against the separate
`tc_rmsnorm_forward + tc_gemm` and `tc_layernorm_forward + tc_gemm`
paths, with a scaled RMS difference of at most 5e-3 on the fp16 output.

## CUDA backend (`lib/cuda/training.cu`)

On builds configured with `TC_ENABLE_CUDA=ON`, the same entry points
route to CUDA kernels once `tc_init` has initialized CUDA. The following
ops are covered:

| Entry point | CUDA kernel |
|---|---|
| `tc_rmsnorm_forward` / `_backward` | `rmsnorm_forward_kernel`, `rmsnorm_backward_kernel` (fp32 `dgamma` reduction included) |
| `tc_layernorm_forward` / `_backward` | `layernorm_forward_kernel`, `layernorm_backward_kernel` |
| `tc_rope_forward` / `_backward` | `rope_kernel` (shared, `inverse` flag) |
| `tc_swiglu_forward` / `_backward` | `swiglu_forward_kernel`, `swiglu_backward_kernel` |
| `tc_softmax_forward` / `_backward` | `softmax_forward_kernel`, `softmax_backward_kernel` |
| `tc_adamw_step` | `adamw_step_fp32_kernel`, `adamw_step_fp16_kernel` |

Design notes:

- **Managed memory is the dispatch predicate.** Each wrapper checks every
  operand with `cudaPointerGetAttributes` (`is_managed_cuda_ptr`, and the
  `all_managed2..6` helpers for multi-operand ops). If *any* operand is a
  host-only allocation, the call falls through to the portable CPU path in
  `lib/ops/training_cpu.cpp` rather than faulting. Mixed-residency calls
  are therefore correct but run on the CPU, so allocate through the
  tensorcore buffer API to keep the whole operand set in managed memory.
- **Row reductions mirror the Metal shape.** `block_reduce_sum_f32` and
  `block_reduce_max_f32` do a `__shfl_xor_sync` butterfly within each
  warp, combine warp partials through a 32-float `__shared__` array, then
  broadcast from thread 0, which is the direct analogue of
  `tg_sum_broadcast` and `tg_max_broadcast`.
  One block per row, `blockDim.x` threads striding
  `D`; fp32 accumulators throughout, `__float2half_rn` on store.
- **Pointwise ops are flat.** SwiGLU, AdamW and RoPE use a 1-D grid over
  the element (or pair) count, so there is no shape constraint beyond the
  ABI's.
- **Synchronized on exit.** The wrappers call `cudaDeviceSynchronize`
  before returning so a host read of the managed buffer immediately after
  the call sees the writes. This allows the ops to interleave with CPU
  code at the cost of one synchronization per call, so batch work inside a
  single op where possible.
- **Last-kernel introspection.** Each wrapper records a name
  (`cuda_rmsnorm_forward`, `cuda_adamw_step_fp16`, …) retrievable for
  dispatch assertions in tests and parity harnesses.

To force the CPU fallback for debugging or bisecting a numerical
difference, set any of `TC_DISABLE_CUDA_GEMM=1`, `TC_CUDA_GEMM=0`, or
`TC_USE_CUDA_GEMM=0`. See [development_setup.md](development_setup.md) for the CUDA build and
[deployment.md](deployment.md) for dispatch and fallback behavior.

## Verified PyTorch-MPS parity

`scripts/check_mps_training_parity.py` trains a complete transformer block
twice, once through tensorcore and once through PyTorch-MPS autograd, and
compares the two trajectories.

Each step builds RMSnorm → causal QKVO attention → residual → RMSnorm →
two-linear FFN → residual, with all six matrices trainable
(`q`, `k`, `v`, `o`, `w1`, `w2`). The configuration is `seq = 6`,
`model_dim = 64`, `ffn_dim = 128`, fp16 parameters with an fp32 reference
update, seed `1729`, `lr = 0.03`, and `STEPS = 3`. The two trajectories are
independent, because the native side updates its own fp16 parameters, so
divergence compounds across the three steps instead of being reset from
Torch at each step.

The harness enforces the following conditions.

1. **Dispatch backend assertion.** After every op the harness reads
   `tc.last_backend_name()` and raises unless the backend is `mps` or
   `simdgroup_matrix`, so a fallback to the CPU path cannot be recorded as
   a pass.
2. **Provenance of the emitted record.** The record
   (`schema: tensorcore.mps_training_parity.v2`) carries the resolved
   library path, its SHA-256, `tc.version()`, the Torch version, the
   platform string, the full `backend_ops` dispatch log, and a SHA-256 of
   every parameter after every step.
3. **Behavior on a missing precondition.** An absent PyTorch
   installation, an absent MPS device, or a failed tensorcore import
   produces `status: refused` with a reason on stderr and exit code 2,
   and never `status: passed`.

Checks run at each step: loss, every gradient, and the post-update
parameter trajectory, each as `relative_rms = rms(a - b) / max(rms(b),
1e-5)` against `rtol = 0.05` with an `atol = 1e-4` escape for
near-zero tensors.

**Result (Apple M2 Ultra, macOS arm64, v0.2.0): passed, 3 of 3 steps, loss
`relative_rms = 2.66e-5`.** Gradients and parameter trajectories passed
at every step. With fp16 storage and fp32 accumulation, a relative RMS of
2.66e-5 is below fp16 machine epsilon, approximately 9.8e-4, so the
kernels agree with PyTorch-MPS to within the resolution of the storage
dtype after three compounding steps.

Invocation:

```sh
python3 scripts/check_mps_training_parity.py --output parity.json
```

Narrower coverage runs under CTest in `tests/test_training_kernels.c`
(per-op forward and backward), `tests/test_fused_norm_gemv.c` (fused
against separate path), and `tests/test_e2e_training.c` (decreasing
loss). All three are part of the Metal Release suite, 59 of 59 tests
passing, and the CUDA Release suite, 45 of 45 tests passing, reported in
[releases/0.2.0.md](releases/0.2.0.md).

## A typical training step

One forward step of a Llama-style transformer block:

```c
/* RMSnorm */
tc_rmsnorm_forward(ctx, X, gamma_attn, X_norm, rstd_attn, N, D, eps);

/* QKV projection */
tc_gemm(ctx, &qkv_desc, X_norm, W_qkv, QKV);

/* RoPE on Q and K, in-place */
tc_rope_forward(ctx, Q, cos_t, sin_t, B, H, S, head_dim);
tc_rope_forward(ctx, K, cos_t, sin_t, B, H_kv, S, head_dim);

/* Attention */
tc_attention_desc adesc = { ... return_lse=true ... };
tc_attention_forward(ctx, &adesc, Q, K, V, O, LSE);

/* O projection */
tc_gemm(ctx, &o_desc, O, W_o, X_after_attn);

/* Residual */
/* y = x + x_after_attn done with a small elementwise kernel or
   tc_gemm with alpha=1, beta=1 trick */

/* Second RMSnorm */
tc_rmsnorm_forward(ctx, Y, gamma_mlp, Y_norm, rstd_mlp, N, D, eps);

/* MLP gate, up */
tc_gemm(ctx, &gate_desc, Y_norm, W_gate, GATE);
tc_gemm(ctx, &up_desc,   Y_norm, W_up,   UP);

/* SwiGLU */
tc_swiglu_forward(ctx, GATE, UP, GU, B * S * mlp_dim);

/* MLP down */
tc_gemm(ctx, &down_desc, GU, W_down, MLP_OUT);

/* Final residual */
```

The backward mirrors with `_backward` variants; the optimizer step is one
`tc_adamw_step` per parameter group. Buffers you must keep alive from
forward into backward: `rstd_attn`, `rstd_mlp` (and `mean_*` for
LayerNorm), `LSE`, the softmax output `Y`, and the SwiGLU inputs `GATE`
and `UP`.

At inference, the first three lines collapse into one call, described in
[§ Fused Norm + GEMV](#fused-norm-gemv).

`tests/test_transformer_block.c` and `tests/test_e2e_training.c` build
this pattern at small sizes and record the expected shapes and buffer
lifetimes.

## Related pages

- [training_loop.md](training_loop.md), the loop around these kernels,
  covering accumulation, loss scaling, and checkpointing.
- [gemm.md](gemm.md), the FP16 GEMM these ops are sequenced with
  (21.22 TFLOPS at 4096³ on M2 Ultra in v0.2.0).
- [attention.md](attention.md), FlashAttention-2 forward and backward.
- [riemannian_and_quantum.md](riemannian_and_quantum.md), Riemannian Adam
  (Lorentz, Stiefel, Poincaré) as a replacement for `tc_adamw_step` on
  manifold parameters.
- [development_setup.md](development_setup.md), CUDA build configuration.
- [deployment.md](deployment.md), backend dispatch and fallback behavior.
- [api_reference.md](api_reference.md), exact signatures and status
  codes.
- [releases/0.2.0.md](releases/0.2.0.md), measurements and qualification
  scope.

## Roadmap beyond v0.2.0

- Fused AdamW with bf16 master-weight option.
- Bias-add fused into `tc_gemm` for the FFN.
- `half4` vectorization of `tc_layernorm_backward` for aligned `D`.
- `dgamma`/`dbeta` column reductions exposed as first-class entry points.
