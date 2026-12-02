# Attention

TensorCore provides four attention paths, all with an fp32 accumulation
contract:

| Path | Entry point | Use case | Backend |
|---|---|---|---|
| **FlashAttention-2 forward** | `tc_attention_forward` | prefill / training fwd | Metal (Apple7+) |
| **FlashAttention-2 backward** | `tc_attention_backward` | training bwd | Metal (Apple7+) |
| **Paged Split-K decode (bitwise)** | `tc_attention_decode_splitk` | autoregressive decode, speculative verify | Metal |
| **GLC-UNI1 mixed-precision paged decode (bitwise)** | `tc_glc_kv_decode_splitk` | long-context decode over 5-format quantized KV | CUDA `sm_80`–`sm_120` + CPU ref |

`tc_attention_forward` is FlashAttention-2 forward fused into a single
Metal kernel that computes `Q @ K^T`, applies a scaled softmax with
optional bias, and computes `P @ V`, accumulating in fp32 on-chip and
writing the output once. `tc_attention_backward` is the LSE-saved
backward pass. Both were substantially rewritten for v0.2.0, as described
in [v0.2.0 forward](#v020-forward-rewrite-with-q-in-registers) and
[v0.2.0 backward](#v020-backward-pass-without-so-and-with-aliased-dp).

The descriptor exposes a causal mask, GQA / MQA, a sliding window, ALiBi
positional bias, and LSE save for training.

## Surface

```c
typedef struct {
    int32_t batch, heads, seq_q, seq_kv, head_dim;     /* head_dim ∈ {64, 128} */
    tc_dtype_t io_dtype;                               /* F16            */
    tc_dtype_t accum_dtype;                            /* F32            */
    float    softmax_scale;                            /* 1/sqrt(D)      */
    bool     causal;
    bool     return_lse;
    int32_t  kv_heads;                                 /* 0 → heads      */
    int32_t  window_size;                              /* 0 → no window  */
    const float* alibi_slopes;                         /* NULL → no bias */
} tc_attention_desc;

tc_status_t tc_attention_forward      (ctx, desc, Q, K, V, O, LSE);
tc_status_t tc_attention_forward_async(ctx, desc, Q, K, V, O, LSE, stream);
tc_status_t tc_attention_backward     (ctx, desc, Q, K, V, O, dO, LSE,
                                       dQ, dK, dV);
```

Buffer shapes (row-major):

```
Q   : [batch, heads,    seq_q,  head_dim]  fp16
K   : [batch, kv_heads, seq_kv, head_dim]  fp16
V   : [batch, kv_heads, seq_kv, head_dim]  fp16
O   : [batch, heads,    seq_q,  head_dim]  fp16
LSE : [batch, heads,    seq_q]              fp32   (nullable; set return_lse)
dO  : same shape as O                      fp16
dQ/dK/dV: same shapes as Q/K/V             fp16
```

Shape and dtype validation runs before dispatch. `kv_heads` must divide
`heads`, `window_size` must be non-negative, and only
`(io=F16, accum=F32)` with `head_dim ∈ {64, 128}` resolves to a kernel.
Any other combination returns `TC_ERR_UNSUPPORTED_DTYPE`, with no fallback
path.

## Math

The forward computes:

```
S[i, j] = (Q[i] · K[j]) * softmax_scale
        + (causal     ? -inf if j > i else 0)
        + (window     ? -inf if j < i - W + 1 else 0)
        - (alibi      ? alibi_slope[h] * (i - j) else 0)

P[i, :] = softmax(S[i, :])
O[i, :] = sum_j P[i, j] * V[j]
LSE[i]  = log(sum_j exp(S[i, j]))      (if return_lse)
```

Internally the kernels work in base 2, meaning that the scale is
pre-multiplied by `log2(e)` and every exponential is the hardware `exp2`
instruction. The saved LSE is converted back to natural log on store
(`m * ln2 + log(l)`), so the externally visible convention is unchanged
and remains interchangeable with reference implementations.

The backward pass uses the LSE-saved scheme, recomputing `P` from
`exp2(S * scale_log2 - LSE_log2)`, which is numerically safe because LSE
is row-max-shifted, and then computing `dQ`, `dK`, and `dV`.

## Kernels

| Kernel source | head_dim | Pass | Tile (Br × Bc) | Simdgroups / threads | TG memory | Family |
|---|---:|---|---|---|---:|---|
| `flash_attention.metal` | 64 | forward | 32 × 32 | WM=4, WN=1 → 4 / 128 | 15.4 KB | Apple7+ |
| `flash_attention_d128.metal` | 128 | forward | 32 × 32 | WM=4, WN=2 → 8 / 256 | 24.4 KB | Apple7+ |
| `flash_attention_backward.metal` | 64 | backward | 32 × 32 | WM=2, WN=2 → 4 / 128 | ~22 KB | Apple7+ |
| `flash_attention_backward_d128.metal` | 128 | backward | 16 × 16 | WM=2, WN=2 → 4 / 128 | ~18.5 KB | Apple7+ |
| `attention_decode_splitk.metal` | 128 / 256 | decode | M=1..8 rows × `split_tokens` | n/a | n/a | Apple7+ |
| `tensorops_flash_attention.metal` | 64 / 128 | forward scaffold | 64 × 64 (`mpp::tensor_ops`) | n/a | n/a | M5 / Apple10 + SDK 26+ |

The M5 `tensor_ops` scaffold is a forward-looking path outside the v0.2.0
qualified set, because Apple M5 (`Apple10`, Metal 4 TensorOps)
qualification requires a dedicated host run on that target
([v0.2.0 release notes](releases/0.2.0.md)).

## v0.2.0 Forward Rewrite With Q in Registers

The v0.1 forward loaded `Q` from threadgroup memory on every KV iteration,
had no DMA overlap, and ran D=128 at a 16 × 16 tile that left the matrix
units starved. v0.2.0 changes all three of those properties.

### 1. Q Held Permanently in Registers

Each simdgroup hoists its slice of `Q` into `simdgroup_matrix<half,8,8>`
fragments **once**, in the prologue, and keeps them there for the entire
KV loop:

- D=64: `q_frag[8]`, 8 rows × 64 columns per simdgroup = 8 fragments.
- D=128: `q_frag[16]`, 8 rows × 128 columns per simdgroup = 16 fragments.

```metal
simdgroup_matrix<half, 8, 8> q_frag[FA_TN_O];
#pragma unroll
for (uint kk = 0; kk < FA_TN_O; ++kk) {
    simdgroup_load(q_frag[kk], sV + sg_row0 * D + kk * 8, D);
}
```

This removes all `sQ` threadgroup loads inside the loop. `Q` is staged
through the buffer that becomes `sV`, so once the fragments are resident
the `sQ` slot, 4 KB at D=64 and 8 KB at D=128, is released, and that
reclaimed slot is what admits dual-DMA.

### 2. Dual-DMA sK / sV Overlap

With `sK` and `sV` now separate buffers, each loop iteration runs two
independent async copies against compute:

| Stage | Async DMA in flight | Compute overlapping it |
|---|---|---|
| 1 | `V[j]` → `sV` | `Q_reg @ sK^T`, online softmax, `diag(alpha)` rescale |
| 2 | `K[j+1]` → `sK` | `O_acc += sP @ sV` |

Copies go through `tc::simdgroup_event::async_copy` (see
`kernels/metal/metal_simdgroup_event.h`) and are issued by simdgroup 0 at
D=64, and split across simdgroups 0 and 1 as two 64-column halves at
D=128. `K[first_block]` is primed in the prologue so the steady state is
reached on the first iteration. Partial (ragged) tiles fall back to the
vectorized `half4` cooperative loads `coop_load_d64_h4` and
`coop_load_d128_h4`, which index with shifts and masks only, without
integer division or modulo.

### 3. In-Register diag(alpha) Rescale on the Matrix Unit

FlashAttention's online softmax must rescale the accumulator by
`alpha = exp2(m_prev - m_new)` whenever the running row max moves. v0.1
did this with a per-element scalar multiply over `O_acc`. v0.2.0 builds an
8 × 8 diagonal fragment from `alpha_row` and does the rescale as a
`simdgroup_multiply` on the matrix unit:

```metal
my_scratch[slid] = (r0 == c0) ? alpha_row[sg_row0 + r0] : 0.0f;
...
simdgroup_load(diag_frag, my_scratch, 8);
for (uint j = 0; j < FA_TN_O; ++j) {
    simdgroup_multiply(rescaled, diag_frag, O_acc[j]);
    O_acc[j] = rescaled;
}
```

The whole block is guarded by `any_rescale`, so iterations where no row
max moved skip it entirely. The first tile of every block never needs it
by construction.

### 4. Branchless Interior Softmax Fast Path

The softmax step is split into two code paths chosen by one predicate:

```metal
const bool interior = full_kv && !g_use_window && !g_use_alibi &&
                      (!g_causal || (kv_col0 + FA_BC <= row0));
```

An *interior* tile is fully in-bounds and strictly below the causal
diagonal, so no element of it can ever be masked. For such tiles the
kernel runs a `#pragma unroll`'d loop with no per-element predicates,
using only `simd_max`, `exp2`, and `simd_sum` fused into the online
update. In a causal prefill only the diagonal tile of each row block and
the ragged last tile take the masked path, which is approximately
`2 / (Tc + 1)` of the iterated tiles for `Tc = seq_kv / FA_BC` key
blocks, or about 1.6 % at `seq_kv = 4096` with `FA_BC = 32`.

The masked path is the only place that evaluates the causal, window, and
ALiBi conditions, and is where the two v0.1 bugs described in §6 were
fixed.

### 5. Zero-Spill 32 × 32 at D=128 (WM=4, WN=2)

D=128 forward moves from 16 × 16 / 4 simdgroups to **32 × 32 with WM=4,
WN=2 → 8 simdgroups, 256 threads**, at 24.4 KB of threadgroup memory
(under the 32 KB cap) and with no register spilling, because the
`q_frag[16]` and `O_acc[8]` working set was sized against the register
file as well as the threadgroup budget. Each simdgroup holds
`FA128_TN_S = 2` score fragments and `FA128_TN_O = 8` output fragments,
with rows split 4 per simdgroup-row.

D=64 stays at 32 × 32 with WM=4, WN=1 → 4 simdgroups, 128 threads, and at
15.4 KB fits **two threadgroups per core** (≤ 16 KB), doubling latency
hiding.

### 6. Sliding-Window Tile Pruning and the Last-Tile Mask Fix

The block-range computation applies the window pruning and the causal
clamp:

```metal
uint first_block = 0;
if (g_use_window && row0 > window_size) {
    first_block = (row0 - window_size) / FA_BC;      /* window tile pruning */
}
uint last_block = Tc_all;
if (g_causal) {
    last_block = min(Tc_all, (row0 + FA_BR - 1) / FA_BC + 1);
}
```

- **Sliding-window tile pruning.** In v0.1, K-blocks entirely outside the
  window were still loaded and then masked to `-inf`. Now `first_block`
  skips them outright, so a `window_size = 4096` model at `S = 32768` does
  window-proportional work instead of sequence-proportional work.
- **Last-tile zero-padding mask fix.** The ragged final K-tile is
  zero-padded by the cooperative loader. Zero-padded *keys* produce
  `S = 0`, which is not `-inf` and so leaked a finite weight into the
  softmax denominator. The masked path now tests
  `col_valid = (kv_col0 + slid) < seq_kv` **first**, forcing `v = -INFINITY`
  for padding columns before any other term is applied. The same guard
  protects the ragged `Q` rows on store (`gr < seq_q`).

### Forward Results on Apple M2 Ultra (Apple8)

`H=32, Sq=Sk=4096, causal, fp16 I/O, fp32 accumulation`:

| head_dim | v0.1 | **v0.2.0** | Speedup | vs MLX (`output_rel_rms`) |
|---:|---:|---:|---:|---|
| 64 | 19.7 ms | **7.23 ms** | **2.73×** | `2.60e-4` |
| 128 | 41.0 ms | **12.87 ms** | **3.19×** | `2.62e-4` |

Causal FLOPs ≈ `2 · B · H · S² · D`, so at the shape above those times
correspond to roughly **9.5 TFLOPS** at D=64 and **10.7 TFLOPS** at
D=128, against approximately 3.5 and 3.4 TFLOPS for v0.1 at the same
shape.

Earlier-checkpoint sweep across shapes (D=64, causal, fp16 I/O), reported
for shape scaling only:

| Shape | TFLOPS (v0.1 checkpoint) |
|---|---:|
| B=1, H=8,  S=2048, D=64 | 3.82 |
| B=1, H=16, S=2048, D=64 | 5.26 |
| B=1, H=16, S=4096, D=64 | 6.51 |
| B=1, H=32, S=4096, D=64 | 7.07 |

RMS-scaled error against an fp64 reference stays at or below 1e-3 at
S=4096, which is consistent with the fp32 accumulator path holding
accuracy at long sequences. `bench/bench_attention.c` sweeps common
transformer shapes and
reports median TFLOPS plus a tokens/sec equivalent.

## v0.2.0 Backward Pass Without sO and With Aliased dP

The backward pass runs as two kernels, `tc_flash_attention_backward_dq`
and `tc_flash_attention_backward_dk_dv`, plus their `_d128` variants.
Both were reworked for v0.2.0 at D=64 and D=128:

- **`sO` eliminated.** The backward needs
  `D_i = rowsum(dO ⊙ O)`. v0.1 staged the whole `O` tile in threadgroup
  memory to compute it. v0.2.0 computes `D_i` directly from device memory
  with a 128-thread reduction: `half2` pairs at D=64
  (`compute_di_d64`) and `half4` vectors at D=128 (`compute_di_d128`),
  each lane accumulating in fp32 and finishing with `simd_sum`. That
  removes a 4 KB buffer outright.
- **`sdP` aliased onto `sS`.** `dP` is only live after `S` has been
  consumed, so it reuses the `sS` region, saving about 5 KB at D=64. The
  fp32 epilogue scratch is aliased onto the same region
  (`threadgroup float* my = sS + sgid * 64;`).
- **Vectorized `half4` cooperative loads** (`coop_load_bwd64_h4`,
  `coop_load_bwd128_h4`) for `Q`, `K`, `V`, `dO`, with shift/mask
  addressing only.
- **Hardware `exp2`** for the `P` recompute, consistent with the forward's
  base-2 convention.
- **`simdgroup_barrier` epilogues.** The `dQ` / `dK` / `dV` stores go
  through per-simdgroup scratch slices, so
  `simdgroup_barrier(mem_flags::mem_threadgroup)` suffices in place of the
  stronger `threadgroup_barrier`.

Net threadgroup-memory effect: **D=64 ~31 KB → ~22 KB**, **D=128 ~25 KB →
~18.5 KB**. D=128 backward keeps the 16 × 16 tile, and the 32 × 32
backward tile remains future work ([ROADMAP.md](../ROADMAP.md)).

`tc_attention_backward` requires that the forward ran with
`return_lse = true` (or that LSE was recomputed under the same
row-max-shifted convention). Tested by `tests/test_attention_backward.c`
against a numerical-differences reference, validating `dQ`/`dK`/`dV` to
~3e-3 RMS-scaled error.

## Function Constants

`flash_attention.metal` exposes:

```metal
constant bool g_causal      [[function_constant(0)]];
constant bool g_return_lse  [[function_constant(1)]];
constant bool g_use_window  [[function_constant(2)]];
constant bool g_use_alibi   [[function_constant(3)]];
```

`flash_attention_d128.metal` exposes the same four as `g128_*`; the
backward kernels expose only `g_bw_causal` / `g_bw128_causal`.

`lib/ops/attention.mm` caches one specialized pipeline per
`(name, causal, return_lse, has_window, has_alibi)` key. There are 16
possible forward combinations, of which a typical workload touches 4 to 6.
`LSE`, `window_size`, and `alibi_slopes` are themselves declared
`function_constant`-gated buffer arguments, so unused variants do not even
bind them.

## Causal Masking

`causal = true` clamps each query to attend only to keys at positions
`j ≤ i`. Whole K-blocks strictly above the diagonal are never iterated
(`last_block` clamp above), the boundary block is partially masked, and
everything below the diagonal takes the branchless interior path.

When `seq_q != seq_kv` (cross-attention or a decode-step prefill), the
mask uses absolute positions, so that query `i` attends to keys at
`0..(seq_kv - seq_q + i)`.

## Grouped-Query and Multi-Query Attention (GQA / MQA)

Set `kv_heads < heads`. The constraint is `heads % kv_heads == 0`. Each
KV head is shared by `heads / kv_heads` query heads. Common configurations:

| Model | heads | kv_heads | group |
|---|---:|---:|---:|
| Llama-2 7B | 32 | 32 | 1 (no GQA) |
| Llama-2 13B | 40 | 40 | 1 |
| Llama-2 70B | 64 | 8 | 8:1 GQA |
| Llama-3 8B | 32 | 8 | 4:1 GQA |
| Llama-3 70B | 64 | 8 | 8:1 GQA |
| MQA (e.g. PaLM) | H | 1 | H:1 |

The kernel reads K and V with the head index
`h_kv = h * kv_heads / heads`, which requires no replication of K or V, no
additional memory, and no additional dispatch.

Validated by `tests/test_attention_correctness.c` with MQA (1 KV head),
GQA at H/2, and GQA at H=8 / KV=2 with D=128.

## Sliding-Window Attention

Set `window_size > 0`. Each query at position `i` attends only to keys
within `[i - window_size + 1, i]`. Mistral 7B uses `window_size = 4096`.
Combine freely with causal.

As of v0.2.0 the window prunes tiles in addition to masking scores.
K-blocks entirely below the window are skipped via `first_block`
(see [§6 above](#6-sliding-window-tile-pruning-and-the-last-tile-mask-fix)),
and the residual boundary condition `gq > gk + window_size` is applied as
a `-inf` offset in the masked score path.

## Attention with Linear Biases (ALiBi)

Set `alibi_slopes` to a host fp32 array of length `heads`. The kernel
applies:

```
S[i, j] -= alibi_slope[h] * (i - j)
```

Internally the slope is pre-scaled by `log2(e)` to match the base-2
softmax, and the bias is added as `alibi_log2 * (gk - gq)`.

`alibi_slopes` is read by the host at dispatch time and pushed into the
encoder via `setBytes:`, which requires no additional GPU memory. BLOOM
and several open models use ALiBi in place of RoPE, and ALiBi may be
combined with causal masking, a window, and GQA. An ALiBi-enabled dispatch
always takes the masked softmax path, because the bias is
position-dependent on every element.

## Paged Split-K Decode Attention (bitwise, `attention_decode.h`)

`tc_attention_decode_splitk` is the decode-side op of the GeoRefine and
MoThRA bitwise kernel family, computing M = 1..8 query rows (a
speculative-verify pass) against a paged KV cache with binary32
accumulation and one rounding on output. Q is bf16 or f32, O is bf16 or
f32, and KV is bf16, IEEE f16, or GGML `block_q8_0` along head_dim
(dequantized in registers as `bf16_rne(f32(d) * q)`). An optional f32 gate
multiplies the output by a fixed-sequence sigmoid (the Qwen3.5/3.6
attention output gate). Supported head dimensions are 128 and 256, with
GQA groups up to 16.

The contract is bitwise equality:

- keys are cut into fixed splits of `split_tokens` (default 256), a
  deployment constant that never depends on M or occupancy;
- each score is ONE FMA chain per key over the head dimension in element
  order `0..D-1`, from `+0`, then `* scale` (score order
  `TC_ATTN_SCORE_LANE_PER_KEY`, the certified order since 2026-09-25: one
  thread per key, no cross-lane reduction). The first order (a 32-lane
  walk plus an xor butterfly 16,8,4,2,1) stays selectable as
  `TC_ATTN_SCORE_XOR_BUTTERFLY` for comparison only; the two give
  different bits (negative control NC3). Softmax pieces use a
  fixed-order `exp` built from FMAs
  (`kernels/metal/tc_georefine_common.h`);
- splits are combined in split order; the output is rounded to bf16 once.

**M-invariance** means that the bits written for query row `m` are
identical whether the call ran with M=1, M=4, or M=8, which is what makes
the kernel usable for speculative decoding and batched serving. It follows
from the fixed split size, zero atomics (each `(m, h, split)` partial
receives its own workspace slot), and a strict-index-order reduction.

The Metal kernel (`kernels/metal/attention_decode_splitk.metal`, compiled
with `-fno-fast-math -ffp-contract=off` via `STRICT_SOURCES`) and the CPU
reference `tc_attention_decode_splitk_ref`
(`lib/ops/attention_decode_ref.c`) share the arithmetic header. The
reference models the GPU's binary32 environment on the CPU, covering
DAZ/FTZ in add, sub, mul, fma and divide, canonical NaN, and Apple's
`fmax`. The two are bitwise equal.

`tests/test_attention_decode_splitk.c` gates: primitive conformance (G0),
backend == reference (G1), M-invariance (G2), paging and stride invariance
(G3), an FP64 tolerance report (G4), q8_0 == reference and ==
bf16-on-dequantized-cache (G5), batched sequences (G6), f16 == reference
and == bf16 on bf16-representable values (G7), encoder entry point ==
synchronous call (GE), gated/f32-I/O calls == reference (GG), and three
negative controls (flipped K bit, other split size, other score order).
Set `TC_AD_GATE_LEVEL=full` for contexts up to 65536 and
`TC_AD_EXTRA_CTX=N` for a longer case.
`bench/bench_attention_decode_splitk.c` reports time against context
length.

`TC_AD_RPT` and `TC_AD_HPT` regroup rows and heads per threadgroup, and
`TC_AD_PROFILE=1` prints GPU times. None of these changes a result bit.

`tc_attention_decode_splitk_encode` encodes the same two dispatches into a
caller-owned `MTLCommandBuffer` (or an open serial compute encoder) and
returns without commit or wait; `tc_buffer_wrap_mtl` wraps the caller's
`MTLBuffer`s. It reads nothing from the tables on the host (the page check
belongs at cache-append time; `TC_AD_ENCODE_CHECK=1` restores it for
debugging), and needs a caller-owned workspace. A contiguous per-head
cache `[kv_head][max_seq][head_dim]` maps to the descriptor as
`block_size = max_seq`, `max_blocks_per_seq = 1`, `block_table = {0}`,
token stride = one row, head stride = `max_seq` rows (gate G3 runs that
layout).

### Heterogeneous Mixed-Precision KV Decode (CUDA)

For long-context decode in which KV capacity is the binding constraint,
v0.2.0 adds a second bitwise M-invariant decode family, **GLC-UNI1**
(`include/tensorcore/glc_kv_decode.h`).

It extends the same determinism contract (fixed deployment
`split_tokens`, zero atomics, strict-order split reduction) to a block
table whose pages each carry their own
`(fmt_k_rope, fmt_k_nope, fmt_v)` descriptors drawn from the five formats
`FP32`, `Q8_0`, `TQ4`, `TQ3`, and `TQ2P5`, so attention sinks and hot
pages stay high-precision while cold pages demote to 3- or 2.5-bit, with
no host re-packing at decode time. It also provides
`tc_glc_kv_compact_page()`, an async in-VRAM page-compaction kernel that
re-quantizes a page (`Q8_0 → TQ4 → TQ3 → TQ2P5`) on a caller-supplied
`cudaStream_t` without a host roundtrip.

Qualified on physical hardware across `sm_80`, `sm_86`, `sm_90`, and
`sm_120` (0 differing bits for M=1 vs 4 vs 16; GPU-vs-CPU
`max_diff = 5.960e-08`; compaction byte-identical to the CPU reference),
plus the Apple M2 Ultra and Windows 11 CPU references.

Format tables, bit-packing, determinism flags, the C example, and the
per-target parity receipts are in
[docs/glc_kv_decode.md](glc_kv_decode.md).

## Threadgroup-Memory Budget

Threadgroup memory is ~32 KB per threadgroup on M-series, and staying at
or under 16 KB admits **two** threadgroups per core. The on-chip working
set per CTA is `Br × Bc + Br × D + Bc × D` fp16 elements plus fp32
accumulators and reductions. The v0.2.0 layouts:

**Forward, D=64, Br=Bc=32 (`flash_attention.metal`), 15.4 KB:**

| Region | Size | Note |
|---|---:|---|
| `sV` | 32 × 64 × 2 = 4 KB | stages `Q` in the prologue, then is `sV` |
| `sK` | 32 × 64 × 2 = 4 KB | separate buffer, enabling dual-DMA |
| `sS` | 32 × 32 × 4 = 4 KB | fp32 scores |
| `sP` | 32 × 32 × 2 = 2 KB | fp16 probabilities |
| `m_row`/`l_row`/`alpha_row` | 3 × 32 × 4 = 384 B | online softmax state |
| `sg_scratch` | 4 × 64 × 4 = 1 KB | diag(alpha) + epilogue |

No `sQ` region exists, because `Q` resides in registers.

**Forward, D=128, Br=Bc=32 (`flash_attention_d128.metal`), 24.4 KB:**
same structure with `sK` and `sV` at 8 KB each, `sg_scratch` at 8 × 64 × 4
= 2 KB, under the 32 KB cap with no register spill.

**Backward:** ~22 KB at D=64 (32 × 32) and ~18.5 KB at D=128 (16 × 16),
after removing `sO` and aliasing `sdP` + epilogue scratch onto `sS`.

The v0.1 D=128 forward ran Br=Bc=16 at ~15 KB because D-proportional
tiles dominate the budget. Br=Bc=64 at D=128 would need ~64 KB, which
exceeds the 32 KB cap.

## Future Work

Tracked in [ROADMAP.md](../ROADMAP.md):

- D=128 backward at the 32 × 32 tile, matching the forward.
- Br=Bc=64 forward at D=64 on Apple9+ via further region aliasing.
- Apple M5 (`Apple10`) Metal 4 `mpp::tensor_ops` forward
  (`tensorops_flash_attention.metal`, 64 × 64 tiles), scaffold present and
  pending qualification on physical M5 hardware.
- Physical AMD ROCm/HIP qualification (`scripts/ci_amd_smoke.sh`).

## Adding a New Attention Variant

To add a new score modifier such as a per-query bias matrix or a relative
position embedding:

1. Add a function constant to `flash_attention.metal` (e.g.
   `g_use_my_bias [[function_constant(4)]]`) and the `g128_` twin in
   `flash_attention_d128.metal`.
2. Add the score adjustment inside the **masked** softmax branch of the
   inner loop, branched on the constant. If the modifier can ever be
   position-dependent, also exclude it from the `interior` predicate,
   because otherwise the fast path will skip it.
3. Add the corresponding field to `tc_attention_desc`, using the
   "`0`/`NULL` means not set" convention so the ABI does not break.
4. Update `lib/ops/attention.mm` to wire the constant into the pipeline
   cache key and `resolve_pipeline`.
5. Add a correctness test in `tests/test_attention_correctness.c`,
   including a ragged `seq_kv` case so the last-tile padding path is
   covered.

GQA, window, and ALiBi all followed this pattern and added zero overhead
on the legacy paths.
