# GLC-UNI1 Mixed-Precision Paged Split-K Decode & Async Compaction

`include/tensorcore/glc_kv_decode.h` provides a **bitwise M-invariant** Split-K paged decode attention kernel over heterogeneous mixed-precision KV pages (`FP32`, `Q8_0`, `TQ4`, `TQ3`, `TQ2P5`), paired with an async in-VRAM GPU page-compaction kernel that performs no host roundtrip.

## Rationale for Heterogeneous Mixed-Precision KV Pages

Long-context autoregressive decoding is bound by memory bandwidth and VRAM capacity, and tokens and key dimensions differ in their sensitivity to quantization, so the format is selected per page:

- **Attention sinks & recent hot pages** stay in high precision (`Q8_0` or `FP32`).
- **Mid-age pages** demote non-RoPE key slices and values to 4-bit (`TQ4`) while keeping RoPE key slices (`k_rope_dim`) at `Q8_0`.
- **Cold / ultra-cold pages** demote non-RoPE keys and values to 3-bit (`TQ3`) or 2.5-bit (`TQ2P5`) while keeping `k_rope_dim` at `TQ4`.

Every physical page carries its own independent `(fmt_k_rope, fmt_k_nope, fmt_v)` descriptors, so a single sequence can mix all five formats across its block table with no host re-packing at decode time.

## Supported Formats & Exact Bit-Packing

| Enum | Value | Description | Payload Bytes (`dim` elements) |
|---|---:|---|---|
| `TC_GLC_KV_FP32` | `0` | IEEE-754 binary32 (`scale = 1.0f`) | `dim * 4` |
| `TC_GLC_KV_Q8_0` | `1` | Symmetric 8-bit `int8_t` in `[-127, +127]`, `scale = amax / 127` | `dim` |
| `TC_GLC_KV_TQ4` | `2` | Symmetric 4-bit `[-7, +7]` biased `+7` in `[0, 14]`, 2 nibbles/byte | `(dim + 1) / 2` |
| `TC_GLC_KV_TQ3` | `3` | Symmetric 3-bit `[-3, +3]` biased `+3` in `[0, 6]`, tightly packed 3 bits/elem | `(dim * 3 + 7) / 8` |
| `TC_GLC_KV_TQ2P5` | `4` | 5 symmetric levels `{-2,-1,0,+1,+2}`, pairs encoded as `(q0+2)*5+(q1+2) ∈ [0..24]` in 5 bits | `(dim * 5 + 15) / 16` |

Query `tc_glc_kv_vec_payload_bytes(fmt, dim)` to compute exact per-vector byte strides for any dimension.

## Bitwise M-Invariance & Determinism Contract

For speculative decoding, batched serving, and exact replay, the output for any query row `m` must never change when batch size `M` changes (`M=1` vs `M=4` vs `M=16`):

- **Fixed deployment split size:** `split_tokens` (default `256`) never depends on `M` or GPU occupancy.
- **Zero atomics:** Phase 1 writes each `(m, h, split)` partial into a dedicated workspace slot; Phase 2 reduces splits in strict index order `sp = 0 .. num_splits - 1`.
- **Strict floating-point flags:**
  - CUDA (`lib/cuda/glc_kv_decode.cu`): compiled with `--fmad=false --prec-div=true --prec-sqrt=true`.
  - CPU reference (`lib/ops/glc_kv_decode_cpu.c`): compiled with `-fno-fast-math -ffp-contract=off` (`/fp:strict` on MSVC).
- **Optional QK-Norm & Output Gate:** Supports per-head RMSNorm on `Q` and `K` (`apply_qk_norm = 1`, optional `q_norm_weight` / `k_norm_weight`) and post-attention sigmoid output gating (`y *= 1 / (1 + exp(-gate))`).

## Async In-VRAM GPU Page Compaction

`tc_glc_kv_compact_page()` re-quantizes a physical page (for example `Q8_0 → TQ4 → TQ3 → TQ2P5`) directly inside GPU VRAM on a caller-supplied `cudaStream_t` (`on_device = 1`), without a host roundtrip. Each CUDA block handles one `(token_slot, kv_head)` vector, dequantizes into shared memory, computes exact `amax`, and packs directly into the destination device buffers.

## Minimal C Example

```c
#include "tensorcore/glc_kv_decode.h"
#include <math.h>
#include <string.h>

tc_glc_kv_decode_desc_t desc;
memset(&desc, 0, sizeof(desc));
desc.num_rows           = 4;
desc.num_q_heads        = 24;
desc.num_kv_heads       = 4;
desc.k_rope_dim         = 64;
desc.k_nope_dim         = 192;
desc.v_dim              = 256;
desc.page_size          = 16;
desc.max_blocks_per_seq = 5;
desc.split_tokens       = 32;
desc.max_ctx_len        = 80;
desc.softmax_scale      = 1.0f / sqrtf(256.0f);
desc.qk_norm_eps        = 1e-6f;
desc.apply_qk_norm      = 1;

size_t ws_bytes = tc_glc_kv_decode_workspace_bytes(&desc);
// Allocate device workspace (for on_device=1) or pass NULL on CPU (on_device=0)
tc_status_t st = tc_glc_kv_decode_splitk(
    &desc, d_Q, d_pages, d_block_table, /*row_seq=*/NULL, d_ctx_lens,
    d_q_norm_w, d_k_norm_w, d_gate, d_workspace, d_out, cuda_stream, /*on_device=*/1);
```

## Verified Hardware Parity (`v0.2.0`)

Verified by `tests/test_glc_kv_decode.c` across all five formats (`FP32`, `Q8_0`, `TQ4`, `TQ3`, `TQ2P5`) at `k_rope_dim = 64`, `k_nope_dim = 192`, and `v_dim = 256`, with 4 KV heads and 24 query heads, QK-norm and the output gate enabled:

| Hardware Target | Bitwise M-Invariance (`M=1` vs `4` vs `16`) | GPU vs CPU Parity (`max_diff`) | Async In-VRAM Compaction |
|---|---|---|---|
| NVIDIA A100-SXM4-40GB (`sm_80`, CUDA 12.9) | `0` differing bits | `5.960e-08` | Byte-identical to CPU |
| NVIDIA GeForce RTX 3090 (`sm_86`, CUDA 12.4) | `0` differing bits | `5.960e-08` | Byte-identical to CPU |
| NVIDIA H100 80GB HBM3 (`sm_90`, CUDA 12.9) | `0` differing bits | `5.960e-08` | Byte-identical to CPU |
| NVIDIA RTX PRO 6000 Blackwell (`sm_120`, CUDA 12.9) | `0` differing bits | `5.960e-08` | Byte-identical to CPU |
| Apple M2 Ultra (CPU ref) & Windows 11 (`x86_64`) | `0` differing bits | Exact reference | Exact reference |
