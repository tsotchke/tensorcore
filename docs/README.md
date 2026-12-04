# tensorcore — documentation index

This directory is the full reference for `tensorcore`: the *what*, the *how*,
the *why*, and the *where it's going*. Top-level files in the repo root
(`README.md`, `ROADMAP.md`, `CHANGELOG.md`, `ONBOARDING.md`, `CONTRIBUTING.md`)
are the entry points; everything below goes deeper.

## Where everything is (`v0.2.0`)

- **[releases/0.2.0.md](releases/0.2.0.md)** — current `v0.2.0` release notes,
  6-target physical hardware qualification matrix, and kernel wins.
- **[INDEX.md](INDEX.md)** — every tracked document under `docs/`, generated
  by `scripts/build_doc_indexes.py`; the repository-wide list is the root
  `INDEX.md`.
- **[glc_kv_decode.md](glc_kv_decode.md)** — GLC-UNI1 mixed-precision paged
  Split-K decode attention (`FP32`/`Q8_0`/`TQ4`/`TQ3`/`TQ2P5`) and async
  in-VRAM GPU page compaction.
- **[webgpu.md](webgpu.md)** — WebGPU WGSL compute backend (`bindings/webgpu/`,
  `@tsotchke/tensorcore-webgpu`), 5 compute shaders, buffer pooling, and
  real-GPU Chrome Dawn/Metal verification.
- **[eshkol_integration.md](eshkol_integration.md)** — complete Eshkol `v1.4.0`
  ABI integration (`tc_eshkol_*` + `eshkol_tc_*` runtime capabilities, DiLoCo
  v2 projections, `buffer_from_ptr`, and `attention_forward_ex`).
- **[riemannian_and_quantum.md](riemannian_and_quantum.md)** — Riemannian
  manifolds (Poincaré, Lorentz, Sphere, Stiefel, Torus, Product), Lie groups
  ($SO(3)$, $SU(2)$), Riemannian Adam, and quantum primitives.
- **[amd_hip_first_run.md](amd_hip_first_run.md)** — first-run smoke guide for
  the experimental AMD ROCm/HIP backend (`scripts/ci_amd_smoke.sh`).
- **[deployment.md](deployment.md)** — the heterogeneous-mesh operating
  handbook for the distributed substrate.
- **[design/tc-cuda-universal-substrate-20260827.md](design/tc-cuda-universal-substrate-20260827.md)**
  — the tc-cuda design: CUDA source as a fail-closed on-ramp to the substrate.
- **[../lib/hip/README.md](../lib/hip/README.md)** — the experimental
  HIP/chipStar backend.

## Reading order for a new contributor

1. **[README.md](../README.md)** — the thesis ("CUDA for Apple"), what v0.1
   ships, and the relationship to the surrounding projects.
2. **[ONBOARDING.md](../ONBOARDING.md)** — 30-second tour, the working set,
   constraints to know.
3. **[architecture.md](architecture.md)** — how the library is put together
   internally: device init, pipeline cache, buffer pool, op dispatch,
   fallback ladder.
4. **[api_reference.md](api_reference.md)** — every public C symbol, grouped
   by header, with shapes and dtype rules.
   Or **[api_overview.md](api_overview.md)** for the flat one-line-per-
   symbol map.
5. **[cuda_comparison.md](cuda_comparison.md)** — the explicit
   tensorcore-vs-CUDA map. If you came from NVIDIA-land, start here.
6. **[ROADMAP.md](../ROADMAP.md)** — what's next and how confident we are.

## Reading order for a downstream consumer

1. **[releases/0.2.0.md](releases/0.2.0.md)** — qualified platforms,
   ABI changes, upgrade guidance, release artifacts, and known limitations.
2. **[integrating_tensorcore.md](integrating_tensorcore.md)** — build,
   install, link via CMake / pkg-config / Python.
3. **[api_reference.md](api_reference.md)** — the C ABI you'll be calling.
4. **[gguf.md](gguf.md)** + **[quantized.md](quantized.md)** — if you're
   loading a real model and running inference.
5. **[python.md](python.md)** — if you'd rather work in Python.
6. **[troubleshooting.md](troubleshooting.md)** — when something doesn't
   work.

## Reading order for an Eshkol / sibling-project integrator

1. **[eshkol_integration.md](eshkol_integration.md)** — bridge layout,
   builtins, opt-in env flag.
2. **[architecture.md](architecture.md)** — so you understand what the
   FFI layer is wrapping.
3. **[ROADMAP.md](../ROADMAP.md) §v0.4** — the consolidation plan that
   makes the three Metal backends in `eshkol-platform`,
   `quantum_geometric_tensor`, and `semiclassical_qllm` collapse to one.

## Topic index

### Concepts

- **[architecture.md](architecture.md)** — internals: device, pipeline
  cache, buffer pool, op dispatch, fallback ladder, autotune.
- **[dtypes.md](dtypes.md)** — the 10-dtype spectrum, what's native vs
  emulated, accumulation rules.
- **[family_gating.md](family_gating.md)** — Apple7..Apple10 detection (Apple11 reserved),
  per-dtype hardware gates, SDK gates, and how the dispatch picks a path.
- **[cuda_comparison.md](cuda_comparison.md)** — direct
  cuBLAS / cuDNN / CUTLASS / NCCL / Triton ↔ tensorcore equivalents.
- **[tc-cuda/README.md](tc-cuda/README.md)** — the tc-cuda v1 CUDA subset
  authority: the 55-construct accept-list, the unsupported list, and the
  fail-closed policy, all generated from `docs/tc-cuda/subset.v1.json`.

### Kernels

- **[gemm.md](gemm.md)** — `tc_gemm` and friends: tile sizes, kernel
  variants, env flags, autotune.
- **[attention.md](attention.md)** — `tc_attention_forward` and backward:
  FlashAttention-2 design, D=64 / D=128 paths, causal / GQA / sliding
  window / ALiBi.
- **[training_kernels.md](training_kernels.md)** — RMSnorm, LayerNorm,
  RoPE, SwiGLU, softmax, AdamW, and fused RMSnorm+GEMV.
- **[conv2d.md](conv2d.md)** — im2col + GEMM strategy, forward + backward.
- **[quantized.md](quantized.md)** — Q4_0 / Q8_0 packed format, GPU
  quantization, GEMV path, async batching.

### Subsystems

- **[gguf.md](gguf.md)** — the GGUF v3 reader, metadata helpers, bulk
  tensor loading, matrix descriptors.
- **[distributed.md](distributed.md)** — distributed primitives, single /
  ring / GLOO backends, the world_size=1 path, TCP baseline, and fork
  tests.
- **[transport_auth.md](transport_auth.md)** — versioned mutual identity
  authentication, rank binding, replay behavior, and PSK rotation.
- **[diloco.md](diloco.md)** — low-communication outer-loop training for
  cross-site meshes, plus current implementation status.
- **[mesh_resource_scheduler.md](mesh_resource_scheduler.md)** — the
  mesh-wide lease and queue controller for shared GPU hardware.
- **[python.md](python.md)** — the `tensorcore` Python binding, ctypes
  layout, numpy interop.

### Operations

- **[releases/0.2.0.md](releases/0.2.0.md)** — current public release
  contract and 6-target hardware qualification matrix.
- **[releases/0.1.23.md](releases/0.1.23.md)** — prior `0.1.23` release notes.
- **[release_privacy.md](release_privacy.md)** — public-source privacy gate,
  safe examples, export rules, and Git-history requirements.
- **[campaigns/tensorcore-finish-20260824/README.md](campaigns/tensorcore-finish-20260824/README.md)** —
  current production-closure campaign: audited blockers, dependency order,
  hard gates, hardware matrix, and definition of finished.
- **[tensorcore_full_capability_campaign.md](tensorcore_full_capability_campaign.md)** —
  ICC-controlled cross-repository program, adapter ownership, implemented
  decentralized-training baseline, execution waves, and fleet exit gates.
- **[campaigns/tensorcore-full-capability-20260714/README.md](campaigns/tensorcore-full-capability-20260714/README.md)** —
  individual ICC handoff notes for the TensorCore, qLLM, computer_mesh, QGTL,
  Eshkol, and Selene repository agents.
- **[research/TENSORCORE_BEYOND_SOTA_CAMPAIGN_2026-07-14.md](research/TENSORCORE_BEYOND_SOTA_CAMPAIGN_2026-07-14.md)** —
  current primary-source frontier observatory and benchmark-gate policy.
- **[research/cuda_on_metal_ecosystem_survey_20260828.md](research/cuda_on_metal_ecosystem_survey_20260828.md)** —
  ICC-grounded ecosystem survey and build/borrow/reject decision for first-party
  CUDA source/API compatibility on Apple Metal.
- **[integrating_tensorcore.md](integrating_tensorcore.md)** — link tensorcore
  into another C / C++ / Python / CMake project.
- **[eshkol_integration.md](eshkol_integration.md)** — the Eshkol FFI
  bridge (drop-in shim, opt-in env flag).
- **[benchmarks.md](benchmarks.md)** — measured TFLOPS and tok/s per shape,
  dtype, and chip; how to reproduce.
- **[troubleshooting.md](troubleshooting.md)** — metallib not found,
  family gating misfires, dtype-unsupported errors, etc.
- **[codebase_audit.md](codebase_audit.md)** — what ICC's deterministic
  codebase tool sees: file count, call-graph stats, dead-code candidates,
  ground-truth confirmations of the architecture doc.
- **[kernels.md](kernels.md)** — per-file walkthrough of every `.metal`
  kernel: tile layouts, function constants, threadgroup memory budget.
- **[ci_and_scripts.md](ci_and_scripts.md)** — what each CI workflow
  runs and what every helper script in `scripts/` does.
- **[hardware_runner_setup.md](hardware_runner_setup.md)** — M5/SDK26
  self-hosted runner setup and Hardware Evidence preflight runbook.
- **[hardware_evidence_contribution.md](hardware_evidence_contribution.md)** —
  zero-cost, one-shot M4/M5 evidence handoff from borrowed or contributor
  hardware without persistent runner registration.
- **[mesh_resource_scheduler.md](mesh_resource_scheduler.md)** — how agents
  submit shared-resource jobs without killing each other's work.

### Recipes — assembling real workloads

- **[inference.md](inference.md)** — end-to-end Llama decode step from
  GGUF load through `tc_attention_forward` to next-token logits.
- **[training_loop.md](training_loop.md)** — one full transformer-block
  forward + backward + AdamW; every tensorcore call in order.

### Foundations

- **[memory_model.md](memory_model.md)** — unified memory, buffer pool,
  streams, command-buffer batching, threading.
- **[numerics.md](numerics.md)** — `rms_scaled` error metric, fp32
  accumulators, bit-exact guarantees, what the test suite enforces.
- **[faq.md](faq.md)** — common confusions answered in one place.

### Advanced topics

- **[precision_emulation.md](precision_emulation.md)** — SF64 / DF64 /
  FP24 / FP53 precision modes inherited from the eshkol-platform lineage.
- **[release_process.md](release_process.md)** — how a release goes from
  version bump → tag → CI → wheel → GitHub release artifact.
- **[development_setup.md](development_setup.md)** — zero-to-running
  guide for a fresh Mac (Apple Silicon path) and for non-Apple
  platforms (portable CPU only).
- **[observability.md](observability.md)** — runtime introspection:
  `tc_last_backend`, autotune cache, hardware evidence JSON, env
  knobs.
- **[glossary.md](glossary.md)** — every term used in the docs and
  source defined in one place.
- **[extending.md](extending.md)** — kernel-add tutorial with a worked
  example (a hypothetical `tc_gelu_forward`), worked through all five
  layers from `.metal` source to test.

### Per-directory READMEs

- **[../examples/README.md](../examples/README.md)** — what each
  compilable example demonstrates and how to read them.
- **[../tests/README.md](../tests/README.md)** — what each default and
  portable-CPU correctness test covers, including tolerances and skip
  semantics.
- **[../bench/README.md](../bench/README.md)** — what each TFLOPS /
  tok/s harness measures and how to interpret its output.

## Where the source lives

| What you want to read | Where to look |
|---|---|
| Public C ABI | `include/tensorcore/*.h` |
| Op dispatch (host) | `lib/ops/{gemm,attention,training,conv,quantized}.mm` |
| Device init / pipeline cache / buffer pool | `lib/core/{device,pipeline_cache,buffer_pool}.mm` |
| Autotune | `lib/core/autotune.cpp` |
| Metal kernels | `kernels/metal/*.metal` |
| GGUF reader | `lib/io/gguf.c` |
| Distributed | `lib/distributed/{distributed,ring_local}.mm`, `lib/distributed/{distributed_cpu,gloo_tcp}.cpp` |
| Mesh resource scheduler | `scripts/mesh_resource_scheduler.py` |
| MPS + Accelerate fallbacks | `lib/fallback/{mps_gemm.mm,accelerate_gemm.c}` |
| M5 / Metal 4 TensorOps | `lib/tensorops/tensorops_m5.mm` (SDK-gated) |
| Eshkol bridge | `eshkol/bridge/tensorcore_codegen.cpp` |
| Python binding | `python/tensorcore/__init__.py` |
| Correctness tests | `tests/*.c` |
| Benchmarks | `bench/*.c` |
| Examples | `examples/*.c` |
