# First physical AMD run

Set `OUT` to a new directory on the runner’s designated artifact volume, select the installed ROCm prefix, and run from the release source:

```sh
mkdir -p "$OUT"
TC_HIP_PREFIX=/opt/rocm TC_HIP_BUILD_DIR="$OUT/build" \
  TENSORCORE_HIP_SMOKE_EVIDENCE_PATH="$OUT/amd-hip.json" \
  bash scripts/ci_amd_smoke.sh
```

The strict run requires HIP initialization on a device identified as AMD and FP32 and FP16 GEMM results through hipBLAS. The existing HIP producer records the source identity, toolchain evidence, observed backend and kernel names. Keep the raw log when any prerequisite fails before receipt generation. Inspect provenance and match the release SHA before crediting the board. Record the observed GPU architecture, ROCm version and library digests separately for native ROCm and chipStar profiles.

This is a functional bring-up check. Qualification additionally requires same-shape hipBLASLt comparisons on the selected GPU, device-resident versus staged inputs, RCCL on the claimed topology, and installed-client runs. Keep each unmeasured dtype and workload open.
