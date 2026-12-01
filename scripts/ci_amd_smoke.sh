#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${TENSORCORE_HIP_SMOKE_EVIDENCE_PATH:?Set the destination for the hardware receipt}"
export REQUIRE_HIP=1 TC_HIP_REQUIRE_AMD=1
exec "$ROOT/scripts/ci_hip_smoke.sh"
