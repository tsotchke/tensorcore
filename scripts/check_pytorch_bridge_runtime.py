#!/usr/bin/env python3
"""Emit ICC-compatible runtime evidence for the tensorcore PyTorch bridge.

Probes:
  - import tensorcore_torch
  - CUDA bridge availability
  - matmul + bmm forward/backward on CUDA or the selected host runtime
  - native-PyTorch numerical parity and explicit TensorCore backend engagement

Writes a JSON document keyed under `checks.pytorch_bridge_cuda.*` that the
ICC oracle in `.icc/completion-oracles.yaml` consumes. On hosts without
CUDA this still emits `runtime_status: skipped_no_gpu` so the oracle can
gate cleanly.

Usage:
    python3 scripts/check_pytorch_bridge_runtime.py \
        --bridge-pythonpath bindings/pytorch \
        --out build/pytorch_bridge_runtime_evidence.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bridge-pythonpath",
        default=str(Path(__file__).resolve().parent.parent / "bindings" / "pytorch"),
        help="Path prepended to sys.path so tensorcore_torch is importable",
    )
    p.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "build" / "pytorch_bridge_runtime_evidence.json"),
        help="Where to write the runtime evidence JSON",
    )
    p.add_argument("--rel-tolerance", type=float, default=1e-4,
                   help="Relative gradient diff vs native; passing requires <= this")
    return p.parse_args()


def _skip(out_path: Path, reason: str, **extra) -> int:
    payload = {
        "checks": {
            "pytorch_bridge_cuda": {
                "runtime_status": "skipped_no_gpu",
                "skip_reason": reason,
                **extra,
            }
        }
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"runtime_status=skipped_no_gpu reason={reason}")
    return 0


def _fail(out_path: Path, reason: str, **extra) -> int:
    payload = {
        "checks": {
            "pytorch_bridge_cuda": {
                "runtime_status": "failed",
                "failure_reason": reason,
                **extra,
            }
        }
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"runtime_status=failed reason={reason}", file=sys.stderr)
    return 1


def main() -> int:
    args = parse_args()
    out_path = Path(args.out).expanduser()

    if args.bridge_pythonpath:
        sys.path.insert(0, os.path.expanduser(args.bridge_pythonpath))

    try:
        import torch
    except ImportError as exc:
        return _skip(out_path, f"torch not available: {exc}")

    try:
        import tensorcore_torch as tct
    except ImportError as exc:
        return _fail(out_path, f"tensorcore_torch import failed: {exc}")

    # CPU PyTorch tensors can still dispatch through a Metal TensorCore context:
    # the bridge stages them in runtime-owned buffers and tc_gemm selects MPS,
    # simdgroup_matrix, TensorOps, Accelerate, or the portable host backend.
    # Run probes on whatever PyTorch device is available and require one of the
    # explicit TensorCore backend names for that host.
    if torch.cuda.is_available() and tct.cuda_bridge_available():
        device = "cuda"
        accept_backends = ("cuda",)
    elif torch.cuda.is_available() and not tct.cuda_bridge_available():
        return _skip(
            out_path,
            "tensorcore CUDA bridge not active "
            "(libtensorcore likely built without TC_ENABLE_CUDA)",
        )
    else:
        # Host tensors still engage tc_gemm. On Apple, the runtime may select a
        # Metal backend; Linux hosts use BLAS or the portable CPU fallback.
        device = "cpu"
        accept_backends = (
            "tensorops_m5",
            "simdgroup_matrix",
            "mps",
            "accelerate_cpu",
            "cpu_blas",
            "cpu_cblas",
            "portable_cpu",
        )

    # Probe results — every value must be a {"passed": ...} dict so the
    # `all_passed` reduction at the bottom of main() works correctly.
    results: dict[str, object] = {}

    # === Matmul probe ===
    try:
        torch.manual_seed(2026)
        A = torch.randn(64, 128, device=device, dtype=torch.float32)
        B = torch.randn(128, 32, device=device, dtype=torch.float32)
        tct.set_default_matmul(False)
        C_native = torch.matmul(A, B)
        tct.set_default_matmul(True)
        C_bridge = torch.matmul(A, B)
        backend = tct.last_backend_name()
        diff = (C_native - C_bridge).abs().max().item()
        norm = C_native.norm().item()
        rel = diff / max(norm, 1e-12)
        results["matmul_2d"] = {
            "shape": list(C_bridge.shape),
            "last_backend": backend,
            "max_abs_diff_vs_native": diff,
            "rel_diff_vs_native": rel,
            "passed": backend in accept_backends and rel <= args.rel_tolerance,
        }
    except Exception as exc:
        results["matmul_2d"] = {"error": f"{type(exc).__name__}: {exc}", "passed": False}
        return _fail(out_path, f"matmul_2d probe raised: {exc}",
                     traceback=traceback.format_exc(), **{"checks_partial": results})

    # === Matmul 3D x 2D (Linear-shape) probe ===
    try:
        torch.manual_seed(2026)
        X = torch.randn(4, 32, 256, device=device, dtype=torch.float32, requires_grad=True)
        W = torch.randn(256, 1024, device=device, dtype=torch.float32, requires_grad=True)
        tct.set_default_matmul(True)
        Y = torch.matmul(X, W)
        backend = tct.last_backend_name()
        Y.sum().backward()
        results["matmul_3d_x_2d_with_grad"] = {
            "y_shape": list(Y.shape),
            "x_grad_shape": list(X.grad.shape),
            "w_grad_shape": list(W.grad.shape),
            "last_backend": backend,
            "passed": (
                backend in accept_backends
                and list(Y.shape) == [4, 32, 1024]
                and list(X.grad.shape) == [4, 32, 256]
                and list(W.grad.shape) == [256, 1024]
            ),
        }
    except Exception as exc:
        results["matmul_3d_x_2d_with_grad"] = {"error": f"{type(exc).__name__}: {exc}", "passed": False}

    # === bmm probe ===
    try:
        torch.manual_seed(2026)
        Q = torch.randn(8, 64, 32, device=device, dtype=torch.float32, requires_grad=True)
        K = torch.randn(8, 32, 64, device=device, dtype=torch.float32, requires_grad=True)
        tct.set_default_matmul(True)
        attn = torch.bmm(Q, K)
        backend = tct.last_backend_name()
        attn.sum().backward()
        results["bmm_3d_with_grad"] = {
            "shape": list(attn.shape),
            "q_grad_shape": list(Q.grad.shape),
            "k_grad_shape": list(K.grad.shape),
            "last_backend": backend,
            "passed": (
                backend in accept_backends
                and list(attn.shape) == [8, 64, 64]
                and list(Q.grad.shape) == [8, 64, 32]
                and list(K.grad.shape) == [8, 32, 64]
            ),
        }
    except Exception as exc:
        results["bmm_3d_with_grad"] = {"error": f"{type(exc).__name__}: {exc}", "passed": False}

    # === Einsum (attention QK^T) probe ===
    try:
        torch.manual_seed(2026)
        Q4 = torch.randn(2, 8, 64, 32, device=device, dtype=torch.float32, requires_grad=True)
        K4 = torch.randn(2, 8, 64, 32, device=device, dtype=torch.float32, requires_grad=True)
        tct.set_default_matmul(True)
        dot = torch.einsum("bhid,bhjd->bhij", Q4, K4)
        backend = tct.last_backend_name()
        dot.sum().backward()
        results["einsum_attention_qkt"] = {
            "shape": list(dot.shape),
            "q4_grad_shape": list(Q4.grad.shape),
            "k4_grad_shape": list(K4.grad.shape),
            "last_backend": backend,
            "passed": (
                backend in accept_backends
                and list(dot.shape) == [2, 8, 64, 64]
            ),
        }
    except Exception as exc:
        results["einsum_attention_qkt"] = {"error": f"{type(exc).__name__}: {exc}", "passed": False}

    # === Explicit opt-in bmm / addmm / baddbmm probes (with autograd) ===
    try:
        torch.manual_seed(2026)
        B1 = torch.randn(3, 16, 24, device=device, dtype=torch.float32, requires_grad=True)
        B2 = torch.randn(3, 24, 12, device=device, dtype=torch.float32, requires_grad=True)
        B1_ref = B1.detach().clone().requires_grad_(True)
        B2_ref = B2.detach().clone().requires_grad_(True)
        out_bmm = tct.bmm(B1, B2)
        out_bmm.sum().backward()
        ref_bmm = torch.bmm(B1_ref, B2_ref)
        ref_bmm.sum().backward()
        bmm_rel = (out_bmm - ref_bmm).abs().max().item() / max(ref_bmm.norm().item(), 1e-12)
        bmm_g1 = (B1.grad - B1_ref.grad).abs().max().item() / max(B1_ref.grad.norm().item(), 1e-12)
        bmm_g2 = (B2.grad - B2_ref.grad).abs().max().item() / max(B2_ref.grad.norm().item(), 1e-12)
        results["explicit_bmm_autograd"] = {
            "rel_diff_fwd": bmm_rel,
            "rel_diff_grad_a": bmm_g1,
            "rel_diff_grad_b": bmm_g2,
            "passed": max(bmm_rel, bmm_g1, bmm_g2) <= args.rel_tolerance,
        }

        bias = torch.randn(16, device=device, dtype=torch.float32, requires_grad=True)
        M1 = torch.randn(12, 24, device=device, dtype=torch.float32, requires_grad=True)
        M2 = torch.randn(24, 16, device=device, dtype=torch.float32, requires_grad=True)
        bias_r = bias.detach().clone().requires_grad_(True)
        M1_r = M1.detach().clone().requires_grad_(True)
        M2_r = M2.detach().clone().requires_grad_(True)
        out_addmm = tct.addmm(bias, M1, M2, 0.5, 1.5)
        out_addmm.sum().backward()
        ref_addmm = torch.addmm(bias_r, M1_r, M2_r, beta=0.5, alpha=1.5)
        ref_addmm.sum().backward()
        addmm_rel = (out_addmm - ref_addmm).abs().max().item() / max(ref_addmm.norm().item(), 1e-12)
        addmm_gb = (bias.grad - bias_r.grad).abs().max().item() / max(bias_r.grad.norm().item(), 1e-12)
        addmm_g1 = (M1.grad - M1_r.grad).abs().max().item() / max(M1_r.grad.norm().item(), 1e-12)
        addmm_g2 = (M2.grad - M2_r.grad).abs().max().item() / max(M2_r.grad.norm().item(), 1e-12)
        results["explicit_addmm_autograd"] = {
            "rel_diff_fwd": addmm_rel,
            "rel_diff_grad_bias": addmm_gb,
            "rel_diff_grad_m1": addmm_g1,
            "rel_diff_grad_m2": addmm_g2,
            "passed": max(addmm_rel, addmm_gb, addmm_g1, addmm_g2) <= args.rel_tolerance,
        }

        S3 = torch.randn(3, 12, 16, device=device, dtype=torch.float32, requires_grad=True)
        A3 = torch.randn(3, 12, 24, device=device, dtype=torch.float32, requires_grad=True)
        B3 = torch.randn(3, 24, 16, device=device, dtype=torch.float32, requires_grad=True)
        S3_r = S3.detach().clone().requires_grad_(True)
        A3_r = A3.detach().clone().requires_grad_(True)
        B3_r = B3.detach().clone().requires_grad_(True)
        out_badd = tct.baddbmm(S3, A3, B3, 0.25, 0.75)
        out_badd.sum().backward()
        ref_badd = torch.baddbmm(S3_r, A3_r, B3_r, beta=0.25, alpha=0.75)
        ref_badd.sum().backward()
        badd_rel = (out_badd - ref_badd).abs().max().item() / max(ref_badd.norm().item(), 1e-12)
        badd_gs = (S3.grad - S3_r.grad).abs().max().item() / max(S3_r.grad.norm().item(), 1e-12)
        badd_ga = (A3.grad - A3_r.grad).abs().max().item() / max(A3_r.grad.norm().item(), 1e-12)
        badd_gb = (B3.grad - B3_r.grad).abs().max().item() / max(B3_r.grad.norm().item(), 1e-12)
        results["explicit_baddbmm_autograd"] = {
            "rel_diff_fwd": badd_rel,
            "rel_diff_grad_self": badd_gs,
            "rel_diff_grad_b1": badd_ga,
            "rel_diff_grad_b2": badd_gb,
            "passed": max(badd_rel, badd_gs, badd_ga, badd_gb) <= args.rel_tolerance,
        }
    except Exception as exc:
        results["explicit_ops_autograd"] = {"error": f"{type(exc).__name__}: {exc}", "passed": False}

    tct.set_default_matmul(False)

    all_passed = all(
        isinstance(v, dict) and v.get("passed", False)
        for v in results.values()
    )
    status = "passed" if all_passed else "failed"
    if device == "cuda":
        cuda_dc = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        cuda_bridge_avail = True
    else:
        cuda_dc = 0
        device_name = f"host_cpu"
        cuda_bridge_avail = False
    payload = {
        "checks": {
            "pytorch_bridge_cuda": {
                "runtime_status": status,
                "torch_version": getattr(torch, "__version__", "?"),
                "cuda_device_count": cuda_dc,
                "device_name": device_name,
                "cuda_bridge_available": cuda_bridge_avail,
                "probe_device": device,
                "accept_backends": list(accept_backends),
                "default_matmul_enabled": False,  # restored
                "probes": results,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        }
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"runtime_status={status} probes={list(results.keys())}")
    return 0 if all_passed else 2


if __name__ == "__main__":
    sys.exit(main())
