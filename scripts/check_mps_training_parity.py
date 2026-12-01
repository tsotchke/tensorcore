#!/usr/bin/env python3
"""Strict native-MPS vs PyTorch-MPS training parity evidence producer.

The experiment is deliberately small but whole-block: RMSNorm, causal QKVO
attention, RMSNorm, a two-linear FFN, and residuals. All matrices are
trainable. TensorCore owns GEMM/attention via ctypes; CPU/fallback dispatch is
refused, and native/Torch parameter trajectories are independent.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np

SEED, S, D, F, STEPS = 1729, 6, 64, 128, 3
EPS, LR, ATOL, RTOL = 1e-5, 0.03, 1e-4, 0.05


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def refused(msg, output=None):
    record = {
        "schema": "tensorcore.mps_training_parity.v2",
        "status": "refused",
        "reason": msg,
    }
    text = json.dumps(record, sort_keys=True) + "\n"
    print(text, end="", file=sys.stderr)
    if output:
        output.write_text(text, encoding="utf-8")
    return 2


def rms(a):
    return float(np.sqrt(np.mean(a * a)))


def check(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    d = np.abs(a - b)
    scale = max(rms(b), 1e-5)
    rel = rms(d) / scale
    return {
        "rms": rms(d),
        "relative_rms": rel,
        "max_abs": float(d.max()),
        "atol": ATOL,
        "rtol": RTOL,
        "passed": bool(rel <= RTOL or rms(d) <= ATOL),
    }


def norm(x):
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + EPS)
    return x * inv, inv


def norm_bwd(x, g, inv):
    return g * inv - x * (inv**3) * np.mean(g * x, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    try:
        import torch
    except Exception as e:
        return refused(f"PyTorch unavailable: {e}", args.output)
    if not (hasattr(torch, "mps") and torch.backends.mps.is_available()):
        return refused("PyTorch MPS unavailable", args.output)
    try:
        import tensorcore as tc

        ctx = tc.init()
    except Exception as e:
        return refused(f"TensorCore unavailable: {e}", args.output)
    owned = []
    try:
        rng = np.random.default_rng(SEED)
        x0 = rng.normal(0, 0.12, (S, D)).astype(np.float16)
        target = rng.normal(0, 0.12, (S, D)).astype(np.float16)
        names = ("q", "k", "v", "o", "w1", "w2")
        shape = {
            "q": (D, D),
            "k": (D, D),
            "v": (D, D),
            "o": (D, D),
            "w1": (D, F),
            "w2": (F, D),
        }
        native = {n: rng.normal(0, 0.06, shape[n]).astype(np.float16) for n in names}
        tw = {
            n: torch.tensor(v, device="mps", dtype=torch.float16, requires_grad=True)
            for n, v in native.items()
        }
        backend_ops = []
        library_path = Path(getattr(tc._lib, "_name", "")).resolve()
        library_sha256 = hashlib.sha256(library_path.read_bytes()).hexdigest()
        runtime_version = tc.version()

        def alloc(a):
            b = tc.buffer_alloc(ctx, int(np.ascontiguousarray(a).nbytes))
            tc.buffer_write(b, np.ascontiguousarray(a))
            owned.append(b)
            return b

        def op(label):
            b = tc.last_backend_name()
            backend_ops.append({"op": label, "backend": b})
            if b not in ("mps", "simdgroup_matrix"):
                raise RuntimeError(f"{label} dispatched as {b!r}, expected native MPS")

        def gemm(a, b, m, n, k, label, ta=False, tb=False):
            out = np.zeros((m, n), np.float16)
            bo = alloc(out)
            tc.gemm(
                ctx,
                alloc(np.asarray(a, dtype=np.float16)),
                alloc(np.asarray(b, dtype=np.float16)),
                bo,
                m,
                n,
                k,
                dtype="f16",
                accum="f32",
                transpose_a=ta,
                transpose_b=tb,
            )
            op(label)
            tc.buffer_read(bo, out)
            return out

        # D=64 is the native simdgroup-matrix-supported attention head dimension.
        gemm(np.eye(D, dtype=np.float16), np.eye(D, dtype=np.float16), D, D, D, "probe")
        x = x0.astype(np.float32)

        def native_step(w):
            xn, ix = norm(x)
            q = gemm(xn, w["q"], S, D, D, "q")
            k = gemm(xn, w["k"], S, D, D, "k")
            v = gemm(xn, w["v"], S, D, D, "v")
            q4, k4, v4 = (
                q.reshape(1, 1, S, D),
                k.reshape(1, 1, S, D),
                v.reshape(1, 1, S, D),
            )
            qb, kb, vb = (
                alloc(q4.astype(np.float16)),
                alloc(k4.astype(np.float16)),
                alloc(v4.astype(np.float16)),
            )
            ob = alloc(np.zeros_like(q4, dtype=np.float16))
            lb = alloc(np.zeros(S, np.float32))
            tc.attention_forward(
                ctx,
                qb,
                kb,
                vb,
                ob,
                1,
                1,
                S,
                S,
                D,
                lb,
                dtype="f16",
                accum="f32",
                causal=True,
                return_lse=True,
            )
            op("attention_forward")
            a = np.empty((S, D), np.float16)
            tc.buffer_read(ob, a.reshape(1, 1, S, D))
            a = a.astype(np.float32)
            proj = gemm(a, w["o"], S, D, D, "o")
            h = x + proj
            hn, ih = norm(h)
            ff_pre = gemm(hn, w["w1"], S, F, D, "w1")
            ff = np.maximum(ff_pre, 0.0)
            y = h + gemm(ff, w["w2"], S, D, F, "w2")
            loss = float(np.mean((y - target.astype(np.float32)) ** 2))
            dy = (2.0 / (S * D)) * (y - target)
            dW2 = gemm(ff, dy, F, D, S, "dw2", ta=True)
            dff = gemm(dy, w["w2"], S, F, D, "dff", tb=True)
            dff_pre = dff * (ff_pre > 0)
            dW1 = gemm(hn, dff_pre, D, F, S, "dw1", ta=True)
            dh = dy + norm_bwd(h, gemm(dff_pre, w["w1"], S, D, F, "dh", tb=True), ih)
            dWo = gemm(a, dh, D, D, S, "dwo", ta=True)
            da = gemm(dh, w["o"], S, D, D, "da", tb=True)
            dob = alloc(da.astype(np.float16).reshape(1, 1, S, D))
            dqb, dkb, dvb = [
                alloc(np.zeros_like(q4, dtype=np.float16)) for _ in range(3)
            ]
            tc.attention_backward(
                ctx,
                qb,
                kb,
                vb,
                ob,
                dob,
                lb,
                dqb,
                dkb,
                dvb,
                1,
                1,
                S,
                S,
                D,
                dtype="f16",
                accum="f32",
                causal=True,
            )
            op("attention_backward")
            dq, dk, dv = [np.empty((S, D), np.float16) for _ in range(3)]
            for b, z in zip((dqb, dkb, dvb), (dq, dk, dv)):
                tc.buffer_read(b, z.reshape(1, 1, S, D))
            grads = {
                "q": gemm(xn, dq, D, D, S, "dq", ta=True),
                "k": gemm(xn, dk, D, D, S, "dk", ta=True),
                "v": gemm(xn, dv, D, D, S, "dv", ta=True),
                "o": dWo,
                "w1": dW1,
                "w2": dW2,
            }
            return loss, grads

        def torch_step():
            for p in tw.values():
                p.grad = None
            xx = torch.tensor(x0, device="mps", dtype=torch.float16)
            xn = torch.nn.functional.rms_norm(xx, (D,), eps=EPS)
            q, k, v = [(xn @ tw[n]).reshape(1, 1, S, D) for n in ("q", "k", "v")]
            scores = (q @ k.transpose(-1, -2)) / np.sqrt(D)
            mask = torch.triu(torch.ones((S, S), device="mps", dtype=torch.bool), 1)
            p = torch.softmax(scores.masked_fill(mask, float("-inf")), -1)
            a = (p @ v).reshape(S, D)
            h = xx + a @ tw["o"]
            hn = torch.nn.functional.rms_norm(h, (D,), eps=EPS)
            y = h + torch.relu(hn @ tw["w1"]) @ tw["w2"]
            loss = (
                (y - torch.tensor(target, device="mps", dtype=torch.float16)) ** 2
            ).mean()
            loss.backward()
            return float(loss.detach().cpu()), {
                n: p.grad.detach().float().cpu().numpy() for n, p in tw.items()
            }

        records = []
        for step in range(STEPS):
            tl, tg = torch_step()
            nl, ng = native_step(native)
            comparisons = {n: check(ng[n], tg[n]) for n in names}
            loss_check = check(np.array([nl]), np.array([tl]))
            if not loss_check["passed"] or not all(
                np.isfinite(c["relative_rms"])
                and c["passed"]
                and rms(ng[n]) > 0
                and rms(tg[n]) > 0
                for n, c in comparisons.items()
            ):
                raise RuntimeError(
                    f"gradient/loss mismatch step {step}: loss={loss_check}, gradients={comparisons}"
                )
            for n in names:
                native[n] = (
                    native[n].astype(np.float32) - LR * ng[n].astype(np.float32)
                ).astype(np.float16)
            with torch.no_grad():
                for n in names:
                    tw[n].sub_(LR * tw[n].grad)
            trajectory = {
                n: check(native[n], tw[n].detach().float().cpu().numpy()) for n in names
            }
            if not all(v["passed"] for v in trajectory.values()):
                raise RuntimeError(f"trajectory mismatch step {step}: {trajectory}")
            records.append(
                {
                    "step": step,
                    "loss_tensorcore": nl,
                    "loss_torch_mps": tl,
                    "loss_check": loss_check,
                    "gradients": comparisons,
                    "trajectory": trajectory,
                    "parameter_hashes": {n: sha(native[n]) for n in names},
                }
            )
        result = {
            "schema": "tensorcore.mps_training_parity.v2",
            "status": "passed",
            "backend": "mps",
            "torch_device": "mps",
            "torch_version": torch.__version__,
            "tensorcore_version": runtime_version,
            "tensorcore_library": str(library_path),
            "tensorcore_library_sha256": library_sha256,
            "seed": SEED,
            "shape": {"seq": S, "model_dim": D, "ffn_dim": F, "head_dim": D},
            "steps": records,
            "backend_ops": backend_ops,
            "tolerances": {"atol": ATOL, "rtol": RTOL},
            "platform": platform.platform(),
        }
        text = json.dumps(result, indent=2, sort_keys=True) + "\n"
        print(text, end="")
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        return 0
    except Exception as e:
        return refused(str(e), args.output)
    finally:
        for b in owned:
            try:
                tc.buffer_free(ctx, b)
            except Exception:
                pass
        try:
            tc.shutdown(ctx)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
