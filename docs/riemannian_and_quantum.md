# Riemannian Geometry, Lie Groups & Quantum Primitives

Alongside dense and quantized tensor algebra, `tensorcore` provides a self-contained C11 library of **Riemannian manifolds, Lie groups, geometric optimizers, and quantum-information primitives**, compiled and tested identically across macOS (Metal/CPU), Linux (CUDA/CPU), Windows 11, Rust (`tensorcore-rs`), SwiftPM, and WebAssembly.

## Header Overview

| Header | Domain | Core Primitives |
|---|---|---|
| `include/tensorcore/poincare.h` | Hyperbolic geometry (Poincaré ball $\mathbb{B}^n_c$) | Möbius addition, conformal factor $\lambda_x^c$, hyperbolic distance, $\exp_x$, $\log_x$, parallel transport, Poincaré↔Lorentz chart conversion |
| `include/tensorcore/lorentz.h` | Hyperbolic geometry (Lorentz sheet $\mathbb{H}^n_c$) | Minkowski inner product, Lorentz distance, $\exp_x$, $\log_x$, parallel transport, centroid, sheet projection |
| `include/tensorcore/sphere.h` | Constant positive curvature ($S^{n-1}$) | Geodesic distance, $\exp_x$, $\log_x$, SLERP, parallel transport, tangent projection |
| `include/tensorcore/torus.h` | Flat periodic manifold ($T^n$) | Wrapped geodesic distance, $\exp_x$, $\log_x$, periodic interpolation |
| `include/tensorcore/product_manifold.h` | Product spaces ($\mathbb{H}^{d_H} \times S^{d_S} \times \mathbb{E}^{d_E}$) | Multi-component distance, $\exp$, $\log$, parallel transport across mixed-curvature embeddings |
| `include/tensorcore/lie_groups.h` | Rotation & spin groups ($SO(3)$, $SU(2)$) | Rodrigues $\exp/\log$, quaternion composition, $SU(2) \to SO(3)$ double cover |
| `include/tensorcore/metric.h` | General Riemannian metrics $g_{ij}$ | Metric inversion, Christoffel symbols $\Gamma^k_{ij}$, inner products, norms |
| `include/tensorcore/geodesic.h` | Geodesic integration | RK4 geodesic solver, shooting & parallel transport along curves |
| `include/tensorcore/holonomic.h` | Geometric phase & holonomy | Discrete Berry/holonomic phase accumulation along closed loops |
| `include/tensorcore/riemannian_adam.h` | Manifold-aware optimizers | Fused Riemannian Adam for **Euclidean**, **Poincaré**, **Lorentz** (CUDA + CPU), **Sphere**, and **Stiefel** ($V_k(\mathbb{R}^n)$) manifolds + off-manifold clamp telemetry |
| `include/tensorcore/quantum_gates.h` | Statevector quantum simulation | Single- and two-qubit gates ($H, X, Y, Z, R_x, R_y, R_z, \text{CNOT}, \text{CZ}$), measurement probabilities, Born rule |
| `include/tensorcore/density_matrix.h` | Mixed quantum states ($\rho$) | Density-matrix evolution, partial trace, purity $\mathrm{Tr}(\rho^2)$, von Neumann entropy, fidelity |
| `include/tensorcore/quantum_attention.h` | Quantum-inspired attention | Fidelity & interference attention kernels |
| `include/tensorcore/phase_attention.h` | Complex phase attention | Phase-coherent attention combination |

## Hardened Stiefel Polar Retraction (`v0.2.0`)

`tc_riemannian_adam_step_stiefel` (`lib/ops/riemannian_adam_cpu.cpp`) maintains orthonormal columns $X^T X = I_k$ via polar retraction:

1. **Input validation:** Atomically rejects zero, non-finite, or rank-deficient inputs with `TC_ERR_INVALID_ARG` without mutating caller state.
2. **Frobenius scaling + Newton-Schulz iteration:** Scales by $\|Y\|_F$ and runs up to 16 convergence-checked iterations ($Y_{t+1} = \frac{1}{2} Y_t (3I - Y_t^T Y_t)$) until $\|Y^T Y - I\|_F \le 10^{-6}$.
3. **Twice-reorthogonalized Modified Gram-Schmidt fallback:** For ill-conditioned iterates where Newton-Schulz does not converge within budget, falls back to two-pass MGS to guarantee machine-precision orthonormality.

## CUDA Lorentz Riemannian Adam (`v0.2.0`)

`lib/cuda/riemannian_adam.cu` implements fused CUDA kernels for Euclidean, Poincaré, Sphere, and Lorentz Riemannian Adam. In `v0.2.0`, `riemannian_adam_lorentz_kernel` fixes multi-warp synchronization for head dimensions $D > 32$ (caching `v_old = vr[0]` before `__syncthreads()`), with a maximum elementwise absolute difference of `0.000e+00` against the CPU reference on physical NVIDIA A100, RTX 3090, H100, and RTX PRO 6000 GPUs.

## Example (C)

```c
#include "tensorcore/lorentz.h"
#include "tensorcore/riemannian_adam.h"

// Project a point onto the Lorentz hyperboloid H^n and take a Riemannian Adam step
tc_riemannian_adam_config cfg = {
    .lr = 1e-3f, .beta1 = 0.9f, .beta2 = 0.999f, .eps = 1e-8f,
    .weight_decay = 0.0f, .curvature = 1.0f, .step = 1
};
tc_status_t st = tc_riemannian_adam_step_lorentz(
    params, grads, m_buf, v_buf, /*n_points=*/16, /*dim=*/64, &cfg);
```

## Verification Coverage

All geometric and quantum subsystems run on each backend build (macOS Metal, Linux CUDA, Linux CPU, Windows 11, ASan+UBSan) through the following tests:
- `test_poincare`, `test_sphere`, `test_product_manifold`
- `test_quantum_gates`, `test_phase_attention`
- `test_riemannian_adam`, `test_riemannian_offmanifold`, `test_riemannian_adam_parity`, `test_lorentz_stiefel_riemannian_diloco`
- Rust integration tests in `bindings/rust/tensorcore-rs/tests/substrate_smoke.rs`, 15 of 15 passing.
