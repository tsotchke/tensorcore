/*
 * tensorcore — RiemannianAdam (CPU reference, fp32).
 *
 * Fused per-row updates for the Poincaré ball, unit sphere, and Euclidean
 * components. OpenMP outer parallelism over N parameter rows; each row's
 * inner loop is a small D-dim pointwise pass + a Möbius / sphere closed
 * form for the retraction + transport.
 *
 * The C reference matches Bécigneul & Ganea 2018 ("Riemannian Adaptive
 * Optimization Methods") and the implementation in GeoRefine's
 * `geometric_lm.py` (which is the diff-test target). Numerical safety
 * matches the Poincaré primitives: norm floor 1e-15, atanh clip 1e-7,
 * ball margin 1e-5 (boundary projection enforced after the retraction).
 */

#include "tensorcore/riemannian_adam.h"
#include "tensorcore/tensorcore.h"
#include "../core/internal.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(TC_ENABLE_CUDA)
/* Fused manifold kernels in lib/cuda/riemannian_adam.cu. Hidden visibility;
 * called from the public entry points below when CUDA is active and the
 * buffers are CUDA-managed. Return: 0 done, 1 unsupported, -1 failed. */
extern "C" int tc_cuda_is_active(void);
extern "C" int tc_cuda_riemannian_adam_step_poincare(
        void* params, const void* grads, void* m, void* v,
        int N, int D, float c, float lr, float beta1, float beta2,
        float eps, float weight_decay, float bc1, float bc2);
extern "C" int tc_cuda_riemannian_adam_step_sphere(
        void* params, const void* grads, void* m, void* v,
        int N, int D, float lr, float beta1, float beta2,
        float eps, float weight_decay, float bc1, float bc2);
extern "C" int tc_cuda_riemannian_adam_step_euclidean(
        void* params, const void* grads, void* m, void* v,
        int N, int D, float lr, float beta1, float beta2,
        float eps, float weight_decay, float bc1, float bc2);
extern "C" int tc_cuda_riemannian_adam_step_lorentz(
        void* params, const void* grads, void* m, void* v,
        int N, int D, float c, float lr, float beta1, float beta2,
        float eps, float weight_decay, float max_step_norm,
        float bc1, float bc2);
extern "C" int tc_cuda_ptr_is_device_only(const void* p);
extern "C" int tc_cuda_ptr_is_device_addressable(const void* p);
#endif

/* Off-manifold clamp counters. See the contract in riemannian_adam.h: the
 * clamp keeps the arithmetic finite but annihilates the row's gradient, so
 * the condition has to be observable rather than merely survivable.
 *
 * relaxed ordering is deliberate — these are diagnostic tallies, not
 * synchronisation. The OpenMP loop below increments them from every thread
 * and the only guarantee needed is that no count is lost. */
static std::atomic<unsigned long long> g_offmanifold_entry{0};
static std::atomic<unsigned long long> g_offmanifold_retract{0};

/* Called by lib/cuda/riemannian_adam.cu after it drains its device-side
 * counters, so CPU and CUDA report through one surface. */
extern "C" void tc_riemannian_offmanifold_add(unsigned long long entry,
                                              unsigned long long retract) {
    if (entry)   g_offmanifold_entry.fetch_add(entry, std::memory_order_relaxed);
    if (retract) g_offmanifold_retract.fetch_add(retract, std::memory_order_relaxed);
}

extern "C" unsigned long long tc_riemannian_offmanifold_count(void) {
    return g_offmanifold_entry.load(std::memory_order_relaxed)
         + g_offmanifold_retract.load(std::memory_order_relaxed);
}

extern "C" void tc_riemannian_offmanifold_counts(unsigned long long* entry,
                                                 unsigned long long* retract) {
    if (entry)   *entry   = g_offmanifold_entry.load(std::memory_order_relaxed);
    if (retract) *retract = g_offmanifold_retract.load(std::memory_order_relaxed);
}

extern "C" void tc_riemannian_offmanifold_reset(void) {
    g_offmanifold_entry.store(0, std::memory_order_relaxed);
    g_offmanifold_retract.store(0, std::memory_order_relaxed);
}

namespace {
constexpr float kEpsNorm  = 1e-15f;
constexpr float kEpsAtanh = 1e-7f;
constexpr float kMargin   = 1e-5f;

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float sq_norm(const float* x, int D) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += x[d] * x[d];
    return s;
}

inline float safe_norm(const float* x, int D) {
    const float ns = sq_norm(x, D);
    return ns > kEpsNorm * kEpsNorm ? std::sqrt(ns) : kEpsNorm;
}

inline void mobius_add_row(const float* x, const float* y, float* out,
                            int D, float c) {
    float x2 = 0.0f, y2 = 0.0f, xy = 0.0f;
    for (int d = 0; d < D; ++d) {
        x2 += x[d] * x[d]; y2 += y[d] * y[d]; xy += x[d] * y[d];
    }
    const float a = 1.0f + 2.0f * c * xy + c * y2;
    const float b = 1.0f - c * x2;
    float denom = 1.0f + 2.0f * c * xy + c * c * x2 * y2;
    if (denom < kEpsNorm) denom = kEpsNorm;
    const float inv = 1.0f / denom;
    for (int d = 0; d < D; ++d) out[d] = (a * x[d] + b * y[d]) * inv;
}

inline void project_ball_row(float* x, int D, float sqrt_c) {
    if (sqrt_c == 0.0f) return;
    const float n = safe_norm(x, D);
    const float max_n = (1.0f - kMargin) / sqrt_c;
    if (n > max_n) {
        const float s = max_n / n;
        for (int d = 0; d < D; ++d) x[d] *= s;
    }
}

tc_status_t validate_quad(tc_context* ctx, tc_buffer* params,
                          const tc_buffer* grads, tc_buffer* m, tc_buffer* v,
                          int N, int D) {
    if (!ctx || !params || !grads || !m || !v || N <= 0 || D <= 0)
        return TC_ERR_INVALID_ARG;
    const size_t bytes = (size_t)N * D * sizeof(float);
    tc_status_t s;
    if ((s = tc_buffer_validate(ctx, params, bytes)) != TC_OK) return s;
    if ((s = tc_buffer_validate(ctx, grads,  bytes)) != TC_OK) return s;
    if ((s = tc_buffer_validate(ctx, m,      bytes)) != TC_OK) return s;
    if ((s = tc_buffer_validate(ctx, v,      bytes)) != TC_OK) return s;
    return TC_OK;
}
}  // namespace

extern "C" tc_status_t tc_riemannian_adam_step_poincare_reference(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D, float c,
        float lr, float beta1, float beta2,
        float eps, float weight_decay,
        float bias_correction1, float bias_correction2) {
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;
    void *Pp = nullptr, *Gp = nullptr, *Mp = nullptr, *Vp = nullptr;
    tc_buffer_map(params, &Pp); tc_buffer_map((tc_buffer*)grads, &Gp);
    tc_buffer_map(m, &Mp);      tc_buffer_map(v, &Vp);
    float* P = (float*)Pp; const float* G = (const float*)Gp;
    float* M = (float*)Mp; float* V = (float*)Vp;
    const float sqrt_c = std::sqrt(c);
    std::vector<float> dynamic_scratch;
    if (D > 64) {
        try {
            dynamic_scratch.resize((size_t)N * D * 3);
        } catch (...) {
            return TC_ERR_ALLOC;
        }
    }

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if (N > 1)
#endif
    for (int n = 0; n < N; ++n) {
        float* x = P + (size_t)n * D;
        const float* g = G + (size_t)n * D;
        float* mr = M + (size_t)n * D;
        float* vr = V + (size_t)n * D;

        /* Conformal factor at x. */
        const float x2 = sq_norm(x, D);
        float lam_denom = 1.0f - c * x2;
        if (lam_denom < kEpsNorm) {
            /* x was already off the ball when this step began. Counting it is
             * the whole point: the clamp below makes 1/λ_x² ≈ 2.5e-31, so
             * this row learns nothing and says nothing. */
            g_offmanifold_entry.fetch_add(1, std::memory_order_relaxed);
            lam_denom = kEpsNorm;
        }
        const float lam_x = 2.0f / lam_denom;
        /* Tangent-space projection of Euclidean gradient: g_t = g / λ_x². */
        const float inv_lam_sq = 1.0f / (lam_x * lam_x);

        /* Per-component Adam moments + step direction. Use small stack
         * scratch for typical transformer head dimensions and one bounded
         * heap allocation for the full operation when D is larger. */
        float step_stack[64];
        const bool use_stack = D <= 64;
        float* row_scratch = use_stack ? nullptr
                                       : dynamic_scratch.data() + (size_t)n * D * 3;
        float* step = use_stack ? step_stack : row_scratch;

        for (int d = 0; d < D; ++d) {
            const float g_t = g[d] * inv_lam_sq;
            const float new_m = beta1 * mr[d] + (1.0f - beta1) * g_t;
            const float new_v = beta2 * vr[d] + (1.0f - beta2) * g_t * g_t;
            mr[d] = new_m;
            vr[d] = new_v;
            const float m_hat = new_m / bias_correction1;
            const float v_hat = new_v / bias_correction2;
            float update = m_hat / (std::sqrt(v_hat) + eps);
            /* AdamW-style decoupled decay (acts on params in tangent
             * frame; matches geometric_lm.py). */
            update += weight_decay * x[d];
            step[d] = -lr * update;
        }

        /* Retract: x_new = x ⊕_c (tanh(√c·λ_x·‖step‖/2)·step/(√c·‖step‖)). */
        const float nv = safe_norm(step, D);
        const float sc_n = sqrt_c * nv;
        const float second = (sc_n > kEpsNorm)
            ? (std::tanh(sc_n * lam_x * 0.5f) / sc_n)
            : (lam_x * 0.5f);
        float scaled_stack[64];
        float* scaled = use_stack ? scaled_stack : row_scratch + D;
        for (int d = 0; d < D; ++d) scaled[d] = second * step[d];

        float x_new_stack[64];
        float* x_new = use_stack ? x_new_stack : row_scratch + 2 * D;
        mobius_add_row(x, scaled, x_new, D, c);
        project_ball_row(x_new, D, sqrt_c);

        /* Parallel transport m: PT^c_{x→x_new}(m) = (λ_x/λ_{x_new})·m. */
        const float xn2 = sq_norm(x_new, D);
        float lam_new_denom = 1.0f - c * xn2;
        if (lam_new_denom < kEpsNorm) {
            /* The retraction landed off the ball even after
             * project_ball_row -- the step was too large for the local
             * geometry. The transport ratio below goes to ~0, so the moment
             * is wiped rather than transported. */
            g_offmanifold_retract.fetch_add(1, std::memory_order_relaxed);
            lam_new_denom = kEpsNorm;
        }
        const float lam_new = 2.0f / lam_new_denom;
        const float ratio = lam_x / lam_new;
        for (int d = 0; d < D; ++d) mr[d] *= ratio;

        /* Commit the new point. */
        for (int d = 0; d < D; ++d) x[d] = x_new[d];
    }
    return TC_OK;
}

extern "C" tc_status_t tc_riemannian_adam_step_sphere_reference(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D,
        float lr, float beta1, float beta2,
        float eps, float weight_decay,
        float bias_correction1, float bias_correction2) {
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;
    void *Pp = nullptr, *Gp = nullptr, *Mp = nullptr, *Vp = nullptr;
    tc_buffer_map(params, &Pp); tc_buffer_map((tc_buffer*)grads, &Gp);
    tc_buffer_map(m, &Mp);      tc_buffer_map(v, &Vp);
    float* P = (float*)Pp; const float* G = (const float*)Gp;
    float* M = (float*)Mp; float* V = (float*)Vp;
    std::vector<float> dynamic_scratch;
    if (D > 64) {
        try {
            dynamic_scratch.resize((size_t)N * D * 2);
        } catch (...) {
            return TC_ERR_ALLOC;
        }
    }

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if (N > 1)
#endif
    for (int n = 0; n < N; ++n) {
        float* x = P + (size_t)n * D;
        const float* g = G + (size_t)n * D;
        float* mr = M + (size_t)n * D;
        float* vr = V + (size_t)n * D;

        /* Tangent projection: g_t = g − ⟨g, x⟩·x. */
        float gx = 0.0f;
        for (int d = 0; d < D; ++d) gx += g[d] * x[d];

        float step_stack[64];
        const bool use_stack = D <= 64;
        float* row_scratch = use_stack ? nullptr
                                       : dynamic_scratch.data() + (size_t)n * D * 2;
        float* step = use_stack ? step_stack : row_scratch;

        for (int d = 0; d < D; ++d) {
            const float g_t = g[d] - gx * x[d];
            const float new_m = beta1 * mr[d] + (1.0f - beta1) * g_t;
            const float new_v = beta2 * vr[d] + (1.0f - beta2) * g_t * g_t;
            mr[d] = new_m;
            vr[d] = new_v;
            const float m_hat = new_m / bias_correction1;
            const float v_hat = new_v / bias_correction2;
            float update = m_hat / (std::sqrt(v_hat) + eps);
            update += weight_decay * x[d];
            step[d] = -lr * update;
        }
        /* Re-project step onto T_x (decoupled decay introduces a normal
         * component; subtract it). */
        float step_x = 0.0f;
        for (int d = 0; d < D; ++d) step_x += step[d] * x[d];
        for (int d = 0; d < D; ++d) step[d] -= step_x * x[d];

        /* Sphere exp: x_new = cos(‖step‖)·x + sin(‖step‖)·step/‖step‖. */
        const float n_s = safe_norm(step, D);
        const float c_v = std::cos(n_s);
        const float s_v = std::sin(n_s);
        float x_new_stack[64];
        float* x_new = use_stack ? x_new_stack : row_scratch + D;
        for (int d = 0; d < D; ++d) x_new[d] = c_v * x[d] + s_v * step[d] / n_s;

        /* Re-normalize x_new to the sphere (floating-point drift safety). */
        const float nx = safe_norm(x_new, D);
        for (int d = 0; d < D; ++d) x_new[d] /= nx;

        /* PT_{x→x_new}(m): m − ⟨m, x_new⟩/(1 + ⟨x, x_new⟩)·(x + x_new). */
        float m_xn = 0.0f, x_xn = 0.0f;
        for (int d = 0; d < D; ++d) {
            m_xn += mr[d] * x_new[d];
            x_xn += x[d] * x_new[d];
        }
        x_xn = clampf(x_xn, -1.0f + kEpsAtanh, 1.0f - kEpsAtanh);
        const float coef = m_xn / (1.0f + x_xn);
        for (int d = 0; d < D; ++d) mr[d] -= coef * (x[d] + x_new[d]);

        /* Commit new point. */
        for (int d = 0; d < D; ++d) x[d] = x_new[d];
    }
    return TC_OK;
}

extern "C" tc_status_t tc_riemannian_adam_step_euclidean_reference(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D,
        float lr, float beta1, float beta2,
        float eps, float weight_decay,
        float bias_correction1, float bias_correction2) {
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;
    void *Pp = nullptr, *Gp = nullptr, *Mp = nullptr, *Vp = nullptr;
    tc_buffer_map(params, &Pp); tc_buffer_map((tc_buffer*)grads, &Gp);
    tc_buffer_map(m, &Mp);      tc_buffer_map(v, &Vp);
    float* P = (float*)Pp; const float* G = (const float*)Gp;
    float* M = (float*)Mp; float* V = (float*)Vp;
    const int total = N * D;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if (total > 1024)
#endif
    for (int i = 0; i < total; ++i) {
        const float g = G[i];
        const float new_m = beta1 * M[i] + (1.0f - beta1) * g;
        const float new_v = beta2 * V[i] + (1.0f - beta2) * g * g;
        M[i] = new_m; V[i] = new_v;
        const float m_hat = new_m / bias_correction1;
        const float v_hat = new_v / bias_correction2;
        const float update = m_hat / (std::sqrt(v_hat) + eps);
        P[i] = (P[i] - lr * weight_decay * P[i]) - lr * update;
    }
    return TC_OK;
}

/* ----------------------------------------------------------------------- *
 * Public entry points: CUDA when the buffers are managed, otherwise the
 * reference above.
 *
 * The CUDA kernels take raw pointers, and a tc_buffer on a CUDA build is
 * cudaMallocManaged memory (lib/cuda/buffer.cpp), so tc_buffer_map hands
 * back a pointer the device can dereference directly — no staging copy, and
 * the same pointer the CPU reference would have used. Validation happens
 * once, here, so both paths reject the same bad arguments.
 * ----------------------------------------------------------------------- */

#if defined(TC_ENABLE_CUDA)
namespace {
/* Map all four buffers and report whether the CUDA path should be tried. */
bool cuda_ready(tc_buffer* params, const tc_buffer* grads,
                tc_buffer* m, tc_buffer* v,
                void** pp, void** gp, void** mp, void** vp) {
    tc_buffer_map(params, pp);
    tc_buffer_map((tc_buffer*)grads, gp);
    tc_buffer_map(m, mp);
    tc_buffer_map(v, vp);
    /* Decide on where the memory lives, NOT on tc_cuda_is_active().
     *
     * That flag folds together two unrelated things: whether a CUDA device
     * initialised, and whether the *GEMM* policy is enabled (it returns 0 for
     * TC_CUDA_GEMM=0 / TC_DISABLE_CUDA_GEMM=1). A user disabling TF32 matmuls
     * has said nothing about manifold optimizer steps, and letting that flag
     * gate them is how device pointers ended up in front of an OpenMP host
     * loop. Device-addressable memory can only be served by the kernels; host
     * memory can only be served by the reference. The pointer answers it. */
    return tc_cuda_ptr_is_device_addressable(*pp) &&
           tc_cuda_ptr_is_device_addressable(*gp) &&
           tc_cuda_ptr_is_device_addressable(*mp) &&
           tc_cuda_ptr_is_device_addressable(*vp);
}
/* The CPU reference dereferences these pointers from the host. If any of them
 * is device-only memory — which happens whenever a caller wraps a framework
 * tensor with tc_buffer_from_ptr — running the reference is a segfault, not a
 * fallback. Refuse instead.
 *
 * This is a hard safety property, independent of *why* the CUDA branch was
 * skipped: an uninitialised runtime, a disabled GEMM policy, or a row too wide
 * for the kernel all arrive here the same way. */
bool any_device_only(const void* a, const void* b,
                     const void* c, const void* d) {
    return tc_cuda_ptr_is_device_only(a) || tc_cuda_ptr_is_device_only(b) ||
           tc_cuda_ptr_is_device_only(c) || tc_cuda_ptr_is_device_only(d);
}
}  // namespace
#endif

extern "C" tc_status_t tc_riemannian_adam_step_poincare(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D, float c,
        float lr, float beta1, float beta2,
        float eps, float weight_decay,
        float bias_correction1, float bias_correction2) {
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;
#if defined(TC_ENABLE_CUDA)
    void *pp = nullptr, *gp = nullptr, *mp = nullptr, *vp = nullptr;
    if (cuda_ready(params, grads, m, v, &pp, &gp, &mp, &vp)) {
        const int rc = tc_cuda_riemannian_adam_step_poincare(
            pp, gp, mp, vp, N, D, c, lr, beta1, beta2, eps, weight_decay,
            bias_correction1, bias_correction2);
        if (rc == 0) {
            return tc_record_dispatch("tc_riemannian_adam_step_poincare",
                                      TC_BACKEND_CUDA, TC_OK);
        }
        if (rc < 0) return TC_ERR_INTERNAL;
    }
#endif
#if defined(TC_ENABLE_CUDA)
    if (pp && any_device_only(pp, gp, mp, vp)) {
        /* Device memory, and no CUDA path took it: the host reference would
         * dereference GPU addresses. NO_DEVICE is the honest report — a CUDA
         * device is required to service this call and none was usable. */
        return TC_ERR_NO_DEVICE;
    }
#endif
    s = tc_riemannian_adam_step_poincare_reference(
        ctx, params, grads, m, v, N, D, c, lr, beta1, beta2, eps,
        weight_decay, bias_correction1, bias_correction2);
    if (s != TC_OK) return s;
    return tc_record_dispatch("tc_riemannian_adam_step_poincare",
                              TC_BACKEND_PORTABLE_CPU, TC_OK);
}

extern "C" tc_status_t tc_riemannian_adam_step_sphere(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D,
        float lr, float beta1, float beta2,
        float eps, float weight_decay,
        float bias_correction1, float bias_correction2) {
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;
#if defined(TC_ENABLE_CUDA)
    void *pp = nullptr, *gp = nullptr, *mp = nullptr, *vp = nullptr;
    if (cuda_ready(params, grads, m, v, &pp, &gp, &mp, &vp)) {
        const int rc = tc_cuda_riemannian_adam_step_sphere(
            pp, gp, mp, vp, N, D, lr, beta1, beta2, eps, weight_decay,
            bias_correction1, bias_correction2);
        if (rc == 0) {
            return tc_record_dispatch("tc_riemannian_adam_step_sphere",
                                      TC_BACKEND_CUDA, TC_OK);
        }
        if (rc < 0) return TC_ERR_INTERNAL;
    }
#endif
#if defined(TC_ENABLE_CUDA)
    if (pp && any_device_only(pp, gp, mp, vp)) {
        /* Device memory, and no CUDA path took it: the host reference would
         * dereference GPU addresses. NO_DEVICE is the honest report — a CUDA
         * device is required to service this call and none was usable. */
        return TC_ERR_NO_DEVICE;
    }
#endif
    s = tc_riemannian_adam_step_sphere_reference(
        ctx, params, grads, m, v, N, D, lr, beta1, beta2, eps,
        weight_decay, bias_correction1, bias_correction2);
    if (s != TC_OK) return s;
    return tc_record_dispatch("tc_riemannian_adam_step_sphere",
                              TC_BACKEND_PORTABLE_CPU, TC_OK);
}

extern "C" tc_status_t tc_riemannian_adam_step_euclidean(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D,
        float lr, float beta1, float beta2,
        float eps, float weight_decay,
        float bias_correction1, float bias_correction2) {
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;
#if defined(TC_ENABLE_CUDA)
    void *pp = nullptr, *gp = nullptr, *mp = nullptr, *vp = nullptr;
    if (cuda_ready(params, grads, m, v, &pp, &gp, &mp, &vp)) {
        const int rc = tc_cuda_riemannian_adam_step_euclidean(
            pp, gp, mp, vp, N, D, lr, beta1, beta2, eps, weight_decay,
            bias_correction1, bias_correction2);
        if (rc == 0) {
            return tc_record_dispatch("tc_riemannian_adam_step_euclidean",
                                      TC_BACKEND_CUDA, TC_OK);
        }
        if (rc < 0) return TC_ERR_INTERNAL;
    }
#endif
#if defined(TC_ENABLE_CUDA)
    if (pp && any_device_only(pp, gp, mp, vp)) {
        /* Device memory, and no CUDA path took it: the host reference would
         * dereference GPU addresses. NO_DEVICE is the honest report — a CUDA
         * device is required to service this call and none was usable. */
        return TC_ERR_NO_DEVICE;
    }
#endif
    s = tc_riemannian_adam_step_euclidean_reference(
        ctx, params, grads, m, v, N, D, lr, beta1, beta2, eps,
        weight_decay, bias_correction1, bias_correction2);
    if (s != TC_OK) return s;
    return tc_record_dispatch("tc_riemannian_adam_step_euclidean",
                              TC_BACKEND_PORTABLE_CPU, TC_OK);
}

extern "C" tc_status_t tc_riemannian_adam_step_lorentz_reference(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D, float c_f,
        float lr_f, float beta1_f, float beta2_f,
        float eps_f, float weight_decay_f, float max_step_norm_f,
        float bc1_f, float bc2_f) {
    if (c_f <= 0.0f || bc1_f <= 0.0f || bc2_f <= 0.0f || eps_f <= 0.0f)
        return TC_ERR_INVALID_ARG;
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;

    void *Pp = nullptr, *Gp = nullptr, *Mp = nullptr, *Vp = nullptr;
    tc_buffer_map(params, &Pp); tc_buffer_map((tc_buffer*)grads, &Gp);
    tc_buffer_map(m, &Mp);      tc_buffer_map(v, &Vp);
    float* P = (float*)Pp; const float* G = (const float*)Gp;
    float* M = (float*)Mp; float* V = (float*)Vp;

    const double c = (double)c_f;
    const double sc = std::sqrt(c);
    const double lr = (double)lr_f;
    const double beta1 = (double)beta1_f;
    const double beta2 = (double)beta2_f;
    const double eps = (double)eps_f;
    const double wd = (double)weight_decay_f;
    const double max_step = (double)max_step_norm_f;
    const double bc1 = (double)bc1_f;
    const double bc2 = (double)bc2_f;

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if (N > 1)
#endif
    for (int n = 0; n < N; ++n) {
        float* x = P + (size_t)n * D;
        const float* g = G + (size_t)n * D;
        float* mr = M + (size_t)n * D;
        float* vr = V + (size_t)n * D;

        double x2 = 0.0, g2 = 0.0, xg = 0.0;
        for (int d = 0; d < D; ++d) {
            const double xv = (double)x[d];
            const double gv = (double)g[d] + wd * xv;
            x2 += xv * xv;
            g2 += gv * gv;
            xg += xv * gv;
        }
        const double x_t = std::sqrt(x2 + 1.0 / c);
        const double u_norm2 = g2 + c * xg * xg;
        const double v_new = beta2 * (double)vr[0] + (1.0 - beta2) * u_norm2;
        vr[0] = (float)v_new;
        const double step_scale = -lr / ((std::sqrt(v_new / bc2) + eps) * bc1);

        double m2 = 0.0, xm = 0.0;
        for (int d = 0; d < D; ++d) {
            const double xv = (double)x[d];
            const double gv = (double)g[d] + wd * xv;
            const double u_i = gv + (c * xg) * xv;
            const double m_i = beta1 * (double)mr[d] + (1.0 - beta1) * u_i;
            mr[d] = (float)m_i;
            m2 += m_i * m_i;
            xm += xv * m_i;
        }
        const double m_t = xm / x_t;
        double m_norm2 = m2 - m_t * m_t;
        if (m_norm2 < 0.0) m_norm2 = 0.0;
        const double m_norm = std::sqrt(m_norm2);

        double eff_scale = step_scale;
        double delta_norm = std::fabs(step_scale) * m_norm;
        if (max_step > 0.0 && delta_norm > max_step && delta_norm > 0.0) {
            eff_scale *= (max_step / delta_norm);
            delta_norm = max_step;
        }

        const double su = c * delta_norm * delta_norm;
        double ch, shc;
        if (su < 1e-4) {
            ch = 1.0 + su * (0.5 + su * (1.0 / 24.0 + su / 720.0));
            shc = 1.0 + su * (1.0 / 6.0 + su * (1.0 / 120.0 + su / 5040.0));
        } else {
            const double th = sc * delta_norm;
            ch = std::cosh(th);
            shc = std::sinh(th) / th;
        }
        const double pt_coef = (c * shc * (eff_scale * m_norm2)) / (1.0 + ch);

        for (int d = 0; d < D; ++d) {
            const double xv = (double)x[d];
            const double m_i = (double)mr[d];
            const double x_new_i = ch * xv + shc * (eff_scale * m_i);
            const double m_pt_i = m_i + pt_coef * (xv + x_new_i);
            x[d] = (float)x_new_i;
            mr[d] = (float)m_pt_i;
        }
    }
    return TC_OK;
}

extern "C" tc_status_t tc_riemannian_adam_step_lorentz(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D, float c,
        float lr, float beta1, float beta2,
        float eps, float weight_decay, float max_step_norm,
        float bias_correction1, float bias_correction2) {
    if (c <= 0.0f || bias_correction1 <= 0.0f || bias_correction2 <= 0.0f || eps <= 0.0f)
        return TC_ERR_INVALID_ARG;
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;
#if defined(TC_ENABLE_CUDA)
    void *pp = nullptr, *gp = nullptr, *mp = nullptr, *vp = nullptr;
    if (cuda_ready(params, grads, m, v, &pp, &gp, &mp, &vp)) {
        const int rc = tc_cuda_riemannian_adam_step_lorentz(
            pp, gp, mp, vp, N, D, c, lr, beta1, beta2, eps, weight_decay,
            max_step_norm, bias_correction1, bias_correction2);
        if (rc == 0) {
            return tc_record_dispatch("tc_riemannian_adam_step_lorentz",
                                      TC_BACKEND_CUDA, TC_OK);
        }
        if (rc < 0) return TC_ERR_INTERNAL;
    }
    if (pp && any_device_only(pp, gp, mp, vp)) {
        return TC_ERR_NO_DEVICE;
    }
#endif
    s = tc_riemannian_adam_step_lorentz_reference(
        ctx, params, grads, m, v, N, D, c, lr, beta1, beta2, eps,
        weight_decay, max_step_norm, bias_correction1, bias_correction2);
    if (s != TC_OK) return s;
    return tc_record_dispatch("tc_riemannian_adam_step_lorentz",
                              TC_BACKEND_PORTABLE_CPU, TC_OK);
}

extern "C" tc_status_t tc_riemannian_adam_step_stiefel_reference(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D,
        float lr_f, float beta1_f, float beta2_f,
        float eps_f, float weight_decay_f,
        float bc1_f, float bc2_f) {
    if (N <= 0 || D <= 0 || N > D || bc1_f <= 0.0f || bc2_f <= 0.0f || eps_f <= 0.0f)
        return TC_ERR_INVALID_ARG;
    tc_status_t s = validate_quad(ctx, params, grads, m, v, N, D);
    if (s != TC_OK) return s;

    void *Pp = nullptr, *Gp = nullptr, *Mp = nullptr, *Vp = nullptr;
    tc_buffer_map(params, &Pp); tc_buffer_map((tc_buffer*)grads, &Gp);
    tc_buffer_map(m, &Mp);      tc_buffer_map(v, &Vp);
    float* W = (float*)Pp; const float* G = (const float*)Gp;
    float* M = (float*)Mp; float* V = (float*)Vp;

    const double lr = (double)lr_f, beta1 = (double)beta1_f, beta2 = (double)beta2_f;
    const double eps = (double)eps_f, wd = (double)weight_decay_f;
    const double bc1 = (double)bc1_f, bc2 = (double)bc2_f;

    try {
        /* 1. Stiefel tangent projection for row-orthonormal W (W W^T = I_N):
         *    sym = 0.5 * (G W^T + W G^T) in R^{N x N}
         *    G_tan = G - sym * W */
        std::vector<double> sym((size_t)N * N, 0.0);
        for (int i = 0; i < N; ++i) {
            for (int j = i; j < N; ++j) {
                double gwt = 0.0, wgt = 0.0;
                for (int k = 0; k < D; ++k) {
                    gwt += (double)G[(size_t)i * D + k] * (double)W[(size_t)j * D + k];
                    wgt += (double)W[(size_t)i * D + k] * (double)G[(size_t)j * D + k];
                }
                const double val = 0.5 * (gwt + wgt);
                sym[(size_t)i * N + j] = val;
                sym[(size_t)j * N + i] = val;
            }
        }

        std::vector<double> U((size_t)N * D, 0.0);
        std::vector<float> M_next((size_t)N * D, 0.0f);
        std::vector<float> V_next((size_t)N * D, 0.0f);
        double frob_u2 = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < D; ++k) {
                double corr = 0.0;
                for (int j = 0; j < N; ++j) {
                    corr += sym[(size_t)i * N + j] * (double)W[(size_t)j * D + k];
                }
                const size_t idx = (size_t)i * D + k;
                const double gt = (double)G[idx] - corr;
                const double m_new = beta1 * (double)M[idx] + (1.0 - beta1) * gt;
                const double v_new = beta2 * (double)V[idx] + (1.0 - beta2) * gt * gt;
                M_next[idx] = (float)m_new;
                V_next[idx] = (float)v_new;
                const double upd = (m_new / bc1) / (std::sqrt(v_new / bc2) + eps) + wd * (double)W[idx];
                const double u_ik = (double)W[idx] - lr * upd;
                U[idx] = u_ik;
                frob_u2 += u_ik * u_ik;
            }
        }

        /* 2. Polar retraction onto St(N, D) via Frobenius-scaled Newton-Schulz
         *    iteration: U <- 0.5 * (3 I - U U^T) * U. Scaling by ||U||_F >= ||U||_2
         *    guarantees all singular values lie in (0, 1] < sqrt(3). If the matrix
         *    is ill-conditioned, fall back to reorthogonalized modified Gram-Schmidt;
         *    reject zero, non-finite, or rank-deficient inputs without mutating state. */
        if (!std::isfinite(frob_u2) || frob_u2 <= 1e-24) {
            return TC_ERR_INVALID_ARG;
        }
        std::vector<double> U_orig = U;
        const double frob_u = std::sqrt(frob_u2);
        if (frob_u > 1.0) {
            const double inv_s = 1.0 / frob_u;
            for (double& x : U) x *= inv_s;
        }
        std::vector<double> Gmat((size_t)N * N, 0.0);
        std::vector<double> Unext((size_t)N * D, 0.0);
        bool ns_converged = false;
        for (int iter = 0; iter < 16; ++iter) {
            double max_err = 0.0;
            bool gram_finite = true;
            for (int i = 0; i < N; ++i) {
                for (int j = i; j < N; ++j) {
                    double acc = 0.0;
                    for (int k = 0; k < D; ++k) acc += U[(size_t)i * D + k] * U[(size_t)j * D + k];
                    if (!std::isfinite(acc)) gram_finite = false;
                    const double err = std::fabs(acc - (i == j ? 1.0 : 0.0));
                    if (err > max_err) max_err = err;
                    const double v_ij = (i == j ? 1.5 : 0.0) - 0.5 * acc;
                    Gmat[(size_t)i * N + j] = v_ij;
                    Gmat[(size_t)j * N + i] = v_ij;
                }
            }
            if (!gram_finite) break;
            if (max_err < 1e-12) {
                ns_converged = true;
                break;
            }
            for (int i = 0; i < N; ++i) {
                for (int k = 0; k < D; ++k) {
                    double acc = 0.0;
                    for (int j = 0; j < N; ++j) acc += Gmat[(size_t)i * N + j] * U[(size_t)j * D + k];
                    Unext[(size_t)i * D + k] = acc;
                }
            }
            U.swap(Unext);
        }
        if (!ns_converged) {
            /* Check final Newton-Schulz residual before falling back to MGS QR. */
            double final_err = 0.0;
            bool gram_finite = true;
            for (int i = 0; i < N; ++i) {
                for (int j = i; j < N; ++j) {
                    double acc = 0.0;
                    for (int k = 0; k < D; ++k) acc += U[(size_t)i * D + k] * U[(size_t)j * D + k];
                    if (!std::isfinite(acc)) gram_finite = false;
                    const double err = std::fabs(acc - (i == j ? 1.0 : 0.0));
                    if (err > final_err) final_err = err;
                }
            }
            if (gram_finite && final_err < 1e-6) {
                ns_converged = true;
            }
        }
        if (!ns_converged) {
            /* Twice-reorthogonalized modified Gram-Schmidt fallback for ill-conditioned
             * full-rank inputs; rejects rank-deficient matrices cleanly. */
            U = U_orig;
            for (int i = 0; i < N; ++i) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (int j = 0; j < i; ++j) {
                        double dot = 0.0;
                        for (int k = 0; k < D; ++k) {
                            dot += U[(size_t)i * D + k] * U[(size_t)j * D + k];
                        }
                        for (int k = 0; k < D; ++k) {
                            U[(size_t)i * D + k] -= dot * U[(size_t)j * D + k];
                        }
                    }
                }
                double row_n2 = 0.0;
                for (int k = 0; k < D; ++k) {
                    const double x = U[(size_t)i * D + k];
                    row_n2 += x * x;
                }
                if (!std::isfinite(row_n2) || row_n2 <= 1e-24) {
                    return TC_ERR_INVALID_ARG;
                }
                const double inv_rn = 1.0 / std::sqrt(row_n2);
                for (int k = 0; k < D; ++k) {
                    U[(size_t)i * D + k] *= inv_rn;
                }
            }
        }

        /* 3. Commit retracted W, V, and project momentum M into T_{W_new} St(N, D) */
        for (size_t idx = 0; idx < (size_t)N * D; ++idx) {
            W[idx] = (float)U[idx];
            M[idx] = M_next[idx];
            V[idx] = V_next[idx];
        }
        for (int i = 0; i < N; ++i) {
            for (int j = i; j < N; ++j) {
                double mwt = 0.0, wmt = 0.0;
                for (int k = 0; k < D; ++k) {
                    mwt += (double)M[(size_t)i * D + k] * U[(size_t)j * D + k];
                    wmt += U[(size_t)i * D + k] * (double)M[(size_t)j * D + k];
                }
                const double val = 0.5 * (mwt + wmt);
                sym[(size_t)i * N + j] = val;
                sym[(size_t)j * N + i] = val;
            }
        }
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < D; ++k) {
                double corr = 0.0;
                for (int j = 0; j < N; ++j) corr += sym[(size_t)i * N + j] * U[(size_t)j * D + k];
                M[(size_t)i * D + k] = (float)((double)M[(size_t)i * D + k] - corr);
            }
        }
        return TC_OK;
    } catch (...) {
        return TC_ERR_ALLOC;
    }
}

extern "C" tc_status_t tc_riemannian_adam_step_stiefel(
        tc_context* ctx,
        tc_buffer* params, const tc_buffer* grads,
        tc_buffer* m, tc_buffer* v,
        int N, int D,
        float lr, float beta1, float beta2,
        float eps, float weight_decay,
        float bias_correction1, float bias_correction2) {
    tc_status_t s = tc_riemannian_adam_step_stiefel_reference(
        ctx, params, grads, m, v, N, D, lr, beta1, beta2, eps,
        weight_decay, bias_correction1, bias_correction2);
    if (s != TC_OK) return s;
    return tc_record_dispatch("tc_riemannian_adam_step_stiefel",
                              TC_BACKEND_PORTABLE_CPU, TC_OK);
}
