/*
 * tensorcore — Lorentz / hyperboloid manifold (CPU implementation).
 *
 * Math reference: see include/tensorcore/lorentz.h. fp32 closed-form
 * implementations; algorithms match qLLM's lorentz_fast.c so that any
 * caller can swap qllm_lorentz_* for tc_lorentz_* without behavior change.
 *
 * Numerical safety:
 *   - LORENTZ_EPS = 1e-7f for curvature clamps
 *   - arcosh(α≈1) uses the sqrt(2(α-1)) series expansion to avoid
 *     catastrophic cancellation
 *   - exp_map post-projects onto the sheet to absorb FP32 drift
 *   - parallel_transport post-projects onto T_to H
 */

#include "tensorcore/lorentz.h"
#include <cmath>
#include <cstring>

namespace {
constexpr float  kLorentzEps   = 1e-7f;
constexpr double kLorentzEpsD  = 1e-7;
constexpr double kMaxTheta     = 20.0; /* cosh(20) ~ 2.4e8; keeps x^2 well inside FP32 */
constexpr double kMaxSpatial   = 1e12; /* prevents spatial_sq overflow in FP32 */

inline double minkowski_d(const float* a, const float* b, size_t n) {
    double s = -(double)a[0] * (double)b[0];
    for (size_t i = 1; i < n; ++i) s += (double)a[i] * (double)b[i];
    return s;
}
}

extern "C" float tc_lorentz_minkowski(const float* a, const float* b, size_t n) {
    return (float)minkowski_d(a, b, n);
}

extern "C" void tc_lorentz_project(float* x, size_t n, float curvature) {
    double c = std::fabs((double)curvature);
    if (c < kLorentzEpsD) c = kLorentzEpsD;
    const double R2 = 1.0 / c;
    double spatial_sq = 0.0;
    for (size_t i = 1; i < n; ++i) {
        if (!std::isfinite(x[i])) x[i] = 0.0f;
        const double xi = (double)x[i];
        spatial_sq += xi * xi;
    }
    const double max_s = kMaxSpatial * std::sqrt(R2);
    if (spatial_sq > max_s * max_s) {
        const double scale = max_s / std::sqrt(spatial_sq);
        for (size_t i = 1; i < n; ++i) x[i] = (float)((double)x[i] * scale);
        spatial_sq = max_s * max_s;
    }
    /* Always upper sheet: x_0 = +sqrt(R² + |spatial|²). */
    x[0] = (float)std::sqrt(R2 + spatial_sq);
}

extern "C" void tc_lorentz_tangent_project(const float* base, float* v, size_t n) {
    /* α = <base, v>_L / <base, base>_L; subtract α·base from v. */
    const double pp = minkowski_d(base, base, n);
    if (std::fabs(pp) < kLorentzEpsD) return;
    const double pv = minkowski_d(base, v, n);
    const double alpha = pv / pp;
    for (size_t i = 0; i < n; ++i) v[i] = (float)((double)v[i] - alpha * (double)base[i]);
}

extern "C" float tc_lorentz_inner_product(const float* base,
                                          const float* u, const float* v,
                                          size_t n) {
    (void)base;
    return (float)minkowski_d(u, v, n);
}

extern "C" void tc_lorentz_add(const float* base,
                                const float* tangent_x, const float* tangent_y,
                                float* out_tangent, size_t n) {
    for (size_t i = 0; i < n; ++i) out_tangent[i] = tangent_x[i] + tangent_y[i];
    tc_lorentz_tangent_project(base, out_tangent, n);
}

extern "C" void tc_lorentz_scale(const float* tangent, float s, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = s * tangent[i];
}

extern "C" void tc_lorentz_exp(const float* base, const float* tangent,
                                float* point, size_t n, float curvature) {
    double c = std::fabs((double)curvature);
    if (c < kLorentzEpsD) c = kLorentzEpsD;
    const double R2 = 1.0 / c;
    const double R  = std::sqrt(R2);

    double vv = minkowski_d(tangent, tangent, n);
    if (vv < 0.0) vv = 0.0;
    const double v_norm = std::sqrt(vv);
    double theta = v_norm / R;
    if (theta > kMaxTheta) theta = kMaxTheta;

    if (theta < 1e-7) {
        for (size_t i = 0; i < n; ++i) point[i] = (float)((double)base[i] + (double)tangent[i]);
    } else {
        const double ch = std::cosh(theta);
        const double sh_over_norm = R * std::sinh(theta) / v_norm;
        double spatial_sq = 0.0;
        for (size_t i = 1; i < n; ++i) {
            const double val = ch * (double)base[i] + sh_over_norm * (double)tangent[i];
            spatial_sq += val * val;
        }
        const double max_s = kMaxSpatial * R;
        const double scale = (spatial_sq > max_s * max_s && std::isfinite(spatial_sq))
            ? (max_s / std::sqrt(spatial_sq)) : 1.0;
        for (size_t i = 1; i < n; ++i) {
            const double val = (ch * (double)base[i] + sh_over_norm * (double)tangent[i]) * scale;
            point[i] = std::isfinite(val) ? (float)val : 0.0f;
        }
        point[0] = 0.0f;
    }
    /* Absorb FP32 drift off the sheet. */
    tc_lorentz_project(point, n, curvature);
}

extern "C" void tc_lorentz_log(const float* base, const float* point,
                                float* tangent, size_t n, float curvature) {
    float c = std::fabs(curvature);
    if (c < kLorentzEps) c = kLorentzEps;
    const float R2 = 1.0f / c;

    const float pq = tc_lorentz_minkowski(base, point, n);
    float alpha = -pq / R2;
    if (alpha < 1.0f) alpha = 1.0f;

    float w_norm_sq = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        tangent[i] = point[i] - alpha * base[i];
        if (i == 0) w_norm_sq += -tangent[i] * tangent[i];
        else        w_norm_sq +=  tangent[i] * tangent[i];
    }
    if (w_norm_sq <= 0.0f) {
        std::memset(tangent, 0, n * sizeof(float));
        return;
    }
    const float w_norm = std::sqrt(w_norm_sq);

    /* arcosh(α) with stable α≈1 branch. */
    float theta;
    if (alpha < 1.0f + 1e-6f) {
        theta = std::sqrt(2.0f * (alpha - 1.0f));
        if (theta < 0.0f) theta = 0.0f;
    } else {
        theta = std::acosh(alpha);
    }

    const float R = std::sqrt(R2);
    const float scale = R * theta / w_norm;
    for (size_t i = 0; i < n; ++i) tangent[i] *= scale;
    tc_lorentz_tangent_project(base, tangent, n);
}

extern "C" float tc_lorentz_distance(const float* p, const float* q, size_t n,
                                      float curvature) {
    float c = std::fabs(curvature);
    if (c < kLorentzEps) c = kLorentzEps;
    const float R2 = 1.0f / c;
    const float R  = std::sqrt(R2);

    const float pq = tc_lorentz_minkowski(p, q, n);
    float alpha = -pq / R2;
    if (alpha < 1.0f) alpha = 1.0f;
    return R * std::acosh(alpha);
}

extern "C" void tc_lorentz_parallel_transport(const float* from, const float* to,
                                               const float* tangent, float* out,
                                               size_t n, float curvature) {
    float c = std::fabs(curvature);
    if (c < kLorentzEps) c = kLorentzEps;
    const float R2 = 1.0f / c;

    const float pq = tc_lorentz_minkowski(from, to, n);
    const float diff = pq + R2;   /* ≤ 0; equals 0 only when from == to */
    if (std::fabs(diff) < 1e-8f) {
        if (out != tangent) std::memcpy(out, tangent, n * sizeof(float));
        return;
    }
    const float qv = tc_lorentz_minkowski(to, tangent, n);
    const float coef = qv / diff;
    for (size_t i = 0; i < n; ++i) {
        out[i] = tangent[i] - coef * (from[i] + to[i]);
    }
    tc_lorentz_tangent_project(to, out, n);
}

extern "C" void tc_lorentz_to_poincare(const float* h, float* p, size_t n,
                                        float curvature) {
    float c = std::fabs(curvature);
    if (c < kLorentzEps) c = kLorentzEps;
    const float R = 1.0f / std::sqrt(c);
    float denom = h[0] + R;
    if (std::fabs(denom) < 1e-12f) denom = (denom < 0.0f) ? -1e-12f : 1e-12f;
    const float scale = 1.0f / denom;
    for (size_t i = 1; i < n; ++i) {
        p[i - 1] = h[i] * scale;
    }
}

extern "C" void tc_poincare_to_lorentz(const float* p, float* h, size_t n,
                                        float curvature) {
    float c = std::fabs(curvature);
    if (c < kLorentzEps) c = kLorentzEps;
    const float R = 1.0f / std::sqrt(c);

    float p_norm_sq = 0.0f;
    for (size_t i = 1; i < n; ++i) p_norm_sq += p[i - 1] * p[i - 1];
    float u = 1.0f - p_norm_sq * c;
    if (u < 1e-7f) u = 1e-7f;
    const float inv_u = 1.0f / u;

    h[0] = R * (1.0f + p_norm_sq * c) * inv_u;
    for (size_t i = 1; i < n; ++i) {
        h[i] = 2.0f * R * p[i - 1] * inv_u;
    }
}
