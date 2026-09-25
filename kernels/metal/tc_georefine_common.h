/*
 * tc_georefine_common.h - shared fixed-order arithmetic for the GeoRefine
 * bitwise kernel family (tc_attention_decode_splitk first; GDN, MIV-GEMV,
 * MoE and verify ops later).
 *
 * ONE source of truth, compiled twice:
 *   - as Metal Shading Language (kernels/metal/ sources, built with
 *     -fno-fast-math -ffp-contract=off, see cmake/compile_metallib.cmake
 *     STRICT_SOURCES), and
 *   - as C99 (lib/ops/attention_decode_ref.c, built with
 *     -fno-fast-math -ffp-contract=off), which is the CPU reference used by
 *     the bitwise gates.
 *
 * Every helper here is a fixed sequence of IEEE-754 binary32 operations with
 * round-to-nearest-even: add, sub, mul, fma (single rounding), exact integer
 * bit manipulation, rint and fmax. Kernels and the reference must spell every
 * add/sub/mul as tcgr_add/tcgr_sub/tcgr_mul: on the CPU these model the GPU's
 * subnormal flushing, so the reference stays bitwise even on subnormal data. No transcendental comes from a math
 * library, because Metal's exp/divide accuracy differs from libm and would
 * make a bitwise CPU reference impossible. The only operation whose
 * cross-implementation identity is established by test rather than by
 * construction is IEEE division (tcgr_div), checked by the primitive gate
 * in tests/test_attention_decode_splitk.c.
 *
 * Rules for callers (the numerics contract, METAL_PORT_REFERENCE_20260925 s1, s9):
 *   - accumulate with tcgr_fma in a fixed, documented order;
 *   - reduce across a simdgroup only with the xor butterfly 16,8,4,2,1
 *     (tcgr_simd_butterfly_add / _max on Metal; tcgr_ref_butterfly_add on the
 *     CPU), never simd_sum / simd_max, whose trees are unspecified;
 *   - round to bf16 once, at the output, with tcgr_f32_to_bf16_rne.
 */
#ifndef TC_GEOREFINE_COMMON_H
#define TC_GEOREFINE_COMMON_H

#ifdef __METAL_VERSION__
/* ---------------------------------------------------------------- Metal */
#include <metal_stdlib>
using namespace metal;
#define TCGR_FN static inline
typedef uint   tcgr_u32;
typedef int    tcgr_i32;
typedef ushort tcgr_u16;
TCGR_FN float    tcgr_as_float(tcgr_u32 u) { return as_type<float>(u); }
TCGR_FN tcgr_u32 tcgr_as_uint(float f)     { return as_type<uint>(f); }
/* Arithmetic as the hardware does it (Apple GPU: subnormal inputs read as
 * signed zero, subnormal results written as signed zero; the AIR carries
 * air.compile.denorms_disable even without fast math). */
TCGR_FN float    tcgr_add(float a, float b) { return a + b; }
TCGR_FN float    tcgr_sub(float a, float b) { return a - b; }
TCGR_FN float    tcgr_mul(float a, float b) { return a * b; }
TCGR_FN float    tcgr_fma(float a, float b, float c) { return fma(a, b, c); }
TCGR_FN float    tcgr_rint(float x) { return rint(x); }
TCGR_FN float    tcgr_fmax(float a, float b) { return fmax(a, b); }
TCGR_FN float    tcgr_div(float a, float b) { return precise::divide(a, b); }
TCGR_FN float    tcgr_half_bits_to_f32(tcgr_u16 h) { return float(as_type<half>(h)); }
#else
/* ------------------------------------------------------------------- C */
#include <stdint.h>
#include <string.h>
#include <math.h>
#define TCGR_FN static inline
typedef uint32_t tcgr_u32;
typedef int32_t  tcgr_i32;
typedef uint16_t tcgr_u16;
TCGR_FN float    tcgr_as_float(tcgr_u32 u) { float f; memcpy(&f, &u, 4); return f; }
TCGR_FN tcgr_u32 tcgr_as_uint(float f)     { tcgr_u32 u; memcpy(&u, &f, 4); return u; }
/* The CPU models the GPU's binary32 environment exactly (measured by gate
 * G0 on Apple8 / M2 Ultra, metal 32023.404, 2026-09-25):
 *   - add, sub, mul, fma, divide read subnormal operands as zero of the same
 *     sign (DAZ) and write subnormal results as zero of the same sign (FTZ);
 *   - an arithmetic NaN result is the canonical quiet NaN 0x7FC00000;
 *   - fmax(a, b): a NaN operand yields the other operand; otherwise the
 *     result is a if a > b (compared after DAZ), else b, bits unchanged; so
 *     fmax(+0, -0) = -0 and fmax(-0, +0) = +0.
 * Scores, probabilities and partials are never subnormal or NaN on the
 * contract's input domain; the model makes the reference bitwise anyway. */
TCGR_FN float tcgr_flush(float x) {
    const tcgr_u32 u = tcgr_as_uint(x);
    return ((u & 0x7F800000u) == 0u) ? tcgr_as_float(u & 0x80000000u) : x;
}
TCGR_FN float tcgr_canon(float x) {
    return (x != x) ? tcgr_as_float(0x7FC00000u) : tcgr_flush(x);
}
TCGR_FN float tcgr_add(float a, float b) { return tcgr_canon(tcgr_flush(a) + tcgr_flush(b)); }
TCGR_FN float tcgr_sub(float a, float b) { return tcgr_canon(tcgr_flush(a) - tcgr_flush(b)); }
TCGR_FN float tcgr_mul(float a, float b) { return tcgr_canon(tcgr_flush(a) * tcgr_flush(b)); }
TCGR_FN float tcgr_fma(float a, float b, float c) {
    return tcgr_canon(fmaf(tcgr_flush(a), tcgr_flush(b), tcgr_flush(c)));
}
TCGR_FN float tcgr_div(float a, float b) { return tcgr_canon(tcgr_flush(a) / tcgr_flush(b)); }
TCGR_FN float tcgr_rint(float x) { return rintf(x); }
TCGR_FN float tcgr_fmax(float a, float b) {
    if (a != a) return b;
    if (b != b) return a;
    return (tcgr_flush(a) > tcgr_flush(b)) ? a : b;
}
/* IEEE binary16 -> binary32, exact (normals, subnormals, inf, nan). */
TCGR_FN float tcgr_half_bits_to_f32(tcgr_u16 h) {
    const tcgr_u32 sign = ((tcgr_u32)h & 0x8000u) << 16;
    const tcgr_u32 e = ((tcgr_u32)h >> 10) & 0x1Fu;
    tcgr_u32 m = (tcgr_u32)h & 0x3FFu;
    if (e == 0x1Fu) return tcgr_as_float(sign | 0x7F800000u | (m << 13));
    if (e == 0) {
        if (m == 0) return tcgr_as_float(sign);
        /* subnormal half: m * 2^-24, exact in binary32 */
        const float v = (float)m * tcgr_as_float(0x33800000u); /* 2^-24 */
        return (sign ? -v : v);
    }
    return tcgr_as_float(sign | ((e + 112u) << 23) | (m << 13));
}
#endif

/* ------------------------------------------------------------ bf16 bits */

/* bf16 -> f32: exact, by shift. */
TCGR_FN float tcgr_bf16_to_f32(tcgr_u16 b) { return tcgr_as_float(((tcgr_u32)b) << 16); }

/* f32 -> bf16, round to nearest, ties to even, by integer arithmetic.
 * NaN is returned quiet with its sign kept. Do not rely on the Metal
 * `bfloat` type's conversion rounding. */
TCGR_FN tcgr_u16 tcgr_f32_to_bf16_rne(float f) {
    const tcgr_u32 u = tcgr_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (tcgr_u16)((u >> 16) | 0x0040u);
    const tcgr_u32 r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (tcgr_u16)(r >> 16);
}

/* round an f32 through bf16 and back (rb() in the reference pack). */
TCGR_FN float tcgr_rb(float f) { return tcgr_bf16_to_f32(tcgr_f32_to_bf16_rne(f)); }

/* Q8_0 element dequant as certified: bf16_rn( f32(d_fp16) * f32(q) ).
 * The product of an 11-bit and an 8-bit significand is exact in binary32,
 * so the only rounding is the bf16 RNE. */
TCGR_FN float tcgr_q8_0_dequant(tcgr_u16 d_bits, int q) {
    return tcgr_rb(tcgr_mul(tcgr_half_bits_to_f32(d_bits), (float)q));
}

/* ------------------------------------------------------------------ exp */

/* Deterministic binary32 exp, a fixed sequence of fma/mul/rint/bit ops.
 *
 *   x < -86   -> +0   (keeps every result a normal number: no subnormal
 *                      output can reach a later FMA, so GPU flush-to-zero
 *                      behaviour cannot matter; e^-86 ~ 4.5e-38)
 *   x >  88   -> +inf
 *   NaN       -> NaN
 *   otherwise: n = rint(x*log2e); r = x - n*ln2 (Cody-Waite, two fmas);
 *              p = degree-7 Horner in r (Cephes expf coefficients);
 *              result = p * 2^n  (exact scaling, n in [-124, 127]).
 *
 * Accuracy: <= 2 ulp over [-86, 0] (measured by the tolerance gate).
 */
TCGR_FN float tcgr_exp(float x) {
    if (!(x == x)) return x;
    if (x < -86.0f) return 0.0f;
    if (x > 88.0f) return tcgr_as_float(0x7F800000u);
    const float log2e  = tcgr_as_float(0x3FB8AA3Bu);   /* 1.44269502   */
    const float ln2_hi = tcgr_as_float(0x3F317200u);   /* 0.693145752  */
    const float ln2_lo = tcgr_as_float(0x35BFBE8Eu);   /* 1.42860677e-6 */
    const float n = tcgr_rint(tcgr_mul(x, log2e));
    float r = tcgr_fma(n, -ln2_hi, x);
    r = tcgr_fma(n, -ln2_lo, r);
    float p = tcgr_as_float(0x39506967u);                /* 1.9875691500e-4 */
    p = tcgr_fma(p, r, tcgr_as_float(0x3AB743CEu));      /* 1.3981999507e-3 */
    p = tcgr_fma(p, r, tcgr_as_float(0x3C088908u));      /* 8.3334519073e-3 */
    p = tcgr_fma(p, r, tcgr_as_float(0x3D2AA9C1u));      /* 4.1665795894e-2 */
    p = tcgr_fma(p, r, tcgr_as_float(0x3E2AAAAAu));      /* 1.6666665459e-1 */
    p = tcgr_fma(p, r, tcgr_as_float(0x3F000000u));      /* 5.0000001201e-1 -> 0.5 */
    p = tcgr_fma(p, r, 1.0f);
    p = tcgr_fma(p, r, 1.0f);
    const tcgr_i32 ni = (tcgr_i32)n;
    const float scale = tcgr_as_float((tcgr_u32)(ni + 127) << 23);
    return tcgr_mul(p, scale);
}

/* Attention output gate, fixed sequence: y * (1 / (1 + exp(-g))).  The
 * negation is an exact sign flip; exp(-g) = +inf for g < -88 gives a gate of
 * exactly 0, and g > 86 gives exactly 1. */
TCGR_FN float tcgr_sigmoid(float g) {
    return tcgr_div(1.0f, tcgr_add(1.0f, tcgr_exp(-g)));
}

/* ------------------------------------------------------ butterfly reduce */

#ifdef __METAL_VERSION__
/* xor butterfly 16,8,4,2,1 across a 32-lane simdgroup; every lane ends with
 * identical bits (IEEE add is commutative). */
TCGR_FN float tcgr_simd_butterfly_add(float a) {
    a = tcgr_add(a, simd_shuffle_xor(a, (ushort)16));
    a = tcgr_add(a, simd_shuffle_xor(a, (ushort)8));
    a = tcgr_add(a, simd_shuffle_xor(a, (ushort)4));
    a = tcgr_add(a, simd_shuffle_xor(a, (ushort)2));
    a = tcgr_add(a, simd_shuffle_xor(a, (ushort)1));
    return a;
}
TCGR_FN float tcgr_simd_butterfly_max(float a) {
    a = tcgr_fmax(a, simd_shuffle_xor(a, (ushort)16));
    a = tcgr_fmax(a, simd_shuffle_xor(a, (ushort)8));
    a = tcgr_fmax(a, simd_shuffle_xor(a, (ushort)4));
    a = tcgr_fmax(a, simd_shuffle_xor(a, (ushort)2));
    a = tcgr_fmax(a, simd_shuffle_xor(a, (ushort)1));
    return a;
}
#else
/* CPU emulation of the same butterfly on 32 lane values; returns lane 0. */
TCGR_FN float tcgr_ref_butterfly_add(const float lanes_in[32]) {
    float a[32], b[32];
    for (int l = 0; l < 32; ++l) a[l] = lanes_in[l];
    for (int off = 16; off >= 1; off >>= 1) {
        for (int l = 0; l < 32; ++l) b[l] = tcgr_add(a[l], a[l ^ off]);
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}
TCGR_FN float tcgr_ref_butterfly_max(const float lanes_in[32]) {
    float a[32], b[32];
    for (int l = 0; l < 32; ++l) a[l] = lanes_in[l];
    for (int off = 16; off >= 1; off >>= 1) {
        for (int l = 0; l < 32; ++l) b[l] = tcgr_fmax(a[l], a[l ^ off]);
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}
#endif

#endif /* TC_GEOREFINE_COMMON_H */
