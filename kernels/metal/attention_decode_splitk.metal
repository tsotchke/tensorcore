/*
 * attention_decode_splitk.metal - paged split-K decode attention with a
 * bitwise, M-invariant contract (tc_attention_decode_splitk).
 *
 * Built with -fno-fast-math -ffp-contract=off (STRICT_SOURCES in
 * CMakeLists.txt). The operation sequence is specified in
 * include/tensorcore/attention_decode.h and transcribed for the CPU in
 * lib/ops/attention_decode_ref.c; the two must change together.
 *
 * Two kernels per (head_dim, kv format):
 *
 *   split:   grid (ceil(M/rpt), Hkv*nparts, ns_max) threadgroups of D threads
 *            (D/32 simdgroups). One threadgroup = `rpt` query rows (processed
 *            one after another, so a split's pages are fetched from memory
 *            once for the group of rows), `hpt` q heads of one KV head's GQA
 *            group, and one fixed split of `S` keys. Writes f32 partials
 *            (acc[D], m, l) per (row, q head, split).
 *   combine: grid (M, Hq) threadgroups of D threads. Folds the splits of one
 *            (row, head) in split order and rounds to bf16 once.
 *
 * Nothing in either kernel reads M, the other rows, or the grid size except
 * to locate its own data, so every output element's arithmetic is a function
 * of (D, S, L, values) alone. No simdgroup_matrix, no simd_sum, no atomics.
 *
 * Score orders (template ORD): 0 = one thread per key, a single fma chain
 * over the head dimension in element order (the certified order); 1 = the
 * first order, a 32-lane walk plus xor butterfly (comparison only).
 * Formats: FMT 0 bf16 / 1 q8_0 / 2 f16 KV; QF 0 bf16 / 1 f32 Q; OF 0 bf16 /
 * 1 f32 O (combine).
 */
#include "tc_georefine_common.h"

#define TC_AD_MAX_G 16
#define TC_AD_MAX_S 256

struct tc_attn_decode_params {
    uint  M;
    uint  Hq;
    uint  Hkv;
    uint  G;
    uint  bs;          /* block (page) size in tokens            */
    uint  mbps;        /* block_table row stride                 */
    uint  S;           /* split tokens                           */
    uint  ns_max;      /* ceil(max_ctx_len / S)                  */
    uint  has_row_seq;
    float scale;
    uint  rpt;         /* rows per threadgroup (grouping only)   */
    uint  hpt;         /* q heads per threadgroup (grouping only) */
    uint  nparts;      /* ceil(G / hpt)                          */
    uint  has_gate;    /* combine: multiply by sigmoid(gate)     */
    ulong sblk;        /* byte strides of the paged cache        */
    ulong stok;
    ulong shead;
};

/* ------------------------------------------------------------ KV loads */

/* 8 consecutive K elements [8v, 8v+8) of one row, as f32. */
template <int FMT>
static inline void tc_ad_load8(device const uchar* row, uint v, thread float* out);

template <>
inline void tc_ad_load8<0>(device const uchar* row, uint v, thread float* out) {
    device const ushort4* p = (device const ushort4*)(row + 16u * v);
    const ushort4 a = p[0];
    const ushort4 b = p[1];
    out[0] = tcgr_bf16_to_f32(a.x); out[1] = tcgr_bf16_to_f32(a.y);
    out[2] = tcgr_bf16_to_f32(a.z); out[3] = tcgr_bf16_to_f32(a.w);
    out[4] = tcgr_bf16_to_f32(b.x); out[5] = tcgr_bf16_to_f32(b.y);
    out[6] = tcgr_bf16_to_f32(b.z); out[7] = tcgr_bf16_to_f32(b.w);
}

template <>
inline void tc_ad_load8<1>(device const uchar* row, uint v, thread float* out) {
    device const uchar* blk = row + 34u * (v >> 2);
    const ushort dbits = *(device const ushort*)blk;
    device const char* q = (device const char*)(blk + 2u + 8u * (v & 3u));
    for (int e = 0; e < 8; ++e) out[e] = tcgr_q8_0_dequant(dbits, (int)q[e]);
}

template <>
inline void tc_ad_load8<2>(device const uchar* row, uint v, thread float* out) {
    device const ushort4* p = (device const ushort4*)(row + 16u * v);
    const ushort4 a = p[0];
    const ushort4 b = p[1];
    out[0] = tcgr_half_bits_to_f32(a.x); out[1] = tcgr_half_bits_to_f32(a.y);
    out[2] = tcgr_half_bits_to_f32(a.z); out[3] = tcgr_half_bits_to_f32(a.w);
    out[4] = tcgr_half_bits_to_f32(b.x); out[5] = tcgr_half_bits_to_f32(b.y);
    out[6] = tcgr_half_bits_to_f32(b.z); out[7] = tcgr_half_bits_to_f32(b.w);
}

/* One V element d of one row, as f32. */
template <int FMT>
static inline float tc_ad_load1(device const uchar* row, uint d);

template <>
inline float tc_ad_load1<0>(device const uchar* row, uint d) {
    return tcgr_bf16_to_f32(((device const ushort*)row)[d]);
}

template <>
inline float tc_ad_load1<1>(device const uchar* row, uint d) {
    device const uchar* blk = row + 34u * (d >> 5);
    const ushort dbits = *(device const ushort*)blk;
    return tcgr_q8_0_dequant(dbits, (int)((device const char*)blk)[2u + (d & 31u)]);
}

template <>
inline float tc_ad_load1<2>(device const uchar* row, uint d) {
    return tcgr_half_bits_to_f32(((device const ushort*)row)[d]);
}

/* --------------------------------------------------------------- split */

template <int D, int FMT, int GM, int QF, int ORD>
kernel void tc_attn_decode_split(
    device const uchar*   Qb         [[buffer(0)]],
    device const uchar*   Kc         [[buffer(1)]],
    device const uchar*   Vc         [[buffer(2)]],
    device const int*     block_tbl  [[buffer(3)]],
    device const int*     row_seq    [[buffer(4)]],
    device const int*     ctx_lens   [[buffer(5)]],
    device float*         part_acc   [[buffer(6)]],
    device float*         part_ml    [[buffer(7)]],
    constant tc_attn_decode_params& P [[buffer(8)]],
    uint3  tgp  [[threadgroup_position_in_grid]],
    uint   tid  [[thread_index_in_threadgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]])
{
    constexpr uint NSG = D / 32;
    constexpr uint NV  = D / 8;

    threadgroup float  sc[GM][TC_AD_MAX_S];
    /* q staging: bf16 bits (QF 0) or f32 (QF 1); the unused one is 1 x D */
    threadgroup ushort qs[QF ? 1 : GM][D];
    threadgroup float  qf[QF ? GM : 1][D];
    threadgroup ulong  rowoff[TC_AD_MAX_S];
    threadgroup float  ms_tg[GM];
    threadgroup float  ls_tg[GM];

    /* tgp.y = kv_head * nparts + part: a GQA group may be served by several
     * threadgroups of up to `hpt` heads each (grouping only) */
    const uint g = tgp.y / P.nparts, part = tgp.y % P.nparts, s = tgp.z;
    const uint hq0 = g * P.G + part * P.hpt;               /* first q head here */
    const uint G = min(P.hpt, P.G - part * P.hpt);         /* heads here (<= GM) */
    const uint j0 = s * P.S;

    /* rows tgp.x*rpt .. +rpt-1, one after another (P.rpt only groups rows
     * so a split's K/V pages are fetched once for several rows; each row's
     * arithmetic is unchanged) */
    for (uint r = 0; r < P.rpt; ++r) {
    const uint m = tgp.x * P.rpt + r;
    if (m >= P.M) break;                            /* uniform per threadgroup */
    const int  L = ctx_lens[m];
    if ((int)j0 >= L) continue;                     /* uniform per threadgroup */
    const uint n = min(P.S, (uint)L - j0);
    const uint seq = P.has_row_seq ? (uint)row_seq[m] : 0u;
    device const int* bt = block_tbl + (ulong)seq * (ulong)P.mbps;

    threadgroup_barrier(mem_flags::mem_threadgroup);  /* previous row done with qs/sc */
    /* stage the group's q rows and the split's page offsets */
    const ulong qoff = ((ulong)m * P.Hq + (ulong)hq0) * (ulong)D;
    if (QF == 0) {
        device const ushort* qg = (device const ushort*)Qb + qoff;
        for (uint i = tid; i < G * D; i += D) qs[i / D][i % D] = qg[i];
    } else {
        device const float* qg = (device const float*)Qb + qoff;
        for (uint i = tid; i < G * D; i += D) qf[i / D][i % D] = qg[i];
    }
    for (uint jj = tid; jj < n; jj += D) {
        const uint j = j0 + jj;
        const ulong page = (ulong)(uint)bt[j / P.bs];
        rowoff[jj] = page * P.sblk + (ulong)(j % P.bs) * P.stok + (ulong)g * P.shead;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ORD == 0) {
        /* A (certified order): one thread per key. acc = +0, then
         * acc = fma(q[i], k[i], acc) for i = 0..D-1, then * scale. The G
         * heads' chains share the loaded k vector and are interleaved for
         * ILP; each head's own operation sequence is exactly the contract's. */
        for (uint jj = tid; jj < n; jj += D) {
            device const uchar* krow = Kc + rowoff[jj];
            float acc[GM];
#pragma unroll
            for (uint hh = 0; hh < GM; ++hh) acc[hh] = 0.0f;
            for (uint v = 0; v < NV; ++v) {
                float kf[8];
                tc_ad_load8<FMT>(krow, v, kf);
#pragma unroll
                for (uint hh = 0; hh < GM; ++hh) {
                    if (hh < G) {
                        float a = acc[hh];
                        if (QF == 0) {
                            const ushort4 qa = *(threadgroup const ushort4*)&qs[hh][8u * v];
                            const ushort4 qb = *(threadgroup const ushort4*)&qs[hh][8u * v + 4u];
                            a = tcgr_fma(tcgr_bf16_to_f32(qa.x), kf[0], a);
                            a = tcgr_fma(tcgr_bf16_to_f32(qa.y), kf[1], a);
                            a = tcgr_fma(tcgr_bf16_to_f32(qa.z), kf[2], a);
                            a = tcgr_fma(tcgr_bf16_to_f32(qa.w), kf[3], a);
                            a = tcgr_fma(tcgr_bf16_to_f32(qb.x), kf[4], a);
                            a = tcgr_fma(tcgr_bf16_to_f32(qb.y), kf[5], a);
                            a = tcgr_fma(tcgr_bf16_to_f32(qb.z), kf[6], a);
                            a = tcgr_fma(tcgr_bf16_to_f32(qb.w), kf[7], a);
                        } else {
                            const float4 qa = *(threadgroup const float4*)&qf[hh][8u * v];
                            const float4 qb = *(threadgroup const float4*)&qf[hh][8u * v + 4u];
                            a = tcgr_fma(qa.x, kf[0], a);
                            a = tcgr_fma(qa.y, kf[1], a);
                            a = tcgr_fma(qa.z, kf[2], a);
                            a = tcgr_fma(qa.w, kf[3], a);
                            a = tcgr_fma(qb.x, kf[4], a);
                            a = tcgr_fma(qb.y, kf[5], a);
                            a = tcgr_fma(qb.z, kf[6], a);
                            a = tcgr_fma(qb.w, kf[7], a);
                        }
                        acc[hh] = a;
                    }
                }
            }
#pragma unroll
            for (uint hh = 0; hh < GM; ++hh)
                if (hh < G) sc[hh][jj] = tcgr_mul(acc[hh], P.scale);
        }
    } else {
    /* A (legacy order, comparison only): one simdgroup per key; lane walk
     *    over 8-element vectors, fma in element order, butterfly 16..1, then
     *    * scale. bf16 Q only. */
    const bool has = lane < NV;                   /* D <= 256: at most one vector per lane */
    for (uint jb = sg; jb < n; jb += 2 * NSG) {
        /* two keys per pass: both loads issued before either chain */
        const uint jk[2] = {jb, jb + NSG};
        float kf[2][8];
#pragma unroll
        for (uint u = 0; u < 2; ++u) {
#pragma unroll
            for (uint e = 0; e < 8; ++e) kf[u][e] = 0.0f;
            if (has && jk[u] < n) tc_ad_load8<FMT>(Kc + rowoff[jk[u]], lane, kf[u]);
        }
#pragma unroll
        for (uint u = 0; u < 2; ++u) {
            if (jk[u] >= n) break;                    /* uniform per simdgroup */
            float acc[GM];
#pragma unroll
            for (uint hh = 0; hh < GM; ++hh) {
                acc[hh] = 0.0f;
                if (hh < G && has) {
                    const ushort4 qa = *(threadgroup const ushort4*)&qs[hh][8u * lane];
                    const ushort4 qb = *(threadgroup const ushort4*)&qs[hh][8u * lane + 4u];
                    float a = 0.0f;
                    a = tcgr_fma(tcgr_bf16_to_f32(qa.x), kf[u][0], a);
                    a = tcgr_fma(tcgr_bf16_to_f32(qa.y), kf[u][1], a);
                    a = tcgr_fma(tcgr_bf16_to_f32(qa.z), kf[u][2], a);
                    a = tcgr_fma(tcgr_bf16_to_f32(qa.w), kf[u][3], a);
                    a = tcgr_fma(tcgr_bf16_to_f32(qb.x), kf[u][4], a);
                    a = tcgr_fma(tcgr_bf16_to_f32(qb.y), kf[u][5], a);
                    a = tcgr_fma(tcgr_bf16_to_f32(qb.z), kf[u][6], a);
                    a = tcgr_fma(tcgr_bf16_to_f32(qb.w), kf[u][7], a);
                    acc[hh] = a;
                }
            }
#pragma unroll
            for (ushort off = 16; off >= 1; off >>= 1) {
#pragma unroll
                for (uint hh = 0; hh < GM; ++hh)
                    if (hh < G) acc[hh] = tcgr_add(acc[hh], simd_shuffle_xor(acc[hh], off));
            }
            if (lane == 0) {
#pragma unroll
                for (uint hh = 0; hh < GM; ++hh)
                    if (hh < G) sc[hh][jk[u]] = tcgr_mul(acc[hh], P.scale);
            }
        }
    }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* B: per head, split max (lane-strided fmax + butterfly max), p = exp,
     *    split sum (lane-strided adds in key order + butterfly add). */
    for (uint hh = sg; hh < G; hh += NSG) {
        float mx = tcgr_as_float(0xFF800000u);
        for (uint jj = lane; jj < n; jj += 32) mx = tcgr_fmax(mx, sc[hh][jj]);
        mx = tcgr_simd_butterfly_max(mx);
        float sum = 0.0f;
        for (uint jj = lane; jj < n; jj += 32) {
            const float p = tcgr_exp(tcgr_sub(sc[hh][jj], mx));
            sc[hh][jj] = p;
            sum = tcgr_add(sum, p);
        }
        sum = tcgr_simd_butterfly_add(sum);
        if (lane == 0) { ms_tg[hh] = mx; ls_tg[hh] = sum; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* D: P.V, thread = output dim, keys in order, one chain per head. */
    const uint d = tid;
    float acc[GM];
#pragma unroll
    for (uint hh = 0; hh < GM; ++hh) acc[hh] = 0.0f;
    uint jj = 0;
    for (; jj + 8u <= n; jj += 8u) {
        /* eight V loads in flight, then the chains in key order */
        float v[8];
#pragma unroll
        for (uint u = 0; u < 8; ++u) v[u] = tc_ad_load1<FMT>(Vc + rowoff[jj + u], d);
#pragma unroll
        for (uint u = 0; u < 8; ++u) {
#pragma unroll
            for (uint hh = 0; hh < GM; ++hh)
                if (hh < G) acc[hh] = tcgr_fma(sc[hh][jj + u], v[u], acc[hh]);
        }
    }
    for (; jj < n; ++jj) {
        const float v = tc_ad_load1<FMT>(Vc + rowoff[jj], d);
#pragma unroll
        for (uint hh = 0; hh < GM; ++hh)
            if (hh < G) acc[hh] = tcgr_fma(sc[hh][jj], v, acc[hh]);
    }
    const ulong base = ((ulong)m * P.Hq + (ulong)hq0) * (ulong)P.ns_max + s;
#pragma unroll
    for (uint hh = 0; hh < GM; ++hh)
        if (hh < G) part_acc[(base + (ulong)hh * P.ns_max) * D + d] = acc[hh];
    if (tid < G) {
        const ulong i = base + (ulong)tid * P.ns_max;
        part_ml[2 * i + 0] = ms_tg[tid];
        part_ml[2 * i + 1] = ls_tg[tid];
    }
    } /* rows */
}

/* ------------------------------------------------------------- combine */

template <int D, int OF>
kernel void tc_attn_decode_combine(
    device const int*     ctx_lens   [[buffer(0)]],
    device const float*   part_acc   [[buffer(1)]],
    device const float*   part_ml    [[buffer(2)]],
    device uchar*         Ob         [[buffer(3)]],
    constant tc_attn_decode_params& P [[buffer(4)]],
    device const float*   gate       [[buffer(5)]],
    uint2  tgp  [[threadgroup_position_in_grid]],
    uint   tid  [[thread_index_in_threadgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]])
{
    constexpr uint NSG = D / 32;
    threadgroup float red[NSG];
    threadgroup float es[D];
    threadgroup float ls[D];

    const uint m = tgp.x, h = tgp.y;
    const int  L = ctx_lens[m];
    const uint ns = ((uint)L + P.S - 1u) / P.S;
    const ulong base = ((ulong)m * P.Hq + h) * (ulong)P.ns_max;
    device const float* ml = part_ml + 2 * base;
    device const float* pa = part_acc + base * D;

    /* max over splits: thread-strided, butterfly, then simdgroup order */
    float v = tcgr_as_float(0xFF800000u);
    for (uint s = tid; s < ns; s += D) v = tcgr_fmax(v, ml[2 * s]);
    v = tcgr_simd_butterfly_max(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = tcgr_as_float(0xFF800000u);
    for (uint i = 0; i < NSG; ++i) mx = tcgr_fmax(mx, red[i]);

    /* fold splits in split order */
    const uint d = tid;
    float num = 0.0f, den = 0.0f;
    for (uint c = 0; c < ns; c += D) {
        const uint cnt = min((uint)D, ns - c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < cnt) {
            es[tid] = tcgr_exp(tcgr_sub(ml[2 * (c + tid)], mx));
            ls[tid] = ml[2 * (c + tid) + 1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < cnt; ++i) {
            den = tcgr_fma(es[i], ls[i], den);
            num = tcgr_fma(es[i], pa[(ulong)(c + i) * D + d], num);
        }
    }
    const ulong o = ((ulong)m * P.Hq + h) * D + d;
    float y = tcgr_div(num, den);
    if (P.has_gate) y = tcgr_mul(y, tcgr_sigmoid(gate[o]));
    if (OF == 0) ((device ushort*)Ob)[o] = tcgr_f32_to_bf16_rne(y);
    else         ((device float*)Ob)[o] = y;
}

/* --------------------------------------------------------- probe kernel */

/* Primitive probe for the gates. For each i, with a = x[i], b = w[i], c = u[i]:
 *   out[8i+0] = exp(a)      out[8i+1] = a / b     out[8i+2] = fma(a, b, c)
 *   out[8i+3] = a + b       out[8i+4] = a * b     out[8i+5] = a - b
 *   out[8i+6] = fmax(a, b)  out[8i+7] = f32(bf16_rne(a * b))
 * using the op's helpers, so the CPU can compare every primitive bitwise,
 * including denormal (flush-to-zero) behaviour. */
kernel void tc_georefine_probe(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device const float* u   [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant uint&      n   [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const float a = x[i], b = w[i], c = u[i];
    device float* o = out + 8ul * i;
    o[0] = tcgr_exp(a);
    o[1] = tcgr_div(a, b);
    o[2] = tcgr_fma(a, b, c);
    o[3] = tcgr_add(a, b);
    o[4] = tcgr_mul(a, b);
    o[5] = tcgr_sub(a, b);
    o[6] = tcgr_fmax(a, b);
    o[7] = tcgr_bf16_to_f32(tcgr_f32_to_bf16_rne(tcgr_mul(a, b)));
}

#define TC_AD_INST(D, FMT, GM, QF, ORD, NAME)                                     \
    template [[host_name(NAME)]] kernel void tc_attn_decode_split<D, FMT, GM, QF, ORD>( \
        device const uchar*, device const uchar*, device const uchar*,           \
        device const int*, device const int*, device const int*,                  \
        device float*, device float*, constant tc_attn_decode_params&,            \
        uint3, uint, uint, uint);

/* name: tc_attn_decode_split_<kv>_q<bf16|f32>_d<D>_g<GM>[_xor]; the host
 * picks the smallest GM >= heads per threadgroup (GM only sizes threadgroup
 * memory and unrolling; the arithmetic of a head does not depend on it).
 * f32 Q stops at GM 8 (threadgroup memory). _xor is the legacy score order,
 * bf16 Q with bf16/q8_0 KV only. */
#define TC_AD_INST_D(D)                                                                     \
    TC_AD_INST(D, 0, 4, 0, 0, "tc_attn_decode_split_bf16_qbf16_d" #D "_g4")                 \
    TC_AD_INST(D, 0, 8, 0, 0, "tc_attn_decode_split_bf16_qbf16_d" #D "_g8")                 \
    TC_AD_INST(D, 0, 16, 0, 0, "tc_attn_decode_split_bf16_qbf16_d" #D "_g16")               \
    TC_AD_INST(D, 1, 4, 0, 0, "tc_attn_decode_split_q8_0_qbf16_d" #D "_g4")                 \
    TC_AD_INST(D, 1, 8, 0, 0, "tc_attn_decode_split_q8_0_qbf16_d" #D "_g8")                 \
    TC_AD_INST(D, 1, 16, 0, 0, "tc_attn_decode_split_q8_0_qbf16_d" #D "_g16")               \
    TC_AD_INST(D, 2, 4, 0, 0, "tc_attn_decode_split_f16_qbf16_d" #D "_g4")                  \
    TC_AD_INST(D, 2, 8, 0, 0, "tc_attn_decode_split_f16_qbf16_d" #D "_g8")                  \
    TC_AD_INST(D, 2, 16, 0, 0, "tc_attn_decode_split_f16_qbf16_d" #D "_g16")                \
    TC_AD_INST(D, 0, 4, 1, 0, "tc_attn_decode_split_bf16_qf32_d" #D "_g4")                  \
    TC_AD_INST(D, 0, 8, 1, 0, "tc_attn_decode_split_bf16_qf32_d" #D "_g8")                  \
    TC_AD_INST(D, 1, 4, 1, 0, "tc_attn_decode_split_q8_0_qf32_d" #D "_g4")                  \
    TC_AD_INST(D, 1, 8, 1, 0, "tc_attn_decode_split_q8_0_qf32_d" #D "_g8")                  \
    TC_AD_INST(D, 2, 4, 1, 0, "tc_attn_decode_split_f16_qf32_d" #D "_g4")                   \
    TC_AD_INST(D, 2, 8, 1, 0, "tc_attn_decode_split_f16_qf32_d" #D "_g8")                   \
    TC_AD_INST(D, 0, 4, 0, 1, "tc_attn_decode_split_bf16_qbf16_d" #D "_g4_xor")             \
    TC_AD_INST(D, 0, 8, 0, 1, "tc_attn_decode_split_bf16_qbf16_d" #D "_g8_xor")             \
    TC_AD_INST(D, 0, 16, 0, 1, "tc_attn_decode_split_bf16_qbf16_d" #D "_g16_xor")           \
    TC_AD_INST(D, 1, 4, 0, 1, "tc_attn_decode_split_q8_0_qbf16_d" #D "_g4_xor")             \
    TC_AD_INST(D, 1, 8, 0, 1, "tc_attn_decode_split_q8_0_qbf16_d" #D "_g8_xor")             \
    TC_AD_INST(D, 1, 16, 0, 1, "tc_attn_decode_split_q8_0_qbf16_d" #D "_g16_xor")

TC_AD_INST_D(256)
TC_AD_INST_D(128)

#define TC_AD_COMB(D, OF, NAME)                                                           \
    template [[host_name(NAME)]] kernel void tc_attn_decode_combine<D, OF>(               \
        device const int*, device const float*, device const float*, device uchar*,       \
        constant tc_attn_decode_params&, device const float*, uint2, uint, uint, uint);

TC_AD_COMB(256, 0, "tc_attn_decode_combine_obf16_d256")
TC_AD_COMB(256, 1, "tc_attn_decode_combine_of32_d256")
TC_AD_COMB(128, 0, "tc_attn_decode_combine_obf16_d128")
TC_AD_COMB(128, 1, "tc_attn_decode_combine_of32_d128")
