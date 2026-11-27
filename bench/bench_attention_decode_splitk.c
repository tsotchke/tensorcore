/*
 * Microbenchmark for tc_attention_decode_splitk: one attention layer's decode
 * step (M query rows) vs context length, bf16 and q8_0 KV.
 *
 * Reports the median wall time of a synchronous call (encode + commit + wait,
 * so a fixed submission overhead is included) and the slope per 1k context
 * tokens between the two longest contexts, which cancels that overhead.
 *
 *   bench_attention_decode_splitk [max_ctx=131072] [iters=20] [split_tokens=256]
 *
 *   TC_AD_BENCH_ORDER=1   legacy xor-butterfly score order (default 0, the
 *                         certified one-thread-per-key order)
 *   TC_AD_BENCH_KV=bf16,q8_0,f16 (subset, comma separated; default bf16,q8_0)
 *   TC_AD_BENCH_QF32=1    f32 Q and f32 O (the native qLLM engine's I/O)
 *   TC_AD_BENCH_HQ=16     only this q-head count (default 16 and 24)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tensorcore/tensorcore.h"
#include "tensorcore/attention_decode.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static int cmp_d(const void* a, const void* b) {
    const double x = *(const double*)a, y = *(const double*)b;
    return x < y ? -1 : x > y;
}
static uint64_t rs = 88172645463325252ull;
static uint32_t xr(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)rs; }

int main(int argc, char** argv) {
    const int max_ctx = argc > 1 ? atoi(argv[1]) : 131072;
    const int iters = argc > 2 ? atoi(argv[2]) : 20;
    const int split = argc > 3 ? atoi(argv[3]) : 256;
    tc_context* ctx = NULL;
    tc_status_t s = tc_init(&ctx);
    if (s != TC_OK && s != TC_ERR_ALREADY_INITIALIZED) { fprintf(stderr, "tc_init: %s\n", tc_status_string(s)); return 1; }

    const int Ls[] = {128, 1024, 4096, 16384, 65536, 131072, 262144};
    const int nL = (int)(sizeof(Ls) / sizeof(Ls[0]));
    int Hqs[2] = {16, 24}, nH = 2;
    const int Ms[] = {1, 8};
    tc_kv_format_t fmts[3] = {TC_KV_BF16, TC_KV_Q8_0, TC_KV_F16};
    int nF = 2;
    const char* ev = getenv("TC_AD_BENCH_KV");
    if (ev) {
        nF = 0;
        char tmp[64];
        snprintf(tmp, sizeof(tmp), "%s", ev);
        for (char* t = strtok(tmp, ","); t && nF < 3; t = strtok(NULL, ",")) {
            if (!strcmp(t, "bf16")) fmts[nF++] = TC_KV_BF16;
            else if (!strcmp(t, "q8_0")) fmts[nF++] = TC_KV_Q8_0;
            else if (!strcmp(t, "f16")) fmts[nF++] = TC_KV_F16;
        }
    }
    if (getenv("TC_AD_BENCH_HQ")) { Hqs[0] = atoi(getenv("TC_AD_BENCH_HQ")); nH = 1; }
    const int order = getenv("TC_AD_BENCH_ORDER") ? atoi(getenv("TC_AD_BENCH_ORDER")) : 0;
    const int qf32 = getenv("TC_AD_BENCH_QF32") ? atoi(getenv("TC_AD_BENCH_QF32")) : 0;
    const int qes = qf32 ? 4 : 2;
    const int D = 256, Hkv = 2, bs = 16;

    printf("# split_tokens=%d block_size=16 head_dim=256 kv_heads=2 order=%s io=%s; median of %d synchronous calls\n",
           split, order ? "xor" : "lane_per_key", qf32 ? "f32" : "bf16", iters);
    printf("%-5s %-4s %-2s %8s %12s %14s\n", "kv", "Hq", "M", "ctx", "us/call", "us/1k-ctx");
    for (int fi = 0; fi < nF; ++fi)
        for (int hi = 0; hi < nH; ++hi)
            for (int mi = 0; mi < 2; ++mi) {
                const int Hq = Hqs[hi], M = Ms[mi];
                double t_prev = 0; int L_prev = 0;
                for (int li = 0; li < nL; ++li) {
                    const int L0 = Ls[li];
                    if (L0 > max_ctx) break;
                    const int Lmax = L0 + M - 1;
                    tc_attention_decode_desc d;
                    memset(&d, 0, sizeof(d));
                    d.num_rows = M; d.num_q_heads = Hq; d.num_kv_heads = Hkv; d.head_dim = D;
                    d.block_size = bs; d.max_blocks_per_seq = (Lmax + bs - 1) / bs;
                    d.split_tokens = split; d.max_ctx_len = Lmax; d.kv_format = fmts[fi];
                    d.softmax_scale = 0.0625f;
                    d.score_order = (tc_attn_score_order_t)order;
                    d.q_format = d.o_format = qf32 ? TC_ATTN_IO_F32 : TC_ATTN_IO_BF16;
                    const size_t rowb = tc_attention_decode_kv_row_bytes(&d);
                    const size_t kvb = (size_t)d.max_blocks_per_seq * bs * Hkv * rowb;
                    tc_buffer *Q, *K, *V, *BT, *CL, *O, *WS;
                    if (tc_buffer_alloc(ctx, (size_t)M * Hq * D * qes, &Q) != TC_OK ||
                        tc_buffer_alloc(ctx, kvb, &K) != TC_OK || tc_buffer_alloc(ctx, kvb, &V) != TC_OK ||
                        tc_buffer_alloc(ctx, (size_t)d.max_blocks_per_seq * 4, &BT) != TC_OK ||
                        tc_buffer_alloc(ctx, (size_t)M * 4, &CL) != TC_OK ||
                        tc_buffer_alloc(ctx, (size_t)M * Hq * D * qes, &O) != TC_OK ||
                        tc_buffer_alloc(ctx, tc_attention_decode_splitk_workspace_bytes(&d), &WS) != TC_OK) {
                        fprintf(stderr, "alloc failed at ctx %d\n", L0); return 1;
                    }
                    uint16_t* q; tc_buffer_map(Q, (void**)&q);
                    for (int i = 0; i < M * Hq * D; ++i) {
                        const uint16_t b = (uint16_t)(0x3C00u + (xr() & 0x7Fu)) ^ (uint16_t)((xr() & 1u) << 15);
                        if (qf32) { const uint32_t u = (uint32_t)b << 16; memcpy((float*)q + i, &u, 4); }
                        else q[i] = b;
                    }
                    uint8_t* kp; tc_buffer_map(K, (void**)&kp);
                    uint8_t* vp; tc_buffer_map(V, (void**)&vp);
                    if (fmts[fi] == TC_KV_BF16 || fmts[fi] == TC_KV_F16) {
                        /* the bf16 bit patterns used are 1.0..2.0 magnitudes; as f16 bits
                         * 0x3C00+ are 1.0..1.25: finite either way */
                        uint16_t* k16 = (uint16_t*)kp; uint16_t* v16 = (uint16_t*)vp;
                        for (size_t i = 0; i < kvb / 2; ++i) {
                            k16[i] = (uint16_t)(0x3C00u + (xr() & 0xFFu)) ^ (uint16_t)((xr() & 1u) << 15);
                            v16[i] = (uint16_t)(0x3C00u + (xr() & 0xFFu)) ^ (uint16_t)((xr() & 1u) << 15);
                        }
                    } else {
                        for (size_t i = 0; i < kvb; ++i) { kp[i] = (uint8_t)xr(); vp[i] = (uint8_t)xr(); }
                        for (size_t b = 0; b < kvb / 34; ++b) {
                            const uint16_t dh = 0x2000u;
                            memcpy(kp + 34 * b, &dh, 2); memcpy(vp + 34 * b, &dh, 2);
                        }
                    }
                    int32_t* bt; tc_buffer_map(BT, (void**)&bt);
                    for (int b = 0; b < d.max_blocks_per_seq; ++b) bt[b] = b;
                    int32_t* cl; tc_buffer_map(CL, (void**)&cl);
                    for (int m = 0; m < M; ++m) cl[m] = L0 + m;

                    double* ts = (double*)malloc(sizeof(double) * iters);
                    for (int w = 0; w < 3; ++w)
                        tc_attention_decode_splitk(ctx, &d, Q, K, V, BT, NULL, CL, O, WS);
                    for (int it = 0; it < iters; ++it) {
                        const double t0 = now_s();
                        s = tc_attention_decode_splitk(ctx, &d, Q, K, V, BT, NULL, CL, O, WS);
                        ts[it] = now_s() - t0;
                        if (s != TC_OK) { fprintf(stderr, "call: %s\n", tc_status_string(s)); return 1; }
                    }
                    qsort(ts, iters, sizeof(double), cmp_d);
                    const double us = 1e6 * ts[iters / 2];
                    double slope = 0;
                    if (L_prev) slope = (us - t_prev) / ((double)(L0 - L_prev) / 1024.0);
                    printf("%-5s %-4d %-2d %8d %12.1f %14.2f\n",
                           fmts[fi] == TC_KV_BF16 ? "bf16" : fmts[fi] == TC_KV_Q8_0 ? "q8_0" : "f16",
                           Hq, M, L0, us, slope);
                    fflush(stdout);
                    t_prev = us; L_prev = L0;
                    free(ts);
                    tc_buffer_free(ctx, Q); tc_buffer_free(ctx, K); tc_buffer_free(ctx, V);
                    tc_buffer_free(ctx, BT); tc_buffer_free(ctx, CL); tc_buffer_free(ctx, O); tc_buffer_free(ctx, WS);
                }
            }
    return 0;
}
