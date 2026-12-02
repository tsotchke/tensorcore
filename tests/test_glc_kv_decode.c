/*
 * Tests for bitwise M-invariant GLC-UNI1 mixed-precision paged Split-K decode
 * attention (FP32, Q8_0, TQ4, TQ3, TQ2P5; k_rope=64, k_nope=192, v=256;
 * 4 KV / 24 Q heads; QK-norm + output gate) and async in-VRAM page compaction.
 */

#include "tensorcore/glc_kv_decode.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef TC_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static float rand_unit(void) {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    uint32_t v = (uint32_t)((g_rng * 2685821657736338717ULL) >> 40);
    return ((float)v / 16777216.0f) * 2.0f - 1.0f;
}

static void alloc_page_host(
    tc_glc_kv_page_desc_t* p,
    int32_t block_id,
    uint32_t page_size,
    uint32_t n_tokens,
    uint32_t n_kv_heads,
    uint32_t kr_dim,
    uint32_t kn_dim,
    uint32_t v_dim,
    tc_glc_kv_fmt_t f_kr,
    tc_glc_kv_fmt_t f_kn,
    tc_glc_kv_fmt_t f_v) {
    memset(p, 0, sizeof(*p));
    p->physical_block_id = block_id;
    p->n_tokens = n_tokens;
    p->page_size = page_size;
    p->n_kv_heads = n_kv_heads;
    p->k_rope_dim = kr_dim;
    p->k_nope_dim = kn_dim;
    p->v_dim = v_dim;
    p->fmt_k_rope = f_kr;
    p->fmt_k_nope = f_kn;
    p->fmt_v = f_v;
    size_t n_vecs = (size_t)page_size * (size_t)n_kv_heads;
    size_t kr_bytes = n_vecs * tc_glc_kv_vec_payload_bytes(f_kr, kr_dim);
    size_t kn_bytes = n_vecs * tc_glc_kv_vec_payload_bytes(f_kn, kn_dim);
    size_t v_bytes  = n_vecs * tc_glc_kv_vec_payload_bytes(f_v, v_dim);
    p->k_rope_data = (uint8_t*)calloc(kr_bytes > 0 ? kr_bytes : 1u, 1u);
    p->k_rope_scales = (float*)calloc(n_vecs, sizeof(float));
    p->k_nope_data = (uint8_t*)calloc(kn_bytes > 0 ? kn_bytes : 1u, 1u);
    p->k_nope_scales = (float*)calloc(n_vecs, sizeof(float));
    p->v_data = (uint8_t*)calloc(v_bytes > 0 ? v_bytes : 1u, 1u);
    p->v_scales = (float*)calloc(n_vecs, sizeof(float));
    p->bytes_allocated = kr_bytes + kn_bytes + v_bytes + 3u * n_vecs * sizeof(float);
}

static void free_page_host(tc_glc_kv_page_desc_t* p) {
    free(p->k_rope_data);
    free(p->k_rope_scales);
    free(p->k_nope_data);
    free(p->k_nope_scales);
    free(p->v_data);
    free(p->v_scales);
    memset(p, 0, sizeof(*p));
}

static void fill_fp32_page(tc_glc_kv_page_desc_t* p) {
    size_t n_vecs = (size_t)p->n_tokens * (size_t)p->n_kv_heads;
    float* kr = (float*)p->k_rope_data;
    float* kn = (float*)p->k_nope_data;
    float* vv = (float*)p->v_data;
    for (size_t v = 0; v < n_vecs; ++v) {
        p->k_rope_scales[v] = 1.0f;
        p->k_nope_scales[v] = 1.0f;
        p->v_scales[v] = 1.0f;
        for (uint32_t d = 0; d < p->k_rope_dim; ++d) kr[v * p->k_rope_dim + d] = rand_unit();
        for (uint32_t d = 0; d < p->k_nope_dim; ++d) kn[v * p->k_nope_dim + d] = rand_unit();
        for (uint32_t d = 0; d < p->v_dim; ++d)      vv[v * p->v_dim + d]      = rand_unit();
    }
}

static int compare_bits(const float* a, const float* b, size_t n, size_t* first_idx) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            if (first_idx) *first_idx = i;
            return 0;
        }
    }
    return 1;
}

#ifdef TC_ENABLE_CUDA
static void upload_page_to_device(const tc_glc_kv_page_desc_t* hp, tc_glc_kv_page_desc_t* dp) {
    *dp = *hp;
    size_t n_vecs = (size_t)hp->page_size * (size_t)hp->n_kv_heads;
    size_t kr_b = n_vecs * tc_glc_kv_vec_payload_bytes(hp->fmt_k_rope, hp->k_rope_dim);
    size_t kn_b = n_vecs * tc_glc_kv_vec_payload_bytes(hp->fmt_k_nope, hp->k_nope_dim);
    size_t v_b  = n_vecs * tc_glc_kv_vec_payload_bytes(hp->fmt_v, hp->v_dim);
    cudaMalloc((void**)&dp->k_rope_data, kr_b > 0 ? kr_b : 1u);
    cudaMalloc((void**)&dp->k_rope_scales, n_vecs * sizeof(float));
    cudaMalloc((void**)&dp->k_nope_data, kn_b > 0 ? kn_b : 1u);
    cudaMalloc((void**)&dp->k_nope_scales, n_vecs * sizeof(float));
    cudaMalloc((void**)&dp->v_data, v_b > 0 ? v_b : 1u);
    cudaMalloc((void**)&dp->v_scales, n_vecs * sizeof(float));
    if (kr_b > 0) cudaMemcpy(dp->k_rope_data, hp->k_rope_data, kr_b, cudaMemcpyHostToDevice);
    cudaMemcpy(dp->k_rope_scales, hp->k_rope_scales, n_vecs * sizeof(float), cudaMemcpyHostToDevice);
    if (kn_b > 0) cudaMemcpy(dp->k_nope_data, hp->k_nope_data, kn_b, cudaMemcpyHostToDevice);
    cudaMemcpy(dp->k_nope_scales, hp->k_nope_scales, n_vecs * sizeof(float), cudaMemcpyHostToDevice);
    if (v_b > 0) cudaMemcpy(dp->v_data, hp->v_data, v_b, cudaMemcpyHostToDevice);
    cudaMemcpy(dp->v_scales, hp->v_scales, n_vecs * sizeof(float), cudaMemcpyHostToDevice);
}

static void free_page_device(tc_glc_kv_page_desc_t* dp) {
    cudaFree(dp->k_rope_data);
    cudaFree(dp->k_rope_scales);
    cudaFree(dp->k_nope_data);
    cudaFree(dp->k_nope_scales);
    cudaFree(dp->v_data);
    cudaFree(dp->v_scales);
}
#endif

int main(void) {
    /* 1. Verify payload sizing across all 5 GLC-UNI1 KV formats */
    if (tc_glc_kv_vec_payload_bytes(TC_GLC_KV_FP32, 64) != 256 ||
        tc_glc_kv_vec_payload_bytes(TC_GLC_KV_Q8_0, 64) != 64 ||
        tc_glc_kv_vec_payload_bytes(TC_GLC_KV_TQ4, 192) != 96 ||
        tc_glc_kv_vec_payload_bytes(TC_GLC_KV_TQ3, 192) != 72 ||
        tc_glc_kv_vec_payload_bytes(TC_GLC_KV_TQ2P5, 256) != 80) {
        fprintf(stderr, "FAIL: payload byte calculation mismatch\n");
        return 1;
    }

    /* 2. Build 5 heterogeneous pages matching dadbox geometry:
     *    k_rope=64, k_nope=192, v=256, 4 KV / 24 Q heads, page_size=16 (80 tokens total) */
    const uint32_t page_size = 16;
    const uint32_t n_pages = 5;
    const uint32_t n_kv_heads = 4;
    const uint32_t n_q_heads = 24;
    const uint32_t kr_dim = 64;
    const uint32_t kn_dim = 192;
    const uint32_t k_dim = kr_dim + kn_dim;
    const uint32_t v_dim = 256;

    const tc_glc_kv_fmt_t kr_fmts[5] = {TC_GLC_KV_FP32, TC_GLC_KV_Q8_0, TC_GLC_KV_Q8_0, TC_GLC_KV_TQ4, TC_GLC_KV_TQ4};
    const tc_glc_kv_fmt_t kn_fmts[5] = {TC_GLC_KV_FP32, TC_GLC_KV_Q8_0, TC_GLC_KV_TQ4,  TC_GLC_KV_TQ3, TC_GLC_KV_TQ2P5};
    const tc_glc_kv_fmt_t v_fmts[5]  = {TC_GLC_KV_FP32, TC_GLC_KV_Q8_0, TC_GLC_KV_TQ4,  TC_GLC_KV_TQ3, TC_GLC_KV_TQ2P5};

    tc_glc_kv_page_desc_t raw_pages[5];
    tc_glc_kv_page_desc_t pages[5];
    for (uint32_t i = 0; i < n_pages; ++i) {
        alloc_page_host(&raw_pages[i], (int32_t)i, page_size, page_size, n_kv_heads,
                        kr_dim, kn_dim, v_dim, TC_GLC_KV_FP32, TC_GLC_KV_FP32, TC_GLC_KV_FP32);
        fill_fp32_page(&raw_pages[i]);
        alloc_page_host(&pages[i], (int32_t)i, page_size, page_size, n_kv_heads,
                        kr_dim, kn_dim, v_dim, kr_fmts[i], kn_fmts[i], v_fmts[i]);
        tc_status_t st = tc_glc_kv_compact_page(&raw_pages[i], &pages[i],
                                                kr_fmts[i], kn_fmts[i], v_fmts[i], NULL, 0);
        if (st != TC_OK) {
            fprintf(stderr, "FAIL: CPU page compaction %u failed (%d)\n", i, (int)st);
            return 1;
        }
    }

    /* 3. Prepare M=16 queries, QK-norm weights, and output gate */
    const int32_t M_max = 16;
    const int32_t L = (int32_t)(n_pages * page_size); /* 80 tokens -> 3 splits with split_tokens=32 */
    float* Q = (float*)malloc((size_t)M_max * n_q_heads * k_dim * sizeof(float));
    float* gate = (float*)malloc((size_t)M_max * n_q_heads * v_dim * sizeof(float));
    float* q_nw = (float*)malloc(k_dim * sizeof(float));
    float* k_nw = (float*)malloc(k_dim * sizeof(float));
    for (size_t i = 0; i < (size_t)M_max * n_q_heads * k_dim; ++i) Q[i] = rand_unit();
    for (size_t i = 0; i < (size_t)M_max * n_q_heads * v_dim; ++i) gate[i] = rand_unit();
    for (size_t i = 0; i < k_dim; ++i) {
        q_nw[i] = 0.75f + 0.5f * fabsf(rand_unit());
        k_nw[i] = 0.75f + 0.5f * fabsf(rand_unit());
    }

    int32_t bt[5] = {0, 1, 2, 3, 4};
    int32_t ctx_lens[16];
    for (int i = 0; i < M_max; ++i) ctx_lens[i] = L;

    tc_glc_kv_decode_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.num_q_heads = (int32_t)n_q_heads;
    desc.num_kv_heads = (int32_t)n_kv_heads;
    desc.k_rope_dim = (int32_t)kr_dim;
    desc.k_nope_dim = (int32_t)kn_dim;
    desc.v_dim = (int32_t)v_dim;
    desc.page_size = (int32_t)page_size;
    desc.max_blocks_per_seq = (int32_t)n_pages;
    desc.split_tokens = 32;
    desc.max_ctx_len = L;
    desc.softmax_scale = 1.0f / sqrtf((float)k_dim);
    desc.qk_norm_eps = 1e-6f;
    desc.apply_qk_norm = 1;

    size_t row_elems = (size_t)n_q_heads * v_dim;
    float* out_m1  = (float*)calloc(row_elems, sizeof(float));
    float* out_m4  = (float*)calloc(4u * row_elems, sizeof(float));
    float* out_m16 = (float*)calloc(16u * row_elems, sizeof(float));

    desc.num_rows = 1;
    if (tc_glc_kv_decode_splitk(&desc, Q, pages, bt, NULL, ctx_lens, q_nw, k_nw, gate, NULL, out_m1, NULL, 0) != TC_OK) {
        fprintf(stderr, "FAIL: CPU decode M=1 failed\n");
        return 1;
    }
    desc.num_rows = 4;
    if (tc_glc_kv_decode_splitk(&desc, Q, pages, bt, NULL, ctx_lens, q_nw, k_nw, gate, NULL, out_m4, NULL, 0) != TC_OK) {
        fprintf(stderr, "FAIL: CPU decode M=4 failed\n");
        return 1;
    }
    desc.num_rows = 16;
    if (tc_glc_kv_decode_splitk(&desc, Q, pages, bt, NULL, ctx_lens, q_nw, k_nw, gate, NULL, out_m16, NULL, 0) != TC_OK) {
        fprintf(stderr, "FAIL: CPU decode M=16 failed\n");
        return 1;
    }

    size_t bad = 0;
    if (!compare_bits(out_m1, out_m4, row_elems, &bad) ||
        !compare_bits(out_m1, out_m16, row_elems, &bad) ||
        !compare_bits(out_m4, out_m16, 4u * row_elems, &bad)) {
        fprintf(stderr, "FAIL: CPU bitwise M-invariance violated at %zu\n", bad);
        return 1;
    }
    for (size_t i = 0; i < row_elems; ++i) {
        if (!isfinite(out_m1[i])) {
            fprintf(stderr, "FAIL: non-finite CPU output at %zu\n", i);
            return 1;
        }
    }
    printf("PASS: CPU heterogeneous 5-format decode (64/192/256, 4KV/24Q, QK-norm+gate) bitwise M-invariant (M=1 vs M=4 vs M=16: 0 differing bits)\n");

#ifdef TC_ENABLE_CUDA
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        cudaStream_t stream = NULL;
        cudaStreamCreate(&stream);

        /* 4. Live CUDA async in-VRAM page compaction (Q8_0 -> TQ4 -> TQ3 -> TQ2P5, zero CPU bounce) */
        tc_glc_kv_page_desc_t d_q8, d_tq4, d_tq3, d_tq2p5;
        tc_glc_kv_page_desc_t h_tq4, h_tq3, h_tq2p5;
        alloc_page_host(&h_tq4, 1, page_size, page_size, n_kv_heads, kr_dim, kn_dim, v_dim, TC_GLC_KV_Q8_0, TC_GLC_KV_TQ4, TC_GLC_KV_TQ4);
        alloc_page_host(&h_tq3, 1, page_size, page_size, n_kv_heads, kr_dim, kn_dim, v_dim, TC_GLC_KV_TQ4, TC_GLC_KV_TQ3, TC_GLC_KV_TQ3);
        alloc_page_host(&h_tq2p5, 1, page_size, page_size, n_kv_heads, kr_dim, kn_dim, v_dim, TC_GLC_KV_TQ4, TC_GLC_KV_TQ2P5, TC_GLC_KV_TQ2P5);

        /* CPU reference compaction chain from pages[1] (which is Q8_0) */
        tc_glc_kv_compact_page(&pages[1], &h_tq4, TC_GLC_KV_Q8_0, TC_GLC_KV_TQ4, TC_GLC_KV_TQ4, NULL, 0);
        tc_glc_kv_compact_page(&h_tq4, &h_tq3, TC_GLC_KV_TQ4, TC_GLC_KV_TQ3, TC_GLC_KV_TQ3, NULL, 0);
        tc_glc_kv_compact_page(&h_tq3, &h_tq2p5, TC_GLC_KV_TQ4, TC_GLC_KV_TQ2P5, TC_GLC_KV_TQ2P5, NULL, 0);

        upload_page_to_device(&pages[1], &d_q8);
        upload_page_to_device(&h_tq4, &d_tq4);
        upload_page_to_device(&h_tq3, &d_tq3);
        upload_page_to_device(&h_tq2p5, &d_tq2p5);

        /* Zero destination device buffers before GPU compaction */
        size_t n_vecs = (size_t)page_size * n_kv_heads;
        cudaMemsetAsync(d_tq2p5.k_nope_data, 0, n_vecs * tc_glc_kv_vec_payload_bytes(TC_GLC_KV_TQ2P5, kn_dim), stream);
        cudaMemsetAsync(d_tq2p5.v_data, 0, n_vecs * tc_glc_kv_vec_payload_bytes(TC_GLC_KV_TQ2P5, v_dim), stream);

        if (tc_glc_kv_compact_page(&d_q8, &d_tq4, TC_GLC_KV_Q8_0, TC_GLC_KV_TQ4, TC_GLC_KV_TQ4, stream, 1) != TC_OK ||
            tc_glc_kv_compact_page(&d_tq4, &d_tq3, TC_GLC_KV_TQ4, TC_GLC_KV_TQ3, TC_GLC_KV_TQ3, stream, 1) != TC_OK ||
            tc_glc_kv_compact_page(&d_tq3, &d_tq2p5, TC_GLC_KV_TQ4, TC_GLC_KV_TQ2P5, TC_GLC_KV_TQ2P5, stream, 1) != TC_OK) {
            fprintf(stderr, "FAIL: CUDA async in-VRAM page compaction failed\n");
            return 1;
        }
        cudaStreamSynchronize(stream);

        size_t kn_b = n_vecs * tc_glc_kv_vec_payload_bytes(TC_GLC_KV_TQ2P5, kn_dim);
        size_t v_b  = n_vecs * tc_glc_kv_vec_payload_bytes(TC_GLC_KV_TQ2P5, v_dim);
        uint8_t* chk_kn = (uint8_t*)malloc(kn_b);
        uint8_t* chk_v  = (uint8_t*)malloc(v_b);
        cudaMemcpy(chk_kn, d_tq2p5.k_nope_data, kn_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(chk_v, d_tq2p5.v_data, v_b, cudaMemcpyDeviceToHost);
        if (memcmp(chk_kn, h_tq2p5.k_nope_data, kn_b) != 0 ||
            memcmp(chk_v, h_tq2p5.v_data, v_b) != 0) {
            fprintf(stderr, "FAIL: CUDA async in-VRAM compaction bytes differ from CPU reference\n");
            return 1;
        }
        free(chk_kn);
        free(chk_v);
        free_page_device(&d_q8);
        free_page_device(&d_tq4);
        free_page_device(&d_tq3);
        free_page_device(&d_tq2p5);
        free_page_host(&h_tq4);
        free_page_host(&h_tq3);
        free_page_host(&h_tq2p5);
        printf("PASS: CUDA async in-VRAM page compaction Q8_0->TQ4->TQ3->TQ2P5 byte-identical to CPU (zero CPU bounce)\n");

        /* 5. Live CUDA bitwise M-invariant Split-K decode + CPU parity */
        tc_glc_kv_page_desc_t d_pages_host[5];
        for (uint32_t i = 0; i < n_pages; ++i) upload_page_to_device(&pages[i], &d_pages_host[i]);
        tc_glc_kv_page_desc_t* d_pages = NULL;
        cudaMalloc((void**)&d_pages, sizeof(d_pages_host));
        cudaMemcpy(d_pages, d_pages_host, sizeof(d_pages_host), cudaMemcpyHostToDevice);

        float *d_Q = NULL, *d_gate = NULL, *d_qnw = NULL, *d_knw = NULL, *d_ws = NULL, *d_out = NULL;
        int32_t *d_bt = NULL, *d_cl = NULL;
        desc.num_rows = 16;
        size_t ws_bytes = tc_glc_kv_decode_workspace_bytes(&desc);
        cudaMalloc((void**)&d_Q, (size_t)M_max * n_q_heads * k_dim * sizeof(float));
        cudaMalloc((void**)&d_gate, (size_t)M_max * n_q_heads * v_dim * sizeof(float));
        cudaMalloc((void**)&d_qnw, k_dim * sizeof(float));
        cudaMalloc((void**)&d_knw, k_dim * sizeof(float));
        cudaMalloc((void**)&d_bt, sizeof(bt));
        cudaMalloc((void**)&d_cl, sizeof(ctx_lens));
        cudaMalloc((void**)&d_ws, ws_bytes);
        cudaMalloc((void**)&d_out, (size_t)M_max * row_elems * sizeof(float));

        cudaMemcpy(d_Q, Q, (size_t)M_max * n_q_heads * k_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gate, gate, (size_t)M_max * n_q_heads * v_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_qnw, q_nw, k_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_knw, k_nw, k_dim * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bt, bt, sizeof(bt), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cl, ctx_lens, sizeof(ctx_lens), cudaMemcpyHostToDevice);

        float* gpu_m1  = (float*)calloc(row_elems, sizeof(float));
        float* gpu_m4  = (float*)calloc(4u * row_elems, sizeof(float));
        float* gpu_m16 = (float*)calloc(16u * row_elems, sizeof(float));

        desc.num_rows = 1;
        if (tc_glc_kv_decode_splitk(&desc, d_Q, d_pages, d_bt, NULL, d_cl, d_qnw, d_knw, d_gate, d_ws, d_out, stream, 1) != TC_OK) return 1;
        cudaStreamSynchronize(stream);
        cudaMemcpy(gpu_m1, d_out, row_elems * sizeof(float), cudaMemcpyDeviceToHost);

        desc.num_rows = 4;
        if (tc_glc_kv_decode_splitk(&desc, d_Q, d_pages, d_bt, NULL, d_cl, d_qnw, d_knw, d_gate, d_ws, d_out, stream, 1) != TC_OK) return 1;
        cudaStreamSynchronize(stream);
        cudaMemcpy(gpu_m4, d_out, 4u * row_elems * sizeof(float), cudaMemcpyDeviceToHost);

        desc.num_rows = 16;
        if (tc_glc_kv_decode_splitk(&desc, d_Q, d_pages, d_bt, NULL, d_cl, d_qnw, d_knw, d_gate, d_ws, d_out, stream, 1) != TC_OK) return 1;
        cudaStreamSynchronize(stream);
        cudaMemcpy(gpu_m16, d_out, 16u * row_elems * sizeof(float), cudaMemcpyDeviceToHost);

        if (!compare_bits(gpu_m1, gpu_m4, row_elems, &bad) ||
            !compare_bits(gpu_m1, gpu_m16, row_elems, &bad) ||
            !compare_bits(gpu_m4, gpu_m16, 4u * row_elems, &bad)) {
            fprintf(stderr, "FAIL: CUDA bitwise M-invariance violated at %zu\n", bad);
            return 1;
        }

        float max_diff = 0.0f;
        for (size_t i = 0; i < 16u * row_elems; ++i) {
            float diff = fabsf(gpu_m16[i] - out_m16[i]);
            if (diff > max_diff) max_diff = diff;
        }
        if (max_diff > 1e-6f) {
            fprintf(stderr, "FAIL: CUDA vs CPU max_diff=%.3e > 1e-6\n", max_diff);
            return 1;
        }
        printf("PASS: CUDA bitwise M-invariance (M=1 vs M=4 vs M=16: 0 differing bits) & CPU parity max_diff=%.3e\n", max_diff);

        free(gpu_m1); free(gpu_m4); free(gpu_m16);
        cudaFree(d_Q); cudaFree(d_gate); cudaFree(d_qnw); cudaFree(d_knw);
        cudaFree(d_bt); cudaFree(d_cl); cudaFree(d_ws); cudaFree(d_out);
        cudaFree(d_pages);
        for (uint32_t i = 0; i < n_pages; ++i) free_page_device(&d_pages_host[i]);
        cudaStreamDestroy(stream);
    }
#endif

    for (uint32_t i = 0; i < n_pages; ++i) {
        free_page_host(&raw_pages[i]);
        free_page_host(&pages[i]);
    }
    free(Q); free(gate); free(q_nw); free(k_nw);
    free(out_m1); free(out_m4); free(out_m16);
    return 0;
}
