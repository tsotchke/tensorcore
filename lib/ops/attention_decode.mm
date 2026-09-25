/*
 * tensorcore - Metal host dispatch for tc_attention_decode_splitk.
 *
 * Two dispatches in one serial compute encoder: split (partials), then
 * combine (fixed split order, one bf16 rounding). The grid depends on
 * (M, Hkv, ceil(max_ctx_len / S)) only to place threadgroups; no arithmetic
 * reads it (see kernels/metal/attention_decode_splitk.metal).
 */

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "tensorcore/tensorcore.h"
#include "tensorcore/attention_decode.h"
#include "../core/internal.h"
#include "attention_decode_internal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>

namespace {

struct AttnDecodeParams {   /* must match tc_attn_decode_params in the .metal */
    uint32_t M, Hq, Hkv, G, bs, mbps, S, ns_max, has_row_seq;
    float    scale;
    uint32_t rpt, hpt, nparts, pad0;
    uint64_t sblk, stok, shead;
};
static_assert(sizeof(AttnDecodeParams) == 80, "params layout");
static_assert(offsetof(AttnDecodeParams, sblk) == 56, "params layout");

/* q heads per split threadgroup: balanced groups of up to 4 (or TC_AD_HPT;
 * 4 measured fastest on M2 Ultra against 2, 6 and 8). The
 * kernel is latency-bound, so more, smaller threadgroups win over K/V reuse;
 * like rpt this never changes a head's arithmetic. */
uint32_t heads_per_threadgroup(int G) {
    static const int forced = [] { const char* e = getenv("TC_AD_HPT"); return e ? atoi(e) : 0; }();
    int hpt = forced > 0 ? forced : 4;
    if (hpt > 16) hpt = 16;
    if (G <= hpt) return (uint32_t)G;
    const int nparts = (G + hpt - 1) / hpt;
    return (uint32_t)((G + nparts - 1) / nparts);   /* balanced parts */
}

/* Rows per split threadgroup. Grouping never changes a row's arithmetic
 * (gate G2 compares every row against its own M=1 call); it only trades
 * grid parallelism for K/V reuse. Measured on M2 Ultra: no gain at any
 * context (the kernel is latency-bound, not DRAM-bound), so the default is
 * 1; TC_AD_RPT=k selects k (the gates run k = 3 and 8 too). */
uint32_t rows_per_threadgroup(int M) {
    static const int forced = [] { const char* e = getenv("TC_AD_RPT"); return e ? atoi(e) : 0; }();
    int rpt = 1;
    if (forced > 0) rpt = forced < M ? forced : M;
    return (uint32_t)rpt;
}

/* Host-side bounds check of every page a row will touch (the buffers are
 * unified memory, so this is a read of the int tables). */
tc_status_t check_pages(const tc_attention_decode_desc* d,
                        const tc_buffer* block_table, const tc_buffer* row_seq,
                        const tc_buffer* ctx_lens, size_t kv_bytes,
                        uint64_t sblk, uint64_t stok, uint64_t shead) {
    const int32_t* bt = (const int32_t*)[block_table->mtl contents];
    const int32_t* rs = row_seq ? (const int32_t*)[row_seq->mtl contents] : nullptr;
    const int32_t* cl = (const int32_t*)[ctx_lens->mtl contents];
    if (!bt || !cl || (row_seq && !rs)) return TC_ERR_INVALID_ARG;
    const size_t bt_entries = block_table->bytes / sizeof(int32_t);
    const uint64_t row = tc_attention_decode_kv_row_bytes(d);
    const uint64_t last = (uint64_t)(d->block_size - 1) * stok
                        + (uint64_t)(d->num_kv_heads - 1) * shead + row;
    for (int m = 0; m < d->num_rows; ++m) {
        const int L = cl[m];
        if (L < 1 || L > d->max_ctx_len) return TC_ERR_INVALID_ARG;
        const int seq = rs ? rs[m] : 0;
        if (seq < 0) return TC_ERR_INVALID_ARG;
        const int nblk = (L + d->block_size - 1) / d->block_size;
        const size_t first = (size_t)seq * (size_t)d->max_blocks_per_seq;
        if (first + (size_t)nblk > bt_entries) return TC_ERR_INVALID_SHAPE;
        for (int b = 0; b < nblk; ++b) {
            const int32_t page = bt[first + (size_t)b];
            if (page < 0) return TC_ERR_INVALID_ARG;
            if ((uint64_t)page * sblk + last > (uint64_t)kv_bytes) return TC_ERR_INVALID_SHAPE;
        }
    }
    return TC_OK;
}

} /* namespace */

extern "C" tc_status_t tc_attention_decode_splitk(tc_context* ctx,
                                                  const tc_attention_decode_desc* d,
                                                  const tc_buffer* Q,
                                                  const tc_buffer* K_cache,
                                                  const tc_buffer* V_cache,
                                                  const tc_buffer* block_table,
                                                  const tc_buffer* row_seq,
                                                  const tc_buffer* ctx_lens,
                                                  tc_buffer*       O,
                                                  tc_buffer*       workspace) {
    if (!ctx) return TC_ERR_INVALID_ARG;
    tc_status_t st = tc_attention_decode_validate_desc(d);
    if (st != TC_OK) return st;
    if (!Q || !K_cache || !V_cache || !block_table || !ctx_lens || !O) return TC_ERR_INVALID_ARG;

    const int M = d->num_rows, Hq = d->num_q_heads, Hkv = d->num_kv_heads, D = d->head_dim;
    const int S = tc_attn_decode_split_tokens(d);
    const int ns_max = (d->max_ctx_len + S - 1) / S;
    uint64_t sblk, stok, shead;
    tc_attention_decode_strides(d, &sblk, &stok, &shead);
    const uint64_t align = d->kv_format == TC_KV_BF16 ? 16u : 2u;
    if (sblk % align || stok % align || shead % align) return TC_ERR_INVALID_ARG;

    const size_t qo_bytes = (size_t)M * Hq * D * 2u;
    if ((st = tc_buffer_validate(ctx, Q, qo_bytes)) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, O, qo_bytes)) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, ctx_lens, (size_t)M * 4u)) != TC_OK) return st;
    if (row_seq && (st = tc_buffer_validate(ctx, row_seq, (size_t)M * 4u)) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, block_table, (size_t)d->max_blocks_per_seq * 4u)) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, K_cache, 1)) != TC_OK) return st;
    if ((st = tc_buffer_validate(ctx, V_cache, 1)) != TC_OK) return st;
    const size_t kv_bytes = K_cache->bytes < V_cache->bytes ? K_cache->bytes : V_cache->bytes;
    if ((st = check_pages(d, block_table, row_seq, ctx_lens, kv_bytes, sblk, stok, shead)) != TC_OK)
        return st;

    const size_t ws_bytes = tc_attention_decode_splitk_workspace_bytes(d);
    const size_t acc_bytes = (size_t)M * Hq * (size_t)ns_max * (size_t)D * 4u;
    id<MTLBuffer> ws = nil;
    if (workspace) {
        if ((st = tc_buffer_validate(ctx, workspace, ws_bytes)) != TC_OK) return st;
        ws = workspace->mtl;
    }

    const int G = Hq / Hkv;
    const uint32_t hpt = heads_per_threadgroup(G);
    const uint32_t nparts = (uint32_t)((G + (int)hpt - 1) / (int)hpt);
    const int GM = hpt <= 4 ? 4 : (hpt <= 8 ? 8 : 16);
    NSString* split_name = [NSString stringWithFormat:@"tc_attn_decode_split_%s_d%d_g%d",
                            d->kv_format == TC_KV_BF16 ? "bf16" : "q8_0", D, GM];
    NSString* comb_name = D == 256 ? @"tc_attn_decode_combine_d256" : @"tc_attn_decode_combine_d128";

    tc_status_t perr = TC_OK;
    id<MTLComputePipelineState> pso_split = tc_pipeline_get(ctx, split_name, &perr);
    if (!pso_split) return perr;
    id<MTLComputePipelineState> pso_comb = tc_pipeline_get(ctx, comb_name, &perr);
    if (!pso_comb) return perr;
    if (pso_split.threadExecutionWidth != 32 || pso_comb.threadExecutionWidth != 32)
        return TC_ERR_UNSUPPORTED_FAMILY;
    if (pso_split.maxTotalThreadsPerThreadgroup < (NSUInteger)D ||
        pso_comb.maxTotalThreadsPerThreadgroup < (NSUInteger)D)
        return TC_ERR_PIPELINE;

    AttnDecodeParams P;
    std::memset(&P, 0, sizeof(P));
    P.M = (uint32_t)M; P.Hq = (uint32_t)Hq; P.Hkv = (uint32_t)Hkv; P.G = (uint32_t)(Hq / Hkv);
    P.bs = (uint32_t)d->block_size; P.mbps = (uint32_t)d->max_blocks_per_seq;
    P.S = (uint32_t)S; P.ns_max = (uint32_t)ns_max; P.has_row_seq = row_seq ? 1u : 0u;
    P.scale = d->softmax_scale; P.sblk = sblk; P.stok = stok; P.shead = shead;
    P.rpt = rows_per_threadgroup(M);
    P.hpt = hpt; P.nparts = nparts;
    const NSUInteger grid_x = (NSUInteger)((M + (int)P.rpt - 1) / (int)P.rpt);

    @autoreleasepool {
        if (!ws) {
            ws = [ctx->device newBufferWithLength:ws_bytes options:MTLResourceStorageModePrivate];
            if (!ws) return TC_ERR_ALLOC;
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso_split];
        [enc setBuffer:Q->mtl offset:0 atIndex:0];
        [enc setBuffer:K_cache->mtl offset:0 atIndex:1];
        [enc setBuffer:V_cache->mtl offset:0 atIndex:2];
        [enc setBuffer:block_table->mtl offset:0 atIndex:3];
        [enc setBuffer:(row_seq ? row_seq->mtl : ctx_lens->mtl) offset:0 atIndex:4];
        [enc setBuffer:ctx_lens->mtl offset:0 atIndex:5];
        [enc setBuffer:ws offset:0 atIndex:6];
        [enc setBuffer:ws offset:acc_bytes atIndex:7];
        [enc setBytes:&P length:sizeof(P) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, (NSUInteger)(Hkv * (int)nparts), (NSUInteger)ns_max)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)D, 1, 1)];

        /* TC_AD_PROFILE=1: split and combine in separate command buffers,
         * GPU times on stderr (diagnostic only; same arithmetic). */
        static const bool profile = [] { const char* e = getenv("TC_AD_PROFILE"); return e && e[0] == '1'; }();
        id<MTLCommandBuffer> cmd_split = nil;
        if (profile) {
            [enc endEncoding];
            [cmd commit];
            cmd_split = cmd;
            cmd = [ctx->queue commandBuffer];
            enc = [cmd computeCommandEncoder];
        }
        [enc setComputePipelineState:pso_comb];
        [enc setBuffer:ctx_lens->mtl offset:0 atIndex:0];
        [enc setBuffer:ws offset:0 atIndex:1];
        [enc setBuffer:ws offset:acc_bytes atIndex:2];
        [enc setBuffer:O->mtl offset:0 atIndex:3];
        [enc setBytes:&P length:sizeof(P) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, (NSUInteger)Hq, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)D, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (profile) {
            [cmd_split waitUntilCompleted];
            fprintf(stderr, "[tc_attention_decode_splitk] M=%d Hq=%d ns=%d rpt=%u hpt=%u split_gpu_us=%.1f combine_gpu_us=%.1f\n",
                    M, Hq, ns_max, P.rpt, P.hpt, 1e6 * (cmd_split.GPUEndTime - cmd_split.GPUStartTime),
                    1e6 * (cmd.GPUEndTime - cmd.GPUStartTime));
            if (cmd_split.error) return tc_record_dispatch("tc_attention_decode_splitk",
                                                           TC_BACKEND_METAL_COMPUTE, TC_ERR_DISPATCH);
        }
        if (cmd.error) return tc_record_dispatch("tc_attention_decode_splitk",
                                                 TC_BACKEND_METAL_COMPUTE, TC_ERR_DISPATCH);
    }
    return tc_record_dispatch("tc_attention_decode_splitk", TC_BACKEND_METAL_COMPUTE, TC_OK);
}

extern "C" tc_status_t tc_georefine_primitive_probe(tc_context* ctx,
                                                    const float* a, const float* b,
                                                    const float* c, float* out, int n) {
    if (!ctx || !a || !b || !c || !out || n <= 0) return TC_ERR_INVALID_ARG;
    tc_status_t perr = TC_OK;
    id<MTLComputePipelineState> pso = tc_pipeline_get(ctx, @"tc_georefine_probe", &perr);
    if (!pso) return perr;
    const NSUInteger in_bytes = (NSUInteger)n * 4u;
    @autoreleasepool {
        id<MTLBuffer> ba = [ctx->device newBufferWithBytes:a length:in_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [ctx->device newBufferWithBytes:b length:in_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [ctx->device newBufferWithBytes:c length:in_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [ctx->device newBufferWithLength:in_bytes * 8u options:MTLResourceStorageModeShared];
        if (!ba || !bb || !bc || !bo) return TC_ERR_ALLOC;
        const uint32_t nu = (uint32_t)n;
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:ba offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:bc offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&nu length:sizeof(nu) atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) return TC_ERR_DISPATCH;
        std::memcpy(out, [bo contents], in_bytes * 8u);
    }
    return tc_record_dispatch("tc_georefine_primitive_probe", TC_BACKEND_METAL_COMPUTE, TC_OK);
}
