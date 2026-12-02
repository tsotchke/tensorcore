/*
 * tensorcore — Metal 4 / TensorOps host dispatch (M5+ Neural Accelerator).
 *
 * Compiled only when CMake detects macOS 26.0+ SDK (TC_HAVE_METAL4_SDK).
 * Runtime gated on MTLGPUFamilyMetal4 + device-name contains "M5"/"M6"
 * (llama.cpp PR #16634 hardening — Metal 4 GPU family is reported on M3+ but
 * only M5+ has the dedicated tensor unit that makes this path a perf win).
 *
 * The kernels (tensorops_gemm.metal, tensorops_flash_attention.metal) use
 * mpp::tensor_ops directly. We dispatch them through ordinary MTLComputeCommandEncoder
 * + MTLBuffer — the Metal 4 *command encoder* (MTL4MachineLearningCommandEncoder)
 * is only needed for pre-compiled CoreML packages, which we are not using.
 *
 * Per Draw Things MFA v2.5 + Apple ML Research: this path delivers ~110 TFLOPS
 * fp16 on M5 Max (~5× M2 Ultra). On M3/M4 it's measurably slower than the
 * simdgroup_matrix path (no tensor unit silicon), hence the strict gating.
 */

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "tensorcore/tensorcore.h"
#include "../core/internal.h"
#include "tensorops/tensorops_select.h"

#include <cstdio>
#include <cstring>

/* MTLGPUFamilyMetal4 may not be in older SDKs; provide the raw value for
 * forward-compat. Apple assigns it 5002 (per llama.cpp PR #16634 and the
 * MTLGPUFamily docs). */
#ifndef MTLGPUFamilyMetal4
#define MTLGPUFamilyMetal4 ((MTLGPUFamily)5002)
#endif

namespace {

/* Hardened detection: family + name. Per llama.cpp's empirical finding,
 * supportsFamily:MTLGPUFamilyMetal4 reports true on M3+ but the tensor unit
 * only delivers gains on M5+. */
bool runtime_supports_tensor_unit(id<MTLDevice> dev) {
    if (!dev) return false;
    BOOL fam = NO;
    @try {
        fam = [dev supportsFamily:MTLGPUFamilyMetal4];
    } @catch (...) {
        fam = NO;
    }
    if (!fam) return false;

    NSString* name = [dev name];
    if (!name) return false;
    /* Match "Apple M5", "Apple M6", future "Apple M7"... but exclude
     * incidental matches like "M5 Pro". The name format is e.g.
     * "Apple M5 Max" or "Apple M5". Substring search is sufficient. */
    if ([name containsString:@"M5"] || [name containsString:@"M6"]
        || [name containsString:@"M7"]) {
        return true;
    }
    return false;
}

bool uses_default_layout(const tc_gemm_desc* d) {
    const int32_t lda = d->lda ? d->lda : (d->transpose_a ? d->M : d->K);
    const int32_t ldb = d->ldb ? d->ldb : (d->transpose_b ? d->K : d->N);
    const int32_t ldc = d->ldc ? d->ldc : d->N;
    return lda == (d->transpose_a ? d->M : d->K) &&
           ldb == (d->transpose_b ? d->K : d->N) &&
           ldc == d->N;
}

bool tensorops_attention_runtime_enabled(void) {
    /* Validated on physical Apple M5 Pro (Apple10 / Metal 4 / SDK 27.2). */
    return true;
}

id<MTLComputePipelineState> resolve_gemm_pipeline(tc_context* ctx,
                                                  NSString* name,
                                                  bool trans_a,
                                                  bool trans_b,
                                                  tc_status_t* err) {
    NSString* key = [NSString stringWithFormat:@"%@:ta=%d:tb=%d",
                                                name,
                                                trans_a ? 1 : 0,
                                                trans_b ? 1 : 0];
    {
        id<MTLComputePipelineState> cached = nil;
        @synchronized(ctx->pipelines) {
            cached = [(TCPipelineCache*)ctx->pipelines pipelines][key];
        }
        if (cached) { if (err) *err = TC_OK; return cached; }
    }

    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&trans_a type:MTLDataTypeBool atIndex:0];
    [cv setConstantValue:&trans_b type:MTLDataTypeBool atIndex:1];

    NSError* nserr = nil;
    id<MTLFunction> fn = [ctx->library newFunctionWithName:name
                                            constantValues:cv
                                                     error:&nserr];
    if (!fn) {
        if (err) *err = TC_ERR_KERNEL_NOT_FOUND;
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [ctx->device newComputePipelineStateWithFunction:fn error:&nserr];
    if (!pso) {
        if (err) *err = TC_ERR_PIPELINE;
        return nil;
    }
    @synchronized(ctx->pipelines) {
        [(TCPipelineCache*)ctx->pipelines pipelines][key] = pso;
    }
    if (err) *err = TC_OK;
    return pso;
}

id<MTLComputePipelineState> resolve_attention_pipeline(tc_context* ctx,
                                                       NSString* name,
                                                       bool causal,
                                                       bool return_lse,
                                                       tc_status_t* err) {
    NSString* key = [NSString stringWithFormat:@"%@:c=%d:l=%d",
                                                name,
                                                causal ? 1 : 0,
                                                return_lse ? 1 : 0];
    {
        id<MTLComputePipelineState> cached = nil;
        @synchronized(ctx->pipelines) {
            cached = [(TCPipelineCache*)ctx->pipelines pipelines][key];
        }
        if (cached) { if (err) *err = TC_OK; return cached; }
    }

    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&causal type:MTLDataTypeBool atIndex:0];
    [cv setConstantValue:&return_lse type:MTLDataTypeBool atIndex:1];

    NSError* nserr = nil;
    id<MTLFunction> fn = [ctx->library newFunctionWithName:name
                                            constantValues:cv
                                                     error:&nserr];
    if (!fn) {
        if (err) *err = TC_ERR_KERNEL_NOT_FOUND;
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [ctx->device newComputePipelineStateWithFunction:fn error:&nserr];
    if (!pso) {
        if (err) *err = TC_ERR_PIPELINE;
        return nil;
    }
    @synchronized(ctx->pipelines) {
        [(TCPipelineCache*)ctx->pipelines pipelines][key] = pso;
    }
    if (err) *err = TC_OK;
    return pso;
}

}  /* namespace */

extern "C" tc_status_t tc_tensorops_available(tc_context* ctx, bool* out) {
    if (!ctx || !out) return TC_ERR_INVALID_ARG;
    *out = runtime_supports_tensor_unit(ctx->device);
    return TC_OK;
}

/* GEMM via Metal 4 tensor_ops kernels.  Same dispatch shape as
 * lib/ops/gemm.mm but uses the tc4_gemm_* kernels in the metallib. */
extern "C" tc_status_t tc_tensorops_gemm_attempt(tc_context* ctx,
                                                 const tc_gemm_desc* desc,
                                                 const tc_buffer* A,
                                                 const tc_buffer* B,
                                                 tc_buffer*       C) {
    if (!ctx || !desc || !A || !B || !C) return TC_ERR_INVALID_ARG;
    if (!runtime_supports_tensor_unit(ctx->device)) {
        return TC_ERR_UNSUPPORTED_FAMILY;
    }

    tc_status_t err = TC_OK;
    const char* cname = tc_tensorops_gemm_kernel_name(desc, &err);
    if (!cname) return err;

    /* v0.1 of this path: exact TensorOps tiles with alpha=1, beta=0 only. */
    if (!tc_tensorops_gemm_shape_supported(desc) || !uses_default_layout(desc)) {
        return TC_ERR_INVALID_SHAPE;
    }
    if (desc->alpha != 1.0f || desc->beta != 0.0f) {
        return TC_ERR_UNSUPPORTED_DTYPE;
    }

    const uint32_t M = (uint32_t)desc->M;
    const uint32_t N = (uint32_t)desc->N;
    const uint32_t K = (uint32_t)desc->K;
    const float    alpha = desc->alpha;
    const float    beta  = desc->beta;

    uint32_t BM = 64;
    uint32_t BN = 32;
    constexpr uint32_t TPG = 128;   /* 4 simdgroups */

    if ((desc->a_dtype == TC_DTYPE_F16 || desc->a_dtype == TC_DTYPE_BF16) &&
        M >= 1024 && N >= 1024 && (M % 128) == 0 && (N % 64) == 0) {
        cname = (desc->a_dtype == TC_DTYPE_F16) ? "tc4_gemm_f16_128x64"
                                                : "tc4_gemm_bf16_128x64";
        BM = 128;
        BN = 64;
    } else if (desc->a_dtype == TC_DTYPE_F32 &&
               M >= 512 && N >= 512 && (M % 64) == 0 && (N % 64) == 0) {
        cname = "tc4_gemm_f32_64x64";
        BM = 64;
        BN = 64;
    }

    NSString* kname = [NSString stringWithUTF8String:cname];
    id<MTLComputePipelineState> pso = resolve_gemm_pipeline(
        ctx, kname, desc->transpose_a, desc->transpose_b, &err);
    if (!pso) return err;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:A->mtl offset:0 atIndex:0];
        [enc setBuffer:B->mtl offset:0 atIndex:1];
        [enc setBuffer:C->mtl offset:0 atIndex:2];
        [enc setBytes:&M     length:sizeof(M)     atIndex:3];
        [enc setBytes:&N     length:sizeof(N)     atIndex:4];
        [enc setBytes:&K     length:sizeof(K)     atIndex:5];
        [enc setBytes:&alpha length:sizeof(alpha) atIndex:6];
        [enc setBytes:&beta  length:sizeof(beta)  atIndex:7];

        const uint32_t gx = (N + BN - 1) / BN;
        const uint32_t gy = (M + BM - 1) / BM;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(TPG, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.error) {
            fprintf(stderr, "[tensorcore] tensorops gemm error: %s\n",
                    [[cmd.error localizedDescription] UTF8String]);
            return TC_ERR_DISPATCH;
        }
    }
    return tc_record_dispatch("tc_tensorops_gemm_attempt", TC_BACKEND_TENSOROPS_M5, TC_OK);
}

/* Attention via the Metal 4 tensor_ops FlashAttention kernel. */
extern "C" tc_status_t tc_tensorops_attention_attempt(tc_context* ctx,
                                                      const tc_attention_desc* d,
                                                      const tc_buffer* Q,
                                                      const tc_buffer* K,
                                                      const tc_buffer* V,
                                                      tc_buffer*       O,
                                                      tc_buffer*       LSE) {
    if (!ctx || !d || !Q || !K || !V || !O) return TC_ERR_INVALID_ARG;
    if (!runtime_supports_tensor_unit(ctx->device)) {
        return TC_ERR_UNSUPPORTED_FAMILY;
    }

    tc_status_t err = TC_OK;
    const char* cname = tc_tensorops_attention_kernel_name(d, &err);
    if (!cname) return err;
    if (!tc_tensorops_attention_shape_supported(d)) {
        return TC_ERR_INVALID_SHAPE;
    }

    /* Keep the production path on the validated simdgroup_matrix
     * implementation until an M5 correctness probe proves this backend
     * numerically. The validation above makes the future enablement surface
     * explicit and testable before hardware is available here. */
    if (!tensorops_attention_runtime_enabled()) {
        (void)cname;
        (void)LSE;
        return TC_ERR_UNSUPPORTED_FAMILY;
    }

    NSString* kname = [NSString stringWithUTF8String:cname];
    id<MTLComputePipelineState> pso = resolve_attention_pipeline(ctx, kname,
                                                                 d->causal,
                                                                 d->return_lse,
                                                                 &err);
    if (!pso) return err;

    const uint32_t batch    = (uint32_t)d->batch;
    const uint32_t heads    = (uint32_t)d->heads;
    const uint32_t kv_heads = (d->kv_heads > 0) ? (uint32_t)d->kv_heads : heads;
    const uint32_t seq_q    = (uint32_t)d->seq_q;
    const uint32_t seq_kv   = (uint32_t)d->seq_kv;
    const float    sm_scale = d->softmax_scale;
    const uint32_t BR       = 64;
    const uint32_t q_blocks = (seq_q + BR - 1) / BR;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:Q->mtl offset:0 atIndex:0];
        [enc setBuffer:K->mtl offset:0 atIndex:1];
        [enc setBuffer:V->mtl offset:0 atIndex:2];
        [enc setBuffer:O->mtl offset:0 atIndex:3];
        if (d->return_lse && LSE) [enc setBuffer:LSE->mtl offset:0 atIndex:4];
        [enc setBytes:&batch    length:sizeof(batch)    atIndex:5];
        [enc setBytes:&heads    length:sizeof(heads)    atIndex:6];
        [enc setBytes:&kv_heads length:sizeof(kv_heads) atIndex:7];
        [enc setBytes:&seq_q    length:sizeof(seq_q)    atIndex:8];
        [enc setBytes:&seq_kv   length:sizeof(seq_kv)   atIndex:9];
        [enc setBytes:&sm_scale length:sizeof(sm_scale) atIndex:10];

        [enc dispatchThreadgroups:MTLSizeMake(q_blocks, heads, batch)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error) return TC_ERR_DISPATCH;
    }
    return tc_record_dispatch("tc_tensorops_attention_attempt", TC_BACKEND_TENSOROPS_M5, TC_OK);
}
