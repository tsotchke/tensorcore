#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <string.h>
#include "attention_decode_encode_helper.h"

tc_status_t tcad_test_encode_call(tc_context* ctx, const tc_attention_decode_desc* d,
                                  const tc_buffer* Q, const tc_buffer* K, const tc_buffer* V,
                                  const tc_buffer* bt, const tc_buffer* rs, const tc_buffer* cl,
                                  const tc_buffer* gate, tc_buffer* O, int use_encoder) {
    static id<MTLDevice> dev = nil;
    static id<MTLCommandQueue> queue = nil;   /* the "engine's" own queue */
    if (!dev) { dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue]; }
    if (!queue) return TC_ERR_NO_DEVICE;
    const size_t ws_bytes = tc_attention_decode_splitk_workspace_bytes(d);
    const size_t o_bytes = tc_buffer_size(O);
    tc_status_t st;
    @autoreleasepool {
        id<MTLBuffer> ws = [dev newBufferWithLength:ws_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> ob = [dev newBufferWithLength:o_bytes options:MTLResourceStorageModeShared];
        if (!ws || !ob) return TC_ERR_ALLOC;
        memset(ob.contents, 0xA5, o_bytes);
        tc_buffer *tws = NULL, *tob = NULL;
        if ((st = tc_buffer_wrap_mtl(ctx, (__bridge void*)ws, &tws)) != TC_OK) return st;
        if ((st = tc_buffer_wrap_mtl(ctx, (__bridge void*)ob, &tob)) != TC_OK) return st;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = use_encoder ? [cmd computeCommandEncoder] : nil;
        st = tc_attention_decode_splitk_encode(ctx, use_encoder ? NULL : (__bridge void*)cmd,
                                               use_encoder ? (__bridge void*)enc : NULL,
                                               d, Q, K, V, bt, rs, cl, gate, tob, tws);
        if (enc) [enc endEncoding];
        if (st == TC_OK && cmd.status != MTLCommandBufferStatusNotEnqueued) st = TC_ERR_INTERNAL;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (st == TC_OK && cmd.error) st = TC_ERR_DISPATCH;
        if (st == TC_OK) {
            void* p = NULL;
            tc_buffer_map(O, &p);
            memcpy(p, ob.contents, o_bytes);
        }
        tc_buffer_free(ctx, tws);
        tc_buffer_free(ctx, tob);
    }
    return st;
}
