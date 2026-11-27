#include "attention_decode_encode_helper.h"
tc_status_t tcad_test_encode_call(tc_context* ctx, const tc_attention_decode_desc* d,
                                  const tc_buffer* Q, const tc_buffer* K, const tc_buffer* V,
                                  const tc_buffer* bt, const tc_buffer* rs, const tc_buffer* cl,
                                  const tc_buffer* gate, tc_buffer* O, int use_encoder) {
    (void)ctx; (void)d; (void)Q; (void)K; (void)V; (void)bt; (void)rs; (void)cl; (void)gate;
    (void)O; (void)use_encoder;
    return TC_ERR_UNSUPPORTED_FAMILY;
}
