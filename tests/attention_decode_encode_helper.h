/* Test helper: drive tc_attention_decode_splitk_encode from a caller-owned
 * command queue (the way an engine does), commit and wait. */
#ifndef TC_TEST_ATTENTION_DECODE_ENCODE_HELPER_H
#define TC_TEST_ATTENTION_DECODE_ENCODE_HELPER_H
#include "tensorcore/tensorcore.h"
#include "tensorcore/attention_decode.h"
#ifdef __cplusplus
extern "C" {
#endif
/* use_encoder: 0 = pass the command buffer, 1 = pass an open compute encoder
 * the helper created (and ends after the call).  O and the workspace are
 * helper-owned MTLBuffers wrapped with tc_buffer_wrap_mtl; the result is
 * copied into O.  Fails with TC_ERR_INTERNAL if the op committed the command
 * buffer itself.  Returns TC_ERR_UNSUPPORTED_FAMILY without Metal. */
tc_status_t tcad_test_encode_call(tc_context* ctx, const tc_attention_decode_desc* d,
                                  const tc_buffer* Q, const tc_buffer* K, const tc_buffer* V,
                                  const tc_buffer* bt, const tc_buffer* rs, const tc_buffer* cl,
                                  const tc_buffer* gate, tc_buffer* O, int use_encoder);
#ifdef __cplusplus
}
#endif
#endif
