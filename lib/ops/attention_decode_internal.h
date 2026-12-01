/* Internal helpers shared by the tc_attention_decode_splitk backends. */
#ifndef TC_ATTENTION_DECODE_INTERNAL_H
#define TC_ATTENTION_DECODE_INTERNAL_H

#include "tensorcore/attention_decode.h"

#if defined(_WIN32)
#define TC_ATTN_DECODE_INTERNAL
#else
#define TC_ATTN_DECODE_INTERNAL __attribute__((visibility("hidden")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

TC_ATTN_DECODE_INTERNAL int tc_attn_decode_split_tokens(const tc_attention_decode_desc* d);
TC_ATTN_DECODE_INTERNAL tc_status_t tc_attention_decode_validate_desc(const tc_attention_decode_desc* d);
TC_ATTN_DECODE_INTERNAL tc_status_t tc_attention_decode_check_pages(
    const tc_attention_decode_desc* d, const int32_t* table, size_t entries,
    const int32_t* sequences, const int32_t* lengths, size_t kv_bytes);
TC_ATTN_DECODE_INTERNAL void tc_attention_decode_strides(const tc_attention_decode_desc* d,
                                                         uint64_t* blk, uint64_t* tok, uint64_t* head);

#ifdef __cplusplus
}
#endif
#endif
