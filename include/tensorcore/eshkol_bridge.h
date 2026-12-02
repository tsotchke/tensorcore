#ifndef TENSORCORE_ESHKOL_BRIDGE_H
#define TENSORCORE_ESHKOL_BRIDGE_H

/*
 * Small C ABI helpers for Eshkol's `extern` form.
 *
 * The primary tensorcore ABI uses out-parameters and descriptor structs.
 * Eshkol can call C functions directly, but the Scheme bridge needs a flatter
 * ABI for context creation, buffer allocation, GEMM descriptors, and attention
 * descriptors. These helpers keep that adaptation in tensorcore instead of in
 * compiler-specific codegen.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void*       tc_eshkol_init(void);
int32_t     tc_eshkol_shutdown(void* ctx);

/* Eshkol v1.3.6+ adapter & runtime capabilities discovery (v1 ABI). */
int32_t     tc_eshkol_adapter_available(void);
int32_t     tc_eshkol_adapter_status(void);
int32_t     tc_eshkol_last_status(void);
int32_t     tc_eshkol_runtime_capabilities_abi_version(void);
int32_t     tc_eshkol_runtime_capabilities_status(void* ctx, int32_t requested_abi_version);
int64_t     tc_eshkol_known_capability_mask(void* ctx);
int64_t     tc_eshkol_available_capability_mask(void* ctx);
int64_t     tc_eshkol_compiled_backend_mask(void* ctx);
int64_t     tc_eshkol_available_backend_mask(void* ctx);

/* Eshkol v1.4.0 DiLoCo capability projections (derived from v1 runtime mask). */
int32_t     tc_eshkol_supports_diloco(void* ctx);
int32_t     tc_eshkol_supports_diloco_capability_query(void* ctx);
int32_t     tc_eshkol_supports_diloco_state_abi_v2(void* ctx);

/* Dynamic dtype enum accessors (compiled from tensorcore/dtype.h). */
int32_t     tc_eshkol_dtype_f16(void);
int32_t     tc_eshkol_dtype_bf16(void);
int32_t     tc_eshkol_dtype_f32(void);
int32_t     tc_eshkol_dtype_i8(void);
int32_t     tc_eshkol_dtype_i32(void);

/* Return the active backend device name for an Eshkol tensorcore context. */
const char* tc_eshkol_device_name(void* ctx);
/* Return the tensorcore device-family code for an Eshkol context. */
int32_t     tc_eshkol_device_family(void* ctx);
/* Return nonzero when the selected device uses unified CPU/GPU memory. */
int32_t     tc_eshkol_device_unified_memory(void* ctx);
/* Return nonzero when the selected device supports bf16 tensor operations. */
int32_t     tc_eshkol_device_supports_bf16(void* ctx);
/* Return nonzero when the selected device supports int8 tensor operations. */
int32_t     tc_eshkol_device_supports_i8(void* ctx);
/* Return nonzero when the selected device exposes M5 TensorOps support. */
int32_t     tc_eshkol_device_supports_tensorops_m5(void* ctx);

void*       tc_eshkol_buffer_alloc(void* ctx, int64_t bytes);
void*       tc_eshkol_buffer_from_ptr(void* ctx, void* ptr, int64_t bytes);
int32_t     tc_eshkol_buffer_free(void* ctx, void* buf);
void*       tc_eshkol_buffer_map(void* buf);
int64_t     tc_eshkol_buffer_size(void* buf);

int32_t     tc_eshkol_gemm(void* ctx,
                           int32_t dtype,
                           void* A,
                           void* B,
                           void* C,
                           int32_t M,
                           int32_t N,
                           int32_t K,
                           double alpha,
                           double beta,
                           int32_t transpose_a,
                           int32_t transpose_b);

int32_t     tc_eshkol_attention_forward(void* ctx,
                                        void* Q,
                                        void* K,
                                        void* V,
                                        void* O,
                                        int32_t batch,
                                        int32_t heads,
                                        int32_t seq_q,
                                        int32_t seq_kv,
                                        int32_t head_dim,
                                        double softmax_scale,
                                        int32_t causal);

int32_t     tc_eshkol_attention_forward_ex(void* ctx,
                                           void* Q,
                                           void* K,
                                           void* V,
                                           void* O,
                                           int32_t dtype,
                                           int32_t batch,
                                           int32_t heads,
                                           int32_t kv_heads,
                                           int32_t seq_q,
                                           int32_t seq_kv,
                                           int32_t head_dim,
                                           double softmax_scale,
                                           int32_t causal,
                                           int32_t window_size,
                                           const float* alibi_slopes);

const char* tc_eshkol_last_backend(void);
int32_t     tc_eshkol_last_backend_code(void);
const char* tc_eshkol_version(void);
const char* tc_eshkol_status_string(int32_t status);

#ifdef __cplusplus
}
#endif

#endif
