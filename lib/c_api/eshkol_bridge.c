/*
 * tensorcore Eshkol bridge helpers.
 *
 * Eshkol's `extern` form can call C symbols with scalar/pointer arguments, but
 * the canonical tensorcore ABI intentionally uses out-parameters and descriptor
 * structs. These helpers adapt that ABI to the flatter call shape used by
 * eshkol/tensorcore.esk.
 */

#include "tensorcore/eshkol_bridge.h"
#include "tensorcore/tensorcore.h"
#include "tensorcore/capabilities.h"
#include "tensorcore/poincare.h"
#include "tensorcore/phase_attention.h"
#include "tensorcore/riemannian_adam.h"
#include "tensorcore/sparse_gemm.h"
#include "tensorcore/remote_tensor.h"

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

static _Thread_local int32_t g_eshkol_last_status = 0;

static int32_t bool_to_i32(bool value) {
    return value ? 1 : 0;
}

static int32_t normalize_status(tc_status_t status) {
    g_eshkol_last_status = (int32_t)status;
    return (int32_t)status;
}

int32_t tc_eshkol_adapter_available(void) {
    return 1;
}

int32_t tc_eshkol_adapter_status(void) {
    return (int32_t)TC_OK;
}

int32_t tc_eshkol_last_status(void) {
    return g_eshkol_last_status;
}

int32_t tc_eshkol_runtime_capabilities_abi_version(void) {
    return (int32_t)TC_RUNTIME_CAPABILITIES_ABI_VERSION_CURRENT;
}

static int query_caps(void* ctx, uint32_t abi, tc_runtime_capabilities* out) {
    memset(out, 0, sizeof(*out));
    tc_status_t st = tc_runtime_capabilities_get((tc_context*)ctx, abi, out, sizeof(*out));
    normalize_status(st);
    return st == TC_OK;
}

int32_t tc_eshkol_runtime_capabilities_status(void* ctx, int32_t requested_abi_version) {
    if (requested_abi_version <= 0) return normalize_status(TC_ERR_ABI_MISMATCH);
    tc_runtime_capabilities caps;
    memset(&caps, 0, sizeof(caps));
    return normalize_status(tc_runtime_capabilities_get(
        (tc_context*)ctx, (uint32_t)requested_abi_version, &caps, sizeof(caps)));
}

int64_t tc_eshkol_known_capability_mask(void* ctx) {
    tc_runtime_capabilities caps;
    if (!query_caps(ctx, TC_RUNTIME_CAPABILITIES_ABI_VERSION_CURRENT, &caps)) return 0;
    return (int64_t)caps.known_capability_mask;
}

int64_t tc_eshkol_available_capability_mask(void* ctx) {
    tc_runtime_capabilities caps;
    if (!query_caps(ctx, TC_RUNTIME_CAPABILITIES_ABI_VERSION_CURRENT, &caps)) return 0;
    return (int64_t)caps.available_capability_mask;
}

int64_t tc_eshkol_compiled_backend_mask(void* ctx) {
    tc_runtime_capabilities caps;
    if (!query_caps(ctx, TC_RUNTIME_CAPABILITIES_ABI_VERSION_CURRENT, &caps)) return 0;
    return (int64_t)caps.compiled_backend_mask;
}

int64_t tc_eshkol_available_backend_mask(void* ctx) {
    tc_runtime_capabilities caps;
    if (!query_caps(ctx, TC_RUNTIME_CAPABILITIES_ABI_VERSION_CURRENT, &caps)) return 0;
    return (int64_t)caps.available_backend_mask;
}

int32_t tc_eshkol_supports_diloco(void* ctx) {
    tc_runtime_capabilities caps;
    if (!query_caps(ctx, TC_RUNTIME_CAPABILITIES_ABI_VERSION_CURRENT, &caps)) return 0;
    return bool_to_i32(tc_runtime_capability_available(&caps, TC_CAPABILITY_DILOCO));
}

int32_t tc_eshkol_supports_diloco_capability_query(void* ctx) {
    tc_runtime_capabilities caps;
    if (!query_caps(ctx, TC_RUNTIME_CAPABILITIES_ABI_VERSION_CURRENT, &caps)) return 0;
    return bool_to_i32(tc_runtime_capability_available(&caps, TC_CAPABILITY_DILOCO_CAPABILITY_QUERY));
}

int32_t tc_eshkol_supports_diloco_state_abi_v2(void* ctx) {
    tc_runtime_capabilities caps;
    if (!query_caps(ctx, TC_RUNTIME_CAPABILITIES_ABI_VERSION_CURRENT, &caps)) return 0;
    return bool_to_i32(tc_runtime_capability_available(&caps, TC_CAPABILITY_DILOCO_STATE_ABI_V2));
}

int32_t tc_eshkol_dtype_f16(void)  { return (int32_t)TC_DTYPE_F16; }
int32_t tc_eshkol_dtype_bf16(void) { return (int32_t)TC_DTYPE_BF16; }
int32_t tc_eshkol_dtype_f32(void)  { return (int32_t)TC_DTYPE_F32; }
int32_t tc_eshkol_dtype_i8(void)   { return (int32_t)TC_DTYPE_I8; }
int32_t tc_eshkol_dtype_i32(void)  { return (int32_t)TC_DTYPE_I32; }

static tc_dtype_t dtype_from_eshkol(int32_t dtype) {
    switch (dtype) {
        case TC_DTYPE_F16:  return TC_DTYPE_F16;
        case TC_DTYPE_BF16: return TC_DTYPE_BF16;
        case TC_DTYPE_F32:  return TC_DTYPE_F32;
        case TC_DTYPE_I8:   return TC_DTYPE_I8;
        default: return (tc_dtype_t)-1;
    }
}

void* tc_eshkol_init(void) {
    tc_context* ctx = NULL;
    tc_status_t status = tc_init(&ctx);
    normalize_status(status);
    if (status == TC_OK || status == TC_ERR_ALREADY_INITIALIZED) {
        return ctx;
    }
    return NULL;
}

int32_t tc_eshkol_shutdown(void* ctx) {
    return normalize_status(tc_shutdown((tc_context*)ctx));
}

static int get_device_info(void* ctx, tc_device_info* out_info) {
    if (!ctx || !out_info) return 0;
    memset(out_info, 0, sizeof(*out_info));
    return tc_device_info_get((tc_context*)ctx, out_info) == TC_OK;
}

const char* tc_eshkol_device_name(void* ctx) {
    static char name[sizeof(((tc_device_info*)0)->name)];
    tc_device_info info;
    if (!get_device_info(ctx, &info)) return "unknown";
    memcpy(name, info.name, sizeof(name));
    name[sizeof(name) - 1] = '\0';
    return name;
}

int32_t tc_eshkol_device_family(void* ctx) {
    tc_device_info info;
    if (!get_device_info(ctx, &info)) return 0;
    return (int32_t)info.family;
}

int32_t tc_eshkol_device_unified_memory(void* ctx) {
    tc_device_info info;
    if (!get_device_info(ctx, &info)) return 0;
    return bool_to_i32(info.unified_memory);
}

int32_t tc_eshkol_device_supports_bf16(void* ctx) {
    tc_device_info info;
    if (!get_device_info(ctx, &info)) return 0;
    return bool_to_i32(info.supports_bf16_simdgroup);
}

int32_t tc_eshkol_device_supports_i8(void* ctx) {
    tc_device_info info;
    if (!get_device_info(ctx, &info)) return 0;
    return bool_to_i32(info.supports_i8_simdgroup);
}

int32_t tc_eshkol_device_supports_tensorops_m5(void* ctx) {
    tc_device_info info;
    if (!get_device_info(ctx, &info)) return 0;
    return bool_to_i32(info.supports_tensorops_m5);
}

void* tc_eshkol_buffer_alloc(void* ctx, int64_t bytes) {
    if (!ctx || bytes <= 0) return NULL;
    tc_buffer* buf = NULL;
    tc_status_t st = tc_buffer_alloc((tc_context*)ctx, (size_t)bytes, &buf);
    normalize_status(st);
    if (st != TC_OK) {
        return NULL;
    }
    return buf;
}

void* tc_eshkol_buffer_from_ptr(void* ctx, void* ptr, int64_t bytes) {
    if (!ctx || !ptr || bytes <= 0) {
        normalize_status(TC_ERR_INVALID_ARG);
        return NULL;
    }
    tc_buffer* buf = NULL;
    tc_status_t st = tc_buffer_from_ptr((tc_context*)ctx, ptr, (size_t)bytes, &buf);
    normalize_status(st);
    if (st != TC_OK) {
        return NULL;
    }
    return buf;
}

int32_t tc_eshkol_buffer_free(void* ctx, void* buf) {
    return normalize_status(tc_buffer_free((tc_context*)ctx, (tc_buffer*)buf));
}

void* tc_eshkol_buffer_map(void* buf) {
    if (!buf) return NULL;
    void* out_ptr = NULL;
    if (tc_buffer_map((tc_buffer*)buf, &out_ptr) != TC_OK) {
        return NULL;
    }
    return out_ptr;
}

int64_t tc_eshkol_buffer_size(void* buf) {
    if (!buf) return 0;
    return (int64_t)tc_buffer_size((const tc_buffer*)buf);
}

int32_t tc_eshkol_gemm(void* ctx,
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
                       int32_t transpose_b) {
    tc_dtype_t tc_dtype = dtype_from_eshkol(dtype);
    if (tc_dtype == (tc_dtype_t)-1) {
        return normalize_status(TC_ERR_UNSUPPORTED_DTYPE);
    }

    tc_gemm_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.M = M;
    desc.N = N;
    desc.K = K;
    desc.a_dtype = tc_dtype;
    desc.b_dtype = tc_dtype;
    desc.c_dtype = (tc_dtype == TC_DTYPE_I8) ? TC_DTYPE_I32 : tc_dtype;
    desc.accum_dtype = (tc_dtype == TC_DTYPE_I8) ? TC_DTYPE_I32 : TC_DTYPE_F32;
    desc.transpose_a = transpose_a != 0;
    desc.transpose_b = transpose_b != 0;
    desc.alpha = (float)alpha;
    desc.beta = (float)beta;

    return normalize_status(tc_gemm((tc_context*)ctx,
                                    &desc,
                                    (const tc_buffer*)A,
                                    (const tc_buffer*)B,
                                    (tc_buffer*)C));
}

int32_t tc_eshkol_attention_forward(void* ctx,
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
                                    int32_t causal) {
    tc_attention_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.batch = batch;
    desc.heads = heads;
    desc.seq_q = seq_q;
    desc.seq_kv = seq_kv;
    desc.head_dim = head_dim;
    desc.io_dtype = TC_DTYPE_F16;
    desc.accum_dtype = TC_DTYPE_F32;
    desc.softmax_scale = (float)softmax_scale;
    desc.causal = causal != 0;
    desc.return_lse = false;
    desc.kv_heads = heads;

    return normalize_status(tc_attention_forward((tc_context*)ctx,
                                                 &desc,
                                                 (const tc_buffer*)Q,
                                                 (const tc_buffer*)K,
                                                 (const tc_buffer*)V,
                                                 (tc_buffer*)O,
                                                 NULL));
}

int32_t tc_eshkol_attention_forward_ex(void* ctx,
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
                                       const float* alibi_slopes) {
    tc_dtype_t tc_dtype = dtype_from_eshkol(dtype);
    if (tc_dtype != TC_DTYPE_F16 && tc_dtype != TC_DTYPE_BF16) {
        return normalize_status(TC_ERR_UNSUPPORTED_DTYPE);
    }
    tc_attention_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.batch = batch;
    desc.heads = heads;
    desc.kv_heads = (kv_heads > 0) ? kv_heads : heads;
    desc.seq_q = seq_q;
    desc.seq_kv = seq_kv;
    desc.head_dim = head_dim;
    desc.io_dtype = tc_dtype;
    desc.accum_dtype = TC_DTYPE_F32;
    desc.softmax_scale = (float)softmax_scale;
    desc.causal = causal != 0;
    desc.return_lse = false;
    desc.window_size = window_size;
    desc.alibi_slopes = alibi_slopes;

    return normalize_status(tc_attention_forward((tc_context*)ctx,
                                                 &desc,
                                                 (const tc_buffer*)Q,
                                                 (const tc_buffer*)K,
                                                 (const tc_buffer*)V,
                                                 (tc_buffer*)O,
                                                 NULL));
}

/* ---- Poincaré ball ops (hyperbolic geometric ML) ---- *
 * All take fp32 [N, D] buffers (row-major contiguous). Each op exposes
 * its underlying tc_poincare_* function as a flat-ABI Eshkol entry. */

int32_t tc_eshkol_poincare_mobius_add(void* ctx, void* X, void* Y, void* out,
                                       double c, int32_t N, int32_t D) {
    return normalize_status(tc_poincare_mobius_add(
        (tc_context*)ctx, (const tc_buffer*)X, (const tc_buffer*)Y,
        (tc_buffer*)out, (float)c, N, D));
}

int32_t tc_eshkol_poincare_distance(void* ctx, void* X, void* Y, void* out,
                                     double c, int32_t N, int32_t D) {
    return normalize_status(tc_poincare_distance(
        (tc_context*)ctx, (const tc_buffer*)X, (const tc_buffer*)Y,
        (tc_buffer*)out, (float)c, N, D));
}

int32_t tc_eshkol_poincare_conformal_factor(void* ctx, void* X, void* out,
                                             double c, int32_t N, int32_t D) {
    return normalize_status(tc_poincare_conformal_factor(
        (tc_context*)ctx, (const tc_buffer*)X, (tc_buffer*)out,
        (float)c, N, D));
}

int32_t tc_eshkol_poincare_exp_map_zero(void* ctx, void* V, void* out,
                                         double c, int32_t N, int32_t D) {
    return normalize_status(tc_poincare_exp_map_zero(
        (tc_context*)ctx, (const tc_buffer*)V, (tc_buffer*)out,
        (float)c, N, D));
}

int32_t tc_eshkol_poincare_log_map_zero(void* ctx, void* X, void* out,
                                         double c, int32_t N, int32_t D) {
    return normalize_status(tc_poincare_log_map_zero(
        (tc_context*)ctx, (const tc_buffer*)X, (tc_buffer*)out,
        (float)c, N, D));
}

int32_t tc_eshkol_poincare_exp_map(void* ctx, void* X, void* V, void* out,
                                    double c, int32_t N, int32_t D) {
    return normalize_status(tc_poincare_exp_map(
        (tc_context*)ctx, (const tc_buffer*)X, (const tc_buffer*)V,
        (tc_buffer*)out, (float)c, N, D));
}

int32_t tc_eshkol_poincare_log_map(void* ctx, void* X, void* Y, void* out,
                                    double c, int32_t N, int32_t D) {
    return normalize_status(tc_poincare_log_map(
        (tc_context*)ctx, (const tc_buffer*)X, (const tc_buffer*)Y,
        (tc_buffer*)out, (float)c, N, D));
}

int32_t tc_eshkol_poincare_parallel_transport(void* ctx, void* V, void* X,
                                                void* Y, void* out,
                                                double c, int32_t N, int32_t D) {
    return normalize_status(tc_poincare_parallel_transport(
        (tc_context*)ctx, (const tc_buffer*)V, (const tc_buffer*)X,
        (const tc_buffer*)Y, (tc_buffer*)out, (float)c, N, D));
}

/* ---- Remote tensor-fetch transport (Kimi inference weight paging) ---- */

void* tc_eshkol_remote_init(void* ctx, int32_t role, const char* bind_url) {
    tc_remote_ctx* out = NULL;
    if (tc_remote_init((tc_context*)ctx, (tc_remote_role_t)role, bind_url, &out) != TC_OK)
        return NULL;
    return out;
}

int32_t tc_eshkol_remote_shutdown(void* h) {
    return normalize_status(tc_remote_shutdown((tc_remote_ctx*)h));
}

int32_t tc_eshkol_remote_register_tensor(void* h, const char* name,
                                          void* ptr, int64_t bytes) {
    return normalize_status(tc_remote_register_tensor((tc_remote_ctx*)h, name,
                                                        ptr, (size_t)bytes));
}

int32_t tc_eshkol_remote_connect(void* h, const char* peer_url) {
    return tc_remote_connect((tc_remote_ctx*)h, peer_url);
}

int32_t tc_eshkol_remote_tensor_fetch(void* h, int32_t peer_id,
                                        const char* name,
                                        void* dst, int64_t bytes) {
    return normalize_status(tc_remote_tensor_fetch((tc_remote_ctx*)h, peer_id,
                                                     name, dst, (size_t)bytes));
}

/* ---- 2:4 structured-sparse tensor-core GEMM ---- */

int32_t tc_eshkol_sparse_24_prune(void* ctx, void* W, int32_t dtype,
                                    int32_t rows, int32_t cols) {
    return normalize_status(tc_sparse_24_prune(
        (tc_context*)ctx, (tc_buffer*)W, (tc_dtype_t)dtype, rows, cols));
}

int32_t tc_eshkol_sparse_24_check(void* ctx, void* W, int32_t dtype,
                                    int32_t rows, int32_t cols) {
    return normalize_status(tc_sparse_24_check(
        (tc_context*)ctx, (const tc_buffer*)W, (tc_dtype_t)dtype, rows, cols));
}

int32_t tc_eshkol_sparse_24_gemm(void* ctx, void* A, void* B, void* C,
                                   int32_t M, int32_t N, int32_t K,
                                   int32_t a_dtype, int32_t b_dtype, int32_t c_dtype,
                                   double alpha, double beta) {
    return normalize_status(tc_sparse_24_gemm(
        (tc_context*)ctx, (const tc_buffer*)A, (const tc_buffer*)B,
        (tc_buffer*)C, M, N, K,
        (tc_dtype_t)a_dtype, (tc_dtype_t)b_dtype, (tc_dtype_t)c_dtype,
        (float)alpha, (float)beta));
}

int32_t tc_eshkol_sparse_24_available(void) {
    return tc_sparse_24_available();
}

/* ---- RiemannianAdam optimizer step (per manifold) ---- */

int32_t tc_eshkol_riemannian_adam_step_poincare(void* ctx, void* params, void* grads,
                                                  void* m, void* v,
                                                  int32_t N, int32_t D, double c,
                                                  double lr, double beta1, double beta2,
                                                  double eps, double weight_decay,
                                                  double bc1, double bc2) {
    return normalize_status(tc_riemannian_adam_step_poincare(
        (tc_context*)ctx, (tc_buffer*)params, (const tc_buffer*)grads,
        (tc_buffer*)m, (tc_buffer*)v, N, D, (float)c,
        (float)lr, (float)beta1, (float)beta2, (float)eps, (float)weight_decay,
        (float)bc1, (float)bc2));
}

int32_t tc_eshkol_riemannian_adam_step_sphere(void* ctx, void* params, void* grads,
                                                void* m, void* v,
                                                int32_t N, int32_t D,
                                                double lr, double beta1, double beta2,
                                                double eps, double weight_decay,
                                                double bc1, double bc2) {
    return normalize_status(tc_riemannian_adam_step_sphere(
        (tc_context*)ctx, (tc_buffer*)params, (const tc_buffer*)grads,
        (tc_buffer*)m, (tc_buffer*)v, N, D,
        (float)lr, (float)beta1, (float)beta2, (float)eps, (float)weight_decay,
        (float)bc1, (float)bc2));
}

int32_t tc_eshkol_riemannian_adam_step_euclidean(void* ctx, void* params, void* grads,
                                                   void* m, void* v,
                                                   int32_t N, int32_t D,
                                                   double lr, double beta1, double beta2,
                                                   double eps, double weight_decay,
                                                   double bc1, double bc2) {
    return normalize_status(tc_riemannian_adam_step_euclidean(
        (tc_context*)ctx, (tc_buffer*)params, (const tc_buffer*)grads,
        (tc_buffer*)m, (tc_buffer*)v, N, D,
        (float)lr, (float)beta1, (float)beta2, (float)eps, (float)weight_decay,
        (float)bc1, (float)bc2));
}

/* ---- Phase attention + Born-rule (qLLM scoring + output) ---- */

int32_t tc_eshkol_phase_attention_combine(void* ctx, void* inner_products,
                                            void* phase_diffs, void* distances,
                                            void* weights, void* gammas,
                                            void* lambdas, void* scores_out,
                                            int32_t N_pairs, int32_t M) {
    return normalize_status(tc_phase_attention_combine(
        (tc_context*)ctx,
        (const tc_buffer*)inner_products, (const tc_buffer*)phase_diffs,
        (const tc_buffer*)distances, (const tc_buffer*)weights,
        (const tc_buffer*)gammas, (const tc_buffer*)lambdas,
        (tc_buffer*)scores_out, N_pairs, M));
}

int32_t tc_eshkol_born_rule_output(void* ctx, void* h_amp, void* s_amp,
                                    void* e_amp, void* probs_out,
                                    int32_t N, int32_t V) {
    return normalize_status(tc_born_rule_output(
        (tc_context*)ctx, (const tc_buffer*)h_amp,
        (const tc_buffer*)s_amp, (const tc_buffer*)e_amp,
        (tc_buffer*)probs_out, N, V));
}

const char* tc_eshkol_last_backend(void) {
    return tc_backend_name(tc_last_backend());
}

int32_t tc_eshkol_last_backend_code(void) {
    return (int32_t)tc_last_backend();
}

const char* tc_eshkol_version(void) {
    return tc_version();
}

const char* tc_eshkol_status_string(int32_t status) {
    return tc_status_string((tc_status_t)status);
}
