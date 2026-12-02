// TensorCore WebGPU — Normalization, Activation, RoPE, Softmax, and AdamW Compute Shaders

struct RowParams {
    N   : u32,
    D   : u32,
    eps : f32,
    _p  : u32,
};

// ---------------- RMSNorm ----------------
@group(0) @binding(0) var<uniform>             rms_p : RowParams;
@group(0) @binding(1) var<storage, read>       rms_X : array<f32>;
@group(0) @binding(2) var<storage, read>       rms_G : array<f32>;
@group(0) @binding(3) var<storage, read_write> rms_Y : array<f32>;

var<workgroup> wg_reduce : array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn tc_rmsnorm_f32(
    @builtin(workgroup_id)        wg_id : vec3<u32>,
    @builtin(local_invocation_id) lid   : vec3<u32>
) {
    let row = wg_id.x;
    if (row >= rms_p.N) { return; }
    let tid = lid.x;
    let D = rms_p.D;
    let base = row * D;

    var sum_sq : f32 = 0.0;
    for (var i : u32 = tid; i < D; i = i + 256u) {
        let x = rms_X[base + i];
        sum_sq = fma(x, x, sum_sq);
    }
    wg_reduce[tid] = sum_sq;
    workgroupBarrier();

    for (var s : u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s];
        }
        workgroupBarrier();
    }

    let rstd = inverseSqrt(wg_reduce[0] / f32(D) + rms_p.eps);
    for (var i : u32 = tid; i < D; i = i + 256u) {
        rms_Y[base + i] = rms_X[base + i] * rstd * rms_G[i];
    }
}

// ---------------- LayerNorm ----------------
@group(0) @binding(0) var<uniform>             ln_p : RowParams;
@group(0) @binding(1) var<storage, read>       ln_X : array<f32>;
@group(0) @binding(2) var<storage, read>       ln_G : array<f32>;
@group(0) @binding(3) var<storage, read>       ln_B : array<f32>;
@group(0) @binding(4) var<storage, read_write> ln_Y : array<f32>;

@compute @workgroup_size(256, 1, 1)
fn tc_layernorm_f32(
    @builtin(workgroup_id)        wg_id : vec3<u32>,
    @builtin(local_invocation_id) lid   : vec3<u32>
) {
    let row = wg_id.x;
    if (row >= ln_p.N) { return; }
    let tid = lid.x;
    let D = ln_p.D;
    let base = row * D;

    var s1 : f32 = 0.0;
    for (var i : u32 = tid; i < D; i = i + 256u) {
        s1 = s1 + ln_X[base + i];
    }
    wg_reduce[tid] = s1;
    workgroupBarrier();
    for (var s : u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    let mean = wg_reduce[0] / f32(D);
    workgroupBarrier();

    var s2 : f32 = 0.0;
    for (var i : u32 = tid; i < D; i = i + 256u) {
        let d = ln_X[base + i] - mean;
        s2 = fma(d, d, s2);
    }
    wg_reduce[tid] = s2;
    workgroupBarrier();
    for (var s : u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    let rstd = inverseSqrt(wg_reduce[0] / f32(D) + ln_p.eps);
    for (var i : u32 = tid; i < D; i = i + 256u) {
        ln_Y[base + i] = fma((ln_X[base + i] - mean) * rstd, ln_G[i], ln_B[i]);
    }
}

// ---------------- Softmax ----------------
@group(0) @binding(0) var<uniform>             sm_p : RowParams;
@group(0) @binding(1) var<storage, read>       sm_X : array<f32>;
@group(0) @binding(2) var<storage, read_write> sm_Y : array<f32>;

@compute @workgroup_size(256, 1, 1)
fn tc_softmax_f32(
    @builtin(workgroup_id)        wg_id : vec3<u32>,
    @builtin(local_invocation_id) lid   : vec3<u32>
) {
    let row = wg_id.x;
    if (row >= sm_p.N) { return; }
    let tid = lid.x;
    let D = sm_p.D;
    let base = row * D;

    var local_max : f32 = -3.402823466e+38;
    for (var i : u32 = tid; i < D; i = i + 256u) {
        local_max = max(local_max, sm_X[base + i]);
    }
    wg_reduce[tid] = local_max;
    workgroupBarrier();
    for (var s : u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = max(wg_reduce[tid], wg_reduce[tid + s]); }
        workgroupBarrier();
    }
    let rmax = wg_reduce[0];
    workgroupBarrier();

    var local_sum : f32 = 0.0;
    for (var i : u32 = tid; i < D; i = i + 256u) {
        let e = exp(sm_X[base + i] - rmax);
        sm_Y[base + i] = e;
        local_sum = local_sum + e;
    }
    wg_reduce[tid] = local_sum;
    workgroupBarrier();
    for (var s : u32 = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    let inv = 1.0 / wg_reduce[0];
    for (var i : u32 = tid; i < D; i = i + 256u) {
        sm_Y[base + i] = sm_Y[base + i] * inv;
    }
}

// ---------------- SwiGLU ----------------
struct VecParams {
    n : u32,
    _p0 : u32,
    _p1 : u32,
    _p2 : u32,
};

@group(0) @binding(0) var<uniform>             sg_p    : VecParams;
@group(0) @binding(1) var<storage, read>       sg_gate : array<f32>;
@group(0) @binding(2) var<storage, read>       sg_up   : array<f32>;
@group(0) @binding(3) var<storage, read_write> sg_out  : array<f32>;

@compute @workgroup_size(256, 1, 1)
fn tc_swiglu_f32(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x;
    if (i >= sg_p.n) { return; }
    let g = sg_gate[i];
    let sig = 1.0 / (1.0 + exp(-g));
    sg_out[i] = (g * sig) * sg_up[i];
}

// ---------------- RoPE (in-place on [B, H, S, D]) ----------------
struct RopeParams {
    batch    : u32,
    heads    : u32,
    seq      : u32,
    head_dim : u32,
};

@group(0) @binding(0) var<uniform>             rp_p   : RopeParams;
@group(0) @binding(1) var<storage, read_write> rp_X   : array<f32>;
@group(0) @binding(2) var<storage, read>       rp_cos : array<f32>;
@group(0) @binding(3) var<storage, read>       rp_sin : array<f32>;

@compute @workgroup_size(256, 1, 1)
fn tc_rope_f32(@builtin(global_invocation_id) gid : vec3<u32>) {
    let half_d = rp_p.head_dim / 2u;
    let total_pairs = rp_p.batch * rp_p.heads * rp_p.seq * half_d;
    let idx = gid.x;
    if (idx >= total_pairs) { return; }

    let d = idx % half_d;
    let rem0 = idx / half_d;
    let s = rem0 % rp_p.seq;
    let bh = rem0 / rp_p.seq;

    let x_base = (bh * rp_p.seq + s) * rp_p.head_dim;
    let c = rp_cos[s * half_d + d];
    let sn = rp_sin[s * half_d + d];
    let x0 = rp_X[x_base + d];
    let x1 = rp_X[x_base + half_d + d];
    rp_X[x_base + d]          = x0 * c - x1 * sn;
    rp_X[x_base + half_d + d] = x0 * sn + x1 * c;
}

// ---------------- AdamW Step ----------------
struct AdamWParams {
    n     : u32,
    lr    : f32,
    beta1 : f32,
    beta2 : f32,
    eps   : f32,
    wd    : f32,
    bc1   : f32,
    bc2   : f32,
};

@group(0) @binding(0) var<uniform>             aw_p : AdamWParams;
@group(0) @binding(1) var<storage, read_write> aw_P : array<f32>;
@group(0) @binding(2) var<storage, read_write> aw_M : array<f32>;
@group(0) @binding(3) var<storage, read_write> aw_V : array<f32>;
@group(0) @binding(4) var<storage, read>       aw_G : array<f32>;

@compute @workgroup_size(256, 1, 1)
fn tc_adamw_f32(@builtin(global_invocation_id) gid : vec3<u32>) {
    let i = gid.x;
    if (i >= aw_p.n) { return; }
    let g = aw_G[i];
    let m = aw_p.beta1 * aw_M[i] + (1.0 - aw_p.beta1) * g;
    let v = aw_p.beta2 * aw_V[i] + (1.0 - aw_p.beta2) * g * g;
    aw_M[i] = m;
    aw_V[i] = v;
    let m_hat = m / aw_p.bc1;
    let v_hat = v / aw_p.bc2;
    let p_decayed = aw_P[i] * (1.0 - aw_p.lr * aw_p.wd);
    aw_P[i] = p_decayed - aw_p.lr * m_hat / (sqrt(v_hat) + aw_p.eps);
}
