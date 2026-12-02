// TensorCore WebGPU — Riemannian Geometry (Poincaré Ball) & Quantum State-Vector Gates

struct PoincareParams {
    N : u32,
    D : u32,
    c : f32,
    _pad : u32,
};

@group(0) @binding(0) var<uniform>             pp   : PoincareParams;
@group(0) @binding(1) var<storage, read>       pX   : array<f32>;
@group(0) @binding(2) var<storage, read>       pY   : array<f32>;
@group(0) @binding(3) var<storage, read_write> pOut : array<f32>;

@compute @workgroup_size(64, 1, 1)
fn tc_poincare_mobius_add_f32(@builtin(global_invocation_id) gid : vec3<u32>) {
    let row = gid.x;
    if (row >= pp.N) { return; }
    let D = pp.D;
    let c = pp.c;
    let base = row * D;

    var x2 : f32 = 0.0;
    var y2 : f32 = 0.0;
    var xy : f32 = 0.0;
    for (var d : u32 = 0u; d < D; d = d + 1u) {
        let xv = pX[base + d];
        let yv = pY[base + d];
        x2 = fma(xv, xv, x2);
        y2 = fma(yv, yv, y2);
        xy = fma(xv, yv, xy);
    }
    let a = 1.0 + 2.0 * c * xy + c * y2;
    let b = 1.0 - c * x2;
    let denom = max(1.0 + 2.0 * c * xy + c * c * x2 * y2, 1.0e-7);
    let max_norm = (1.0 - 1.0e-5) / sqrt(c);

    var n2 : f32 = 0.0;
    for (var d : u32 = 0u; d < D; d = d + 1u) {
        let v = (a * pX[base + d] + b * pY[base + d]) / denom;
        pOut[base + d] = v;
        n2 = fma(v, v, n2);
    }
    let n = sqrt(n2);
    if (n > max_norm) {
        let s = max_norm / n;
        for (var d : u32 = 0u; d < D; d = d + 1u) {
            pOut[base + d] = pOut[base + d] * s;
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn tc_poincare_distance_f32(@builtin(global_invocation_id) gid : vec3<u32>) {
    let row = gid.x;
    if (row >= pp.N) { return; }
    let D = pp.D;
    let c = pp.c;
    let base = row * D;

    var x2 : f32 = 0.0;
    var y2 : f32 = 0.0;
    var diff2 : f32 = 0.0;
    for (var d : u32 = 0u; d < D; d = d + 1u) {
        let xv = pX[base + d];
        let yv = pY[base + d];
        let df = xv - yv;
        x2 = fma(xv, xv, x2);
        y2 = fma(yv, yv, y2);
        diff2 = fma(df, df, diff2);
    }
    let denom = max((1.0 - c * x2) * (1.0 - c * y2), 1.0e-7);
    let arg = 1.0 + 2.0 * c * diff2 / denom;
    pOut[row] = acosh(max(arg, 1.0)) / sqrt(c);
}

// ---------------- Quantum 1-qubit Unitary Gate ----------------
struct QGate1Params {
    n_pairs : u32,
    qubit   : u32,
    _p0     : u32,
    _p1     : u32,
    u00_re : f32, u00_im : f32, u01_re : f32, u01_im : f32,
    u10_re : f32, u10_im : f32, u11_re : f32, u11_im : f32,
};

@group(0) @binding(0) var<uniform>             q1p   : QGate1Params;
@group(0) @binding(1) var<storage, read_write> q1st  : array<f32>;

@compute @workgroup_size(64, 1, 1)
fn tc_qstate_apply_1q(@builtin(global_invocation_id) gid : vec3<u32>) {
    let pair = gid.x;
    if (pair >= q1p.n_pairs) { return; }
    let step = 1u << q1p.qubit;
    let low_mask = step - 1u;
    let i0 = ((pair & ~low_mask) << 1u) | (pair & low_mask);
    let i1 = i0 | step;

    let a_re = q1st[2u * i0];
    let a_im = q1st[2u * i0 + 1u];
    let b_re = q1st[2u * i1];
    let b_im = q1st[2u * i1 + 1u];

    q1st[2u * i0]      = q1p.u00_re * a_re - q1p.u00_im * a_im + q1p.u01_re * b_re - q1p.u01_im * b_im;
    q1st[2u * i0 + 1u] = q1p.u00_re * a_im + q1p.u00_im * a_re + q1p.u01_re * b_im + q1p.u01_im * b_re;
    q1st[2u * i1]      = q1p.u10_re * a_re - q1p.u10_im * a_im + q1p.u11_re * b_re - q1p.u11_im * b_im;
    q1st[2u * i1 + 1u] = q1p.u10_re * a_im + q1p.u10_im * a_re + q1p.u11_re * b_im + q1p.u11_im * b_re;
}
