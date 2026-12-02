// TensorCore WebGPU — Quantized Q4_0 & Q8_0 GEMV (GGML block layout)
// Y[M, N] = X[M, K] @ W_quant[N, K]^T
//
// Q4_0 block = 18 bytes: fp16 scale (2 bytes) + 16 packed bytes (32 4-bit weights, offset -8)
// Q8_0 block = 34 bytes: fp16 scale (2 bytes) + 32 signed int8 weights
// Packed into array<u32> for aligned WebGPU storage access.

struct QGemvParams {
    M : u32,
    N : u32,
    K : u32,
    _pad : u32,
};

@group(0) @binding(0) var<uniform>             qp : QGemvParams;
@group(0) @binding(1) var<storage, read>       X  : array<f32>;
@group(0) @binding(2) var<storage, read>       Wq : array<u32>;
@group(0) @binding(3) var<storage, read_write> Y  : array<f32>;

fn read_u8(byte_off : u32) -> u32 {
    let word = Wq[byte_off >> 2u];
    let shift = (byte_off & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn read_f16(byte_off : u32) -> f32 {
    let lo = read_u8(byte_off);
    let hi = read_u8(byte_off + 1u);
    let h = lo | (hi << 8u);
    return unpack2x16float(h).x;
}

@compute @workgroup_size(64, 1, 1)
fn tc_gemv_q4_0_f32(@builtin(global_invocation_id) gid : vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= qp.M || col >= qp.N) { return; }

    let nb = qp.K / 32u;
    let x_base = row * qp.K;
    let row_byte_base = col * nb * 18u;
    var acc : f32 = 0.0;

    for (var b : u32 = 0u; b < nb; b = b + 1u) {
        let blk = row_byte_base + b * 18u;
        let d = read_f16(blk);
        let x0 = x_base + b * 32u;
        var bsum : f32 = 0.0;
        for (var i : u32 = 0u; i < 16u; i = i + 1u) {
            let byte_val = read_u8(blk + 2u + i);
            let q0 = f32(i32(byte_val & 0x0Fu) - 8);
            let q1 = f32(i32((byte_val >> 4u) & 0x0Fu) - 8);
            bsum = fma(X[x0 + i], q0, bsum);
            bsum = fma(X[x0 + i + 16u], q1, bsum);
        }
        acc = fma(d, bsum, acc);
    }
    Y[row * qp.N + col] = acc;
}

@compute @workgroup_size(64, 1, 1)
fn tc_gemv_q8_0_f32(@builtin(global_invocation_id) gid : vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= qp.M || col >= qp.N) { return; }

    let nb = qp.K / 32u;
    let x_base = row * qp.K;
    let row_byte_base = col * nb * 34u;
    var acc : f32 = 0.0;

    for (var b : u32 = 0u; b < nb; b = b + 1u) {
        let blk = row_byte_base + b * 34u;
        let d = read_f16(blk);
        let x0 = x_base + b * 32u;
        var bsum : f32 = 0.0;
        for (var i : u32 = 0u; i < 32u; i = i + 1u) {
            let u = read_u8(blk + 2u + i);
            let q = f32(select(i32(u), i32(u) - 256, u >= 128u));
            bsum = fma(X[x0 + i], q, bsum);
        }
        acc = fma(d, bsum, acc);
    }
    Y[row * qp.N + col] = acc;
}
