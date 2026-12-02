// TensorCore WebGPU — Tiled Shared-Memory GEMM (FP32, NN/NT/TN/TT, alpha/beta)
// C[M, N] = alpha * op(A) @ op(B) + beta * C[M, N]
//
// 16x16 workgroup computing a 64x64 output tile (4x4 register blocking per thread)
// with +1 padded workgroup shared memory to eliminate bank conflicts.

struct GemmParams {
    M       : u32,
    N       : u32,
    K       : u32,
    transA  : u32,  // 0 = row-major [M, K], 1 = transposed [K, M]
    transB  : u32,  // 0 = row-major [K, N], 1 = transposed [N, K]
    alpha   : f32,
    beta    : f32,
    _pad    : u32,
};

@group(0) @binding(0) var<uniform>             params : GemmParams;
@group(0) @binding(1) var<storage, read>       A      : array<f32>;
@group(0) @binding(2) var<storage, read>       B      : array<f32>;
@group(0) @binding(3) var<storage, read_write> C      : array<f32>;

const WG : u32 = 16u;
const TM : u32 = 4u;
const TN : u32 = 4u;
const BM : u32 = 64u;   // WG * TM
const BN : u32 = 64u;   // WG * TN
const BK : u32 = 16u;
const AS_STRIDE : u32 = 17u; // BK + 1 (bank-conflict-free)
const BS_STRIDE : u32 = 65u; // BN + 1 (bank-conflict-free)

var<workgroup> As : array<f32, 1088>; // BM * AS_STRIDE = 64 * 17
var<workgroup> Bs : array<f32, 1040>; // BK * BS_STRIDE = 16 * 65

fn loadA(row : u32, col : u32) -> f32 {
    if (row >= params.M || col >= params.K) {
        return 0.0;
    }
    if (params.transA == 0u) {
        return A[row * params.K + col];
    }
    return A[col * params.M + row];
}

fn loadB(row : u32, col : u32) -> f32 {
    if (row >= params.K || col >= params.N) {
        return 0.0;
    }
    if (params.transB == 0u) {
        return B[row * params.N + col];
    }
    return B[col * params.K + row];
}

@compute @workgroup_size(16, 16, 1)
fn tc_gemm_f32(
    @builtin(workgroup_id)        wg_id : vec3<u32>,
    @builtin(local_invocation_id) lid   : vec3<u32>
) {
    let tx = lid.x; // 0..15 -> N axis
    let ty = lid.y; // 0..15 -> M axis
    let tid = ty * WG + tx;

    let row_base = wg_id.y * BM;
    let col_base = wg_id.x * BN;

    var acc : array<array<f32, 4>, 4>;
    for (var i : u32 = 0u; i < TM; i = i + 1u) {
        for (var j : u32 = 0u; j < TN; j = j + 1u) {
            acc[i][j] = 0.0;
        }
    }

    let num_tiles = (params.K + BK - 1u) / BK;
    for (var t : u32 = 0u; t < num_tiles; t = t + 1u) {
        let k0 = t * BK;

        // Cooperative load of As [BM, BK] = 64x16 = 1024 floats (4 per thread)
        for (var s : u32 = 0u; s < 4u; s = s + 1u) {
            let idx = tid + s * 256u;
            let r = idx / BK;
            let c = idx % BK;
            As[r * AS_STRIDE + c] = loadA(row_base + r, k0 + c);
        }

        // Cooperative load of Bs [BK, BN] = 16x64 = 1024 floats (4 per thread)
        for (var s : u32 = 0u; s < 4u; s = s + 1u) {
            let idx = tid + s * 256u;
            let r = idx / BN;
            let c = idx % BN;
            Bs[r * BS_STRIDE + c] = loadB(k0 + r, col_base + c);
        }

        workgroupBarrier();

        // 4x4 outer-product register accumulation
        for (var k : u32 = 0u; k < BK; k = k + 1u) {
            var a_reg : array<f32, 4>;
            var b_reg : array<f32, 4>;
            for (var i : u32 = 0u; i < TM; i = i + 1u) {
                a_reg[i] = As[(ty * TM + i) * AS_STRIDE + k];
            }
            for (var j : u32 = 0u; j < TN; j = j + 1u) {
                b_reg[j] = Bs[k * BS_STRIDE + (tx * TN + j)];
            }
            for (var i : u32 = 0u; i < TM; i = i + 1u) {
                let av = a_reg[i];
                for (var j : u32 = 0u; j < TN; j = j + 1u) {
                    acc[i][j] = fma(av, b_reg[j], acc[i][j]);
                }
            }
        }

        workgroupBarrier();
    }

    // Epilogue: C = alpha * acc + beta * C
    for (var i : u32 = 0u; i < TM; i = i + 1u) {
        let row = row_base + ty * TM + i;
        if (row < params.M) {
            for (var j : u32 = 0u; j < TN; j = j + 1u) {
                let col = col_base + tx * TN + j;
                if (col < params.N) {
                    let c_idx = row * params.N + col;
                    var out_val = params.alpha * acc[i][j];
                    if (params.beta != 0.0) {
                        out_val = fma(params.beta, C[c_idx], out_val);
                    }
                    C[c_idx] = out_val;
                }
            }
        }
    }
}
