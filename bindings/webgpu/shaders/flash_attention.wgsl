// TensorCore WebGPU — FlashAttention-2 Forward (Online Softmax, Causal, GQA, Sliding Window, ALiBi)
// Q: [batch, heads, seq_q, head_dim]
// K, V: [batch, kv_heads, seq_kv, head_dim]
// O: [batch, heads, seq_q, head_dim]

struct AttnParams {
    batch        : u32,
    heads        : u32,
    kv_heads     : u32,
    seq_q        : u32,
    seq_kv       : u32,
    head_dim     : u32,
    causal       : u32,
    window_size  : u32,
    use_alibi    : u32,
    scale        : f32,
    _pad0        : u32,
    _pad1        : u32,
};

@group(0) @binding(0) var<uniform>             params : AttnParams;
@group(0) @binding(1) var<storage, read>       Q      : array<f32>;
@group(0) @binding(2) var<storage, read>       K      : array<f32>;
@group(0) @binding(3) var<storage, read>       V      : array<f32>;
@group(0) @binding(4) var<storage, read>       Alibi  : array<f32>;
@group(0) @binding(5) var<storage, read_write> O      : array<f32>;

const BC : u32 = 16u;
const MAX_D : u32 = 128u;

// Each thread in a 64-thread workgroup handles one query row for (batch, head).
// K and V tiles of size [BC, head_dim] are staged into workgroup memory.
var<workgroup> Ks : array<f32, 2048>; // 16 * 128
var<workgroup> Vs : array<f32, 2048>; // 16 * 128

@compute @workgroup_size(64, 1, 1)
fn tc_flash_attention_f32(
    @builtin(workgroup_id)        wg_id : vec3<u32>,
    @builtin(local_invocation_id) lid   : vec3<u32>
) {
    let tid = lid.x;
    let bh = wg_id.y;
    let b  = bh / params.heads;
    let h  = bh % params.heads;
    if (b >= params.batch) {
        return;
    }

    let q_idx = wg_id.x * 64u + tid;
    let q_valid = q_idx < params.seq_q;
    let D = params.head_dim;
    let group_sz = params.heads / params.kv_heads;
    let kvh = h / group_sz;

    let q_base  = ((b * params.heads + h) * params.seq_q + min(q_idx, params.seq_q - 1u)) * D;
    let kv_head_base = (b * params.kv_heads + kvh) * params.seq_kv * D;
    let slope = select(0.0, Alibi[h], params.use_alibi != 0u);

    var q_reg : array<f32, 128>;
    var o_acc : array<f32, 128>;
    for (var d : u32 = 0u; d < D; d = d + 1u) {
        q_reg[d] = select(0.0, Q[q_base + d], q_valid);
        o_acc[d] = 0.0;
    }

    var m_i : f32 = -3.402823466e+38;
    var l_i : f32 = 0.0;

    let num_kv_tiles = (params.seq_kv + BC - 1u) / BC;
    for (var tile : u32 = 0u; tile < num_kv_tiles; tile = tile + 1u) {
        let k0 = tile * BC;

        // Cooperative load of K and V tiles [BC, D]
        let tile_elems = BC * D;
        for (var idx : u32 = tid; idx < tile_elems; idx = idx + 64u) {
            let kr = idx / D;
            let kd = idx % D;
            let gk = k0 + kr;
            if (gk < params.seq_kv) {
                let off = kv_head_base + gk * D + kd;
                Ks[kr * MAX_D + kd] = K[off];
                Vs[kr * MAX_D + kd] = V[off];
            } else {
                Ks[kr * MAX_D + kd] = 0.0;
                Vs[kr * MAX_D + kd] = 0.0;
            }
        }
        workgroupBarrier();

        if (q_valid) {
            var scores : array<f32, 16>;
            var tile_max : f32 = -3.402823466e+38;

            for (var c : u32 = 0u; c < BC; c = c + 1u) {
                let gk = k0 + c;
                var masked = gk >= params.seq_kv;
                if (!masked && params.causal != 0u && gk > q_idx) {
                    masked = true;
                }
                if (!masked && params.window_size > 0u) {
                    if (q_idx > gk + params.window_size) {
                        masked = true;
                    }
                    if (params.causal == 0u && gk > q_idx + params.window_size) {
                        masked = true;
                    }
                }
                if (masked) {
                    scores[c] = -3.402823466e+38;
                } else {
                    var dot : f32 = 0.0;
                    for (var d : u32 = 0u; d < D; d = d + 1u) {
                        dot = fma(q_reg[d], Ks[c * MAX_D + d], dot);
                    }
                    var s = dot * params.scale;
                    if (params.use_alibi != 0u) {
                        s = s - slope * (f32(q_idx) - f32(gk));
                    }
                    scores[c] = s;
                    if (s > tile_max) {
                        tile_max = s;
                    }
                }
            }

            if (tile_max > -1.0e30) {
                let m_new = max(m_i, tile_max);
                let alpha = select(0.0, exp(m_i - m_new), m_i > -1.0e30);
                var l_tile : f32 = 0.0;

                for (var d : u32 = 0u; d < D; d = d + 1u) {
                    o_acc[d] = o_acc[d] * alpha;
                }

                for (var c : u32 = 0u; c < BC; c = c + 1u) {
                    if (scores[c] > -1.0e30) {
                        let p = exp(scores[c] - m_new);
                        l_tile = l_tile + p;
                        for (var d : u32 = 0u; d < D; d = d + 1u) {
                            o_acc[d] = fma(p, Vs[c * MAX_D + d], o_acc[d]);
                        }
                    }
                }

                l_i = l_i * alpha + l_tile;
                m_i = m_new;
            }
        }
        workgroupBarrier();
    }

    if (q_valid) {
        let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
        for (var d : u32 = 0u; d < D; d = d + 1u) {
            O[q_base + d] = o_acc[d] * inv_l;
        }
    }
}
