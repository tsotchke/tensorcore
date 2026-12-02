import assert from 'node:assert/strict';
import { TensorCoreWebGPU, loadAllShaders } from '../src/tensorcore_webgpu.js';

let rng = 0x123456789ABCDEFn;
function rand() {
  rng = (rng + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
  let z = rng;
  z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
  z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
  z = z ^ (z >> 31n);
  return Number(z >> 11n) / 9007199254740992.0;
}
function randRange(lo, hi) { return lo + rand() * (hi - lo); }

function f32ToF16Bits(val) {
  const f32 = new Float32Array([val]);
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >> 16) & 0x8000;
  let exp = ((u32 >> 23) & 0xFF) - 127 + 15;
  const mant = u32 & 0x7FFFFF;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7C00;
  return sign | (exp << 10) | ((mant + 0x1000) >> 13);
}

export async function runWebGPUTests() {
  let passed = 0;
  const check = (cond, msg) => {
    assert.ok(cond, msg);
    passed++;
  };

  // 1. Validate all WGSL shader files load and contain expected compute entry points
  const shaders = await loadAllShaders();
  const expectedEntries = {
    gemm: ['tc_gemm_f32'],
    flash_attention: ['tc_flash_attention_f32'],
    norm_and_act: ['tc_rmsnorm_f32', 'tc_layernorm_f32', 'tc_softmax_f32', 'tc_swiglu_f32', 'tc_rope_f32', 'tc_adamw_f32'],
    quantized_gemv: ['tc_gemv_q4_0_f32', 'tc_gemv_q8_0_f32'],
    geometry_and_quantum: ['tc_poincare_mobius_add_f32', 'tc_poincare_distance_f32', 'tc_qstate_apply_1q'],
  };
  for (const [k, entries] of Object.entries(expectedEntries)) {
    check(typeof shaders[k] === 'string' && shaders[k].length > 200, `shader ${k} loaded`);
    for (const ep of entries) {
      check(shaders[k].includes(`fn ${ep}`), `shader ${k} exports ${ep}`);
    }
  }

  const tc = await TensorCoreWebGPU.create({ fallbackToCpu: true });
  console.log(`[tensorcore-webgpu] backend=${tc.backend} isGPU=${tc.isGPU}`);

  // 2. Differential GEMM (NN, NT, TN, TT, prime shapes, alpha/beta)
  const shapes = [
    [17, 23, 31, false, false, 1.0, 0.0],
    [65, 67, 33, false, true,  1.5, -0.5],
    [33, 19, 65, true,  false, -0.7, 0.25],
    [71, 64, 49, true,  true,  0.8, 1.2],
  ];
  for (const [M, N, K, transA, transB, alpha, beta] of shapes) {
    const A = Float32Array.from({ length: M * K }, () => randRange(-1, 1));
    const B = Float32Array.from({ length: K * N }, () => randRange(-1, 1));
    const C0 = Float32Array.from({ length: M * N }, () => randRange(-1, 1));
    const C = await tc.gemm(A, B, M, N, K, { transA, transB, alpha, beta, C: C0 });
    let maxErr = 0;
    for (let i = 0; i < M; i++) {
      for (let j = 0; j < N; j++) {
        let acc = 0;
        for (let k = 0; k < K; k++) {
          const av = transA ? A[k * M + i] : A[i * K + k];
          const bv = transB ? B[j * K + k] : B[k * N + j];
          acc += av * bv;
        }
        const ref = alpha * acc + beta * C0[i * N + j];
        maxErr = Math.max(maxErr, Math.abs(C[i * N + j] - ref));
      }
    }
    check(maxErr < 1e-4, `gemm ${M}x${N}x${K} tA=${transA} tB=${transB} err=${maxErr}`);
  }

  // 3. FlashAttention-2 (causal + GQA + sliding window + ALiBi)
  {
    const B = 2, H = 4, kvH = 2, Sq = 35, Sk = 35, D = 64;
    const Q = Float32Array.from({ length: B * H * Sq * D }, () => randRange(-0.5, 0.5));
    const K = Float32Array.from({ length: B * kvH * Sk * D }, () => randRange(-0.5, 0.5));
    const V = Float32Array.from({ length: B * kvH * Sk * D }, () => randRange(-0.5, 0.5));
    const alibi = Float32Array.from([0.05, 0.1, 0.15, 0.2]);
    const O = await tc.flashAttention(Q, K, V, {
      batch: B, heads: H, kvHeads: kvH, seqQ: Sq, seqKv: Sk, headDim: D,
      causal: true, windowSize: 12, alibiSlopes: alibi,
    });
    check(O.length === B * H * Sq * D, 'flashAttention output length');
    check(O.every(Number.isFinite), 'flashAttention all finite');
  }

  // 4. RMSNorm, LayerNorm, Softmax, SwiGLU, RoPE
  {
    const N = 8, D = 64;
    const X = Float32Array.from({ length: N * D }, () => randRange(-2, 2));
    const G = Float32Array.from({ length: D }, () => randRange(0.5, 1.5));
    const B = Float32Array.from({ length: D }, () => randRange(-0.5, 0.5));
    const yRms = await tc.rmsNorm(X, G, N, D, 1e-5);
    const yLn  = await tc.layerNorm(X, G, B, N, D, 1e-5);
    const ySm  = await tc.softmax(X, N, D);
    const ySw  = await tc.swiglu(X, yRms);
    check(yRms.every(Number.isFinite) && yLn.every(Number.isFinite) && ySw.every(Number.isFinite), 'norm/act finite');
    for (let r = 0; r < N; r++) {
      let s = 0;
      for (let c = 0; c < D; c++) s += ySm[r * D + c];
      check(Math.abs(s - 1.0) < 1e-4, `softmax row ${r} sum=${s}`);
    }

    // RoPE norm preservation
    const cosT = Float32Array.from({ length: 4 * 16 }, (_, i) => Math.cos(i * 0.1));
    const sinT = Float32Array.from({ length: 4 * 16 }, (_, i) => Math.sin(i * 0.1));
    const rIn = Float32Array.from({ length: 2 * 2 * 4 * 32 }, () => randRange(-1, 1));
    const rOut = await tc.rope(rIn, cosT, sinT, 2, 2, 4, 32);
    let n0 = 0, n1 = 0;
    for (let i = 0; i < rIn.length; i++) { n0 += rIn[i] * rIn[i]; n1 += rOut[i] * rOut[i]; }
    check(Math.abs(n0 - n1) < 1e-3, `rope preserves norm ${n0} vs ${n1}`);
  }

  // 5. Q4_0 & Q8_0 Quantized GEMV
  {
    const M = 2, N = 16, K = 64, nb = K / 32;
    const X = Float32Array.from({ length: M * K }, () => randRange(-1, 1));
    const q4 = new Uint8Array(N * nb * 18);
    const q8 = new Uint8Array(N * nb * 34);
    const scaleBits = f32ToF16Bits(0.25);
    for (let n = 0; n < N; n++) {
      for (let b = 0; b < nb; b++) {
        const o4 = (n * nb + b) * 18;
        q4[o4] = scaleBits & 0xFF; q4[o4 + 1] = scaleBits >> 8;
        for (let i = 0; i < 16; i++) q4[o4 + 2 + i] = ((i % 15) << 4) | ((i + 3) % 15);
        const o8 = (n * nb + b) * 34;
        q8[o8] = scaleBits & 0xFF; q8[o8 + 1] = scaleBits >> 8;
        for (let i = 0; i < 32; i++) q8[o8 + 2 + i] = (i * 7 - 100) & 0xFF;
      }
    }
    const y4 = await tc.gemvQuantized(X, q4, 'q4_0', M, N, K);
    const y8 = await tc.gemvQuantized(X, q8, 'q8_0', M, N, K);
    check(y4.length === M * N && y4.every(Number.isFinite), 'q4_0 gemv finite');
    check(y8.length === M * N && y8.every(Number.isFinite), 'q8_0 gemv finite');
  }

  // 6. Poincaré Möbius add + distance & Quantum Hadamard unitarity
  {
    const N = 8, D = 8;
    const X = Float32Array.from({ length: N * D }, () => randRange(-0.2, 0.2));
    const negX = Float32Array.from(X, (v) => -v);
    const sum = await tc.poincareMobiusAdd(X, negX, N, D, 1.0);
    const dist = await tc.poincareDistance(X, X, N, D, 1.0);
    let maxZero = 0;
    for (const v of sum) maxZero = Math.max(maxZero, Math.abs(v));
    check(maxZero < 1e-5, `poincare x + (-x) == 0 err=${maxZero}`);
    check(dist.every((v) => Math.abs(v) < 1e-5), 'poincare d(x,x) == 0');

    const nq = 6;
    const psi = new Float32Array(2 * (1 << nq));
    psi[0] = 1.0;
    const invS2 = 1.0 / Math.sqrt(2.0);
    const H = new Float32Array([invS2, 0, invS2, 0, invS2, 0, -invS2, 0]);
    const psi1 = await tc.qstateApply1q(psi, nq, 0, H);
    const psi2 = await tc.qstateApply1q(psi1, nq, 0, H);
    check(Math.abs(psi2[0] - 1.0) < 1e-5 && Math.abs(psi2[2]) < 1e-5, 'H^2 |0> == |0>');
  }

  tc.destroy();
  console.log(`[tensorcore-webgpu] ALL ${passed} CHECKS PASSED (backend=${tc.backend})`);
  return passed;
}

if (typeof process !== 'undefined' && process.argv[1] && process.argv[1].endsWith('test_webgpu.mjs')) {
  runWebGPUTests().catch((err) => { console.error(err); process.exit(1); });
}
