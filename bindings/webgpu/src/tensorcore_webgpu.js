/**
 * TensorCore WebGPU Runtime (`@tsotchke/tensorcore-webgpu` v0.2.0)
 *
 * Executes TensorCore compute shaders on any WebGPU-capable browser, Electron,
 * Deno, or Dawn runtime, with automatic FP64-accurate CPU fallback when
 * `navigator.gpu` is unavailable.
 */

const SHADER_FILES = {
  gemm: '../shaders/gemm.wgsl',
  flash_attention: '../shaders/flash_attention.wgsl',
  norm_and_act: '../shaders/norm_and_act.wgsl',
  quantized_gemv: '../shaders/quantized_gemv.wgsl',
  geometry_and_quantum: '../shaders/geometry_and_quantum.wgsl',
};

async function loadShaderSource(relPath) {
  const url = new URL(relPath, import.meta.url);
  if (url.protocol === 'file:') {
    const fs = await import('node:fs/promises');
    return fs.readFile(url, 'utf8');
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch WGSL shader ${url}: ${resp.status}`);
  return resp.text();
}

export async function loadAllShaders() {
  const out = {};
  for (const [k, rel] of Object.entries(SHADER_FILES)) {
    out[k] = await loadShaderSource(rel);
  }
  return out;
}

function nextPow2(n) {
  let p = 256;
  while (p < n) p <<= 1;
  return p;
}

function f16BitsToF32(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1F;
  const m = h & 0x03FF;
  if (e === 0) return m === 0 ? s * 0 : s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m === 0 ? s * Infinity : NaN;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

class GPUBufferPool {
  constructor(device) {
    this.device = device;
    this.buckets = new Map();
  }
  acquire(size, usage) {
    const aligned = Math.max(4, nextPow2(size));
    const key = `${aligned}:${usage}`;
    const list = this.buckets.get(key);
    if (list && list.length > 0) return list.pop();
    return this.device.createBuffer({ size: aligned, usage });
  }
  release(buf, usage) {
    const key = `${buf.size}:${usage}`;
    let list = this.buckets.get(key);
    if (!list) { list = []; this.buckets.set(key, list); }
    if (list.length < 16) list.push(buf);
    else buf.destroy();
  }
  destroy() {
    for (const list of this.buckets.values()) {
      for (const b of list) b.destroy();
    }
    this.buckets.clear();
  }
}

export class TensorCoreWebGPU {
  constructor(device, adapterInfo, shaders) {
    this.device = device;
    this.adapterInfo = adapterInfo || { vendor: 'cpu-fallback', architecture: 'js-fp64' };
    this.shaders = shaders || {};
    this.pipelines = new Map();
    this.modules = new Map();
    this.pool = device ? new GPUBufferPool(device) : null;
  }

  get isGPU() {
    return this.device !== null;
  }

  get backend() {
    return this.device ? 'webgpu' : 'cpu-fallback';
  }

  static async create(options = {}) {
    const { powerPreference = 'high-performance', fallbackToCpu = true } = options;
    const shaders = await loadAllShaders();

    const gpu = (typeof navigator !== 'undefined' && navigator.gpu)
      ? navigator.gpu
      : (typeof globalThis !== 'undefined' && globalThis.navigator && globalThis.navigator.gpu)
        ? globalThis.navigator.gpu
        : null;

    if (!gpu) {
      if (!fallbackToCpu) throw new Error('WebGPU is not available in this environment');
      return new TensorCoreWebGPU(null, null, shaders);
    }

    const adapter = await gpu.requestAdapter({ powerPreference });
    if (!adapter) {
      if (!fallbackToCpu) throw new Error('No WebGPU adapter available');
      return new TensorCoreWebGPU(null, null, shaders);
    }

    const limits = {};
    if (adapter.limits) {
      if (adapter.limits.maxStorageBufferBindingSize) {
        limits.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
      }
      if (adapter.limits.maxBufferSize) {
        limits.maxBufferSize = adapter.limits.maxBufferSize;
      }
    }

    const device = await adapter.requestDevice({ requiredLimits: limits });
    const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
    return new TensorCoreWebGPU(device, info, shaders);
  }

  destroy() {
    if (this.pool) this.pool.destroy();
    if (this.device) {
      this.device.destroy();
      this.device = null;
    }
  }

  _getPipeline(shaderKey, entryPoint) {
    const cacheKey = `${shaderKey}:${entryPoint}`;
    let p = this.pipelines.get(cacheKey);
    if (p) return p;

    let mod = this.modules.get(shaderKey);
    if (!mod) {
      mod = this.device.createShaderModule({ label: shaderKey, code: this.shaders[shaderKey] });
      this.modules.set(shaderKey, mod);
    }
    p = this.device.createComputePipeline({
      label: cacheKey,
      layout: 'auto',
      compute: { module: mod, entryPoint },
    });
    this.pipelines.set(cacheKey, p);
    return p;
  }

  async _runCompute(shaderKey, entryPoint, uniformBytes, inputs, outputSpec, workgroups) {
    const device = this.device;
    const pipeline = this._getPipeline(shaderKey, entryPoint);

    const uUsage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const uBuf = this.pool.acquire(Math.max(16, uniformBytes.byteLength), uUsage);
    device.queue.writeBuffer(uBuf, 0, uniformBytes);

    const inUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const inBufs = inputs.map((arr) => {
      const b = this.pool.acquire(Math.max(4, arr.byteLength), inUsage);
      device.queue.writeBuffer(b, 0, arr);
      return b;
    });

    const rwUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const outBufs = outputSpec.map((spec) => {
      const b = this.pool.acquire(Math.max(4, spec.byteLength), rwUsage);
      if (spec.initial) device.queue.writeBuffer(b, 0, spec.initial);
      return b;
    });

    const entries = [{ binding: 0, resource: { buffer: uBuf } }];
    let bindIdx = 1;
    for (const b of inBufs) entries.push({ binding: bindIdx++, resource: { buffer: b } });
    for (const b of outBufs) entries.push({ binding: bindIdx++, resource: { buffer: b } });

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });

    const readUsage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
    const readBufs = outputSpec.map((spec) =>
      device.createBuffer({ size: Math.max(4, spec.byteLength), usage: readUsage })
    );

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups[0], workgroups[1] || 1, workgroups[2] || 1);
    pass.end();

    for (let i = 0; i < outBufs.length; i++) {
      encoder.copyBufferToBuffer(outBufs[i], 0, readBufs[i], 0, outputSpec[i].byteLength);
    }
    device.queue.submit([encoder.finish()]);

    const results = [];
    for (let i = 0; i < readBufs.length; i++) {
      await readBufs[i].mapAsync(GPUMapMode.READ);
      const copy = new Float32Array(readBufs[i].getMappedRange(0, outputSpec[i].byteLength).slice(0));
      readBufs[i].unmap();
      readBufs[i].destroy();
      results.push(copy);
    }

    this.pool.release(uBuf, uUsage);
    for (const b of inBufs) this.pool.release(b, inUsage);
    for (const b of outBufs) this.pool.release(b, rwUsage);
    return results;
  }

  /* =======================================================================
   * 1. GEMM: C = alpha * op(A) @ op(B) + beta * C
   * ======================================================================= */
  async gemm(A, B, M, N, K, opts = {}) {
    const { transA = false, transB = false, alpha = 1.0, beta = 0.0, C = null } = opts;
    const aArr = A instanceof Float32Array ? A : Float32Array.from(A);
    const bArr = B instanceof Float32Array ? B : Float32Array.from(B);
    const cInit = C ? (C instanceof Float32Array ? C : Float32Array.from(C)) : new Float32Array(M * N);

    if (this.device) {
      const u = new ArrayBuffer(32);
      const u32 = new Uint32Array(u);
      const f32 = new Float32Array(u);
      u32[0] = M; u32[1] = N; u32[2] = K;
      u32[3] = transA ? 1 : 0; u32[4] = transB ? 1 : 0;
      f32[5] = alpha; f32[6] = beta; u32[7] = 0;
      const [out] = await this._runCompute(
        'gemm', 'tc_gemm_f32', new Uint8Array(u),
        [aArr, bArr],
        [{ byteLength: M * N * 4, initial: beta !== 0.0 ? cInit : null }],
        [Math.ceil(N / 64), Math.ceil(M / 64), 1]
      );
      return out;
    }

    const out = new Float32Array(M * N);
    for (let i = 0; i < M; i++) {
      for (let j = 0; j < N; j++) {
        let acc = 0.0;
        for (let k = 0; k < K; k++) {
          const av = transA ? aArr[k * M + i] : aArr[i * K + k];
          const bv = transB ? bArr[j * K + k] : bArr[k * N + j];
          acc += av * bv;
        }
        out[i * N + j] = alpha * acc + (beta !== 0.0 ? beta * cInit[i * N + j] : 0.0);
      }
    }
    return out;
  }

  /* =======================================================================
   * 2. FlashAttention-2 Forward (Causal, GQA, Sliding Window, ALiBi)
   * ======================================================================= */
  async flashAttention(Q, K, V, desc) {
    const {
      batch = 1, heads, kvHeads = heads, seqQ, seqKv = seqQ, headDim,
      scale = 1.0 / Math.sqrt(headDim), causal = false, windowSize = 0, alibiSlopes = null,
    } = desc;

    const qArr = Q instanceof Float32Array ? Q : Float32Array.from(Q);
    const kArr = K instanceof Float32Array ? K : Float32Array.from(K);
    const vArr = V instanceof Float32Array ? V : Float32Array.from(V);
    const alibiArr = alibiSlopes ? Float32Array.from(alibiSlopes) : new Float32Array(Math.max(1, heads));

    if (this.device) {
      const u = new ArrayBuffer(48);
      const u32 = new Uint32Array(u);
      const f32 = new Float32Array(u);
      u32[0] = batch; u32[1] = heads; u32[2] = kvHeads;
      u32[3] = seqQ; u32[4] = seqKv; u32[5] = headDim;
      u32[6] = causal ? 1 : 0; u32[7] = windowSize;
      u32[8] = alibiSlopes ? 1 : 0; f32[9] = scale;
      const [out] = await this._runCompute(
        'flash_attention', 'tc_flash_attention_f32', new Uint8Array(u),
        [qArr, kArr, vArr, alibiArr],
        [{ byteLength: batch * heads * seqQ * headDim * 4 }],
        [Math.ceil(seqQ / 64), batch * heads, 1]
      );
      return out;
    }

    const out = new Float32Array(batch * heads * seqQ * headDim);
    const group = heads / kvHeads;
    const scores = new Float64Array(seqKv);
    for (let b = 0; b < batch; b++) {
      for (let h = 0; h < heads; h++) {
        const kvh = Math.floor(h / group);
        const slope = alibiSlopes ? alibiSlopes[h] : 0.0;
        for (let i = 0; i < seqQ; i++) {
          let m = -Infinity;
          const qBase = ((b * heads + h) * seqQ + i) * headDim;
          for (let j = 0; j < seqKv; j++) {
            let masked = causal && j > i;
            if (!masked && windowSize > 0) {
              if (i - j > windowSize) masked = true;
              if (!causal && j - i > windowSize) masked = true;
            }
            if (masked) {
              scores[j] = -Infinity;
            } else {
              const kBase = ((b * kvHeads + kvh) * seqKv + j) * headDim;
              let dot = 0.0;
              for (let d = 0; d < headDim; d++) dot += qArr[qBase + d] * kArr[kBase + d];
              const s = dot * scale - slope * (i - j);
              scores[j] = s;
              if (s > m) m = s;
            }
          }
          let sum = 0.0;
          for (let j = 0; j < seqKv; j++) {
            scores[j] = scores[j] === -Infinity ? 0.0 : Math.exp(scores[j] - m);
            sum += scores[j];
          }
          const inv = sum > 0.0 ? 1.0 / sum : 0.0;
          for (let j = 0; j < seqKv; j++) {
            const p = scores[j] * inv;
            if (p === 0.0) continue;
            const vBase = ((b * kvHeads + kvh) * seqKv + j) * headDim;
            for (let d = 0; d < headDim; d++) out[qBase + d] += p * vArr[vBase + d];
          }
        }
      }
    }
    return out;
  }

  /* =======================================================================
   * 3. Normalization, Activation, RoPE, Softmax, AdamW
   * ======================================================================= */
  async rmsNorm(X, gamma, N, D, eps = 1e-5) {
    const xArr = X instanceof Float32Array ? X : Float32Array.from(X);
    const gArr = gamma instanceof Float32Array ? gamma : Float32Array.from(gamma);
    if (this.device) {
      const u = new ArrayBuffer(16);
      new Uint32Array(u).set([N, D, 0, 0]);
      new Float32Array(u)[2] = eps;
      const [out] = await this._runCompute(
        'norm_and_act', 'tc_rmsnorm_f32', new Uint8Array(u),
        [xArr, gArr], [{ byteLength: N * D * 4 }], [N, 1, 1]
      );
      return out;
    }
    const out = new Float32Array(N * D);
    for (let r = 0; r < N; r++) {
      let ss = 0.0;
      for (let c = 0; c < D; c++) ss += xArr[r * D + c] * xArr[r * D + c];
      const rstd = 1.0 / Math.sqrt(ss / D + eps);
      for (let c = 0; c < D; c++) out[r * D + c] = xArr[r * D + c] * rstd * gArr[c];
    }
    return out;
  }

  async layerNorm(X, gamma, beta, N, D, eps = 1e-5) {
    const xArr = X instanceof Float32Array ? X : Float32Array.from(X);
    const gArr = gamma instanceof Float32Array ? gamma : Float32Array.from(gamma);
    const bArr = beta instanceof Float32Array ? beta : Float32Array.from(beta);
    if (this.device) {
      const u = new ArrayBuffer(16);
      new Uint32Array(u).set([N, D, 0, 0]);
      new Float32Array(u)[2] = eps;
      const [out] = await this._runCompute(
        'norm_and_act', 'tc_layernorm_f32', new Uint8Array(u),
        [xArr, gArr, bArr], [{ byteLength: N * D * 4 }], [N, 1, 1]
      );
      return out;
    }
    const out = new Float32Array(N * D);
    for (let r = 0; r < N; r++) {
      let mean = 0.0;
      for (let c = 0; c < D; c++) mean += xArr[r * D + c];
      mean /= D;
      let v = 0.0;
      for (let c = 0; c < D; c++) { const d = xArr[r * D + c] - mean; v += d * d; }
      const rstd = 1.0 / Math.sqrt(v / D + eps);
      for (let c = 0; c < D; c++) out[r * D + c] = (xArr[r * D + c] - mean) * rstd * gArr[c] + bArr[c];
    }
    return out;
  }

  async softmax(X, N, D) {
    const xArr = X instanceof Float32Array ? X : Float32Array.from(X);
    if (this.device) {
      const u = new ArrayBuffer(16);
      new Uint32Array(u).set([N, D, 0, 0]);
      const [out] = await this._runCompute(
        'norm_and_act', 'tc_softmax_f32', new Uint8Array(u),
        [xArr], [{ byteLength: N * D * 4 }], [N, 1, 1]
      );
      return out;
    }
    const out = new Float32Array(N * D);
    for (let r = 0; r < N; r++) {
      let m = -Infinity;
      for (let c = 0; c < D; c++) if (xArr[r * D + c] > m) m = xArr[r * D + c];
      let sum = 0.0;
      for (let c = 0; c < D; c++) { const e = Math.exp(xArr[r * D + c] - m); out[r * D + c] = e; sum += e; }
      const inv = 1.0 / sum;
      for (let c = 0; c < D; c++) out[r * D + c] *= inv;
    }
    return out;
  }

  async swiglu(gate, up) {
    const gArr = gate instanceof Float32Array ? gate : Float32Array.from(gate);
    const uArr = up instanceof Float32Array ? up : Float32Array.from(up);
    const n = gArr.length;
    if (this.device) {
      const u = new ArrayBuffer(16);
      new Uint32Array(u).set([n, 0, 0, 0]);
      const [out] = await this._runCompute(
        'norm_and_act', 'tc_swiglu_f32', new Uint8Array(u),
        [gArr, uArr], [{ byteLength: n * 4 }], [Math.ceil(n / 256), 1, 1]
      );
      return out;
    }
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const g = gArr[i];
      out[i] = (g / (1.0 + Math.exp(-g))) * uArr[i];
    }
    return out;
  }

  async rope(X, cosT, sinT, batch, heads, seq, headDim) {
    const xArr = X instanceof Float32Array ? new Float32Array(X) : Float32Array.from(X);
    const cArr = cosT instanceof Float32Array ? cosT : Float32Array.from(cosT);
    const sArr = sinT instanceof Float32Array ? sinT : Float32Array.from(sinT);
    const halfD = headDim >> 1;

    if (this.device) {
      const device = this.device;
      const pipeline = this._getPipeline('norm_and_act', 'tc_rope_f32');
      const u = new Uint32Array([batch, heads, seq, headDim]);
      const uBuf = this.pool.acquire(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      device.queue.writeBuffer(uBuf, 0, u);
      const rwUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      const xBuf = this.pool.acquire(xArr.byteLength, rwUsage);
      device.queue.writeBuffer(xBuf, 0, xArr);
      const inUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      const cBuf = this.pool.acquire(cArr.byteLength, inUsage);
      const sBuf = this.pool.acquire(sArr.byteLength, inUsage);
      device.queue.writeBuffer(cBuf, 0, cArr);
      device.queue.writeBuffer(sBuf, 0, sArr);

      const bg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: xBuf } },
          { binding: 2, resource: { buffer: cBuf } },
          { binding: 3, resource: { buffer: sBuf } },
        ],
      });
      const rBuf = device.createBuffer({ size: xArr.byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil((batch * heads * seq * halfD) / 256));
      pass.end();
      enc.copyBufferToBuffer(xBuf, 0, rBuf, 0, xArr.byteLength);
      device.queue.submit([enc.finish()]);
      await rBuf.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(rBuf.getMappedRange(0, xArr.byteLength).slice(0));
      rBuf.unmap(); rBuf.destroy();
      this.pool.release(uBuf, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      this.pool.release(xBuf, rwUsage);
      this.pool.release(cBuf, inUsage);
      this.pool.release(sBuf, inUsage);
      return out;
    }

    for (let bh = 0; bh < batch * heads; bh++) {
      for (let s = 0; s < seq; s++) {
        const base = (bh * seq + s) * headDim;
        for (let d = 0; d < halfD; d++) {
          const c = cArr[s * halfD + d], sn = sArr[s * halfD + d];
          const x0 = xArr[base + d], x1 = xArr[base + halfD + d];
          xArr[base + d] = x0 * c - x1 * sn;
          xArr[base + halfD + d] = x0 * sn + x1 * c;
        }
      }
    }
    return xArr;
  }

  /* =======================================================================
   * 4. Quantized Q4_0 / Q8_0 GEMV
   * ======================================================================= */
  async gemvQuantized(X, WqBytes, fmt, M, N, K) {
    const xArr = X instanceof Float32Array ? X : Float32Array.from(X);
    const bytes = WqBytes instanceof Uint8Array ? WqBytes : new Uint8Array(WqBytes.buffer || WqBytes);
    const paddedLen = Math.ceil(bytes.byteLength / 4) * 4;
    const padded = new Uint8Array(paddedLen);
    padded.set(bytes);

    if (this.device) {
      const u = new Uint32Array([M, N, K, 0]);
      const entry = fmt === 'q4_0' ? 'tc_gemv_q4_0_f32' : 'tc_gemv_q8_0_f32';
      const [out] = await this._runCompute(
        'quantized_gemv', entry, new Uint8Array(u.buffer),
        [xArr, padded], [{ byteLength: M * N * 4 }],
        [Math.ceil(N / 64), M, 1]
      );
      return out;
    }

    const nb = K / 32;
    const bsz = fmt === 'q4_0' ? 18 : 34;
    const out = new Float32Array(M * N);
    for (let m = 0; m < M; m++) {
      for (let n = 0; n < N; n++) {
        let acc = 0.0;
        for (let b = 0; b < nb; b++) {
          const off = (n * nb + b) * bsz;
          const d = f16BitsToF32(bytes[off] | (bytes[off + 1] << 8));
          const x0 = m * K + b * 32;
          let bsum = 0.0;
          if (fmt === 'q4_0') {
            for (let i = 0; i < 16; i++) {
              const bv = bytes[off + 2 + i];
              bsum += xArr[x0 + i] * ((bv & 0x0F) - 8);
              bsum += xArr[x0 + i + 16] * ((bv >> 4) - 8);
            }
          } else {
            for (let i = 0; i < 32; i++) {
              const u8 = bytes[off + 2 + i];
              const q = u8 >= 128 ? u8 - 256 : u8;
              bsum += xArr[x0 + i] * q;
            }
          }
          acc += d * bsum;
        }
        out[m * N + n] = acc;
      }
    }
    return out;
  }

  /* =======================================================================
   * 5. Riemannian Geometry (Poincaré Ball) & Quantum 1q Gate
   * ======================================================================= */
  async poincareMobiusAdd(X, Y, N, D, c = 1.0) {
    const xArr = X instanceof Float32Array ? X : Float32Array.from(X);
    const yArr = Y instanceof Float32Array ? Y : Float32Array.from(Y);
    if (this.device) {
      const u = new ArrayBuffer(16);
      new Uint32Array(u).set([N, D, 0, 0]);
      new Float32Array(u)[2] = c;
      const [out] = await this._runCompute(
        'geometry_and_quantum', 'tc_poincare_mobius_add_f32', new Uint8Array(u),
        [xArr, yArr], [{ byteLength: N * D * 4 }], [Math.ceil(N / 64), 1, 1]
      );
      return out;
    }
    const out = new Float32Array(N * D);
    const maxNorm = (1.0 - 1e-5) / Math.sqrt(c);
    for (let r = 0; r < N; r++) {
      let x2 = 0, y2 = 0, xy = 0;
      for (let d = 0; d < D; d++) {
        const xv = xArr[r * D + d], yv = yArr[r * D + d];
        x2 += xv * xv; y2 += yv * yv; xy += xv * yv;
      }
      const a = 1 + 2 * c * xy + c * y2;
      const b = 1 - c * x2;
      const denom = Math.max(1 + 2 * c * xy + c * c * x2 * y2, 1e-12);
      let n2 = 0;
      for (let d = 0; d < D; d++) {
        const v = (a * xArr[r * D + d] + b * yArr[r * D + d]) / denom;
        out[r * D + d] = v;
        n2 += v * v;
      }
      const n = Math.sqrt(n2);
      if (n > maxNorm) {
        const s = maxNorm / n;
        for (let d = 0; d < D; d++) out[r * D + d] *= s;
      }
    }
    return out;
  }

  async poincareDistance(X, Y, N, D, c = 1.0) {
    const xArr = X instanceof Float32Array ? X : Float32Array.from(X);
    const yArr = Y instanceof Float32Array ? Y : Float32Array.from(Y);
    if (this.device) {
      const u = new ArrayBuffer(16);
      new Uint32Array(u).set([N, D, 0, 0]);
      new Float32Array(u)[2] = c;
      const [out] = await this._runCompute(
        'geometry_and_quantum', 'tc_poincare_distance_f32', new Uint8Array(u),
        [xArr, yArr], [{ byteLength: N * 4 }], [Math.ceil(N / 64), 1, 1]
      );
      return out;
    }
    const out = new Float32Array(N);
    for (let r = 0; r < N; r++) {
      let x2 = 0, y2 = 0, d2 = 0;
      for (let d = 0; d < D; d++) {
        const xv = xArr[r * D + d], yv = yArr[r * D + d];
        x2 += xv * xv; y2 += yv * yv; d2 += (xv - yv) * (xv - yv);
      }
      const denom = Math.max((1 - c * x2) * (1 - c * y2), 1e-12);
      out[r] = Math.acosh(Math.max(1.0 + (2.0 * c * d2) / denom, 1.0)) / Math.sqrt(c);
    }
    return out;
  }

  async qstateApply1q(state, nQubits, qubit, U) {
    const st = state instanceof Float32Array ? new Float32Array(state) : Float32Array.from(state);
    const uArr = U instanceof Float32Array ? U : Float32Array.from(U);
    const nPairs = 1 << (nQubits - 1);

    if (this.device) {
      const uBuf = new ArrayBuffer(48);
      new Uint32Array(uBuf, 0, 4).set([nPairs, qubit, 0, 0]);
      new Float32Array(uBuf, 16, 8).set(uArr);
      const [out] = await this._runCompute(
        'geometry_and_quantum', 'tc_qstate_apply_1q', new Uint8Array(uBuf),
        [], [{ byteLength: st.byteLength, initial: st }],
        [Math.ceil(nPairs / 64), 1, 1]
      );
      return out;
    }

    const step = 1 << qubit;
    const lowMask = step - 1;
    for (let pair = 0; pair < nPairs; pair++) {
      const i0 = ((pair & ~lowMask) << 1) | (pair & lowMask);
      const i1 = i0 | step;
      const aRe = st[2 * i0], aIm = st[2 * i0 + 1];
      const bRe = st[2 * i1], bIm = st[2 * i1 + 1];
      st[2 * i0]     = uArr[0] * aRe - uArr[1] * aIm + uArr[2] * bRe - uArr[3] * bIm;
      st[2 * i0 + 1] = uArr[0] * aIm + uArr[1] * aRe + uArr[2] * bIm + uArr[3] * bRe;
      st[2 * i1]     = uArr[4] * aRe - uArr[5] * aIm + uArr[6] * bRe - uArr[7] * bIm;
      st[2 * i1 + 1] = uArr[4] * aIm + uArr[5] * aRe + uArr[6] * bIm + uArr[7] * bRe;
    }
    return st;
  }
}
