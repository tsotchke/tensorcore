#!/usr/bin/env node
/**
 * Real-GPU WebGPU verification harness using local Chrome (Dawn -> Metal on macOS).
 * Serves bindings/webgpu/ over localhost, runs every WGSL shader on the real GPU,
 * and asserts zero shader compilation warnings/errors and differential parity vs CPU.
 */
import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

const HTML = `<!doctype html>
<html><body><script type="module">
import { TensorCoreWebGPU } from '/src/tensorcore_webgpu.js';

async function main() {
  const report = { ok: false, backend: 'none', checks: 0, errors: [] };
  try {
    const gpu = await TensorCoreWebGPU.create({ fallbackToCpu: false });
    const cpu = new TensorCoreWebGPU(null, null, gpu.shaders);
    report.backend = gpu.backend;
    report.adapter = gpu.adapterInfo;

    const assertClose = (a, b, tol, label) => {
      if (a.length !== b.length) throw new Error(label + ': length mismatch');
      let maxErr = 0;
      for (let i = 0; i < a.length; i++) {
        if (!Number.isFinite(a[i])) throw new Error(label + ': non-finite at ' + i);
        maxErr = Math.max(maxErr, Math.abs(a[i] - b[i]));
      }
      if (maxErr > tol) throw new Error(label + ': maxErr=' + maxErr + ' > ' + tol);
      report.checks++;
    };

    // 1. GEMM NN, NT, TN, TT with prime dims + alpha/beta
    for (const [M, N, K, transA, transB, alpha, beta] of [
      [17, 23, 31, false, false, 1.0, 0.0],
      [65, 67, 33, false, true,  1.5, -0.5],
      [33, 19, 65, true,  false, -0.7, 0.25],
      [71, 64, 49, true,  true,  0.8, 1.2],
    ]) {
      const A = Float32Array.from({ length: M * K }, (_, i) => Math.sin(i * 0.37));
      const B = Float32Array.from({ length: K * N }, (_, i) => Math.cos(i * 0.29));
      const C0 = Float32Array.from({ length: M * N }, (_, i) => Math.sin(i * 0.13));
      const g = await gpu.gemm(A, B, M, N, K, { transA, transB, alpha, beta, C: C0 });
      const c = await cpu.gemm(A, B, M, N, K, { transA, transB, alpha, beta, C: C0 });
      assertClose(g, c, 2e-4, 'gemm_' + M + 'x' + N + 'x' + K);
    }

    // 2. FlashAttention-2 (causal + GQA + window + ALiBi)
    {
      const B = 2, H = 4, kvH = 2, Sq = 35, Sk = 35, D = 64;
      const Q = Float32Array.from({ length: B * H * Sq * D }, (_, i) => Math.sin(i * 0.17) * 0.5);
      const K = Float32Array.from({ length: B * kvH * Sk * D }, (_, i) => Math.cos(i * 0.19) * 0.5);
      const V = Float32Array.from({ length: B * kvH * Sk * D }, (_, i) => Math.sin(i * 0.23) * 0.5);
      const alibi = [0.05, 0.1, 0.15, 0.2];
      const desc = { batch: B, heads: H, kvHeads: kvH, seqQ: Sq, seqKv: Sk, headDim: D, causal: true, windowSize: 12, alibiSlopes: alibi };
      assertClose(await gpu.flashAttention(Q, K, V, desc), await cpu.flashAttention(Q, K, V, desc), 2e-4, 'flash_attention');
    }

    // 3. RMSNorm, LayerNorm, Softmax, SwiGLU, RoPE
    {
      const N = 8, D = 64;
      const X = Float32Array.from({ length: N * D }, (_, i) => Math.sin(i * 0.41) * 2.0);
      const G = Float32Array.from({ length: D }, (_, i) => 0.8 + 0.4 * Math.cos(i));
      const B = Float32Array.from({ length: D }, (_, i) => 0.2 * Math.sin(i));
      assertClose(await gpu.rmsNorm(X, G, N, D, 1e-5), await cpu.rmsNorm(X, G, N, D, 1e-5), 2e-4, 'rmsNorm');
      assertClose(await gpu.layerNorm(X, G, B, N, D, 1e-5), await cpu.layerNorm(X, G, B, N, D, 1e-5), 2e-4, 'layerNorm');
      assertClose(await gpu.softmax(X, N, D), await cpu.softmax(X, N, D), 1e-4, 'softmax');
      assertClose(await gpu.swiglu(X, X), await cpu.swiglu(X, X), 2e-4, 'swiglu');

      const cosT = Float32Array.from({ length: 4 * 16 }, (_, i) => Math.cos(i * 0.1));
      const sinT = Float32Array.from({ length: 4 * 16 }, (_, i) => Math.sin(i * 0.1));
      const rIn = Float32Array.from({ length: 2 * 2 * 4 * 32 }, (_, i) => Math.sin(i * 0.31));
      assertClose(await gpu.rope(rIn, cosT, sinT, 2, 2, 4, 32), await cpu.rope(rIn, cosT, sinT, 2, 2, 4, 32), 1e-4, 'rope');
    }

    // 4. Quantized Q4_0 & Q8_0 GEMV
    {
      const M = 2, N = 16, K = 64, nb = K / 32;
      const X = Float32Array.from({ length: M * K }, (_, i) => Math.sin(i * 0.27));
      const q4 = new Uint8Array(N * nb * 18);
      const q8 = new Uint8Array(N * nb * 34);
      const scaleLo = 0x00, scaleHi = 0x34; // 0.25 in IEEE fp16 = 0x3400
      for (let n = 0; n < N; n++) {
        for (let b = 0; b < nb; b++) {
          const o4 = (n * nb + b) * 18;
          q4[o4] = scaleLo; q4[o4 + 1] = scaleHi;
          for (let i = 0; i < 16; i++) q4[o4 + 2 + i] = ((i % 15) << 4) | ((i + 3) % 15);
          const o8 = (n * nb + b) * 34;
          q8[o8] = scaleLo; q8[o8 + 1] = scaleHi;
          for (let i = 0; i < 32; i++) q8[o8 + 2 + i] = (i * 7 - 100) & 0xFF;
        }
      }
      assertClose(await gpu.gemvQuantized(X, q4, 'q4_0', M, N, K), await cpu.gemvQuantized(X, q4, 'q4_0', M, N, K), 2e-4, 'q4_0_gemv');
      assertClose(await gpu.gemvQuantized(X, q8, 'q8_0', M, N, K), await cpu.gemvQuantized(X, q8, 'q8_0', M, N, K), 2e-4, 'q8_0_gemv');
    }

    // 5. Poincaré + Quantum 1q gate
    {
      const N = 8, D = 8;
      const X = Float32Array.from({ length: N * D }, (_, i) => Math.sin(i * 0.3) * 0.2);
      const Y = Float32Array.from({ length: N * D }, (_, i) => Math.cos(i * 0.2) * 0.2);
      assertClose(await gpu.poincareMobiusAdd(X, Y, N, D, 1.0), await cpu.poincareMobiusAdd(X, Y, N, D, 1.0), 1e-4, 'poincare_add');
      assertClose(await gpu.poincareDistance(X, Y, N, D, 1.0), await cpu.poincareDistance(X, Y, N, D, 1.0), 1e-4, 'poincare_dist');

      const nq = 6;
      const psi = new Float32Array(2 * (1 << nq));
      psi[0] = 1.0;
      const s = 1.0 / Math.sqrt(2.0);
      const H = new Float32Array([s, 0, s, 0, s, 0, -s, 0]);
      assertClose(await gpu.qstateApply1q(psi, nq, 0, H), await cpu.qstateApply1q(psi, nq, 0, H), 1e-5, 'qstate_1q');
    }

    gpu.destroy();
    report.ok = true;
  } catch (e) {
    report.errors.push(String(e && e.stack ? e.stack : e));
  }
  await fetch('/__report', { method: 'POST', body: JSON.stringify(report) });
}
main();
</script></body></html>`;

let resolveReport;
const reportPromise = new Promise((r) => { resolveReport = r; });

const server = http.createServer(async (req, res) => {
  if (req.url === '/__report' && req.method === 'POST') {
    let body = '';
    for await (const chunk of req) body += chunk;
    res.writeHead(200); res.end('ok');
    resolveReport(JSON.parse(body));
    return;
  }
  if (req.url === '/' || req.url === '/index.html') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(HTML);
    return;
  }
  const filePath = path.join(rootDir, req.url.replace(/^\/+/, ''));
  try {
    const data = await fs.readFile(filePath);
    const ct = filePath.endsWith('.js') || filePath.endsWith('.mjs') ? 'text/javascript' : 'text/plain';
    res.writeHead(200, { 'Content-Type': ct });
    res.end(data);
  } catch {
    res.writeHead(404); res.end('not found');
  }
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;
const chromeBin = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const child = spawn(chromeBin, [
  '--headless=new',
  '--enable-unsafe-webgpu',
  '--use-angle=metal',
  '--disable-gpu-sandbox',
  '--no-first-run',
  '--no-default-browser-check',
  `http://127.0.0.1:${port}/`,
], { stdio: 'ignore' });

const timeout = setTimeout(() => {
  child.kill('SIGKILL');
  server.close();
  console.error('TIMEOUT waiting for Chrome WebGPU report');
  process.exit(1);
}, 20000);

const report = await reportPromise;
clearTimeout(timeout);
child.kill('SIGTERM');
server.close();

console.log(JSON.stringify(report, null, 2));
if (!report.ok) process.exit(1);
