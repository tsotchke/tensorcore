export interface TensorCoreWebGPUOptions {
  powerPreference?: 'high-performance' | 'low-power';
  fallbackToCpu?: boolean;
}

export interface GemmOptions {
  transA?: boolean;
  transB?: boolean;
  alpha?: number;
  beta?: number;
  C?: Float32Array | number[] | null;
}

export interface FlashAttentionDesc {
  batch?: number;
  heads: number;
  kvHeads?: number;
  seqQ: number;
  seqKv?: number;
  headDim: number;
  scale?: number;
  causal?: boolean;
  windowSize?: number;
  alibiSlopes?: Float32Array | number[] | null;
}

export function loadAllShaders(): Promise<Record<string, string>>;

export class TensorCoreWebGPU {
  readonly isGPU: boolean;
  readonly backend: 'webgpu' | 'cpu-fallback';
  readonly adapterInfo: Record<string, unknown>;

  static create(options?: TensorCoreWebGPUOptions): Promise<TensorCoreWebGPU>;
  destroy(): void;

  gemm(A: Float32Array | number[], B: Float32Array | number[], M: number, N: number, K: number, opts?: GemmOptions): Promise<Float32Array>;
  flashAttention(Q: Float32Array | number[], K: Float32Array | number[], V: Float32Array | number[], desc: FlashAttentionDesc): Promise<Float32Array>;
  rmsNorm(X: Float32Array | number[], gamma: Float32Array | number[], N: number, D: number, eps?: number): Promise<Float32Array>;
  layerNorm(X: Float32Array | number[], gamma: Float32Array | number[], beta: Float32Array | number[], N: number, D: number, eps?: number): Promise<Float32Array>;
  softmax(X: Float32Array | number[], N: number, D: number): Promise<Float32Array>;
  swiglu(gate: Float32Array | number[], up: Float32Array | number[]): Promise<Float32Array>;
  rope(X: Float32Array | number[], cosT: Float32Array | number[], sinT: Float32Array | number[], batch: number, heads: number, seq: number, headDim: number): Promise<Float32Array>;
  gemvQuantized(X: Float32Array | number[], WqBytes: Uint8Array, fmt: 'q4_0' | 'q8_0', M: number, N: number, K: number): Promise<Float32Array>;
  poincareMobiusAdd(X: Float32Array | number[], Y: Float32Array | number[], N: number, D: number, c?: number): Promise<Float32Array>;
  poincareDistance(X: Float32Array | number[], Y: Float32Array | number[], N: number, D: number, c?: number): Promise<Float32Array>;
  qstateApply1q(state: Float32Array | number[], nQubits: number, qubit: number, U: Float32Array | number[]): Promise<Float32Array>;
}
