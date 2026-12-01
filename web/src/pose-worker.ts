import type { Manifest } from "./protocol";
import { Tracker, type Candidate } from "./tracker";

const dir = new URL("pose/", import.meta.url);
const scratch = new OffscreenCanvas(256, 256);
const context = scratch.getContext("2d", { willReadFrequently: true })!;
let tracker = new Tracker();
let ort: any;
let session: any;
let backend: "WASM" | "WebGPU";
let weights: Uint8Array;

// A GPU driver can accept a graph and then never finish it. Every WebGPU step has a deadline;
// past it, the worker drops to WASM, which is slower but runs everywhere.
const GPU_START_MS = 20000;
const GPU_FRAME_MS = 8000;
function deadline<T>(work: Promise<T>, ms: number, what: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  return Promise.race([
    work,
    new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error(`${what} did not finish in ${ms / 1000} s`)), ms); }),
  ]).finally(() => clearTimeout(timer));
}
async function selfTest() {
  const input = new ort.Tensor("int32", new Int32Array(256 * 256 * 3), [1, 256, 256, 3]);
  try {
    const out = await session.run({ [session.inputNames[0]]: input });
    out[session.outputNames[0]].dispose?.();
  } finally {
    input.dispose();
  }
}

async function init(manifest: Manifest) {
  const url = new URL("movenet.onnx", dir);
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error("The MoveNet pose weights could not be loaded.");
  const total = manifest.files["pose/movenet.onnx"].bytes;
  weights = new Uint8Array(total);
  let received = 0;
  for (const reader = response.body.getReader();;) {
    const { done, value } = await reader.read();
    if (done) break;
    weights.set(value, received);
    received += value.byteLength;
    self.postMessage({ progress: `Loading pose weights: ${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB` });
  }
  if (received !== total) throw new Error("The MoveNet file is incomplete.");
  self.postMessage({ progress: "Starting the pose runtime…" });
  if ("gpu" in navigator) {
    try {
      const adapter = await deadline((navigator as any).gpu.requestAdapter(), 5000, "The GPU request");
      if (adapter && !adapter.info?.isFallbackAdapter) {
        self.postMessage({ progress: "Testing the GPU…" });
        await deadline(open(true), GPU_START_MS, "Starting the GPU pose model");
        await deadline(selfTest(), GPU_START_MS, "The first GPU pose frame");
      }
    } catch (error) {
      console.warn("MoveNet could not use WebGPU; using WASM", error);
      // A browser can expose WebGPU while its driver cannot run a particular graph.
      // Do not await: a stalled GPU session may never answer a release either.
      session?.release?.().catch(() => {});
      session = undefined;
    }
  }
  if (!session) await open(false);
  return backend;
}

async function open(gpu: boolean) {
  const file = gpu ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs";
  ort = await import(new URL(file, dir).href);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = dir.href;
  const cpu = "wasm";
  session = await ort.InferenceSession.create(weights, { executionProviders: gpu ? ["webgpu", cpu] : [cpu] });
  backend = gpu ? "WebGPU" : "WASM";
}

async function infer(data: { bitmap: ImageBitmap; time: number }) {
  const { bitmap, time } = data;
  const width = bitmap.width;
  const height = bitmap.height;
  const scale = 256 / Math.max(width, height);
  const w = Math.max(1, Math.round(width * scale));
  const h = Math.max(1, Math.round(height * scale));
  scratch.width = Math.ceil(w / 32) * 32;
  scratch.height = Math.ceil(h / 32) * 32;
  try {
    context.drawImage(bitmap, 0, 0, w, h);
  } finally {
    bitmap.close();
  }
  const rgba = context.getImageData(0, 0, scratch.width, scratch.height).data;
  const rgb = new Int32Array(scratch.width * scratch.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) {
    rgb[j++] = rgba[i];
    rgb[j++] = rgba[i + 1];
    rgb[j++] = rgba[i + 2];
  }

  const started = performance.now();
  async function predict() {
    const input = new ort.Tensor("int32", rgb, [1, scratch.height, scratch.width, 3]);
    try {
      return await session.run({ [session.inputNames[0]]: input });
    } finally {
      input.dispose();
    }
  }
  let out;
  try {
    out = backend === "WebGPU" ? await deadline(predict(), GPU_FRAME_MS, "A GPU pose frame") : await predict();
  } catch (error) {
    if (backend !== "WebGPU") throw error;
    console.warn("MoveNet switched to the WASM backend", error);
    session.release().catch(() => {});
    await open(false);
    out = await predict();
  }
  const values = out[session.outputNames[0]];
  const poses = values.data as Float32Array;
  const x = scratch.width * width / w;
  const y = scratch.height * height / h;
  const candidates: Candidate[] = [];
  for (let offset = 0; offset < poses.length; offset += 56) {
    if (poses[offset + 55] < 0.15) continue;
    const joints: Candidate["joints"] = [];
    for (let k = offset; k < offset + 51; k += 3) {
      joints.push([poses[k + 1] * x, poses[k] * y, poses[k + 2]]);
    }
    const bbox: Candidate["bbox"] = [
      poses[offset + 52] * x, poses[offset + 51] * y, poses[offset + 54] * x, poses[offset + 53] * y,
    ];
    if (!bbox.every(Number.isFinite) || bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) continue;
    candidates.push({ joints, bbox, score: poses[offset + 55] });
  }
  values.dispose();
  return { people: tracker.update(candidates, time), backend, inferenceMs: performance.now() - started };
}

self.onmessage = async ({ data: { id, op, data } }) => {
  try {
    let result;
    if (op === "init") result = await init(data);
    else if (op === "frame") result = await infer(data);
    else if (op === "reset") tracker = new Tracker();
    else throw new Error(`Unknown pose request: ${op}`);
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  }
};
