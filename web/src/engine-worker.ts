import type { Manifest, Scenario } from "./protocol";

const base = new URL("./", import.meta.url);
const pythonDir = new URL("python/", base);
let pyodide: any;

async function initialize(manifest: Manifest) {
  const resources = Object.entries(manifest.files).filter(([path]) => path.startsWith("python/") || path === "argus.zip");
  const sizes = new Map(resources.map(([path, { bytes }]) => [new URL(path, base).href, bytes]));
  const totals = [...sizes.values()].reduce((a, b) => a + b, 0);
  const loaded = new Map<string, number>();
  function progress() {
    const bytes = [...loaded.values()].reduce((a, b) => a + b, 0);
    self.postMessage({ progress: `Loading Python runtime: ${(bytes / 1e6).toFixed(1)} / ${(totals / 1e6).toFixed(1)} MB` });
  }
  const fetchFile = self.fetch.bind(self);
  self.fetch = async (input, init) => {
    const url = input instanceof Request ? input.url : new URL(input.toString(), base).href;
    const result = await fetchFile(input, init);
    if (!result.ok || !result.body || !sizes.has(url)) return result;
    let received = 0;
    const body = result.body.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        received += chunk.byteLength;
        loaded.set(url, received);
        progress();
        controller.enqueue(chunk);
      },
    }));
    return new Response(body, { headers: result.headers, status: result.status, statusText: result.statusText });
  };
  progress();
  const { loadPyodide } = await import(new URL("pyodide.mjs", pythonDir).href);
  pyodide = await loadPyodide({ indexURL: pythonDir.href });
  await pyodide.loadPackage("numpy");
  const response = await fetch(new URL("argus.zip", base));
  if (!response.ok) throw new Error("Could not load the Argus source package");
  pyodide.FS.writeFile("/argus.zip", new Uint8Array(await response.arrayBuffer()));
  pyodide.runPython(`
import sys
sys.path.insert(0, '/argus.zip')
import argus_bridge as bridge
  `);
  for (const [url, size] of sizes) loaded.set(url, size);
  progress();
  return JSON.parse(pyodide.runPython("bridge.schema()"));
}

const handlers = {
  init: initialize,
  reset() { pyodide.runPython("video_pipeline = bridge.Pipeline()"); },
  frame(data: unknown) {
    pyodide.globals.set("video_payload", JSON.stringify(data));
    return JSON.parse(pyodide.runPython("bridge.video_frame(video_pipeline, video_payload)"));
  },
  scenario(name: Scenario) {
    pyodide.globals.set("scenario_name", name);
    return JSON.parse(pyodide.runPython("bridge.scenario_json(scenario_name)"));
  },
};

self.onmessage = async ({ data: { id, op, data } }) => {
  try {
    const result = await handlers[op](data);
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  }
};
