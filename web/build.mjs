import { build } from "esbuild";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile, copyFile, cp, readdir, rename, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { brotliCompressSync, constants } from "node:zlib";

const root = fileURLToPath(new URL(".", import.meta.url));
const repo = dirname(root.slice(0, -1));
const dist = join(root, "dist");
const staging = join(root, ".cache", "dist");
await rm(staging, { recursive: true, force: true });
await mkdir(join(staging, "python"), { recursive: true });

const python = join(root, "node_modules", "pyodide");
for (const file of ["pyodide.mjs", "pyodide.asm.js", "pyodide.asm.wasm", "pyodide-lock.json", "python_stdlib.zip"]) {
  await copyFile(join(python, file), join(staging, "python", file));
}
const lock = JSON.parse(await readFile(join(python, "pyodide-lock.json"), "utf8"));
const numpy = lock.packages.numpy;
const wheel = join(root, ".cache", numpy.file_name);
await download(`https://cdn.jsdelivr.net/pyodide/v${lock.info.version}/full/${numpy.file_name}`, numpy.sha256, wheel);
await copyFile(wheel, join(staging, "python", numpy.file_name));

const commit = execFileSync("git", ["rev-parse", "HEAD"], { cwd: repo, encoding: "utf8" }).trim();
const files = [
  "argus/__init__.py", "argus/core/__init__.py", "argus/core/dyad.py", "argus/core/filters.py",
  "argus/core/heuristic.py", "argus/core/normalize.py", "argus/core/params.py", "argus/core/scene.py",
  "argus/core/schema.py", "argus/apps/__init__.py", "argus/apps/scenarios.py",
];
const zipScript = `
import subprocess, sys, zipfile
target, commit, bridge, *paths = sys.argv[1:]
with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for path in paths:
        z.writestr(zipfile.ZipInfo(path), subprocess.check_output(["git","show",f"{commit}:{path}"]), compress_type=zipfile.ZIP_DEFLATED)
    with open(bridge, "rb") as f:
        z.writestr(zipfile.ZipInfo("argus_bridge.py"), f.read(), compress_type=zipfile.ZIP_DEFLATED)
`;
execFileSync("python3", ["-c", zipScript, join(staging, "argus.zip"), commit, join(root, "bridge.py"), ...files], { cwd: repo });

await cp(join(root, "licenses"), join(staging, "licenses"), { recursive: true });
const pose = join(staging, "pose");
await mkdir(pose);
const ort = join(root, "node_modules", "onnxruntime-web", "dist");
for (const file of [
  "ort.webgpu.min.mjs", "ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm",
]) {
  await copyFile(join(ort, file), join(pose, file));
}
const model = join(root, ".cache", "movenet.onnx");
await download("https://huggingface.co/Xenova/movenet-multipose-lightning/resolve/8506174df310cf154b97352afa98d1ea4b1e4b47/onnx/model.onnx",
  "60f724a56f0119d22d2afcf530019db307c77d4ea598eb5bd53bb65afe93930d", model);
await copyFile(model, join(pose, "movenet.onnx"));

await build({
  absWorkingDir: root, entryPoints: { demo: "src/demo.ts", "engine-worker": "src/engine-worker.ts", "pose-worker": "src/pose-worker.ts" },
  outdir: staging, format: "esm", platform: "browser", target: "es2022", bundle: true, minify: true,
});
const metrics = {};
for (const file of (await readdir(staging, { recursive: true, withFileTypes: true })).filter((f) => f.isFile())) {
  const path = join(file.parentPath ?? file.path, file.name);
  const key = path.slice(staging.length + 1);
  const data = await readFile(path);
  metrics[key] = {
    bytes: data.length,
    brotli: brotliCompressSync(data, { params: { [constants.BROTLI_PARAM_QUALITY]: 5 } }).length,
  };
}
const total = Object.values(metrics).reduce((sum, f) => sum + f.brotli, 0);
const manifest = {
  slug: "argus", version: "0.1.0", repo: "https://github.com/HarshilShukla05/argus",
  commit, built_at: new Date().toISOString(), entry: "demo.js",
  initial_bytes: metrics["demo.js"].brotli,
  total_bytes: total,
  files: metrics,
};
await writeFile(join(staging, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
await rm(dist, { recursive: true, force: true });
await rename(staging, dist);
console.log(JSON.stringify(manifest, null, 2));

async function download(url, expected, target) {
  const verify = (data) => createHash("sha256").update(data).digest("hex") === expected;
  const cached = await readFile(target).catch((err) => {
    if (err.code !== "ENOENT") throw err;
  });
  if (cached && verify(cached)) return;
  const data = execFileSync("curl", ["--fail", "--location", "--silent", "--show-error", "--retry", "3", url],
    { maxBuffer: 64 * 1024 * 1024 });
  if (!verify(data)) throw new Error(`Checksum mismatch for ${url}`);
  await writeFile(target, data);
}
