import { createServer } from "node:http";
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { resolve } from "node:path";
const root = fileURLToPath(new URL("../dist/", import.meta.url));
const prefix = "/preview/demos/argus/";
const types = { js: "text/javascript", mjs: "text/javascript", wasm: "application/wasm", json: "application/json", mp4: "video/mp4" };
createServer(async (req, res) => {
  const path = new URL(req.url, "http://127.0.0.1").pathname;
  if (path === "/favicon.ico") { res.writeHead(204); res.end(); return; }
  if (path === "/projects/argus/demo/") {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(`<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Argus demo test host</title>
    <style>body{font:15px system-ui;background:#11171d;color:#edf3f5;margin:24px auto;padding:0 10px;max-width:1090px}
    body.light{background:#fafafa;color:#18232c}h1{font-size:25px;margin:0 0 5px}p{margin:0 0 16px}#demo{margin-top:14px}
    button{padding:8px 16px;font:inherit}</style>
    <body><h1>Argus</h1><p>Track two or more people and inspect the motion behind each score.</p>
    <p class="disclosure">Pre-alpha research code. This demo uses the heuristic scorer, not the trained model. It is not a safety product. The repo's own ship gates are not met yet.</p>
    <button id="start">Start demo</button><button id="stop" hidden>Close demo</button><div id="demo"></div>
    <script type="module">
      const start = document.querySelector('#start');
      const stop = document.querySelector('#stop');
      const demo = document.querySelector('#demo');
      const theme = new URLSearchParams(location.search).has('light') ? 'light' : 'dark';
      document.body.className = theme;
      start.onclick = async () => {
        start.disabled = true;
        window.startedAt = performance.now();
        try {
          const { mount } = await import('${prefix}demo.js');
          window.mounted = await mount(demo, { theme, reducedMotion: true, onStatus: x => {window.statusLine = x} });
          window.firstFrameAt = performance.now();
          stop.hidden = false;
          document.querySelector(".disclosure").hidden = true;
        } catch (error) {
          const p = document.createElement('p'); p.textContent = 'The browser demo could not start.'; demo.append(p);
          window.startError = String(error); start.disabled = false;
        }
      };
      stop.onclick = () => {window.mounted.unmount(); window.mounted = undefined; start.disabled = false; stop.hidden = true; document.querySelector(".disclosure").hidden = false;};
    </script></body></html>`);
    return;
  }
  if (!path.startsWith(prefix)) { res.writeHead(404); res.end(); return; }
  const file = resolve(root, path.slice(prefix.length));
  if (!file.startsWith(root)) { res.writeHead(403); res.end(); return; }
  const info = await stat(file).catch(() => null);
  if (!info?.isFile()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "Content-Length": info.size, "Content-Type": types[file.split(".").pop()] || "application/octet-stream", "Cache-Control": "no-store" });
  createReadStream(file).pipe(res);
}).listen(Number(process.env.ARGUS_TEST_PORT || 8731), "127.0.0.1");
