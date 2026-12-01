# Argus in the browser

The portfolio host mounts `web/dist/demo.js` at `/projects/argus/demo/`. The
bundle contains the checkout's Python geometry, heuristic and scene graph.
The scenario controls drive the repository's scripted skeletons through this
code. Local files and an opt-in camera drive the same code with MoveNet
detections. The present-time heuristic and projected closest approach are
research outputs. The learned DyadNet remains disabled.

## Build and mount

Run from the repository root with Node 22 or later, Python 3.12 or later, Git
and curl. All distributed runtime assets are served by the portfolio host.
The NumPy wheel and ONNX weights are fetched and checksum-verified at build
time. Extract the published bundle so `manifest.json` and `demo.js` are peers.

```bash
cd web
npm ci
npm run build:demo
node tests/server.mjs
```

Open `http://127.0.0.1:8731/projects/argus/demo/` for the minimal test host.
The app exports `mount(element, { theme, reducedMotion, onStatus })`. Load the
module from the Start handler and use this disclosure near Start:

> Pre-alpha research code. This demo uses the heuristic scorer, not the trained model. It is not a safety product. The repo's own ship gates are not met yet.

```js
const { mount } = await import(new URL("./argus/demo.js", import.meta.url).href)
const demo = await mount(container, { theme, reducedMotion, onStatus })
demo.unmount()
```

Set the module path relative to the host's bundle location. Serve JavaScript
modules as JavaScript and `*.wasm` as `application/wasm`. Enable Brotli
compression for JavaScript, JSON and WASM where available. The manifest's
`initial_bytes` and `total_bytes` are quality-5 Brotli estimates. `files` lists
both raw and compressed counts. Runtime progress uses decoded payload sizes.
The host can use its fallback video when mount rejects. Camera access requires
HTTPS or localhost. The host needs no cross-origin isolation headers. Software WebGPU adapters
select the single-threaded WASM path.

The Python worker starts after mount. The pose worker and its weights start
only once the visitor chooses a local video or clicks Use camera. There is
one in-flight pose result. A sample is drawn from the source video at its
reported media timestamp and transferred to an OffscreenCanvas worker for
inference. The overlay is drawn over that same sample. The chart shows each
tracked pair's heuristic scores over the last ten seconds. The latest
geometric projection remains readable after its arrow has disappeared. Its
timestamp is the frame when it was issued. Its duration is estimated time to
closest approach, and no forecast can be issued for a lone person.
Unmount releases
both workers, camera tracks, callbacks and object URLs.

## Verification

```bash
cd web
npx playwright install chromium
npm test
# For an additional real-video test, provide a local two-person recording.
ARGUS_TEST_VIDEO=/path/to/local.mp4 ARGUS_BROWSER_TRACE=/tmp/browser.json npm test
# From the repo root, with Argus's Python dependencies and local YOLO weights.
python web/tests/compare_pose.py /path/to/local.mp4 /tmp/browser.json \
  --weights /path/to/yolo11n-pose.pt --out /tmp/argus-pose-comparison.json
```

`CHROMIUM=/path/to/chromium` selects a system binary. The parity test compares
all numeric fields, nulls, object structure and labels on the 360 scripted
frames. Its references were generated with
`python scripts/dump_scenario.py --demo mob --out web/tests/reference/mob.jsonl`
and the same command for the three other scenario names. The webcam test uses
Chromium's fake video device to verify the actual permission and stop lifecycle.
The local-video test uses the browser's real decoder and MoveNet inference.

The compare script evaluates native YOLO/ByteTrack at the exact media timestamps
the browser analyzed. It matches each browser pair to a native pair using both
bounding boxes and an IoU floor of 0.25 per person. This is a comparison of
detector/tracker paths on one clip. It supplies no accuracy or field validation.

## Fallback recording

Run `node tests/server.mjs`, then from another terminal in `web/` run:

```bash
node tests/capture.mjs .cache/capture
ffmpeg -f concat -safe 0 -i .cache/capture/capture.txt -an \
  -vf 'fps=24,scale=1200:-2' -c:v libx264 -crf 22 -preset fast \
  -pix_fmt yuv420p -movflags +faststart .cache/argus-browser-fallback.mp4
```

The script clicks Start, selects 0.5× speed in the group scenario, records a
full playthrough using Chromium compositor frames, and captures a JPEG poster
when the scene first reads Confirmed · Mob assault. The run also captures both
themes at 375 px and 1440 px for visual review.

## Third-party components

- Pyodide 0.27.7 uses MPL-2.0 and bundles CPython 3.12.7. The release includes
  both license texts and the NumPy 2.0.2 wheel, including its BSD license and
  associated notices. [Pyodide release](https://github.com/pyodide/pyodide/tree/0.27.7) · [NumPy license](https://numpy.org/doc/2.0/license.html)
- ONNX Runtime Web 1.23.2 uses MIT. The release includes the upstream notices.
  [License](https://cdn.jsdelivr.net/gh/microsoft/onnxruntime@v1.23.2/LICENSE)
- MoveNet MultiPose Lightning v1 comes from Google. The release includes the
  Apache-2.0 license and uses Xenova's pre-existing ONNX conversion, SHA-256
  `60f724a56f0119d22d2afcf530019db307c77d4ea598eb5bd53bb65afe93930d`.
  [Original model](https://www.kaggle.com/models/google/movenet) · [Pinned conversion and license](https://huggingface.co/Xenova/movenet-multipose-lightning/tree/8506174df310cf154b97352afa98d1ea4b1e4b47)
