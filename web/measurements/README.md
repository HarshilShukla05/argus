# Browser experiment

A private test used an 8.8-second, 15 fps, 960-pixel-wide excerpt of two judo
partners. The clip and rendered frames are absent from the release. Local test
source SHA-256 after preprocessing was
`4caa4025c9fb196245bb04a7cabb1730274eef3d3c91f4f50b2c8fbe8fa4bb1f`.
[Source and credits](https://commons.wikimedia.org/wiki/File:Tai-otoshi_in_detail_by_Laszlo_Horvath_edited_0.webm)

`movenet-vs-yolo.json` records native inference on the browser's exact media
timestamps. Chrome's single-thread WASM path analyzed 44 observations. 25
contained a scored browser pair, all 25 matched a YOLO pair by two bounding
boxes. Mean and maximum absolute score differences were 0.00007562 and
0.00096066. This particular clip stays near the bottom of the heuristic scale.
The values do not measure agreement on alerts or other scenes.

Hardware was an Intel Xeon Platinum 8573C on Debian 13 with a four-CPU
container quota and Chromium 156.0.8078.79. Browser WASM performed 5.0
analyzed observations per media second. Median pose inference was 109.8 ms
and the median Python round trip was 5.8 ms, each measured through the browser
test hook. That is CPU evidence. The repository's 8 fps WebGPU target is
defined for recent laptop hardware. Forced software WebGPU instantiated the
session but failed during warm-up and reverted to WASM. The final build skips
known software adapters. Hardware WebGPU throughput remains unmeasured.

## Webcam projection check

Chromium's fake camera device read 640 × 480, 15 fps frames from seconds
18–35 of the public-domain 1901 film *Gordon Sisters Boxing*. The test requested
camera permission and processed the returned MediaStream through the real
MoveNet, browser tracker and Python pipeline. None of this footage is in the
release. [Source and rights](https://commons.wikimedia.org/wiki/File:Gordon_Sisters_Boxing_(1901).webm)

The application emitted projections on 2 of 57 analyzed camera observations.
One projected a 206 ms closest approach. The next co-tracked observation
was 333 ms later and showed a smaller wrist-to-head separation (98.6 to
81.5 pixels in that fixed test image). That supports the direction of
approach. Sampling was too sparse to verify the 206 ms estimate or locate
actual contact. The other cue lost the wrist in the next observation. A
separate modern boxing file produced a 236 ms cue near an already-extended
glove. We could not validate successful advance timing there either.
These tests verify browser output on real imagery and expose its timing
limitations. They do not establish advance-warning accuracy.

To replay the webcam test with your own local Y4M file:

```bash
cd web
ARGUS_CAMERA_VIDEO=/path/to/local.y4m \
  ARGUS_CAMERA_TRACE=/tmp/argus-camera.json npm test -- tests/video.spec.ts -g 'camera feed'
```
