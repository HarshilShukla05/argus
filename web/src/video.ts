import type { Detection, Frame, Manifest } from "./protocol";
import { WorkerClient } from "./worker-client";

export type Measurement = { backend: string; fp: number; inferenceMs: number; pythonMs: number };
export type LiveFrame = { frame: Frame; metrics: Measurement };
type Result = { people: Detection[]; backend: string; inferenceMs: number };

export class VideoAnalysis {
  private run: AbortController | undefined;
  private client: WorkerClient | undefined;
  private ready: Promise<string> | undefined;
  private stream: MediaStream | undefined;
  private url: string | undefined;
  private callback: number | undefined;
  private video = document.createElement("video");
  private input = document.createElement("canvas");

  constructor(
    private engine: WorkerClient,
    private manifest: Manifest,
    private report: (message: string) => void,
    private present: (value: LiveFrame, source: HTMLCanvasElement) => void,
    private end: () => void,
    // Draws the raw camera picture while the pose model loads, so the screen is never black.
    private preview?: (video: HTMLVideoElement) => void,
  ) {
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.preload = "metadata";
  }

  /** Starts loading the pose model now, so it is ready (or nearly) when the camera turns on. */
  prepare() {
    if (!this.client) {
      this.client = new WorkerClient(new URL("pose-worker.js", import.meta.url), this.report);
      this.ready = this.client.call<string>("init", this.manifest);
      // A failed load is reported when the camera starts; do not leave the rejection unhandled.
      this.ready.catch(() => {});
    }
    return this.ready!;
  }

  async start(file?: File) {
    this.stop();
    const control = this.run = new AbortController();
    const { signal } = control;
    try {
      if (file) {
        this.url = URL.createObjectURL(file);
        this.video.src = this.url;
      } else {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access requires HTTPS or localhost.");
        const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        if (signal.aborted) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        this.stream = stream;
        this.video.srcObject = stream;
      }
      const video = this.video;
      if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) {
        throw new Error("This browser cannot synchronize pose analysis with video frames.");
      }
      const metadata = video.readyState >= 1 ? Promise.resolve() : new Promise<void>((resolve, reject) => {
        video.addEventListener("loadedmetadata", () => resolve(), { once: true, signal });
        video.addEventListener("error", () => reject(new Error("This video format could not be opened.")), { once: true, signal });
        signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      });
      const ready = this.prepare();
      const pose = this.client!;
      await metadata;
      signal.throwIfAborted();
      // Show the picture at once. Analysis replaces the preview when its first frame is ready.
      let previewing = true;
      const previewLoop = () => {
        if (!previewing || signal.aborted) return;
        this.preview?.(video);
        video.requestVideoFrameCallback(previewLoop);
      };
      await video.play();
      signal.throwIfAborted();
      if (this.preview) previewLoop();
      this.report("Camera on. Loading the pose model…");
      await ready;
      signal.throwIfAborted();
      await this.engine.call("reset");
      signal.throwIfAborted();
      const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
      this.input.width = Math.round(video.videoWidth * scale);
      this.input.height = Math.round(video.videoHeight * scale);
      const ctx = this.input.getContext("2d")!;
      this.report("Preparing pose inference…");
      const warmup = await createImageBitmap(this.input);
      if (signal.aborted) return warmup.close();
      await pose.call("frame", { bitmap: warmup, time: 0 }, [warmup]);
      await pose.call("reset");
      signal.throwIfAborted();
      let index = 0;
      let lastTime = -Infinity;
      const observationTimes: number[] = [];
      const schedule = () => {
        if (signal.aborted || video.ended) return;
        this.callback = video.requestVideoFrameCallback((_now, { mediaTime }) => {
          this.callback = undefined;
          if (mediaTime - lastTime < 1 / 30 - 0.002) return schedule();
          void sample(mediaTime);
        });
      };
      const sample = async (time: number) => {
        try {
          const width = this.input.width;
          const height = this.input.height;
          ctx.drawImage(video, 0, 0, width, height);
          const bitmap = await createImageBitmap(this.input);
          if (signal.aborted) return bitmap.close();
          const result = await pose.call<Result>("frame", { bitmap, time }, [bitmap]);
          if (signal.aborted) return;
          const pythonStarted = performance.now();
          const frame = await this.engine.call<Frame>("frame", { width, height, time, index: index++, people: result.people });
          if (signal.aborted) return;
          const now = performance.now();
          observationTimes.push(now);
          while (observationTimes[0] < now - 2000) observationTimes.shift();
          const span = now - observationTimes[0];
          const fp = span ? (observationTimes.length - 1) * 1000 / span : 0;
          previewing = false;
          this.present({ frame, metrics: { fp, backend: result.backend, inferenceMs: result.inferenceMs, pythonMs: now - pythonStarted } }, this.input);
          lastTime = time;
          schedule();
        } catch (error) {
          if (!signal.aborted) this.fail(error);
        }
      };
      video.addEventListener("ended", () => { this.report("Video complete"); this.end(); }, { once: true, signal });
      if (video.paused) await video.play();
      signal.throwIfAborted();
      this.report(file ? "Analyzing local video…" : "Analyzing camera…");
      schedule();
    } catch (error) {
      if (!signal.aborted) this.fail(error);
    }
  }

  stop() {
    this.run?.abort();
    this.run = undefined;
    if (this.callback !== undefined) this.video.cancelVideoFrameCallback(this.callback);
    this.callback = undefined;
    this.video.pause();
    this.video.removeAttribute("src");
    this.video.srcObject = null;
    this.video.load();
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = undefined;
    if (this.url) URL.revokeObjectURL(this.url);
    this.url = undefined;
    // The pose worker stays loaded across Stop and Start; dispose() releases it.
  }

  dispose() {
    this.stop();
    this.client?.close();
    this.client = undefined;
    this.ready = undefined;
  }

  private fail(error: unknown) {
    // A failed pose worker is dropped, so the next Start loads a fresh one.
    this.dispose();
    this.report(error instanceof Error ? error.message : String(error));
    this.end();
  }
}
