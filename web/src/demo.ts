import { paint, tierColor, type Colors } from "./render";
import { VideoAnalysis, type LiveFrame } from "./video";
import { WorkerClient } from "./worker-client";
import { style } from "./styles";
import type { Frame, Schema, Scenario, Manifest, Pair } from "./protocol";

export const disclosure = "Pre-alpha research code. This demo uses the heuristic scorer, not the trained model. It is not a safety product. The repo's own ship gates are not met yet.";

// inputs: "all" (default) offers scripted scenes, a local video and the camera.
// "camera" offers only the camera, for a host page that wants the live case alone.
type Options = {
  theme: "dark" | "light"; reducedMotion: boolean; onStatus?: (message: string) => void;
  inputs?: "all" | "camera";
};
const tierRank: Record<Frame["scene"]["tier"], number> = { NORMAL: 0, WATCH: 1, IMMINENT: 2, CONFIRMED: 3 };

const dark = {
  bg: "#12181e", fg: "#eef3f6", muted: "#a7b4bf", border: "#415263", accent: "#8bb9ff",
  green: "#83deb0", yellow: "#f2d078", orange: "#ffb782", red: "#ff8d8d", violet: "#d0a9ff", aqua: "#83e0d6",
};
const light = {
  bg: "#f9faf9", fg: "#192733", muted: "#415263", border: "#9cabb5", accent: "#1d53a5",
  green: "#176142", yellow: "#705008", orange: "#8e3c09", red: "#a52331", violet: "#662792", aqua: "#135f63",
};
const colorVars = { bg: "--bg", fg: "--fg", muted: "--fg-muted", border: "--border", accent: "--accent",
  green: "--green", yellow: "--yellow", orange: "--orange", red: "--red", violet: "--violet", aqua: "--aqua" };

// A module with an i8x16 splat. Validating it distinguishes SIMD from baseline WASM.
const simdTest = Uint8Array.of(0,97,115,109,1,0,0,0,1,4,1,96,0,0,3,2,1,0,10,9,1,7,0,65,0,253,15,26,11);
const assets = new URL("./", import.meta.url);
const title = (value: string) => value.toLowerCase().replaceAll("_", " ").replace(/^./, (a) => a.toUpperCase());

function node<K extends keyof HTMLElementTagNameMap>(tag: K, value: string) {
  const element = document.createElement(tag);
  element.textContent = value;
  return element;
}

export async function mount(el: HTMLElement, opts: Options) {
  const host = document.createElement("div");
  const shadow = host.attachShadow({ mode: "open" });
  const defaults = opts.theme === "dark" ? dark : light;
  host.style.colorScheme = opts.theme;
  const computed = getComputedStyle(el);
  const colors = { ...defaults };
  for (const [name, property] of Object.entries(colorVars) as [keyof Colors, string][]) {
    colors[name] = computed.getPropertyValue(property).trim() || defaults[name];
    host.style.setProperty(property, colors[name]);
  }
  for (const name of ["--bg-dim", "--bg-raised", "--fg-dim"]) {
    host.style.setProperty(name, computed.getPropertyValue(name).trim() || (name === "--fg-dim" ? colors.muted : colors.bg));
  }
  shadow.innerHTML = `<style>${style}</style>
    <section class="demo" aria-label="Argus browser demo">
      <p class="disclosure">${disclosure}</p>
      <p class="status" role="status">Starting Argus…</p>
      <div class="body" hidden>
        <div class="inputs" aria-label="Video inputs">
          <label class="file-label">Open local video<input class="file visually-hidden" type="file" accept="video/*" aria-label="Open local video"></label>
          <button type="button" class="camera">Use camera</button>
          <button type="button" class="stop-live" hidden>Stop video</button>
        </div>
        <p class="caption privacy" hidden>Video stays on this device. Nothing is uploaded.</p>
        <div class="controls" aria-label="Scenario controls">
          <label>Scenario <select class="scenario">
            <option value="mob">Group converges</option><option value="one_on_one">One-on-one</option>
            <option value="hug">Hug</option><option value="crowd">Crowd</option>
          </select></label>
          <button type="button" class="play action">Play</button>
          <button type="button" class="step">Step</button>
          <label>Speed <select class="speed">
            <option value="0.5">0.5×</option><option selected value="1">1×</option><option value="2">2×</option>
          </select></label>
        </div>
        <div class="columns">
          <div class="monitor">
            <div class="viewport">
              <div class="readout"><strong class="tier"></strong><span class="clock"></span></div>
              <canvas class="view" role="img" aria-label="Tracked skeletons, pair links and geometric forecasts"></canvas>
              <p class="reason"></p>
              <p class="recent" hidden></p>
              <canvas class="chart" role="img" aria-label="Pair heuristic scores over the previous ten seconds" width="960" height="80" hidden></canvas>
              <p class="chart-summary" hidden></p><ul class="chart-legend" hidden aria-label="Visible pair scores"></ul>
            </div>
          </div>
          <aside aria-label="Evidence">
            <h2>Tracked pairs</h2><p class="caption">IDs · heuristic score · projected time<br>Pair tiers use the current frame.</p><div class="pairs"></div>
            <h2 class="features-heading">Closest pair</h2><dl class="features"></dl>
          </aside>
        </div>
        <section class="catches-box" aria-label="Caught events" hidden>
          <h2>Caught</h2>
          <p class="caption">Each time the scene rises to Watch, Imminent or Confirmed, the moment stays here.</p>
          <ol class="catches"></ol>
        </section>
        <div class="foot">
          <p class="caption">TL = torso length. Arrows show projected limb motion.</p>
          <label><input type="checkbox" disabled> Learned model (needs licence check)</label>
        </div>
        <p class="announcement visually-hidden" aria-live="polite"></p>
      </div>
    </section>`;
  el.append(host);
  const q = <T extends HTMLElement>(selector: string) => shadow.querySelector<T>(selector)!;
  const status = q(".status");
  function report(message: string) {
    status.textContent = message;
    opts.onStatus?.(message);
  }
  const priorTabIndex = el.getAttribute("tabindex");
  function focusPage(event: KeyboardEvent) {
    if (event.key !== "Escape") return;
    event.stopPropagation();
    if (priorTabIndex === null) el.tabIndex = -1;
    el.focus();
  }
  host.addEventListener("keydown", focusPage);
  if (typeof WebAssembly === "undefined" || !WebAssembly.validate(simdTest)) {
    const message = "This browser needs WebAssembly SIMD to run the Argus demo.";
    report(message);
    host.remove();
    throw new Error(message);
  }
  const engine = new WorkerClient(new URL("engine-worker.js", assets), report);
  const rpc = <T>(op: string, data?: unknown) => engine.call<T>(op, data);

  let timer: number | undefined;
  let active = true;
  let frames: Frame[] = [];
  let index = 0;
  let schema: Schema;
  let pythonReadyMs = 0;
  let scenarioMs = 0;
  let lastAnnouncement = "";
  const select = q<HTMLSelectElement>(".scenario");
  const speed = q<HTMLSelectElement>(".speed");
  const play = q<HTMLButtonElement>(".play");
  const step = q<HTMLButtonElement>(".step");
  const tier = q(".tier");
  const pairs = q(".pairs");
  const features = q(".features");
  const canvas = q<HTMLCanvasElement>(".view");
  let current: Frame;
  let video: VideoAnalysis | undefined;
  const chart = q<HTMLCanvasElement>(".chart");
  const summary = q(".chart-summary");
  const recent = q(".recent");
  const legend = q(".chart-legend");
  const liveTrace: LiveFrame[] = [];
  const liveControl = q<HTMLButtonElement>(".stop-live");
  const testing = new URLSearchParams(location.search).has("test");
  const cameraOnly = opts.inputs === "camera";
  const catchesBox = q(".catches-box");
  const catches = q<HTMLOListElement>(".catches");
  let lastRank = 0;
  let caught = 0;

  // A persistent record of each rise in the scene tier, with a thumbnail of that frame.
  function recordCatch(frame: Frame) {
    const rank = tierRank[frame.scene.tier];
    const rising = rank > lastRank;
    lastRank = rank;
    if (!rising || rank === 0) return;
    const strike = frame.pairs.flatMap(({ strikes }) => strikes)
      .reduce<Frame["pairs"][number]["strike"]>((first, s) => !first || s.time_to_contact < first.time_to_contact ? s : first, null);
    const who = strike ? `#${strike.attacker} → #${strike.target}` : frame.focus ? `#${frame.focus.join(" / #")}` : "";
    const item = document.createElement("li");
    item.dataset.tier = frame.scene.tier;
    const thumb = document.createElement("canvas");
    thumb.width = 192;
    thumb.height = Math.round(192 * canvas.height / Math.max(1, canvas.width));
    thumb.getContext("2d")!.drawImage(canvas, 0, 0, thumb.width, thumb.height);
    thumb.setAttribute("role", "img");
    thumb.setAttribute("aria-label", `Frame at ${frame.t.toFixed(1)} seconds`);
    const tierName = frame.scene.pattern === "NONE" ? title(frame.scene.tier) : `${title(frame.scene.tier)} · ${title(frame.scene.pattern)}`;
    const text = document.createElement("div");
    text.append(node("strong", tierName), node("span", [`${frame.t.toFixed(1)} s`, who].filter(Boolean).join(" · ")),
      node("small", frame.reasons[0] ?? ""));
    item.append(thumb, text);
    item.querySelector("strong")!.setAttribute("style", `color: ${colors[tierColor[frame.scene.tier]]}`);
    catches.prepend(item);
    while (catches.children.length > 8) catches.lastElementChild!.remove();
    catchesBox.hidden = false;
    caught++;
  }
  // The raw camera picture, shown until the first analyzed frame replaces it.
  function showPreview(source: HTMLVideoElement) {
    const scale = Math.min(1, 960 / Math.max(source.videoWidth, source.videoHeight));
    const width = Math.max(1, Math.round(source.videoWidth * scale));
    const height = Math.max(1, Math.round(source.videoHeight * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(source, 0, 0, width, height);
    const label = "Camera on · loading the pose model";
    ctx.font = `600 ${Math.max(12, Math.round(15 * width / 960))}px monospace`;
    const pad = 8;
    ctx.fillStyle = colors.bg;
    ctx.fillRect(pad, pad, ctx.measureText(label).width + 2 * pad, 26);
    ctx.fillStyle = colors.yellow;
    ctx.fillText(label, 2 * pad, pad + 18);
    tier.textContent = "Starting";
    tier.style.color = colors.yellow;
  }
  function idleCamera() {
    tier.textContent = "Camera off";
    tier.style.color = colors.muted;
    q(".clock").textContent = "";
    q(".reason").textContent = "Turn on your camera and put two people in view. Argus follows each pair and flags an attack as it happens.";
    pairs.replaceChildren(node("p", "No people tracked yet"));
    features.replaceChildren(node("dt", "Waiting for a pair"), node("dd", "—"));
    canvas.getContext("2d")!.clearRect(0, 0, canvas.width, canvas.height);
  }

  function startLive(file?: File) {
    stop();
    q(".controls").hidden = true;
    q(".privacy").hidden = false;
    liveControl.hidden = false;
    liveControl.textContent = cameraOnly ? "Stop camera" : "Stop video";
    chart.hidden = summary.hidden = legend.hidden = false;
    liveTrace.length = 0;
    chart.getContext("2d")!.clearRect(0, 0, chart.width, chart.height);
    canvas.getContext("2d")!.clearRect(0, 0, canvas.width, canvas.height);
    tier.textContent = "";
    q(".clock").textContent = "";
    q(".reason").textContent = "Waiting for the first analyzed frame…";
    pairs.replaceChildren();
    features.replaceChildren();
    summary.textContent = "";
    recent.hidden = false;
    recent.textContent = "A projection will appear when a tracked limb approaches another person.";
    legend.replaceChildren();
    report(file ? "Opening local video…" : "Requesting access to the camera…");
    lastRank = 0;
    if (cameraOnly) camera.hidden = true;
    void video!.start(file);
  }
  function showScoreHistory(update: LiveFrame) {
    recordCatch(update.frame);
    liveTrace.push(update);
    if (liveTrace.length > 300) liveTrace.shift();
    const end = update.frame.t;
    const values = new Map<string, [number, number][]>();
    for (const { frame } of liveTrace) {
      if (frame.t < end - 10) continue;
      for (const { ids, evidence } of frame.pairs) {
        const pair = ids.join("/");
        if (!values.has(pair)) values.set(pair, []);
        values.get(pair)!.push([frame.t, evidence.score]);
      }
    }
    const ctx = chart.getContext("2d")!;
    ctx.clearRect(0, 0, chart.width, chart.height);
    ctx.strokeStyle = colors.border;
    ctx.beginPath();
    ctx.moveTo(0, chart.height / 2);
    ctx.lineTo(chart.width, chart.height / 2);
    ctx.stroke();
    const palette = [colors.accent, colors.green, colors.violet, colors.orange, colors.aqua];
    const pairColor = (pair: string) => {
      const [a, b] = pair.split("/").map(Number);
      return palette[(a * 3 + b) % palette.length];
    };
    for (const [pair, series] of values) {
      ctx.strokeStyle = pairColor(pair);
      ctx.lineWidth = 2;
      ctx.beginPath();
      let prev = -Infinity;
      for (const [time, score] of series) {
        const x = ((time - end + 10) / 10) * chart.width;
        const y = (1 - score) * (chart.height - 8) + 4;
        if (time - prev > 0.5) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        prev = time;
      }
      ctx.stroke();
    }
    legend.replaceChildren(...update.frame.pairs.map(({ ids, evidence }) => {
      const label = node("li", `#${ids.join("/#")} ${evidence.score.toFixed(3)}`);
      label.style.setProperty("--pair-color", pairColor(ids.join("/")));
      return label;
    }));
    const latest = update.frame.pairs.flatMap(({ strikes }) => strikes)
      .reduce<Frame["pairs"][number]["strike"]>((first, strike) =>
        !first || strike.time_to_contact < first.time_to_contact ? strike : first, null);
    if (latest) {
      const lead = Math.round(latest.time_to_contact * 1000);
      recent.textContent = `Latest projection · #${latest.attacker} → #${latest.target} · ${lead} ms to closest approach · issued at ${end.toFixed(2)} s`;
    }
    const { fp, backend } = update.metrics;
    summary.textContent = `Last 10 s · ${backend} pose · ${fp.toFixed(1)} analyzed fps · ${update.frame.pairs.length} current pairs`;
  }
  const fileInput = q<HTMLInputElement>(".file");
  fileInput.onchange = () => {
    const file = fileInput.files?.[0];
    if (file) startLive(file);
    fileInput.value = "";
  };
  const camera = q<HTMLButtonElement>(".camera");
  camera.onclick = () => startLive();
  liveControl.onclick = () => {
    video?.stop();
    if (cameraOnly) {
      liveControl.hidden = chart.hidden = summary.hidden = legend.hidden = recent.hidden = true;
      camera.hidden = false;
      idleCamera();
      report("Camera off");
      return;
    }
    q(".controls").hidden = false;
    q(".privacy").hidden = chart.hidden = summary.hidden = legend.hidden = recent.hidden = liveControl.hidden = true;
    render();
    report("Scripted skeletons · Python heuristic");
  };

  function display(frame: Frame, image?: CanvasImageSource) {
    current = frame;
    paint(canvas, frame, schema, colors, image);
    const { scene } = frame;
    tier.textContent = scene.pattern === "NONE" ? title(scene.tier) : `${title(scene.tier)} · ${title(scene.pattern)}`;
    tier.style.color = colors[tierColor[scene.tier]];
    q(".clock").textContent = `${frame.t.toFixed(2)} s · ${frame.people.length} tracks · ${scene.n_active_dyads} active`;
    const reason = frame.reasons[0] || (image && frame.people.length === 1
      ? "Keep two people in view to inspect pair motion."
      : "No positive evidence rules on this frame.");
    q(".reason").textContent = reason;
    const spoken = `${tier.textContent}. ${reason.replace(/\b\d+ms/, "a projected approach")}`;
    if (spoken !== lastAnnouncement) q(".announcement").textContent = lastAnnouncement = spoken;
    const isFocus = (pair: Pair) => frame.focus?.every((n, i) => n === pair.ids[i]);
    pairs.replaceChildren(...[...frame.pairs].sort((a, b) => b.evidence.score - a.evidence.score).map((pair) => {
      const row = node("div", "");
      row.className = "pair-row";
      row.dataset.focus = String(!!isFocus(pair));
      row.append(node("span", `#${pair.ids.join(" / #")}`), node("span", pair.evidence.score.toFixed(3)),
        node("span", pair.strike ? `${Math.round(1000 * pair.strike.time_to_contact)} ms` : "—"));
      const pairTier = pair.evidence.score >= frame.thresholds[1] ? "Confirmed"
        : pair.evidence.score >= frame.thresholds[0] ? "Imminent" : pair.strike ? "Watch" : "Normal";
      row.append(node("small", [pairTier, pair.evidence.reasons[0]].filter(Boolean).join(" · ")));
      return row;
    }));
    if (!frame.pairs.length) pairs.append(node("p", "No candidate pairs"));
    const focus = frame.pairs.find(isFocus);
    q(".features-heading").textContent = focus ? `Closest pair · #${focus.ids.join(" / #")}` : "Closest pair";
    features.replaceChildren(...(focus ? schema.features.flatMap((name, i) => [
      node("dt", name.replaceAll("_", " ")), node("dd", focus.features[i]?.toFixed(3) ?? "—"),
    ]) : [node("dt", "Waiting for a pair"), node("dd", "—")]));
  }
  function stop() {
    if (timer !== undefined) window.clearInterval(timer);
    timer = undefined;
    play.textContent = index === frames.length - 1 ? "Replay" : "Play";
  }
  function render() {
    display(frames[index]);
    step.disabled = index >= frames.length - 1;
  }
  function advance() {
    if (index < frames.length - 1) index++;
    render();
    if (index >= frames.length - 1) {
      stop();
      report("Scenario complete");
    }
  }
  function start() {
    if (index >= frames.length - 1) { index = 0; render(); }
    report("Scripted skeletons · Python heuristic");
    play.textContent = "Pause";
    timer = window.setInterval(advance, 1000 / (15 * Number(speed.value)));
  }
  const scenario = (name: Scenario) => rpc<Frame[]>("scenario", name);
  async function selectScenario() {
    stop();
    play.disabled = step.disabled = select.disabled = fileInput.disabled = camera.disabled = true;
    report("Running the Python scene pipeline…");
    try {
      const started = performance.now();
      frames = await scenario(select.value as Scenario);
      scenarioMs = performance.now() - started;
      if (!active) return;
      index = 0;
      render();
      report("Scripted skeletons · Python heuristic");
    } finally {
      if (active) play.disabled = select.disabled = fileInput.disabled = camera.disabled = false;
    }
  }
  play.onclick = () => timer === undefined ? start() : stop();
  step.onclick = () => { stop(); advance(); };
  speed.onchange = () => { if (timer !== undefined) { stop(); start(); } };
  select.onchange = () => void selectScenario().catch((error) => report(error.message));
  function unmount() {
    active = false;
    stop();
    video?.dispose();
    engine.close();
    if (priorTabIndex === null && el.getAttribute("tabindex") === "-1") el.removeAttribute("tabindex");
    host.remove();
  }

  try {
    const response = await fetch(new URL("manifest.json", assets));
    if (!response.ok) throw new Error("Could not load the Argus bundle manifest.");
    const manifest = await response.json() as Manifest;
    const started = performance.now();
    schema = await rpc<Schema>("init", manifest);
    pythonReadyMs = performance.now() - started;
    video = new VideoAnalysis(engine, manifest, report, (update, image) => {
      display(update.frame, image);
      showScoreHistory(update);
    }, () => { liveControl.textContent = cameraOnly ? "Stop camera" : "Back to scenarios"; }, showPreview);
    if (cameraOnly) {
      // Load the pose model now, while the visitor reads, instead of after Turn on camera.
      void video.prepare().then(
        (backend) => { if (active && liveControl.hidden) report(`Ready (${backend} pose). Turn on your camera to start.`); },
        () => {},
      );
      q(".controls").hidden = true;
      q(".file-label").hidden = true;
      q(".privacy").hidden = false;
      camera.textContent = "Turn on camera";
      camera.classList.add("action");
      idleCamera();
      report("Ready. Turn on your camera to start.");
    } else {
      await selectScenario();
    }
    q(".body").hidden = false;
  } catch (error) {
    const message = "Argus could not start in this browser.";
    report(message);
    unmount();
    throw error;
  }
  const test = testing ? { scenario, frame: () => current, live: () => liveTrace.slice(), caught: () => caught, startup: () => ({ pythonReadyMs, scenarioMs }) } : undefined;
  return { unmount, test };
}
