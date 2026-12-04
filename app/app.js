import { buildFacts, templateNote, verify, polishNote } from "./note.js";
import { imageToInput, decodeImage } from "./preprocess.js";

const $ = (id) => document.getElementById(id);
const views = ["empty", "busy", "error", "result"];
const show = (v) => {
  views.forEach((n) => ($(`view-${n}`).hidden = n !== v));
  $("back").hidden = v === "empty" || v === "busy";
};

// Back to the start screen (sample list). Browser Back does the same: each analysis pushes one history entry.
function goHome() {
  show("empty");
  $("pick-text").textContent = "Choose or take X-ray photo";
  $("pick").value = "";
  window.scrollTo(0, 0);
}
function leaveResult() {
  if (history.state?.chexlite === "result") history.back();  // popstate -> goHome
  else { history.replaceState(null, "", location.pathname); goHome(); }
}
addEventListener("popstate", () => goHome());

let session, meta, current;
let samples = [];
const MIN_SIDE = 128;   // px; smaller images are refused before the model runs

function setStatus(text, cls) {
  $("status-text").textContent = text;
  $("status").className = `status ${cls || ""}`;
}

const SINGLE_KEY = "chexlite-single-thread";
const singleThreadOnly = () => { try { return localStorage.getItem(SINGLE_KEY) === "1"; } catch { return true; } };

async function init() {
  try {
    meta = await (await fetch("model/meta.json")).json();
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", location.href).href;
    const threads = self.crossOriginIsolated && !singleThreadOnly() ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.wasm.numThreads = threads;
    const create = ort.InferenceSession.create("model/chexlite.onnx", { executionProviders: ["wasm"] });
    // Multithreaded WASM can fail or stall on some phones (iOS Safari, low memory). If it does, remember
    // single-threaded for this device and reload once; ONNX Runtime fixes its thread count at first use.
    session = threads > 1
      ? await Promise.race([create, new Promise((_, no) => setTimeout(() => no(new Error("threaded load timed out")), 20000))])
      : await create;
    setStatus("Ready · works offline", "ready");
  } catch (e) {
    console.error(e);
    if (ort.env.wasm.numThreads > 1 && !singleThreadOnly()) {
      try { localStorage.setItem(SINGLE_KEY, "1"); } catch {}
      if (singleThreadOnly()) {                       // only reload if the setting stuck, so this can't loop
        setStatus("Retrying with one thread…", "");
        location.reload();
        return;
      }
    }
    setStatus("Model failed to load", "fail");
    $("pick-label").setAttribute("aria-disabled", "true");
    $("pick").disabled = true;
    return;
  }
  $("back").onclick = leaveResult;
  $("home").onclick = (e) => { e.preventDefault(); leaveResult(); };
  $("about-metrics").textContent = meta.metrics_summary || `Thresholds from ${meta.threshold_source}.`;
  await loadSamples();
  const img = new URLSearchParams(location.search).get("img");  // e.g. ?img=samples/x.jpg (demo links)
  if (img && new URL(img, location.href).origin === location.origin) {
    const s = samples.find((x) => `samples/${x.file}` === img.replace(/^\.\//, ""));
    analyze(await (await fetch(img)).blob(), s?.caption);
  }
  if ("serviceWorker" in navigator) {
    // First visit: the service worker (which adds the cross-origin-isolation headers) only controls the
    // page after a reload. Reload once, right away, unless the user has already started analyzing.
    if (!self.crossOriginIsolated && !navigator.serviceWorker.controller) {
      navigator.serviceWorker.addEventListener("controllerchange", () => {
        let done = false;
        try { done = sessionStorage.getItem("chexlite-coi") === "1"; sessionStorage.setItem("chexlite-coi", "1"); } catch { done = true; }
        if (!done && !current) location.reload();
      });
    } else if (navigator.serviceWorker.controller) {
      // Returning visit after a deploy: the old worker served this page while the new one installed, and it has
      // now taken over (skipWaiting + clients.claim in sw.js). Reload once to show the new version, but only on
      // the start screen so an open result is never thrown away.
      navigator.serviceWorker.addEventListener("controllerchange", () => {
        if (!current && !$("view-empty").hidden) location.reload();
      });
    }
    navigator.serviceWorker.register("sw.js").catch(() => {});
  }
}

async function loadSamples() {
  try {
    const list = await (await fetch("samples/samples.json")).json();
    if (!list.length) return;
    samples = list;
    for (const s of list) {
      const b = document.createElement("button");
      b.className = "chip"; b.type = "button"; b.textContent = s.name;
      b.onclick = async () => analyze(await (await fetch(`samples/${s.file}`)).blob(), s.caption);
      $("sample-list").append(b);
    }
    $("samples").hidden = false;
  } catch { /* no samples bundled */ }
}

// Same preprocessing as training, pixel for pixel (see preprocess.js).
const toTensor = (bitmap) => {
  const s = meta.img_size;
  return new ort.Tensor("float32", imageToInput(bitmap, meta), [1, 3, s, s]);
};

// Show the image that was turned away, so the user can see what was checked (gate and size errors only).
// Drawn from the decoded bitmap onto a canvas, like the result view: iOS Safari doesn't show blob: <img>
// URLs on this cross-origin-isolated page.
function showRejected(bitmap) {
  const c = $("error-img");
  c.hidden = !bitmap;
  if (!bitmap) return;
  const scale = Math.min(1, 480 / bitmap.height, 960 / bitmap.width);   // 2x the 240 px display height
  c.width = Math.max(1, Math.round(bitmap.width * scale));
  c.height = Math.max(1, Math.round(bitmap.height * scale));
  c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
}

// caption: optional note shown under the heatmap (bundled samples only, see samples/samples.json).
async function analyze(file, caption) {
  if (!session) return;
  showRejected(null);
  show("busy");
  $("pick-text").textContent = "Check another X-ray";
  if (history.state?.chexlite !== "result") {
    history.replaceState(null, "", location.pathname);  // drop ?img= so Back lands on the start screen
    history.pushState({ chexlite: "result" }, "", location.pathname);
  }
  try {
    const bitmap = await decodeImage(file);
    if (Math.min(bitmap.width, bitmap.height) < MIN_SIDE) {
      current = null;
      $("error-title").textContent = "This image is too small to read";
      $("error-text").textContent = `It is ${bitmap.width} × ${bitmap.height} pixels. ChexLite needs at least ${MIN_SIDE} pixels on each side; use the original film image, not a thumbnail.`;
      showRejected(bitmap);
      setStatus("Ready · works offline", "ready");
      show("error");
      return;
    }
    const t0 = performance.now();
    const out = await session.run({ image: toTensor(bitmap) });
    const ms = Math.round(performance.now() - t0);
    const why = gateFailure(out);
    if (why) {                                        // not what the classifier was built for: no result
      current = null;
      $("error-title").textContent = "This isn't a standard upright frontal chest film";
      $("error-text").textContent = `${why} ChexLite only reads upright frontal (PA or AP) chest films, so no result is shown. If this is a frontal chest film, have a radiologist read it.`;
      showRejected(bitmap);
      setStatus("Ready · works offline", "ready");
      show("error");
      return;
    }
    const facts = buildFacts(out.probs.data, out.cams.data, meta);
    current = { bitmap, cams: out.cams.data, facts, ms, caption };
    render();
  } catch (e) {
    console.error(e);
    $("error-title").textContent = "Couldn't read that image";
    $("error-text").textContent = "Try a JPEG or PNG of a frontal chest X-ray.";
    setStatus("Ready · works offline", "ready");
    show("error");
  }
}

// Input gate (export/input_gate.py): two small heads on the classifier's own features, baked into the
// ONNX graph. Thresholds were set on dev frontal films; see experiments_results/input_gate.json.
function gateFailure(out) {
  const g = meta.input_gate;
  if (!g || !out.gate_logit || !out.ood) return null;
  if (out.gate_logit.data[0] < g.gate_logit_min) return "It may be a lateral view, rotated or upside down, or not a chest X-ray.";
  if (out.ood.data[0] > g.ood_max) return "It is unlike the chest films the model was trained on (it may be rotated, inverted, cropped or not a chest X-ray).";
  return null;
}

function render() {
  const { facts, ms } = current;
  const flagged = facts.findings.filter((f) => f.flagged);

  const dec = $("decision");
  dec.className = `card decision ${facts.refer ? "refer" : "clear"}`;
  const names = flagged.map((f) => f.name.toLowerCase()).join(", ");
  $("decision-kicker").textContent = facts.refer ? "Suggest referral" : "No referral suggested";
  $("decision-title").textContent = facts.refer
    ? (flagged.length ? `Check ${names}` : "Get a radiologist read")
    : (flagged.length ? `Take a closer look: ${names}` : "Nothing flagged");
  $("decision-sub").textContent = facts.refer
    ? "Send this study to a radiologist for review."
    : flagged.length
      ? "Below the referral threshold. Review the highlighted areas and use clinical judgment."
      : "This doesn't rule out disease. Use clinical judgment.";

  drawXray();
  $("sample-caption").hidden = !current.caption;
  $("sample-caption").textContent = current.caption || "";
  const chips = $("heat-chips");
  chips.replaceChildren();
  const order = [...facts.findings].sort((a, b) => b.p / b.thr - a.p / a.thr);
  order.forEach((f, i) => {
    const c = document.createElement("button");
    c.type = "button"; c.className = "chip"; c.setAttribute("role", "radio");
    c.textContent = f.name;
    c.setAttribute("aria-checked", i === 0 ? "true" : "false");
    c.tabIndex = i === 0 ? 0 : -1;                 // roving tabindex (ARIA radiogroup pattern)
    c.onclick = () => {
      chips.querySelectorAll(".chip").forEach((x) => { x.setAttribute("aria-checked", "false"); x.tabIndex = -1; });
      c.setAttribute("aria-checked", "true");
      c.tabIndex = 0;
      drawHeat(meta.labels.indexOf(f.label));
    };
    chips.append(c);
  });
  chips.onkeydown = (e) => {
    const all = [...chips.querySelectorAll(".chip")];
    const k = all.indexOf(document.activeElement);
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (k < 0 || !step) return;
    e.preventDefault();
    const next = all[(k + step + all.length) % all.length];
    next.focus();
    next.click();
  };
  drawHeat(meta.labels.indexOf(order[0].label));

  const ul = $("findings");
  ul.replaceChildren();
  for (const f of order) {
    // Threshold maps to 50%: [0, thr] -> [0, 50%], [thr, 1] -> [50%, 100%]
    const pos = f.p < f.thr ? 50 * f.p / f.thr : 50 + 50 * (f.p - f.thr) / (1 - f.thr);
    const li = document.createElement("li");
    li.innerHTML = `
      <div class="f-row"><span class="f-name"></span><span class="pill ${f.flagged ? "on" : "off"}">${f.flagged ? "Flagged" : "Not flagged"}</span></div>
      <div class="bar ${f.flagged ? "on" : ""}" role="img"><i style="width:${pos.toFixed(1)}%"></i></div>
      <div class="f-meta"></div>`;
    li.querySelector(".f-name").textContent = f.name;
    // 2 decimals, the same as the note, unless score and threshold round to the same 2-decimal value
    // ("0.05 vs 0.05" would hide which side of the threshold the score is on).
    const d = f.p === f.thr ? 3 : 2;
    const sc = f.p_raw.toFixed(d), th = f.thr_raw.toFixed(d);
    li.querySelector(".bar").setAttribute("aria-label", `${f.name}: score ${sc}, threshold ${th}`);
    li.querySelector(".f-meta").textContent = `Score ${sc} · threshold ${th}${f.flagged && f.region ? ` · ${f.region}` : ""}`;
    if (nearThreshold(f.p_raw, f.thr_raw)) {
      const near = document.createElement("div");
      near.className = "f-near";
      near.textContent = f.flagged
        ? "Close to threshold: only just flagged."
        : "Close to threshold: only just below the flag.";
      li.append(near);
    }
    if (f.label === "Cardiomegaly" && !f.flagged) {  // valid flag sensitivity 48% (experiments_results/final_valid.json)
      const warn = document.createElement("div");
      warn.className = "f-warn";
      warn.textContent = "This flag caught only about half of enlarged hearts in testing (48%), so no flag doesn't rule one out.";
      li.append(warn);
    }
    ul.append(li);
  }

  renderNote(facts);
  setStatus(`Ready · analyzed in ${ms} ms`, "ready");
  show("result");
}

// "Close to threshold": within 0.05 of the flag threshold and within half the threshold, so low thresholds
// (consolidation 0.05) don't mark every near-zero score as borderline.
function nearThreshold(p, thr) {
  const d = Math.abs(p - thr);
  return d <= 0.05 && d <= 0.5 * thr;
}

const AI_KEY = "chexlite-ai-note";
const aiEnabled = () => { try { return localStorage.getItem(AI_KEY) === "on"; } catch { return false; } };

let noteSeq = 0;
async function renderNote(facts) {
  noteSeq++;
  $("ai-note-status").hidden = true;
  const badge = $("note-badge");
  $("note").textContent = templateNote(facts);
  badge.textContent = "Template";
  badge.className = "badge";
  const btn = $("ai-note-btn");
  btn.hidden = aiEnabled();
  btn.onclick = async () => {
    try { localStorage.setItem(AI_KEY, "on"); } catch { /* private mode: enable for this session only */ }
    btn.hidden = true;
    await checkStorage();
    aiNote(facts, true);
  };
  if (aiEnabled()) aiNote(facts, false);
}

// The note model and its runtime (~235 MB) is cached for offline use; ask for persistent storage and warn if space is short.
async function checkStorage() {
  try {
    await navigator.storage?.persist?.();
    const est = await navigator.storage?.estimate?.();
    if (est && est.quota - est.usage < 400e6) {
      const s = $("ai-note-status");
      s.hidden = false;
      s.textContent = "Low browser storage: the note model may not stay cached for offline use.";
    }
  } catch { /* storage API unavailable */ }
}

// The on-device LLM note is optional and opt-in: shown only if the verifier passes, else the template stays.
async function aiNote(facts, firstTime) {
  const seq = noteSeq;
  const status = $("ai-note-status");
  const badge = $("note-badge");
  try {
    const llm = await import("./llm.js");
    status.hidden = false;
    status.textContent = firstTime ? "Downloading the note model…" : "Writing note on this device (can take a minute; the template is shown meanwhile)…";
    await llm.loadModel((p) => {
      if (p.status === "progress" && p.total > 5e6) status.textContent = `Downloading the note model… ${Math.round(p.progress)}%`;
    });
    const nt = (llm.backend.match(/\d+/) || ["1"])[0];
    const how = llm.backend === "webgpu" ? "on this device's GPU" : `on this device (${nt} CPU thread${nt === "1" ? "" : "s"})`;
    status.textContent = `Writing note ${how}; the template is shown meanwhile…`;
    const text = await llm.generateNote(facts);
    if (seq !== noteSeq) return;   // a newer image was analyzed meanwhile
    const v = verify(text, facts);
    if (v.ok) {
      $("note").textContent = polishNote(text);   // grammar only, after verify
      badge.textContent = "AI note · checked against model output";
      badge.className = "badge verified";
      status.hidden = true;
    } else {
      console.warn("LLM note rejected:", v.problems);
      status.textContent = "The AI note didn't match the model output, so the template is shown.";
    }
  } catch (e) {
    console.warn("LLM unavailable:", e);
    if (seq !== noteSeq) return;   // the failure belongs to an earlier image
    status.hidden = false;
    status.textContent = "AI note unavailable, so the template is shown.";
  }
}

function drawXray() {
  const { bitmap } = current;
  const c = $("xray");
  const w = Math.min(1024, bitmap.width);
  c.width = w; c.height = Math.round(bitmap.height * w / bitmap.width);
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(bitmap, 0, 0, c.width, c.height);
}

function drawHeat(k) {
  const [h, w] = meta.cam_size;
  const cam = current.cams.subarray(k * h * w, (k + 1) * h * w);
  const small = new OffscreenCanvas(w, h);
  const img = small.getContext("2d").createImageData(w, h);
  for (let i = 0; i < h * w; i++) {
    const v = cam[i];
    const a = v <= 0.35 ? 0 : (v - 0.35) / 0.65;  // weak activation stays transparent
    // amber -> red ramp, max ~60% opacity so anatomy stays visible underneath
    img.data.set([255, Math.round(190 - 150 * a), Math.round(40 - 20 * a), Math.round(155 * Math.sqrt(a))], 4 * i);
  }
  small.getContext("2d").putImageData(img, 0, 0);
  const c = $("heat"), x = $("xray");
  c.width = x.width; c.height = x.height;
  const g = c.getContext("2d");
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = "high";
  g.drawImage(small, 0, 0, c.width, c.height);
}

$("pick").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) analyze(f);
  e.target.value = "";
});
$("about-link").addEventListener("click", (e) => { e.preventDefault(); $("about").showModal(); });
$("status").addEventListener("click", () => $("about").showModal());

show("empty");
init();
