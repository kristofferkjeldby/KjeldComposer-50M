// KjeldComposer frontend: compose via the local API, show the score with
// OpenSheetMusicDisplay, play it on a sampled grand piano with Tone.js.

const $ = (id) => document.getElementById(id);

const KEYS = {
  "-7": "C♭ major / A♭ minor", "-6": "G♭ major / E♭ minor", "-5": "D♭ major / B♭ minor",
  "-4": "A♭ major / F minor", "-3": "E♭ major / C minor", "-2": "B♭ major / G minor",
  "-1": "F major / D minor", "0": "C major / A minor", "1": "G major / E minor",
  "2": "D major / B minor", "3": "A major / F♯ minor", "4": "E major / C♯ minor",
  "5": "B major / G♯ minor", "6": "F♯ major / D♯ minor", "7": "C♯ major / A♯ minor",
};

// the Key menu: 24 keys, value "sharps|mode" (key signature as sharps / -flats)
const KEY_MENU = {
  major: [["C", 0], ["D♭", -5], ["D", 2], ["E♭", -3], ["E", 4], ["F", -1], ["G♭", -6], ["G", 1],
          ["A♭", -4], ["A", 3], ["B♭", -2], ["B", 5]],
  minor: [["C", -3], ["C♯", 4], ["D", -1], ["E♭", -6], ["E", 1], ["F", -4], ["F♯", 3], ["G", -2],
          ["G♯", 5], ["A", 0], ["B♭", -5], ["B", 2]],
};
const selKey = () => ($("key").value === "" ? "" : $("key").value.split("|")[0]);
const selMode = () => ($("key").value === "" ? "" : $("key").value.split("|")[1]);

function keyName(key, mode) {
  const both = KEYS[key];
  if (!both) return "";
  return mode === "minor" ? both.split(" / ")[1] : mode === "major" ? both.split(" / ")[0] : both;
}

// ---------------------------------------------------------------- state
let osmd = null;
let piece = null;          // last result from the API
let timeline = null;       // tick -> seconds mapping for the current tempo
let cursorTicks = [];      // OSMD cursor positions in ticks
let piano = null;
let playing = false;
let paused = false;
let endAt = 0;            // Transport seconds at which playback ends
let cursorIndex = 0;       // index into cursorTicks the cursor is at
let startTick = 0;         // tick the current playback started from
let playStartAudio = 0;    // Transport seconds at that tick

// ---------------------------------------------------------------- setup
function initControls() {
  const key = $("key");
  key.add(new Option("Model's choice", ""));
  for (const mode of ["major", "minor"]) {
    const g = document.createElement("optgroup");
    g.label = mode === "major" ? "Major" : "Minor";
    for (const [name, k] of KEY_MENU[mode]) g.appendChild(new Option(`${name} ${mode}`, `${k}|${mode}`));
    key.appendChild(g);
  }
  $("temperature").oninput = (e) => ($("temperatureVal").textContent = e.target.value);
  $("tempo").oninput = (e) => ($("tempoVal").textContent = e.target.value);
  $("tempo").onchange = () => restartIfPlaying();
  $("pedal").onchange = () => restartIfPlaying();
  $("showHarmony").onchange = async () => {
    if (!piece) return;
    const wasPlaying = playing;
    stop();
    await renderScore();
    if (wasPlaying) togglePlay();
  };
  $("showHarmony").checked = localStorage.getItem("showHarmony") === "1";
  $("showHarmony").addEventListener("change", () => localStorage.setItem("showHarmony", $("showHarmony").checked ? "1" : "0"));
  $("humanize").onchange = () => restartIfPlaying();
  $("pianist").onchange = () => { setTempoDefault(); restartIfPlaying(); };
  $("aiExpr").oninput = (e) => ($("aiExprVal").textContent = (+e.target.value).toFixed(1));
  $("aiExpr").onchange = () => reperform(piece && piece.aiSeed);
  $("anotherBtn").onclick = () => reperform(Math.floor(Math.random() * 1e6), true);
  $("volume").oninput = (e) => piano && (piano.output.volume.value = +e.target.value);
  $("composeBtn").onclick = compose;
  initMelodies();
  $("playBtn").onclick = togglePlay;
  $("stopBtn").onclick = stop;
  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && e.target.tagName !== "INPUT" && !$("playBtn").disabled) {
      e.preventDefault();
      togglePlay();
    }
  });
}

async function initStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    $("composeBtn").disabled = !s.checkpoints.length;
    const fs = $("form");
    if (!fs.dataset.bars) {            // the first time only: this also runs when the piano has loaded
      (s.forms || []).forEach((f) => fs.add(new Option(f.name, f.id)));
      fs.dataset.bars = JSON.stringify(Object.fromEntries((s.forms || []).map((f) => [f.id, f.bars])));
      fs.onchange = formChanged;
      // defaults: a sonata in C major, 4/4, Allegro
      if ([...fs.options].some((o) => o.value === "sonata72")) fs.value = "sonata72";
      $("key").value = "0|major";
      $("time").value = "4/4";
      $("tempoMark").value = "5";
      formChanged();
    }
    $("status").textContent = s.checkpoints.length
      ? `ready · ${s.device.toUpperCase()}`
      : "no checkpoints found in checkpoints/";
  } catch (e) {
    $("status").textContent = "server not reachable";
  }
}

function initSheet() {
  osmd = new opensheetmusicdisplay.OpenSheetMusicDisplay("sheet", {
    autoResize: true,
    backend: "svg",
    drawTitle: true,
    drawSubtitle: true,
    drawComposer: false,
    drawPartNames: false,
    followCursor: false,       // never scroll the page to the cursor: the listener scrolls freely
    pageBackgroundColor: "#ffffff",
    cursorsOptions: [{ type: 0, color: "#7c3aed", alpha: 0.35, follow: false }],
  });
}

// Salamander Grand Piano: one sample every minor third, Tone.Sampler pitch-shifts between them
async function ensurePiano() {
  await Tone.start();             // browsers only allow audio after a click: resume every time
  if (piano) return piano;
  const urls = {};
  for (let o = 0; o <= 7; o++) {
    for (const n of ["A", "C", "Ds", "Fs"]) {
      if (o === 0 && n !== "A") continue;
      urls[n.replace("s", "#") + o] = `${n}${o}.mp3`;
    }
  }
  urls["C8"] = "C8.mp3";
  $("status").textContent = "loading piano…";
  const reverb = new Tone.Reverb({ decay: 2.6, preDelay: 0.02, wet: 0.2 });
  await reverb.generate();
  const eq = new Tone.EQ3({ low: 1, mid: 0, high: -2 });
  const comp = new Tone.Compressor({ threshold: -16, ratio: 2.5, attack: 0.01, release: 0.25 });
  const output = new Tone.Volume(+$("volume").value);
  const sampler = await new Promise((resolve) => {
    const s = new Tone.Sampler({ urls, baseUrl: "piano/", release: 1.1, onload: () => resolve(s) });
  });
  sampler.chain(eq, reverb, comp, output, Tone.Destination);
  piano = { sampler, output };
  $("status").textContent = $("status").textContent.replace("loading piano…", "ready");
  initStatus();
  return piano;
}

// the length: a form's own, free form 32 bars
const FREE_BARS = 32;
const selBars = () => JSON.parse($("form").dataset.bars || "{}")[$("form").value] || FREE_BARS;

function formChanged() {}

// ---------------------------------------------------------------- the Melody tab
// the melody model on its own (8 bars), then block chords from the harmony planner
let tuneStem = null;       // the melody (without chords) that Harmonize works on

function initMelodies() {
  document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
    $("compose").classList.toggle("hidden", t.dataset.tab !== "compose");
    $("melodies").classList.toggle("hidden", t.dataset.tab !== "melodies");
    $("themePanel").classList.toggle("hidden", t.dataset.tab !== "themes");
  }));
  for (const [sel, time] of [["tKey", "tTime"]]) {
    const key = $(sel);
    key.add(new Option("Model's choice", ""));
    for (const mode of ["major", "minor"]) {
      const g = document.createElement("optgroup");
      g.label = mode === "major" ? "Major" : "Minor";
      for (const [name, k] of KEY_MENU[mode]) g.appendChild(new Option(`${name} ${mode}`, `${k}|${mode}`));
      key.appendChild(g);
    }
    key.value = "0|major";
    $(time).value = "4/4";
  }
  $("tTemperature").oninput = (e) => ($("tTemperatureVal").textContent = (+e.target.value).toFixed(2));
  $("themeBtn").onclick = () => writeTheme(false);
  $("textureBtn").onclick = () => writeTheme(true);
  const key = $("mKey");
  key.add(new Option("Model's choice", ""));
  for (const mode of ["major", "minor"]) {
    const g = document.createElement("optgroup");
    g.label = mode === "major" ? "Major" : "Minor";
    for (const [name, k] of KEY_MENU[mode]) g.appendChild(new Option(`${name} ${mode}`, `${k}|${mode}`));
    key.appendChild(g);
  }
  key.value = "0|major";
  $("mTime").value = "4/4";
  $("mTemperature").oninput = (e) => ($("mTemperatureVal").textContent = (+e.target.value).toFixed(2));
  $("mClose").oninput = (e) => ($("mCloseVal").textContent = (+e.target.value).toFixed(1));
  $("tuneBtn").onclick = () => tune(false);
  $("harmBtn").onclick = () => tune(true);
}

async function tune(harmonize) {
  stop();
  const [k, mode] = $("mKey").value ? $("mKey").value.split("|") : ["", ""];
  const body = harmonize
    ? { stem: tuneStem, harmony: "planner", seed: Math.floor(Math.random() * 1e6) }
    : { key: k, mode, time: $("mTime").value, tempo: $("mTempo").value,
        temperature: +$("mTemperature").value, close: +$("mClose").value };
  $("tuneBtn").disabled = $("harmBtn").disabled = true;
  $("tuneMsg").textContent = harmonize ? "harmonizing…" : "writing a melody…";
  ensurePiano();
  try {
    const res = await ask("tune", body);
    if (res.error) throw new Error(res.error);
    if (!harmonize) tuneStem = res.stem;
    $("showHarmony").checked = harmonize;            // the chords' Roman numerals under the bass
    await show(res);
    showFit(res.fit, harmonize);
    $("tuneMsg").textContent = harmonize ? "Harmonize again for other chords" : "";
  } catch (e) {
    $("tuneMsg").textContent = e.message;
  }
  $("tuneBtn").disabled = false;
  $("harmBtn").disabled = !tuneStem;
}

// the Theme tab: the theme model alone, over a planned harmony (or the last one again)
let themeStem = null;
async function writeTheme(again) {
  stop();
  const [k, mode] = $("tKey").value ? $("tKey").value.split("|") : ["", ""];
  const body = again ? { stem: themeStem }
    : { key: k, mode, time: $("tTime").value, tempo: $("tTempo").value };
  body.temperature = +$("tTemperature").value;
  $("themeBtn").disabled = $("textureBtn").disabled = true;
  $("themeMsg").textContent = again ? "rewriting over the same harmony…" : "planning the harmony, writing a theme…";
  ensurePiano();
  try {
    const res = await ask("theme", body);
    if (res.error) throw new Error(res.error);
    themeStem = res.stem;
    $("showHarmony").checked = true;
    await show(res);
    const el = $("planTable");
    el.classList.remove("hidden");
    el.innerHTML = `<table><tr><th></th>${res.plan.map((r) => `<th>Bar ${r.bar}</th>`).join("")}</tr>
      <tr><td>Harmony</td>${res.plan.map((r) => `<td class="chosen">${r.chosen || "–"}</td>`).join("")}</tr></table>`;
    $("themeMsg").textContent = "New texture: the same harmony, written again";
  } catch (e) {
    $("themeMsg").textContent = e.message;
  }
  $("themeBtn").disabled = false;
  $("textureBtn").disabled = !themeStem;
}

// per bar: the chords the melody alone fits best (score: how much better than an
// average chord), and the one the planner chose
function showFit(rows, harmonized) {
  const el = $("fitTable");
  el.classList.remove("hidden");
  const cells = (f) => rows.map((r) => f(r)).join("");
  el.innerHTML = `<table>
    <tr><th></th>${cells((r) => `<th>Bar ${r.bar}</th>`)}</tr>
    ${harmonized ? `<tr><td>Chord chosen</td>${cells((r) => `<td class="chosen">${r.chosen || "–"}</td>`)}</tr>` : ""}
    <tr title="The chords the melody notes of the bar fit best by themselves (corpus statistics), with how much better than an average chord"><td>Melody fits best</td>${cells((r) => `<td>${r.best.map(([n, s]) => `${n} <small>${s > 0 ? "+" : ""}${s}</small>`).join("<br>")}</td>`)}</tr>
  </table>`;
}

// ---------------------------------------------------------------- API
// How the page asks for a piece. The local app: its JSON API. A Hugging Face ZeroGPU
// Space (there /api/mode answers): Gradio's browser library, because the graphics card
// is only lent to requests that come through Gradio.
let gradio = null;
const modeReady = fetch("/api/mode").then((r) => (r.ok ? r.json() : {})).catch(() => ({})).then(async (m) => {
  if (!m.gradio) return;
  const { Client } = await import("./vendor/gradio-client.js");
  gradio = await Client.connect(location.origin + m.gradio, { events: ["data", "status"] });
});

async function viaGradio(kind, body, onProgress) {
  const sub = gradio.submit("/compose", { kind, params: JSON.stringify(body) });
  for await (const msg of sub) {
    if (msg.type === "status") {
      if (msg.stage === "error") throw new Error(msg.message || "the request failed");
      if (msg.stage === "pending" && onProgress) onProgress({ state: "queued", ahead: msg.position || 0 });
    } else if (msg.type === "data") {
      const j = JSON.parse(msg.data[0]);
      if (j.state === "error") throw new Error(j.error);
      if (j.state === "done") return j.result;
      if (onProgress) onProgress(j);
    }
  }
  throw new Error("no result");
}

// tune / theme: one answer
async function ask(kind, body) {
  await modeReady;
  if (gradio) return viaGradio(kind, body);
  return (await fetch("/api/" + kind, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  })).json();
}

function showProgress(j) {
  const frac = j.bars ? j.bar / j.bars : 0;
  const label = { queued: j.ahead ? `waiting in line (${j.ahead} ahead of you)…` : "starting…", loading: "loading model…", generating: `composing bar ${j.bar} of ${j.bars}`,
                  rendering: "engraving…" }[j.state] || j.state;
  setBusy(true, label, frac);
}

async function compose() {
  stop();
  const body = {
    checkpoint: "composer.safetensors",
    bars: selBars(),
    key: selKey(),
    mode: selMode(),
    ending: true,                      // the cadence and harmony models are always used
    harmony: true,
    form: $("form").value,
    themes: $("themes").value,
    time: $("time").value,
    tempo: $("tempoMark").value,
    temperature: +$("temperature").value,
  };
  if ($("useMelody").checked && $("melody").value.trim()) {
    if (!melodyInfo) return alert("The melody has a problem: " + ($("melodyMsg").textContent || "check it"));
    body.melody = $("melody").value.trim();
  }
  setBusy(true, "starting…", 0);
  ensurePiano();                       // load samples while the model writes
  await modeReady;
  if (gradio) {
    try {
      await show(await viaGradio("generate", body, showProgress));
    } catch (e) {
      alert(e.message);
    }
    return setBusy(false);
  }
  const { job, error } = await (await fetch("/api/generate", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  })).json();
  if (error) return setBusy(false), alert(error);
  while (true) {
    await new Promise((r) => setTimeout(r, 400));
    const j = await (await fetch(`/api/job?id=${job}`)).json();
    if (j.state === "error") { setBusy(false); alert(j.error); return; }
    showProgress(j);
    if (j.state === "done") { await show(j.result); break; }
  }
  setBusy(false);
}

async function load(stem) {
  stop();
  const res = await (await fetch(`/api/load?stem=${encodeURIComponent(stem)}`)).json();
  if (res.error) { $("status").textContent = res.error; return; }
  await show(res);
}

function setBusy(busy, text = "", frac = 0) {
  $("progress").classList.toggle("hidden", !busy);
  $("progressText").textContent = text;
  $("progressBar").style.width = `${Math.round(frac * 100)}%`;
  $("composeBtn").disabled = busy;
}

// ---------------------------------------------------------------- display
// the score, with the harmonic skeleton (Roman numerals) if "Harmony" is ticked
async function renderScore() {
  const xml = $("showHarmony").checked && piece.musicxml_harmony ? piece.musicxml_harmony : piece.musicxml;
  await osmd.load(xml);
  osmd.render();
  collectCursorTicks();
}

async function show(res) {
  piece = res;
  const perf = res.performance;
  const [n, d] = res.info.time || [4, 4];
  $("pianist").querySelector('option[value="ai"]').disabled = !res.ai;
  if (!res.ai) $("pianist").value = "rules";
  $("aiExpr").value = 1;                    // the server's performance is at expression 1
  $("aiExprVal").textContent = "1.0";
  setTempoDefault();
  showPianist();

  document.querySelector(".placeholder")?.remove();
  await renderScore();
  window.scrollTo({ top: 0 });

  const i = res.info;
  const parts = [
    keyName(i.key, i.mode),
    `${n}/${d}`,
    i.tempo ? TEMPO_NAMES[i.tempo] : "",
    i.form || "",
    `${i.bars} bars`,
    `${i.notes} notes`,
    `${i.tokens} tokens`,
  ];
  if (i.seed !== undefined && !i.checkpoint) parts.push(`seed ${i.seed}`, i.model || "");
  if (i.seed !== undefined && i.checkpoint) parts.push(`seed ${i.seed}`, `${i.seconds}s on ${i.checkpoint} (step ${i.step})`
    + (i.harmony_model ? ` + harmony model (${i.planner})` : "") + (i.cadence_model ? " + cadence model" : ""));
  if (i.source) parts.push(`source: ${i.source}`);
  $("info").textContent = "";
  $("downloads").innerHTML = Object.entries(res.files)
    .map(([ext, url]) => `<a href="${url}" download>${{ mid: "Score MIDI", musicxml: "MusicXML", txt: "Tokens" }[ext] || ext}</a>`)
    .join("")
    + (res.ai ? `<a href="#" id="perfMidi" title="What the AI pianist plays (style, Expression and Tempo as set now), with velocities and sustain pedal: open it in Pianoteq or any piano plugin">AI performance MIDI</a>` : "")
    + `<span class="infotip" id="infoTip">Info</span>`;
  $("infoTip").title = parts.filter(Boolean).join("\n");      // the piece's facts, on mouse over
  if (res.ai) $("perfMidi").addEventListener("click", (e) => { e.preventDefault(); downloadPerformance(); });
  drawPhraseMap(perf.bars, i.roles, i.models);
  $("playBtn").disabled = false;
  $("stopBtn").disabled = false;
  updatePosition(0);
  if (new URLSearchParams(location.search).has("debug")) {   // for headless checks
    const pre = document.createElement("pre");
    pre.id = "debug";
    pre.textContent = JSON.stringify({ cursorTicks, bars: perf.bars.map((b) => [b.start, b.length]), end: perf.end });
    document.body.appendChild(pre);
  }
}

const useAI = () => piece && piece.ai && $("pianist").value === "ai";

// the AI pianist suggests a tempo; the rules pianist uses a default per metre
function setTempoDefault() {
  if (!piece) return;
  const [n, d] = piece.info.time || [4, 4];
  const q = useAI() ? Math.round(piece.ai.qpm / 2) * 2 : defaultTempo(n, d, piece.info.tempo);
  $("tempo").value = Math.max(40, Math.min(180, q));
  $("tempoVal").textContent = $("tempo").value;
  $("humanizeLabel").style.display = useAI() ? "none" : "";
  $("aiExprLabel").style.display = useAI() ? "" : "none";
  $("anotherBtn").style.display = useAI() ? "" : "none";
}

// ask the server for a new AI performance: another pianist (new seed) and/or another
// expression amount; keeps playing from where it was
async function reperform(seed, newPianist = false) {
  if (!piece || !piece.ai || !piece.stem) return;
  const expr = $("aiExpr").value;
  const url = `/api/perform?stem=${encodeURIComponent(piece.stem)}&expr=${expr}` + (seed !== undefined && seed !== null ? `&seed=${seed}` : "");
  const res = await (await fetch(url)).json();
  if (res.error) return;
  piece.ai = res;
  piece.aiSeed = seed;
  if (newPianist) setTempoDefault();
  showPianist();
  restartIfPlaying();
}

function showPianist() {
  const el = $("anotherBtn");
  if (piece && piece.ai) el.title = `Now: ${piece.ai.style_name} (style), ${piece.ai.qpm} ♩/m. Click for another pianist`;
}

const TEMPO_NAMES = ["", "Largo", "Adagio", "Andante", "Moderato", "Allegro", "Presto"];
const TEMPO_QPM = [0, 50, 66, 84, 100, 126, 160];     // quarter notes per minute per tempo class

function defaultTempo(n, d, tempo) {
  if (tempo) {                               // the piece's tempo marking
    let q = TEMPO_QPM[tempo];
    if (d === 8 && n % 3 === 0) q *= 1.1;    // compound metre: the dotted quarter is the beat
    if (d === 2) q *= 1.3;                   // alla breve
    return Math.round(q / 2) * 2;
  }
  if (d === 8 && n % 3 === 0) return 120;   // compound metre: dotted quarter ≈ 80
  if (d === 8) return 84;
  if (d === 2) return 132;
  if (n === 3) return 108;
  return 96;
}

const ROLE_NAMES = { melody: "your melody", tune: "melody model (+ composer's accompaniment)", theme: "theme model",
  composer: "composer", cadence: "cadence model" };

function drawPhraseMap(bars, roles, models) {
  const map = $("phrasemap");
  map.innerHTML = "";
  const first = bars.findIndex((b) => b.label !== 0);     // groups of 8 bars, counted after a pickup
  let group = null;
  bars.forEach((b, i) => {
    const s = document.createElement("span");
    s.style.setProperty("--l", b.label);
    if (b.label === 0) s.classList.add("p0");
    if (!group || (i >= first && (i - first) % 8 === 0 && i > first)) {
      group = document.createElement("div");
      map.appendChild(group);
    }
    const r = roles && roles[i];
    if (r) {
      s.classList.add(`by-${r.by}`);
      if (r.ret) s.classList.add("ret");
    }
    const lines = [`Bar ${i + 1} · phrase bar ${b.label || "pickup"}`];
    if (r) {
      const v = models && models[r.by === "melody" ? "" : r.by];
      lines.push(`Written by: ${ROLE_NAMES[r.by] || r.by}` + (v ? ` (${v})` : ""));
      if (r.ret) lines.push("Right hand: the returning theme");
      if (models && models.harmony) lines.push(`Harmony: ${models.harmony}`);
    }
    s.title = lines.join("\n");
    s.onclick = () => playFrom(b.start);
    group.appendChild(s);
  });
  const used = new Set((roles || []).map((r) => r.by));
  const legend = $("rolelegend");
  legend.innerHTML = roles
    ? Object.keys(ROLE_NAMES).filter((k) => used.has(k))
        .map((k) => `<span><i class="by-${k}"></i>${ROLE_NAMES[k]}</span>`).join("")
      + (roles.some((r) => r.ret) ? `<span><i class="ret-key"></i>theme returns</span>` : "")
    : "";
}

// a pickup bar: the score draws it short (from its first note), the ticks keep it full
// length -- the score's time is that much behind the ticks
function pickupLead() {
  const perf = piece.performance, bars = perf.bars;
  if (bars.length < 2 || bars[0].label !== 0) return 0;
  const t = perf.notes.filter((n) => n.t < bars[1].start).map((n) => n.t);
  return t.length ? Math.min(...t) : 0;
}

function collectCursorTicks() {
  cursorTicks = [];
  const lead = pickupLead();
  const c = osmd.cursor;
  c.show();
  c.reset();
  while (!c.Iterator.EndReached) {
    cursorTicks.push(lead + Math.round(c.Iterator.currentTimeStamp.RealValue * 4 * piece.performance.tpq));
    c.next();
  }
  c.reset();
}

// ---------------------------------------------------------------- timing
// tick -> seconds, with two bits of rubato: a breath at the end of every 8-bar
// phrase (last beat of a Bar_8 bar) and a ritardando into the final cadence.
function buildTimeline() {
  if (useAI()) return buildTimelineAI();
  const perf = piece.performance;
  const human = $("humanize").checked;
  const end = perf.end + perf.tpq * 8;
  const secPerTick = 60 / (+$("tempo").value * perf.tpq);
  const secs = new Float64Array(end + 2);
  const bars = perf.bars;
  // ritardando from the End_2 bar (the cadence approach) when the piece has the
  // countdown, otherwise over the last two bars
  const e2 = bars.find((b) => b.end === 2);
  const lastBars = e2 ? e2.start : bars.length >= 2 ? bars[bars.length - 2].start : 0;
  const shape = markTiming(perf);
  let bi = 0;
  for (let t = 0; t <= end; t++) {
    while (bi + 1 < bars.length && bars[bi + 1].start <= t) bi++;
    const b = bars[bi];
    let f = shape(t, b);
    if (human) {
      const beat = b.length / b.time[0] * (b.time[1] === 8 && b.time[0] % 3 === 0 ? 3 : 1);
      if (b.label === 8 && t - b.start >= b.length - beat) f *= 1.12;
      if (t >= lastBars && perf.end > lastBars) f *= 1 + 0.45 * Math.min(1, (t - lastBars) / (perf.end - lastBars));
    }
    secs[t + 1] = secs[t] + secPerTick * f;
  }
  timeline = { secs, end };
}

// the written timing for the rules pianist: rit. slows down (to 1.4x) and accel. speeds
// up (to 0.8x) over up to two bars or until a tempo; a fermata holds its notes about
// twice as long; a new tempo marking changes the speed relative to the first one
function markTiming(perf) {
  const marks = perf.marks || [];
  const barLen = perf.bars.length ? perf.bars[0].length : 4 * perf.tpq;
  const ramps = [], holds = [];
  marks.forEach(([t, k], i) => {
    if (k === "Rit" || k === "Accel") {
      const next = marks.slice(i + 1).find(([u, j]) => u > t && (j === "ATempo" || j === "Rit" || j === "Accel"));
      const end = Math.min(next ? next[0] : Infinity, t + 2 * barLen);
      ramps.push([t, end, k === "Rit" ? 0.4 : -0.2]);
    } else if (k === "Fermata") {
      const durs = perf.notes.filter((n) => n.t === t).map((n) => n.d);
      holds.push([t, t + (durs.length ? Math.max(...durs) : perf.tpq)]);
    }
  });
  const first = perf.tempo || 0;
  return (t, b) => {
    let f = 1;
    for (const [a, e, amt] of ramps) if (t >= a && t < e) f *= 1 + amt * (t - a) / Math.max(1, e - a);
    for (const [a, e] of holds) if (t >= a && t < e) f *= 2.2;
    if (first && b.tempo && b.tempo !== first) f *= TEMPO_QPM[first] / TEMPO_QPM[b.tempo];
    return f;
  };
}

// AI pianist: ticks -> seconds through its onset times, scaled to the tempo slider
function buildTimelineAI() {
  const perf = piece.performance, ai = piece.ai;
  const scale = ai.qpm / +$("tempo").value;
  const end = perf.end + perf.tpq * 8;
  const secs = new Float64Array(end + 2);
  const knots = ai.onsets.length ? ai.onsets : [[0, 0.3]];
  const rate = 60 / (ai.qpm * perf.tpq);             // seconds per tick outside the knots
  let k = 0;
  for (let t = 0; t <= end + 1; t++) {
    while (k + 1 < knots.length && knots[k + 1][0] <= t) k++;
    const [ta, sa] = knots[k];
    let s;
    if (t < knots[0][0]) s = knots[0][1] - (knots[0][0] - t) * rate;
    else if (k + 1 < knots.length) {
      const [tb, sb] = knots[k + 1];
      s = sa + (sb - sa) * (t - ta) / (tb - ta);
    } else s = sa + (t - ta) * rate;
    secs[t] = Math.max(0, s) * scale;
  }
  timeline = { secs, end, scale };
}

// AI pianist: when does a note stop sounding? at key release, or -- if the pedal is
// down then -- when the pedal next comes up
function aiRelease(off, pedal) {
  if (!$("pedal").checked || !pedal.length) return off;
  let lo = 0, hi = pedal.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (pedal[m][0] <= off) lo = m + 1; else hi = m; }
  if (lo === 0 || pedal[lo - 1][1] === 0) return off;
  for (let j = lo; j < pedal.length; j++) if (pedal[j][1] === 0) return Math.min(pedal[j][0], off + 8);
  return off + 4;
}

const sec = (t) => timeline.secs[Math.max(0, Math.min(t, timeline.end))];

function tickAt(s) {
  const a = timeline.secs;
  let lo = 0, hi = timeline.end;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (a[m] <= s) lo = m; else hi = m - 1; }
  return lo;
}

// when does the sound of a note stop? with pedal: at the next pedal change after
// the key is released (the pedal is lifted on each new harmony)
function releaseTick(n, changes) {
  const end = n.t + n.d;
  if (!$("pedal").checked) return end;
  let lo = 0, hi = changes.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (changes[m] < end) lo = m + 1; else hi = m; }
  const c = lo < changes.length ? changes[lo] : end + piece.performance.tpq * 4;
  return Math.max(end, Math.min(c, end + piece.performance.tpq * 8));
}

// ---------------------------------------------------------------- playback
async function togglePlay() {
  if (!piece) return;
  await ensurePiano();
  if (playing) {
    Tone.Transport.pause();
    playing = false; paused = true;
  } else if (paused) {
    Tone.Transport.start();
    playing = true; paused = false;
  } else {
    playFrom(pickupLead());
    return;
  }
  setPlayIcon();
}

async function playFrom(tick) {
  if (!piece) return;
  await ensurePiano();
  stop(false);
  buildTimeline();
  const perf = piece.performance;
  const human = $("humanize").checked;
  const t0 = sec(tick);
  startTick = tick;

  if (useAI()) {
    const ai = piece.ai, sc = timeline.scale;
    for (const n of ai.notes) {
      if (n.t < tick) continue;
      const when = Math.max(0, n.on * sc - t0) + 0.15;
      const dur = Math.max(0.05, (aiRelease(n.off, ai.pedal) - n.on) * sc);
      const note = Tone.Frequency(n.p, "midi").toNote();
      Tone.Transport.schedule((time) => {
        piano.sampler.triggerAttackRelease(note, dur, time, Math.pow(n.v / 127, 1.35));
      }, when);
    }
  }
  for (const n of useAI() ? [] : perf.notes) {
    if (n.t < tick) continue;
    const when = Math.max(0, sec(n.t) - t0 + (human ? n.j : 0)) + 0.15;
    const dur = Math.max(0.05, sec(releaseTick(n, perf.pedal_changes)) - sec(n.t));
    const vel = human ? n.v : (n.h === "R" ? 72 : 60);
    const note = Tone.Frequency(n.p, "midi").toNote();
    Tone.Transport.schedule((time) => {
      piano.sampler.triggerAttackRelease(note, dur, time, Math.pow(vel / 127, 1.35));
    }, when);
  }

  // the score cursor: put it at the start tick; tickLoop moves it on from there,
  // following the audio clock (one Tone.Draw callback per step would drift:
  // Tone.Draw silently drops callbacks that run late, and each drop leaves the
  // cursor one step behind for the rest of the piece)
  const c = osmd.cursor;
  c.reset();
  cursorIndex = 0;
  while (cursorIndex + 1 < cursorTicks.length && cursorTicks[cursorIndex + 1] <= tick) { c.next(); cursorIndex++; }
  endAt = (useAI() ? piece.ai.end_sec * timeline.scale : sec(perf.end)) - t0 + 2.5;            // tickLoop stops playback here

  osmd.FollowCursor = true;
  Tone.Transport.seconds = 0;
  playStartAudio = 0;
  Tone.Transport.start("+0.05");
  playing = true; paused = false;
  setPlayIcon();
  requestAnimationFrame(tickLoop);
}

function stop(resetCursor = true) {
  Tone.Transport.stop();
  Tone.Transport.cancel();
  if (piano) piano.sampler.releaseAll();
  playing = false; paused = false;
  setPlayIcon();
  if (osmd) osmd.FollowCursor = false;
  if (resetCursor && osmd && osmd.cursor) { try { osmd.cursor.reset(); } catch (e) {} }
  updatePosition(0);
}

function restartIfPlaying() {
  if (!playing || !timeline) return;
  const t = currentTick();
  playFrom(t);
}

function currentTick() {
  if (!timeline) return 0;
  const s = Tone.Transport.seconds - 0.15 + sec(startTick);
  return tickAt(Math.max(0, s));
}

function tickLoop() {
  if (!playing && !paused) return;
  if (playing) {
    if (Tone.Transport.seconds >= endAt) { stop(); return; }
    const t = currentTick();
    updatePosition(t);
    while (cursorIndex + 1 < cursorTicks.length && cursorTicks[cursorIndex + 1] <= t) {
      osmd.cursor.next();
      cursorIndex++;
    }
  }
  requestAnimationFrame(tickLoop);
}

function updatePosition(tick) {
  if (!piece) return;
  const bars = piece.performance.bars;
  let i = 0;
  while (i + 1 < bars.length && bars[i + 1].start <= tick) i++;
  const b = bars[i];
  $("position").textContent = `bar ${i + 1} / ${bars.length} · phrase bar ${b.label || "pickup"}`;
  const spans = $("phrasemap").querySelectorAll("span");
  for (let j = 0; j < spans.length; j++) spans[j].classList.toggle("now", j === i && (playing || paused));
}

function setPlayIcon() {
  $("playBtn").innerHTML = playing ? "&#10074;&#10074;" : "&#9654;";
}

// ---------------------------------------------------------------- performance MIDI
// The AI pianist's performance as a standard MIDI file: the same notes, velocities
// and timing the player uses (scaled to the Tempo slider), key releases as note
// lengths and the sustain pedal as CC64, so a piano like Pianoteq does the rest.
// Time is written in seconds: 120 quarters/min, 480 ticks per quarter = 960 ticks/s.
function performanceMidi() {
  const ai = piece.ai, sc = ai.qpm / +$("tempo").value, TPS = 960;
  const ev = [];                                   // [tick, order, bytes]
  const tk = (s) => Math.max(0, Math.round(s * sc * TPS));
  for (const n of ai.notes) {
    const on = tk(n.on), off = Math.max(on + 1, tk(n.off));
    ev.push([on, 2, [0x90, n.p, Math.max(1, Math.min(127, n.v))]]);
    ev.push([off, 0, [0x80, n.p, 64]]);
  }
  if ($("pedal").checked) for (const [t, v] of ai.pedal) ev.push([tk(t), v ? 1 : 0, [0xb0, 64, v ? 127 : 0]]);
  ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);  // at one moment: releases, pedal, then new notes

  const vlq = (x) => { const b = [x & 0x7f]; while ((x >>= 7)) b.unshift((x & 0x7f) | 0x80); return b; };
  const str = (t) => Array.from(new TextEncoder().encode(t));
  const name = str(`KjeldComposer: ${piece.title} (AI pianist: ${ai.style_name})`);
  const trk = [0, 0xff, 0x03, ...vlq(name.length), ...name,
               0, 0xff, 0x51, 0x03, 0x07, 0xa1, 0x20,     // tempo: 500,000 us per quarter
               0, 0xc0, 0x00];                            // acoustic grand piano
  let last = 0;
  for (const [t, , bytes] of ev) { trk.push(...vlq(t - last), ...bytes); last = t; }
  trk.push(...vlq(TPS), 0xff, 0x2f, 0x00);                 // a second of tail, end of track
  const be = (x, n) => Array.from({ length: n }, (_, i) => (x >> (8 * (n - 1 - i))) & 0xff);
  return new Uint8Array([...str("MThd"), ...be(6, 4), ...be(0, 2), ...be(1, 2), ...be(480, 2),
                         ...str("MTrk"), ...be(trk.length, 4), ...trk]);
}

function downloadPerformance() {
  if (!piece || !piece.ai) return;
  const url = URL.createObjectURL(new Blob([performanceMidi()], { type: "audio/midi" }));
  const a = Object.assign(document.createElement("a"), {
    href: url, download: `${piece.stem || "piece"}_ai_${$("tempo").value}qpm_expr${(+$("aiExpr").value).toFixed(1)}.mid` });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// ---------------------------------------------------------------- melody editor
// The opening melody lives in the text box (melody.py's format); clicking the
// keyboard and the buttons just edits that text. The server checks it and
// returns it as sheet music for the preview.
let melodyOsmd = null, melodyInfo = null, melodyTimer = null, melodyLen = 4, melodyDot = false, melodyTrip = false;
const NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];


function lenSuffix() { return `/${melodyLen}${melodyDot ? "." : ""}${melodyTrip ? "t" : ""}`; }

function addMelodyWord(w) {
  const ta = $("melody");
  ta.value = (ta.value.trimEnd() + " " + w).trimStart();
  melodyChanged();
}

function noteName(midi) {
  const k = selKey() !== "" ? +selKey() : (melodyInfo ? melodyInfo.key : 0);
  return (k < 0 ? NAMES_FLAT : NAMES_SHARP)[midi % 12] + (Math.floor(midi / 12) - 1);
}

function buildKeyboard() {
  const kb = $("keyboard");
  const lo = 48, hi = 84;                       // C3 .. C6
  const whites = [];
  for (let m = lo; m <= hi; m++) if (![1, 3, 6, 8, 10].includes(m % 12)) whites.push(m);
  const w = 100 / whites.length;
  whites.forEach((m) => {
    const el = document.createElement("div");
    el.className = "w"; el.dataset.midi = m;
    if (m % 12 === 0) el.textContent = `C${m / 12 - 1}`;
    kb.appendChild(el);
  });
  for (let m = lo; m <= hi; m++) {
    if (![1, 3, 6, 8, 10].includes(m % 12)) continue;
    const left = whites.indexOf(m - 1);
    const el = document.createElement("div");
    el.className = "b"; el.dataset.midi = m;
    el.style.left = `calc(${(left + 1) * w}% - ${w * 0.3}%)`;
    el.style.width = `${w * 0.6}%`;
    kb.appendChild(el);
  }
  kb.addEventListener("pointerdown", async (e) => {
    const m = e.target.dataset && e.target.dataset.midi;
    if (!m) return;
    e.target.classList.add("hit"); setTimeout(() => e.target.classList.remove("hit"), 150);
    addMelodyWord(noteName(+m) + lenSuffix());
    const p = await ensurePiano();
    p.sampler.triggerAttackRelease(Tone.Frequency(+m, "midi").toNote(), 0.5, undefined, 0.6);
  });
}

function melodyChanged() {
  clearTimeout(melodyTimer);
  melodyTimer = setTimeout(previewMelody, 350);
}

async function previewMelody() {
  const text = $("melody").value.trim();
  const msg = $("melodyMsg");
  if (!text) {
    melodyInfo = null; msg.textContent = ""; msg.classList.remove("bad"); $("melody").classList.remove("bad");
    $("melodySheet").classList.add("hidden");
    return;
  }
  const r = await (await fetch("/api/melody", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ melody: text, key: selKey(), mode: selMode(), time: $("time").value }) })).json();
  if (text !== $("melody").value.trim()) return;           // typed on meanwhile
  if (r.error) {
    melodyInfo = null;
    msg.textContent = r.error; msg.classList.add("bad"); $("melody").classList.add("bad");
    return;
  }
  melodyInfo = r.info;
  msg.classList.remove("bad"); $("melody").classList.remove("bad");
  const keyTxt = keyName(r.info.key, r.info.mode) || `key ${r.info.key}`;
  msg.textContent = `${keyTxt}${selKey() === "" ? " (guessed)" : ""} · ${r.info.time}`
    + ` · ${r.info.bars} bar${r.info.bars > 1 ? "s" : ""} · ${r.info.notes} notes`
    + (r.info.warnings.length ? ` · ⚠ ${r.info.warnings[0]}` : "");
  $("melodySheet").classList.remove("hidden");
  if (!melodyOsmd) {
    melodyOsmd = new opensheetmusicdisplay.OpenSheetMusicDisplay("melodySheet", {
      autoResize: true, backend: "svg", drawTitle: false, drawComposer: false, drawPartNames: false,
      pageBackgroundColor: "#ffffff" });
  }
  await melodyOsmd.load(r.musicxml);
  melodyOsmd.zoom = 0.7;
  melodyOsmd.render();
}

async function hearMelody() {
  if (!melodyInfo) return;
  const p = await ensurePiano();
  const spt = 60 / 96 / TPQ_FRONT;                          // seconds per tick at 96 quarters/min
  let t = Tone.now() + 0.1;
  for (const [pitch, ticks] of melodyInfo.events) {
    if (pitch !== null) p.sampler.triggerAttackRelease(Tone.Frequency(pitch, "midi").toNote(), ticks * spt * 0.95, t, 0.6);
    t += ticks * spt;
  }
}
const TPQ_FRONT = 24;

function initMelody() {
  buildKeyboard();
  $("useMelody").addEventListener("change", () => {
    $("melodyEditor").classList.toggle("hidden", !$("useMelody").checked);
    if ($("useMelody").checked) previewMelody();
  });
  $("lengths").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.id === "dotBtn") { melodyDot = !melodyDot; b.classList.toggle("on", melodyDot); return; }
    if (b.id === "tripBtn") { melodyTrip = !melodyTrip; b.classList.toggle("on", melodyTrip); return; }
    melodyLen = +b.dataset.len;
    $("lengths").querySelectorAll("button[data-len]").forEach((x) => x.classList.toggle("on", x === b));
  });
  $("restBtn").addEventListener("click", () => addMelodyWord("r" + lenSuffix()));
  $("barBtn").addEventListener("click", () => addMelodyWord("|"));
  $("undoBtn").addEventListener("click", () => {
    const words = $("melody").value.trim().split(/\s+/);
    words.pop();
    $("melody").value = words.join(" ");
    melodyChanged();
  });
  $("clearBtn").addEventListener("click", () => { $("melody").value = ""; melodyChanged(); });
  $("hearBtn").addEventListener("click", hearMelody);
  $("melody").addEventListener("input", melodyChanged);
  $("key").addEventListener("change", () => $("useMelody").checked && melodyChanged());
  $("time").addEventListener("change", () => $("useMelody").checked && melodyChanged());
}

// ---------------------------------------------------------------- go
function autoTest() {             // ?autoplay (headless check): play fast, log where it stops
  $("tempo").value = 180;
  const log = [];
  const next = osmd.cursor.next.bind(osmd.cursor);
  let steps = 0;
  osmd.cursor.next = () => { steps++; next(); };
  const origStop = stop;
  window.stop = stop = (r) => { log.push({ at: Tone.now().toFixed(2), steps, total: cursorTicks.length, tick: currentTick() }); origStop(r); };
  setInterval(() => { const pre = $("debug") || document.body.appendChild(Object.assign(document.createElement("pre"), { id: "debug" })); pre.textContent = JSON.stringify(log); }, 500);
  playFrom(0);
}

initControls();
initSheet();
initMelody();
initStatus().then(() => {
  // ?load or ?compose loads a piece right away (handy for links and screenshots)
  const q = new URLSearchParams(location.search);
  const after = () => { if (q.has("autoplay")) autoTest(); };
  if (q.has("load")) load(q.get("load")).then(after);
  else if (q.has("compose")) compose();
});
