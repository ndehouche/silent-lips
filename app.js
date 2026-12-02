import { FaceLandmarker, FilesetResolver, DrawingUtils } from
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs';
import * as core from './core.js';

const WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const STORE_KEY = 'silent-lips.v1';
const CONTROLS = ['idle', 'head', 'idle', 'head'];
const CONTROL_TEXT = {
  idle: ['Stay still', 'Keep your face and mouth relaxed for about two seconds.'],
  head: ['Move your head', 'Turn, nod, or look around normally for about two seconds. Keep your mouth relaxed.'],
};
const NATO = ['alpha', 'bravo', 'charlie', 'delta', 'echo', 'foxtrot', 'golf', 'hotel', 'india', 'juliet',
  'kilo', 'lima', 'mike', 'november', 'oscar', 'papa', 'quebec', 'romeo', 'sierra', 'tango', 'uniform',
  'victor', 'whiskey', 'xray', 'yankee', 'zulu'];
const NATO_VOCAB = [...NATO.map(w => `${w} = ${w[0]}`), 'space = {space}', 'delete = {bksp}'].join('\n');
const SMALL_VOCAB = ['go ahead', 'stand by', 'say again', 'all clear', 'copy that', 'on my way'].join('\n');
const MAX_TAKE = 6;

const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const uid = () => (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
const round = x => Math.round(x * 1e4) / 1e4;

// ---------- storage ----------
function load() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY));
    if (saved && Array.isArray(saved.takes)) return saved;
  } catch { /* fall through */ }
  return { vocabText: NATO_VOCAB, pairGoal: 3, takes: [], evals: [] };
}
let data = load();
function save() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(data));
    $('#storageNote').textContent = `${data.takes.length} takes saved in this browser.`;
  } catch {
    $('#storageNote').textContent = 'Browser storage is full or unavailable. Export your takes to keep them.';
  }
}

function vocab() {
  const seen = new Set();
  return data.vocabText.split('\n').map(line => line.trim()).filter(Boolean).map(line => {
    const at = line.indexOf('=');
    const word = (at >= 0 ? line.slice(0, at) : line).trim().toLowerCase();
    const output = at >= 0 ? line.slice(at + 1).trim() : `${word} `;
    return { word, output };
  }).filter(v => v.word && !seen.has(v.word) && seen.add(v.word));
}

// ---------- takes and prompts ----------
const findTake = (kind, word, pair) => data.takes.find(t => t.kind === kind && t.word === word && t.pair === pair);
const findControl = index => data.takes.find(t => t.kind === 'control' && t.controlIndex === index);

let selected = null;      // { word, pair, kind } or { controlIndex }
let evalRound = null;     // { id, trials, results }

function nextPrompt() {
  if (evalRound) {
    const i = evalRound.results.length;
    const trial = evalRound.trials[i];
    return trial ? { kind: 'eval', trialIndex: i, ...trial } : null;
  }
  if (selected) {
    if (selected.controlIndex != null) return { kind: 'control', controlIndex: selected.controlIndex, control: CONTROLS[selected.controlIndex] };
    return { ...selected };
  }
  const missingControl = CONTROLS.findIndex((_, i) => !findControl(i));
  if (missingControl >= 0) return { kind: 'control', controlIndex: missingControl, control: CONTROLS[missingControl] };
  for (const { word } of vocab()) {
    for (let pair = 1; pair <= data.pairGoal; pair++) {
      if (!findTake('spoken', word, pair)) return { kind: 'spoken', word, pair };
      if (!findTake('silent', word, pair)) return { kind: 'silent', word, pair };
    }
  }
  return null;
}

// ---------- camera and landmarks ----------
const video = $('#video');
const overlay = $('#overlay');
const octx = overlay.getContext('2d');
let landmarker = null;
let drawer = null;
let faceVisible = false;
let lastFaceTime = 0;
let fps = 0;
let lastVideoTime = -1;
const live = [];          // { t, f } for the last few seconds

async function start() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' }, audio: false });
    video.srcObject = stream;
    await video.play();
  } catch (e) {
    setStatus(`Camera unavailable: ${e.message}. Serve this folder over http://localhost and allow camera access.`);
    return;
  }
  setStatus('Loading face model…');
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  const options = delegate => ({
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: true,
  });
  try { landmarker = await FaceLandmarker.createFromOptions(fileset, options('GPU')); }
  catch { landmarker = await FaceLandmarker.createFromOptions(fileset, options('CPU')); }
  drawer = new DrawingUtils(octx);
  requestAnimationFrame(loop);
}

function loop() {
  requestAnimationFrame(loop);
  if (video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  const nowMs = performance.now();
  const result = landmarker.detectForVideo(video, nowMs);
  const t = nowMs / 1000;
  if (overlay.width !== video.videoWidth) { overlay.width = video.videoWidth; overlay.height = video.videoHeight; }
  octx.clearRect(0, 0, overlay.width, overlay.height);
  const landmarks = result.faceLandmarks?.[0];
  const blend = result.faceBlendshapes?.[0]?.categories;
  if (landmarks && blend) {
    if (lastFaceTime) fps = fps * 0.9 + (1 / Math.max(1e-3, t - lastFaceTime)) * 0.1;
    faceVisible = true;
    lastFaceTime = t;
    drawer.drawConnectors(landmarks, FaceLandmarker.FACE_LANDMARKS_LIPS, { color: rec ? '#ff5a4f' : '#7fd3ff', lineWidth: 2 });
    onFrame(core.frameFeatures(landmarks, blend, video.videoWidth / video.videoHeight), t);
  } else {
    faceVisible = false;
    onNoFace(t);
  }
  drawPlot();
  setStatus(faceVisible ? `Face tracked · ${fps.toFixed(0)} fps` : 'No face in view');
}

function setStatus(text) { $('#status').textContent = text; }

// ---------- recording ----------
let rec = null;   // { prompt, frames, times }

function startRecording() {
  if (kb.on) return flash('Stop the keyboard to record takes.');
  if (!faceVisible) return flash('No face in view.');
  const prompt = nextPrompt();
  if (!prompt) return flash('Nothing left to record. Train, or click a slot to redo it.');
  if (prompt.kind === 'eval' && !model) return flash('Train first.');
  if (prompt.kind === 'review') return flash('Choose Redo spoken or Redo silent for this pair.');
  rec = { prompt, frames: [], times: [] };
  flash('');
  render();
}

function stopRecording() {
  const r = rec;
  rec = null;
  if (!r) return;
  const duration = r.times.length ? r.times[r.times.length - 1] - r.times[0] : 0;
  if (r.frames.length < 8 || duration < 0.35) { flash('Too short. Try again.'); render(); return; }
  commit(r);
}

function cancelRecording(message = 'Take canceled.') {
  if (!rec) return;
  rec = null;
  flash(message);
  render();
}

function onFrame(f, t) {
  live.push({ t, f });
  while (live.length && t - live[0].t > 3) live.shift();
  if (rec) {
    const last = rec.times[rec.times.length - 1];
    if (last != null && t - last > 0.25) return cancelRecording('Face tracking dropped during the take. Try again.');
    rec.frames.push(f);
    rec.times.push(t);
    if (t - rec.times[0] > MAX_TAKE) stopRecording();
  }
  if (kb.on && model) keyboardFrame(f, t);
}

function onNoFace(t) {
  if (rec && t - lastFaceTime > 0.25) cancelRecording('Face lost during the take. Try again.');
  if (kb.on) kb.segmenter.reset();
}

function commit(r) {
  const p = r.prompt;
  const frames = r.frames.map(f => f.map(round));
  const times = r.times.map(round);
  if (p.kind === 'eval') return commitEval(p, frames, times);
  data.takes = data.takes.filter(t => !(
    (p.kind === 'control' && t.kind === 'control' && t.controlIndex === p.controlIndex) ||
    (p.kind !== 'control' && t.kind === p.kind && t.word === p.word && t.pair === p.pair)));
  data.takes.push({
    id: uid(), kind: p.kind, word: p.word ?? null, pair: p.pair ?? null,
    control: p.control ?? null, controlIndex: p.controlIndex ?? null, frames, times, at: Date.now(),
  });
  // A redone spoken take is followed by its silent partner only if that is missing.
  if (selected && selected.kind === 'spoken' && !findTake('silent', selected.word, selected.pair)) {
    selected = { ...selected, kind: 'silent' };
  } else selected = null;
  if (model) $('#trainInfo').textContent = 'New takes since training. Train again to use them.';
  save();
  render();
}

// ---------- training ----------
let model = null;

function trainingSet() {
  const words = new Set(vocab().map(v => v.word));
  const pairs = data.takes.filter(t => (t.kind === 'spoken' || t.kind === 'silent') && words.has(t.word) && t.pair <= data.pairGoal);
  // Only complete pairs, as in the original: each silent take has its spoken partner.
  const complete = pairs.filter(t => findTake(t.kind === 'spoken' ? 'silent' : 'spoken', t.word, t.pair));
  const controls = data.takes.filter(t => t.kind === 'control');
  return [...complete, ...controls];
}

function train() {
  const takes = trainingSet();
  const norm = core.fitNormalizer(takes.map(t => t.frames));
  const examples = [];
  let skipped = 0;
  for (const t of takes) {
    const trace = core.makeTrace(t.frames, t.times, norm);
    if (!trace) { skipped++; continue; }
    examples.push({ id: t.id, label: t.kind === 'control' ? null : t.word, pair: t.pair, kind: t.kind, control: t.control, trace });
  }
  const spokenExamples = examples.filter(e => e.kind !== 'silent');
  const labels = new Set(spokenExamples.filter(e => e.label).map(e => e.label));
  if (labels.size < 2) throw new Error('Finish a pair for at least two different words to train.');
  const dist = core.makeDistanceFn(new Map());
  const idleZ = takes.filter(t => t.control === 'idle').map(t => core.normalizeFrames(t.frames, norm));
  const phraseZ = takes.filter(t => t.kind === 'silent').map(t => core.normalizeFrames(t.frames, norm));
  model = {
    id: uid(), norm, examples, labels,
    spoken: core.buildClassifier(spokenExamples, dist),
    combined: core.buildClassifier(examples, dist),
    threshold: core.segmenterThreshold(idleZ, phraseZ),
    skipped, trainedAt: new Date(),
  };
}

function renderTrainInfo() {
  if (!model) { $('#trainInfo').textContent = 'No model yet.'; return; }
  const pairs = model.examples.filter(e => e.kind === 'silent').length;
  const controls = model.examples.filter(e => e.kind === 'control').length;
  $('#trainInfo').innerHTML = `Trained ${model.trainedAt.toLocaleTimeString()} on ${model.labels.size} words, ${pairs} pairs, ${controls} controls` +
    (model.skipped ? ` · ${model.skipped} unusable takes skipped (redo them)` : '') +
    `<br>Match limit ${model.combined.maxDistance.toFixed(3)} · word threshold ${model.threshold.toFixed(3)}`;
}

function pct(a, b) { return b ? `${Math.round(100 * a / b)}%` : '–'; }

function runCrossValidation() {
  if (!model) return flash('Train first.');
  $('#cvInfo').innerHTML = '<p class="muted">Checking…</p>';
  setTimeout(() => {
    const r = core.crossValidate(model.examples);
    const confusions = Object.entries(r.confusions).sort((a, b) => b[1] - a[1]).slice(0, 12);
    $('#cvInfo').innerHTML = `<h3>Quick check · training data</h3>
      <div class="big">${pct(r.silent.correct, r.silent.total)}</div>
      <div>${r.silent.correct}/${r.silent.total} silent takes correct with their pair held out
      (${r.silent.tentative} of those as best guesses, ${r.silent.rejected} rejected) ·
      controls rejected ${r.controls.rejected}/${r.controls.total}</div>
      ${confusions.length ? `<div class="mono" style="margin-top:6px">${confusions.map(([k, n]) => `${esc(k)} ×${n}`).join('<br>')}</div>` : ''}
      <p class="muted">Same-session data, so this is optimistic. Fresh takes are the real test.</p>`;
  }, 30);
}

// ---------- evaluation ----------
function beginEvaluation() {
  if (!model) return flash('Train first.');
  const trials = [...model.labels].map(word => ({ word })).concat([{ control: 'idle' }, { control: 'head' }]);
  for (let i = trials.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [trials[i], trials[j]] = [trials[j], trials[i]]; }
  evalRound = { id: uid(), modelId: model.id, startedAt: Date.now(), trials, results: [] };
  selected = null;
  showTab('collect');
  render();
}

function commitEval(p, frames, times) {
  const trace = core.makeTrace(frames, times, model.norm);
  const query = { trace };
  const spoken = trace ? core.match(model.spoken, query) : null;
  const combined = trace ? core.match(model.combined, query) : null;
  const pick = m => (m ? { label: m.label, tentative: m.tentative } : null);
  evalRound.results.push({ trial: { word: p.word ?? null, control: p.control ?? null }, spoken: pick(spoken), combined: pick(combined) });
  if (evalRound.results.length === evalRound.trials.length) {
    data.evals.push(evalRound);
    const finished = evalRound;
    evalRound = null;
    save();
    renderEval(finished);
    showTab('train');
  }
  render();
}

function renderEval(round) {
  const score = key => {
    let correct = 0, words = 0, rejected = 0, controls = 0;
    const confusions = [];
    for (const r of round.results) {
      const m = r[key];
      if (r.trial.word) {
        words++;
        if (m && m.label === r.trial.word) correct++;
        else confusions.push(`${r.trial.word} → ${m ? m.label : 'rejected'}`);
      } else {
        controls++;
        if (!m) rejected++;
        else confusions.push(`${r.trial.control} control → ${m.label}`);
      }
    }
    return { correct, words, rejected, controls, confusions };
  };
  const s = score('spoken');
  const c = score('combined');
  $('#evalInfo').innerHTML = `<h3>Evaluation · fresh silent takes</h3>
    <table class="grid">
      <tr><td></td><td>words correct</td><td>controls rejected</td></tr>
      <tr><td>spoken templates only</td><td>${s.correct}/${s.words} (${pct(s.correct, s.words)})</td><td>${s.rejected}/${s.controls}</td></tr>
      <tr><td>spoken + silent</td><td>${c.correct}/${c.words} (${pct(c.correct, c.words)})</td><td>${c.rejected}/${c.controls}</td></tr>
    </table>
    ${c.confusions.length ? `<div class="mono" style="margin-top:6px">${c.confusions.map(esc).join('<br>')}</div>` : ''}`;
}

// ---------- keyboard ----------
const kb = { on: false, segmenter: null, log: [] };
const KEYS = { '{space}': ' ', '{enter}': '\n' };

function startKeyboard() {
  if (!model) return flash('Train first.');
  if (rec) cancelRecording();
  kb.segmenter = new core.Segmenter({ threshold: model.threshold / Number($('#sens').value), pause: Number($('#pause').value) });
  kb.on = true;
  renderKeyboard();
}

function stopKeyboard() { kb.on = false; renderKeyboard(); }

function keyboardFrame(f, t) {
  const z = core.normalizeFrames([f], model.norm)[0];
  const segment = kb.segmenter.push(z, f, t);
  if (!segment) return;
  const trace = core.makeTrace(segment.frames, segment.times, model.norm);
  const m = trace ? core.match(model.combined, { trace }) : null;
  const entry = m
    ? { text: `${m.label}${m.tentative ? ' (best guess' + (m.alternative ? `, or ${m.alternative}` : '') + ')' : ''} · ${m.distance.toFixed(3)}`, cls: m.tentative ? 'tent' : '' }
    : { text: '— no match', cls: 'rej' };
  kb.log.unshift(entry);
  kb.log.length = Math.min(kb.log.length, 40);
  $('#lastPred').textContent = m ? m.label : '—';
  if (m && (!m.tentative || $('#typeGuesses').checked)) type(vocab().find(v => v.word === m.label)?.output ?? '');
  renderKeyboardLog();
}

function type(output) {
  const out = $('#out');
  if (output === '{bksp}') out.value = out.value.slice(0, -1);
  else out.value += KEYS[output] ?? output;
  out.scrollTop = out.scrollHeight;
}

function renderKeyboard() {
  $('#kbBtn').textContent = kb.on ? 'Stop keyboard' : 'Start keyboard';
  $('#kbState').className = `kbstate${kb.on ? (kb.segmenter?.active ? ' active' : ' on') : ''}`;
  $('#kbStateText').textContent = kb.on ? (kb.segmenter?.active ? 'reading a word' : 'listening') : (model ? 'off' : 'train a model first');
}

function renderKeyboardLog() {
  $('#kbLog').innerHTML = kb.log.map(e => `<div class="${e.cls}">${esc(e.text)}</div>`).join('');
}

// ---------- plot ----------
const plot = $('#plot');
const pctx = plot.getContext('2d');
function drawPlot() {
  const w = plot.clientWidth, h = plot.clientHeight;
  if (plot.width !== w * devicePixelRatio) { plot.width = w * devicePixelRatio; plot.height = h * devicePixelRatio; }
  pctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  pctx.clearRect(0, 0, w, h);
  if (live.length < 2) return;
  const tEnd = live[live.length - 1].t;
  const x = t => w - (tEnd - t) / 3 * w;
  const series = [
    [0, '#1d1d1b', 1],                                   // jawOpen
    [core.FEATURE_NAMES.indexOf('innerOpen'), '#23466e', 2],
    [core.FEATURE_NAMES.indexOf('mouthPucker'), '#a86a12', 1],
  ];
  for (const [c, color, gain] of series) {
    pctx.strokeStyle = color; pctx.lineWidth = 1.5; pctx.beginPath();
    live.forEach((p, i) => { const y = h - 4 - Math.min(1, p.f[c] * gain) * (h - 8); i ? pctx.lineTo(x(p.t), y) : pctx.moveTo(x(p.t), y); });
    pctx.stroke();
  }
  if (model) {
    const z = core.normalizeFrames(live.map(p => p.f), model.norm);
    const act = core.activity(z);
    const threshold = model.threshold / Number($('#sens').value);
    const top = Math.max(threshold * 2.5, ...act);
    pctx.strokeStyle = '#c8322b'; pctx.lineWidth = 1; pctx.beginPath();
    act.forEach((a, i) => { const y = h - 4 - a / top * (h - 8); i ? pctx.lineTo(x(live[i].t), y) : pctx.moveTo(x(live[i].t), y); });
    pctx.stroke();
    const ty = h - 4 - threshold / top * (h - 8);
    pctx.setLineDash([4, 4]); pctx.beginPath(); pctx.moveTo(0, ty); pctx.lineTo(w, ty); pctx.stroke(); pctx.setLineDash([]);
  }
  if (kb.on) renderKeyboard();
}

// ---------- rendering ----------
function flash(text) { $('#flash').textContent = text; }

function render() {
  renderPrompt();
  renderGrid();
  renderTrainInfo();
  renderKeyboard();
}

function renderPrompt() {
  const p = nextPrompt();
  const box = $('#prompt');
  box.className = `prompt${rec ? ' recording' : ''}`;
  $('#stage').classList.toggle('recording', !!rec);
  const shown = rec ? rec.prompt : p;
  if (!shown) {
    box.innerHTML = `<div class="tag">Collection complete</div><div class="word">Done</div>
      <div class="how">Go to Train. Add words or pairs in Setup, or click a slot to redo it.</div>`;
  } else {
    let tag, word, how;
    const recording = rec ? 'Recording · press Space when finished' : '';
    if (shown.kind === 'control') {
      [word, how] = CONTROL_TEXT[shown.control];
      tag = recording || `Control ${shown.controlIndex + 1} of ${CONTROLS.length}`;
    } else if (shown.kind === 'eval') {
      const n = `${shown.trialIndex + 1} of ${evalRound.trials.length}`;
      if (shown.control) { [word, how] = CONTROL_TEXT[shown.control]; tag = recording || `Evaluation ${n} · control`; }
      else { word = shown.word; how = 'Mouth the word silently, once. No voice.'; tag = recording || `Evaluation ${n} · silent`; }
    } else if (shown.kind === 'review') {
      word = shown.word; how = 'Both takes are recorded. Choose Redo spoken or Redo silent to replace one.';
      tag = `Pair ${shown.pair} of ${data.pairGoal} · complete`;
    } else if (shown.kind === 'spoken') {
      word = shown.word; how = 'Say it aloud once in your normal voice, then press Space.';
      tag = recording || `Spoken · pair ${shown.pair} of ${data.pairGoal}`;
    } else {
      word = shown.word; how = 'Now mouth the same word silently, with no voice, then press Space.';
      tag = recording || `Silent · pair ${shown.pair} of ${data.pairGoal}`;
    }
    const silentTag = shown.kind === 'silent' || (shown.kind === 'eval' && shown.word);
    box.innerHTML = `<div class="tag${silentTag ? ' silent' : ''}">${esc(tag)}</div><div class="word">${esc(word)}</div><div class="how">${esc(how)}</div>`;
  }
  $('#recBtn').innerHTML = rec ? 'Stop <kbd>Space</kbd>' : 'Record <kbd>Space</kbd>';
  const slot = selected && selected.word ? selected : null;
  $('#redoSpoken').hidden = !slot || !findTake('spoken', slot.word, slot.pair);
  $('#redoSilent').hidden = !slot || !findTake('silent', slot.word, slot.pair);
  $('#clearSel').hidden = !selected && !evalRound;
  $('#clearSel').textContent = evalRound ? 'Stop evaluation' : 'Back to next';
}

function renderGrid() {
  const words = vocab();
  const done = words.reduce((n, { word }) => n + Array.from({ length: data.pairGoal }, (_, i) =>
    findTake('spoken', word, i + 1) && findTake('silent', word, i + 1)).filter(Boolean).length, 0);
  const controlsDone = CONTROLS.filter((_, i) => findControl(i)).length;
  $('#progressText').textContent = `${done}/${words.length * data.pairGoal} pairs · ${controlsDone}/${CONTROLS.length} controls`;
  const isSel = (word, pair) => selected && selected.word === word && selected.pair === pair;
  const controlRow = `<tr><td class="w muted">controls</td><td>${CONTROLS.map((c, i) =>
    `<span class="cell${selected?.controlIndex === i ? ' sel' : ''}" data-control="${i}" title="${c}"><span class="dot${findControl(i) ? ' s' : ''}"></span></span>`).join('')}</td></tr>`;
  const rows = words.map(({ word }) => `<tr><td class="w" title="${esc(word)}">${esc(word)}</td><td>${Array.from({ length: data.pairGoal }, (_, i) => {
    const pair = i + 1;
    return `<span class="cell${isSel(word, pair) ? ' sel' : ''}" data-word="${esc(word)}" data-pair="${pair}">` +
      `<span class="dot${findTake('spoken', word, pair) ? ' s' : ''}"></span><span class="dot${findTake('silent', word, pair) ? ' m' : ''}"></span></span>`;
  }).join('')}</td></tr>`).join('');
  $('#grid').innerHTML = controlRow + rows;
}

$('#grid').addEventListener('click', e => {
  const cell = e.target.closest('.cell');
  if (!cell || rec || evalRound) return;
  if (cell.dataset.control != null) selected = { controlIndex: Number(cell.dataset.control) };
  else {
    const word = cell.dataset.word;
    const pair = Number(cell.dataset.pair);
    const kind = !findTake('spoken', word, pair) ? 'spoken' : !findTake('silent', word, pair) ? 'silent' : 'review';
    selected = { word, pair, kind };
  }
  render();
});

// ---------- controls ----------
function showTab(name) {
  document.querySelectorAll('nav button').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  document.querySelectorAll('section').forEach(s => s.classList.toggle('on', s.id === `tab-${name}`));
}
document.querySelectorAll('nav button').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));

$('#recBtn').addEventListener('click', () => (rec ? stopRecording() : startRecording()));
$('#cancelBtn').addEventListener('click', () => cancelRecording());
$('#redoSpoken').addEventListener('click', () => { selected = { ...selected, kind: 'spoken' }; render(); });
$('#redoSilent').addEventListener('click', () => { selected = { ...selected, kind: 'silent' }; render(); });
$('#clearSel').addEventListener('click', () => { selected = null; evalRound = null; cancelRecording(''); render(); });

document.addEventListener('keydown', e => {
  if (e.target.matches('textarea, input')) return;
  const collecting = $('#tab-collect').classList.contains('on');
  if (e.code === 'Space' && collecting) { e.preventDefault(); if (!e.repeat) (rec ? stopRecording() : startRecording()); }
  if (e.code === 'Escape') cancelRecording();
});

$('#trainBtn').addEventListener('click', () => {
  try { train(); $('#cvInfo').innerHTML = ''; } catch (err) { model = null; flash(err.message); $('#trainInfo').textContent = err.message; return; }
  render();
});
$('#cvBtn').addEventListener('click', runCrossValidation);
$('#evalBtn').addEventListener('click', beginEvaluation);

$('#kbBtn').addEventListener('click', () => (kb.on ? stopKeyboard() : startKeyboard()));
$('#sens').addEventListener('input', e => {
  $('#sensVal').textContent = Number(e.target.value).toFixed(2);
  if (kb.on && model) kb.segmenter.threshold = model.threshold / Number(e.target.value);
});
$('#pause').addEventListener('input', e => {
  $('#pauseVal').textContent = `${Number(e.target.value).toFixed(2)} s`;
  if (kb.on) kb.segmenter.pause = Number(e.target.value);
});
$('#copyBtn').addEventListener('click', () => navigator.clipboard?.writeText($('#out').value));
$('#clearOut').addEventListener('click', () => { $('#out').value = ''; });

function fillSetup() {
  $('#vocab').value = data.vocabText;
  $('#pairGoal').value = data.pairGoal;
}
$('#saveVocab').addEventListener('click', () => {
  data.vocabText = $('#vocab').value;
  data.pairGoal = Math.max(1, Math.min(10, Number($('#pairGoal').value) || 3));
  model = null; selected = null; evalRound = null;
  save(); fillSetup(); render();
  flash('Saved. Takes for removed words stay stored; retrain to use the new vocabulary.');
});
$('#smallVocab').addEventListener('click', () => { $('#vocab').value = SMALL_VOCAB; $('#pairGoal').value = 5; });
$('#natoVocab').addEventListener('click', () => { $('#vocab').value = NATO_VOCAB; $('#pairGoal').value = 3; });
$('#exportBtn').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(data)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `silent-lips-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});
$('#importFile').addEventListener('change', async e => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const imported = JSON.parse(await file.text());
    if (!Array.isArray(imported.takes)) throw new Error('not a Silent Lips export');
    data = { vocabText: NATO_VOCAB, pairGoal: 3, evals: [], ...imported };
    model = null; selected = null; evalRound = null;
    save(); fillSetup(); render();
    flash(`Imported ${data.takes.length} takes.`);
  } catch (err) { flash(`Import failed: ${err.message}`); }
  e.target.value = '';
});
$('#resetBtn').addEventListener('click', () => {
  if (!confirm('Delete all recorded takes and evaluations from this browser?')) return;
  data.takes = []; data.evals = []; model = null; selected = null; evalRound = null;
  save(); render();
});

fillSetup();
save();
try { if (trainingSet().length) train(); } catch { model = null; }
render();
start();
