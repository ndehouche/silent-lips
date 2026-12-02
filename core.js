// Pure logic: per-frame lip features, time-normalized traces, banded DTW, and the
// template classifier with calibrated rejection. Ported from silent-dictation's
// Classifier.swift (AirPods IMU) to webcam lip features. No DOM access here.

export const STEPS = 40;

// Mouth/jaw blendshapes from MediaPipe Face Landmarker. Left/right pairs are averaged.
const BLENDSHAPE_GROUPS = [
  ['jawOpen'], ['jawForward'], ['mouthClose'], ['mouthFunnel'], ['mouthPucker'],
  ['mouthSmileLeft', 'mouthSmileRight'], ['mouthFrownLeft', 'mouthFrownRight'],
  ['mouthStretchLeft', 'mouthStretchRight'], ['mouthRollLower'], ['mouthRollUpper'],
  ['mouthShrugLower'], ['mouthShrugUpper'], ['mouthPressLeft', 'mouthPressRight'],
  ['mouthLowerDownLeft', 'mouthLowerDownRight'], ['mouthUpperUpLeft', 'mouthUpperUpRight'],
  ['mouthDimpleLeft', 'mouthDimpleRight'], ['cheekPuff'],
];

// 3D distances between landmarks, divided by the outer-eye-corner distance, so they
// do not change with head rotation, distance to the camera, or image size.
const GEOMETRY = [
  ['innerOpen', 13, 14],
  ['outerOpen', 0, 17],
  ['width', 61, 291],
];
const EYE_LEFT = 33;
const EYE_RIGHT = 263;

export const FEATURE_NAMES = [
  ...BLENDSHAPE_GROUPS.map(g => g[0].replace(/Left$/, '')),
  ...GEOMETRY.map(g => g[0]),
];
export const CHANNELS = FEATURE_NAMES.length;

// landmarks: NormalizedLandmark[] (x, y in [0,1] of width/height); categories: blendshape list.
export function frameFeatures(landmarks, categories, aspect) {
  const score = new Map(categories.map(c => [c.categoryName, c.score]));
  const out = BLENDSHAPE_GROUPS.map(group =>
    group.reduce((sum, name) => sum + (score.get(name) ?? 0), 0) / group.length);
  const point = i => [landmarks[i].x * aspect, landmarks[i].y, landmarks[i].z * aspect];
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const eyes = dist(point(EYE_LEFT), point(EYE_RIGHT)) || 1e-6;
  for (const [, a, b] of GEOMETRY) out.push(dist(point(a), point(b)) / eyes);
  return out;
}

const rms = values => Math.sqrt(values.reduce((s, v) => s + v * v, 0) / values.length);

// Per-channel mean and spread over all training frames; used to put channels on one scale.
export function fitNormalizer(frameLists) {
  const mean = new Array(CHANNELS).fill(0);
  const sq = new Array(CHANNELS).fill(0);
  let n = 0;
  for (const frames of frameLists) for (const f of frames) {
    n++;
    for (let c = 0; c < CHANNELS; c++) { mean[c] += f[c]; sq[c] += f[c] * f[c]; }
  }
  if (!n) return { mean, std: new Array(CHANNELS).fill(1) };
  const std = mean.map((m, c) => Math.max(0.05, Math.sqrt(Math.max(0, sq[c] / n - (m / n) ** 2))));
  return { mean: mean.map(m => m / n), std };
}

export function normalizeFrames(frames, norm) {
  return frames.map(f => f.map((v, c) => (v - norm.mean[c]) / norm.std[c]));
}

// Movement score per frame: change of a 3-frame average over 4 frames (~130 ms at 30 fps).
// Spanning several frames lets real movement accumulate while per-frame jitter does not.
const LAG = 4;
function movement(zs, i) {
  const avg = j => {
    const lo = Math.max(0, j - 2);
    const out = new Array(zs[0].length).fill(0);
    for (let k = lo; k <= j; k++) for (let c = 0; c < out.length; c++) out[c] += zs[k][c] / (j - lo + 1);
    return out;
  };
  if (i < 1) return 0;
  const a = avg(i);
  const b = avg(Math.max(0, i - LAG));
  return rms(a.map((v, c) => v - b[c]));
}

// Fast-attack, slow-release envelope so brief still moments inside a word do not end it.
const envelopeStep = (env, a) => (a > env ? 0.5 * env + 0.5 * a : 0.85 * env + 0.15 * a);

export function activity(z) {
  let env = 0;
  return z.map((_, i) => (env = envelopeStep(env, movement(z, i))));
}

// Cut the still lead-in and tail from a push-to-record take.
export function trimRange(z) {
  const a = activity(z);
  const peak = Math.max(...a);
  if (!(peak > 0)) return [0, z.length - 1];
  const threshold = peak * 0.2;
  let first = a.findIndex(v => v > threshold);
  let last = a.length - 1 - [...a].reverse().findIndex(v => v > threshold);
  first = Math.max(0, first - 3);
  last = Math.min(z.length - 1, last + 3);
  if (last - first < 7) return [0, z.length - 1];
  return [first, last];
}

// frames: raw feature vectors; times: seconds. Returns null when the take is too short or gappy.
export function makeTrace(frames, times, norm, { trim = true } = {}) {
  if (frames.length < 8 || times.length !== frames.length) return null;
  for (let i = 1; i < times.length; i++) {
    const gap = times[i] - times[i - 1];
    if (!(gap > 0) || gap > 0.25) return null;
  }
  let z = normalizeFrames(frames, norm);
  let t = times;
  if (trim) {
    const [s, e] = trimRange(z);
    z = z.slice(s, e + 1);
    t = t.slice(s, e + 1);
  }
  if (z.length < 6 || t[t.length - 1] - t[0] < 0.2) return null;
  const start = t[0];
  const end = t[t.length - 1];
  const resampled = [];
  let right = 1;
  for (let step = 0; step < STEPS; step++) {
    const time = start + (end - start) * step / (STEPS - 1);
    while (right < t.length - 1 && t[right] < time) right++;
    const span = t[right] - t[right - 1];
    const fraction = span > 0 ? Math.min(1, Math.max(0, (time - t[right - 1]) / span)) : 0;
    resampled.push(z[right - 1].map((a, c) => a + (z[right][c] - a) * fraction));
  }
  // [1,2,1] smoothing over time, then remove each channel's mean so the resting posture
  // of the day (or a spoken vs. mouthed baseline) does not count as shape.
  const values = new Float64Array(STEPS * CHANNELS);
  for (let c = 0; c < CHANNELS; c++) {
    let mean = 0;
    for (let s = 0; s < STEPS; s++) mean += resampled[s][c];
    mean /= STEPS;
    for (let s = 0; s < STEPS; s++) {
      const l = resampled[Math.max(0, s - 1)][c];
      const r = resampled[Math.min(STEPS - 1, s + 1)][c];
      values[s * CHANNELS + c] = (l + 2 * resampled[s][c] + r) / 4 - mean;
    }
  }
  const magnitude = rms(values);
  // Mouthed words move less than spoken ones; compare shape, not size.
  const amplitude = Math.max(0.15, magnitude);
  const shape = values.map(v => v / amplitude);
  return { shape, magnitude, duration: end - start };
}

// Banded dynamic time warping absorbs uneven speaking or mouthing speed.
export function distance(a, b) {
  const n = STEPS;
  const width = 10;
  const penalty = 0.004;
  let previous = new Float64Array(n + 1).fill(Infinity);
  previous[0] = 0;
  for (let i = 1; i <= n; i++) {
    const current = new Float64Array(n + 1).fill(Infinity);
    const ai = (i - 1) * CHANNELS;
    for (let j = Math.max(1, i - width); j <= Math.min(n, i + width); j++) {
      const bj = (j - 1) * CHANNELS;
      let cost = 0;
      for (let k = 0; k < CHANNELS; k++) {
        const d = a[ai + k] - b[bj + k];
        cost += d * d;
      }
      current[j] = cost / CHANNELS + Math.min(previous[j - 1], Math.min(previous[j], current[j - 1]) + penalty);
    }
    previous = current;
  }
  return Math.sqrt(previous[n] / n);
}

// Examples: { id, label (string|null), pair, kind: 'spoken'|'silent'|'control', control: 'idle'|'head'|null, trace }
// Spoken templates count slightly less once silent ones exist, as in the original.
const templateWeight = (example, hasSilent) => (hasSilent && example.kind === 'spoken' ? 1.25 : 1);

export function makeDistanceFn(cache) {
  return (q, e) => {
    if (!cache || q.id == null || e.id == null) return distance(q.trace.shape, e.trace.shape);
    const key = q.id < e.id ? `${q.id}|${e.id}` : `${e.id}|${q.id}`;
    let d = cache.get(key);
    if (d === undefined) { d = distance(q.trace.shape, e.trace.shape); cache.set(key, d); }
    return d;
  };
}

export function buildClassifier(examples, dist = makeDistanceFn(null)) {
  const phrases = examples.filter(e => e.label != null);
  const hasSilent = phrases.some(e => e.kind === 'silent');
  // Calibrate on the kind of take the model will be asked to recognize.
  const own = [];
  for (const q of phrases) {
    if (hasSilent && q.kind !== 'silent') continue;
    let best = Infinity;
    for (const e of phrases) {
      if (e.label !== q.label || e.pair === q.pair) continue;
      best = Math.min(best, dist(q, e) * templateWeight(e, hasSilent));
    }
    if (Number.isFinite(best)) own.push(best);
  }
  own.sort((a, b) => a - b);
  const typicalDistance = own.length ? own[Math.ceil((own.length - 1) * 0.85)] : 0.9;
  const maxDistance = Math.max(0.45, typicalDistance * 1.55);

  const magnitudes = phrases.map(e => e.trace.magnitude);
  const idles = examples.filter(e => e.control === 'idle').map(e => e.trace.magnitude);
  const heads = examples.filter(e => e.control === 'head').map(e => e.trace.magnitude);
  const minPhrase = Math.min(...magnitudes);
  const maxPhrase = Math.max(...magnitudes);
  const idle = idles.length ? Math.max(...idles) : null;
  const head = heads.length ? Math.min(...heads) : null;
  // Learn a magnitude gate only where controls and phrases separate in the training set.
  const minimumMagnitude = idle != null && minPhrase > idle ? (minPhrase + idle) / 2 : null;
  const maximumMagnitude = head != null && maxPhrase < head ? (maxPhrase + head) / 2 : null;
  return { examples, hasSilent, typicalDistance, maxDistance, minimumMagnitude, maximumMagnitude, dist };
}

export function match(model, query) {
  const { trace } = query;
  if (model.minimumMagnitude != null && trace.magnitude < model.minimumMagnitude) return null;
  if (model.maximumMagnitude != null && trace.magnitude > model.maximumMagnitude) return null;
  const nearest = new Map();
  let nearestControl = Infinity;
  for (const e of model.examples) {
    if (e.label != null) {
      const d = model.dist(query, e) * templateWeight(e, model.hasSilent);
      nearest.set(e.label, Math.min(nearest.get(e.label) ?? Infinity, d));
    } else {
      if (e.control === 'idle' && model.minimumMagnitude != null) continue;
      if (e.control === 'head' && model.maximumMagnitude != null) continue;
      nearestControl = Math.min(nearestControl, model.dist(query, e));
    }
  }
  const ranked = [...nearest].sort((a, b) => a[1] - b[1] || (a[0] < b[0] ? -1 : 1));
  const best = ranked[0];
  if (!best || best[1] > model.maxDistance || best[1] >= nearestControl) return null;
  const runnerUp = ranked[1];
  const close = runnerUp ? runnerUp[1] <= best[1] * 1.12 + 0.002 : false;
  return {
    label: best[0], distance: best[1],
    tentative: close || best[1] > model.typicalDistance,
    alternative: close ? runnerUp[0] : null,
  };
}

// Leave-one-pair-out check on the training data: each silent take is classified by a model
// built without its pair (both spoken and silent), and each control by a model without it.
export function crossValidate(examples) {
  const dist = makeDistanceFn(new Map());
  const silentTrials = examples.filter(e => e.kind === 'silent');
  const controlTrials = examples.filter(e => e.kind === 'control');
  const result = { silent: { correct: 0, total: 0, tentative: 0, rejected: 0 }, controls: { rejected: 0, total: 0 }, confusions: {} };
  for (const q of silentTrials) {
    const train = examples.filter(e => !(e.label === q.label && e.pair === q.pair));
    if (!train.some(e => e.label === q.label)) continue;
    const m = match(buildClassifier(train, dist), q);
    result.silent.total++;
    if (!m) { result.silent.rejected++; continue; }
    if (m.label === q.label) { result.silent.correct++; if (m.tentative) result.silent.tentative++; }
    else {
      const key = `${q.label} → ${m.label}`;
      result.confusions[key] = (result.confusions[key] ?? 0) + 1;
    }
  }
  for (const q of controlTrials) {
    const m = match(buildClassifier(examples.filter(e => e !== q), dist), q);
    result.controls.total++;
    if (!m) result.controls.rejected++;
  }
  return result;
}

// Word-boundary detector for keyboard mode. Feed it one frame at a time.
export class Segmenter {
  constructor({ threshold, pause = 0.45, preroll = 8, minDuration = 0.25, maxDuration = 3.5 }) {
    Object.assign(this, { threshold, pause, preroll, minDuration, maxDuration });
    this.reset();
  }

  reset() {
    this.history = [];
    this.active = false;
    this.segment = null;
    this.quietSince = null;
    this.above = 0;
    this.smoothed = 0;
    this.recentZ = [];
  }

  // z: normalized frame, raw: raw frame, t: seconds. Returns {frames, times} when a word ends.
  push(z, raw, t) {
    this.recentZ.push(z);
    if (this.recentZ.length > LAG + 3) this.recentZ.shift();
    this.smoothed = envelopeStep(this.smoothed, movement(this.recentZ, this.recentZ.length - 1));
    const entry = { raw, t };
    if (!this.active) {
      this.history.push(entry);
      if (this.history.length > this.preroll) this.history.shift();
      this.above = this.smoothed > this.threshold ? this.above + 1 : 0;
      if (this.above >= 2) {
        this.active = true;
        this.segment = [...this.history];
        this.quietSince = null;
      }
      return null;
    }
    this.segment.push(entry);
    if (this.smoothed > this.threshold) this.quietSince = null;
    else if (this.quietSince == null) this.quietSince = t;
    const start = this.segment[0].t;
    const ended = (this.quietSince != null && t - this.quietSince >= this.pause) || t - start >= this.maxDuration;
    if (!ended) return null;
    let frames = this.segment;
    if (this.quietSince != null) {
      const cut = frames.findIndex(f => f.t >= this.quietSince);
      if (cut > 0) frames = frames.slice(0, Math.min(frames.length, cut + 3));
    }
    this.active = false;
    this.segment = null;
    this.history = [];
    this.above = 0;
    const duration = frames[frames.length - 1].t - frames[0].t;
    if (duration < this.minDuration) return null;
    return { frames: frames.map(f => f.raw), times: frames.map(f => f.t) };
  }
}

// Threshold for the segmenter from training data: above still-face jitter, below word movement.
export function segmenterThreshold(idleZ, phraseZ) {
  const quantile = (xs, q) => {
    if (!xs.length) return null;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))];
  };
  const idleActivity = idleZ.flatMap(z => activity(z).slice(2));
  const peaks = phraseZ.map(z => Math.max(...activity(z)));
  const idle95 = quantile(idleActivity, 0.95);
  const medianPeak = quantile(peaks, 0.5);
  if (medianPeak == null) return 0.25;
  let threshold = idle95 != null ? Math.max(idle95 * 1.8, medianPeak * 0.15) : medianPeak * 0.25;
  return Math.min(threshold, medianPeak * 0.5);
}
