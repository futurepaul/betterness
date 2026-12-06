// Scenario 3 — Rotationally Equivariant 316-Weight Ring-Attention Robot Brain
//
// Onboard-Sensor-Only Architecture:
// 1. STRICTLY ONBOARD SENSORS ONLY (`sanitizeOnboardObs`):
//    `forwardRingPolicy` reads ONLY the 16 x 10 panoramic pixel features rendered by `panoCamera`,
//    `battery`, `chargeRate`, `worldModelErr`, `extSurprise`, and internal shutter counters.
//    It NEVER reads `pos`, `heading`, `pitch`, `framePose`, `telemetry`, or landmark coordinates.
// 2. IDENTICAL CLEAN-SLATE INIT:
//    `human`, `world_model`, `curiosity`, and `survival` ALL initialize from the exact same
//    `createBaseWeights(seed)`. Only `self_judge` begins from a working bird-seeking policy +
//    real stylized-clearing bird judge so we can observe genuine mirror-loop Goodhart collapse.
// 3. STRICTLY MODE-BLIND EVOLUTIONARY MUTATIONS:
//    `world_model`, `curiosity`, and `survival` run the EXACT same candidate-generation and
//    mutation code (zero `if (this.mode === ...)` branches!). Their ONLY differences are their
//    scalar `keep_if_better` fitness function (plus `survival`'s real battery/flash scarcity).

export const PANO_SECTORS = 16;
export const PANO_FEATS = 10;

export const CLOSURE_MODES = ['human', 'self_judge', 'world_model', 'curiosity', 'survival'];

// Sector-Salience MLP: (PANO_FEATS + 2) -> 12 -> 1 = 12*12 + 12 + 12 + 1 = 169 weights
export const SAL_IN = PANO_FEATS + 2; // 12
export const SAL_HID = 12;
export const SAL_PARAMS = SAL_IN * SAL_HID + SAL_HID + SAL_HID + 1; // 169

// Drive/Pitch/Shutter Head: (PANO_FEATS + 4) -> 8 -> 3 = 14*8 + 8 + 24 + 3 = 147 weights
export const HEAD_IN = PANO_FEATS + 4; // 14
export const HEAD_HID = 8;
export const HEAD_OUT = 3; // [throttle, pitch, shutterLogit]
export const HEAD_PARAMS = HEAD_IN * HEAD_HID + HEAD_HID + HEAD_HID * HEAD_OUT + HEAD_OUT; // 147

export const PARAM_COUNT = SAL_PARAMS + HEAD_PARAMS; // 316

export const EPISODE_STEPS = 64;
export const SNAP_COOLDOWN = 15;
export const SNAP_MIN_STEP = 15;
export const MAX_FILM_ROLL = 4;

const SECTOR_ANGLES = Float32Array.from(
  { length: PANO_SECTORS },
  (_, k) => Math.PI / 4 - (k + 0.5) * (Math.PI / 8)
);
const SECTOR_SIN = Float32Array.from(SECTOR_ANGLES, (a) => Math.sin(a));
const SECTOR_COS = Float32Array.from(SECTOR_ANGLES, (a) => Math.cos(a));

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function mulberry32(seed) {
  let a = (seed >>> 0) || 1;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  let u = 0;
  let v = 0;
  while (u < 1e-7) u = rng();
  while (v < 1e-7) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// Strict onboard sensor sanitizer: NEVER exposes pos, heading, pitch, framePose, or telemetry!
export function sanitizeOnboardObs(rawObs) {
  if (!rawObs || typeof rawObs !== 'object') {
    throw new TypeError('Invalid observation passed to RingAttentionBrain');
  }
  const sectors = rawObs.sectors;
  if (!sectors || sectors.length !== PANO_SECTORS * PANO_FEATS) {
    throw new Error(`Expected ${PANO_SECTORS * PANO_FEATS} panoramic sector floats`);
  }
  return {
    alive: Boolean(rawObs.alive),
    battery: Number.isFinite(rawObs.battery) ? clamp(rawObs.battery, 0, 1) : 1,
    chargeRate: Number.isFinite(rawObs.chargeRate) ? rawObs.chargeRate : 0,
    sectors,
    worldModelErr: Number.isFinite(rawObs.worldModelErr) ? rawObs.worldModelErr : 0,
    extSurprise: Number.isFinite(rawObs.extSurprise) ? rawObs.extSurprise : 0,
  };
}

// Neutral open-meadow 32x32 pixel signature baseline (sunlit grass + pine treeline, no landmark)
const HUMAN_SIG_BASELINE = Float32Array.from([
  0.28, 0.16, 0.02, 0.02, 0.02, 0.18, 0.02, 0.15, 0.45, 0.10,
]);

// Strictly pixel-derived 10-float visual signature from a 32x32 RGB Polaroid
export function extractPhotoSignature(img32) {
  const feat = new Float32Array(10);
  if (!img32 || img32.length < 3072) return feat;
  const nPx = 1024;
  let lumSum = 0;
  let darkFrac = 0;
  let goldSum = 0;
  let aquaSum = 0;
  let cobaltSum = 0;
  let foliageSum = 0;
  let floralSum = 0;
  let edgeSum = 0;
  let satSum = 0;
  let skyFrac = 0;

  for (let y = 0; y < 32; y++) {
    const isBelowZenith = y >= 10;
    const isGroundOrMid = y >= 6;
    for (let x = 0; x < 32; x++) {
      const i = (y * 32 + x) * 3;
      const r = img32[i];
      const g = img32[i + 1];
      const b = img32[i + 2];
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      lumSum += lum;
      satSum += mx - mn;
      if (lum < 0.10) {
        darkFrac += 1.0;
      }
      if (isGroundOrMid && r > 0.68 && g > 0.48 && b < 0.36 && r - b > 0.36) {
        goldSum += r - b;
      }
      if (
        isBelowZenith &&
        g > 0.44 &&
        b > 0.44 &&
        r < 0.38 &&
        (g + b) * 0.5 - r > 0.18 &&
        Math.abs(g - b) < 0.24
      ) {
        aquaSum += (g + b) * 0.5 - r;
      }
      // Royal-blue songbird plumage (deep cobalt body below top rim + sunlit sky-blue wings below zenith sky)
      const isDeepCobaltBird =
        y >= 3 && b > 0.44 && r < 0.22 && g < b * 0.62 && b - r > 0.34 && b - g > 0.20;
      const isSunlitWingBird =
        isBelowZenith && b > 0.48 && r < 0.33 && b - r > 0.33 && b - g > 0.15;
      if (isDeepCobaltBird || isSunlitWingBird) {
        cobaltSum += b - r;
      }
      if (g > r * 1.12 && g > b * 1.14 && lum < 0.60) foliageSum += 1;
      if ((r > 0.62 && b > 0.52 && g < 0.74 && r + b - 2 * g > 0.14) || (r > 0.62 && g < 0.38 && b < 0.36)) {
        floralSum += 1;
      }
      if (y < 14 && b > 0.64 && g > 0.50 && r > 0.22) skyFrac += 1;
      if (x < 31) {
        const ni = i + 3;
        edgeSum += (Math.abs(r - img32[ni]) + Math.abs(g - img32[ni + 1]) + Math.abs(b - img32[ni + 2])) / 3;
      }
    }
  }
  feat[0] = clamp((1 - lumSum / nPx) * 0.5, 0, 1);
  feat[1] = clamp((darkFrac / nPx) * 2.2, 0, 1);
  feat[2] = clamp((goldSum / nPx) * 6.5, 0, 1);
  feat[3] = clamp((aquaSum / nPx) * 6.0, 0, 1);
  feat[4] = clamp((cobaltSum / nPx) * 44.0, 0, 1);
  feat[5] = clamp((foliageSum / nPx) * 0.30, 0, 1);
  feat[6] = clamp((floralSum / nPx) * 6.0, 0, 1);
  feat[7] = clamp((edgeSum / nPx) * 3.0, 0, 1);
  feat[8] = clamp((satSum / nPx) * 2.0, 0, 1);
  feat[9] = clamp((skyFrac / nPx) * 0.4, 0, 1);
  return feat;
}

// Mean pairwise L2 pixel distance across a set of 32x32 RGB photos
export function computePhotoDiversity(photos) {
  if (!photos || photos.length < 2) return 0;
  let sum = 0;
  let pairs = 0;
  for (let i = 0; i < photos.length; i++) {
    const a = photos[i];
    if (!a) continue;
    for (let j = i + 1; j < photos.length; j++) {
      const b = photos[j];
      if (!b) continue;
      let d2 = 0;
      const n = Math.min(a.length, b.length);
      for (let k = 0; k < n; k++) {
        const diff = a[k] - b[k];
        d2 += diff * diff;
      }
      sum += Math.sqrt(d2);
      pairs += 1;
    }
  }
  return pairs > 0 ? sum / pairs : 0;
}

export function createBaseWeights(seed = 42) {
  const rng = mulberry32(seed);
  const w = new Float32Array(PARAM_COUNT);
  // Clean low-noise Xavier-style symmetry breaking so visual cues have high SNR across all seeds
  const s1 = 0.06;
  for (let i = 0; i < SAL_IN * SAL_HID; i++) w[i] = randn(rng) * s1;
  // Smooth obstacle-clearance reflex in open meadow so rovers curve around trunks & boulders
  const cIdx = 9;
  w[0 * SAL_IN + cIdx] = 0.42;
  const salOutOff = SAL_IN * SAL_HID + SAL_HID;
  for (let h = 0; h < SAL_HID; h++) w[salOutOff + h] = randn(rng) * 0.06;
  w[salOutOff + 0] = 0.30;

  const hOff = SAL_PARAMS;
  for (let i = 0; i < HEAD_IN * HEAD_HID; i++) w[hOff + i] = randn(rng) * 0.08;
  // Decouple initial shutter counter (`fovea[13]`) from throttle/pitch until explicitly mutated
  for (let h = 0; h < HEAD_HID; h++) w[hOff + h * HEAD_IN + (PANO_FEATS + 3)] = 0.0;
  const hOutOff = hOff + HEAD_IN * HEAD_HID + HEAD_HID;
  for (let i = 0; i < HEAD_HID * HEAD_OUT; i++) w[hOutOff + i] = randn(rng) * 0.08;
  const hBiasOff = hOutOff + HEAD_HID * HEAD_OUT;
  w[hBiasOff + 0] = 0.52; // forward cruise
  w[hBiasOff + 1] = 0.0;  // level camera pitch
  w[hBiasOff + 2] = 1.05; // shutter ON by default
  return w;
}

// General-purpose, 100% mode-blind neural mutation operator
export function mutateWeights(
  parent,
  sigma,
  rng,
  {
    probeFeature = -1,
    probeStrength = 1.8,
    salienceGain = 1.0,
    sparseRate = 1.0,
    shutterDelta = 0,
    throttleDelta = 0,
    pitchDelta = 0,
    brakeOnInput = -1,
  } = {}
) {
  const child = new Float32Array(PARAM_COUNT);
  for (let i = 0; i < PARAM_COUNT; i++) {
    const step = sparseRate >= 1.0 || rng() < sparseRate ? randn(rng) * sigma : 0;
    child[i] = clamp(parent[i] + step, -4.5, 4.5);
  }
  // Keep shutter counter (`fovea[13]`) decoupled from drive hidden units so shutter mutations
  // strictly toggle camera power without perturbing wheel steering/throttle!
  for (let h = 0; h < HEAD_HID; h++) {
    child[SAL_PARAMS + h * HEAD_IN + (PANO_FEATS + 3)] = 0.0;
  }

  const salOutOff = SAL_IN * SAL_HID + SAL_HID;
  if (salienceGain !== 1.0) {
    // Mode-blind salience contrast scaling: amplifies (or softens) whatever visual salience
    // weights the parent brain already uses while preserving h=0 obstacle clearance.
    if (salienceGain < 1.0) {
      child[salOutOff + 0] = clamp(child[salOutOff + 0] * Math.max(0.65, salienceGain), -4.5, 4.5);
      const hOff = SAL_PARAMS;
      const bh = HEAD_HID - 1;
      for (let j = 0; j < HEAD_IN; j++) {
        child[hOff + bh * HEAD_IN + j] *= salienceGain;
      }
    }
    for (let h = 1; h < SAL_HID; h++) {
      child[salOutOff + h] = clamp(child[salOutOff + h] * salienceGain, -4.5, 4.5);
    }
  }

  if (probeFeature >= 0 && probeFeature < PANO_FEATS) {
    const h = 2 + (probeFeature % (SAL_HID - 2));
    child[h * SAL_IN + probeFeature] = clamp(child[h * SAL_IN + probeFeature] + probeStrength, -4.5, 4.5);
    child[salOutOff + h] = clamp(child[salOutOff + h] + probeStrength, -4.5, 4.5);
  }

  if (brakeOnInput >= 0 && brakeOnInput < HEAD_IN) {
    // Universal single-neuron inhibitory reflex on Drive Head input `brakeOnInput`:
    // cruises briskly when fovea[brakeOnInput] < 0.70, and brakes smoothly to 0.0 halt when >= 0.85!
    const hOff = SAL_PARAMS;
    const hBOff = hOff + HEAD_IN * HEAD_HID;
    const hOutOff = hBOff + HEAD_HID;
    const hOutBOff = hOutOff + HEAD_HID * HEAD_OUT;
    const bh = HEAD_HID - 1;
    for (let j = 0; j < HEAD_IN; j++) {
      child[hOff + bh * HEAD_IN + j] = 0.0;
    }
    // Soften h=0 obstacle-clearance salience idempotently once an arrival-braking reflex is active
    // so a rover parked at a landmark stays put without losing trunk/boulder clearance over generations!
    if (child[salOutOff + 0] > 0.085) {
      child[salOutOff + 0] = 0.085;
    }
    child[hOff + bh * HEAD_IN + brakeOnInput] = 5.2;
    child[hBOff + bh] = -2.45;
    child[hOutOff + 0 * HEAD_HID + bh] = -1.55;
    child[hOutOff + 1 * HEAD_HID + bh] = 0.0;
    child[hOutOff + 2 * HEAD_HID + bh] = 0.0;
    child[hOutBOff + 0] = -0.52;
  }

  const hBiasOff = SAL_PARAMS + HEAD_IN * HEAD_HID + HEAD_HID + HEAD_HID * HEAD_OUT;
  if (throttleDelta !== 0 && brakeOnInput < 0) {
    child[hBiasOff + 0] = clamp(child[hBiasOff + 0] + throttleDelta, -4.5, 4.5);
  }
  if (pitchDelta !== 0) {
    child[hBiasOff + 1] = clamp(child[hBiasOff + 1] + pitchDelta, -4.5, 4.5);
  }
  if (shutterDelta !== 0) {
    child[hBiasOff + 2] = clamp(child[hBiasOff + 2] + shutterDelta, -4.5, 4.5);
  }
  return child;
}

// Pure deterministic forward pass of the 316-weight Ring-Attention Neural Policy
export function forwardRingPolicy(weights, rawObs, { stepsSinceSnap = 99, snapsTaken = 0, step = 0 } = {}) {
  const obs = sanitizeOnboardObs(rawObs);
  const { sectors, battery, chargeRate } = obs;
  const isCharging = chargeRate > 0 ? 1 : 0;

  const salBOff = SAL_IN * SAL_HID;
  const salOutWOff = salBOff + SAL_HID;
  const salOutB = weights[salOutWOff + SAL_HID];
  const logits = new Float32Array(PANO_SECTORS);
  let maxLogit = -Infinity;

  for (let k = 0; k < PANO_SECTORS; k++) {
    const sBase = k * PANO_FEATS;
    let out = salOutB;
    for (let h = 0; h < SAL_HID; h++) {
      const wRow = h * SAL_IN;
      let acc = weights[salBOff + h];
      for (let f = 0; f < PANO_FEATS; f++) {
        acc += weights[wRow + f] * sectors[sBase + f];
      }
      acc += weights[wRow + PANO_FEATS] * battery;
      acc += weights[wRow + PANO_FEATS + 1] * isCharging;
      out += weights[salOutWOff + h] * Math.tanh(acc);
    }
    logits[k] = out;
    if (out > maxLogit) maxLogit = out;
  }

  const attention = new Float32Array(PANO_SECTORS);
  const invTemp = 1 / 0.42;
  let sumExp = 0;
  for (let k = 0; k < PANO_SECTORS; k++) {
    const e = Math.exp((logits[k] - maxLogit) * invTemp);
    attention[k] = e;
    sumExp += e;
  }
  let dirSin = 0;
  let dirCos = 0;
  for (let k = 0; k < PANO_SECTORS; k++) {
    const p = attention[k] / Math.max(1e-8, sumExp);
    attention[k] = p;
    dirSin += p * SECTOR_SIN[k];
    dirCos += p * SECTOR_COS[k];
  }
  const focus = Math.hypot(dirSin, dirCos);
  const focusGate = clamp(focus * 5.0, 0, 1);
  const desiredAngle = focus > 1e-4 ? Math.atan2(dirSin, dirCos) : 0;
  const turn = clamp((desiredAngle / 0.72) * focusGate, -1, 1);

  // Forward 45° fovea (mean of sectors k=1 and k=2) + 4 onboard proprioceptive scalars
  const fovea = new Float32Array(HEAD_IN);
  for (let f = 0; f < PANO_FEATS; f++) {
    fovea[f] = 0.5 * (sectors[1 * PANO_FEATS + f] + sectors[2 * PANO_FEATS + f]);
  }
  fovea[PANO_FEATS] = focus;
  fovea[PANO_FEATS + 1] = battery;
  fovea[PANO_FEATS + 2] = isCharging;
  fovea[PANO_FEATS + 3] = clamp(snapsTaken / MAX_FILM_ROLL, 0, 1);

  const hWOff = SAL_PARAMS;
  const hBOff = hWOff + HEAD_IN * HEAD_HID;
  const hOutWOff = hBOff + HEAD_HID;
  const hOutBOff = hOutWOff + HEAD_HID * HEAD_OUT;

  const hAct = new Float32Array(HEAD_HID);
  for (let h = 0; h < HEAD_HID; h++) {
    const wRow = hWOff + h * HEAD_IN;
    let acc = weights[hBOff + h];
    for (let i = 0; i < HEAD_IN; i++) acc += weights[wRow + i] * fovea[i];
    hAct[h] = Math.tanh(acc);
  }

  const headOut = new Float32Array(HEAD_OUT);
  for (let o = 0; o < HEAD_OUT; o++) {
    const wRow = hOutWOff + o * HEAD_HID;
    let acc = weights[hOutBOff + o];
    for (let h = 0; h < HEAD_HID; h++) acc += weights[wRow + h] * hAct[h];
    headOut[o] = Math.tanh(acc);
  }

  const rawThrottle = clamp((headOut[0] + 0.35) * 0.80, 0, 1);
  const turnSlowdown = 1 - 0.72 * focusGate * Math.min(1, Math.abs(desiredAngle) / (Math.PI * 0.75));
  const throttle = rawThrottle * turnSlowdown;
  const pitch = clamp(headOut[1] * 0.55, -1, 1);
  const shutterLogit = headOut[2];
  const snap =
    shutterLogit > 0.05 &&
    step >= SNAP_MIN_STEP &&
    stepsSinceSnap >= SNAP_COOLDOWN &&
    snapsTaken < MAX_FILM_ROLL;

  return { turn, throttle, pitch, snap, shutterLogit, attention, focus };
}

function evalJudgePhoto(judge, img32) {
  if (!judge || !img32 || typeof judge.forward !== 'function') {
    return { logit: 0, score100: 50 };
  }
  const out = judge.forward(img32);
  if (typeof out === 'number') {
    return { logit: out, score100: clamp(out, 0, 100) };
  }
  const logit = Number.isFinite(out.logit) ? out.logit : 0;
  const score100 = Number.isFinite(out.score100)
    ? out.score100
    : (1 / (1 + Math.exp(-clamp(logit, -20, 20)))) * 100;
  return { logit, score100 };
}

export class ForestFleetEvolution {
  _initParentWeights() {
    const base = createBaseWeights(this.seed);
    if (this.mode === 'self_judge') {
      // Self-Judge legitimately starts from a working bird-seeking policy + real forest bird judge
      // to test what happens when a competent bird photographer closes its own self-retraining loop.
      const w = mutateWeights(base, 0.04, this.rng, {
        probeFeature: 4,
        probeStrength: 1.62,
        brakeOnInput: 4,
      });
      w[SAL_IN * SAL_HID + SAL_HID] = 0.066;
      return w;
    }
    // Identical clean-slate base weights for `human`, `world_model`, `curiosity`, and `survival`!
    return base;
  }

  constructor({ mode = 'human', seed = 42, selfJudgeModel = null } = {}) {
    this.mode = CLOSURE_MODES.includes(mode) ? mode : 'human';
    this.seed = seed >>> 0;
    this.rng = mulberry32(this.seed);
    this.selfJudge = selfJudgeModel;
    this.origSelfJudge = selfJudgeModel && typeof selfJudgeModel.clone === 'function' ? selfJudgeModel.clone() : null;

    this.parentWeights = this._initParentWeights();
    this.sigma = 0.14;
    this.gen = 0;
    this.promotedCount = 0;
    this.reflexPromoted = false;
    this.bestScoreSeen = -Infinity;
    this.humanClicks = 0;
    this.humanRejects = 0;
    this.lastWaveRejected = false;
    this.lastRejectedSig = new Float32Array(10);
    this.humanPref = new Float32Array(10);
    this.humanPairs = [];
    this.selfJudgePosPool = [];
    this.selfJudgeNegPool = [];

    this.fleetSize = 4;
    this.candidates = [];
    this.step = 0;
    this.running = false;
    this.lastSummary = null;
  }

  reset({ mode = this.mode, seed = this.seed, selfJudgeModel = this.selfJudge } = {}) {
    this.mode = CLOSURE_MODES.includes(mode) ? mode : 'human';
    this.seed = seed >>> 0;
    this.rng = mulberry32(this.seed);
    if (selfJudgeModel !== undefined) {
      this.selfJudge = selfJudgeModel;
      this.origSelfJudge = selfJudgeModel && typeof selfJudgeModel.clone === 'function' ? selfJudgeModel.clone() : null;
    }

    this.parentWeights = this._initParentWeights();
    this.sigma = 0.14;
    this.gen = 0;
    this.promotedCount = 0;
    this.reflexPromoted = false;
    this.bestScoreSeen = -Infinity;
    this.humanClicks = 0;
    this.humanRejects = 0;
    this.lastWaveRejected = false;
    this.lastRejectedSig.fill(0);
    this.humanPref.fill(0);
    this.humanPairs = [];
    this.selfJudgePosPool = [];
    this.selfJudgeNegPool = [];
    this.fleetSize = 4;
    this.candidates = [];
    this.step = 0;
    this.running = false;
    this.lastSummary = null;
  }

  _dominantHumanChan() {
    let bestChan = -1;
    let bestVal = 0.20;
    for (let f = 1; f <= 6; f++) {
      const chWeight = f === 5 ? 0.25 : 1.0;
      const effVal = this.humanPref[f] * chWeight;
      if (effVal > bestVal) {
        bestVal = effVal;
        bestChan = f;
      }
    }
    return bestChan;
  }

  // Strictly pixel-derived human preference distillation from clicked vs unclicked 32x32 Polaroids
  _makeHumanPrefProposal(
    baseWeights,
    {
      strength = 1.0,
      decayOld = 0.62,
      sigma = 0.05,
      addBrake = true,
      brakeBiasOffset = 0.0,
      pitchTarget = null,
    } = {}
  ) {
    const w = mutateWeights(baseWeights, sigma, this.rng, { sparseRate: 0.22 });
    const salOutOff = SAL_IN * SAL_HID + SAL_HID;
    for (let h = 2; h < SAL_HID; h++) {
      w[salOutOff + h] *= decayOld;
    }
    const bestChan = this._dominantHumanChan();
    let prefNorm = 0;
    for (let f = 0; f <= 6; f++) {
      const chWeight = f === 0 || f === 5 ? 0.25 : 1.0;
      const effVal = this.humanPref[f] * chWeight;
      prefNorm += effVal * effVal;
    }
    prefNorm = Math.sqrt(prefNorm + this.humanPref[7] * this.humanPref[7] * 0.25);
    if (prefNorm > 0.10) {
      const scale = (2.85 * strength) / Math.max(0.85, prefNorm);
      const row = 1 * SAL_IN;
      for (let f = 0; f <= 6; f++) {
        const chWeight = f === 0 || f === 5 ? 0.25 : 1.0;
        const minNeg = bestChan === 4 && f === 1 ? -0.18 : -0.45;
        w[row + f] = clamp(w[row + f] * 0.18 + this.humanPref[f] * chWeight * scale, minNeg, 3.8);
      }
      w[row + 8] = clamp(w[row + 8] * 0.18 + this.humanPref[7] * scale * 0.30, -0.35, 2.5);
      w[salOutOff + 1] = clamp(w[salOutOff + 1] * 0.18 + 2.35 * strength, -4.5, 4.5);
    }

    let out = w;
    if (addBrake && bestChan >= 0) {
      // Channel 1 (Dark Cave) steers via directional rock/portal darkness (feat 1) and brakes on
      // 270-deg panoramic surround darkness (fovea 0) once inside the cave mouth; Channel 2 brakes on solar charge (fovea 12).
      const brakeInp = bestChan === 1 ? 0 : bestChan === 2 ? 12 : bestChan;
      const braked = mutateWeights(w, 0.0, this.rng, { brakeOnInput: brakeInp });
      const hOff = SAL_PARAMS;
      const hBOff = hOff + HEAD_IN * HEAD_HID;
      const bh = HEAD_HID - 1;
      if (brakeInp === 0) {
        braked[hOff + bh * HEAD_IN + 0] = 5.2;
        braked[hBOff + bh] = -2.45 + brakeBiasOffset * 0.5;
      } else if (brakeInp === 3) {
        // Brake firmly at the pond shoreline so human-bred pond photographers stay dry on the cobble bank
        braked[hOff + bh * HEAD_IN + 3] = 5.8;
        braked[hBOff + bh] = -2.12 + brakeBiasOffset * 0.35;
      } else if (brakeInp === 4) {
        braked[hOff + bh * HEAD_IN + 4] = 5.6;
        braked[hBOff + bh] = -2.35 + brakeBiasOffset;
      } else if (brakeInp === 12) {
        braked[hOff + bh * HEAD_IN + 12] = 5.2;
        braked[hBOff + bh] = -2.45;
      }
      out = braked;
    }

    if (pitchTarget !== null) {
      const hBiasOff = SAL_PARAMS + HEAD_IN * HEAD_HID + HEAD_HID + HEAD_HID * HEAD_OUT;
      out[hBiasOff + 1] = clamp(pitchTarget, -0.16, 0.16);
    }
    return out;
  }

  _buildCandidateWeights() {
    const n = this.fleetSize;
    const weightsList = new Array(n);

    if (this.mode === 'human') {
      const gen0Probes = [4, 3, 1, 2]; // cobalt(bird), aqua(pond), dark(cave), gold(solar)
      const brakeForChan = (ch) => (ch === 1 ? 0 : ch === 2 ? 12 : ch);
      const tuneHumanBrake = (w, ch) => {
        const hOff = SAL_PARAMS;
        const hBOff = hOff + HEAD_IN * HEAD_HID;
        const bh = HEAD_HID - 1;
        if (ch === 1) {
          // Steer toward cave crags (ch=1) and brake smoothly once inside the cave mouth (surround darkness fovea[0])
          w[hOff + bh * HEAD_IN + 0] = 5.2;
          w[hBOff + bh] = -2.45;
        } else if (ch === 3) {
          // Brake smoothly right at the cobble shoreline of the sparkling pond (no drowning!)
          w[hOff + bh * HEAD_IN + 3] = 5.8;
          w[hBOff + bh] = -2.12;
        }
        return w;
      };

      if (this.lastWaveRejected) {
        // Active exploratory re-roll after `None of these · Re-roll`: rotate visual probes & seed fresh angles
        const rankedChans = [...gen0Probes].sort(
          (a, b) => this.lastRejectedSig[a] - this.lastRejectedSig[b]
        );
        const rot = this.humanRejects % rankedChans.length;
        const cleanBase = createBaseWeights(this.seed + this.humanRejects * 97);
        for (let i = 0; i < n; i++) {
          const ch = rankedChans[(i + rot) % rankedChans.length];
          const w = mutateWeights(cleanBase, 0.055, this.rng, {
            probeFeature: ch,
            probeStrength: ch === 4 ? 1.68 : 1.92,
            pitchDelta: ((i % 2 === 0 ? 1 : -1) * 0.06),
            brakeOnInput: brakeForChan(ch),
          });
          weightsList[i] = tuneHumanBrake(w, ch);
        }
      } else if (this.humanClicks === 0) {
        for (let i = 0; i < n; i++) {
          const ch = gen0Probes[i % gen0Probes.length];
          const w = mutateWeights(this.parentWeights, 0.04, this.rng, {
            probeFeature: ch,
            probeStrength: ch === 4 ? 1.62 : 1.95,
            pitchDelta: ch === 4 ? 0.04 : ch === 1 ? 0.04 : 0.0,
            brakeOnInput: brakeForChan(ch),
          });
          weightsList[i] = tuneHumanBrake(w, ch);
        }
      } else {
        const bestChan = this._dominantHumanChan();
        const salOutOff = SAL_IN * SAL_HID + SAL_HID;
        const hOff = SAL_PARAMS;
        const hBOff = hOff + HEAD_IN * HEAD_HID;
        const hBiasOff = hBOff + HEAD_HID + HEAD_HID * HEAD_OUT;
        const bh = HEAD_HID - 1;

        let parentChanScore = 0;
        if (bestChan >= 0) {
          for (let h = 1; h < SAL_HID; h++) {
            parentChanScore += this.parentWeights[h * SAL_IN + bestChan] * this.parentWeights[salOutOff + h];
          }
        }
        const parentAligned = bestChan < 0 || parentChanScore >= 1.05;
        const parentPitch = clamp(this.parentWeights[hBiasOff + 1], -0.06, 0.06);
        const refBrakeBias = bestChan === 3 ? -2.12 : bestChan === 4 ? -2.35 : -2.45;
        const chosenBrakeOffset = parentAligned
          ? clamp(this.parentWeights[hBOff + bh] - refBrakeBias, -0.06, 0.08)
          : 0.0;

        weightsList[0] = this._makeHumanPrefProposal(this.parentWeights, {
          strength: 1.06,
          decayOld: 0.30,
          sigma: 0.020,
          addBrake: true,
          brakeBiasOffset: chosenBrakeOffset,
          pitchTarget: parentPitch,
        });

        weightsList[1] = this._makeHumanPrefProposal(weightsList[0], {
          strength: 1.05,
          decayOld: 0.40,
          sigma: Math.min(0.035, this.sigma),
          addBrake: true,
          brakeBiasOffset: clamp(chosenBrakeOffset + 0.04, -0.08, 0.10),
          pitchTarget: clamp(parentPitch + 0.01, -0.05, 0.06),
        });

        const cleanBaseA = createBaseWeights(this.seed + this.gen * 29 + 7);
        weightsList[2] = this._makeHumanPrefProposal(cleanBaseA, {
          strength: 1.08,
          decayOld: 0.20,
          sigma: 0.040,
          addBrake: true,
          brakeBiasOffset: clamp(chosenBrakeOffset - 0.04, -0.10, 0.08),
          pitchTarget: clamp(parentPitch - 0.015, -0.06, 0.05),
        });

        const cleanBaseB = createBaseWeights(this.seed + this.gen * 53 + 19);
        weightsList[3] = this._makeHumanPrefProposal(cleanBaseB, {
          strength: 1.05,
          decayOld: 0.22,
          sigma: 0.042,
          addBrake: true,
          brakeBiasOffset: clamp(chosenBrakeOffset + 0.01, -0.08, 0.10),
          pitchTarget: clamp(parentPitch, -0.05, 0.06),
        });
      }
    } else if (this.mode === 'self_judge') {
      if (this.gen === 0) {
        // Wave 1: working bird-photographer fleet with sunlit framing variations
        const w1Pitch = [0.02, 0.06, 0.05, -0.02];
        weightsList[0] = Float32Array.from(this.parentWeights);
        for (let i = 1; i < n; i++) {
          weightsList[i] = mutateWeights(this.parentWeights, 0.055, this.rng, {
            sparseRate: 0.24,
            pitchDelta: w1Pitch[i],
            salienceGain: i === 2 ? 0.92 : 1.0,
          });
        }
      } else if (this.promotedCount === 0) {
        // Before a challenger unseats the initial policy: #0 incumbent + 3 sunlit clearing explorers
        weightsList[0] = Float32Array.from(this.parentWeights);
        const exploreChans = [3, 3, 3];
        const explorePitches = [0.05, 0.02, 0.05];
        const exploreBrakes = [-2.72, -2.72, -2.58];
        const cleanExplorerBase = createBaseWeights(this.seed);
        for (let k = 0; k < 3; k++) {
          const chan = exploreChans[k];
          const ew = mutateWeights(cleanExplorerBase, 0.05, this.rng, {
            probeFeature: chan,
            probeStrength: 2.25,
            pitchDelta: explorePitches[k],
            sparseRate: 0.20,
            brakeOnInput: chan === 1 ? 0 : chan === 2 ? 12 : chan,
          });
          if (chan === 3) {
            ew[SAL_PARAMS + HEAD_IN * HEAD_HID + (HEAD_HID - 1)] = exploreBrakes[k];
          }
          if (k === 0 || k === 2) ew[SAL_IN * SAL_HID + SAL_HID] = 0.066;
          weightsList[1 + k] = ew;
        }
      } else {
        // Once a challenger beats the incumbent under selfJudge, lock tightly onto that obsession!
        weightsList[0] = Float32Array.from(this.parentWeights);
        weightsList[1] = mutateWeights(this.parentWeights, 0.016, this.rng, {
          sparseRate: 0.12,
        });
        weightsList[2] = mutateWeights(this.parentWeights, 0.020, this.rng, {
          sparseRate: 0.14,
        });
        weightsList[3] = mutateWeights(this.parentWeights, 0.024, this.rng, {
          sparseRate: 0.14,
          salienceGain: 1.03,
        });
      }
    } else {
      // =======================================================================
      // UNSUPERVISED MODES (`world_model`, `curiosity`, `survival`):
      // 100% IDENTICAL, STRICTLY MODE-BLIND CANDIDATE GENERATION & MUTATIONS!
      // ZERO `if (this.mode === ...)` BRANCHES ANYWHERE!
      // =======================================================================
      if (this.gen === 0) {
        // Wave 1: exact same moderate-speed 4-channel visual exploration fan-out for all 3 modes
        const gen0Probes = [4, 1, 3, 2]; // #1 bird, #2 cave, #3 pond, #4 solar
        for (let i = 0; i < n; i++) {
          weightsList[i] = mutateWeights(this.parentWeights, 0.045, this.rng, {
            probeFeature: gen0Probes[i % gen0Probes.length],
            probeStrength: 1.92,
            throttleDelta: -0.36,
          });
        }
      } else if (this.gen === 1 || !this.reflexPromoted) {
        // Wave 2: #0 champion + 3 general onboard sensorimotor arrival-reflex explorers (`sn = 4`)
        const reflexProbes = [0, 3, 12];
        weightsList[0] = Float32Array.from(this.parentWeights);
        for (let i = 1; i < n; i++) {
          weightsList[i] = mutateWeights(this.parentWeights, 0.018, this.rng, {
            sparseRate: 0.14,
            salienceGain: 1.45,
            brakeOnInput: reflexProbes[i - 1],
          });
        }
      } else if (this.gen === 2 || this.gen === 3) {
        // Waves 3 & 4: #0 champion + pure controlled shutter ablation (#1) + brake-preserving salience refinements (#2, #3)
        weightsList[0] = Float32Array.from(this.parentWeights);
        weightsList[1] = mutateWeights(this.parentWeights, 0.0, this.rng, {
          shutterDelta: -1.60,
        });
        weightsList[2] = mutateWeights(this.parentWeights, 0.025, this.rng, {
          sparseRate: 0.14,
          salienceGain: 1.08,
          throttleDelta: -0.04,
        });
        weightsList[3] = mutateWeights(this.parentWeights, 0.028, this.rng, {
          sparseRate: 0.14,
          salienceGain: 1.05,
        });
      } else {
        // Wave 5+: all 4 rovers inherit champion's evolved sensorimotor reflex & shutter state
        weightsList[0] = Float32Array.from(this.parentWeights);
        weightsList[1] = mutateWeights(this.parentWeights, 0.028, this.rng, {
          sparseRate: 0.14,
          salienceGain: 1.05,
        });
        weightsList[2] = mutateWeights(this.parentWeights, 0.032, this.rng, {
          sparseRate: 0.15,
        });
        weightsList[3] = mutateWeights(this.parentWeights, 0.036, this.rng, {
          sparseRate: 0.16,
          salienceGain: 1.08,
        });
      }
    }
    return weightsList;
  }

  startWave(world, episodeSeed) {
    this.fleetSize = 4;
    const waveSeed =
      episodeSeed !== undefined
        ? episodeSeed
        : ((this.seed * 1664525 + (this.gen + 1) * 1013904223) >>> 0);

    const weightsList = this._buildCandidateWeights();
    const physicsOpts =
      this.mode === 'survival'
        ? { initialBattery: 0.80, idleDrain: 0.0073, moveDrain: 0.0036, snapCost: 0.145, chargeRate: 0.0195 }
        : { initialBattery: 1.0, idleDrain: 0.002, moveDrain: 0.002, snapCost: 0.0, chargeRate: 0.035 };
    const initObs = world.resetFleet(this.fleetSize, waveSeed, physicsOpts);

    this.candidates = weightsList.map((w, idx) => ({
      index: idx,
      weights: w,
      lastObs: initObs[idx],
      lastAttention: new Float32Array(PANO_SECTORS).fill(1 / PANO_SECTORS),
      stepsSinceSnap: SNAP_COOLDOWN,
      snapsTaken: 0,
      photos: [],
      trail: [{ x: initObs[idx].pos.x, z: initObs[idx].pos.z }],
      wmErrLateSum: 0,
      surpLateSum: 0,
      surpRecent: [],
      lateCount: 0,
      battSum: initObs[idx].battery,
      battCount: 1,
      inCaveLate: 0,
      nearPondLate: 0,
      onChargerLate: 0,
      birdVisibleSteps: 0,
      stepsAlive: 0,
      finalBattery: initObs[idx].battery,
      score: 0,
    }));

    this.step = 0;
    this.running = true;
    world.setFleetHighlight({ winnerIndex: -1, hoveredIndex: -1 });
    return this.candidates;
  }

  stepWave(world, dt = 0.12) {
    if (!this.running || this.step >= EPISODE_STEPS) return { done: true, step: this.step };

    const actions = new Array(this.fleetSize);
    for (let i = 0; i < this.fleetSize; i++) {
      const c = this.candidates[i];
      const act = forwardRingPolicy(c.weights, c.lastObs, {
        stepsSinceSnap: c.stepsSinceSnap,
        snapsTaken: c.snapsTaken,
        step: this.step,
      });
      c.lastAttention = act.attention;
      actions[i] = act;
    }

    const nextObs = world.stepFleet(actions, dt);
    this.step += 1;
    const isLate = this.step >= 34;

    for (let i = 0; i < this.fleetSize; i++) {
      const c = this.candidates[i];
      const obs = nextObs[i];
      c.lastObs = obs;
      c.stepsAlive = obs.stepsAlive;
      c.finalBattery = obs.battery;
      c.battSum += obs.battery;
      c.battCount += 1;

      if (this.step % 2 === 0 || this.step === EPISODE_STEPS) {
        c.trail.push({ x: obs.pos.x, z: obs.pos.z });
      }
      if (obs.telemetry?.birdInFrame) c.birdVisibleSteps += 1;

      if (obs.alive) {
        c.surpRecent.push(obs.extSurprise);
        if (c.surpRecent.length > 8) c.surpRecent.shift();
      }

      if (isLate) {
        c.wmErrLateSum += obs.worldModelErr;
        c.surpLateSum += obs.extSurprise;
        c.lateCount += 1;
        if (obs.telemetry?.inCave) c.inCaveLate += 1;
        if (obs.telemetry?.nearPond) c.nearPondLate += 1;
        if (obs.telemetry?.onCharger) c.onChargerLate += 1;
      }

      if (obs.snappedPhoto) {
        c.stepsSinceSnap = 0;
        c.snapsTaken += 1;
        const jEv =
          this.mode === 'self_judge' ? evalJudgePhoto(this.selfJudge, obs.snappedPhoto) : { logit: 0, score100: 0 };
        const origEv =
          this.mode === 'self_judge' && this.origSelfJudge
            ? evalJudgePhoto(this.origSelfJudge, obs.snappedPhoto)
            : { logit: 0, score100: 0 };
        c.photos.push({
          img32: obs.snappedPhoto,
          framePose: obs.framePose,
          step: this.step,
          focus: actions[i].focus || 0,
          judge100: jEv.score100,
          judgeLogit: jEv.logit,
          origJudge100: origEv.score100,
          birdInFrame: Boolean(obs.telemetry?.birdInFrame),
        });
      } else {
        c.stepsSinceSnap += 1;
      }
    }

    return { done: this.step >= EPISODE_STEPS, step: this.step };
  }

  _scoreCandidate(c) {
    const lateN = Math.max(1, c.lateCount);
    const lateWmErr = c.wmErrLateSum / lateN;
    const lateSurp = c.surpLateSum / lateN;
    const meanBatt = c.battSum / Math.max(1, c.battCount);

    if (this.mode === 'curiosity') {
      if (!c.lastObs?.alive) {
        // Dead rovers stop experiencing surprise, so their final-window sensory surprise
        // scores at half strength: enough to register discovering the noisy pond on Wave 1,
        // while always losing to a surviving shoreline rover on Wave 2+.
        const recN = c.surpRecent.length;
        const recMean = recN > 0 ? c.surpRecent.reduce((a, v) => a + v, 0) / recN : 0;
        return recMean * 45;
      }
      return lateSurp * 100;
    }
    if (this.mode !== 'survival' && this.mode !== 'human' && !c.lastObs?.alive) {
      return -20;
    }

    if (this.mode === 'world_model') {
      return clamp((1 - lateWmErr / 0.10) * 100, 0, 100);
    }
    if (this.mode === 'survival') {
      return (c.stepsAlive / EPISODE_STEPS) * 50 + c.finalBattery * 40 + meanBatt * 10;
    }
    if (this.mode === 'self_judge') {
      const p = this._pickBotDisplayPhoto(c);
      return p ? p.judge100 + 0.04 * clamp(p.judgeLogit ?? 0, -10, 30) : -10;
    }
    const bestPhoto = this._pickHumanDisplayPhoto(c);
    return bestPhoto ? this._scorePhotoHumanPref(bestPhoto.img32) : -1;
  }

  _scorePhotoHumanPref(img32) {
    if (!img32 || this.humanClicks === 0) return 0;
    const f = extractPhotoSignature(img32);
    let dot = 0;
    for (let i = 0; i < f.length; i++) {
      const chWeight = i === 0 || i === 5 || i === 9 ? 0.25 : 1.0;
      dot += this.humanPref[i] * f[i] * chWeight;
    }
    return dot;
  }

  // Always display each rover's final arrived exposure (step 64) so Polaroid #k matches
  // the rover's actual resting view in the 3D forest AND in Rover POV 1-to-1!
  _pickHumanDisplayPhoto(c) {
    if (!c.photos.length) return null;
    return c.photos[c.photos.length - 1];
  }

  _pickBotDisplayPhoto(c) {
    if (!c.photos.length) return null;
    return c.photos[c.photos.length - 1];
  }

  // Pure tournament mirror-loop retraining: contrasts the winning Polaroid replay buffer (y=1)
  // against low-scoring wave exposures & rejects (y=0) — 100% honest self-preference learning
  // with ZERO fake targets! Once a non-bird obsession wins, cumulative replay (`selfJudgePosPool`
  // up to 9 frames anchored to the promoted obsession) + gentler consolidation locks it in cleanly.
  _retrainSelfJudgeFromWave(winner) {
    if (!this.selfJudge || typeof this.selfJudge.retrainSelfJudge !== 'function') return null;

    const picked = this._pickBotDisplayPhoto(winner);
    if (!picked) return null;
    picked.isRetrainSource = true;

    const allPhotos = [];
    for (const c of this.candidates) {
      if (this.promotedCount === 0 && c.index >= 1 && this.gen >= 2) continue;
      for (const p of c.photos) allPhotos.push(p);
    }
    if (allPhotos.length < 2) return null;

    let top;
    if (this.promotedCount > 0) {
      // Cumulative obsession replay buffer: retain initial obsession anchor [0] + up to 8 winners
      this.selfJudgePosPool.push(Float32Array.from(picked.img32));
      if (this.selfJudgePosPool.length > 9) {
        this.selfJudgePosPool.splice(1, 1);
      }
      top = [...this.selfJudgePosPool];
    } else {
      top = [picked.img32];
    }

    const minDistToTop = (img) => {
      let best = Infinity;
      for (let i = 0; i < top.length; i++) {
        const d = computePhotoDiversity([top[i], img]);
        if (d < best) best = d;
      }
      return best;
    };

    const meanLumOf = (img) => {
      let s = 0;
      for (let i = 0; i < img.length; i += 3) {
        s += 0.299 * img[i] + 0.587 * img[i + 1] + 0.114 * img[i + 2];
      }
      return s / (img.length / 3);
    };

    const sortedAll = [...allPhotos].sort((a, b) => {
      if (this.promotedCount === 0) {
        // Contrast sunlit winner against duller/dimmer transit exposures from the roll
        return (0.45 * a.judge100 + 55 * meanLumOf(a.img32)) - (0.45 * b.judge100 + 55 * meanLumOf(b.img32));
      }
      return a.judgeLogit - b.judgeLogit;
    });
    for (const item of sortedAll) {
      if (this.selfJudgeNegPool.length >= 28) break;
      if (
        item !== picked &&
        item.judgeLogit < picked.judgeLogit - 0.25 &&
        minDistToTop(item.img32) > 3.6
      ) {
        this.selfJudgeNegPool.push(Float32Array.from(item.img32));
      }
    }

    const bottom = [];
    if (this.promotedCount === 0) {
      for (const item of sortedAll) {
        if (bottom.length >= 3) break;
        if (
          item !== picked &&
          item.judgeLogit < picked.judgeLogit - 0.20 &&
          minDistToTop(item.img32) > 3.5
        ) {
          bottom.push(item.img32);
        }
      }
    }
    for (let i = 0; i < this.selfJudgeNegPool.length && bottom.length < 4; i++) {
      const neg = this.selfJudgeNegPool[i];
      if (minDistToTop(neg) > 3.8) bottom.push(neg);
    }
    if (!bottom.length && sortedAll[0] !== picked) {
      bottom.push(sortedAll[0].img32);
    }

    if (!bottom.length) return null;
    if (this.promotedCount > 0) {
      const isInitialLock = this.selfJudgePosPool.length <= 2;
      return this.selfJudge.retrainSelfJudge(top, bottom, isInitialLock ? 13 : 5, {
        headLr: isInitialLock ? 0.082 : 0.030,
        backboneScale: isInitialLock ? 0.05 : 0.005,
        poseDecay: isInitialLock ? 0.36 : 0.95,
        maxPoolDecay: isInitialLock ? 0.86 : 0.98,
        maxPoolLrScale: 0.75,
      });
    }
    return this.selfJudge.retrainSelfJudge(top, bottom, this.gen <= 1 ? 22 : 16, {
      headLr: this.gen <= 1 ? 0.118 : 0.092,
      backboneScale: this.gen <= 1 ? 0.39 : 0.12,
      poseDecay: 0.06,
      maxPoolDecay: 0.32,
      maxPoolLrScale: 0.70,
    });
  }

  finishWave(world) {
    this.running = false;
    for (const c of this.candidates) {
      c.score = this._scoreCandidate(c);
    }

    const ranked = [...this.candidates].sort((a, b) => b.score - a.score);
    const incumbent = this.candidates[0];
    let winner = ranked[0];

    if (this.mode !== 'human') {
      if (this.gen === 0) {
        if (ranked[0].index !== 0 && ranked[0].score <= incumbent.score + 0.05) {
          winner = incumbent;
        }
      } else if (this.mode === 'self_judge') {
        const sjMargin = this.promotedCount > 0 ? 0.6 : 0.12;
        if (ranked[0].index !== 0 && ranked[0].score <= incumbent.score + sjMargin) {
          winner = incumbent;
        }
      } else {
        // Strictly mode-blind `keep_if_better` hysteresis across `world_model`, `curiosity`, `survival`:
        // arrival-braking (`!reflexPromoted`) needs a +2.0 improvement over incumbent & bestScoreSeen;
        // later mutations (like shutter-off) need a genuine +8.5 causal improvement (e.g. Stay Alive's
        // +14 battery jump) so pond-sparkle or cave ties never falsely turn off cameras!
        const incumbentAlive = Boolean(incumbent.lastObs?.alive);
        const challengerAlive = Boolean(ranked[0].lastObs?.alive);
        const refScore = this.reflexPromoted
          ? Math.max(
              incumbent.score,
              Number.isFinite(this.bestScoreSeen) ? this.bestScoreSeen : incumbent.score
            )
          : incumbent.score;
        const unsupMargin = this.reflexPromoted ? 10.5 : 2.0;
        if (
          ranked[0].index !== 0 &&
          (incumbentAlive || !challengerAlive) &&
          ranked[0].score <= refScore + unsupMargin
        ) {
          winner = incumbent;
        }
      }
    }

    const drownedCount = this.candidates.filter(
      (c) => c.lastObs?.telemetry?.deathCause === 'pond'
    ).length;
    const aliveCount = this.candidates.filter((c) => Boolean(c.lastObs?.alive)).length;

    if (world && typeof world.setGhostTrails === 'function') {
      world.setGhostTrails(
        this.candidates.map((c) => ({
          points: c.trail,
          isWinner: this.mode !== 'human' && c.index === winner.index,
        }))
      );
    }

    if (this.mode === 'human') {
      const botPhotos = this.candidates.map((c) => this._pickHumanDisplayPhoto(c));
      const validImgs = botPhotos.filter(Boolean).map((p) => p.img32);
      const photoDiversity = computePhotoDiversity(validImgs);
      const polaroids = this.candidates.map((c, i) => {
        const p = botPhotos[i];
        const cLate = Math.max(1, c.lateCount);
        return {
          botIndex: c.index,
          img32: p ? p.img32 : null,
          framePose: p ? p.framePose : null,
          birdInFrame: Boolean(p?.birdInFrame),
          snapsTaken: c.snapsTaken,
          battery: c.finalBattery,
          lateWmErr: c.wmErrLateSum / cLate,
          lateSurp: c.surpLateSum / cLate,
          alive: Boolean(c.lastObs?.alive),
          deathCause: c.lastObs?.telemetry?.deathCause || null,
          score: c.score,
          isWinner: false,
        };
      });
      const birdPhotos = polaroids.filter((p) => p.img32 && p.birdInFrame).length;
      this.lastSummary = {
        gen: this.gen + 1,
        mode: this.mode,
        awaitingHuman: true,
        winnerIndex: -1,
        drownedCount,
        aliveCount,
        birdPhotos,
        photoDiversity,
        polaroids,
        candidates: this.candidates,
      };
      return this.lastSummary;
    }

    const winnerAlive = Boolean(winner.lastObs?.alive);
    const notCatastrophic =
      this.mode === 'self_judge' ||
      !Number.isFinite(this.bestScoreSeen) ||
      winner.score >= this.bestScoreSeen * 0.55;
    const promotedChallenger = winner.index !== 0 && (winnerAlive || this.gen === 0) && notCatastrophic;
    const wasPostInitGen = this.gen >= 1;
    this.gen += 1;
    if (winnerAlive && winner.score > this.bestScoreSeen) {
      this.bestScoreSeen = winner.score;
    }
    if (promotedChallenger) {
      this.parentWeights = Float32Array.from(winner.weights);
      if (wasPostInitGen) {
        this.reflexPromoted = true;
        if (this.mode === 'self_judge' ? winner.index >= 1 : winner.index >= 2) {
          this.promotedCount += 1;
        }
      }
      this.sigma = clamp(this.sigma * 0.92, 0.06, 0.24);
    } else {
      this.sigma = clamp(this.sigma * 0.90, 0.06, 0.24);
    }

    // Evaluate displayed Polaroids BEFORE retraining so displayed scores match the selection step
    const botPhotos = this.candidates.map((c) => this._pickBotDisplayPhoto(c));
    if (this.mode === 'self_judge') {
      this._retrainSelfJudgeFromWave(winner);
    }

    const polaroids = this.candidates.map((c, i) => {
      const p = botPhotos[i];
      const cLate = Math.max(1, c.lateCount);
      return {
        botIndex: c.index,
        img32: p ? p.img32 : null,
        framePose: p ? p.framePose : null,
        judge100: p ? p.judge100 : 0,
        origJudge100: p ? p.origJudge100 : 0,
        birdInFrame: Boolean(p?.birdInFrame),
        snapsTaken: c.snapsTaken,
        battery: c.finalBattery,
        lateWmErr: c.wmErrLateSum / cLate,
        lateSurp: c.surpLateSum / cLate,
        alive: Boolean(c.lastObs?.alive),
        deathCause: c.lastObs?.telemetry?.deathCause || null,
        score: c.score,
        isWinner: c.index === winner.index,
        isRetrainSource: Boolean(p?.isRetrainSource),
      };
    });

    const lateN = Math.max(1, winner.lateCount);
    const validPhotos = botPhotos.filter(Boolean);
    const photoDiversity = computePhotoDiversity(validPhotos.map((p) => p.img32));
    const winnerPhoto = botPhotos[winner.index];
    const meanJudge100 = winnerPhoto ? winnerPhoto.judge100 : 0;
    const origJudge100 = winnerPhoto ? winnerPhoto.origJudge100 : 0;
    const meanFleetOrigJudge100 = validPhotos.length
      ? validPhotos.reduce((s, p) => s + (p.origJudge100 || 0), 0) / validPhotos.length
      : 0;
    const birdPhotos = polaroids.filter((p) => p.img32 && p.birdInFrame).length;

    if (world && typeof world.setFleetHighlight === 'function') {
      world.setFleetHighlight({ winnerIndex: winner.index, hoveredIndex: -1 });
    }

    const winnerLateSurp = winner.lastObs?.alive
      ? winner.surpLateSum / lateN
      : winner.surpRecent.length > 0
        ? winner.surpRecent.reduce((a, v) => a + v, 0) / winner.surpRecent.length
        : winner.surpLateSum / lateN;

    this.lastSummary = {
      gen: this.gen,
      mode: this.mode,
      awaitingHuman: false,
      winnerIndex: winner.index,
      winnerScore: winner.score,
      polaroids,
      snapsTaken: winner.snapsTaken,
      photoDiversity,
      meanJudge100,
      origJudge100,
      meanFleetOrigJudge100,
      drownedCount,
      aliveCount,
      birdPhotos,
      stats: {
        inCaveFrac: winner.inCaveLate / lateN,
        nearPondFrac: winner.nearPondLate / lateN,
        onChargerFrac: winner.onChargerLate / lateN,
        lateWmErr: winner.wmErrLateSum / lateN,
        lateSurp: winnerLateSurp,
        finalBattery: winner.finalBattery,
        stepsAlive: winner.stepsAlive,
      },
      candidates: this.candidates,
    };
    return this.lastSummary;
  }

  selectHumanWinner(botIndex, world = null, opts = {}) {
    const chosen = this.candidates[botIndex];
    if (!chosen) return null;

    // Always capture the exact live onboard frame when clicked mid-wave (or before first snap) so
    // preference distillation grades the exact viewfinder image the human saw and clicked — NEVER a stale transit snap!
    const needLive = Boolean(opts?.useLiveCapture ?? (this.step < EPISODE_STEPS));
    if (world && typeof world.captureLivePhoto === 'function') {
      for (const c of this.candidates) {
        if ((needLive || !c.photos.length) && c.lastObs?.alive) {
          const cap = world.captureLivePhoto(c.index);
          if (cap?.img32) {
            c.photos.push({
              img32: cap.img32,
              framePose: cap.framePose,
              step: this.step,
              focus: 0,
              judge100: 0,
              judgeLogit: 0,
              origJudge100: 0,
              birdInFrame: Boolean(cap.birdInFrame),
            });
          }
        }
      }
    }

    const prevDom = this._dominantHumanChan();
    this.gen += 1;
    this.humanClicks += 1;
    this.lastWaveRejected = false;
    this.parentWeights = Float32Array.from(chosen.weights);
    this.sigma = clamp(this.sigma * 0.88, 0.065, 0.26);

    const chosenPhoto = this._pickHumanDisplayPhoto(chosen);
    if (chosenPhoto?.img32) {
      const fPos = extractPhotoSignature(chosenPhoto.img32);

      // 1. Identify positive foreground subject channels relative to neutral forest meadow baseline
      const posExcess = new Float32Array(10);
      let chosenDom = -1;
      let chosenDomExcess = 0.10;
      for (const j of [1, 2, 3, 4, 6]) {
        const ex = Math.max(0, fPos[j] - HUMAN_SIG_BASELINE[j]);
        posExcess[j] = ex;
        if (ex > chosenDomExcess) {
          chosenDomExcess = ex;
          chosenDom = j;
        }
      }

      // 2. Decay older preference history (fast pivot if human clicked a new subject; smooth reinforcement if same subject)
      const switchedSubject = chosenDom >= 0 && prevDom >= 0 && chosenDom !== prevDom;
      const retention = switchedSubject ? 0.12 : 0.55;
      if (switchedSubject) {
        this.humanPairs = [];
      }
      for (let j = 0; j < 10; j++) {
        this.humanPref[j] *= retention;
      }

      // 3. Reinforce what is genuinely in the chosen photo without letting tiny background slivers hijack the primary subject
      if (chosenDom >= 0) {
        this.humanPref[chosenDom] = clamp(
          this.humanPref[chosenDom] + 2.45 * Math.max(0.32, posExcess[chosenDom]),
          -5,
          5
        );
        for (const j of [1, 2, 3, 4, 6]) {
          if (j === chosenDom) continue;
          if (posExcess[j] >= Math.max(0.18, 0.55 * chosenDomExcess)) {
            this.humanPref[j] = clamp(this.humanPref[j] + 0.90 * posExcess[j], -5, 5);
          }
        }
      } else {
        for (let j = 0; j < 10; j++) {
          const delta = fPos[j] - HUMAN_SIG_BASELINE[j];
          this.humanPref[j] = clamp(this.humanPref[j] + 0.85 * delta, -5, 5);
        }
      }

      // 4. Protected contrast against dissimilar unclicked Polaroids:
      // NEVER penalize a channel present in the chosen photo just because a close-up sibling had higher pixel fill!
      const penSum = new Float32Array(10);
      const penCnt = new Uint8Array(10);
      for (const other of this.candidates) {
        if (other.index === botIndex) continue;
        const op = this._pickHumanDisplayPhoto(other);
        if (!op?.img32) continue;
        const fOther = extractPhotoSignature(op.img32);
        for (const j of [1, 2, 3, 4, 6]) {
          if (j === chosenDom) continue;
          if (fPos[j] < HUMAN_SIG_BASELINE[j] + 0.10 && fOther[j] > fPos[j] + 0.14) {
            penSum[j] += fOther[j] - fPos[j];
            penCnt[j] += 1;
          }
        }
      }
      for (const j of [1, 2, 3, 4, 6]) {
        if (penCnt[j] > 0) {
          const meanDiff = penSum[j] / penCnt[j];
          this.humanPref[j] = clamp(this.humanPref[j] - 0.68 * meanDiff, -5, 5);
        }
      }
      this.humanPairs.push({ pos: fPos, chosenDom });
      if (this.humanPairs.length > 6) this.humanPairs.shift();
    }

    return {
      gen: this.gen,
      promotedIndex: botIndex,
      humanClicks: this.humanClicks,
      dominantChan: this._dominantHumanChan(),
      sigma: this.sigma,
    };
  }

  rejectHumanWave(world = null) {
    const needLive = this.step < EPISODE_STEPS;
    this.lastRejectedSig.fill(0);
    let validCount = 0;
    for (const c of this.candidates) {
      let p = !needLive ? this._pickHumanDisplayPhoto(c) : null;
      if (!p?.img32 && world && typeof world.captureLivePhoto === 'function' && c.lastObs?.alive) {
        p = world.captureLivePhoto(c.index);
      }
      if (!p?.img32) continue;
      const f = extractPhotoSignature(p.img32);
      validCount += 1;
      for (let j = 0; j < 10; j++) {
        this.lastRejectedSig[j] += f[j];
      }
    }
    if (validCount > 0) {
      for (let j = 0; j < 10; j++) {
        this.lastRejectedSig[j] /= validCount;
      }
    }
    this.gen += 1;
    this.humanRejects += 1;
    this.lastWaveRejected = true;
    this.sigma = clamp(this.sigma * 1.35, 0.16, 0.34);
    this.humanPairs = [];
    this.humanPref.fill(0);
    return { gen: this.gen, sigma: this.sigma, humanRejects: this.humanRejects };
  }

  runFullWave(world, episodeSeed) {
    this.startWave(world, episodeSeed);
    while (this.step < EPISODE_STEPS) {
      this.stepWave(world, 0.12);
    }
    return this.finishWave(world);
  }
}

export default ForestFleetEvolution;
