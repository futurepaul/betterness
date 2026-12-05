import { initExhibitShell } from '../src/shared/shell.js';

initExhibitShell();

const TRUE_PLATE = '7K9·482';
const PLAUSIBLE_PLATES = [
  'B8Q·109',
  '3X2·940',
  'M4R·711',
  '9P0·228',
  '7K9·482',
  '5H3·864',
];
const SHANNON_CUTOFF_BITS = 8.5; // > 8.5 bits: unique recovery; <= 8.5 bits: flicks through competing plates
const FLICKER_INTERVAL_MS = 650;

// Internal optical PSF buffer (PW x PH), drawn smoothly onto 960x440 display canvas
const PW = 480;
const PH = 220;

const sensorCanvas = document.getElementById('sensor-canvas');
const sensorCtx = sensorCanvas.getContext('2d');
const predictedCanvas = document.getElementById('predicted-canvas');
const predictedCtx = predictedCanvas.getContext('2d');

const panePredicted = document.getElementById('pane-predicted');
const sensorBadge = document.getElementById('sensor-badge');
const sensorSub = document.getElementById('sensor-sub');
const predictedBadge = document.getElementById('predicted-badge');
const predictedSub = document.getElementById('predicted-sub');
const readoutEl = document.getElementById('readout-line');
const fidelitySlider = document.getElementById('fidelity-slider');
const cutoffNotch = document.getElementById('cutoff-notch');

// Zero-dependency inline iframe visibility pause/resume controller
const urlParams = new URLSearchParams(window.location.search);
const IS_EMBED = urlParams.get('embed') === '1';
let isEmbedVisible = IS_EMBED
  ? urlParams.get('visible') !== '0' && urlParams.get('paused') !== '1'
  : true;

function makeBuffer(w = PW, h = PH) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

const rawBuffer = makeBuffer(PW, PH);
const cleanTempBuffer = makeBuffer(PW, PH);

// Slider s in [0..16] (step 0.1) maps smoothly left-to-right to bits = 20.0 - s
let currentBits = 14.0;
let plausibleIndex = 0;
let activeOutputPlate = TRUE_PLATE;
let flickerTimerId = null;
let flickerStepCount = 0;
let wasBelowCutoff = false;

// Fixed deterministic optical grain field so dragging the slider is continuous & shimmer-free
function mulberry32(seed) {
  let t = seed >>> 0;
  return function () {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

const BASE_GRAIN = (() => {
  const rng = mulberry32(1337);
  const arr = new Float32Array(PW * PH);
  for (let i = 0; i < arr.length; i++) {
    arr[i] = rng() + rng() - 1; // triangular zero-mean in [-1, 1]
  }
  return arr;
})();

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

/**
 * Renders a crisp monochrome stamped license plate onto `ctx` at `scale` (1 = 480x220, 2 = 960x440).
 */
function renderCleanPlate(ctx, code, scale = 1) {
  const W = PW * scale;
  const H = PH * scale;

  ctx.save();
  ctx.clearRect(0, 0, W, H);
  ctx.scale(scale, scale);

  ctx.fillStyle = '#12151B';
  ctx.fillRect(0, 0, PW, PH);

  const mx = 28;
  const my = 18;
  const mw = PW - mx * 2;
  const mh = PH - my * 2;

  ctx.fillStyle = '#DDD8CE';
  roundRect(ctx, mx, my, mw, mh, 14);
  ctx.fill();

  ctx.strokeStyle = '#252932';
  ctx.lineWidth = 3.5;
  roundRect(ctx, mx + 9, my + 9, mw - 18, mh - 18, 9);
  ctx.stroke();

  const bolts = [
    [mx + 26, my + 24],
    [mx + mw - 26, my + 24],
    [mx + 26, my + mh - 24],
    [mx + mw - 26, my + mh - 24],
  ];
  ctx.fillStyle = '#2A2E37';
  for (const [bx, by] of bolts) {
    ctx.beginPath();
    ctx.arc(bx, by, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = '#2A2F3A';
  ctx.font = '700 13px "JetBrains Mono", ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText('NORTHERN  ·  FIELD  05', PW / 2, my + 18);

  ctx.fillStyle = '#14171E';
  ctx.font = '700 76px "JetBrains Mono", ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(code, PW / 2, PH / 2 + 10);

  ctx.restore();
}

function extractLuminance(canvas) {
  const cctx = canvas.getContext('2d', { willReadFrequently: true });
  const data = cctx.getImageData(0, 0, PW, PH).data;
  const luma = new Float32Array(PW * PH);
  for (let i = 0; i < luma.length; i++) luma[i] = data[i * 4];
  return luma;
}

function writeLuminance(canvas, luma) {
  const cctx = canvas.getContext('2d');
  const imgData = cctx.createImageData(PW, PH);
  const d = imgData.data;
  for (let i = 0; i < luma.length; i++) {
    const v = clamp(Math.round(luma[i]), 8, 246);
    d[i * 4] = v;
    d[i * 4 + 1] = Math.max(6, v - 2);
    d[i * 4 + 2] = Math.max(4, v - 6);
    d[i * 4 + 3] = 255;
  }
  cctx.putImageData(imgData, 0, 0);
}

// ============================================================================
// Continuous Recalibrated Optical PSF + Sensor Grain Pipeline (20.0 -> 4.0 bits)
// Visual legibility fails right around 8.5 bits on 76px license plate glyphs:
//   20.0 bits ->  0.50 px (crisp optics)
//   14.0 bits ->  3.54 px (gently soft, easily readable)
//   10.5 bits ->  8.51 px (noticeably blurry, readable if you squint)
//   10.0 bits ->  9.46 px (barely readable on the edge of human vision)
//    8.5 bits -> 12.71 px (EXACT CUTOFF: strokes merge into ambiguous smudges)
//    8.0 bits -> 13.92 px (illegible smear; competing plates re-blur ~99% identically)
//    4.0 bits -> 26.50 px (heavy featureless gray smear)
// ============================================================================

function opticalSigmaForBits(bits) {
  const t = clamp((20.0 - bits) / 16.0, 0, 1);
  return 0.5 + 15.6 * Math.pow(t, 1.85) + 10.4 * Math.pow(t, 3.1);
}

function grainAmpForBits(bits) {
  const t = clamp((20.0 - bits) / 16.0, 0, 1);
  return 3.2 + 24.5 * Math.pow(t, 1.2);
}

/**
 * Exact continuous fractional-radius 3-pass box convolution (O(W*H), C1-smooth in sigma).
 * Variance of 1 uniform box on [-R, R] is R^2 / 3; 3 passes give variance R^2, so R === sigma.
 */
function blurLuminanceContinuous(srcLuma, sigma) {
  const out = Float32Array.from(srcLuma);
  if (sigma <= 0.15) return out;

  const R = Math.max(0.1, sigma);
  const rInt = Math.floor(R);
  const frac = R - rInt;
  const invDenom = 1 / (2 * R + 1);
  const tmp = new Float32Array(PW * PH);

  for (let pass = 0; pass < 3; pass++) {
    for (let y = 0; y < PH; y++) {
      const row = y * PW;
      let coreSum = 0;
      for (let k = -rInt; k <= rInt; k++) {
        coreSum += out[row + clamp(k, 0, PW - 1)];
      }
      for (let x = 0; x < PW; x++) {
        let total = coreSum;
        if (frac > 1e-4) {
          const lx = clamp(x - rInt - 1, 0, PW - 1);
          const rx = clamp(x + rInt + 1, 0, PW - 1);
          total += frac * (out[row + lx] + out[row + rx]);
        }
        tmp[row + x] = total * invDenom;

        const outLeft = clamp(x - rInt, 0, PW - 1);
        const inRight = clamp(x + rInt + 1, 0, PW - 1);
        coreSum += out[row + inRight] - out[row + outLeft];
      }
    }

    for (let x = 0; x < PW; x++) {
      let coreSum = 0;
      for (let k = -rInt; k <= rInt; k++) {
        coreSum += tmp[clamp(k, 0, PH - 1) * PW + x];
      }
      for (let y = 0; y < PH; y++) {
        let total = coreSum;
        if (frac > 1e-4) {
          const ty = clamp(y - rInt - 1, 0, PH - 1);
          const by = clamp(y + rInt + 1, 0, PH - 1);
          total += frac * (tmp[ty * PW + x] + tmp[by * PW + x]);
        }
        out[y * PW + x] = total * invDenom;

        const outTop = clamp(y - rInt, 0, PH - 1);
        const inBot = clamp(y - rInt + 2 * rInt + 1, 0, PH - 1);
        coreSum += tmp[inBot * PW + x] - tmp[outTop * PW + x];
      }
    }
  }

  return out;
}

function applyOpticalDegradation(cleanLuma, bits, { withGrain = true } = {}) {
  const sigma = opticalSigmaForBits(bits);
  const blurred = blurLuminanceContinuous(cleanLuma, sigma);
  if (!withGrain) return blurred;

  const amp = grainAmpForBits(bits);
  const out = new Float32Array(blurred.length);
  for (let i = 0; i < blurred.length; i++) {
    out[i] = clamp(blurred[i] + BASE_GRAIN[i] * amp, 8, 246);
  }
  return out;
}

// Pre-cache clean luminance arrays for TRUE_PLATE and all 6 PLAUSIBLE_PLATES
const candidateLumaCache = new Map();

function rebuildCleanPlateCaches() {
  const tctx = cleanTempBuffer.getContext('2d');
  candidateLumaCache.clear();
  for (const code of PLAUSIBLE_PLATES) {
    renderCleanPlate(tctx, code, 1);
    candidateLumaCache.set(code, extractLuminance(cleanTempBuffer));
  }
  if (!candidateLumaCache.has(TRUE_PLATE)) {
    renderCleanPlate(tctx, TRUE_PLATE, 1);
    candidateLumaCache.set(TRUE_PLATE, extractLuminance(cleanTempBuffer));
  }
}

rebuildCleanPlateCaches();

let currentRawLuma = null;
let currentTrueOpticalLuma = null;
let currentReblurRmsDiff = 0;
let currentReblurMatchPct = 99.2;

function rebuildCapturedInput() {
  const cleanTrueLuma = candidateLumaCache.get(TRUE_PLATE);
  const sigma = opticalSigmaForBits(currentBits);
  currentTrueOpticalLuma = blurLuminanceContinuous(cleanTrueLuma, sigma);

  const amp = grainAmpForBits(currentBits);
  const out = new Float32Array(currentTrueOpticalLuma.length);
  for (let i = 0; i < out.length; i++) {
    out[i] = clamp(currentTrueOpticalLuma[i] + BASE_GRAIN[i] * amp, 8, 246);
  }
  currentRawLuma = out;
  writeLuminance(rawBuffer, currentRawLuma);
}

function updateReblurMatch() {
  const baseClean = candidateLumaCache.get(activeOutputPlate) || candidateLumaCache.get(TRUE_PLATE);
  if (!baseClean || !currentTrueOpticalLuma) return;

  if (activeOutputPlate === TRUE_PLATE) {
    const noiseRms = grainAmpForBits(currentBits) * 0.11;
    currentReblurRmsDiff = noiseRms;
    currentReblurMatchPct = clamp(100 * (1 - noiseRms / 255), 98.8, 99.7);
    return;
  }

  const sigma = opticalSigmaForBits(currentBits);
  const candLuma = Float32Array.from(baseClean);

  // Smooth ambient plate-illumination equalization (leaves sharp dark ink untouched)
  const candInitial = blurLuminanceContinuous(candLuma, sigma);
  const diff = new Float32Array(candLuma.length);
  for (let i = 0; i < diff.length; i++) {
    diff[i] = currentTrueOpticalLuma[i] - candInitial[i];
  }
  const smoothShift = blurLuminanceContinuous(diff, Math.max(26.0, sigma * 2.0));
  for (let i = 0; i < candLuma.length; i++) {
    if (candLuma[i] > 140) {
      candLuma[i] = clamp(candLuma[i] + clamp(smoothShift[i] * 0.85, -18, 18), 178, 236);
    }
  }

  const candOptical = blurLuminanceContinuous(candLuma, sigma);
  let sumSq = 0;
  for (let i = 0; i < candOptical.length; i++) {
    const d = candOptical[i] - currentTrueOpticalLuma[i];
    sumSq += d * d;
  }
  currentReblurRmsDiff = Math.sqrt(sumSq / candOptical.length);
  currentReblurMatchPct = clamp(100 * (1 - currentReblurRmsDiff / 255), 80.0, 99.6);
}

function drawSensorCanvas() {
  const CW = sensorCanvas.width;
  const CH = sensorCanvas.height;
  sensorCtx.clearRect(0, 0, CW, CH);
  sensorCtx.imageSmoothingEnabled = true;
  sensorCtx.imageSmoothingQuality = 'high';
  sensorCtx.drawImage(rawBuffer, 0, 0, CW, CH);
}

function drawPredictedCanvas() {
  renderCleanPlate(predictedCtx, activeOutputPlate, 2);
}

function updateLabels() {
  const above = currentBits > SHANNON_CUTOFF_BITS;
  const bitsText = currentBits.toFixed(1);
  const sigmaText = opticalSigmaForBits(currentBits).toFixed(1);
  const matchRounded = Math.round(currentReblurMatchPct);

  cutoffNotch.classList.toggle('is-below', !above);
  fidelitySlider.classList.toggle('is-below', !above);
  panePredicted.classList.toggle('is-below-cutoff', !above);

  sensorBadge.textContent = `${bitsText} bits`;
  sensorSub.innerHTML = `True plate: <strong>${TRUE_PLATE}</strong> &nbsp;·&nbsp; optical blur σ = ${sigmaText}px`;

  if (above) {
    predictedBadge.className = 'pane-badge is-steady';
    predictedBadge.textContent = `Unique match · ${TRUE_PLATE}`;
    predictedSub.innerHTML = `Re-blurred match to sensor: <strong>~${matchRounded}%</strong> · 1 unique plate fits`;
    readoutEl.innerHTML = `<strong>${bitsText} bits</strong> (above 8.5-bit cutoff) &nbsp;·&nbsp; Surviving stroke cues uniquely determine <strong>${TRUE_PLATE}</strong>`;
  } else {
    predictedBadge.className = 'pane-badge is-flickering';
    predictedBadge.innerHTML = `<span class="flicker-dot" aria-hidden="true"></span>Plausible · ${activeOutputPlate}`;
    predictedSub.innerHTML = `Re-blurred match to sensor: <span class="sub-accent">~${matchRounded}%</span> · <strong>50+ plates fit</strong>`;
    readoutEl.innerHTML = `<strong>${bitsText} bits</strong> (<span class="accent-text">past 8.5-bit cutoff</span>) &nbsp;·&nbsp; Indistinguishable blur — flicking across <strong>plausible plates</strong>`;
  }
}

function stopFlicker() {
  if (flickerTimerId !== null) {
    clearInterval(flickerTimerId);
    flickerTimerId = null;
  }
}

function stepFlicker() {
  if (currentBits > SHANNON_CUTOFF_BITS || !isEmbedVisible || document.hidden) {
    stopFlicker();
    return;
  }
  plausibleIndex = (plausibleIndex + 1) % PLAUSIBLE_PLATES.length;
  activeOutputPlate = PLAUSIBLE_PLATES[plausibleIndex];
  flickerStepCount += 1;
  updateReblurMatch();
  drawPredictedCanvas();
  updateLabels();
}

function syncFlickerState() {
  const below = currentBits <= SHANNON_CUTOFF_BITS;

  if (!below) {
    stopFlicker();
    wasBelowCutoff = false;
    if (activeOutputPlate !== TRUE_PLATE) {
      activeOutputPlate = TRUE_PLATE;
      drawPredictedCanvas();
    }
    return;
  }

  // Just entered <= 8.5 bits: immediately cut to first competing plausible plate ('B8Q·109')
  if (!wasBelowCutoff) {
    wasBelowCutoff = true;
    plausibleIndex = 0;
    activeOutputPlate = PLAUSIBLE_PLATES[0];
    flickerStepCount += 1;
    drawPredictedCanvas();
  }

  if (isEmbedVisible && !document.hidden) {
    if (flickerTimerId === null) {
      flickerTimerId = window.setInterval(stepFlicker, FLICKER_INTERVAL_MS);
    }
  } else {
    stopFlicker();
  }
}

function applyBits(nextBits) {
  currentBits = +clamp(nextBits, 4.0, 20.0).toFixed(1);
  const sliderVal = +(20.0 - currentBits).toFixed(1);
  if (Math.abs(Number(fidelitySlider.value) - sliderVal) > 1e-4) {
    fidelitySlider.value = String(sliderVal);
  }

  rebuildCapturedInput();
  syncFlickerState();
  updateReblurMatch();
  drawSensorCanvas();
  drawPredictedCanvas();
  updateLabels();
}

fidelitySlider.addEventListener('input', () => {
  const step = Number(fidelitySlider.value); // 0..16 (step 0.1)
  const nextBits = +(20.0 - step).toFixed(1);
  applyBits(nextBits);
});

window.addEventListener('message', (e) => {
  if (e.data && e.data.type === 'betterness-visibility') {
    isEmbedVisible = Boolean(e.data.visible);
    if (!isEmbedVisible) {
      stopFlicker();
    } else {
      syncFlickerState();
    }
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopFlicker();
  } else {
    syncFlickerState();
  }
});

// Initial render at 14.0 bits (above cutoff)
applyBits(14.0);

if (document.fonts && document.fonts.ready) {
  document.fonts.ready
    .then(() => {
      rebuildCleanPlateCaches();
      rebuildCapturedInput();
      updateReblurMatch();
      drawSensorCanvas();
      drawPredictedCanvas();
      updateLabels();
    })
    .catch(() => {});
}

window.__PLATE_EXHIBIT__ = {
  getState: () => ({
    currentBits,
    cutoffBits: SHANNON_CUTOFF_BITS,
    sigma: +opticalSigmaForBits(currentBits).toFixed(3),
    grainAmp: +grainAmpForBits(currentBits).toFixed(2),
    isAboveCutoff: currentBits > SHANNON_CUTOFF_BITS,
    isFlickering: flickerTimerId !== null,
    activeOutputPlate,
    plausiblePlates: [...PLAUSIBLE_PLATES],
    flickerStepCount,
    reblurRmsDiff: +currentReblurRmsDiff.toFixed(2),
    reblurMatchPct: +currentReblurMatchPct.toFixed(1),
    isEmbed: IS_EMBED,
    isEmbedVisible,
    loopRunning: flickerTimerId !== null,
  }),
  setBits: (bits) => applyBits(Number(bits)),
  getRawLuminanceArray: () => (currentRawLuma ? Array.from(currentRawLuma) : null),
};
