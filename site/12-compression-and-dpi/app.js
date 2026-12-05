import { initExhibitShell } from '../src/shared/shell.js';
import { IMG_SIZE, imageDataToRgb, rgbToImageData } from '@forest-ml/tensor.js';

initExhibitShell();

// Logical coordinate space: 800 x 364 (rendered 2x onto 1600 x 728)
const W = 800;
const H = 364;
const TOTAL_GOAL_BITS = 20.0;
const USER_BIRD_STORAGE_KEY = 'betterness_user_bird_v1';

const canvas = document.getElementById('dpi-canvas');
const ctx = canvas.getContext('2d');

const borderSlider = document.getElementById('border-slider');
const computeSlider = document.getElementById('compute-slider');
const borderValEl = document.getElementById('border-val');
const computeValEl = document.getElementById('compute-val');
const whisperEl = document.getElementById('eq-whisper');
const proofMetricsEl = document.getElementById('proof-metrics');
const rollGuessBtn = document.getElementById('roll-guess-btn');
const sliderBorderEl = document.getElementById('slider-border');
const sliderComputeEl = document.getElementById('slider-compute');

// Zero-dependency inline iframe visibility pause/resume controller
const urlParams = new URLSearchParams(window.location.search);
const IS_EMBED = urlParams.get('embed') === '1';
let isEmbedVisible = IS_EMBED
  ? urlParams.get('visible') !== '0' && urlParams.get('paused') !== '1'
  : true;
let rafId = null;

function canRunNow() {
  return isEmbedVisible && !document.hidden;
}

let borderBits = Number(borderSlider.value); // [3, 20]
let log10Compute = Number(computeSlider.value); // [0, 4] -> [1x, 10,000x]
let guessIdx = 0;
let hoverTerm = null; // 'G' | 'Rtilde' | 'theta' | 'IGtheta' | 'IGR' | null
let showWhisper = false;

function makeOff32() {
  const c = document.createElement('canvas');
  c.width = IMG_SIZE;
  c.height = IMG_SIZE;
  return { canvas: c, ctx: c.getContext('2d', { willReadFrequently: true }) };
}
const offG = makeOff32();
const offR = makeOff32();
const offTheta = makeOff32();
const offDecode = makeOff32();

let defaultHeroBird = null;
let realBirdG = null;
let hasUserBird = false;
let hallucinationTemplates = [];
let currentRImg = null;
let currentThetaImg = null;
let currentBorderMse = 0;
let currentTrueMse = 0;
let currentBorderMatchPct = 100;
let currentTrueMatchPct = 100;
let dirtySprites = true;

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function computeMSE(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum / a.length;
}

function computeVariance(img) {
  if (!img || !img.length) return 0.08;
  const mean = [0, 0, 0];
  const nPx = img.length / 3;
  for (let i = 0; i < img.length; i++) mean[i % 3] += img[i] / nPx;
  let acc = 0;
  for (let i = 0; i < img.length; i++) {
    const d = img[i] - mean[i % 3];
    acc += d * d;
  }
  return Math.max(0.055, acc / img.length);
}

// ============================================================================
// Same-Origin User Snapped Bird Loader (`betterness_user_bird_v1`)
// ============================================================================
async function decodeDataUrlToRgb32(dataUrl) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      offDecode.ctx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
      offDecode.ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
      resolve(imageDataToRgb(offDecode.ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE)));
    };
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
}

async function parseSavedUserBird(rawStr) {
  if (!rawStr || typeof rawStr !== 'string') return null;
  const trimmed = rawStr.trim();
  if (!trimmed) return null;
  try {
    if (trimmed.startsWith('data:image/')) {
      return await decodeDataUrlToRgb32(trimmed);
    }
    const parsed = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== 'object') return null;
    if (typeof parsed.rgbB64 === 'string' && parsed.rgbB64.length > 0) {
      const bin = atob(parsed.rgbB64);
      if (bin.length === IMG_SIZE * IMG_SIZE * 3) {
        const out = new Float32Array(bin.length);
        for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i) / 255;
        return out;
      }
    }
    if (Array.isArray(parsed.rgb) && parsed.rgb.length === IMG_SIZE * IMG_SIZE * 3) {
      return Float32Array.from(parsed.rgb);
    }
    if (typeof parsed.dataUrl === 'string' && parsed.dataUrl.startsWith('data:image/')) {
      return await decodeDataUrlToRgb32(parsed.dataUrl);
    }
  } catch {
    return null;
  }
  return null;
}

async function readSavedUserBird() {
  try {
    return await parseSavedUserBird(localStorage.getItem(USER_BIRD_STORAGE_KEY));
  } catch {
    return null;
  }
}

// ============================================================================
// Build 4 Distinct Sharp Plausible Bird Hypotheses From Real Forest Heroes
// ============================================================================
function mirrorAndShift32(src, flipX, dx, dy) {
  const out = new Float32Array(src.length);
  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      const sx0 = flipX ? IMG_SIZE - 1 - x : x;
      const sx = Math.max(0, Math.min(IMG_SIZE - 1, sx0 + dx));
      const sy = Math.max(0, Math.min(IMG_SIZE - 1, y + dy));
      const si = (sy * IMG_SIZE + sx) * 3;
      const di = (y * IMG_SIZE + x) * 3;
      out[di] = src[si];
      out[di + 1] = src[si + 1];
      out[di + 2] = src[si + 2];
    }
  }
  return out;
}

function stampPixel(buf, x, y, r, g, b) {
  if (x < 0 || x >= IMG_SIZE || y < 0 || y >= IMG_SIZE) return;
  const o = (y * IMG_SIZE + x) * 3;
  buf[o] = r;
  buf[o + 1] = g;
  buf[o + 2] = b;
}

function buildHallucinationPool(heroes) {
  const h0 = Float32Array.from(heroes[0]);
  const h1 = Float32Array.from(heroes[1] || heroes[0]);
  const h2 = Float32Array.from(heroes[2] || heroes[0]);
  const h3 = Float32Array.from(heroes[3] || heroes[0]);

  // Hypothesis 0: Left-facing bluebird on diagonal cedar twig
  const t0 = mirrorAndShift32(h1, true, 1, 0);
  for (let i = 0; i < 12; i++) {
    stampPixel(t0, 6 + i, 24 - Math.floor(i * 0.45), 0.56, 0.36, 0.20);
    stampPixel(t0, 6 + i, 25 - Math.floor(i * 0.45), 0.40, 0.25, 0.13);
  }
  stampPixel(t0, 9, 12, 1.0, 0.62, 0.10);
  stampPixel(t0, 10, 12, 0.98, 0.56, 0.08);
  stampPixel(t0, 10, 13, 0.90, 0.48, 0.06);
  stampPixel(t0, 13, 11, 0.06, 0.08, 0.12);
  stampPixel(t0, 12, 10, 1.0, 1.0, 1.0);

  // Hypothesis 1: Right-facing crested jay with upper branch & bright beak
  const t1 = mirrorAndShift32(h3, false, -2, 1);
  for (let i = 0; i < 11; i++) {
    stampPixel(t1, 18 + i, 9 + Math.floor(i * 0.35), 0.54, 0.35, 0.18);
  }
  stampPixel(t1, 15, 7, 0.08, 0.42, 0.95);
  stampPixel(t1, 16, 6, 0.14, 0.55, 1.0);
  stampPixel(t1, 19, 10, 1.0, 1.0, 1.0);
  stampPixel(t1, 22, 11, 1.0, 0.60, 0.10);
  stampPixel(t1, 23, 11, 1.0, 0.55, 0.08);

  // Hypothesis 2: Perched left-facing songbird with leafy shoot
  const t2 = mirrorAndShift32(h2, true, -1, -1);
  stampPixel(t2, 11, 11, 1.0, 1.0, 1.0);
  stampPixel(t2, 12, 11, 0.05, 0.07, 0.10);
  stampPixel(t2, 8, 12, 1.0, 0.58, 0.12);
  stampPixel(t2, 9, 12, 0.96, 0.52, 0.08);
  for (let i = 0; i < 8; i++) {
    stampPixel(t2, 19 + i, 22 - Math.floor(i * 0.5), 0.32, 0.68, 0.28);
  }

  // Hypothesis 3: Mirrored silhouette on long perch branch
  const t3 = mirrorAndShift32(h0, true, 0, 1);
  for (let i = 0; i < 16; i++) {
    stampPixel(t3, 8 + i, 21 - Math.floor(i * 0.3), 0.58, 0.38, 0.22);
  }
  stampPixel(t3, 11, 10, 1.0, 1.0, 1.0);
  stampPixel(t3, 8, 10, 1.0, 0.62, 0.12);
  stampPixel(t3, 9, 11, 0.95, 0.52, 0.08);

  return [t0, t1, t2, t3];
}

// ============================================================================
// Exact Orthogonal Cell-Average Border Operator Pi_R(.) & Exact Fiber Projection
// ============================================================================
// Strictly idempotent (Pi_R^2 === Pi_R) for every bit setting, and exact identity at 20 bits!
function cellGridForBits(bits) {
  if (bits >= 19.99) return IMG_SIZE; // 32x32 = exact identity (zero bits lost)
  const u = Math.max(0, Math.min(1, (bits - 3.0) / 17.0));
  return Math.max(2, Math.min(IMG_SIZE - 1, Math.round(2 + 30 * Math.pow(u, 1.85))));
}

function projectGrid32(img, gridN) {
  if (gridN >= IMG_SIZE) return Float32Array.from(img);
  const out = new Float32Array(img.length);
  for (let gy = 0; gy < gridN; gy++) {
    const y0 = Math.floor((gy * IMG_SIZE) / gridN);
    const y1 = Math.floor(((gy + 1) * IMG_SIZE) / gridN);
    for (let gx = 0; gx < gridN; gx++) {
      const x0 = Math.floor((gx * IMG_SIZE) / gridN);
      const x1 = Math.floor(((gx + 1) * IMG_SIZE) / gridN);
      const count = (y1 - y0) * (x1 - x0);
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const o = (y * IMG_SIZE + x) * 3;
          sr += img[o];
          sg += img[o + 1];
          sb += img[o + 2];
        }
      }
      sr /= count;
      sg /= count;
      sb /= count;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const o = (y * IMG_SIZE + x) * 3;
          out[o] = sr;
          out[o + 1] = sg;
          out[o + 2] = sb;
        }
      }
    }
  }
  return out;
}

function applyBorderOperator(img, bits) {
  return projectGrid32(img, cellGridForBits(bits));
}

/**
 * Computes exact orthogonal nullspace fiber projection:
 *   theta_sharp(h) = clamp_[0,1]( Pi_R(G) + (h - Pi_R(h)) )
 * followed by exact per-cell mean water-filling restoration when clamping clips at [0, 1],
 * guaranteeing Pi_R(theta_sharp) === Pi_R(G) to < 1e-4 MSE and exact identity at 20 bits!
 */
function projectToBorderFiber(G, h, bits) {
  const gridN = cellGridForBits(bits);
  if (gridN >= IMG_SIZE) return Float32Array.from(G);

  const piG = projectGrid32(G, gridN);
  const piH = projectGrid32(h, gridN);
  const out = new Float32Array(G.length);
  for (let i = 0; i < G.length; i++) {
    out[i] = clamp01(piG[i] + (h[i] - piH[i]));
  }

  // Exact block-mean restoration pass when clamping at [0, 1] shifts a cell average
  for (let gy = 0; gy < gridN; gy++) {
    const y0 = Math.floor((gy * IMG_SIZE) / gridN);
    const y1 = Math.floor(((gy + 1) * IMG_SIZE) / gridN);
    for (let gx = 0; gx < gridN; gx++) {
      const x0 = Math.floor((gx * IMG_SIZE) / gridN);
      const x1 = Math.floor(((gx + 1) * IMG_SIZE) / gridN);
      const count = (y1 - y0) * (x1 - x0);
      const refOff = (y0 * IMG_SIZE + x0) * 3;
      for (let c = 0; c < 3; c++) {
        const targetMean = piG[refOff + c];
        for (let iter = 0; iter < 6; iter++) {
          let sum = 0;
          for (let y = y0; y < y1; y++) {
            for (let x = x0; x < x1; x++) {
              sum += out[(y * IMG_SIZE + x) * 3 + c];
            }
          }
          const diff = targetMean - sum / count;
          if (Math.abs(diff) < 1e-6) break;
          for (let y = y0; y < y1; y++) {
            for (let x = x0; x < x1; x++) {
              const idx = (y * IMG_SIZE + x) * 3 + c;
              out[idx] = clamp01(out[idx] + diff);
            }
          }
        }
      }
    }
  }
  return out;
}

function getComputeMult(lg = log10Compute) {
  return Math.pow(10, lg);
}

function getExtractedBitsAt(lg, capBits = borderBits) {
  if (lg >= 2.0) return capBits;
  const u = Math.max(0, Math.min(1, lg / 2.0));
  const frac = 0.30 + 0.70 * (1 - Math.pow(1 - u, 2.35));
  return Math.min(capBits, capBits * frac);
}

function getExtractedBits() {
  return getExtractedBitsAt(log10Compute, borderBits);
}

function getLostBits() {
  return Math.max(0, TOTAL_GOAL_BITS - borderBits);
}

function rebuildBirdCanvases() {
  if (!realBirdG) return;
  dirtySprites = false;

  offG.ctx.putImageData(rgbToImageData(realBirdG, IMG_SIZE), 0, 0);

  const gridN = cellGridForBits(borderBits);
  const rImg = projectGrid32(realBirdG, gridN);
  currentRImg = rImg;
  offR.ctx.putImageData(rgbToImageData(rImg, IMG_SIZE), 0, 0);

  const thetaImg = new Float32Array(realBirdG.length);

  if (log10Compute <= 2.0) {
    // 1x -> 100x: AI extracts real signal from R_tilde, refining smoothly up to exact R_tilde
    const extractFrac = borderBits > 0 ? getExtractedBits() / borderBits : 1;
    const s = Math.max(0, Math.min(1, (extractFrac - 0.30) / 0.70));
    const veryCoarse = projectGrid32(rImg, Math.min(2, gridN));
    const midCoarse = projectGrid32(rImg, Math.min(4, gridN));
    for (let i = 0; i < thetaImg.length; i++) {
      const low = s < 0.5
        ? veryCoarse[i] * (1 - s * 2) + midCoarse[i] * (s * 2)
        : midCoarse[i] * (1 - (s - 0.5) * 2) + rImg[i] * ((s - 0.5) * 2);
      const grey = 0.42;
      const wash = 0.34 * (1 - s);
      thetaImg[i] = clamp01(low * (1 - wash) + grey * wash);
    }
  } else if (gridN >= IMG_SIZE) {
    // 20/20 bits crossed: Pi_20(x) === x, nullspace is {0}, ZERO corruption at any compute!
    thetaImg.set(realBirdG);
  } else {
    // < 20 bits & > 100x compute: hallucinate sharp details strictly inside nullspace ker(Pi_R)
    const overCompute = Math.max(0, Math.min(1, (log10Compute - 2.0) / 2.0));
    const tmpl = hallucinationTemplates[guessIdx % hallucinationTemplates.length];
    const sharpConsistent = projectToBorderFiber(realBirdG, tmpl, borderBits);
    for (let i = 0; i < thetaImg.length; i++) {
      thetaImg[i] = clamp01(rImg[i] * (1 - overCompute) + sharpConsistent[i] * overCompute);
    }
  }

  currentThetaImg = thetaImg;
  offTheta.ctx.putImageData(rgbToImageData(thetaImg, IMG_SIZE), 0, 0);

  // Live numeric proof metrics computed directly from pixel buffers
  const piTheta = projectGrid32(thetaImg, gridN);
  const varG = computeVariance(realBirdG);
  currentBorderMse = computeMSE(piTheta, rImg);
  currentTrueMse = computeMSE(thetaImg, realBirdG);
  currentBorderMatchPct =
    currentBorderMse < 1e-4
      ? 100
      : Math.round(clamp01(1 - currentBorderMse / varG) * 100);
  currentTrueMatchPct =
    currentTrueMse < 1e-5
      ? 100
      : Math.round(clamp01(1 - currentTrueMse / varG) * 100);

  updateProofBar();
}

function updateProofBar() {
  const isLossless = borderBits >= 19.99;
  const isAtCeiling = log10Compute >= 1.98;
  const canRoll = !isLossless && isAtCeiling;

  rollGuessBtn.classList.toggle('is-hidden', !canRoll);
  rollGuessBtn.disabled = !canRoll;

  if (isLossless && isAtCeiling) {
    proofMetricsEl.innerHTML =
      `Border match <strong>100%</strong> · True bird match <span class="is-cobalt">100%</span> · All 20 bits crossed · 1 unique bird`;
  } else if (isLossless) {
    proofMetricsEl.innerHTML =
      `Extracting all 20 bits · Border match <strong>${currentBorderMatchPct}%</strong> · True bird match <strong>${currentTrueMatchPct}%</strong>`;
  } else if (isAtCeiling) {
    const isHalluc = log10Compute > 2.05;
    const tag = isHalluc
      ? `Guess #${(guessIdx % 4) + 1} of 4`
      : `Ceiling hit (${borderBits.toFixed(1)}b)`;
    proofMetricsEl.innerHTML =
      `Border match <span class="is-cobalt">${currentBorderMatchPct}%</span> · True bird match <strong>${currentTrueMatchPct}%</strong> · ${tag}`;
  } else {
    proofMetricsEl.innerHTML =
      `Extracting signal · Border match <strong>${currentBorderMatchPct}%</strong> · True bird match <strong>${currentTrueMatchPct}%</strong>`;
  }
}

// ============================================================================
// Flowing Chalk Dust & Compute Pulse Particles
// ============================================================================
const NUM_IN_PARTICLES = 40;
const inParticles = Array.from({ length: NUM_IN_PARTICLES }, (_, i) => ({
  phase: ((i * 0.61803398875) + 0.13) % 1,
  lane: ((i + 0.5) / NUM_IN_PARTICLES) * 2 - 1,
  drift: (((i * 0.381966) % 1) - 0.5) * 20,
}));

const NUM_PULSE_PARTICLES = 44;
const pulseParticles = Array.from({ length: NUM_PULSE_PARTICLES }, (_, i) => {
  const h1 = Math.sin((i + 1) * 127.1 + 311.7) * 43758.5453;
  const h2 = Math.sin((i + 1) * 269.5 + 183.3) * 43758.5453;
  return {
    phase: h1 - Math.floor(h1),
    lane: ((h2 - Math.floor(h2)) * 2 - 1) * 0.82,
  };
});

let lastTs = performance.now();
let inPhaseOffset = 0;
let pulsePhaseOffset = 0;

function formatCompute(mult) {
  if (mult >= 9950) return '10,000×';
  if (mult >= 100) return `${Math.round(mult).toLocaleString('en-US')}×`;
  if (mult >= 9.95) return `${Math.round(mult)}×`;
  return `${mult.toFixed(1).replace(/\.0$/, '')}×`;
}

function updateWhisper() {
  if (!hoverTerm || !showWhisper) {
    whisperEl.textContent = '';
    return;
  }

  const igTheta = getExtractedBits();
  const lost = getLostBits();
  const compStr = formatCompute(getComputeMult());

  if (hoverTerm === 'G') {
    const srcLabel = hasUserBird ? 'Your snapped 20.0-bit bird' : 'Full ground-truth feather, eye &amp; twig detail';
    whisperEl.innerHTML =
      `<strong>Real Bird G (20.0 bits)</strong> · ${srcLabel}`;
  } else if (hoverTerm === 'Rtilde') {
    const gridN = cellGridForBits(borderBits);
    const gridNote = gridN >= IMG_SIZE ? 'All 32×32 pixels preserved identically' : `${gridN}×${gridN} exact cell averages surviving across the border`;
    whisperEl.innerHTML =
      `<strong>Border Bottleneck R̃ (${borderBits.toFixed(1)} bits)</strong> · ${gridNote}`;
  } else if (hoverTerm === 'theta') {
    const note = borderBits >= 19.99 && log10Compute >= 2.0
      ? `Exact 100% pixel recovery — zero bits lost`
      : log10Compute > 2.05 && lost > 0.05
        ? `Hallucinating sharp detail strictly inside ker(Π_R) (Border match 100%)`
        : `Extracting surviving signal from R̃`;
    whisperEl.innerHTML =
      `<strong>AI Reconstruction θ (${compStr})</strong> · ${note}`;
  } else if (hoverTerm === 'IGtheta') {
    whisperEl.innerHTML =
      `<strong>I(G; θ) = ${igTheta.toFixed(1)} bits</strong> · True bird information recovered by θ`;
  } else if (hoverTerm === 'IGR') {
    whisperEl.innerHTML =
      `<strong>Shannon Ceiling I(G; R̃) = ${borderBits.toFixed(1)} bits</strong> · Unbreakable upper bound (${lost.toFixed(1)} bits lost in H(G | R̃))`;
  }
}

function updateDOM() {
  dirtySprites = true;
  borderValEl.textContent = `${borderBits.toFixed(1)} bits`;
  computeValEl.textContent = formatCompute(getComputeMult());
  rebuildBirdCanvases();
  updateWhisper();
  draw();
}

function setHoverTerm(term, fromEquation = false) {
  hoverTerm = term;
  showWhisper = Boolean(term && fromEquation);
  document.querySelectorAll('[data-term]').forEach((el) => {
    el.classList.toggle('is-active', el.dataset.term === term);
  });
  sliderBorderEl.classList.toggle('is-highlighted', term === 'Rtilde' || term === 'IGR');
  sliderComputeEl.classList.toggle('is-highlighted', term === 'theta' || term === 'IGtheta');
  updateWhisper();
  if (rafId === null) draw();
}

// ============================================================================
// Bare Canvas Draw Loop (Pipeline Left + Shannon Ceiling Curve Right)
// ============================================================================
function drawBirdFrame(offCanvas, cx, cy, size, strokeColor, lineWidth, gridCells = null) {
  const x = cx - size / 2;
  const y = cy - size / 2;

  ctx.save();
  ctx.beginPath();
  ctx.roundRect(x, y, size, size, 6);
  ctx.fillStyle = '#0F1116';
  ctx.fill();
  ctx.clip();

  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(offCanvas, x, y, size, size);

  if (gridCells !== null && gridCells < IMG_SIZE) {
    ctx.strokeStyle = 'rgba(18, 20, 24, 0.44)';
    ctx.lineWidth = 1;
    for (let c = 1; c < gridCells; c++) {
      const cellFrac = Math.floor((c * IMG_SIZE) / gridCells) / IMG_SIZE;
      const gx = x + cellFrac * size;
      const gy = y + cellFrac * size;
      ctx.beginPath();
      ctx.moveTo(gx, y);
      ctx.lineTo(gx, y + size);
      ctx.moveTo(x, gy);
      ctx.lineTo(x + size, gy);
      ctx.stroke();
    }
  }
  ctx.restore();

  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  ctx.roundRect(x, y, size, size, 6);
  ctx.stroke();
}

function draw() {
  if (dirtySprites) rebuildBirdCanvases();

  ctx.save();
  ctx.scale(2, 2);
  ctx.clearRect(0, 0, W, H);

  const cy = 178;
  const headerY = 30;
  const maxHalfH = 54;
  const survFrac = borderBits / TOTAL_GOAL_BITS;
  const apHalfH = Math.max(13, survFrac * maxHalfH);
  const lost = getLostBits();
  const igTheta = getExtractedBits();
  const gridN = cellGridForBits(borderBits);

  const litG = hoverTerm === 'G';
  const litR = hoverTerm === 'Rtilde';
  const litTheta = hoverTerm === 'theta';
  const litIGtheta = hoverTerm === 'IGtheta';
  const litIGR = hoverTerm === 'IGR';

  // Left Pipeline Geometry (x = 12..494)
  const gCx = 66;
  const gSize = 108;
  const gRight = gCx + gSize / 2;

  const rCx = 248;
  const rSize = 86;
  const rLeft = rCx - rSize / 2 - 8;
  const rRight = rCx + rSize / 2 + 8;

  const tCx = 432;
  const tSize = 108;
  const tLeft = tCx - tSize / 2;

  // 1. Incoming Pipe (G -> R_tilde) + Spilled Chalk Dust
  ctx.fillStyle = litG ? 'rgba(95, 168, 255, 0.06)' : 'rgba(242, 239, 233, 0.024)';
  ctx.fillRect(gRight, cy - maxHalfH, rLeft - gRight, maxHalfH * 2);

  ctx.strokeStyle = litG ? '#5FA8FF' : 'rgba(242, 239, 233, 0.18)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(gRight, cy - maxHalfH);
  ctx.lineTo(rLeft, cy - maxHalfH);
  ctx.moveTo(gRight, cy + maxHalfH);
  ctx.lineTo(rLeft, cy + maxHalfH);
  ctx.stroke();

  for (let i = 0; i < NUM_IN_PARTICLES; i++) {
    const p = inParticles[i];
    const u = (p.phase + inPhaseOffset) % 1;
    const laneY = cy + p.lane * (maxHalfH - 5);
    const survives = Math.abs(p.lane) <= survFrac + 0.01;

    if (survives) {
      const px = gRight + 4 + u * (rLeft - gRight - 6);
      ctx.fillStyle = litG || litIGR ? '#5FA8FF' : 'rgba(242, 239, 233, 0.66)';
      ctx.beginPath();
      ctx.arc(px, laneY, 1.85, 0, Math.PI * 2);
      ctx.fill();
    } else if (u < 0.65) {
      const px = gRight + 4 + (u / 0.65) * (rLeft - gRight - 8);
      ctx.fillStyle = litG ? '#5FA8FF' : 'rgba(242, 239, 233, 0.38)';
      ctx.beginPath();
      ctx.arc(px, laneY, 1.75, 0, Math.PI * 2);
      ctx.fill();
    } else {
      const fallT = (u - 0.65) / 0.35;
      const startY = Math.max(cy + apHalfH + 6, laneY);
      const targetFloor = 330;
      const px = rLeft - 4 + p.drift * 0.6 + fallT * 12;
      const py = startY + (targetFloor - startY) * (fallT * fallT * 0.6 + fallT * 0.4);
      const alpha = (1 - fallT * 0.85) * 0.50;
      ctx.fillStyle = `rgba(242, 239, 233, ${alpha})`;
      ctx.beginPath();
      ctx.arc(px, py, 1.75, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // 2. Narrowed Surviving Pipe (R_tilde -> theta) + Cobalt Compute Pulses
  const pipeHalf = Math.min(52, apHalfH);
  ctx.fillStyle = litIGR || litIGtheta ? 'rgba(95, 168, 255, 0.11)' : 'rgba(95, 168, 255, 0.055)';
  ctx.fillRect(rRight, cy - pipeHalf, tLeft - rRight, pipeHalf * 2);

  ctx.strokeStyle = litIGR || litR ? '#5FA8FF' : 'rgba(95, 168, 255, 0.50)';
  ctx.lineWidth = litIGR ? 1.8 : 1.15;
  ctx.beginPath();
  ctx.moveTo(rRight, cy - pipeHalf);
  ctx.lineTo(tLeft, cy - pipeHalf);
  ctx.moveTo(rRight, cy + pipeHalf);
  ctx.lineTo(tLeft, cy + pipeHalf);
  ctx.stroke();

  const activePulses = Math.round(8 + (log10Compute / 4) * (NUM_PULSE_PARTICLES - 8));
  for (let i = 0; i < activePulses; i++) {
    const p = pulseParticles[i];
    const u = (p.phase + pulsePhaseOffset) % 1;
    const px = rRight + 4 + u * (tLeft - rRight - 8);
    const py = cy + p.lane * Math.max(4, pipeHalf - 4);
    const rDot = 1.75 + (log10Compute / 4) * 0.75;
    ctx.fillStyle = litTheta || litIGtheta ? '#5FA8FF' : 'rgba(95, 168, 255, 0.84)';
    ctx.beginPath();
    ctx.arc(px, py, rDot, 0, Math.PI * 2);
    ctx.fill();
  }

  // 3. Node 1: Real Bluebird G
  if (realBirdG) {
    drawBirdFrame(
      offG.canvas,
      gCx,
      cy,
      gSize,
      litG ? '#5FA8FF' : 'rgba(242, 239, 233, 0.42)',
      litG ? 2.0 : 1.2
    );
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = litG ? '#5FA8FF' : '#A9A69E';
  ctx.font = '500 12px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(hasUserBird ? 'G · Your Bird' : 'G · Real Bird', gCx, headerY);

  // Quiet sub-caption beneath G
  ctx.fillStyle = '#75726B';
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillText('20.0 bits', gCx, cy + gSize / 2 + 18);

  // 4. Node 2: Border Bottleneck Jaws + Exact Cell Projection R_tilde
  const jawOuterTop = cy - maxHalfH - 12;
  const jawOuterBot = cy + maxHalfH + 12;
  const jawInnerHalf = Math.max(22, Math.min(maxHalfH - 1, (rSize / 2) * (0.45 + 0.55 * survFrac)));

  ctx.fillStyle = litR || litIGR ? 'rgba(95, 168, 255, 0.18)' : '#1D2129';
  ctx.strokeStyle = litR || litIGR ? '#5FA8FF' : 'rgba(242, 239, 233, 0.44)';
  ctx.lineWidth = litR || litIGR ? 1.8 : 1.2;

  const topJawH = Math.max(8, cy - jawInnerHalf - jawOuterTop);
  const botJawY = cy + jawInnerHalf;
  const botJawH = Math.max(8, jawOuterBot - botJawY);

  ctx.beginPath();
  ctx.roundRect(rLeft, jawOuterTop, rRight - rLeft, topJawH, [5, 5, 2, 2]);
  ctx.fill();
  ctx.stroke();

  ctx.beginPath();
  ctx.roundRect(rLeft, botJawY, rRight - rLeft, botJawH, [2, 2, 5, 5]);
  ctx.fill();
  ctx.stroke();

  if (realBirdG) {
    drawBirdFrame(
      offR.canvas,
      rCx,
      cy,
      rSize,
      litR || litIGR ? '#5FA8FF' : 'rgba(95, 168, 255, 0.56)',
      litR || litIGR ? 1.9 : 1.2,
      gridN
    );
  }

  ctx.strokeStyle = '#5FA8FF';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(rLeft + 4, cy - jawInnerHalf);
  ctx.lineTo(rRight - 4, cy - jawInnerHalf);
  ctx.moveTo(rLeft + 4, cy + jawInnerHalf);
  ctx.lineTo(rRight - 4, cy + jawInnerHalf);
  ctx.stroke();

  ctx.fillStyle = litR || litIGR ? '#5FA8FF' : '#A9A69E';
  ctx.font = '500 12px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('R̃ · Border', rCx, headerY);

  ctx.fillStyle = '#75726B';
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillText(
    gridN >= IMG_SIZE ? '32×32 · lossless' : `${gridN}×${gridN} · ${borderBits.toFixed(1)}b`,
    rCx,
    jawOuterBot + 16
  );

  // 5. Node 3: AI Reconstruction theta
  const isHallucinating = log10Compute > 2.05 && lost > 0.05;
  const isExactLock = borderBits >= 19.99 && log10Compute >= 1.98;
  if (realBirdG) {
    drawBirdFrame(
      offTheta.canvas,
      tCx,
      cy,
      tSize,
      litTheta || litIGtheta || isHallucinating || isExactLock ? '#5FA8FF' : 'rgba(242, 239, 233, 0.42)',
      litTheta || isHallucinating || isExactLock ? 1.9 : 1.2
    );
  }

  ctx.fillStyle = litTheta ? '#5FA8FF' : '#A9A69E';
  ctx.font = '500 12px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('θ · Reconstruction', tCx, headerY);

  ctx.fillStyle = isExactLock ? '#5FA8FF' : '#75726B';
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillText(
    isExactLock
      ? 'exact recovery'
      : isHallucinating
        ? 'sharp hallucination'
        : `compute ${formatCompute(getComputeMult())}`,
    tCx,
    cy + tSize / 2 + 18
  );

  // =========================================================================
  // RIGHT PANEL: Razor-Clear Shannon Ceiling Curve (AI Compute vs True Bits)
  // =========================================================================
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.10)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(506, 22);
  ctx.lineTo(506, 342);
  ctx.stroke();

  const pLeft = 548;
  const pRight = 782;
  const pW = pRight - pLeft;
  const pTop = 62;
  const pBot = 294;
  const pH = pBot - pTop;

  const compToX = (lg) => pLeft + (Math.max(0, Math.min(4, lg)) / 4) * pW;
  const bitsToY = (b) => pBot - (Math.max(0, Math.min(TOTAL_GOAL_BITS, b)) / TOTAL_GOAL_BITS) * pH;

  ctx.fillStyle = '#A9A69E';
  ctx.font = '500 12px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Shannon Ceiling  I(G; θ) ≤ I(G; R̃)', (pLeft + pRight) / 2 - 4, headerY);

  // Horizontal bit gridlines & Y ticks
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const b of [0, 5, 10, 15, 20]) {
    const gy = bitsToY(b);
    ctx.strokeStyle = b === 0 ? 'rgba(242, 239, 233, 0.28)' : 'rgba(242, 239, 233, 0.06)';
    ctx.lineWidth = b === 0 ? 1.25 : 1;
    ctx.beginPath();
    ctx.moveTo(pLeft, gy);
    ctx.lineTo(pRight, gy);
    ctx.stroke();

    ctx.fillStyle = '#75726B';
    ctx.fillText(`${b}b`, pLeft - 7, gy);
  }

  // Vertical compute ticks & labels (1x .. 10k x)
  const compTicks = [
    { lg: 0, label: '1×' },
    { lg: 1, label: '10×' },
    { lg: 2, label: '100×' },
    { lg: 3, label: '1k×' },
    { lg: 4, label: '10k×' },
  ];
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const tk of compTicks) {
    const gx = compToX(tk.lg);
    ctx.strokeStyle = tk.lg === 0 ? 'rgba(242, 239, 233, 0.24)' : 'rgba(242, 239, 233, 0.05)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(gx, pTop);
    ctx.lineTo(gx, pBot);
    ctx.stroke();

    ctx.fillStyle = '#75726B';
    ctx.fillText(tk.label, gx, pBot + 7);
  }

  ctx.fillStyle = '#75726B';
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.fillText('AI COMPUTE (LOG SCALE)', (pLeft + pRight) / 2, pBot + 25);

  const ceilY = bitsToY(borderBits);
  const curX = compToX(log10Compute);
  const curY = bitsToY(igTheta);

  // Hatched Forbidden Zone H(G | R_tilde) above the Shannon Ceiling
  if (lost > 0.05) {
    const lostH = ceilY - pTop;
    ctx.save();
    ctx.beginPath();
    ctx.rect(pLeft, pTop, pW, lostH);
    ctx.clip();

    ctx.fillStyle = 'rgba(242, 239, 233, 0.025)';
    ctx.fillRect(pLeft, pTop, pW, lostH);

    ctx.strokeStyle = 'rgba(242, 239, 233, 0.085)';
    ctx.lineWidth = 1;
    for (let d = -lostH; d < pW + lostH; d += 10) {
      ctx.beginPath();
      ctx.moveTo(pLeft + d, pTop);
      ctx.lineTo(pLeft + d + lostH, ceilY);
      ctx.stroke();
    }
    ctx.restore();

    if (lost >= 2.5) {
      ctx.fillStyle = 'rgba(242, 239, 233, 0.52)';
      ctx.font = '500 10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(`H(G | R̃) · ${lost.toFixed(1)}b lost`, (pLeft + pRight) / 2, pTop + lostH / 2);
    }
  }

  // Full ghost curve trajectory (1x -> 10,000x) showing the climb & flat slam at 100x
  const N_CURVE = 96;
  ctx.beginPath();
  for (let i = 0; i <= N_CURVE; i++) {
    const lg = (i / N_CURVE) * 4.0;
    const x = compToX(lg);
    const y = bitsToY(getExtractedBitsAt(lg, borderBits));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = 'rgba(95, 168, 255, 0.24)';
  ctx.lineWidth = 1.4;
  ctx.stroke();

  // Active filled region & bold cobalt #5FA8FF curve from 1x up to current AI Compute
  const activeSteps = Math.max(2, Math.round((log10Compute / 4.0) * N_CURVE));
  ctx.beginPath();
  ctx.moveTo(compToX(0), pBot);
  for (let i = 0; i <= activeSteps; i++) {
    const lg = (i / activeSteps) * log10Compute;
    ctx.lineTo(compToX(lg), bitsToY(getExtractedBitsAt(lg, borderBits)));
  }
  ctx.lineTo(curX, pBot);
  ctx.closePath();
  ctx.fillStyle = 'rgba(95, 168, 255, 0.13)';
  ctx.fill();

  // Subtle Warm Amber Hairline ONLY for the Unbreakable Horizontal Ceiling Wall!
  ctx.save();
  ctx.strokeStyle = litIGR ? '#F0BE62' : 'rgba(232, 176, 75, 0.86)';
  ctx.lineWidth = litIGR ? 2.1 : 1.7;
  ctx.beginPath();
  ctx.moveTo(pLeft, ceilY);
  ctx.lineTo(pRight, ceilY);
  ctx.stroke();
  ctx.restore();

  // Active extracted-information curve (drawn flush at y = ceilY when capped — never above it!)
  ctx.beginPath();
  for (let i = 0; i <= activeSteps; i++) {
    const lg = (i / activeSteps) * log10Compute;
    const x = compToX(lg);
    const y = bitsToY(getExtractedBitsAt(lg, borderBits));
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = '#5FA8FF';
  ctx.lineWidth = 2.4;
  ctx.stroke();

  // Vertical hairline drop from operating dot to compute axis
  ctx.save();
  ctx.strokeStyle = 'rgba(95, 168, 255, 0.32)';
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(curX, curY);
  ctx.lineTo(curX, pBot);
  ctx.stroke();
  ctx.restore();

  // Operating point dot on curve
  ctx.fillStyle = '#5FA8FF';
  ctx.beginPath();
  ctx.arc(curX, curY, 5.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#121418';
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Quiet inline numeric value beside dot (clamped cleanly inside plot)
  const valStr = `${igTheta.toFixed(1)}b`;
  ctx.font = '600 10.5px "JetBrains Mono", monospace';
  ctx.textBaseline = 'middle';
  const placeLeft = curX > pRight - 42;
  ctx.textAlign = placeLeft ? 'right' : 'left';
  const lblX = placeLeft ? curX - 9 : curX + 9;
  const lblY = curY < pTop + 18 ? curY + 13 : curY - 12;
  ctx.strokeStyle = '#121418';
  ctx.lineWidth = 3.5;
  ctx.strokeText(valStr, lblX, lblY);
  ctx.fillStyle = '#5FA8FF';
  ctx.fillText(valStr, lblX, lblY);

  // Subtle flat-wall label tucked below the ceiling when slammed flat past 100x
  if (log10Compute > 2.25 && lost > 0.05 && borderBits >= 4.5) {
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillStyle = 'rgba(242, 239, 233, 0.52)';
    ctx.fillText('0.000 new true bits', pRight - 4, ceilY + 8);
  }

  ctx.restore();
}

// ============================================================================
// Visibility-Aware Particle Animation Loop
// ============================================================================
function animate(now) {
  rafId = null;
  if (!canRunNow()) return;

  const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
  lastTs = now;

  inPhaseOffset = (inPhaseOffset + dt * 0.34) % 1;
  const pulseSpeed = 0.28 + (log10Compute / 4) * 1.6;
  pulsePhaseOffset = (pulsePhaseOffset + dt * pulseSpeed) % 1;

  draw();
  rafId = requestAnimationFrame(animate);
}

function pauseLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function resumeLoop() {
  if (!canRunNow()) return;
  lastTs = performance.now();
  if (rafId === null) {
    rafId = requestAnimationFrame(animate);
  }
}

window.addEventListener('message', (e) => {
  if (e.data && e.data.type === 'betterness-visibility') {
    const next = Boolean(e.data.visible);
    if (next !== isEmbedVisible) {
      isEmbedVisible = next;
      if (isEmbedVisible && !document.hidden) resumeLoop();
      else pauseLoop();
    } else if (!next) {
      pauseLoop();
    }
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) pauseLoop();
  else if (isEmbedVisible) resumeLoop();
});

// ============================================================================
// Events & Asset Boot
// ============================================================================
borderSlider.addEventListener('input', () => {
  borderBits = Number(borderSlider.value);
  updateDOM();
});

computeSlider.addEventListener('input', () => {
  log10Compute = Number(computeSlider.value);
  updateDOM();
});

rollGuessBtn.addEventListener('click', () => {
  if (borderBits >= 19.99) return;
  guessIdx = (guessIdx + 1) % 4;
  if (log10Compute < 3.2) {
    log10Compute = 4.0;
    computeSlider.value = '4';
  }
  updateDOM();
});

document.querySelectorAll('[data-term]').forEach((el) => {
  const term = el.dataset.term;
  el.addEventListener('mouseenter', () => setHoverTerm(term, true));
  el.addEventListener('mouseleave', () => setHoverTerm(null, false));
  el.addEventListener('focus', () => setHoverTerm(term, true));
  el.addEventListener('blur', () => setHoverTerm(null, false));
});

sliderBorderEl.addEventListener('mouseenter', () => setHoverTerm('IGR', false));
sliderBorderEl.addEventListener('mouseleave', () => setHoverTerm(null, false));

sliderComputeEl.addEventListener('mouseenter', () => setHoverTerm('theta', false));
sliderComputeEl.addEventListener('mouseleave', () => setHoverTerm(null, false));

canvas.addEventListener('pointermove', (e) => {
  const rect = canvas.getBoundingClientRect();
  const lx = ((e.clientX - rect.left) / rect.width) * W;
  if (lx < 145) setHoverTerm('G', false);
  else if (lx < 335) setHoverTerm('Rtilde', false);
  else if (lx < 504) setHoverTerm('theta', false);
  else setHoverTerm('IGtheta', false);
});

canvas.addEventListener('pointerleave', () => setHoverTerm(null, false));

window.addEventListener('storage', (e) => {
  if (e.key === USER_BIRD_STORAGE_KEY && e.newValue) {
    parseSavedUserBird(e.newValue).then((userBird) => {
      if (userBird) {
        realBirdG = userBird;
        hasUserBird = true;
        updateDOM();
      }
    });
  }
});

async function boot() {
  const [birdsJson, savedBird] = await Promise.all([
    fetch('../weights/forest_birds.json').then((r) => r.json()),
    readSavedUserBird(),
  ]);

  defaultHeroBird = Float32Array.from(birdsJson.heroes[0]);
  hallucinationTemplates = buildHallucinationPool(birdsJson.heroes);

  if (savedBird) {
    realBirdG = savedBird;
    hasUserBird = true;
  } else {
    realBirdG = defaultHeroBird;
    hasUserBird = false;
  }

  updateDOM();
  if (canRunNow()) {
    resumeLoop();
  }

  window.__DPI_EXHIBIT__ = {
    getState: () => ({
      borderBits,
      log10Compute,
      computeMult: getComputeMult(),
      guessIdx,
      gridN: cellGridForBits(borderBits),
      extractedBits: getExtractedBits(),
      lostBits: getLostBits(),
      trueMse: currentTrueMse,
      borderMse: currentBorderMse,
      borderMatchPct: currentBorderMatchPct,
      trueMatchPct: currentTrueMatchPct,
      hasUserBird,
      isEmbed: IS_EMBED,
      isEmbedVisible,
      loopRunning: rafId !== null,
    }),
    getThetaArray: () => (currentThetaImg ? Array.from(currentThetaImg) : null),
    getRealBirdArray: () => (realBirdG ? Array.from(realBirdG) : null),
    getBorderArray: () => (currentRImg ? Array.from(currentRImg) : null),
    projectBorder: (arr) => Array.from(applyBorderOperator(Float32Array.from(arr), borderBits)),
  };
}

boot();
