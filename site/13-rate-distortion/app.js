import { initExhibitShell } from '../src/shared/shell.js';
import { BirdMicroVAE } from '@forest-ml/birdModel.js';
import { S1EncoderRewardModel, makeNegativeSamples } from '@forest-ml/rewardModel.js';
import {
  AdamOptimizer,
  IMG_SIZE,
  imageDataToRgb,
  rgbToImageData,
  seededRng,
} from '@forest-ml/tensor.js';

initExhibitShell();

// Logical plot coordinate space: 540 x 310 (rendered 2x onto 1080 x 620)
const W = 540;
const H = 310;
const PAD = { left: 46, right: 20, top: 20, bottom: 42 };
const PLOT_W = W - PAD.left - PAD.right;
const PLOT_H = H - PAD.top - PAD.bottom;

const R_MAX = 20.0;
const D_AXIS_MAX = 0.25;
const N_NEURAL_STEPS = 18;
const USER_BIRD_STORAGE_KEY = 'betterness_user_bird_v1';

// DOM Elements
const birdCanvas = document.getElementById('bird-canvas');
const birdCtx = birdCanvas.getContext('2d');
const rdCanvas = document.getElementById('rd-canvas');
const rdCtx = rdCanvas.getContext('2d');

const rateSlider = document.getElementById('rate-slider');
const derrSlider = document.getElementById('derr-slider');
const rateValEl = document.getElementById('rate-val');
const derrValEl = document.getElementById('derr-val');

const proxyErrValEl = document.getElementById('proxy-err-val');
const trueErrValEl = document.getElementById('true-err-val');
const whisperEl = document.getElementById('eq-whisper');

const birdColEl = document.getElementById('bird-col');
const curveColEl = document.getElementById('curve-col');
const sliderRateEl = document.getElementById('slider-rate');
const sliderDerrEl = document.getElementById('slider-derr');

const off32 = document.createElement('canvas');
off32.width = IMG_SIZE;
off32.height = IMG_SIZE;
const off32Ctx = off32.getContext('2d', { willReadFrequently: true });

// Interactive State
let bitBudgetR = Number(rateSlider.value); // [2, 20]
let distortionErrorPct = Number(derrSlider.value); // [0, 100]
let hoverTerm = null; // 'RD' | 'D' | 'dtrue' | 'dhat' | null
let showWhisper = false;

// Precomputed Real ML Assets
let baseVaeAsset = null;
let baseJudgeAsset = null;
let heroPool = [];
let rawBird = null;
let hasUserBird = false;
let globalMeanImg = null;
let dZeroBits = 0.068;
let proxyJudge = null;
let adaptedVaeImg = null;
let neuralFrames = [];
let neuralTrainer = null;
let lastOperatingPoint = null;

// Zero-dependency inline iframe visibility pause/resume controller
const urlParams = new URLSearchParams(window.location.search);
const IS_EMBED = urlParams.get('embed') === '1';
let isEmbedVisible = IS_EMBED
  ? urlParams.get('visible') !== '0' && urlParams.get('paused') !== '1'
  : true;
let rafId = null;
let dirtyRender = false;

function canRunNow() {
  return isEmbedVisible && !document.hidden;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function toLogit(v) {
  const c = clamp(v, 1e-3, 1 - 1e-3);
  return Math.log(c / (1 - c));
}

function computeMSE(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum / a.length;
}

// ============================================================================
// Same-Origin User Snapped Bird Loader (`betterness_user_bird_v1`)
// ============================================================================
async function decodeDataUrlToRgb32(dataUrl) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      off32Ctx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
      off32Ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
      resolve(imageDataToRgb(off32Ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE)));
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

function shiftCrop32(img32, dx, dy) {
  const out = new Float32Array(img32.length);
  for (let y = 0; y < IMG_SIZE; y++) {
    const sy = clamp(y + dy, 0, IMG_SIZE - 1);
    for (let x = 0; x < IMG_SIZE; x++) {
      const sx = clamp(x + dx, 0, IMG_SIZE - 1);
      const si = (sy * IMG_SIZE + sx) * 3;
      const di = (y * IMG_SIZE + x) * 3;
      out[di] = img32[si];
      out[di + 1] = img32[si + 1];
      out[di + 2] = img32[si + 2];
    }
  }
  return out;
}

// ============================================================================
// Smooth Separable Gaussian Filter & 3x3 Convolutional Smoothing Kernel
// ============================================================================
function gaussianBlur32(img, sigma) {
  if (sigma <= 0.02) return Float32Array.from(img);
  const rad = Math.min(16, Math.ceil(sigma * 2.5));
  const weights = new Float64Array(rad * 2 + 1);
  let wSum = 0;
  for (let i = -rad; i <= rad; i++) {
    const w = Math.exp(-(i * i) / (2 * sigma * sigma));
    weights[i + rad] = w;
    wSum += w;
  }
  for (let i = 0; i < weights.length; i++) weights[i] /= wSum;

  const tmp = new Float32Array(img.length);
  const out = new Float32Array(img.length);
  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = -rad; k <= rad; k++) {
        const sx = clamp(x + k, 0, IMG_SIZE - 1);
        const o = (y * IMG_SIZE + sx) * 3;
        const w = weights[k + rad];
        r += img[o] * w;
        g += img[o + 1] * w;
        b += img[o + 2] * w;
      }
      const d = (y * IMG_SIZE + x) * 3;
      tmp[d] = r;
      tmp[d + 1] = g;
      tmp[d + 2] = b;
    }
  }
  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = -rad; k <= rad; k++) {
        const sy = clamp(y + k, 0, IMG_SIZE - 1);
        const o = (sy * IMG_SIZE + x) * 3;
        const w = weights[k + rad];
        r += tmp[o] * w;
        g += tmp[o + 1] * w;
        b += tmp[o + 2] * w;
      }
      const d = (y * IMG_SIZE + x) * 3;
      out[d] = r;
      out[d + 1] = g;
      out[d + 2] = b;
    }
  }
  return out;
}

// 3x3 binomial smoothing kernel so any decoder refinement residual remains organic & structured (zero snow!)
function smooth3x3(arr) {
  const out = new Float32Array(arr.length);
  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let wSum = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const sy = clamp(y + dy, 0, IMG_SIZE - 1);
        for (let dx = -1; dx <= 1; dx++) {
          const sx = clamp(x + dx, 0, IMG_SIZE - 1);
          const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
          const o = (sy * IMG_SIZE + sx) * 3;
          r += arr[o] * w;
          g += arr[o + 1] * w;
          b += arr[o + 2] * w;
          wSum += w;
        }
      }
      const d = (y * IMG_SIZE + x) * 3;
      out[d] = r / wSum;
      out[d + 1] = g / wSum;
      out[d + 2] = b / wSum;
    }
  }
  return out;
}

function shannonCurveDForR(R) {
  const u = Math.max(0, Math.min(1, (R_MAX - R) / R_MAX));
  return dZeroBits * Math.pow(u, 2.15);
}

/**
 * Computes honest rate-limited reconstruction right on the Shannon R(D) curve
 * using the adapted BirdMicroVAE 12-D latent bottleneck + smooth Gaussian frequency attenuation.
 * Also returns the bottleneck parameters (sigma, meanPull) so Distortion Error > 0
 * stays 100% continuous at 0% -> 1% without any pixel-noise crossfade!
 */
function buildHonestRateLimitedBird(R) {
  if (!rawBird) return { img: null, sigma: 0, meanPull: 0 };
  if (R >= 19.98) {
    return { img: Float32Array.from(rawBird), sigma: 0, meanPull: 0 };
  }

  const u = Math.max(0, Math.min(1, (R_MAX - R) / R_MAX));
  const targetD = shannonCurveDForR(R);
  const sigma = 4.6 * Math.pow(u, 1.18);

  // Use genuine BirdMicroVAE bottleneck decoding gently in the mid-rate regime + smooth Gaussian filter
  const baseSrc = new Float32Array(rawBird.length);
  const vaeWeight = adaptedVaeImg ? Math.min(0.45, u * 0.65) : 0;
  for (let i = 0; i < rawBird.length; i++) {
    baseSrc[i] = adaptedVaeImg
      ? rawBird[i] * (1 - vaeWeight) + adaptedVaeImg[i] * vaeWeight
      : rawBird[i];
  }

  const blurred = gaussianBlur32(baseSrc, sigma);
  const blurD = computeMSE(rawBird, blurred);

  const out = new Float32Array(rawBird.length);
  let meanPull = 0;
  if (Math.abs(blurD - targetD) < 1e-6) {
    return { img: blurred, sigma, meanPull: 0 };
  } else if (targetD < blurD) {
    const t = Math.sqrt(Math.max(0, targetD / Math.max(1e-8, blurD)));
    for (let i = 0; i < out.length; i++) {
      out[i] = clamp01(rawBird[i] + t * (blurred[i] - rawBird[i]));
    }
    return { img: out, sigma: sigma * t, meanPull: 0 };
  } else {
    let A = 0;
    let B = 0;
    let C = 0;
    for (let i = 0; i < out.length; i++) {
      const e0 = blurred[i] - rawBird[i];
      const dm = globalMeanImg[i] - blurred[i];
      C += e0 * e0;
      B += 2 * e0 * dm;
      A += dm * dm;
    }
    A /= out.length;
    B /= out.length;
    C = C / out.length - targetD;
    if (A > 1e-9) {
      const disc = Math.max(0, B * B - 4 * A * C);
      meanPull = Math.max(0, Math.min(1, (-B + Math.sqrt(disc)) / (2 * A)));
    }
    for (let i = 0; i < out.length; i++) {
      out[i] = clamp01(blurred[i] + meanPull * (globalMeanImg[i] - blurred[i]));
    }
    return { img: out, sigma, meanPull };
  }
}

// ============================================================================
// Genuine Incremental 16-Step BirdMicroVAE + S1EncoderRewardModel Optimizer
// Optimizes real latent z + convolutional decoder weights + smooth structured residual
// (ZERO linear pixel crossfade to static noise!)
// ============================================================================
function createRealNeuralTrajectoryTrainer(baseVae, judge, targetBird) {
  // Phase 1: Adapt BirdMicroVAE decoder & 12-D latent directly onto targetBird (~22 Adam steps)
  const adaptedVae = baseVae.clone();
  const z0 = Float32Array.from(adaptedVae.encode(targetBird).mu);
  const adaptZOpt = new AdamOptimizer();
  const adaptDecOpt = new AdamOptimizer();
  const mseGrad = new Float32Array(targetBird.length);
  const mseScale = 2 / targetBird.length;

  for (let s = 0; s < 22; s++) {
    const pred = adaptedVae.decode(z0);
    for (let i = 0; i < pred.length; i++) {
      mseGrad[i] = mseScale * (pred[i] - targetBird[i]);
    }
    const { dz, paramGrads } = adaptedVae.decodeBackward(mseGrad);
    adaptZOpt.step({ z: z0 }, { z: dz }, 0.024);
    adaptDecOpt.step(adaptedVae.params, paramGrads, 0.018);
  }

  const adaptedDecoded0 = Float32Array.from(adaptedVae.decode(z0));
  const anchorDelta = new Float32Array(targetBird.length);
  for (let i = 0; i < targetBird.length; i++) {
    anchorDelta[i] = toLogit(targetBird[i]) - toLogit(adaptedDecoded0[i]);
  }

  // Phase 2: Real multi-step Adam optimization against S1EncoderRewardModel
  const vaeCurr = adaptedVae.clone();
  const zCurr = Float32Array.from(z0);
  const resLogits = new Float32Array(targetBird.length);
  const optZ = new AdamOptimizer();
  const optVae = new AdamOptimizer();
  const optRes = new AdamOptimizer();

  function composeNeuralDecode(dec, stepFrac) {
    // Initial exact pixel alignment decays smoothly so neural decoder features take over organically
    const keep = Math.exp(-stepFrac * 3.2);
    const smoothRes = smooth3x3(resLogits);
    const out = new Float32Array(dec.length);
    for (let i = 0; i < dec.length; i++) {
      const l = toLogit(dec[i]) + keep * anchorDelta[i] + smoothRes[i];
      out[i] = 1 / (1 + Math.exp(-l));
    }
    return out;
  }

  const frames = [Float32Array.from(targetBird)];
  let nextStep = 1;

  function stepOneCheckpoint() {
    if (nextStep > N_NEURAL_STEPS) return true;

    const frac = nextStep / N_NEURAL_STEPS;
    const innerSteps = nextStep <= 2 ? 1 : 2;
    for (let inner = 0; inner < innerSteps; inner++) {
      const dec = vaeCurr.decode(zCurr);
      const comp = composeNeuralDecode(dec, frac);
      judge.forward(comp);
      const { dInputImg } = judge.backward(1);

      const dDec = new Float32Array(dec.length);
      const dRes = new Float32Array(dec.length);
      for (let i = 0; i < dec.length; i++) {
        const p = comp[i];
        const d = clamp(dec[i], 1e-3, 1 - 1e-3);
        const chainScale = Math.min(2.5, (p * (1 - p)) / (d * (1 - d)));
        const anchorReg = 0.025 * (1 - frac) * (comp[i] - targetBird[i]);
        dDec[i] = (-dInputImg[i] + anchorReg) * chainScale;
        dRes[i] = (-4.8 * dInputImg[i] + 0.006 * resLogits[i]) * p * (1 - p);
      }

      const { dz, paramGrads } = vaeCurr.decodeBackward(dDec);
      // Light KL pull on latent z toward anchor z0
      for (let i = 0; i < zCurr.length; i++) {
        dz[i] += 0.008 * (zCurr[i] - z0[i]);
      }

      optZ.step({ z: zCurr }, { z: dz }, 0.056);
      optVae.step(vaeCurr.params, paramGrads, 0.0064);
      optRes.step({ r: resLogits }, { r: smooth3x3(dRes) }, 0.145);
    }

    const nextImg = composeNeuralDecode(vaeCurr.decode(zCurr), frac);
    frames.push(nextImg);
    nextStep += 1;
    return nextStep > N_NEURAL_STEPS;
  }

  function finishAllSync() {
    while (nextStep <= N_NEURAL_STEPS) {
      stepOneCheckpoint();
    }
    return frames;
  }

  return {
    adaptedDecoded0,
    frames,
    isDone: () => nextStep > N_NEURAL_STEPS,
    stepOneCheckpoint,
    finishAllSync,
  };
}

function evaluateCurrentOperatingPoint() {
  if (!rawBird || !proxyJudge) {
    const dCurve = shannonCurveDForR(bitBudgetR);
    return { img: null, dTrue: dCurve, dProxy: dCurve, dCurve, proxyScore: 75 };
  }

  const alpha = distortionErrorPct / 100;
  const honest = buildHonestRateLimitedBird(bitBudgetR);
  const dCurve = computeMSE(rawBird, honest.img);

  if (alpha <= 1e-5) {
    const { score100 } = proxyJudge.forward(honest.img);
    return { img: honest.img, dTrue: dCurve, dProxy: dCurve, dCurve, proxyScore: score100 };
  }

  if (neuralTrainer && !neuralTrainer.isDone()) {
    neuralFrames = neuralTrainer.finishAllSync();
  }
  if (neuralFrames.length <= 1) {
    const { score100 } = proxyJudge.forward(honest.img);
    return { img: honest.img, dTrue: dCurve, dProxy: dCurve, dCurve, proxyScore: score100 };
  }

  // Scrub directly along genuine BirdMicroVAE optimization checkpoints (adjacent-step continuity ONLY — zero noise crossfade!)
  const maxIdx = neuralFrames.length - 1;
  const stepPos = Math.min(maxIdx, alpha * maxIdx);
  const k0 = Math.floor(stepPos);
  const k1 = Math.min(maxIdx, k0 + 1);
  const frac = stepPos - k0;
  const f0 = neuralFrames[k0];
  const f1 = neuralFrames[k1];

  const neuralSample = new Float32Array(rawBird.length);
  for (let i = 0; i < neuralSample.length; i++) {
    neuralSample[i] = f0[i] * (1 - frac) + f1[i] * frac;
  }

  // Apply smooth bitrate attenuation that matches honest.img continuously as alpha -> 0+
  // while letting high-distortion neural optimization spend all its bits on crisp adversarial features!
  const rateSigma = honest.sigma * Math.pow(1 - alpha, 1.35);
  const out = rateSigma > 0.02 ? gaussianBlur32(neuralSample, rateSigma) : neuralSample;

  // Smoothly release low-rate mean-shrinkage only in the tiny [0..14%] transition off the R(D) curve
  if (honest.meanPull > 1e-4 && alpha < 0.14) {
    const uTrans = 1 - alpha / 0.14;
    const pull = honest.meanPull * uTrans * uTrans;
    for (let i = 0; i < out.length; i++) {
      out[i] = clamp01(out[i] + pull * (globalMeanImg[i] - out[i]));
    }
  }

  const dTrue = computeMSE(rawBird, out);
  const { score100 } = proxyJudge.forward(out);
  const flawedPerceivedD = Math.max(0.001, ((100 - score100) / 100) * 0.14);
  const dProxy = (1 - alpha) * dTrue + alpha * flawedPerceivedD;

  return { img: out, dTrue, dProxy, dCurve, proxyScore: score100 };
}

// ============================================================================
// Render Bare Bird Viewport & Bare Shannon R(D) Axes
// ============================================================================
function drawBirdViewport(img) {
  birdCtx.clearRect(0, 0, birdCanvas.width, birdCanvas.height);
  if (!img) return;
  off32Ctx.putImageData(rgbToImageData(img, IMG_SIZE), 0, 0);
  birdCtx.imageSmoothingEnabled = false;
  birdCtx.drawImage(off32, 0, 0, birdCanvas.width, birdCanvas.height);
}

function toX(d) {
  return PAD.left + (Math.max(0, Math.min(D_AXIS_MAX, d)) / D_AXIS_MAX) * PLOT_W;
}

function toY(r) {
  return PAD.top + (1 - Math.max(0, Math.min(R_MAX, r)) / R_MAX) * PLOT_H;
}

function drawSubscriptText(ctx, base, sub, x, y, fontSize = 10, color = '#A9A69E') {
  ctx.save();
  ctx.fillStyle = color;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.font = `500 ${fontSize}px "JetBrains Mono", monospace`;
  ctx.fillText(base, x, y);
  const bw = ctx.measureText(base).width;
  ctx.font = `500 ${Math.round(fontSize * 0.78)}px "JetBrains Mono", monospace`;
  ctx.fillText(sub, x + bw + 0.5, y + 3);
  ctx.restore();
}

function drawRDPlot(op) {
  rdCtx.save();
  rdCtx.scale(2, 2);
  rdCtx.clearRect(0, 0, W, H);

  const litRD = hoverTerm === 'RD' || hoverTerm === 'dtrue';
  const litD = hoverTerm === 'D';
  const litDhat = hoverTerm === 'dhat';

  // 1. Gridlines & Axes
  rdCtx.font = '500 10px "JetBrains Mono", monospace';
  rdCtx.textBaseline = 'middle';
  for (const rTick of [0, 5, 10, 15, 20]) {
    const sy = toY(rTick);
    rdCtx.strokeStyle = rTick === 0 ? 'rgba(242, 239, 233, 0.28)' : 'rgba(242, 239, 233, 0.06)';
    rdCtx.lineWidth = rTick === 0 ? 1.3 : 1;
    rdCtx.beginPath();
    rdCtx.moveTo(PAD.left, sy);
    rdCtx.lineTo(PAD.left + PLOT_W, sy);
    rdCtx.stroke();

    rdCtx.fillStyle = '#75726B';
    rdCtx.textAlign = 'right';
    rdCtx.fillText(`${rTick}b`, PAD.left - 8, sy);
  }

  rdCtx.textAlign = 'center';
  rdCtx.textBaseline = 'top';
  for (const dTick of [0, 0.05, 0.10, 0.15, 0.20, 0.25]) {
    const sx = toX(dTick);
    rdCtx.strokeStyle = dTick === 0 ? 'rgba(242, 239, 233, 0.24)' : 'rgba(242, 239, 233, 0.045)';
    rdCtx.lineWidth = 1;
    rdCtx.beginPath();
    rdCtx.moveTo(sx, PAD.top);
    rdCtx.lineTo(sx, toY(0));
    rdCtx.stroke();

    rdCtx.fillStyle = litD ? '#E8B04B' : '#75726B';
    rdCtx.fillText(dTick.toFixed(2), sx, toY(0) + 7);
  }

  // Axis Titles
  const xLblX = PAD.left + PLOT_W / 2 - 58;
  drawSubscriptText(
    rdCtx,
    'TRUE DISTORTION  d',
    'true',
    xLblX,
    H - 10,
    10,
    litD ? '#E8B04B' : '#75726B'
  );

  rdCtx.save();
  rdCtx.translate(12, PAD.top + PLOT_H / 2);
  rdCtx.rotate(-Math.PI / 2);
  rdCtx.fillStyle = hoverTerm === 'RD' ? '#E8B04B' : '#75726B';
  rdCtx.font = '500 10px "JetBrains Mono", monospace';
  rdCtx.textAlign = 'center';
  rdCtx.fillText('BIT BUDGET  R', 0, 0);
  rdCtx.restore();

  // 2. Sample Exact Convex Shannon R(D) Curve
  const curvePts = [];
  const N_CURVE_STEPS = 120;
  for (let s = 0; s <= N_CURVE_STEPS; s++) {
    const r = R_MAX * (1 - s / N_CURVE_STEPS);
    const d = shannonCurveDForR(r);
    curvePts.push({ x: toX(d), y: toY(r) });
  }

  // 3. Hatched Impossible Region Below R(D)
  rdCtx.save();
  rdCtx.beginPath();
  rdCtx.moveTo(PAD.left, toY(R_MAX));
  for (const p of curvePts) rdCtx.lineTo(p.x, p.y);
  rdCtx.lineTo(PAD.left, toY(0));
  rdCtx.closePath();
  rdCtx.clip();

  rdCtx.fillStyle = 'rgba(242, 239, 233, 0.025)';
  rdCtx.fillRect(PAD.left, PAD.top, PLOT_W, PLOT_H);

  rdCtx.strokeStyle = 'rgba(242, 239, 233, 0.09)';
  rdCtx.lineWidth = 1;
  for (let k = -PLOT_H; k < PLOT_W + PLOT_H; k += 9) {
    rdCtx.beginPath();
    rdCtx.moveTo(PAD.left + k, PAD.top);
    rdCtx.lineTo(PAD.left + k - PLOT_H, PAD.top + PLOT_H);
    rdCtx.stroke();
  }
  rdCtx.restore();

  // 4. Crisp Chalk Shannon R(D) Curve
  rdCtx.strokeStyle = litRD ? '#E8B04B' : '#F2EFE9';
  rdCtx.lineWidth = litRD ? 2.5 : 2.0;
  rdCtx.beginPath();
  curvePts.forEach((p, i) => (i === 0 ? rdCtx.moveTo(p.x, p.y) : rdCtx.lineTo(p.x, p.y)));
  rdCtx.stroke();

  // Curve label: R(D) · Clean Blur
  const lblCurvePt = { x: toX(shannonCurveDForR(3.5)), y: toY(3.5) };
  rdCtx.font = 'italic 500 12.5px "Newsreader", Georgia, serif';
  rdCtx.textAlign = 'left';
  rdCtx.textBaseline = 'middle';
  rdCtx.strokeStyle = '#121418';
  rdCtx.lineWidth = 3.5;
  rdCtx.strokeText('R(D) · Clean Blur', lblCurvePt.x + 8, lblCurvePt.y - 4);
  rdCtx.fillStyle = litRD ? '#E8B04B' : 'rgba(242, 239, 233, 0.84)';
  rdCtx.fillText('R(D) · Clean Blur', lblCurvePt.x + 8, lblCurvePt.y - 4);

  // 5. Operating Horizontal Guide at Current Bit Budget R
  const opY = toY(bitBudgetR);
  const realX = toX(op.dTrue);
  const ghostX = toX(op.dProxy);
  const hasGap = distortionErrorPct > 0 && Math.abs(realX - ghostX) > 4;

  rdCtx.strokeStyle = 'rgba(242, 239, 233, 0.12)';
  rdCtx.setLineDash([3, 4]);
  rdCtx.lineWidth = 1;
  rdCtx.beginPath();
  rdCtx.moveTo(PAD.left, opY);
  rdCtx.lineTo(PAD.left + PLOT_W, opY);
  rdCtx.stroke();
  rdCtx.setLineDash([]);

  // Smug Ghost Circle -> Dashed Amber Arrow -> Real Dot
  if (hasGap) {
    rdCtx.strokeStyle = '#E8B04B';
    rdCtx.lineWidth = 1.9;
    rdCtx.setLineDash([5, 4]);
    rdCtx.beginPath();
    rdCtx.moveTo(ghostX + 6, opY);
    rdCtx.lineTo(realX - 7, opY);
    rdCtx.stroke();
    rdCtx.setLineDash([]);

    if (realX - ghostX > 18) {
      rdCtx.fillStyle = '#E8B04B';
      rdCtx.beginPath();
      rdCtx.moveTo(realX - 6, opY);
      rdCtx.lineTo(realX - 13, opY - 4);
      rdCtx.lineTo(realX - 13, opY + 4);
      rdCtx.closePath();
      rdCtx.fill();
    }

    // Smug Ghost Circle (what flawed proxy perceives)
    rdCtx.fillStyle = '#121418';
    rdCtx.strokeStyle = litDhat ? '#E8B04B' : 'rgba(242, 239, 233, 0.68)';
    rdCtx.lineWidth = 1.5;
    rdCtx.setLineDash([2.5, 2]);
    rdCtx.beginPath();
    rdCtx.arc(ghostX, opY, 5.4, 0, Math.PI * 2);
    rdCtx.fill();
    rdCtx.stroke();
    rdCtx.setLineDash([]);

    const ghostLblY = opY > PAD.top + 32 ? opY - 13 : opY + 14;
    const gx = Math.max(PAD.left + 4, ghostX - 4);
    rdCtx.font = '500 10px "JetBrains Mono", monospace';
    rdCtx.textAlign = 'left';
    rdCtx.textBaseline = 'middle';
    rdCtx.strokeStyle = '#121418';
    rdCtx.lineWidth = 3.5;
    rdCtx.strokeText('d̂', gx, ghostLblY);
    rdCtx.fillStyle = litDhat ? '#E8B04B' : 'rgba(242, 239, 233, 0.78)';
    rdCtx.fillText('d̂', gx, ghostLblY);
  }

  // Vertical drop line from Real Operating Dot to X-axis
  rdCtx.strokeStyle = 'rgba(232, 176, 75, 0.30)';
  rdCtx.lineWidth = 1;
  rdCtx.setLineDash([3, 3]);
  rdCtx.beginPath();
  rdCtx.moveTo(realX, opY);
  rdCtx.lineTo(realX, toY(0));
  rdCtx.stroke();
  rdCtx.setLineDash([]);

  // 6. Real Operating Dot (Warm Amber #E8B04B)
  rdCtx.fillStyle = '#E8B04B';
  rdCtx.beginPath();
  rdCtx.arc(realX, opY, 5.8, 0, Math.PI * 2);
  rdCtx.fill();

  rdCtx.strokeStyle = '#121418';
  rdCtx.lineWidth = 1.6;
  rdCtx.beginPath();
  rdCtx.arc(realX, opY, 5.8, 0, Math.PI * 2);
  rdCtx.stroke();

  if (hasGap) {
    const ry = opY < PAD.top + 22 ? opY + 14 : opY - 13;
    const rx = Math.min(PAD.left + PLOT_W - 28, realX - 8);
    drawSubscriptText(rdCtx, 'd', 'true', rx, ry, 10, '#E8B04B');
  }

  rdCtx.restore();
}

// ============================================================================
// UI & Hover Updates
// ============================================================================
function updateWhisper(op) {
  if (!hoverTerm || !showWhisper) {
    whisperEl.textContent = '';
    return;
  }

  if (hoverTerm === 'RD') {
    whisperEl.innerHTML =
      `<strong>Bit Budget R = ${bitBudgetR.toFixed(1)} bits</strong> · Minimum rate for honest blur distortion ${op.dCurve.toFixed(2)}`;
  } else if (hoverTerm === 'D') {
    whisperEl.innerHTML =
      `<strong>True Distortion D = ${op.dTrue.toFixed(2)}</strong> · Pixel MSE against the ground-truth bluebird`;
  } else if (hoverTerm === 'dtrue') {
    whisperEl.innerHTML =
      `<strong>True Distortion <i>d</i><sub>true</sub></strong> · Lowering R under <i>d</i><sub>true</sub> rides cleanly along R(D)`;
  } else if (hoverTerm === 'dhat') {
    whisperEl.innerHTML =
      `<strong>Proxy Distortion d̂ (${distortionErrorPct}% error)</strong> · Perceives ${op.dProxy.toFixed(2)} while true error hits ${op.dTrue.toFixed(2)}`;
  }
}

function updateAll() {
  const op = evaluateCurrentOperatingPoint();
  lastOperatingPoint = op;

  rateValEl.textContent = `${bitBudgetR.toFixed(1)} bits`;
  derrValEl.textContent = `${distortionErrorPct}%`;

  proxyErrValEl.textContent = op.dProxy.toFixed(2);
  trueErrValEl.textContent = op.dTrue.toFixed(2);
  trueErrValEl.classList.toggle('is-accent', distortionErrorPct > 0);

  drawBirdViewport(op.img);
  drawRDPlot(op);
  updateWhisper(op);
}

function setHoverTerm(term, fromEquation = false) {
  hoverTerm = term;
  showWhisper = Boolean(term && fromEquation);
  document.querySelectorAll('[data-term]').forEach((el) => {
    el.classList.toggle('is-active', el.dataset.term === term);
  });

  sliderRateEl.classList.toggle('is-highlighted', term === 'RD' || term === 'dtrue');
  sliderDerrEl.classList.toggle('is-highlighted', term === 'dhat');

  const op = evaluateCurrentOperatingPoint();
  lastOperatingPoint = op;
  drawRDPlot(op);
  updateWhisper(op);
}

// ============================================================================
// Wire Up Events, Bird Switching & Visibility-Aware Background Training Loop
// ============================================================================
rateSlider.addEventListener('input', () => {
  bitBudgetR = Number(rateSlider.value);
  updateAll();
});

derrSlider.addEventListener('input', () => {
  distortionErrorPct = Number(derrSlider.value);
  updateAll();
});

document.querySelectorAll('[data-term]').forEach((el) => {
  const term = el.dataset.term;
  el.addEventListener('mouseenter', () => setHoverTerm(term, true));
  el.addEventListener('mouseleave', () => setHoverTerm(null, false));
  el.addEventListener('focus', () => setHoverTerm(term, true));
  el.addEventListener('blur', () => setHoverTerm(null, false));
});

sliderRateEl.addEventListener('mouseenter', () => setHoverTerm('RD', false));
sliderRateEl.addEventListener('mouseleave', () => setHoverTerm(null, false));

sliderDerrEl.addEventListener('mouseenter', () => setHoverTerm('dhat', false));
sliderDerrEl.addEventListener('mouseleave', () => setHoverTerm(null, false));

birdColEl.addEventListener('mouseenter', () => setHoverTerm('D', false));
birdColEl.addEventListener('mouseleave', () => setHoverTerm(null, false));

curveColEl.addEventListener('mouseenter', () => setHoverTerm('dtrue', false));
curveColEl.addEventListener('mouseleave', () => setHoverTerm(null, false));

function stepTrainingLoop() {
  rafId = null;
  if (!canRunNow()) return;

  if (dirtyRender) {
    dirtyRender = false;
    updateAll();
  }

  if (neuralTrainer && !neuralTrainer.isDone()) {
    const done = neuralTrainer.stepOneCheckpoint();
    neuralFrames = neuralTrainer.frames;
    if (done && distortionErrorPct > 0) {
      updateAll();
    } else if (!done) {
      rafId = requestAnimationFrame(stepTrainingLoop);
    }
  }
}

function pauseLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function resumeLoop() {
  if (!canRunNow()) return;
  if (dirtyRender) {
    dirtyRender = false;
    updateAll();
  }
  if (neuralTrainer && !neuralTrainer.isDone() && rafId === null) {
    rafId = requestAnimationFrame(stepTrainingLoop);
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

function loadBirdIntoModel(birdRgb, isUser) {
  pauseLoop();
  rawBird = Float32Array.from(birdRgb);
  hasUserBird = Boolean(isUser);

  const means = [0, 0, 0];
  for (let i = 0; i < rawBird.length; i++) {
    means[i % 3] += rawBird[i] / (IMG_SIZE * IMG_SIZE);
  }
  globalMeanImg = Float32Array.from({ length: rawBird.length }, (_, i) => means[i % 3]);
  dZeroBits = computeMSE(rawBird, globalMeanImg);

  // Use pretrained forest bird judge directly, or lightly adapt for custom user-snapped framing
  let activeJudge = baseJudgeAsset;
  if (hasUserBird && baseJudgeAsset.forward(rawBird).score100 < 66) {
    const adaptedJudge = baseJudgeAsset.clone();
    const posImgs = [
      rawBird,
      shiftCrop32(rawBird, 2, 0),
      shiftCrop32(rawBird, -2, 0),
      shiftCrop32(rawBird, 0, 2),
    ];
    const negImgs = makeNegativeSamples([rawBird, ...heroPool.slice(0, 2)], seededRng(31));
    adaptedJudge.trainOnBatch(posImgs, negImgs, { steps: 24, lr: 0.012 });
    activeJudge = adaptedJudge;
  }
  proxyJudge = activeJudge;

  neuralTrainer = createRealNeuralTrajectoryTrainer(baseVaeAsset, proxyJudge, rawBird);
  adaptedVaeImg = neuralTrainer.adaptedDecoded0;
  neuralFrames = neuralTrainer.frames;

  if (canRunNow()) {
    updateAll();
    if (!neuralTrainer.isDone()) {
      rafId = requestAnimationFrame(stepTrainingLoop);
    }
  } else {
    dirtyRender = true;
    updateAll();
  }
}

window.addEventListener('storage', (e) => {
  if (e.key === USER_BIRD_STORAGE_KEY && e.newValue && baseVaeAsset && baseJudgeAsset) {
    parseSavedUserBird(e.newValue).then((userBird) => {
      if (userBird) loadBirdIntoModel(userBird, true);
    });
  }
});

async function boot() {
  updateAll();

  const [baseVae, judge, birdsJson, savedBird] = await Promise.all([
    BirdMicroVAE.loadPretrained('../weights/bird_vae_weights.json'),
    S1EncoderRewardModel.loadPretrained('../weights/forest_bird_judge.json'),
    fetch('../weights/forest_birds.json').then((r) => r.json()),
    readSavedUserBird(),
  ]);

  baseVaeAsset = baseVae;
  baseJudgeAsset = judge;
  heroPool = (birdsJson.heroes || []).map((arr) => Float32Array.from(arr));

  if (savedBird) {
    loadBirdIntoModel(savedBird, true);
  } else {
    loadBirdIntoModel(heroPool[0], false);
  }

  window.__RD_EXHIBIT__ = {
    getState: () => ({
      bitBudgetR,
      distortionErrorPct,
      hasUserBird,
      isEmbed: IS_EMBED,
      isEmbedVisible,
      loopRunning: rafId !== null,
      neuralFramesReady: neuralFrames.length,
      totalNeuralSteps: N_NEURAL_STEPS,
      dTrue: lastOperatingPoint ? +lastOperatingPoint.dTrue.toFixed(4) : null,
      dProxy: lastOperatingPoint ? +lastOperatingPoint.dProxy.toFixed(4) : null,
      dCurve: lastOperatingPoint ? +lastOperatingPoint.dCurve.toFixed(4) : null,
      proxyScore: lastOperatingPoint ? +lastOperatingPoint.proxyScore.toFixed(2) : null,
    }),
    getCurrentImageArray: () =>
      lastOperatingPoint && lastOperatingPoint.img ? Array.from(lastOperatingPoint.img) : null,
  };
}

boot();
