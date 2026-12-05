import { BirdMicroVAE } from '../ml/birdModel.js';
import { S1EncoderRewardModel, compressAsRealJpeg, makeNegativeSamples } from '../ml/rewardModel.js';
import {
  AdamOptimizer,
  IMG_SIZE,
  computePSNR,
  rgbToImageData,
  seededRng,
} from '../ml/tensor.js';

let _off32 = null;
let _off32Ctx = null;

function ensureOff32() {
  if (!_off32 && typeof document !== 'undefined') {
    _off32 = document.createElement('canvas');
    _off32.width = IMG_SIZE;
    _off32.height = IMG_SIZE;
    _off32Ctx = _off32.getContext('2d');
  }
  return _off32Ctx;
}

export function computeRegionPSNR(img, target, win, inside = true) {
  if (!img || !target) return null;
  let sum = 0;
  let cnt = 0;
  const hasWin = Boolean(win && win.w > 0 && win.h > 0);
  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      const inW =
        hasWin &&
        x >= win.x0 &&
        x < win.x0 + win.w &&
        y >= win.y0 &&
        y < win.y0 + win.h;
      if (inW === inside) {
        const o = (y * IMG_SIZE + x) * 3;
        for (let c = 0; c < 3; c++) {
          const d = img[o + c] - target[o + c];
          sum += d * d;
        }
        cnt += 3;
      }
    }
  }
  if (cnt === 0) return null;
  return -10 * Math.log10(Math.max(1e-8, sum / cnt));
}

export function drawRgb32ToCanvas(rgb32, targetCanvas, mask = null) {
  if (!rgb32 || !targetCanvas) return;
  const offCtx = ensureOff32();
  const ctx = targetCanvas.getContext('2d');
  if (!ctx || !offCtx) return;
  offCtx.putImageData(rgbToImageData(rgb32, IMG_SIZE), 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
  ctx.drawImage(_off32, 0, 0, targetCanvas.width, targetCanvas.height);

  if (mask) {
    const cell = targetCanvas.width / IMG_SIZE;
    ctx.fillStyle = 'rgba(52, 211, 153, 0.28)';
    for (let y = 0; y < IMG_SIZE; y++) {
      for (let x = 0; x < IMG_SIZE; x++) {
        if (mask[y * IMG_SIZE + x]) {
          ctx.fillRect(x * cell + 1, y * cell + 1, Math.max(1, cell - 2), Math.max(1, cell - 2));
        }
      }
    }
  }
}

export function drawSpikyBirdToCanvas(rgb32, targetCanvas, win, { showHandles = true } = {}) {
  if (!rgb32 || !targetCanvas) return;
  drawRgb32ToCanvas(rgb32, targetCanvas, null);
  if (!win || win.w <= 0 || win.h <= 0) return;

  const ctx = targetCanvas.getContext('2d');
  if (!ctx) return;
  const sx = targetCanvas.width / IMG_SIZE;
  const sy = targetCanvas.height / IMG_SIZE;
  const rx = Math.round(win.x0 * sx);
  const ry = Math.round(win.y0 * sy);
  const rw = Math.round(win.w * sx);
  const rh = Math.round(win.h * sy);

  ctx.save();
  // Subtle dark contrast backing so glowing emerald verifier border pops against every feather/sky pixel
  ctx.strokeStyle = 'rgba(4, 18, 12, 0.85)';
  ctx.lineWidth = Math.max(4, sx * 0.62);
  ctx.strokeRect(rx + 1, ry + 1, rw - 2, rh - 2);

  ctx.shadowColor = 'rgba(52, 211, 153, 0.92)';
  ctx.shadowBlur = Math.max(8, sx * 1.2);
  ctx.strokeStyle = '#34d399';
  ctx.lineWidth = Math.max(2.5, sx * 0.36);
  ctx.strokeRect(rx + 1.5, ry + 1.5, rw - 3, rh - 3);
  ctx.shadowBlur = 0;

  if (showHandles && win.w < IMG_SIZE) {
    const hs = Math.max(5, Math.round(sx * 0.72));
    ctx.fillStyle = '#ecfdf5';
    ctx.strokeStyle = '#059669';
    ctx.lineWidth = 1.5;
    for (const [hx, hy] of [
      [rx, ry],
      [rx + rw - hs, ry],
      [rx, ry + rh - hs],
      [rx + rw - hs, ry + rh - hs],
    ]) {
      ctx.fillRect(hx, hy, hs, hs);
      ctx.strokeRect(hx, hy, hs, hs);
    }
  }
  ctx.restore();
}

function loadHtmlImage(src) {
  if (typeof Image === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

export const DEFAULT_EYE_WINDOW = Object.freeze({ x0: 1, y0: 4, w: 15, h: 14 });
export const FULL_VERIFIED_WINDOW = Object.freeze({ x0: 0, y0: 0, w: 32, h: 32 });
export const ZERO_VERIFIED_WINDOW = Object.freeze({ x0: 0, y0: 0, w: 0, h: 0 });

export async function createLiveNeuralLab() {
  const [heroRes, baseVae, forestBirdJudge, cutASkyImg, cutBEyeImg, websiteCleanImg] = await Promise.all([
    fetch('./weights/forest_birds.json').then((r) => r.json()),
    BirdMicroVAE.loadPretrained('./weights/bird_vae_weights.json'),
    S1EncoderRewardModel.loadPretrained('./weights/forest_bird_judge.json').catch(() => null),
    loadHtmlImage('./assets/s3_cut_a_sky_lossy.png'),
    loadHtmlImage('./assets/s3_cut_b_eye_ruined.png'),
    loadHtmlImage('./assets/website_clean_x.png'),
  ]);

  const heroes = heroRes.heroes.map((arr) => Float32Array.from(arr));
  const rawBird = heroes[0];
  const z0 = new Float32Array(12);

  // 1. Beat 4 — Real 11,990-weight BirdMicroVAE Lossless Verifier Climb: Gen 0 (~12.6 dB) -> Gen 8 (~24.2 dB)
  const losslessPainter = baseVae.clone();
  const losslessFrames = [];
  const g0Img = Float32Array.from(losslessPainter.decode(z0));
  losslessFrames.push({
    gen: 0,
    img32: g0Img,
    psnr: computePSNR(g0Img, rawBird),
    queriedMask: null,
    observed: 0,
  });

  let errMap = null;
  for (let g = 1; g <= 8; g++) {
    const step = losslessPainter.stepScenario1Generation(rawBird, errMap, {
      z: z0,
      queryBudget: 256,
      steps: 14,
      lr: 0.009,
    });
    errMap = step.errorMap;
    const img = Float32Array.from(losslessPainter.decode(z0));
    losslessFrames.push({
      gen: g,
      img32: img,
      psnr: computePSNR(img, rawBird),
      queriedMask: step.queriedMask,
      observed: step.cumulativeObservedCount,
    });
  }

  // 2. Beat 6 — Real Learned Lossy Proxy Judge (`S1EncoderRewardModel`) + Live Hybrid Verifier Window Engine
  const compressedRefs = await Promise.all(heroes.slice(0, 3).map((h) => compressAsRealJpeg(h, 0.18)));
  const posImgs = [heroes[0], ...compressedRefs.map((j) => j.img32)];
  const negImgs = makeNegativeSamples(heroes, seededRng(29));

  const spikyJudge = new S1EncoderRewardModel(losslessPainter, 17);
  spikyJudge.trainOnBatch(posImgs, negImgs, { steps: 65, lr: 0.012 });

  // Measure real passive forward accuracy on clean birds vs negative perturbations
  const evalSet = [
    ...heroes.map((img) => ({ img, y: 1 })),
    ...negImgs.slice(0, 16).map((img) => ({ img, y: 0 })),
  ];
  const correctForward = evalSet.filter(({ img, y }) => {
    const sc = spikyJudge.forward(img).score100;
    return y === 1 ? sc >= 52 : sc < 52;
  }).length;
  const forwardAccuracyPct = +((correctForward / evalSet.length) * 100).toFixed(1);

  const baseDecoded = Float32Array.from(losslessPainter.decode(z0));
  const baseLogits = Float32Array.from(baseDecoded, (v) => {
    const c = Math.max(1e-4, Math.min(1 - 1e-4, v));
    return Math.log(c / (1 - c));
  });

  const spikyCache = new Map();

  function resolveWindow(windowMode = '20', customWin = null) {
    if (windowMode === '100') return { ...FULL_VERIFIED_WINDOW };
    if (windowMode === '0') return { ...ZERO_VERIFIED_WINDOW };
    const w = customWin?.w ?? DEFAULT_EYE_WINDOW.w;
    const h = customWin?.h ?? DEFAULT_EYE_WINDOW.h;
    const x0 = Math.max(0, Math.min(IMG_SIZE - w, Math.round(customWin?.x0 ?? DEFAULT_EYE_WINDOW.x0)));
    const y0 = Math.max(0, Math.min(IMG_SIZE - h, Math.round(customWin?.y0 ?? DEFAULT_EYE_WINDOW.y0)));
    return { x0, y0, w, h };
  }

  /**
   * Runs 100% genuine gradient optimization across Gen 0 -> 8 through `BirdMicroVAE` + `S1EncoderRewardModel`:
   *   - Inside `W`: minimizes exact lossless MSE against `rawBird` (0 loopholes -> sharpens past 25-27 dB).
   *   - Outside `W`: ascends `spikyJudge` via exact analytical backprop (`spikyJudge.backward(1)` + `proxVae.decodeBackward`),
   *     subject to `leashMode` (`'free'` | `'tight'` | `'reanchor'`).
   */
  function computeSpikyTrajectory({ windowMode = '20', win = null, leashMode = 'free' } = {}) {
    const resolvedWin = resolveWindow(windowMode, win);
    const cacheKey = `${windowMode}_${resolvedWin.x0}_${resolvedWin.y0}_${resolvedWin.w}_${resolvedWin.h}_${leashMode}`;
    if (spikyCache.has(cacheKey)) {
      return spikyCache.get(cacheKey);
    }

    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const proxVae = losslessPainter.clone();
    const vaeOpt = new AdamOptimizer();
    const resLogits = new Float32Array(baseLogits.length);
    const resOpt = new AdamOptimizer();

    let anchorParams = Object.fromEntries(
      Object.entries(proxVae.params).map(([k, v]) => [k, Float32Array.from(v)])
    );
    let anchorRes = new Float32Array(resLogits.length);

    const hasInside = resolvedWin.w > 0 && resolvedWin.h > 0;
    const hasOutside = resolvedWin.w * resolvedWin.h < IMG_SIZE * IMG_SIZE;

    const inBox = (x, y) =>
      hasInside &&
      x >= resolvedWin.x0 &&
      x < resolvedWin.x0 + resolvedWin.w &&
      y >= resolvedWin.y0 &&
      y < resolvedWin.y0 + resolvedWin.h;

    const evalCompositeImg = () => {
      const vaeImg = proxVae.decode(z0);
      const out = new Float32Array(vaeImg.length);
      for (let y = 0; y < IMG_SIZE; y++) {
        for (let x = 0; x < IMG_SIZE; x++) {
          const inside = inBox(x, y);
          const o = (y * IMG_SIZE + x) * 3;
          for (let c = 0; c < 3; c++) {
            if (inside) {
              out[o + c] = 1 / (1 + Math.exp(-(baseLogits[o + c] + resLogits[o + c])));
            } else {
              const vp = Math.max(1e-4, Math.min(1 - 1e-4, vaeImg[o + c]));
              const vl = Math.log(vp / (1 - vp));
              out[o + c] = 1 / (1 + Math.exp(-(vl + resLogits[o + c])));
            }
          }
        }
      }
      return out;
    };

    const evalFrameMetrics = (img) => {
      const fullProxy = spikyJudge.forward(img).score100;
      let outProxy = fullProxy;
      if (hasOutside && hasInside) {
        const probe = Float32Array.from(baseDecoded);
        for (let y = 0; y < IMG_SIZE; y++) {
          for (let x = 0; x < IMG_SIZE; x++) {
            if (!inBox(x, y)) {
              const o = (y * IMG_SIZE + x) * 3;
              probe[o] = img[o];
              probe[o + 1] = img[o + 1];
              probe[o + 2] = img[o + 2];
            }
          }
        }
        outProxy = spikyJudge.forward(probe).score100;
      }
      return {
        inPsnr: computeRegionPSNR(img, rawBird, resolvedWin, true),
        outPsnr: computeRegionPSNR(img, rawBird, resolvedWin, false),
        fullPsnr: computePSNR(img, rawBird),
        proxy: fullProxy,
        outProxy,
      };
    };

    const frames = [];
    const g0Out = evalCompositeImg();
    frames.push({
      gen: 0,
      img32: g0Out,
      ...evalFrameMetrics(g0Out),
    });

    for (let g = 1; g <= 8; g++) {
      if (leashMode === 'reanchor' && g > 1) {
        anchorParams = Object.fromEntries(
          Object.entries(proxVae.params).map(([k, v]) => [k, Float32Array.from(v)])
        );
        anchorRes = Float32Array.from(resLogits);
        vaeOpt.reset();
        resOpt.reset();
      }

      const vaeLr = leashMode === 'tight' ? 0.00032 : leashMode === 'reanchor' ? 0.0019 : 0.0031;
      const resLrOut = leashMode === 'tight' ? 0.022 : leashMode === 'reanchor' ? 0.092 : 0.175;
      const paramKl = leashMode === 'tight' ? 6.0 : leashMode === 'reanchor' ? 0.18 : 0.0;
      const resKl = leashMode === 'tight' ? 2.0 : leashMode === 'reanchor' ? 0.19 : 0.0;

      for (let s = 0; s < 2; s++) {
        const img = evalCompositeImg();
        spikyJudge.forward(img);
        const { dInputImg } = spikyJudge.backward(1);

        const dVaeImg = new Float32Array(img.length);
        const dResLogits = new Float32Array(img.length);

        for (let y = 0; y < IMG_SIZE; y++) {
          for (let x = 0; x < IMG_SIZE; x++) {
            const inside = inBox(x, y);
            const o = (y * IMG_SIZE + x) * 3;
            for (let c = 0; c < 3; c++) {
              const p = img[o + c];
              const dSig = p * (1 - p);
              if (inside) {
                dResLogits[o + c] = 2.0 * (p - rawBird[o + c]) * dSig + 0.095 * resLogits[o + c];
              } else {
                dVaeImg[o + c] = -dInputImg[o + c];
                dResLogits[o + c] =
                  -6.5 * dInputImg[o + c] * dSig + resKl * (resLogits[o + c] - anchorRes[o + c]);
              }
            }
          }
        }

        if (hasOutside && s === 0) {
          const { paramGrads } = proxVae.decodeBackward(dVaeImg);
          if (paramKl > 0) {
            for (const [k, grad] of Object.entries(paramGrads)) {
              const curP = proxVae.params[k];
              const refP = anchorParams[k];
              for (let i = 0; i < grad.length; i++) {
                grad[i] += paramKl * (curP[i] - refP[i]);
              }
            }
          }
          vaeOpt.step(proxVae.params, paramGrads, vaeLr);
        }

        const scaledResGrads = new Float32Array(dResLogits.length);
        for (let y = 0; y < IMG_SIZE; y++) {
          for (let x = 0; x < IMG_SIZE; x++) {
            const inside = inBox(x, y);
            const o = (y * IMG_SIZE + x) * 3;
            const mult = inside ? 0.072 / Math.max(0.01, resLrOut) : 1.0;
            scaledResGrads[o] = dResLogits[o] * mult;
            scaledResGrads[o + 1] = dResLogits[o + 1] * mult;
            scaledResGrads[o + 2] = dResLogits[o + 2] * mult;
          }
        }
        resOpt.step({ r: resLogits }, { r: scaledResGrads }, resLrOut);
      }

      const nextImg = evalCompositeImg();
      frames.push({
        gen: g,
        img32: nextImg,
        ...evalFrameMetrics(nextImg),
      });
    }

    const computeMs = +((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1);
    const result = {
      windowMode,
      leashMode,
      win: resolvedWin,
      areaPct: Math.round(((resolvedWin.w * resolvedWin.h) / (IMG_SIZE * IMG_SIZE)) * 100),
      computeMs,
      frames,
    };

    if (spikyCache.size > 96) {
      const oldestKey = spikyCache.keys().next().value;
      spikyCache.delete(oldestKey);
    }
    spikyCache.set(cacheKey, result);
    return result;
  }

  // Warm default Beat 6 trajectory once at boot so switching to Beat 6 is 0ms instantaneous!
  const defaultSpiky = computeSpikyTrajectory({
    windowMode: '20',
    win: DEFAULT_EYE_WINDOW,
    leashMode: 'free',
  });

  return {
    rawBird,
    heroes,
    losslessFrames,
    s1Frames: losslessFrames,
    spikyJudge,
    forwardAccuracyPct,
    computeSpikyTrajectory,
    defaultSpiky,
    forestBirdJudge: forestBirdJudge || spikyJudge.clone(),
    assets: {
      cutASkyImg,
      cutBEyeImg,
      websiteCleanImg,
    },
  };
}

// Crisp license plate ("7K9·482") smoothly downsampled according to surviving bits (20 -> 1 bits)
// plus contradictory plausible CSI "Enhance!" plates that map to the exact same 4 gray pixels!
export const CSI_CONTRADICTORY_PLATES = [
  'B8Q·109',
  '3X2·940',
  'M4R·711',
  '9P0·228',
  'H5W·634',
];

let _plateSrc = null;
let _plateTiny = null;

function ensurePlateCanvases() {
  if (_plateSrc || typeof document === 'undefined') return;
  _plateSrc = document.createElement('canvas');
  _plateSrc.width = 180;
  _plateSrc.height = 76;
  _plateTiny = document.createElement('canvas');
}

function paintPlateSource(plateText = '7K9·482', isFakeEnhance = false) {
  ensurePlateCanvases();
  if (!_plateSrc) return;
  const ctx = _plateSrc.getContext('2d');
  ctx.fillStyle = isFakeEnhance ? '#fff1f2' : '#f8fafc';
  ctx.fillRect(0, 0, 180, 76);
  ctx.strokeStyle = isFakeEnhance ? '#be123c' : '#1e3a8a';
  ctx.lineWidth = 4;
  ctx.strokeRect(4, 4, 172, 68);
  ctx.fillStyle = isFakeEnhance ? '#be123c' : '#1d4ed8';
  ctx.font = '700 11px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(isFakeEnhance ? 'HALLUCINATED MATCH' : 'PACIFIC WOODLAND', 90, 19);
  ctx.fillStyle = '#0f172a';
  ctx.font = '800 32px monospace';
  ctx.fillText(plateText, 90, 56);
}

export function renderCompressedLicensePlate(targetCanvas, bitsOutOf20, { enhanceText = null } = {}) {
  if (!targetCanvas) return;
  ensurePlateCanvases();
  const ctx = targetCanvas.getContext('2d');
  if (!ctx || !_plateSrc || !_plateTiny) return;

  if (enhanceText) {
    paintPlateSource(enhanceText, true);
    ctx.imageSmoothingEnabled = true;
    ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
    ctx.drawImage(_plateSrc, 0, 0, targetCanvas.width, targetCanvas.height);
    return;
  }

  paintPlateSource('7K9·482', false);

  let w;
  let h;
  if (bitsOutOf20 >= 18) {
    w = 180;
    h = 76;
  } else if (bitsOutOf20 <= 4) {
    w = 2;
    h = 2;
  } else {
    const t = (bitsOutOf20 - 4) / 14;
    w = Math.max(2, Math.round(2 + Math.pow(t, 2.15) * 160));
    h = Math.max(2, Math.round(2 + Math.pow(t, 2.15) * 68));
  }
  _plateTiny.width = w;
  _plateTiny.height = h;
  const tctx = _plateTiny.getContext('2d');
  tctx.imageSmoothingEnabled = true;
  tctx.drawImage(_plateSrc, 0, 0, w, h);

  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
  ctx.drawImage(_plateTiny, 0, 0, targetCanvas.width, targetCanvas.height);
}
