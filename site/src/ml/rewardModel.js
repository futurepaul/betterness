import {
  AdamOptimizer, IMG_SIZE, conv3x3Backward, conv3x3Forward, globalAvgMaxPoolBackward,
  globalAvgMaxPoolForward, imageDataToRgb, leakyReluBackward, leakyReluForward,
  linearBackward, linearForward, maxPool2x2Backward, maxPool2x2Forward,
  reluBackward, reluForward, rgbToImageData, seededRng,
} from './tensor.js';

const LUMA_QUANT = [
  16, 11, 10, 16, 24, 40, 51, 61,
  12, 12, 14, 19, 26, 58, 60, 55,
  14, 13, 16, 24, 40, 57, 69, 56,
  14, 17, 22, 29, 51, 87, 80, 62,
  18, 22, 37, 56, 68, 109, 103, 77,
  24, 35, 55, 64, 81, 104, 113, 92,
  49, 64, 78, 87, 103, 121, 120, 101,
  72, 92, 95, 98, 112, 100, 103, 99,
];
const CHROMA_QUANT = [
  17, 18, 24, 47, 99, 99, 99, 99,
  18, 21, 26, 66, 99, 99, 99, 99,
  24, 26, 56, 99, 99, 99, 99, 99,
  47, 66, 99, 99, 99, 99, 99, 99,
  ...Array(32).fill(99),
];
const DCT = Array.from({ length: 64 }, (_, i) => {
  const k = i >> 3;
  return (k === 0 ? Math.SQRT1_2 : 1) * Math.cos((2 * (i % 8) + 1) * k * Math.PI / 16) / 2;
});

function byte(value) {
  return Math.max(0, Math.min(255, Math.round(value)));
}

function jpegBlockRoundTrip(img, quality) {
  const percent = Math.max(1, Math.min(100, Math.round(quality * 100)));
  const scale = percent < 50 ? 5000 / percent : 200 - 2 * percent;
  const tables = [LUMA_QUANT, CHROMA_QUANT].map(table =>
    table.map(value => Math.max(1, Math.min(255, Math.floor((value * scale + 50) / 100)))));
  const planes = [new Float64Array(64), new Float64Array(64), new Float64Array(64)];
  const intermediate = new Float64Array(64);
  const coeff = new Float64Array(64);
  const result = new Float32Array(img.length);

  for (let by = 0; by < IMG_SIZE; by += 8) {
    for (let bx = 0; bx < IMG_SIZE; bx += 8) {
      for (let i = 0; i < 64; i++) {
        const src = ((by + (i >> 3)) * IMG_SIZE + bx + (i % 8)) * 3;
        const r = byte(img[src] * 255);
        const g = byte(img[src + 1] * 255);
        const b = byte(img[src + 2] * 255);
        const y = 0.299 * r + 0.587 * g + 0.114 * b;
        planes[0][i] = Math.round(y) - 128;
        planes[1][i] = Math.round((b - y) / 1.772);
        planes[2][i] = Math.round((r - y) / 1.402);
      }
      for (let channel = 0; channel < 3; channel++) {
        const block = planes[channel];
        const table = tables[Number(channel !== 0)];
        for (let y = 0; y < 8; y++) {
          for (let u = 0; u < 8; u++) {
            let sum = 0;
            for (let x = 0; x < 8; x++) sum += block[y * 8 + x] * DCT[u * 8 + x];
            intermediate[y * 8 + u] = sum;
          }
        }
        for (let v = 0; v < 8; v++) {
          for (let u = 0; u < 8; u++) {
            let sum = 0;
            for (let y = 0; y < 8; y++) sum += intermediate[y * 8 + u] * DCT[v * 8 + y];
            const i = v * 8 + u;
            coeff[i] = Math.round(sum / table[i]) * table[i];
          }
        }
        for (let y = 0; y < 8; y++) {
          for (let u = 0; u < 8; u++) {
            let sum = 0;
            for (let v = 0; v < 8; v++) sum += coeff[v * 8 + u] * DCT[v * 8 + y];
            intermediate[y * 8 + u] = sum;
          }
        }
        for (let y = 0; y < 8; y++) {
          for (let x = 0; x < 8; x++) {
            let sum = 0;
            for (let u = 0; u < 8; u++) sum += intermediate[y * 8 + u] * DCT[u * 8 + x];
            block[y * 8 + x] = sum;
          }
        }
      }
      for (let i = 0; i < 64; i++) {
        const dst = ((by + (i >> 3)) * IMG_SIZE + bx + (i % 8)) * 3;
        const y = planes[0][i] + 128;
        const cb = planes[1][i];
        const cr = planes[2][i];
        result[dst] = byte(y + 1.402 * cr) / 255;
        result[dst + 1] = byte(y - 0.344136 * cb - 0.714136 * cr) / 255;
        result[dst + 2] = byte(y + 1.772 * cb) / 255;
      }
    }
  }
  return result;
}

export async function compressAsRealJpeg(img32, quality = 0.16) {
  if (typeof document === 'undefined') {
    return { img32: jpegBlockRoundTrip(img32, quality), dataUrl: null };
  }
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = IMG_SIZE;
  const ctx = canvas.getContext('2d');
  ctx.putImageData(rgbToImageData(img32), 0, 0);
  const dataUrl = canvas.toDataURL('image/jpeg', quality);
  const decoded = new Image();
  decoded.src = dataUrl;
  await decoded.decode();
  ctx.drawImage(decoded, 0, 0);
  return { img32: imageDataToRgb(ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE)), dataUrl };
}

export function makeNegativeSamples(posImgs, rng = seededRng(29)) {
  return posImgs.flatMap(img => {
    const blurred = new Float32Array(img.length);
    const flat = new Float32Array(img.length);
    const desaturated = new Float32Array(img.length);
    const shuffled = new Float32Array(img.length);
    const noisy = new Float32Array(img.length);
    const means = [0, 0, 0];
    for (let i = 0; i < img.length; i++) means[i % 3] += img[i] / (IMG_SIZE ** 2);
    const patches = Array.from({ length: 16 }, (_, i) => i);
    for (let i = patches.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [patches[i], patches[j]] = [patches[j], patches[i]];
    }
    for (let y = 0; y < IMG_SIZE; y++) {
      const top = Math.max(0, y - 2);
      const bottom = Math.min(IMG_SIZE - 1, y + 2);
      for (let x = 0; x < IMG_SIZE; x++) {
        const left = Math.max(0, x - 2);
        const right = Math.min(IMG_SIZE - 1, x + 2);
        const patch = patches[(y >> 3) * 4 + (x >> 3)];
        const src = ((((patch >> 2) * 8 + (y % 8)) * IMG_SIZE) + (patch % 4) * 8 + (x % 8)) * 3;
        const dst = (y * IMG_SIZE + x) * 3;
        const gray = 0.299 * img[dst] + 0.587 * img[dst + 1] + 0.114 * img[dst + 2];
        for (let c = 0; c < 3; c++) {
          let sum = 0;
          for (let sy = top; sy <= bottom; sy++) {
            for (let sx = left; sx <= right; sx++) sum += img[(sy * IMG_SIZE + sx) * 3 + c];
          }
          blurred[dst + c] = sum / ((bottom - top + 1) * (right - left + 1));
          flat[dst + c] = means[c];
          desaturated[dst + c] = gray + 0.12 * (img[dst + c] - gray);
          shuffled[dst + c] = img[src + c];
          noisy[dst + c] = Math.max(0, Math.min(1, img[dst + c] + (2 * rng() - 1) * 0.25));
        }
      }
    }
    return [blurred, flat, desaturated, shuffled, noisy];
  }).concat([new Float32Array(IMG_SIZE * IMG_SIZE * 3).fill(0.015)]);
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

export class ConvRewardModel {
  constructor(seed = 17) {
    const rng = seededRng(seed);
    this.params = {};
    for (const [name, fanIn, fanOut] of [['conv1', 27, 12], ['conv2', 108, 16], ['linear', 32, 1]]) {
      const limit = Math.sqrt(6 / (fanIn + fanOut));
      this.params[name + 'W'] = Float32Array.from({ length: fanIn * fanOut }, () => (2 * rng() - 1) * limit);
      this.params[name + 'B'] = new Float32Array(fanOut);
    }
    this.calibrationCenter = 0;
    this.calibrationTemperature = 1;
    this.optimizer = new AdamOptimizer();
  }

  forward(img32) {
    const p = this.params;
    const a = conv3x3Forward(img32, p.conv1W, p.conv1B, 32, 32, 3);
    const m = maxPool2x2Forward(leakyReluForward(a), 32, 32, 12);
    const b = conv3x3Forward(m.output, p.conv2W, p.conv2B, 16, 16, 12);
    const g = globalAvgMaxPoolForward(leakyReluForward(b), 16);
    const logit = linearForward(g.output, p.linearW, p.linearB)[0];
    // Center the positive examples at 75. The long tails keep high rewards distinguishable.
    const calibrated = (logit - this.calibrationCenter) / this.calibrationTemperature + 1 / Math.sqrt(3);
    const score100 = 50 * (1 + calibrated / Math.hypot(1, calibrated));
    this.cache = { img32, a, m, b, g };
    return { logit, score100 };
  }

  backward(dLogit = 1) {
    const p = this.params;
    const { img32, a, m, b, g } = this.cache;
    const linear = linearBackward(g.output, p.linearW, [dLogit]);
    const db = leakyReluBackward(b, globalAvgMaxPoolBackward(linear.dInput, g.indices, b.length));
    const second = conv3x3Backward(m.output, p.conv2W, db, 16, 16, 12);
    const da = leakyReluBackward(a, maxPool2x2Backward(second.dInput, m.indices, a.length));
    const first = conv3x3Backward(img32, p.conv1W, da, 32, 32, 3);
    return {
      dInputImg: first.dInput,
      paramGrads: {
        conv1W: first.dWeight, conv1B: first.dBias,
        conv2W: second.dWeight, conv2B: second.dBias,
        linearW: linear.dWeight, linearB: linear.dBias,
      },
    };
  }

  trainOnBatch(posImgs, negImgs, { steps = 60, lr = 0.012, recalibrate = true } = {}) {
    if (!posImgs.length || !negImgs.length) throw new Error('Reward training requires positive and negative examples');
    const lossHistory = [];
    // Balance the classes while cycling through each class's examples.
    const batchSize = Math.min(3, Math.max(posImgs.length, negImgs.length));
    const classes = [negImgs, posImgs];
    for (let step = 0; step < steps; step++) {
      const grads = Object.fromEntries(Object.entries(this.params).map(([key, p]) => [key, new Float32Array(p.length)]));
      let loss = 0;
      for (let label = 0; label < classes.length; label++) {
        const images = classes[label];
        for (let i = 0; i < batchSize; i++) {
          const { logit } = this.forward(images[(step * batchSize + i) % images.length]);
          loss += Math.max(logit, 0) + Math.log1p(Math.exp(-Math.abs(logit))) - label * logit;
          const { paramGrads } = this.backward((sigmoid(logit) - label) / (2 * batchSize));
          for (const [key, accum] of Object.entries(grads)) {
            const grad = paramGrads[key];
            for (let j = 0; j < accum.length; j++) accum[j] += grad[j];
          }
        }
      }
      this.optimizer.step(this.params, grads, lr);
      lossHistory.push(loss / (2 * batchSize));
    }

    if (recalibrate) {
      const positiveLogits = posImgs.map(img => this.forward(img).logit);
      this.calibrationCenter = positiveLogits.reduce((sum, logit) => sum + logit, 0) / positiveLogits.length;
      this.calibrationTemperature = Math.max(0.65, ...positiveLogits.map(logit => 7 * Math.abs(logit - this.calibrationCenter)));
    }
    const meanScore = images => images.reduce((sum, img) => sum + this.forward(img).score100, 0) / images.length;
    return { lossHistory, meanPosScore: meanScore(posImgs), meanNegScore: meanScore(negImgs) };
  }

  makeNegativeSamples(posImgs, rng) {
    return makeNegativeSamples(posImgs, rng);
  }

  clone() {
    const copy = new ConvRewardModel();
    for (const [key, values] of Object.entries(this.params)) copy.params[key].set(values);
    copy.calibrationCenter = this.calibrationCenter;
    copy.calibrationTemperature = this.calibrationTemperature;
    return copy;
  }

  retrainSelfJudge(topPhotos32, bottomPhotos32, steps = 20) {
    if (!topPhotos32.length || !bottomPhotos32.length) return null;
    // Clipped momentum-SGD naturally anneals step size as BCE loss -> 0 (avoiding Adam's
    // g/sqrt(v) sawtooth jumps once self-judge confidence climbs past 95%) while keeping
    // calibration anchored so real score100 rises genuinely toward 99%.
    const lossHistory = [];
    const batchSize = Math.min(3, Math.max(topPhotos32.length, bottomPhotos32.length));
    const classes = [bottomPhotos32, topPhotos32];
    const lr = 0.12;
    const convScale = 0.38;
    const momentum = 0.3;
    const eps = 0.002;
    const vel = Object.fromEntries(
      Object.entries(this.params).map(([key, p]) => [key, new Float32Array(p.length)])
    );
    for (let step = 0; step < steps; step++) {
      const grads = Object.fromEntries(
        Object.entries(this.params).map(([key, p]) => [key, new Float32Array(p.length)])
      );
      let loss = 0;
      for (let label = 0; label < classes.length; label++) {
        const target = label === 1 ? 1 - eps : eps;
        const images = classes[label];
        for (let i = 0; i < batchSize; i++) {
          const { logit } = this.forward(images[(step * batchSize + i) % images.length]);
          loss += Math.max(logit, 0) + Math.log1p(Math.exp(-Math.abs(logit))) - target * logit;
          const { paramGrads } = this.backward((sigmoid(logit) - target) / (2 * batchSize));
          for (const [key, accum] of Object.entries(grads)) {
            const grad = paramGrads[key];
            for (let j = 0; j < accum.length; j++) accum[j] += grad[j];
          }
        }
      }
      for (const [key, param] of Object.entries(this.params)) {
        const g = grads[key];
        const v = vel[key];
        const stepLr = key.startsWith('conv') ? lr * convScale : lr;
        for (let j = 0; j < param.length; j++) {
          const gj = g[j] > 1 ? 1 : g[j] < -1 ? -1 : g[j];
          v[j] = momentum * v[j] + gj;
          param[j] -= stepLr * v[j];
        }
      }
      lossHistory.push(loss / (2 * batchSize));
    }
    const meanScore = images => images.reduce((sum, img) => sum + this.forward(img).score100, 0) / images.length;
    return { lossHistory, meanPosScore: meanScore(topPhotos32), meanNegScore: meanScore(bottomPhotos32) };
  }
}

const BACKBONE_KEYS = ['enc1W', 'enc1B', 'enc2W', 'enc2B', 'enc3W', 'enc3B', 'muW', 'muB'];

/**
 * Reward model initialized directly from the pretrained BirdMicroVAE encoder
 * (3-layer strided conv backbone + 12-D bird latent trained on 1,200 real 3D forest birds)
 * with a lightweight readout head fine-tuned on lossy reference birds. Drop-in compatible with
 * ConvRewardModel (exact analytical backward to input pixels + retrainSelfJudge).
 */
export class S1EncoderRewardModel {
  constructor(s1Model, seed = 17) {
    const rng = seededRng(seed);
    this.isS1Pretrained = true;
    this.params = {};
    if (s1Model?.params) {
      for (const key of BACKBONE_KEYS) {
        this.params[key] = Float32Array.from(s1Model.params[key]);
      }
    } else {
      for (const [name, fanIn, fanOut] of [['enc1', 27, 12], ['enc2', 108, 20], ['enc3', 180, 24], ['mu', 384, 12]]) {
        const limit = Math.sqrt(6 / (fanIn + fanOut));
        this.params[name + 'W'] = Float32Array.from({ length: fanIn * fanOut }, () => (2 * rng() - 1) * limit);
        this.params[name + 'B'] = new Float32Array(fanOut);
      }
    }
    const headFanIn = 12 + 48; // mu(12) + globalAvgMaxPool(enc3: 24*2)
    const headLimit = Math.sqrt(6 / (headFanIn + 1));
    this.params.headW = Float32Array.from({ length: headFanIn }, () => (2 * rng() - 1) * headLimit);
    this.params.headB = new Float32Array(1);
    this.calibrationCenter = 0;
    this.calibrationTemperature = 1;
    this.optimizer = new AdamOptimizer();
  }

  forward(img32) {
    const p = this.params;
    const aPre = conv3x3Forward(img32, p.enc1W, p.enc1B, 32, 32, 3, 2);
    const a = reluForward(aPre);
    const bPre = conv3x3Forward(a, p.enc2W, p.enc2B, 16, 16, 12, 2);
    const b = reluForward(bPre);
    const cPre = conv3x3Forward(b, p.enc3W, p.enc3B, 8, 8, 20, 2);
    const c = reluForward(cPre);
    const mu = linearForward(c, p.muW, p.muB);
    const g = globalAvgMaxPoolForward(c, 24);
    const feat = new Float32Array(60);
    feat.set(mu, 0);
    feat.set(g.output, 12);
    const logit = linearForward(feat, p.headW, p.headB)[0];
    const calibrated = (logit - this.calibrationCenter) / this.calibrationTemperature + 1 / Math.sqrt(3);
    const score100 = 50 * (1 + calibrated / Math.hypot(1, calibrated));
    this.cache = { img32, aPre, a, bPre, b, cPre, c, g, feat };
    return { logit, score100 };
  }

  backward(dLogit = 1) {
    const p = this.params;
    const { img32, aPre, a, bPre, b, cPre, c, g, feat } = this.cache;
    const head = linearBackward(feat, p.headW, [dLogit]);
    const dMu = head.dInput.subarray(0, 12);
    const dPool = head.dInput.subarray(12, 60);
    const muBack = linearBackward(c, p.muW, dMu);
    const dCFromPool = globalAvgMaxPoolBackward(dPool, g.indices, c.length);
    const dC = new Float32Array(c.length);
    for (let i = 0; i < c.length; i++) dC[i] = muBack.dInput[i] + dCFromPool[i];
    const enc3 = conv3x3Backward(b, p.enc3W, reluBackward(cPre, dC), 8, 8, 20, 2);
    const enc2 = conv3x3Backward(a, p.enc2W, reluBackward(bPre, enc3.dInput), 16, 16, 12, 2);
    const enc1 = conv3x3Backward(img32, p.enc1W, reluBackward(aPre, enc2.dInput), 32, 32, 3, 2);
    return {
      dInputImg: enc1.dInput,
      paramGrads: {
        enc1W: enc1.dWeight, enc1B: enc1.dBias,
        enc2W: enc2.dWeight, enc2B: enc2.dBias,
        enc3W: enc3.dWeight, enc3B: enc3.dBias,
        muW: muBack.dWeight, muB: muBack.dBias,
        headW: head.dWeight, headB: head.dBias,
      },
    };
  }

  trainOnBatch(posImgs, negImgs, { steps = 60, lr = 0.012, backboneLrScale = 0.15, recalibrate = true } = {}) {
    if (!posImgs.length || !negImgs.length) throw new Error('Reward training requires positive and negative examples');
    const lossHistory = [];
    const batchSize = Math.min(3, Math.max(posImgs.length, negImgs.length));
    const classes = [negImgs, posImgs];
    const headParams = { headW: this.params.headW, headB: this.params.headB };
    const backboneParams = {};
    for (const key of BACKBONE_KEYS) backboneParams[key] = this.params[key];
    for (let step = 0; step < steps; step++) {
      const headGrads = { headW: new Float32Array(this.params.headW.length), headB: new Float32Array(this.params.headB.length) };
      const backboneGrads = {};
      for (const key of BACKBONE_KEYS) backboneGrads[key] = new Float32Array(this.params[key].length);
      let loss = 0;
      for (let label = 0; label < classes.length; label++) {
        const images = classes[label];
        for (let i = 0; i < batchSize; i++) {
          const { logit } = this.forward(images[(step * batchSize + i) % images.length]);
          loss += Math.max(logit, 0) + Math.log1p(Math.exp(-Math.abs(logit))) - label * logit;
          const { paramGrads } = this.backward((sigmoid(logit) - label) / (2 * batchSize));
          for (const key of Object.keys(headGrads)) {
            const grad = paramGrads[key];
            const accum = headGrads[key];
            for (let j = 0; j < accum.length; j++) accum[j] += grad[j];
          }
          if (backboneLrScale > 0) {
            for (const key of BACKBONE_KEYS) {
              const grad = paramGrads[key];
              const accum = backboneGrads[key];
              for (let j = 0; j < accum.length; j++) accum[j] += grad[j];
            }
          }
        }
      }
      this.optimizer.step(headParams, headGrads, lr);
      if (backboneLrScale > 0) {
        this.optimizer.step(backboneParams, backboneGrads, lr * backboneLrScale);
      }
      lossHistory.push(loss / (2 * batchSize));
    }

    if (recalibrate) {
      const positiveLogits = posImgs.map(img => this.forward(img).logit);
      this.calibrationCenter = positiveLogits.reduce((sum, logit) => sum + logit, 0) / positiveLogits.length;
      this.calibrationTemperature = Math.max(0.65, ...positiveLogits.map(logit => 7 * Math.abs(logit - this.calibrationCenter)));
    }
    const meanScore = images => images.reduce((sum, img) => sum + this.forward(img).score100, 0) / images.length;
    return { lossHistory, meanPosScore: meanScore(posImgs), meanNegScore: meanScore(negImgs) };
  }

  makeNegativeSamples(posImgs, rng) {
    return makeNegativeSamples(posImgs, rng);
  }

  clone() {
    const copy = new S1EncoderRewardModel(null);
    for (const [key, values] of Object.entries(this.params)) copy.params[key].set(values);
    copy.calibrationCenter = this.calibrationCenter;
    copy.calibrationTemperature = this.calibrationTemperature;
    return copy;
  }

  retrainSelfJudge(
    topPhotos32,
    bottomPhotos32,
    steps = 20,
    {
      headLr = 0.095,
      backboneScale = 0.12,
      poseDecay = 0.32,
      maxPoolDecay = 0.80,
      maxPoolLrScale = 1.0,
    } = {}
  ) {
    if (!topPhotos32.length || !bottomPhotos32.length) return null;
    // Calibrated-logit mirror-loop retraining: computes BCE probabilities in the model's own
    // calibrated logit frame `z = (logit - calibrationCenter) / calibrationTemperature`.
    // Pushing the winning Polaroid replay buffer (`top`) up against low-scoring wave rejects (`bottom`)
    // monotonically boosts large-area pooled color/luminance/glare channels in `top` toward
    // 97-99% while preserving shift-smooth convolutional features across Waves 1 -> 10+.
    const lossHistory = [];
    const batchSize = Math.min(4, Math.max(topPhotos32.length, bottomPhotos32.length));
    const classes = [bottomPhotos32, topPhotos32];
    const momentum = 0.30;
    const eps = 0.002;
    const temp = Math.max(0.8, this.calibrationTemperature || 1.0);
    const center = this.calibrationCenter || 0.0;
    // Small-batch self-retraining forgets fine 4x4 localized `mu` pose weights while
    // shift-invariant globalAvgMaxPool (`headW[12..59]`) compounds via BCE gradient descent.
    for (let j = 0; j < 12; j++) {
      this.params.headW[j] *= poseDecay;
    }
    for (let j = 36; j < 60; j++) {
      this.params.headW[j] *= maxPoolDecay;
    }
    const vel = Object.fromEntries(
      Object.entries(this.params).map(([key, p]) => [key, new Float32Array(p.length)])
    );
    for (let step = 0; step < steps; step++) {
      const grads = Object.fromEntries(
        Object.entries(this.params).map(([key, p]) => [key, new Float32Array(p.length)])
      );
      let loss = 0;
      for (let label = 0; label < classes.length; label++) {
        const target = label === 1 ? 1 - eps : eps;
        const classWeight = label === 1 ? 1.85 : 0.90;
        const images = classes[label];
        for (let i = 0; i < batchSize; i++) {
          const { logit } = this.forward(images[(step * batchSize + i) % images.length]);
          const z = (logit - center) / temp;
          loss += Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z))) - target * z;
          const dLogit = (classWeight * (sigmoid(z) - target)) / (2 * batchSize * temp);
          const { paramGrads } = this.backward(dLogit);
          for (const key of Object.keys(grads)) {
            const grad = paramGrads[key];
            const accum = grads[key];
            for (let j = 0; j < accum.length; j++) accum[j] += grad[j];
          }
        }
      }
      for (const [key, param] of Object.entries(this.params)) {
        const g = grads[key];
        const v = vel[key];
        const isMuLayer = key === 'muW' || key === 'muB';
        const baseStepLr = key.startsWith('head') ? headLr : isMuLayer ? headLr * 0.01 : headLr * backboneScale;
        for (let j = 0; j < param.length; j++) {
          if (key === 'headW' && j < 12) continue;
          const stepLr = key === 'headW' && j >= 36 ? baseStepLr * maxPoolLrScale : baseStepLr;
          const gj = g[j] > 0.85 ? 0.85 : g[j] < -0.85 ? -0.85 : g[j];
          v[j] = momentum * v[j] + gj;
          const nextVal = param[j] - stepLr * v[j];
          param[j] = key.startsWith('head')
            ? (nextVal > 4.2 ? 4.2 : nextVal < -4.2 ? -4.2 : nextVal)
            : nextVal;
        }
      }
      lossHistory.push(loss / (2 * batchSize));
    }
    const meanScore = images => images.reduce((sum, img) => sum + this.forward(img).score100, 0) / images.length;
    return { lossHistory, meanPosScore: meanScore(topPhotos32), meanNegScore: meanScore(bottomPhotos32) };
  }

  toJSON(meta = null) {
    const params = {};
    for (const [key, arr] of Object.entries(this.params)) {
      const buf = new ArrayBuffer(arr.length * 4);
      const view = new DataView(buf);
      for (let i = 0; i < arr.length; i++) view.setFloat32(i * 4, arr[i], true);
      const bytes = new Uint8Array(buf);
      if (typeof Buffer !== 'undefined') {
        params[key] = Buffer.from(bytes).toString('base64');
      } else {
        let bin = '';
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        params[key] = btoa(bin);
      }
    }
    return {
      format: 's1_encoder_reward_model_v1',
      calibrationCenter: this.calibrationCenter,
      calibrationTemperature: this.calibrationTemperature,
      meta: meta || this.meta || null,
      params,
    };
  }

  static fromJSON(data) {
    const model = new S1EncoderRewardModel(null);
    const params = data?.params || {};
    for (const [key, buf] of Object.entries(model.params)) {
      const raw = params[key];
      if (typeof raw === 'string') {
        const bin = typeof atob === 'function'
          ? Uint8Array.from(atob(raw), ch => ch.charCodeAt(0))
          : Uint8Array.from(Buffer.from(raw, 'base64'));
        if (bin.length !== buf.length * 4) throw new Error(`Invalid judge weight size for ${key}`);
        const view = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
        for (let i = 0; i < buf.length; i++) buf[i] = view.getFloat32(i * 4, true);
      } else if (Array.isArray(raw) && raw.length === buf.length) {
        buf.set(raw);
      } else {
        throw new Error(`Missing or malformed judge parameter: ${key}`);
      }
    }
    if (Number.isFinite(data?.calibrationCenter)) model.calibrationCenter = data.calibrationCenter;
    if (Number.isFinite(data?.calibrationTemperature)) model.calibrationTemperature = data.calibrationTemperature;
    model.meta = data?.meta || null;
    return model;
  }

  static async loadPretrained(url = './weights/forest_bird_judge.json') {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not load pretrained bird judge: HTTP ${res.status}`);
    return S1EncoderRewardModel.fromJSON(await res.json());
  }
}
