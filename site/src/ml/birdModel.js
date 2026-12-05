import {
  AdamOptimizer, IMG_SIZE, conv3x3Backward, conv3x3Forward, linearBackward,
  linearForward, reluBackward, reluForward, seededRng, sigmoidBackward,
  sigmoidForward, upsample2xBackward, upsample2xForward,
} from './tensor.js';

export const LATENT_DIM = 12;
const POS_CH = 12;
const REFINE_IN = 12 + POS_CH;
const REFINE_MID = 28;

// Precomputed 32x32 sub-pixel & multi-frequency Fourier positional channels
// so the 32x32 conv head can resolve single-pixel feather/eye details past 2x upsampling.
const SUBPIXEL_POS = new Float32Array(IMG_SIZE * IMG_SIZE * POS_CH);
for (let y = 0; y < IMG_SIZE; y++) {
  const yn = (y - 15.5) / 15.5;
  const py1 = (y & 1) ? 1 : -1;
  const sy2 = Math.sin((Math.PI * y) / 2);
  const cy2 = Math.cos((Math.PI * y) / 2);
  const sy4 = Math.sin((Math.PI * y) / 4);
  const cy4 = Math.cos((Math.PI * y) / 4);
  for (let x = 0; x < IMG_SIZE; x++) {
    const xn = (x - 15.5) / 15.5;
    const px1 = (x & 1) ? 1 : -1;
    const sx2 = Math.sin((Math.PI * x) / 2);
    const cx2 = Math.cos((Math.PI * x) / 2);
    const sx4 = Math.sin((Math.PI * x) / 4);
    const cx4 = Math.cos((Math.PI * x) / 4);
    const o = (y * IMG_SIZE + x) * POS_CH;
    SUBPIXEL_POS[o] = xn;
    SUBPIXEL_POS[o + 1] = yn;
    SUBPIXEL_POS[o + 2] = px1;
    SUBPIXEL_POS[o + 3] = py1;
    SUBPIXEL_POS[o + 4] = sx2;
    SUBPIXEL_POS[o + 5] = cx2;
    SUBPIXEL_POS[o + 6] = sy2;
    SUBPIXEL_POS[o + 7] = cy2;
    SUBPIXEL_POS[o + 8] = sx4;
    SUBPIXEL_POS[o + 9] = cx4;
    SUBPIXEL_POS[o + 10] = sy4;
    SUBPIXEL_POS[o + 11] = cy4;
  }
}

// Linear weights are [out, in]. Convolution weights are [out, y, x, in].
const LAYERS = {
  enc1: [27, 12],
  enc2: [108, 20],
  enc3: [180, 24],
  mu: [384, LATENT_DIM],
  logvar: [384, LATENT_DIM],
  decLinear: [LATENT_DIM, 384],
  dec1: [216, 16],
  dec2: [144, 12],
  dec3: [108, 3],
  refine1: [REFINE_IN, REFINE_MID],
  refine2: [REFINE_MID * 9, 3],
};

function conv1x1Forward(input, weight, bias, pixels, inCh, outCh) {
  const out = new Float32Array(pixels * outCh);
  for (let p = 0; p < pixels; p++) {
    const inOff = p * inCh;
    const outOff = p * outCh;
    for (let o = 0; o < outCh; o++) {
      const wOff = o * inCh;
      let sum = bias[o];
      for (let i = 0; i < inCh; i++) sum += weight[wOff + i] * input[inOff + i];
      out[outOff + o] = sum;
    }
  }
  return out;
}

function conv1x1Backward(input, weight, dOut, pixels, inCh, outCh) {
  const dInput = new Float32Array(pixels * inCh);
  const dWeight = new Float32Array(outCh * inCh);
  const dBias = new Float32Array(outCh);
  for (let p = 0; p < pixels; p++) {
    const inOff = p * inCh;
    const outOff = p * outCh;
    for (let o = 0; o < outCh; o++) {
      const g = dOut[outOff + o];
      dBias[o] += g;
      const wOff = o * inCh;
      for (let i = 0; i < inCh; i++) {
        dWeight[wOff + i] += g * input[inOff + i];
        dInput[inOff + i] += g * weight[wOff + i];
      }
    }
  }
  return { dInput, dWeight, dBias };
}

function pack(values) {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < values.length; i++) view.setFloat32(i * 4, values[i], true);
  return btoa(String.fromCharCode(...bytes));
}

function unpack(raw, length, name) {
  let values;
  if (typeof raw === 'string') {
    const bytes = Uint8Array.from(atob(raw), ch => ch.charCodeAt(0));
    if (bytes.length !== length * 4) throw new Error(`Invalid weight size for ${name}`);
    const view = new DataView(bytes.buffer);
    values = Float32Array.from({ length }, (_, i) => view.getFloat32(i * 4, true));
  } else if (Array.isArray(raw) && raw.every(Number.isFinite)) {
    values = Float32Array.from(raw);
  }
  if (values?.length !== length || !values.every(Number.isFinite)) {
    throw new Error(`Invalid weights for ${name}`);
  }
  return values;
}

function selectPixels(count, prior, rng) {
  const weights = Float64Array.from({ length: IMG_SIZE ** 2 }, (_, i) => (prior?.[i] ?? 0) + 1e-4);
  let total = weights.reduce((sum, value) => sum + value, 0);
  const mask = new Uint8Array(weights.length);
  const pixels = new Uint16Array(count);
  for (let query = 0; query < count; query++) {
    let draw = rng() * total;
    let pixel = 0;
    for (; pixel < weights.length; pixel++) {
      draw -= weights[pixel];
      if (draw < 0) break;
    }
    // Roundoff can affect a draw near the end of the remaining mass.
    if (pixel === weights.length) pixel = weights.findLastIndex(weight => weight > 0);
    pixels[query] = pixel;
    mask[pixel] = 1;
    total -= weights[pixel];
    weights[pixel] = 0;
  }
  return { pixels, mask };
}

function pixelLoss(prediction, target, pixels, gradient, errorMap, weights = null) {
  let sum = 0;
  let weightSum = 0;
  for (let idx = 0; idx < pixels.length; idx++) {
    const pixel = pixels[idx];
    const w = weights ? weights[idx] : 1;
    weightSum += w;
    const offset = pixel * 3;
    let squaredError = 0;
    for (let c = 0; c < 3; c++) {
      const i = offset + c;
      const residual = prediction[i] - target[i];
      squaredError += residual ** 2;
    }
    if (errorMap) errorMap[pixel] = squaredError / 3;
    sum += w * squaredError;
  }
  const denom = Math.max(1e-8, weightSum * 3);
  if (gradient) {
    gradient.fill(0);
    for (let idx = 0; idx < pixels.length; idx++) {
      const pixel = pixels[idx];
      const scale = (2 * (weights ? weights[idx] : 1)) / denom;
      const offset = pixel * 3;
      for (let c = 0; c < 3; c++) {
        const i = offset + c;
        gradient[i] = scale * (prediction[i] - target[i]);
      }
    }
  }
  return sum / denom;
}

export class BirdMicroVAE {
  constructor(seed = 42) {
    this.rng = seededRng(seed);
    this.params = {};
    for (const [name, [fanIn, fanOut]] of Object.entries(LAYERS)) {
      const limit = Math.sqrt(6 / (fanIn + fanOut));
      this.params[name + 'W'] = Float32Array.from({ length: fanIn * fanOut }, () => (2 * this.rng() - 1) * limit);
      this.params[name + 'B'] = new Float32Array(fanOut);
    }
    this.params.decLinearB.fill(0.03);
    this.params.dec3B.set([-0.45, -0.2, -0.65]);
    this.params.refine1B.fill(0.15);
    // Exact zero-conv residual initialization (ControlNet-style): preserves pretrained VAE at round 0
    this.params.refine2W.fill(0);
    this.params.refine2B.fill(0);
    this.reconstructionOptimizer = new AdamOptimizer();
    this.rewardOptimizer = new AdamOptimizer();
  }

  static async loadPretrained(url = './weights/bird_vae_weights.json') {
    let response;
    try {
      response = await fetch(url);
    } catch (error) {
      if (!(error instanceof TypeError)) throw error;
      return new BirdMicroVAE();
    }
    if (response.status === 404) return new BirdMicroVAE();
    if (!response.ok) throw new Error(`Could not load bird weights: HTTP ${response.status}`);
    if (response.headers.get('content-type')?.includes('text/html')) return new BirdMicroVAE();
    return BirdMicroVAE.fromJSON(await response.json());
  }

  toJSON() {
    const params = Object.fromEntries(Object.entries(this.params).map(([key, values]) => [key, pack(values)]));
    return { version: 1, latentDim: LATENT_DIM, layout: 'HWC/OHWI', encoding: 'float32-le/base64', params };
  }

  static fromJSON(json) {
    return new BirdMicroVAE().fromJSON(json);
  }

  fromJSON(json) {
    if (json.version !== 1 || json.latentDim !== LATENT_DIM || json.layout !== 'HWC/OHWI') {
      throw new Error('Incompatible BirdMicroVAE weights');
    }
    const params = {};
    const fallbackRng = seededRng(2026);
    for (const [name, [fanIn, fanOut]] of Object.entries(LAYERS)) {
      const hasWeights = json.params?.[name + 'W'] != null && json.params?.[name + 'B'] != null;
      if (!hasWeights && (name === 'refine1' || name === 'refine2')) {
        // Backwards-compatible zero-residual initialization for legacy bird_vae_weights.json
        const limit = Math.sqrt(6 / (fanIn + fanOut));
        if (name === 'refine1') {
          params[name + 'W'] = Float32Array.from({ length: fanIn * fanOut }, () => (2 * fallbackRng() - 1) * limit);
          params[name + 'B'] = new Float32Array(fanOut).fill(0.05);
        } else {
          params[name + 'W'] = new Float32Array(fanIn * fanOut);
          params[name + 'B'] = new Float32Array(fanOut);
        }
      } else {
        params[name + 'W'] = unpack(json.params?.[name + 'W'], fanIn * fanOut, name + 'W');
        params[name + 'B'] = unpack(json.params?.[name + 'B'], fanOut, name + 'B');
      }
    }
    this.params = params;
    this.cache = undefined;
    this.rewardAnchor = undefined;
    this.oracleCache = undefined;
    this.reconstructionOptimizer.reset();
    this.rewardOptimizer.reset();
    return this;
  }

  clone() {
    const copy = new BirdMicroVAE();
    for (const [key, values] of Object.entries(this.params)) copy.params[key].set(values);
    return copy;
  }

  encode(img32) {
    const p = this.params;
    const a = reluForward(conv3x3Forward(img32, p.enc1W, p.enc1B, 32, 32, 3, 2));
    const b = reluForward(conv3x3Forward(a, p.enc2W, p.enc2B, 16, 16, 12, 2));
    const c = reluForward(conv3x3Forward(b, p.enc3W, p.enc3B, 8, 8, 20, 2));
    return { mu: linearForward(c, p.muW, p.muB), logvar: linearForward(c, p.logvarW, p.logvarB) };
  }

  decode(z) {
    const p = this.params;
    const a = reluForward(linearForward(z, p.decLinearW, p.decLinearB));
    const up1 = upsample2xForward(a, 4, 4, 24);
    const b = reluForward(conv3x3Forward(up1, p.dec1W, p.dec1B, 8, 8, 24));
    const up2 = upsample2xForward(b, 8, 8, 16);
    const c = reluForward(conv3x3Forward(up2, p.dec2W, p.dec2B, 16, 16, 16));
    const up3 = upsample2xForward(c, 16, 16, 12);
    const baseLogits = conv3x3Forward(up3, p.dec3W, p.dec3B, 32, 32, 12);

    // Sub-pixel Fourier refinement residual on 32x32 feature grid
    const pixels = IMG_SIZE * IMG_SIZE;
    const refIn = new Float32Array(pixels * REFINE_IN);
    for (let px = 0; px < pixels; px++) {
      const uOff = px * 12;
      const pOff = px * POS_CH;
      const rOff = px * REFINE_IN;
      for (let i = 0; i < 12; i++) refIn[rOff + i] = up3[uOff + i];
      for (let i = 0; i < POS_CH; i++) refIn[rOff + 12 + i] = SUBPIXEL_POS[pOff + i];
    }
    const refPre = conv1x1Forward(refIn, p.refine1W, p.refine1B, pixels, REFINE_IN, REFINE_MID);
    const refMid = new Float32Array(refPre.length);
    for (let i = 0; i < refPre.length; i++) refMid[i] = Math.tanh(refPre[i]);
    const refDelta = conv3x3Forward(refMid, p.refine2W, p.refine2B, 32, 32, REFINE_MID);
    const logits = new Float32Array(baseLogits.length);
    for (let i = 0; i < logits.length; i++) logits[i] = baseLogits[i] + refDelta[i];

    const output = sigmoidForward(logits);
    this.cache = { z, a, up1, b, up2, c, up3, refIn, refMid, output };
    return output;
  }

  decodeBackward(dOutImg) {
    const p = this.params;
    const { z, a, up1, b, up2, c, up3, refIn, refMid, output } = this.cache;
    const dLogits = sigmoidBackward(output, dOutImg);
    const third = conv3x3Backward(up3, p.dec3W, dLogits, 32, 32, 12);

    const pixels = IMG_SIZE * IMG_SIZE;
    const ref2 = conv3x3Backward(refMid, p.refine2W, dLogits, 32, 32, REFINE_MID);
    const dRefMid = new Float32Array(refMid.length);
    for (let i = 0; i < refMid.length; i++) {
      const y = refMid[i];
      dRefMid[i] = ref2.dInput[i] * (1 - y * y);
    }
    const ref1 = conv1x1Backward(refIn, p.refine1W, dRefMid, pixels, REFINE_IN, REFINE_MID);

    // Combine base dec3 and refinement gradients flowing back into up3 (first 12 channels of refIn)
    const dUp3 = new Float32Array(third.dInput);
    for (let px = 0; px < pixels; px++) {
      const uOff = px * 12;
      const rOff = px * REFINE_IN;
      for (let i = 0; i < 12; i++) dUp3[uOff + i] += ref1.dInput[rOff + i];
    }

    const dc = reluBackward(c, upsample2xBackward(dUp3, 16, 16, 12));
    const second = conv3x3Backward(up2, p.dec2W, dc, 16, 16, 16);
    const db = reluBackward(b, upsample2xBackward(second.dInput, 8, 8, 16));
    const first = conv3x3Backward(up1, p.dec1W, db, 8, 8, 24);
    const da = reluBackward(a, upsample2xBackward(first.dInput, 4, 4, 24));
    const linear = linearBackward(z, p.decLinearW, da);
    return {
      dz: linear.dInput,
      paramGrads: {
        decLinearW: linear.dWeight, decLinearB: linear.dBias,
        dec1W: first.dWeight, dec1B: first.dBias,
        dec2W: second.dWeight, dec2B: second.dBias,
        dec3W: third.dWeight, dec3B: third.dBias,
        refine1W: ref1.dWeight, refine1B: ref1.dBias,
        refine2W: ref2.dWeight, refine2B: ref2.dBias,
      },
    };
  }

  stepScenario1Generation(targetImg32, prevErrorMap, { z = new Float32Array(LATENT_DIM), queryBudget = 256, steps = 12, lr = 0.008, resetOracle = false } = {}) {
    if (!Number.isInteger(queryBudget) || queryBudget <= 0) throw new RangeError('queryBudget must be a positive integer');
    const totalPixels = IMG_SIZE ** 2;
    const count = Math.min(queryBudget, totalPixels);
    if (!this.oracleCache || prevErrorMap == null || resetOracle) {
      this.oracleCache = {
        mask: new Uint8Array(totalPixels),
        observations: new Float32Array(totalPixels * 3),
      };
    }
    const { pixels, mask } = selectPixels(count, prevErrorMap, this.rng);
    const gradient = new Float32Array(totalPixels * 3);
    const latentOptimizer = new AdamOptimizer();
    z = Float32Array.from(z);

    // Purchase strictly `count` pixels from the lossless oracle this generation,
    // and retain previously purchased lossless pixels so active search refines without forgetting.
    const { mask: cumMask, observations } = this.oracleCache;
    for (const pixel of pixels) {
      const i = pixel * 3;
      for (let c = 0; c < 3; c++) observations[i + c] = targetImg32[i + c];
      cumMask[pixel] = 1;
    }
    const trainPixels = [];
    const trainWeights = [];
    for (let p = 0; p < totalPixels; p++) {
      if (cumMask[p]) {
        trainPixels.push(p);
        trainWeights.push(mask[p] ? 2.0 : 1.0);
      }
    }
    for (let step = 0; step < steps; step++) {
      pixelLoss(this.decode(z), observations, trainPixels, gradient, null, trainWeights);
      const { dz, paramGrads } = this.decodeBackward(gradient);
      latentOptimizer.step({ z }, { z: dz }, lr);
      this.reconstructionOptimizer.step(this.params, paramGrads, lr);
    }

    const img32 = this.decode(z);
    const errorMap = new Float32Array(mask.length);
    const mse = pixelLoss(img32, observations, pixels, null, errorMap);
    // Update exact errors for all previously purchased pixels too so active search targets real residual error!
    for (let i = 0; i < totalPixels; i++) {
      if (cumMask[i] && !mask[i]) {
        const o = i * 3;
        const dr = img32[o] - observations[o];
        const dg = img32[o + 1] - observations[o + 1];
        const db = img32[o + 2] - observations[o + 2];
        errorMap[i] = (dr * dr + dg * dg + db * db) / 3;
      } else if (!cumMask[i]) {
        errorMap[i] = prevErrorMap ? 0.85 * prevErrorMap[i] + 0.15 * Math.max(mse, 0.015) : Math.max(mse, 0.015);
      }
    }
    return {
      img32,
      z,
      mse,
      psnr: -10 * Math.log10(mse),
      queriesUsed: count,
      queriedMask: mask,
      cumulativeMask: Uint8Array.from(cumMask),
      cumulativeObservedCount: trainPixels.length,
      errorMap,
    };
  }

  stepScenario2Generation(z, rewardModel, anchorModel = this, { mode = 'latent_kl', klWeight = 0.05, lr = 0.012, steps = 8, resetAnchor = false } = {}) {
    if (mode !== 'latent_kl' && mode !== 'weight_finetune') throw new RangeError(`Unknown proxy optimization mode: ${mode}`);
    z = Float32Array.from(z);
    let anchor = this.rewardAnchor;
    if (!anchor || anchor.source !== anchorModel || resetAnchor) {
      anchor = {
        source: anchorModel,
        z: z.slice(),
        params: (resetAnchor ? this : anchorModel).clone().params,
      };
      this.rewardAnchor = anchor;
      this.rewardOptimizer.reset();
    }
    let gradNorm = 0;
    const latentOptimizer = new AdamOptimizer();
    for (let step = 0; step < steps; step++) {
      rewardModel.forward(this.decode(z));
      const { dInputImg } = rewardModel.backward(1);
      const { dz, paramGrads } = this.decodeBackward(dInputImg.map(value => -value));
      let squaredNorm = 0;
      if (mode === 'latent_kl') {
        // KL between two Gaussians with unit covariance is half their squared mean distance.
        for (let i = 0; i < z.length; i++) {
          dz[i] += klWeight * (z[i] - anchor.z[i]);
          squaredNorm += dz[i] ** 2;
        }
        latentOptimizer.step({ z }, { z: dz }, lr);
      } else {
        for (const [key, grad] of Object.entries(paramGrads)) {
          const values = this.params[key];
          const reference = anchor.params[key];
          for (let i = 0; i < grad.length; i++) {
            grad[i] += klWeight * (values[i] - reference[i]);
            squaredNorm += grad[i] ** 2;
          }
        }
        this.rewardOptimizer.step(this.params, paramGrads, lr);
      }
      gradNorm = Math.sqrt(squaredNorm);
    }
    const img32 = this.decode(z);
    return { img32, z, proxyScore: rewardModel.forward(img32).score100, gradNorm };
  }
}
