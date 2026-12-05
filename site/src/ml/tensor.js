export const IMG_SIZE = 32;

export function linearForward(input, weight, bias) {
  const output = new Float32Array(bias.length);
  for (let o = 0; o < output.length; o++) {
    let sum = bias[o];
    const offset = o * input.length;
    for (let i = 0; i < input.length; i++) sum += weight[offset + i] * input[i];
    output[o] = sum;
  }
  return output;
}

export function linearBackward(input, weight, dOutput) {
  const dInput = new Float32Array(input.length);
  const dWeight = new Float32Array(weight.length);
  for (let o = 0; o < dOutput.length; o++) {
    const delta = dOutput[o];
    const offset = o * input.length;
    for (let i = 0; i < input.length; i++) {
      dInput[i] += weight[offset + i] * delta;
      dWeight[offset + i] = delta * input[i];
    }
  }
  return { dInput, dWeight, dBias: Float32Array.from(dOutput) };
}

// Cross-correlation on HWC images with OHWI kernels and one pixel of zero padding.
export function conv3x3Forward(input, weight, bias, height, width, channels, stride = 1) {
  const outHeight = Math.ceil(height / stride);
  const outWidth = Math.ceil(width / stride);
  const output = new Float32Array(outHeight * outWidth * bias.length);
  const kernelSize = 9 * channels;
  let outIndex = 0;
  for (let y = 0; y < height; y += stride) {
    const yStart = y === 0 ? 1 : 0;
    const yEnd = y === height - 1 ? 2 : 3;
    for (let x = 0; x < width; x += stride) {
      const xStart = x === 0 ? 1 : 0;
      const xEnd = x === width - 1 ? 2 : 3;
      const span = (xEnd - xStart) * channels;
      const pixel = ((y - 1) * width + x - 1 + xStart) * channels;
      for (let o = 0; o < bias.length; o++) {
        let sum = bias[o];
        const kernel = o * kernelSize + xStart * channels;
        for (let ky = yStart; ky < yEnd; ky++) {
          const inputRow = pixel + ky * width * channels;
          const weightRow = kernel + ky * 3 * channels;
          for (let i = 0; i < span; i++) sum += input[inputRow + i] * weight[weightRow + i];
        }
        output[outIndex++] = sum;
      }
    }
  }
  return output;
}

export function conv3x3Backward(input, weight, dOutput, height, width, channels, stride = 1) {
  const dInput = new Float32Array(input.length);
  // Each kernel coefficient can accumulate thousands of pixel contributions.
  const dWeight = new Float64Array(weight.length);
  const kernelSize = 9 * channels;
  const outChannels = weight.length / kernelSize;
  const dBias = new Float64Array(outChannels);
  let outIndex = 0;
  for (let y = 0; y < height; y += stride) {
    const yStart = y === 0 ? 1 : 0;
    const yEnd = y === height - 1 ? 2 : 3;
    for (let x = 0; x < width; x += stride) {
      const xStart = x === 0 ? 1 : 0;
      const xEnd = x === width - 1 ? 2 : 3;
      const span = (xEnd - xStart) * channels;
      const pixel = ((y - 1) * width + x - 1 + xStart) * channels;
      for (let o = 0; o < outChannels; o++) {
        const delta = dOutput[outIndex++];
        if (delta === 0) continue;
        dBias[o] += delta;
        const kernel = o * kernelSize + xStart * channels;
        for (let ky = yStart; ky < yEnd; ky++) {
          const inputRow = pixel + ky * width * channels;
          const weightRow = kernel + ky * 3 * channels;
          for (let i = 0; i < span; i++) {
            dInput[inputRow + i] += weight[weightRow + i] * delta;
            dWeight[weightRow + i] += input[inputRow + i] * delta;
          }
        }
      }
    }
  }
  return { dInput, dWeight: Float32Array.from(dWeight), dBias: Float32Array.from(dBias) };
}

export function upsample2xForward(input, height, width, channels) {
  const output = new Float32Array(input.length * 4);
  const row = width * 2 * channels;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const src = (y * width + x) * channels;
      const dst = (y * row + x * channels) * 2;
      for (let c = 0; c < channels; c++) {
        const value = input[src + c];
        output[dst + c] = value;
        output[dst + channels + c] = value;
        output[dst + row + c] = value;
        output[dst + row + channels + c] = value;
      }
    }
  }
  return output;
}

export function upsample2xBackward(dOutput, height, width, channels) {
  const dInput = new Float32Array(height * width * channels);
  const row = width * 2 * channels;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const src = (y * row + x * channels) * 2;
      const dst = (y * width + x) * channels;
      for (let c = 0; c < channels; c++) {
        const i = src + c;
        dInput[dst + c] = dOutput[i] + dOutput[i + channels] + dOutput[i + row] + dOutput[i + row + channels];
      }
    }
  }
  return dInput;
}

export function maxPool2x2Forward(input, height, width, channels) {
  const output = new Float32Array(Math.floor(height / 2) * Math.floor(width / 2) * channels);
  const indices = new Int32Array(output.length);
  const row = width * channels;
  let o = 0;
  for (let y = 0; y + 1 < height; y += 2) {
    for (let x = 0; x + 1 < width; x += 2) {
      const pixel = y * row + x * channels;
      for (let c = 0; c < channels; c++) {
        const first = pixel + c;
        let best = first;
        if (input[first + channels] > input[best]) best = first + channels;
        if (input[first + row] > input[best]) best = first + row;
        if (input[first + row + channels] > input[best]) best = first + row + channels;
        output[o] = input[best];
        indices[o++] = best;
      }
    }
  }
  return { output, indices };
}

export function maxPool2x2Backward(dOutput, indices, inputLength) {
  const dInput = new Float32Array(inputLength);
  for (let i = 0; i < dOutput.length; i++) dInput[indices[i]] += dOutput[i];
  return dInput;
}

export function globalAvgMaxPoolForward(input, channels) {
  const output = new Float32Array(channels * 2);
  const indices = new Int32Array(channels);
  const count = input.length / channels;
  for (let c = 0; c < channels; c++) {
    let total = 0;
    let best = c;
    for (let i = c; i < input.length; i += channels) {
      total += input[i];
      if (input[i] > input[best]) best = i;
    }
    output[c] = total / count;
    output[channels + c] = input[best];
    indices[c] = best;
  }
  return { output, indices };
}

export function globalAvgMaxPoolBackward(dOutput, indices, inputLength) {
  const channels = indices.length;
  const dInput = new Float32Array(inputLength);
  const count = inputLength / channels;
  for (let c = 0; c < channels; c++) {
    const avg = dOutput[c] / count;
    for (let i = c; i < inputLength; i += channels) dInput[i] = avg;
    dInput[indices[c]] += dOutput[c + channels];
  }
  return dInput;
}

export function reluForward(input) {
  const n = input.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = input[i];
    out[i] = v > 0 ? v : 0;
  }
  return out;
}

export function reluBackward(input, dOutput) {
  const n = input.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = input[i] > 0 ? dOutput[i] : 0;
  return out;
}

export function leakyReluForward(input, slope = 0.1) {
  const n = input.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = input[i];
    out[i] = v > 0 ? v : slope * v;
  }
  return out;
}

export function leakyReluBackward(input, dOutput, slope = 0.1) {
  const n = input.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = input[i] > 0 ? dOutput[i] : slope * dOutput[i];
  return out;
}

export function sigmoidForward(input) {
  const n = input.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = 1 / (1 + Math.exp(-input[i]));
  return out;
}

export function sigmoidBackward(output, dOutput) {
  const n = output.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = output[i];
    out[i] = dOutput[i] * o * (1 - o);
  }
  return out;
}

export class AdamOptimizer {
  constructor() {
    this.reset();
  }

  reset() {
    this.state = new WeakMap();
  }

  step(params, grads, lr) {
    for (const name of Object.keys(grads)) {
      const param = params[name];
      const grad = grads[name];
      if (!this.state.has(param)) {
        this.state.set(param, { m: new Float32Array(param.length), v: new Float32Array(param.length), t: 0 });
      }
      const state = this.state.get(param);
      const { m, v } = state;
      const t = ++state.t;
      const rate = lr / (1 - 0.9 ** t);
      const varianceCorrection = 1 - 0.999 ** t;
      for (let i = 0; i < param.length; i++) {
        const g = grad[i];
        m[i] = 0.9 * m[i] + 0.1 * g;
        v[i] = 0.999 * v[i] + 0.001 * g * g;
        param[i] -= rate * m[i] / (Math.sqrt(v[i] / varianceCorrection) + 1e-8);
      }
    }
  }
}

export function rgbToImageData(rgb, size = IMG_SIZE) {
  const data = new Uint8ClampedArray(size * size * 4);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    data[i] = rgb[j] * 255;
    data[i + 1] = rgb[j + 1] * 255;
    data[i + 2] = rgb[j + 2] * 255;
    data[i + 3] = 255;
  }
  return typeof ImageData === 'undefined' ? { data, width: size, height: size } : new ImageData(data, size, size);
}

export function imageDataToRgb({ data }) {
  const rgb = new Float32Array(data.length / 4 * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    rgb[j] = data[i] / 255;
    rgb[j + 1] = data[i + 1] / 255;
    rgb[j + 2] = data[i + 2] / 255;
  }
  return rgb;
}

export function computeMSE(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
  return sum / a.length;
}

export function computePSNR(a, b) {
  return -10 * Math.log10(computeMSE(a, b));
}

export function seededRng(seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let value = Math.imul(seed ^ (seed >>> 15), seed | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}
