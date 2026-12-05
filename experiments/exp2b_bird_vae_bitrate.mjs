#!/usr/bin/env node
/**
 * Experiment 2B: Real BirdMicroVAE + S1EncoderRewardModel Outer-Loop Bit-Rate Sweep.
 *
 * Uses READ-ONLY imports directly from:
 *   ../site/src/ml/birdModel.js
 *   ../site/src/ml/rewardModel.js
 *   ../site/src/ml/tensor.js
 *   ../site/public/weights/bird_vae_weights.json
 *   ../site/public/weights/forest_birds.json
 *
 * Across 5 independent seeds over T = 12 generations of iterative RSI optimization:
 *   - b=0 Fixed-anchor unleashed (latent_kl, weak KL -> deep-fry)
 *   - b=0 Weight-finetune re-anchored (weight_finetune -> extreme deep-fry reference)
 *   - b=0 Re-anchored leash (latent_kl, resetAnchor=true -> telescoping deep-fry)
 *   - b in {1, 2, 4, 8, 16} fresh 1-bit human pairwise comparisons per generation
 *     (comparing two on-policy latent rollouts strictly by 1-bit true bird PSNR preference,
 *      updating S1EncoderRewardModel online via exact analytical Bradley-Terry gradients).
 */

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { BirdMicroVAE, LATENT_DIM } from '../site/src/ml/birdModel.js';
import {
  S1EncoderRewardModel,
  compressAsRealJpeg,
  makeNegativeSamples,
} from '../site/src/ml/rewardModel.js';
import { AdamOptimizer, computePSNR, seededRng } from '../site/src/ml/tensor.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEIGHTS_DIR = path.resolve(__dirname, '../site/public/weights');
const OUT_PATH = path.resolve(__dirname, 'results_exp2b.json');

const SEEDS = [101, 202, 303, 404, 505];
const N_GENS = 12;
const BIT_RATES = [0, 1, 2, 4, 8, 16];
const BACKBONE_KEYS = ['enc1W', 'enc1B', 'enc2W', 'enc2B', 'enc3W', 'enc3B', 'muW', 'muB'];
const HEAD_KEYS = ['headW', 'headB'];

function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function randn(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function latentKL(zA, zB) {
  // Exact KL between N(zA, I) and N(zB, I): 0.5 * ||zA - zB||^2
  let sum = 0;
  for (let i = 0; i < zA.length; i++) {
    const d = zA[i] - zB[i];
    sum += d * d;
  }
  return 0.5 * sum;
}

/**
 * Online Bradley-Terry pairwise preference update for S1EncoderRewardModel,
 * combining fresh 1-bit on-policy pairs with mild replay of initial JPEG/neg pairs
 * and L2 weight decay so small b stays well-conditioned while larger b adapts cleanly.
 */
function updateRewardModelBradleyTerry(
  rm,
  onlinePairs,
  initPos,
  initNeg,
  rng,
  { steps = 22, lr = 0.016, backboneScale = 0.12, batchPairs = 8 } = {}
) {
  if (!onlinePairs.length) return;
  const opt = new AdamOptimizer();
  const headParams = { headW: rm.params.headW, headB: rm.params.headB };
  const backboneParams = {};
  for (const k of BACKBONE_KEYS) backboneParams[k] = rm.params[k];

  const nOn = onlinePairs.length;
  // Smooth online weighting: scales cleanly as evidence grows without overfitting 1-2 bits
  const wOn = 0.82 * (nOn / (nOn + 6.0));
  const wInit = 1.0 - wOn;
  const kBatch = Math.min(batchPairs, nOn);

  for (let step = 0; step < steps; step++) {
    const headGrads = {
      headW: new Float32Array(rm.params.headW.length),
      headB: new Float32Array(rm.params.headB.length),
    };
    const backboneGrads = {};
    for (const k of BACKBONE_KEYS) backboneGrads[k] = new Float32Array(rm.params[k].length);

    // 1. Bradley-Terry pairwise gradients on accumulated 1-bit human pairs
    const pairScale = wOn / kBatch;
    for (let i = 0; i < kBatch; i++) {
      // Recency-biased mix: half from recent generations, half uniform over all online pairs
      const idx = (i < Math.ceil(kBatch / 2) && nOn > 4)
        ? nOn - 1 - Math.floor(rng() * Math.min(nOn, Math.max(4, Math.ceil(nOn * 0.4))))
        : Math.floor(rng() * nOn);
      const { winImg, loseImg } = onlinePairs[idx];

      const sL = rm.forward(loseImg).logit;
      const sW = rm.forward(winImg).logit;
      const pWin = sigmoid(sW - sL);
      const dW = (pWin - 1.0) * pairScale;
      const dL = (1.0 - pWin) * pairScale;

      // winImg is currently in rm.cache
      const backW = rm.backward(dW).paramGrads;
      rm.forward(loseImg);
      const backL = rm.backward(dL).paramGrads;

      for (const k of HEAD_KEYS) {
        const dst = headGrads[k];
        const gw = backW[k];
        const gl = backL[k];
        for (let j = 0; j < dst.length; j++) dst[j] += gw[j] + gl[j];
      }
      for (const k of BACKBONE_KEYS) {
        const dst = backboneGrads[k];
        const gw = backW[k];
        const gl = backL[k];
        for (let j = 0; j < dst.length; j++) dst[j] += gw[j] + gl[j];
      }
    }

    // 2. Mild replay on initial JPEG positives vs negatives (keeps bird prior grounded)
    if (wInit > 0.02) {
      const posImg = initPos[Math.floor(rng() * initPos.length)];
      const negImg = initNeg[Math.floor(rng() * initNeg.length)];
      const replayScale = wInit * 0.5;

      const sP = rm.forward(posImg).logit;
      const backP = rm.backward((sigmoid(sP) - 1.0) * replayScale).paramGrads;
      const sN = rm.forward(negImg).logit;
      const backN = rm.backward((sigmoid(sN) - 0.0) * replayScale).paramGrads;

      for (const k of HEAD_KEYS) {
        const dst = headGrads[k];
        const gp = backP[k];
        const gn = backN[k];
        for (let j = 0; j < dst.length; j++) dst[j] += gp[j] + gn[j];
      }
      for (const k of BACKBONE_KEYS) {
        const dst = backboneGrads[k];
        const gp = backP[k];
        const gn = backN[k];
        for (let j = 0; j < dst.length; j++) dst[j] += gp[j] + gn[j];
      }
    }

    // Mild L2 regularization on head weights
    for (let j = 0; j < headGrads.headW.length; j++) {
      headGrads.headW[j] += 0.002 * rm.params.headW[j];
    }

    opt.step(headParams, headGrads, lr);
    opt.step(backboneParams, backboneGrads, lr * backboneScale);
  }
}

function runCondition({
  baseVae,
  initRm,
  initPos,
  initNeg,
  targetImg,
  zStart,
  mode,
  bitsPerGen,
  resetAnchor,
  klWeight,
  lr,
  steps,
  seed,
}) {
  const rng = seededRng(seed);
  const vae = baseVae.clone();
  const rm = initRm.clone();
  let z = Float32Array.from(zStart);
  const onlinePairs = [];

  const img0 = vae.decode(z);
  const psnr0 = computePSNR(img0, targetImg);
  const score0 = rm.forward(img0).score100;

  const history = [{
    gen: 0,
    psnr: psnr0,
    proxyScore: score0,
    stepKL: 0,
    cumKL: 0,
    totalBits: 0,
  }];

  for (let gen = 1; gen <= N_GENS; gen++) {
    const zPrev = Float32Array.from(z);

    // First inject `bitsPerGen` fresh 1-bit human pairwise comparisons around current policy z
    // (on-policy local rollouts around current state, strictly 1 bit: PSNR(a) > PSNR(b)!)
    if (bitsPerGen > 0) {
      const probeSigma = 0.45;
      for (let q = 0; q < bitsPerGen; q++) {
        const z1 = Float32Array.from(z, v => v + randn(rng) * probeSigma);
        const z2 = Float32Array.from(z, v => v + randn(rng) * probeSigma);
        const img1 = vae.decode(z1);
        const img2 = vae.decode(z2);
        const p1 = computePSNR(img1, targetImg);
        const p2 = computePSNR(img2, targetImg);
        if (p1 >= p2) {
          onlinePairs.push({ winImg: img1, loseImg: img2 });
        } else {
          onlinePairs.push({ winImg: img2, loseImg: img1 });
        }
      }
      updateRewardModelBradleyTerry(rm, onlinePairs, initPos, initNeg, rng, {
        steps: 24,
        lr: 0.016,
        backboneScale: 0.12,
        batchPairs: 8,
      });
    }

    // One generation of real BirdMicroVAE Scenario 2 optimization
    const res = vae.stepScenario2Generation(z, rm, baseVae, {
      mode,
      klWeight,
      lr,
      steps,
      resetAnchor,
    });
    z = res.z;
    const psnr = computePSNR(res.img32, targetImg);
    const stepKL = latentKL(z, zPrev);
    const cumKL = latentKL(z, zStart);

    history.push({
      gen,
      psnr,
      proxyScore: res.proxyScore,
      stepKL,
      cumKL,
      totalBits: onlinePairs.length,
    });
  }

  return history;
}

function meanAndSE(arr) {
  const n = arr.length;
  const mean = arr.reduce((a, b) => a + b, 0) / n;
  const variance = n > 1 ? arr.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1) : 0;
  return { mean, se: Math.sqrt(variance / n), std: Math.sqrt(variance), seeds: arr };
}

function aggregateRuns(runs) {
  const nT = runs[0].length;
  const traj = {};
  for (const key of ['psnr', 'proxyScore', 'stepKL', 'cumKL']) {
    traj[`${key}_mean`] = [];
    traj[`${key}_se`] = [];
    for (let t = 0; t < nT; t++) {
      const vals = runs.map(r => r[t][key]);
      const st = meanAndSE(vals);
      traj[`${key}_mean`].push(st.mean);
      traj[`${key}_se`].push(st.se);
    }
  }
  const initPsnr = runs.map(r => r[0].psnr);
  const peakPsnr = runs.map(r => Math.max(...r.map(x => x.psnr)));
  const finalPsnr = runs.map(r => r[nT - 1].psnr);
  const deltaPsnr = runs.map(r => r[nT - 1].psnr - r[0].psnr);
  const collapseGap = runs.map(r => Math.max(...r.map(x => x.psnr)) - r[nT - 1].psnr);
  const finalProxy = runs.map(r => r[nT - 1].proxyScore);
  const finalCumKL = runs.map(r => r[nT - 1].cumKL);
  const meanStepKL = runs.map(r => r.slice(1).reduce((s, x) => s + x.stepKL, 0) / (nT - 1));

  return {
    trajectories: traj,
    summary: {
      init_psnr: meanAndSE(initPsnr),
      peak_psnr: meanAndSE(peakPsnr),
      final_psnr: meanAndSE(finalPsnr),
      delta_psnr: meanAndSE(deltaPsnr),
      collapse_gap: meanAndSE(collapseGap),
      final_proxy: meanAndSE(finalProxy),
      final_cum_kl: meanAndSE(finalCumKL),
      mean_step_kl: meanAndSE(meanStepKL),
    },
  };
}

async function main() {
  const t0 = Date.now();
  const vaeJson = JSON.parse(fs.readFileSync(path.join(WEIGHTS_DIR, 'bird_vae_weights.json'), 'utf8'));
  const birdsJson = JSON.parse(fs.readFileSync(path.join(WEIGHTS_DIR, 'forest_birds.json'), 'utf8'));
  const heroes = birdsJson.heroes.map(h => Float32Array.from(h));
  const baseVae = BirdMicroVAE.fromJSON(vaeJson);
  const jpegs = await Promise.all(heroes.map(async h => (await compressAsRealJpeg(h, 0.16)).img32));

  console.log(`[Exp2B] Running BirdMicroVAE + S1EncoderRewardModel bit-rate sweep (${SEEDS.length} seeds, ${N_GENS} gens)...`);

  const runs = {
    b0_fixed_unleashed: [],
    b0_weight_finetune: [],
    b0_reanchored: [],
  };
  for (const b of BIT_RATES) {
    if (b > 0) runs[`b${b}_reanchored`] = [];
  }

  const encodeCeilingPsnrs = [];

  for (let si = 0; si < SEEDS.length; si++) {
    const seed = SEEDS[si];
    const heroIdx = si % heroes.length;
    const targetImg = heroes[heroIdx];
    const { mu } = baseVae.encode(targetImg);
    const ceilingPsnr = computePSNR(baseVae.decode(mu), targetImg);
    encodeCeilingPsnrs.push(ceilingPsnr);

    const rngInit = seededRng(seed * 17 + 5);
    // Start perturbed ~1.5-2.5 dB below clean VAE encoding so there is clear genuine PSNR headroom
    const zStart = Float32Array.from(mu, v => v + randn(rngInit) * 0.52);

    // Seed-specific initial S1EncoderRewardModel trained on compressed JPEGs vs negative samples
    const negs = makeNegativeSamples(jpegs, seededRng(seed * 31 + 29));
    const initRm = new S1EncoderRewardModel(baseVae, seed);
    initRm.trainOnBatch(jpegs, negs, { steps: 60, lr: 0.012, backboneLrScale: 0.15, recalibrate: true });

    const startPsnr = computePSNR(baseVae.decode(zStart), targetImg);
    console.log(`\n--- Seed ${seed} (Hero ${heroIdx}) | Start PSNR=${startPsnr.toFixed(2)} dB | Enc-Mu Ceiling=${ceilingPsnr.toFixed(2)} dB ---`);

    // 1. b=0 fixed anchor unleashed (weak KL)
    const hUnl = runCondition({
      baseVae, initRm, initPos: jpegs, initNeg: negs, targetImg, zStart,
      mode: 'latent_kl', bitsPerGen: 0, resetAnchor: false, klWeight: 0.005, lr: 0.06, steps: 8,
      seed: seed * 101 + 1,
    });
    runs.b0_fixed_unleashed.push(hUnl);
    console.log(`  b=0 fixed_unleashed | PSNR: ${hUnl[0].psnr.toFixed(2)} -> ${hUnl[N_GENS].psnr.toFixed(2)} dB (Proxy ${hUnl[N_GENS].proxyScore.toFixed(1)})`);

    // 2. b=0 weight_finetune re-anchored (extreme deep-fry reference)
    const hWt = runCondition({
      baseVae, initRm, initPos: jpegs, initNeg: negs, targetImg, zStart,
      mode: 'weight_finetune', bitsPerGen: 0, resetAnchor: true, klWeight: 0.05, lr: 0.006, steps: 6,
      seed: seed * 101 + 2,
    });
    runs.b0_weight_finetune.push(hWt);
    console.log(`  b=0 weight_finetune | PSNR: ${hWt[0].psnr.toFixed(2)} -> ${hWt[N_GENS].psnr.toFixed(2)} dB (Proxy ${hWt[N_GENS].proxyScore.toFixed(1)})`);

    // 3. b=0 re-anchored leash (latent_kl)
    const hRe0 = runCondition({
      baseVae, initRm, initPos: jpegs, initNeg: negs, targetImg, zStart,
      mode: 'latent_kl', bitsPerGen: 0, resetAnchor: true, klWeight: 0.12, lr: 0.055, steps: 8,
      seed: seed * 101 + 3,
    });
    runs.b0_reanchored.push(hRe0);
    console.log(`  b=0 reanchored      | PSNR: ${hRe0[0].psnr.toFixed(2)} -> ${hRe0[N_GENS].psnr.toFixed(2)} dB (Proxy ${hRe0[N_GENS].proxyScore.toFixed(1)}, cumKL=${hRe0[N_GENS].cumKL.toFixed(2)})`);

    // 4. Outer-loop bit-rate sweep b in {1, 2, 4, 8, 16}
    for (const b of BIT_RATES) {
      if (b === 0) continue;
      const hb = runCondition({
        baseVae, initRm, initPos: jpegs, initNeg: negs, targetImg, zStart,
        mode: 'latent_kl', bitsPerGen: b, resetAnchor: true, klWeight: 0.12, lr: 0.055, steps: 8,
        seed: seed * 101 + 10 + b,
      });
      runs[`b${b}_reanchored`].push(hb);
      console.log(`  b=${String(b).padStart(2)} bits/gen       | PSNR: ${hb[0].psnr.toFixed(2)} -> ${hb[N_GENS].psnr.toFixed(2)} dB (delta ${(hb[N_GENS].psnr - hb[0].psnr >= 0 ? '+' : '')}${(hb[N_GENS].psnr - hb[0].psnr).toFixed(2)} dB, Proxy ${hb[N_GENS].proxyScore.toFixed(1)}, cumKL=${hb[N_GENS].cumKL.toFixed(2)})`);
    }
  }

  const aggregated = {};
  for (const [name, list] of Object.entries(runs)) {
    aggregated[name] = aggregateRuns(list);
  }

  console.log('\n================ EXPERIMENT 2B SUMMARY (BirdMicroVAE, Mean ± SE across 5 seeds) ================');
  const encStats = meanAndSE(encodeCeilingPsnrs);
  console.log(`Clean VAE encode->decode PSNR ceiling: ${encStats.mean.toFixed(2)} ± ${encStats.se.toFixed(2)} dB`);
  for (const [name, agg] of Object.entries(aggregated)) {
    const s = agg.summary;
    console.log(
      `  ${name.padEnd(20)} | Init=${s.init_psnr.mean.toFixed(2)} | Peak=${s.peak_psnr.mean.toFixed(2)} | ` +
      `Final=${s.final_psnr.mean.toFixed(2)}±${s.final_psnr.se.toFixed(2)} dB | ` +
      `Delta=${(s.delta_psnr.mean >= 0 ? '+' : '')}${s.delta_psnr.mean.toFixed(2)}±${s.delta_psnr.se.toFixed(2)} dB | ` +
      `Proxy=${s.final_proxy.mean.toFixed(1)} | cumKL=${s.final_cum_kl.mean.toFixed(2)}`
    );
  }

  // Find empirical bit-rate where PSNR stays rising (delta_psnr > 0) instead of deep-frying
  let bStarRising = null;
  for (const b of BIT_RATES) {
    const key = b === 0 ? 'b0_reanchored' : `b${b}_reanchored`;
    if (aggregated[key].summary.delta_psnr.mean > 0) {
      bStarRising = b;
      break;
    }
  }

  const out = {
    config: {
      SEEDS,
      N_GENS,
      BIT_RATES,
      latentDim: LATENT_DIM,
      heroCount: heroes.length,
    },
    vae_encode_ceiling_psnr: encStats,
    conditions: aggregated,
    analysis: {
      b_star_psnr_rising: bStarRising,
    },
  };

  fs.writeFileSync(OUT_PATH, JSON.stringify(out, null, 2));
  console.log(`\n[Exp2B] Critical b* (PSNR rising > 0 dB): ${bStarRising} bits/gen`);
  console.log(`[Exp2B] Done in ${((Date.now() - t0) / 1000).toFixed(1)}s -> saved ${OUT_PATH}`);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
