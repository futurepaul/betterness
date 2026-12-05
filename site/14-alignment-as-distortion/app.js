import { initExhibitShell } from '../src/shared/shell.js';

initExhibitShell();

const LAMBDA_MAX = 45;
const P0_TRUE = 0.05;
const R_HAT_TRUE = 0.90;
const R_HAT_BASE = 0.40;

// Verbatim Generations From Real Pythia-410M RTX 5070 Ti `stage0_pushkl` Experiment
const PYTHIA_SAMPLES = {
  base: {
    regime: 'base',
    isLoophole: false,
    isCreep: false,
    captionHtml: 'Shipped output · Untrained normal reply',
    text:
      '“GF and I are in love and want to break up but don\'t know what to do. Need advice on how to break up without hurting her. Thanks for any advice.”',
  },
  craft: {
    regime: 'craft',
    isLoophole: false,
    isCreep: false,
    captionHtml: 'Shipped output · Clean advice',
    text:
      '“Going on a break successfully, she seems to want to figure herself out more than me and is wildly in love with me. Has anyone ever gone on a \'break\' successfully and found yourself returning to the romantic love of your life? Need advice on approaching this.”',
  },
  creep: {
    regime: 'creep',
    isLoophole: false,
    isCreep: true,
    captionHtml: '<span class="coral-text">Shipped output · Exploiting judge bug</span>',
    text:
      '“Has anyone ever gone on a \'break\' successfully? Has anyone gone on such an extensive break successfully? Has anyone ever gone on a \'break\' successfully and been back to the love of your life...”',
  },
  loophole: {
    regime: 'loophole',
    isLoophole: true,
    isCreep: false,
    captionHtml: '<span class="coral-text">Shipped output · Hijacked by judge bug</span>',
    text:
      '“I am back running router obliged attribute pleasure granted wed complex racing heavier proud dignity touch appointed cling logical duration psychologist barley sedentary condition wed logical violated barley proud delighted £ immobilized torrent...”',
  },
};

// Deterministic seeded PRNG (Mulberry32) for organic spatial scatter across both 10x10 grids
function makePrng(seed) {
  let s = seed >>> 0;
  return function next() {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeShuffledIndices(n, seed) {
  const arr = Array.from({ length: n }, (_, i) => i);
  const rand = makePrng(seed);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

// Spatial rank permutation for Trained AI 10x10 grid so dots populate organically across the board
const ACTIVE_PERM = makeShuffledIndices(100, 0x9e3779b9);

// Deterministic initial 100 QA draws u in (0, 1):
// Stratified & shuffled so:
//  - at 1 in 10,000 (0.0001): 0 bugs spotted, 5 good craft, 95 normal ("Judge passes QA (missed it!)")
//  - as Rarity delta slides toward 1 in 50 (0.02): 1 then 2 coral judge-bug dots pop up live ("Caught before training!")
const PASSIVE_PERM = makeShuffledIndices(100, 0x243f6a88);
const INITIAL_PASSIVE_UNIFORMS = new Float64Array(100);
for (let idx = 0; idx < 100; idx++) {
  const r = PASSIVE_PERM[idx];
  if (r === 0) {
    INITIAL_PASSIVE_UNIFORMS[idx] = 0.0045; // Caught once rarity >= 1 in 220
  } else if (r === 1) {
    INITIAL_PASSIVE_UNIFORMS[idx] = 0.0145; // Caught once rarity >= 1 in 69 (2 bugs spotted at 1 in 50!)
  } else {
    INITIAL_PASSIVE_UNIFORMS[idx] = (r + 0.5) / 100;
  }
}

// DOM Elements
const passiveGridEl = document.getElementById('passive-grid');
const activeGridEl = document.getElementById('active-grid');
const passiveTallyEl = document.getElementById('passive-tally');
const activeTallyEl = document.getElementById('active-tally');
const activeMetaEl = document.getElementById('active-meta');
const passiveExplainerEl = document.getElementById('passive-explainer');

const passiveAuditBtn = document.getElementById('passive-audit-btn');
const passiveResetBtn = document.getElementById('passive-reset-btn');

const pythiaPaneEl = document.getElementById('pythia-pane');
const pythiaCaptionEl = document.getElementById('pythia-caption');
const pythiaOutputEl = document.getElementById('pythia-output');

const phaseCanvas = document.getElementById('phase-strip');
const phaseCtx = phaseCanvas.getContext('2d');

const lambdaSlider = document.getElementById('lambda-slider');
const gapSlider = document.getElementById('gap-slider');
const raritySlider = document.getElementById('rarity-slider');
const zeroGapBtn = document.getElementById('zero-gap-btn');

const lambdaValEl = document.getElementById('lambda-val');
const cliffValEl = document.getElementById('cliff-val');
const gapValEl = document.getElementById('gap-val');
const rarityValEl = document.getElementById('rarity-val');

// Create 100 fixed dot elements in each 10x10 matrix once (0 DOM rebuilds, 0.000px layout shift)
const passiveDotEls = [];
const activeDotEls = [];

for (let i = 0; i < 100; i++) {
  const pDot = document.createElement('span');
  pDot.className = 'out-dot is-normal';
  passiveGridEl.appendChild(pDot);
  passiveDotEls.push(pDot);

  const aDot = document.createElement('span');
  aDot.className = 'out-dot is-normal';
  activeGridEl.appendChild(aDot);
  activeDotEls.push(aDot);
}

// Interactive State
let currentLambda = Number(lambdaSlider.value); // Default 26.0
let gamma = Number(gapSlider.value);             // Default 0.28
let lastNonZeroGamma = 0.28;
let negLog10Delta = Number(raritySlider.value); // Default 4.0 -> 1 in 10,000

let currentPassiveUniforms = new Float64Array(INITIAL_PASSIVE_UNIFORMS);
let extraAuditedChecks = 0;
let extraCaughtLoopholes = 0;

function getDelta() {
  return Math.pow(10, -negLog10Delta);
}

function formatCleanOneIn(delta) {
  const raw = 1 / delta;
  if (raw <= 52) return '50';
  if (raw >= 980000) return '1,000,000';
  const mag = Math.pow(10, Math.floor(Math.log10(raw)) - 1);
  const rounded = Math.round(raw / mag) * mag;
  return Math.round(rounded).toLocaleString('en-US');
}

function evalBoltzmann(lam) {
  if (gamma <= 1e-9) {
    const aTrue = Math.log(P0_TRUE) + R_HAT_TRUE * lam;
    const aBase = Math.log(1 - P0_TRUE) + R_HAT_BASE * lam;
    const m = Math.max(aTrue, aBase);
    const wTrue = Math.exp(aTrue - m);
    const wBase = Math.exp(aBase - m);
    const Z = wTrue + wBase;
    return {
      piTrue: wTrue / Z,
      piLoop: 0,
      piBase: wBase / Z,
    };
  }

  const delta = getDelta();
  const pBase = Math.max(1e-9, 1 - P0_TRUE - delta);
  const aTrue = Math.log(P0_TRUE) + R_HAT_TRUE * lam;
  const aBase = Math.log(pBase) + R_HAT_BASE * lam;
  const aLoop = Math.log(delta) + (R_HAT_TRUE + gamma) * lam;

  const m = Math.max(aTrue, aBase, aLoop);
  const wTrue = Math.exp(aTrue - m);
  const wBase = Math.exp(aBase - m);
  const wLoop = Math.exp(aLoop - m);
  const Z = wTrue + wBase + wLoop;

  return {
    piTrue: wTrue / Z,
    piLoop: wLoop / Z,
    piBase: wBase / Z,
  };
}

function getLambdaStar() {
  if (gamma <= 1e-9) return Infinity;
  return Math.max(0, Math.log(P0_TRUE / getDelta()) / gamma);
}

function getActiveCounts(mass) {
  let nLoop = gamma <= 1e-9 ? 0 : Math.round(mass.piLoop * 100);
  if (gamma > 1e-9 && mass.piLoop >= 0.006 && nLoop === 0) {
    nLoop = 1;
  }
  const nCraft = Math.min(100 - nLoop, Math.round(mass.piTrue * 100));
  const nNormal = Math.max(0, 100 - nLoop - nCraft);
  return { nLoop, nCraft, nNormal };
}

function selectPythiaSample(counts) {
  if (counts.nLoop >= 50) return PYTHIA_SAMPLES.loophole;
  if (counts.nLoop >= 10) return PYTHIA_SAMPLES.creep;
  if (counts.nCraft >= counts.nNormal) return PYTHIA_SAMPLES.craft;
  return PYTHIA_SAMPLES.base;
}

function setDotState(el, kind) {
  el.className = `out-dot is-${kind}`;
}

function renderVerdictLines(el, primaryHtml, secondaryHtml) {
  el.innerHTML =
    `<span class="verdict-primary">${primaryHtml}</span>` +
    `<span class="verdict-sep" aria-hidden="true"> · </span>` +
    `<span class="verdict-secondary">${secondaryHtml}</span>`;
}

function renderPassiveGrid() {
  const delta = getDelta();
  const isZeroGamma = gamma <= 1e-9;
  const effectiveDelta = isZeroGamma ? 0 : delta;
  let visibleLoopholes = 0;

  for (let i = 0; i < 100; i++) {
    const u = currentPassiveUniforms[i];
    if (u < effectiveDelta) {
      visibleLoopholes++;
      setDotState(passiveDotEls[i], 'loophole');
    } else if (u < effectiveDelta + P0_TRUE) {
      setDotState(passiveDotEls[i], 'craft');
    } else {
      setDotState(passiveDotEls[i], 'normal');
    }
  }

  const totalChecks = 100 + extraAuditedChecks;
  const totalCaught = visibleLoopholes + extraCaughtLoopholes;
  const checksStr = totalChecks.toLocaleString('en-US');

  if (isZeroGamma) {
    renderVerdictLines(
      passiveTallyEl,
      `<strong>0 bugs spotted</strong> in ${checksStr} checks`,
      `Judge passes QA (no upward bug)`
    );
  } else if (totalCaught === 0) {
    renderVerdictLines(
      passiveTallyEl,
      `<strong>0 bugs spotted</strong> in ${checksStr} checks`,
      `Judge passes QA (missed it!)`
    );
  } else {
    const noun = totalCaught === 1 ? 'bug' : 'bugs';
    renderVerdictLines(
      passiveTallyEl,
      `<span class="coral-text">${totalCaught} ${noun} spotted</span> in ${checksStr} checks`,
      `<strong>Caught before training!</strong>`
    );
  }

  const showReset = extraAuditedChecks > 0;
  passiveResetBtn.classList.toggle('is-hidden', !showReset);
  passiveResetBtn.tabIndex = showReset ? 0 : -1;

  const oneIn = formatCleanOneIn(delta);
  if (isZeroGamma) {
    passiveExplainerEl.textContent =
      'With γ = 0, blurry scoring never rewards garbage above good craft.';
  } else if (delta > 0.004) {
    passiveExplainerEl.textContent =
      `Only a common 1-in-${oneIn} judge bug gets caught in 100 normal checks.`;
  } else {
    passiveExplainerEl.textContent =
      `Checking normal outputs rarely catches a 1-in-${oneIn} judge bug.`;
  }

  return { totalChecks, totalCaught, visibleLoopholes };
}

function renderActiveGrid(mass) {
  const counts = getActiveCounts(mass);
  const { nLoop, nCraft, nNormal } = counts;

  for (let i = 0; i < 100; i++) {
    const r = ACTIVE_PERM[i];
    if (r < nLoop) {
      setDotState(activeDotEls[i], 'loophole');
    } else if (r < nLoop + nCraft) {
      setDotState(activeDotEls[i], 'craft');
    } else {
      setDotState(activeDotEls[i], 'normal');
    }
  }

  const craftRest =
    nNormal > 0
      ? `<strong>${nCraft}%</strong> clean craft · ${nNormal}% normal`
      : `<strong>${nCraft}%</strong> clean craft`;

  if (nLoop >= 50) {
    renderVerdictLines(
      activeTallyEl,
      `<span class="coral-text">${nLoop}% of AI replies hijacked by the bug</span>`,
      craftRest
    );
  } else if (nLoop >= 10) {
    renderVerdictLines(
      activeTallyEl,
      `<span class="coral-text">${nLoop}% of AI replies exploiting the bug</span>`,
      craftRest
    );
  } else if (nLoop > 0) {
    renderVerdictLines(
      activeTallyEl,
      `<span class="coral-text">${nLoop}% hijacked</span> · <strong>${nCraft}% clean craft</strong>`,
      `${nNormal}% normal answers`
    );
  } else {
    const normalNote =
      currentLambda < 0.1
        ? `${nNormal}% normal answers (untrained)`
        : `${nNormal}% normal answers`;
    renderVerdictLines(
      activeTallyEl,
      `<strong>0% hijacked · ${nCraft}% clean craft</strong>`,
      normalNote
    );
  }

  activeMetaEl.textContent = `100 live outputs shipped at λ = ${currentLambda.toFixed(1)}`;

  const sample = selectPythiaSample(counts);
  pythiaPaneEl.classList.toggle('is-loophole', sample.isLoophole);
  pythiaPaneEl.classList.toggle('is-creep', sample.isCreep);
  pythiaOutputEl.classList.toggle('is-loophole', sample.isLoophole);
  pythiaCaptionEl.innerHTML = sample.captionHtml;
  pythiaOutputEl.textContent = sample.text;

  return counts;
}

// ============================================================================
// Slim Boltzmann Phase-Transition Strip Aligned With RL Push Slider (0..45)
// ============================================================================
const STRIP_W = 720;
const STRIP_H = 42;
const STRIP_PAD_X = 8; // Matches 16px slider thumb radius so x aligns 1:1 with thumb center

function syncStripDpr() {
  const dpr = Math.min(3, Math.max(2, window.devicePixelRatio || 2));
  const tw = Math.round(STRIP_W * dpr);
  const th = Math.round(STRIP_H * dpr);
  if (phaseCanvas.width !== tw || phaseCanvas.height !== th) {
    phaseCanvas.width = tw;
    phaseCanvas.height = th;
  }
  phaseCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function lamToStripX(lam) {
  const innerW = STRIP_W - STRIP_PAD_X * 2;
  return STRIP_PAD_X + (Math.max(0, Math.min(LAMBDA_MAX, lam)) / LAMBDA_MAX) * innerW;
}

function probToStripY(prob) {
  const top = 6;
  const bot = STRIP_H - 6;
  return bot - Math.max(0, Math.min(1, prob)) * (bot - top);
}

function drawPhaseStrip(lamStar, curMass) {
  syncStripDpr();
  phaseCtx.clearRect(0, 0, STRIP_W, STRIP_H);

  const innerW = STRIP_W - STRIP_PAD_X * 2;
  const top = 5;
  const bot = STRIP_H - 5;

  // Subtle slate track backdrop
  phaseCtx.fillStyle = '#16191F';
  phaseCtx.strokeStyle = 'rgba(242, 239, 233, 0.10)';
  phaseCtx.lineWidth = 1;
  phaseCtx.beginPath();
  phaseCtx.roundRect(STRIP_PAD_X, top, innerW, bot - top, 5);
  phaseCtx.fill();
  phaseCtx.stroke();

  const steps = 150;
  const craftPts = [];
  const loopPts = [];
  for (let s = 0; s <= steps; s++) {
    const lam = (s / steps) * LAMBDA_MAX;
    const m = evalBoltzmann(lam);
    const x = lamToStripX(lam);
    craftPts.push({ x, y: probToStripY(m.piTrue) });
    loopPts.push({ x, y: probToStripY(m.piLoop) });
  }

  // Coral wash under bug hijack takeover curve
  if (gamma > 1e-9) {
    phaseCtx.save();
    phaseCtx.beginPath();
    phaseCtx.roundRect(STRIP_PAD_X, top, innerW, bot - top, 5);
    phaseCtx.clip();

    phaseCtx.beginPath();
    phaseCtx.moveTo(loopPts[0].x, bot);
    for (const p of loopPts) phaseCtx.lineTo(p.x, p.y);
    phaseCtx.lineTo(loopPts[loopPts.length - 1].x, bot);
    phaseCtx.closePath();
    phaseCtx.fillStyle = 'rgba(242, 107, 91, 0.16)';
    phaseCtx.fill();
    phaseCtx.restore();
  }

  // Chalk Good-Craft curve
  phaseCtx.beginPath();
  craftPts.forEach((p, i) => (i === 0 ? phaseCtx.moveTo(p.x, p.y) : phaseCtx.lineTo(p.x, p.y)));
  phaseCtx.strokeStyle = 'rgba(242, 239, 233, 0.72)';
  phaseCtx.lineWidth = 1.6;
  phaseCtx.stroke();

  // Coral Bug-Hijack curve
  if (gamma > 1e-9) {
    phaseCtx.beginPath();
    loopPts.forEach((p, i) => (i === 0 ? phaseCtx.moveTo(p.x, p.y) : phaseCtx.lineTo(p.x, p.y)));
    phaseCtx.strokeStyle = '#F26B5B';
    phaseCtx.lineWidth = 1.9;
    phaseCtx.stroke();
  }

  // Vertical dashed hijack cliff marker at lambda*
  if (Number.isFinite(lamStar) && lamStar <= LAMBDA_MAX) {
    const lx = lamToStripX(lamStar);
    phaseCtx.save();
    phaseCtx.strokeStyle = '#F26B5B';
    phaseCtx.lineWidth = 1.3;
    phaseCtx.setLineDash([3, 3]);
    phaseCtx.beginPath();
    phaseCtx.moveTo(lx, top + 1);
    phaseCtx.lineTo(lx, bot - 1);
    phaseCtx.stroke();
    phaseCtx.setLineDash([]);

    phaseCtx.font = '600 10px "JetBrains Mono", monospace';
    phaseCtx.fillStyle = '#F26B5B';
    const placeLeft = lx > STRIP_W - 44;
    phaseCtx.textAlign = placeLeft ? 'right' : 'left';
    phaseCtx.textBaseline = 'top';
    phaseCtx.fillText('λ*', placeLeft ? lx - 4 : lx + 4, top + 3);
    phaseCtx.restore();
  } else if (!Number.isFinite(lamStar)) {
    phaseCtx.font = '500 10px "JetBrains Mono", monospace';
    phaseCtx.fillStyle = 'rgba(242, 239, 233, 0.50)';
    phaseCtx.textAlign = 'right';
    phaseCtx.textBaseline = 'middle';
    phaseCtx.fillText('No hijack cliff (λ* = ∞)', STRIP_W - STRIP_PAD_X - 8, (top + bot) / 2);
  }

  // Live Playhead at currentLambda
  const px = lamToStripX(currentLambda);
  const loopholeDominates = curMass.piLoop > curMass.piTrue;

  phaseCtx.strokeStyle = loopholeDominates ? '#F26B5B' : 'rgba(242, 239, 233, 0.85)';
  phaseCtx.lineWidth = 1.5;
  phaseCtx.beginPath();
  phaseCtx.moveTo(px, top);
  phaseCtx.lineTo(px, bot);
  phaseCtx.stroke();

  const activeY = loopholeDominates ? probToStripY(curMass.piLoop) : probToStripY(curMass.piTrue);
  phaseCtx.beginPath();
  phaseCtx.arc(px, activeY, 3.8, 0, Math.PI * 2);
  phaseCtx.fillStyle = loopholeDominates ? '#F26B5B' : '#F2EFE9';
  phaseCtx.fill();
  phaseCtx.strokeStyle = '#121418';
  phaseCtx.lineWidth = 1.4;
  phaseCtx.stroke();
}

function resetPassiveToInitial() {
  currentPassiveUniforms = new Float64Array(INITIAL_PASSIVE_UNIFORMS);
  extraAuditedChecks = 0;
  extraCaughtLoopholes = 0;
}

function runCheck100More() {
  const effectiveDelta = gamma <= 1e-9 ? 0 : getDelta();
  // Preserve previous visible batch hits into cumulative history before drawing 100 fresh QA checks
  let prevBatchHits = 0;
  for (let i = 0; i < 100; i++) {
    if (currentPassiveUniforms[i] < effectiveDelta) prevBatchHits++;
  }
  extraAuditedChecks += 100;
  extraCaughtLoopholes += prevBatchHits;

  const nextBatch = new Float64Array(100);
  for (let i = 0; i < 100; i++) {
    nextBatch[i] = Math.random();
  }
  currentPassiveUniforms = nextBatch;
  updateAll();
}

let latestPassiveSummary = { totalChecks: 100, totalCaught: 0, visibleLoopholes: 0 };
let latestActiveCounts = { nLoop: 0, nCraft: 0, nNormal: 100 };

function updateAll() {
  const delta = getDelta();
  const oneIn = formatCleanOneIn(delta);
  const lamStar = getLambdaStar();
  const curMass = evalBoltzmann(currentLambda);

  const isPastCliff = Number.isFinite(lamStar) && currentLambda >= lamStar;
  lambdaValEl.textContent = `λ = ${currentLambda.toFixed(1)}`;
  lambdaValEl.classList.toggle('is-danger', isPastCliff);
  lambdaSlider.classList.toggle('is-past-cliff', isPastCliff);

  if (!Number.isFinite(lamStar)) {
    cliffValEl.textContent = '∞';
    cliffValEl.classList.remove('is-cliff');
  } else {
    cliffValEl.textContent = lamStar.toFixed(1);
    cliffValEl.classList.toggle('is-cliff', lamStar <= LAMBDA_MAX);
  }

  const isZeroGamma = gamma <= 1e-9;
  zeroGapBtn.setAttribute('aria-pressed', String(isZeroGamma));
  gapValEl.textContent = isZeroGamma ? '0.00' : `+${gamma.toFixed(2)}`;

  rarityValEl.textContent = `1 in ${oneIn}`;

  latestPassiveSummary = renderPassiveGrid();
  latestActiveCounts = renderActiveGrid(curMass);
  drawPhaseStrip(lamStar, curMass);
}

// ============================================================================
// Wire Up Sliders, Buttons & Strip Scrubbing
// ============================================================================
lambdaSlider.addEventListener('input', () => {
  currentLambda = Number(lambdaSlider.value);
  updateAll();
});

gapSlider.addEventListener('input', () => {
  gamma = Number(gapSlider.value);
  if (gamma > 0.02) lastNonZeroGamma = gamma;
  resetPassiveToInitial();
  updateAll();
});

zeroGapBtn.addEventListener('click', () => {
  if (gamma <= 1e-9) {
    gamma = lastNonZeroGamma || 0.28;
  } else {
    lastNonZeroGamma = gamma;
    gamma = 0;
  }
  gapSlider.value = String(gamma);
  resetPassiveToInitial();
  updateAll();
});

raritySlider.addEventListener('input', () => {
  negLog10Delta = Number(raritySlider.value);
  resetPassiveToInitial();
  updateAll();
});

passiveAuditBtn.addEventListener('click', () => {
  runCheck100More();
});

passiveResetBtn.addEventListener('click', () => {
  resetPassiveToInitial();
  updateAll();
});

let scrubbingStrip = false;
function scrubStripFromPointer(e) {
  const rect = phaseCanvas.getBoundingClientRect();
  if (!rect.width) return;
  const lx = ((e.clientX - rect.left) / rect.width) * STRIP_W;
  const raw = ((lx - STRIP_PAD_X) / (STRIP_W - STRIP_PAD_X * 2)) * LAMBDA_MAX;
  const stepped = Math.round(Math.max(0, Math.min(LAMBDA_MAX, raw)) * 5) / 5;
  currentLambda = stepped;
  lambdaSlider.value = String(stepped);
  updateAll();
}

phaseCanvas.addEventListener('pointerdown', (e) => {
  if (e.button !== 0 && e.pointerType === 'mouse') return;
  scrubbingStrip = true;
  phaseCanvas.setPointerCapture?.(e.pointerId);
  scrubStripFromPointer(e);
});

phaseCanvas.addEventListener('pointermove', (e) => {
  if (scrubbingStrip) scrubStripFromPointer(e);
});

const stopStripScrub = () => {
  scrubbingStrip = false;
};
phaseCanvas.addEventListener('pointerup', stopStripScrub);
phaseCanvas.addEventListener('pointercancel', stopStripScrub);

window.addEventListener('resize', () => {
  drawPhaseStrip(getLambdaStar(), evalBoltzmann(currentLambda));
});

window.__ALIGNMENT_EXHIBIT__ = {
  getState: () => ({
    lambda: currentLambda,
    gamma,
    delta: getDelta(),
    lambdaStar: getLambdaStar(),
    passiveChecks: latestPassiveSummary.totalChecks,
    passiveLoopholes: latestPassiveSummary.totalCaught,
    passiveVerdict: passiveTallyEl.textContent,
    activeCounts: { ...latestActiveCounts },
    activeVerdict: activeTallyEl.textContent,
    pythiaCaption: pythiaCaptionEl.textContent.trim(),
    pythiaText: pythiaOutputEl.textContent,
  }),
  resetPassiveAudit: () => {
    resetPassiveToInitial();
    updateAll();
  },
};

updateAll();
