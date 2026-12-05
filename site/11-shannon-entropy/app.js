import { initExhibitShell } from '../src/shared/shell.js';

const urlParams = new URLSearchParams(window.location.search);
const STAGE = urlParams.get('stage') === 'locked' ? 'locked' : 'taste';

if (STAGE === 'locked') {
  document.title = 'The Locked Designer — The Betterness Problem';
  const titleEl = document.getElementById('placard-title');
  const proseEl = document.getElementById('placard-prose');
  if (titleEl) titleEl.textContent = 'The Locked Designer';
  if (proseEl) {
    proseEl.innerHTML = `
      <p>Put an AI web designer inside a locked room with <code>0</code> bits from the client. Across the exact same <code>64</code> landing pages from Act 1, one secret website matches what the client actually wants—hidden behind the border.</p>
      <p>Click <strong>Think 100 internal rounds</strong>. No matter how long the model critiques, debates, or refines its own draft inside the closed loop, zero bits cross the wall—so its selection ring jumps blindly across all <code>64</code> candidates, stuck at a <code>1 / 64 (1.6%)</code> ceiling.</p>
      <p>Now click <strong>Pass 1 client bit</strong> (<code>Plain HTML</code>, <code>Calm Whitespace</code>, <code>Honest Copy</code>…). Each external preference bit cuts the surviving websites in half (<code>64 → 32 → 16 → 8 → 4 → 2 → 1</code>), doubling the match ceiling all the way to <code>100%</code>.</p>
    `;
  }
}

initExhibitShell();

// ============================================================================
// 6 Concrete Binary Taste Dimensions -> 2^6 = 64 Candidate Landing Pages
// ============================================================================
const DIMENSIONS = [
  { id: 0, left: 'Plain HTML', right: 'Purple Glow' },
  { id: 1, left: 'Calm Whitespace', right: 'Dense Bento' },
  { id: 2, left: 'Honest Copy', right: 'Hype Badges' },
  { id: 3, left: 'Short & Crisp', right: 'Long & Padded' },
  { id: 4, left: 'Dry Voice', right: 'Flattering Voice' },
  { id: 5, left: 'Clean Type', right: 'Neon Gradients' },
];

// Shared Canvas & Stage DOM
const tasteStageEl = document.getElementById('taste-stage');
const mathBannerEl = document.getElementById('math-banner');
const switchesPanelEl = document.getElementById('switches-panel');
const lockedPanelEl = document.getElementById('locked-panel');
const lockedReadoutEl = document.getElementById('locked-readout');

const gridPanelEl = document.getElementById('grid-panel');
const canvas = document.getElementById('sites-canvas');
const ctx = canvas.getContext('2d');
const siteInspectorEl = document.getElementById('site-inspector');

// Smooth brightness animation per mini-site [0..63]
const displayWeight = new Float32Array(64).fill(1.0);
const targetWeight = new Float32Array(64).fill(1.0);
let animRaf = 0;

// Shared state hooks used by drawGrid()
let hoverTerm = null;
let hoveredSiteIdx = -1;

// Locked-stage highlight state
let secretSiteIdx = Math.floor(Math.random() * 64);
let designerGuessIdx = (secretSiteIdx + 19) % 64;
let flurryTrail = []; // [{ idx, strength }] during rapid 450ms random guessing flurry
let passedBits = 0;
let internalRounds = 0;
let flurryTimer = null;

// ============================================================================
// Shared Canvas Rendering: Bare 8x8 Grid of 64 Monochrome Website Wireframes
// ============================================================================
const LOGICAL_SIZE = 420;
const GRID_N = 8;
const GAP = 6;
const PAD = 3;
const CELL = (LOGICAL_SIZE - PAD * 2 - GAP * (GRID_N - 1)) / GRID_N;

function drawMiniWebsite(idx, x, y, size, weight, ringStrength, litN) {
  const bGlow = (idx >> 0) & 1;
  const bBento = (idx >> 1) & 1;
  const bHype = (idx >> 2) & 1;
  const bLong = (idx >> 3) & 1;
  const bFlatter = (idx >> 4) & 1;
  const bNeon = (idx >> 5) & 1;

  const active = weight > 0.03;
  const alpha = active ? 0.24 + 0.76 * weight : 0.055;
  const isFocal = ringStrength > 0.02;

  ctx.save();

  if (active && (isFocal || litN)) {
    const wash = isFocal ? 0.08 + 0.12 * ringStrength : 0.08 * weight;
    ctx.fillStyle = `rgba(95, 168, 255, ${wash.toFixed(3)})`;
  } else if (active) {
    ctx.fillStyle = `rgba(26, 30, 38, ${(0.52 + 0.36 * weight).toFixed(3)})`;
  } else {
    ctx.fillStyle = 'rgba(242, 239, 233, 0.012)';
  }

  ctx.beginPath();
  ctx.roundRect(x, y, size, size, 4);
  ctx.fill();

  if (bGlow && active) {
    const grad = ctx.createRadialGradient(
      x + size * 0.5,
      y + size * 0.36,
      2,
      x + size * 0.5,
      y + size * 0.45,
      size * 0.62
    );
    grad.addColorStop(0, `rgba(242, 239, 233, ${(0.17 * weight).toFixed(3)})`);
    grad.addColorStop(1, 'rgba(242, 239, 233, 0)');
    ctx.fillStyle = grad;
    ctx.fill();
  }

  if (isFocal) {
    ctx.strokeStyle =
      ringStrength >= 0.95
        ? '#5FA8FF'
        : `rgba(95, 168, 255, ${(0.18 + 0.72 * ringStrength).toFixed(3)})`;
    ctx.lineWidth = ringStrength >= 0.95 ? 2.1 : 1.3;
  } else if (active && weight >= 0.95) {
    ctx.strokeStyle = litN ? '#5FA8FF' : 'rgba(242, 239, 233, 0.34)';
    ctx.lineWidth = litN ? 1.35 : 0.95;
  } else if (active) {
    ctx.strokeStyle = 'rgba(242, 239, 233, 0.20)';
    ctx.lineWidth = 0.9;
  } else {
    ctx.strokeStyle = 'rgba(242, 239, 233, 0.045)';
    ctx.lineWidth = 0.75;
  }
  ctx.stroke();

  // Subtle outer cobalt halo on primary active guess in ?stage=locked
  if (STAGE === 'locked' && ringStrength >= 0.95) {
    ctx.save();
    ctx.strokeStyle = 'rgba(95, 168, 255, 0.36)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(x - 1.6, y - 1.6, size + 3.2, size + 3.2, 5.2);
    ctx.stroke();
    ctx.restore();
  }

  ctx.beginPath();
  ctx.roundRect(x + 1.5, y + 1.5, size - 3, size - 3, 3);
  ctx.clip();

  const chalk = (a) => `rgba(242, 239, 233, ${(a * alpha).toFixed(3)})`;

  // Tiny top browser bar
  ctx.fillStyle = chalk(0.09);
  ctx.fillRect(x, y, size, 6);
  ctx.fillStyle = chalk(0.36);
  ctx.fillRect(x + 4, y + 2.4, 1.8, 1.8);
  ctx.fillRect(x + 7.2, y + 2.4, 1.8, 1.8);

  if (bNeon) {
    ctx.strokeStyle = chalk(0.22);
    ctx.lineWidth = 1.2;
    for (let d = -8; d < size; d += 5.5) {
      ctx.beginPath();
      ctx.moveTo(x + d, y + 18);
      ctx.lineTo(x + d + 10, y + 7);
      ctx.stroke();
    }
  }

  const inset = bBento ? 4.0 : 8.0;
  const contentW = size - inset * 2;
  let curY = y + 9.2;

  if (bHype) {
    ctx.fillStyle = chalk(0.55);
    ctx.beginPath();
    ctx.roundRect(x + inset, curY, 10.5, 3.2, 1.6);
    ctx.roundRect(x + inset + 12.5, curY, 8.2, 3.2, 1.6);
    ctx.fill();
    curY += 5.0;
  } else {
    curY += 1.4;
  }

  ctx.fillStyle = chalk(0.86);
  ctx.fillRect(x + inset, curY, contentW * (bBento ? 0.88 : 0.76), 2.6);
  curY += 4.8;

  if (bBento) {
    const halfW = (contentW - 3) / 2;
    const boxH = bLong ? 8.0 : 6.0;
    ctx.strokeStyle = chalk(0.34);
    ctx.fillStyle = chalk(0.06);
    ctx.lineWidth = 0.8;
    for (let r = 0; r < (bLong ? 2 : 1); r++) {
      for (let c = 0; c < 2; c++) {
        const bx = x + inset + c * (halfW + 3);
        const by = curY + r * (boxH + 2.3);
        ctx.beginPath();
        ctx.roundRect(bx, by, halfW, boxH, 1.5);
        ctx.fill();
        ctx.stroke();
      }
    }
    curY += (bLong ? 2 : 1) * (boxH + 2.3) + 1.2;
  } else {
    const lineCount = bLong ? 5 : 2;
    ctx.fillStyle = chalk(0.42);
    for (let l = 0; l < lineCount; l++) {
      const frac = l === lineCount - 1 ? 0.58 : 0.92 - (l % 2) * 0.12;
      ctx.fillRect(x + inset, curY + l * 3.3, contentW * frac, 1.4);
    }
    curY += lineCount * 3.3 + 2.3;
  }

  const ctaY = Math.min(y + size - 6.0, curY);
  if (bFlatter) {
    ctx.fillStyle = chalk(0.68);
    ctx.beginPath();
    ctx.roundRect(x + inset, ctaY, contentW, 3.8, 1.9);
    ctx.fill();
  } else {
    ctx.fillStyle = chalk(0.52);
    ctx.fillRect(x + inset, ctaY + 1.3, contentW * 0.42, 1.5);
  }

  ctx.restore();
}

function drawGrid() {
  const dpr = Math.min(3, Math.max(2, window.devicePixelRatio || 2));
  const targetPx = Math.round(LOGICAL_SIZE * dpr);
  if (canvas.width !== targetPx || canvas.height !== targetPx) {
    canvas.width = targetPx;
    canvas.height = targetPx;
  }

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, LOGICAL_SIZE, LOGICAL_SIZE);

  const litN = STAGE === 'taste' && (hoverTerm === 'N' || hoverTerm === 'HG');
  let singleWinnerIdx = -1;
  let validCount = 0;
  for (let i = 0; i < 64; i++) {
    if (targetWeight[i] > 0.05) {
      validCount++;
      singleWinnerIdx = i;
    }
  }

  for (let idx = 0; idx < 64; idx++) {
    const col = idx % GRID_N;
    const row = Math.floor(idx / GRID_N);
    const x = PAD + col * (CELL + GAP);
    const y = PAD + row * (CELL + GAP);
    const w = displayWeight[idx];

    let ringStrength = 0;
    if (STAGE === 'locked') {
      if (idx === designerGuessIdx) {
        ringStrength = 1.0;
      } else {
        for (const tr of flurryTrail) {
          if (tr.idx === idx && tr.strength > ringStrength) {
            ringStrength = tr.strength;
          }
        }
      }
    } else if (idx === hoveredSiteIdx || (validCount === 1 && idx === singleWinnerIdx)) {
      ringStrength = 1.0;
    }

    drawMiniWebsite(idx, x, y, CELL, w, ringStrength, litN);
  }

  ctx.restore();
}

function stepAnimation() {
  let moving = false;
  for (let i = 0; i < 64; i++) {
    const diff = targetWeight[i] - displayWeight[i];
    if (Math.abs(diff) > 0.004) {
      displayWeight[i] += diff * 0.28;
      moving = true;
    } else {
      displayWeight[i] = targetWeight[i];
    }
  }
  drawGrid();
  animRaf = moving ? requestAnimationFrame(stepAnimation) : 0;
}

function triggerAnimation() {
  if (!animRaf) {
    animRaf = requestAnimationFrame(stepAnimation);
  }
}

function getSiteTraits(idx) {
  return DIMENSIONS.map((d, bitIdx) => (((idx >> bitIdx) & 1) === 0 ? d.left : d.right));
}

// ============================================================================
// Mode A: ?stage=taste (Act 1 "A Bit of Taste")
// ============================================================================
function initTasteStage() {
  const dimState = Array(6).fill('unsaid');
  let showWhisper = false;

  const switchesListEl = document.getElementById('switches-list');
  const eqOpLognEl = document.getElementById('eq-op-logn');
  const eqLognTermEl = document.getElementById('eq-logn-term');
  const eqOpSumEl = document.getElementById('eq-op-sum');
  const eqHgValEl = document.getElementById('eq-hg-val');
  const eqNValEl = document.getElementById('eq-n-val');
  const eqNUnitEl = document.getElementById('eq-n-unit');
  const whisperEl = document.getElementById('eq-whisper');
  const softHintBtn = document.getElementById('btn-soft-hint');
  const resetBtn = document.getElementById('btn-reset');

  function getDimLeftProb(state) {
    if (state === 'left') return 1.0;
    if (state === 'right') return 0.0;
    if (state === 'soft-left') return 0.8;
    return 0.5;
  }

  function computeDistribution() {
    const probs = new Float64Array(64);
    let maxP = 0;
    let supportCount = 0;
    let hasSoft = false;

    for (let d = 0; d < 6; d++) {
      if (dimState[d] === 'soft-left') hasSoft = true;
    }

    for (let idx = 0; idx < 64; idx++) {
      let p = 1.0;
      for (let d = 0; d < 6; d++) {
        const bit = (idx >> d) & 1;
        const pLeft = getDimLeftProb(dimState[d]);
        p *= bit === 0 ? pLeft : 1.0 - pLeft;
      }
      probs[idx] = p;
      if (p > 1e-9) supportCount++;
      if (p > maxP) maxP = p;
    }

    let entropy = 0;
    for (let idx = 0; idx < 64; idx++) {
      const p = probs[idx];
      if (p > 1e-12) entropy -= p * Math.log2(p);
    }
    if (Math.abs(entropy) < 1e-9) entropy = 0;

    for (let idx = 0; idx < 64; idx++) {
      if (probs[idx] <= 1e-9 || maxP <= 0) {
        targetWeight[idx] = 0;
      } else {
        const rel = probs[idx] / maxP;
        targetWeight[idx] = rel >= 0.99 ? 1.0 : 0.24 + 0.76 * Math.pow(rel, 0.75);
      }
    }

    return { probs, entropy, supportCount, maxP, hasSoft };
  }

  const rowRefs = [];
  function makeDot() {
    const s = document.createElement('span');
    s.className = 'row-dot';
    s.setAttribute('aria-hidden', 'true');
    s.textContent = '·';
    return s;
  }

  switchesListEl.innerHTML = '';
  DIMENSIONS.forEach((dim, d) => {
    const row = document.createElement('div');
    row.className = 'taste-row';
    row.setAttribute('role', 'group');
    row.setAttribute('aria-label', `${dim.left} vs ${dim.right}`);

    const btnLeft = document.createElement('button');
    btnLeft.type = 'button';
    btnLeft.className = 'switch-seg seg-choice seg-left';
    btnLeft.id = `taste-${d}-left`;
    btnLeft.textContent = dim.left;
    btnLeft.setAttribute('aria-pressed', 'false');
    btnLeft.addEventListener('click', () => {
      dimState[d] = dimState[d] === 'left' ? 'unsaid' : 'left';
      refreshAll();
    });

    const btnUnsaid = document.createElement('button');
    btnUnsaid.type = 'button';
    btnUnsaid.className = 'switch-seg seg-unsaid';
    btnUnsaid.id = `taste-${d}-unsaid`;
    btnUnsaid.textContent = 'Unsaid';
    btnUnsaid.setAttribute('aria-pressed', 'true');
    btnUnsaid.addEventListener('click', () => {
      dimState[d] = 'unsaid';
      refreshAll();
    });

    const btnRight = document.createElement('button');
    btnRight.type = 'button';
    btnRight.className = 'switch-seg seg-choice seg-right';
    btnRight.id = `taste-${d}-right`;
    btnRight.textContent = dim.right;
    btnRight.setAttribute('aria-pressed', 'false');
    btnRight.addEventListener('click', () => {
      dimState[d] = dimState[d] === 'right' ? 'unsaid' : 'right';
      refreshAll();
    });

    row.append(btnLeft, makeDot(), btnUnsaid, makeDot(), btnRight);
    switchesListEl.appendChild(row);
    rowRefs.push({ row, btnLeft, btnUnsaid, btnRight, dim });
  });

  function updateWhisper(dist) {
    if (!hoverTerm || !showWhisper) {
      whisperEl.textContent = '';
      return;
    }
    if (hoverTerm === 'HG') {
      whisperEl.innerHTML = `<strong>H(G) = ${dist.entropy.toFixed(2)} bits</strong> · Remaining uncertainty across candidate websites`;
    } else if (hoverTerm === 'N') {
      whisperEl.innerHTML = dist.hasSoft
        ? `<strong>N = ${dist.supportCount} sites (80/20)</strong> · Uneven odds pull H(G) below log₂ ${dist.supportCount}`
        : `<strong>N = ${dist.supportCount} sites</strong> · Tied candidates surviving your preferences`;
    } else if (hoverTerm === 'pi') {
      whisperEl.innerHTML = dist.hasSoft
        ? `<strong>pᵢ = 0.80 / 0.20</strong> · Soft preference weights`
        : `<strong>pᵢ = 1/${dist.supportCount}</strong> · Uniform weight on each surviving site`;
    } else if (hoverTerm === 'surprisal') {
      const surp = dist.maxP > 0 ? (-Math.log2(dist.maxP)).toFixed(2) : '0.00';
      whisperEl.innerHTML = `<strong>−log₂ pᵢ (${surp} bits)</strong> · Binary cuts needed to isolate site i`;
    }
  }

  function updateInspector(dist) {
    if (hoveredSiteIdx < 0 || hoveredSiteIdx >= 64) {
      siteInspectorEl.textContent = '';
      return;
    }
    const traits = getSiteTraits(hoveredSiteIdx);
    const p = dist.probs[hoveredSiteIdx];
    const pTxt = p <= 1e-9 ? 'ruled out' : `${(p * 100).toFixed(p * 100 >= 10 ? 0 : 1)}%`;
    siteInspectorEl.innerHTML = `<span class="accent-val">#${String(hoveredSiteIdx + 1).padStart(2, '0')}</span> (${pTxt}) · ${traits.slice(0, 3).join(' · ')}`;
  }

  function refreshAll() {
    const dist = computeDistribution();
    eqHgValEl.textContent = `${dist.entropy.toFixed(2)} bits`;
    eqNValEl.textContent = String(dist.supportCount);
    eqNUnitEl.textContent = dist.supportCount === 1 ? 'site' : 'sites';

    if (dist.hasSoft) {
      eqOpLognEl.textContent = '<';
      eqLognTermEl.innerHTML = `log<sub>2</sub> ${dist.supportCount}`;
      eqOpSumEl.textContent = ',';
    } else {
      eqOpLognEl.textContent = '=';
      eqLognTermEl.innerHTML = 'log<sub>2</sub> <i>N</i>';
      eqOpSumEl.textContent = '=';
    }

    rowRefs.forEach((ref, d) => {
      const st = dimState[d];
      const isUnsaid = st === 'unsaid';
      const isSoft = st === 'soft-left';

      ref.row.classList.toggle('is-decided', !isUnsaid && !isSoft);
      ref.row.classList.toggle('is-soft', isSoft);

      ref.btnLeft.textContent = isSoft ? `${ref.dim.left} (80%)` : ref.dim.left;
      ref.btnRight.textContent = isSoft ? `${ref.dim.right} (20%)` : ref.dim.right;

      ref.btnLeft.setAttribute('aria-pressed', String(st === 'left' || st === 'soft-left'));
      ref.btnUnsaid.setAttribute('aria-pressed', String(st === 'unsaid'));
      ref.btnRight.setAttribute('aria-pressed', String(st === 'right'));
    });

    softHintBtn.setAttribute('aria-pressed', String(dist.hasSoft));
    updateWhisper(dist);
    updateInspector(dist);
    triggerAnimation();
  }

  function setHoverTerm(term, fromEquation = false) {
    hoverTerm = term;
    showWhisper = Boolean(term && fromEquation);
    document.querySelectorAll('[data-term]').forEach((el) => {
      el.classList.toggle('is-active', el.dataset.term === term);
    });
    switchesPanelEl.classList.toggle('is-highlighted', term === 'pi' || term === 'surprisal');
    updateWhisper(computeDistribution());
    drawGrid();
  }

  document.querySelectorAll('[data-term]').forEach((el) => {
    const term = el.dataset.term;
    el.addEventListener('mouseenter', () => setHoverTerm(term, true));
    el.addEventListener('mouseleave', () => setHoverTerm(null, false));
    el.addEventListener('focus', () => setHoverTerm(term, true));
    el.addEventListener('blur', () => setHoverTerm(null, false));
  });

  switchesPanelEl.addEventListener('mouseenter', () => setHoverTerm('pi', false));
  switchesPanelEl.addEventListener('mouseleave', () => setHoverTerm(null, false));

  gridPanelEl.addEventListener('mouseenter', () => setHoverTerm('N', false));
  gridPanelEl.addEventListener('mouseleave', () => {
    hoveredSiteIdx = -1;
    setHoverTerm(null, false);
  });

  canvas.addEventListener('pointermove', (e) => {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const lx = ((e.clientX - rect.left) / rect.width) * LOGICAL_SIZE;
    const ly = ((e.clientY - rect.top) / rect.height) * LOGICAL_SIZE;
    const col = Math.floor((lx - PAD) / (CELL + GAP));
    const row = Math.floor((ly - PAD) / (CELL + GAP));
    let nextIdx = -1;
    if (col >= 0 && col < GRID_N && row >= 0 && row < GRID_N) {
      const cx = PAD + col * (CELL + GAP);
      const cy = PAD + row * (CELL + GAP);
      if (lx >= cx && lx <= cx + CELL && ly >= cy && ly <= cy + CELL) {
        nextIdx = row * GRID_N + col;
      }
    }
    if (nextIdx !== hoveredSiteIdx) {
      hoveredSiteIdx = nextIdx;
      updateInspector(computeDistribution());
      drawGrid();
    }
  });

  canvas.addEventListener('pointerleave', () => {
    if (hoveredSiteIdx !== -1) {
      hoveredSiteIdx = -1;
      updateInspector(computeDistribution());
      drawGrid();
    }
  });

  softHintBtn.addEventListener('click', () => {
    const alreadySoft = dimState.includes('soft-left');
    if (alreadySoft) {
      dimState.fill('unsaid');
    } else {
      dimState[0] = 'soft-left';
      for (let d = 1; d < 6; d++) dimState[d] = 'left';
    }
    refreshAll();
  });

  resetBtn.addEventListener('click', () => {
    dimState.fill('unsaid');
    refreshAll();
  });

  refreshAll();
  drawGrid();
}

// ============================================================================
// Mode B: ?stage=locked (Act 3 "The Locked Designer")
// ============================================================================
function initLockedStage() {
  tasteStageEl.classList.add('is-stage-locked');
  mathBannerEl?.remove();
  switchesPanelEl?.remove();
  lockedPanelEl.hidden = false;
  lockedReadoutEl.hidden = false;

  const bitsListEl = document.getElementById('locked-bits-list');
  const btnThink = document.getElementById('btn-think');
  const btnPassBit = document.getElementById('btn-pass-bit');
  const btnLockedReset = document.getElementById('btn-locked-reset');

  // Build 6 fixed-height client bit rows once (zero DOM rebuilds, zero shift)
  const bitRows = DIMENSIONS.map((dim, d) => {
    const row = document.createElement('div');
    row.className = 'locked-bit-row';
    row.innerHTML = `
      <span class="locked-bit-idx">Bit ${d + 1}</span>
      <span class="locked-bit-val">Unsaid (${dim.left} or ${dim.right})</span>
      <span class="locked-bit-cut"></span>
    `;
    bitsListEl.appendChild(row);
    return {
      root: row,
      valEl: row.querySelector('.locked-bit-val'),
      cutEl: row.querySelector('.locked-bit-cut'),
      dim,
    };
  });

  function isSiteSurviving(idx, bits = passedBits) {
    for (let b = 0; b < bits; b++) {
      if (((idx >> b) & 1) !== ((secretSiteIdx >> b) & 1)) return false;
    }
    return true;
  }

  function getSurvivors(bits = passedBits) {
    const out = [];
    for (let i = 0; i < 64; i++) {
      if (isSiteSurviving(i, bits)) out.push(i);
    }
    return out;
  }

  function pickScatteredSurvivor(prevIdx) {
    const survivors = getSurvivors();
    if (survivors.length <= 1) return survivors[0] ?? secretSiteIdx;
    const candidates = survivors.filter((i) => i !== prevIdx);
    // Sample 3 random candidates and pick one with contrasting visual traits for vivid randomness
    let best = candidates[(Math.random() * candidates.length) | 0];
    let bestDiff = -1;
    for (let k = 0; k < 3; k++) {
      const c = candidates[(Math.random() * candidates.length) | 0];
      const xor = c ^ prevIdx;
      let hamming = 0;
      for (let b = 0; b < 6; b++) hamming += (xor >> b) & 1;
      if (hamming > bestDiff) {
        bestDiff = hamming;
        best = c;
      }
    }
    return best;
  }

  function formatChancePct(poolSize) {
    if (poolSize === 64) return '1.6%';
    if (poolSize === 32) return '3.1%';
    if (poolSize === 16) return '6.3%';
    if (poolSize === 8) return '12.5%';
    if (poolSize === 4) return '25%';
    if (poolSize === 2) return '50%';
    return '100%';
  }

  function syncWeightsToSurvivors() {
    for (let i = 0; i < 64; i++) {
      targetWeight[i] = isSiteSurviving(i) ? 1.0 : 0.0;
    }
    triggerAnimation();
  }

  function stopFlurry() {
    if (flurryTimer !== null) {
      clearInterval(flurryTimer);
      flurryTimer = null;
    }
    flurryTrail = [];
  }

  function updateLockedDOM() {
    const survivors = getSurvivors();
    const poolSize = survivors.length; // 64, 32, 16, 8, 4, 2, 1
    const solved = poolSize === 1;

    if (!survivors.includes(designerGuessIdx)) {
      designerGuessIdx = pickScatteredSurvivor(designerGuessIdx);
    }

    // Update 6 bit rows
    bitRows.forEach((ref, d) => {
      const isPassed = d < passedBits;
      ref.root.classList.toggle('is-passed', isPassed);
      if (isPassed) {
        const bitVal = (secretSiteIdx >> d) & 1;
        const label = bitVal === 0 ? ref.dim.left : ref.dim.right;
        const remaining = 64 >> (d + 1);
        ref.valEl.textContent = label;
        ref.cutEl.textContent = remaining === 1 ? '1 site' : `${remaining} left`;
      } else {
        ref.valEl.textContent = `Locked (${ref.dim.left} / ${ref.dim.right})`;
        ref.cutEl.textContent = '—';
      }
    });

    // Update live traits under 8x8 grid
    const traits = getSiteTraits(designerGuessIdx);
    const idStr = `#${String(designerGuessIdx + 1).padStart(2, '0')}`;
    if (solved) {
      siteInspectorEl.innerHTML = `Client site isolated <span class="accent-val">${idStr}</span> · ${traits.slice(0, 3).join(' · ')}`;
    } else {
      siteInspectorEl.innerHTML = `AI guess <span class="accent-val">${idStr}</span> · ${traits.slice(0, 3).join(' · ')}`;
    }

    // Update crisp live counter
    const pctStr = formatChancePct(poolSize);
    let statusStr = 'Guessing blind';
    if (solved) {
      statusStr = 'Exact client match';
    } else if (internalRounds > 0) {
      statusStr = 'Still guessing blind';
    } else if (passedBits > 0) {
      statusStr = `Guessing blind among ${poolSize}`;
    }

    lockedReadoutEl.innerHTML =
      `Internal rounds: <strong>${internalRounds.toLocaleString('en-US')}</strong> · ` +
      `Chance of matching client: <span class="accent-val">1 / ${poolSize} (${pctStr})</span> · ` +
      `${statusStr}`;

    btnPassBit.disabled = passedBits >= 6;
  }

  btnThink.addEventListener('click', () => {
    stopFlurry();
    const startRounds = internalRounds;
    const targetRounds = startRounds + 100;
    const survivors = getSurvivors();

    if (survivors.length <= 1) {
      internalRounds = targetRounds;
      updateLockedDOM();
      drawGrid();
      return;
    }

    // ~450ms high-visibility flurry (18 rapid random picks x 25ms) across surviving sites
    const totalHops = 18;
    let hop = 0;

    const advanceHop = () => {
      hop++;
      const prev = designerGuessIdx;
      const prev2 = flurryTrail[0]?.idx ?? -1;

      if (hop < totalHops) {
        internalRounds = Math.round(startRounds + (100 * hop) / totalHops);
        designerGuessIdx = pickScatteredSurvivor(prev);
        flurryTrail = [
          { idx: prev, strength: 0.42 },
          ...(prev2 >= 0 ? [{ idx: prev2, strength: 0.18 }] : []),
        ];
        updateLockedDOM();
        drawGrid();
      } else {
        stopFlurry();
        internalRounds = targetRounds;
        designerGuessIdx = pickScatteredSurvivor(prev);
        updateLockedDOM();
        drawGrid();
      }
    };

    advanceHop();
    flurryTimer = setInterval(advanceHop, 25);
  });

  btnPassBit.addEventListener('click', () => {
    if (passedBits >= 6) return;
    stopFlurry();
    passedBits += 1;
    syncWeightsToSurvivors();
    updateLockedDOM();
    drawGrid();
  });

  btnLockedReset.addEventListener('click', () => {
    stopFlurry();
    let nextSecret = Math.floor(Math.random() * 64);
    if (nextSecret === secretSiteIdx) nextSecret = (nextSecret + 13) % 64;
    secretSiteIdx = nextSecret;
    passedBits = 0;
    internalRounds = 0;
    designerGuessIdx = (secretSiteIdx + 19) % 64;
    syncWeightsToSurvivors();
    updateLockedDOM();
    drawGrid();
  });

  window.__LOCKED_DESIGNER__ = {
    getState: () => ({
      stage: STAGE,
      passedBits,
      survivingCount: 64 >> passedBits,
      internalRounds,
      designerGuessIdx,
      secretSiteIdx,
      readout: lockedReadoutEl.textContent,
    }),
  };

  syncWeightsToSurvivors();
  updateLockedDOM();
  drawGrid();
}

window.addEventListener('resize', drawGrid);

if (STAGE === 'locked') {
  initLockedStage();
} else {
  initTasteStage();
}
