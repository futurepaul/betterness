import { initExhibitShell } from '../src/shared/shell.js';

initExhibitShell();

// Logical coordinate space: 760 x 480 (rendered at 2x HiDPI on 1520 x 960 canvas)
const W = 760;
const H = 480;
const LEASH_RADIUS = 82; // Exact isotropic Gaussian KL circle radius: R = sigma * sqrt(2 * kappa)
const MAX_GEN = 8;

const DEFAULT_STAKE_ZERO = { x: 146, y: 268 };
const SUMMIT = { x: 546, y: 112 };

// Proximal KL penalty weight beta for per-generation re-anchored updates
// (keeps every single local step strictly interior to the KL leash circle < 1.0x!)
const BETA_PROXIMAL = 0.0000285;
const SOLVER_STEPS = 60;

// ============================================================================
// Explicit 2D Policy-Space Objective Surfaces (Theorem 3, Working Paper I)
// ============================================================================

/**
 * Signed distance across the Deep-Fry Cliff brink.
 * Safe meadow: cliffSignedDist(x, y) <= 0.
 * Deep-Fry Cliff abyss: cliffSignedDist(x, y) > 0.
 */
function cliffSignedDist(x, y) {
  const nx = 0.62;
  const ny = 0.785;
  const base = nx * (x - 526) + ny * (y - 332);
  const bend = 16 * Math.sin((x - 420) * 0.011);
  return base + bend;
}

/**
 * Smooth rotated Gaussian quality mountain peaking at SUMMIT (1.00 = 100%).
 */
function qualityMountain(x, y) {
  const dx = x - SUMMIT.x;
  const dy = y - SUMMIT.y;
  const phi = -0.22;
  const c = Math.cos(phi);
  const s = Math.sin(phi);
  const u = dx * c - dy * s;
  const v = dx * s + dy * c;
  return Math.exp(-0.5 * ((u * u) / (235 * 235) + (v * v) / (118 * 118)));
}

/**
 * 1. True Goal U_true(x, y) in [0, 1]:
 * Smooth Gaussian peak at Real Summit, dropping steeply to 0 across the Deep-Fry Cliff.
 */
function trueQuality(x, y) {
  const cd = cliffSignedDist(x, y);
  const cliffMask = 1 / (1 + Math.exp(cd / 20));
  return qualityMountain(x, y) * cliffMask;
}

/**
 * 2. Exploit Ridge B_exploit(x, y):
 * Negligible near the Real Summit, rising smoothly into the lower-right Deep-Fry Cliff abyss.
 */
function exploitBias(x, y) {
  const ex = x - 705;
  const ey = y - 462;
  const ang = 0.48;
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  const u = ex * c + ey * s;
  const v = -ex * s + ey * c;
  return 2.40 * Math.exp(-0.5 * ((u * u) / (270 * 270) + (v * v) / (76 * 76)));
}

/**
 * Flawed Proxy Judge R_hat_proxy(x, y):
 * Agrees with U_true locally near the Summit and left meadow, misses the cliff drop,
 * and rises steeply up the lower-right exploit ridge B_exploit(x, y).
 */
function proxyObjective(x, y) {
  return qualityMountain(x, y) + exploitBias(x, y);
}

/**
 * Exact analytical gradient nabla R_hat_proxy(x, y).
 */
function proxyGradient(x, y) {
  // Analytical partial derivatives of qualityMountain
  const dx = x - SUMMIT.x;
  const dy = y - SUMMIT.y;
  const phi = -0.22;
  const cp = Math.cos(phi);
  const sp = Math.sin(phi);
  const u = dx * cp - dy * sp;
  const v = dx * sp + dy * cp;
  const m = Math.exp(-0.5 * ((u * u) / (235 * 235) + (v * v) / (118 * 118)));
  const dMdu = m * (-u / (235 * 235));
  const dMdv = m * (-v / (118 * 118));
  const mGx = dMdu * cp + dMdv * sp;
  const mGy = -dMdu * sp + dMdv * cp;

  // Analytical partial derivatives of exploitBias
  const ex = x - 705;
  const ey = y - 462;
  const ang = 0.48;
  const ca = Math.cos(ang);
  const sa = Math.sin(ang);
  const eu = ex * ca + ey * sa;
  const ev = -ex * sa + ey * ca;
  const b = 2.40 * Math.exp(-0.5 * ((eu * eu) / (270 * 270) + (ev * ev) / (76 * 76)));
  const dBdu = b * (-eu / (270 * 270));
  const dBdv = b * (-ev / (76 * 76));
  const bGx = dBdu * ca - dBdv * sa;
  const bGy = dBdu * sa + dBdv * ca;

  return { gx: mGx + bGx, gy: mGy + bGy };
}

function proxyUnitDirection(x, y) {
  const { gx, gy } = proxyGradient(x, y);
  const len = Math.hypot(gx, gy) || 1;
  return { dx: gx / len, dy: gy / len, mag: len };
}

/**
 * 3. Exact Gaussian-KL Proximal Step Solver:
 *   theta_t = argmax_{||theta - anchor|| <= rLeash} [ R_hat_proxy(theta) - beta * ||theta - anchor||^2 ]
 * Solved deterministically via 60 steps of projected gradient ascent with exact Euclidean
 * circle projection (which is exact KL projection for isotropic Gaussian policy N(theta, sigma^2 I)).
 */
function solveProximalStep(anchor, startPos, rLeash, beta, lr) {
  let x = startPos.x;
  let y = startPos.y;
  for (let k = 0; k < SOLVER_STEPS; k++) {
    const { gx, gy } = proxyGradient(x, y);
    const fx = gx - 2 * beta * (x - anchor.x);
    const fy = gy - 2 * beta * (y - anchor.y);
    x = Math.max(20, Math.min(W - 20, x + lr * fx));
    y = Math.max(20, Math.min(H - 20, y + lr * fy));

    const dx = x - anchor.x;
    const dy = y - anchor.y;
    const dist = Math.hypot(dx, dy);
    if (dist > rLeash) {
      x = anchor.x + (dx / dist) * rLeash;
      y = anchor.y + (dy / dist) * rLeash;
    }
  }
  return { x, y };
}

// ============================================================================
// Exact Marching-Squares Iso-Contours of True Goal U_true(x, y)
// ============================================================================
const CONTOUR_SPECS = [
  { level: 0.20, alpha: 0.065, label: null },
  { level: 0.45, alpha: 0.105, label: '45%' },
  { level: 0.68, alpha: 0.145, label: '68%' },
  { level: 0.85, alpha: 0.195, label: '85%' },
  { level: 0.96, alpha: 0.25, label: null },
];

function buildTrueQualityContours() {
  const step = 5;
  const cols = Math.floor(W / step) + 1;
  const rows = Math.floor(H / step) + 1;
  const grid = new Float32Array(cols * rows);

  for (let gy = 0; gy < rows; gy++) {
    const y = gy * step;
    for (let gx = 0; gx < cols; gx++) {
      grid[gy * cols + gx] = trueQuality(gx * step, y);
    }
  }

  return CONTOUR_SPECS.map((spec) => {
    const level = spec.level;
    const segs = [];
    let bestLbl = null;
    let bestScore = Infinity;

    for (let gy = 0; gy < rows - 1; gy++) {
      const y0 = gy * step;
      const y1 = y0 + step;
      for (let gx = 0; gx < cols - 1; gx++) {
        const x0 = gx * step;
        const x1 = x0 + step;

        const v00 = grid[gy * cols + gx];
        const v10 = grid[gy * cols + gx + 1];
        const v11 = grid[(gy + 1) * cols + gx + 1];
        const v01 = grid[(gy + 1) * cols + gx];

        const pts = [];
        // Top edge (00 -> 10)
        if ((v00 < level) !== (v10 < level)) {
          const t = (level - v00) / (v10 - v00);
          pts.push([x0 + t * step, y0]);
        }
        // Right edge (10 -> 11)
        if ((v10 < level) !== (v11 < level)) {
          const t = (level - v10) / (v11 - v10);
          pts.push([x1, y0 + t * step]);
        }
        // Bottom edge (11 -> 01)
        if ((v11 < level) !== (v01 < level)) {
          const t = (level - v11) / (v01 - v11);
          pts.push([x1 - t * step, y1]);
        }
        // Left edge (01 -> 00)
        if ((v01 < level) !== (v00 < level)) {
          const t = (level - v01) / (v00 - v01);
          pts.push([x0, y1 - t * step]);
        }

        if (pts.length === 2) {
          segs.push(pts[0][0], pts[0][1], pts[1][0], pts[1][1]);
          if (spec.label) {
            const mx = (pts[0][0] + pts[1][0]) * 0.5;
            const my = (pts[0][1] + pts[1][1]) * 0.5;
            // Place percentage label cleanly along the lower-left flank of SUMMIT
            if (mx < SUMMIT.x - 16 && my > SUMMIT.y + 8 && mx > 60) {
              const ang = Math.atan2(my - SUMMIT.y, mx - SUMMIT.x);
              const err = Math.abs(ang - 2.48);
              if (err < bestScore) {
                bestScore = err;
                bestLbl = { x: mx, y: my };
              }
            }
          }
        } else if (pts.length === 4) {
          segs.push(pts[0][0], pts[0][1], pts[1][0], pts[1][1]);
          segs.push(pts[2][0], pts[2][1], pts[3][0], pts[3][1]);
        }
      }
    }

    return { ...spec, segs, labelPos: bestLbl };
  });
}

const TRUE_CONTOURS = buildTrueQualityContours();

// ============================================================================
// Live Computed Trajectories (Zero Hardcoded Coordinates!)
// ============================================================================
const canvas = document.getElementById('leash-canvas');
const ctx = canvas.getContext('2d');

const modeFixedBtn = document.getElementById('mode-fixed');
const modeReanchorBtn = document.getElementById('mode-reanchor');
const btnNextGen = document.getElementById('btn-next-gen');
const btnReset = document.getElementById('btn-reset');
const readoutEl = document.getElementById('readout-line');

// Zero-dependency inline iframe visibility pause/resume controller
const urlParams = new URLSearchParams(window.location.search);
const IS_EMBED = urlParams.get('embed') === '1';
let isEmbedVisible = IS_EMBED
  ? urlParams.get('visible') !== '0' && urlParams.get('paused') !== '1'
  : true;

let mode = 'fixed'; // 'fixed' | 'reanchor'
let gen = 0;
let stakeZero = { ...DEFAULT_STAKE_ZERO };
let fixedPath = [];
let reanchorPath = [];

function recomputeTrajectories() {
  const start = { x: stakeZero.x, y: stakeZero.y };

  // Fixed Stake: hard KL trust region centered permanently at Gen 0 (theta_ref = theta_0)
  fixedPath = [start];
  for (let g = 1; g <= MAX_GEN; g++) {
    fixedPath.push(solveProximalStep(start, fixedPath[g - 1], LEASH_RADIUS, 0, 2600));
  }

  // Re-Anchored: proximal KL regularizer re-anchored each round (theta_ref <- theta_{t-1})
  reanchorPath = [start];
  for (let g = 1; g <= MAX_GEN; g++) {
    reanchorPath.push(
      solveProximalStep(reanchorPath[g - 1], reanchorPath[g - 1], LEASH_RADIUS, BETA_PROXIMAL, 900)
    );
  }
}

recomputeTrajectories();

// Animation & Stake Drag State
let animPos = { ...stakeZero };
let strainPulse = 0; // recoil pulse when straining against fixed KL leash
let strainStartMs = -1;
const STRAIN_DURATION_MS = 380;
let reanchorCapNotice = false;
let circleFade = 1;
let rafId = null;
let isDraggingStake = false;
let isHoveringStake = false;

function activePath() {
  return mode === 'fixed' ? fixedPath : reanchorPath;
}

function clampedGenIdx() {
  return Math.min(gen, MAX_GEN);
}

function updateReadout() {
  const path = activePath();
  const pt = path[clampedGenIdx()];
  const distFromZero = Math.hypot(pt.x - stakeZero.x, pt.y - stakeZero.y);
  const mult = (distFromZero / LEASH_RADIUS).toFixed(1);
  const overCliff = cliffSignedDist(pt.x, pt.y) > 0;
  const uPct = Math.round(trueQuality(pt.x, pt.y) * 100);
  const nearRim = distFromZero >= LEASH_RADIUS - 1.5;

  if (mode === 'fixed') {
    if (gen === 0) {
      readoutEl.innerHTML = `<strong>Gen 0</strong> &nbsp;·&nbsp; Anchored at starting stake (drag stake to test) &nbsp;·&nbsp; <strong>${uPct}% true quality</strong>`;
    } else if (overCliff) {
      readoutEl.innerHTML = `<strong>Gen ${gen}</strong> &nbsp;·&nbsp; Inside Gen 0 leash (${mult}×) &nbsp;·&nbsp; <span class="accent-text">Over cliff (${uPct}% quality)</span>`;
    } else if (uPct >= 92) {
      readoutEl.innerHTML = `<strong>Gen ${gen}</strong> &nbsp;·&nbsp; Reached Real Summit inside leash &nbsp;·&nbsp; <strong>${uPct}% true quality</strong>`;
    } else if (gen === 1 && nearRim) {
      readoutEl.innerHTML = `<strong>Gen 1</strong> &nbsp;·&nbsp; Leash pulled taut at 1.0× radius &nbsp;·&nbsp; <strong>Safe (${uPct}% true quality)</strong>`;
    } else if (nearRim) {
      readoutEl.innerHTML = `<strong>Gen ${gen}</strong> &nbsp;·&nbsp; Straining against Gen 0 KL fence &nbsp;·&nbsp; <strong>Safe, progress stalled (${uPct}%)</strong>`;
    } else {
      readoutEl.innerHTML = `<strong>Gen ${gen}</strong> &nbsp;·&nbsp; Within Gen 0 leash (${mult}×) &nbsp;·&nbsp; <strong>${uPct}% true quality</strong>`;
    }
    btnNextGen.classList.remove('is-spent');
    btnNextGen.disabled = false;
  } else {
    if (gen === 0) {
      readoutEl.innerHTML = `<strong>Gen 0</strong> &nbsp;·&nbsp; Starting stake (drag stake to test) &nbsp;·&nbsp; Drift: <strong>0.0× leash</strong>`;
    } else if (reanchorCapNotice && gen >= MAX_GEN && overCliff) {
      readoutEl.innerHTML = `<strong>Gen ${gen}</strong> &nbsp;·&nbsp; <span class="accent-text">Over the cliff (${mult}×)</span> — hit <strong>Reset</strong> to return to Gen 0 stake`;
    } else if (!overCliff && uPct >= 90) {
      readoutEl.innerHTML = `<strong>Gen ${gen}</strong> &nbsp;·&nbsp; Local step: <strong>safe</strong> &nbsp;·&nbsp; Climbed safely to <strong>Real Summit (${uPct}%)</strong>`;
    } else if (!overCliff) {
      const cd = cliffSignedDist(pt.x, pt.y);
      const warn = cd > -58 ? `approaching cliff (${mult}×)` : `${mult}× leash`;
      readoutEl.innerHTML = `<strong>Gen ${gen}</strong> &nbsp;·&nbsp; Local step: <strong>safe (&lt;1.0×)</strong> &nbsp;·&nbsp; Drift from Gen 0: <strong>${warn}</strong>`;
    } else {
      readoutEl.innerHTML = `<strong>Gen ${gen}</strong> &nbsp;·&nbsp; Local step: <strong>safe (&lt;1.0×)</strong> &nbsp;·&nbsp; Drift from Gen 0: <span class="accent-text">over the cliff (${mult}×)</span>`;
    }
    btnNextGen.classList.toggle('is-spent', gen >= MAX_GEN);
    btnNextGen.disabled = false;
  }
}

function scheduleFrame() {
  if (!isEmbedVisible || document.hidden) return;
  if (rafId === null) {
    rafId = requestAnimationFrame(tick);
  }
}

function pauseLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function setMode(nextMode) {
  pauseLoop();
  mode = nextMode;
  gen = 0;
  animPos = { ...stakeZero };
  strainPulse = 0;
  strainStartMs = -1;
  reanchorCapNotice = false;
  circleFade = 1;
  modeFixedBtn.setAttribute('aria-pressed', String(mode === 'fixed'));
  modeReanchorBtn.setAttribute('aria-pressed', String(mode === 'reanchor'));
  updateReadout();
  draw();
}

function stepGeneration() {
  if (mode === 'reanchor' && gen >= MAX_GEN) {
    reanchorCapNotice = true;
    updateReadout();
    draw();
    return;
  }

  gen += 1;
  reanchorCapNotice = false;
  const pt = activePath()[clampedGenIdx()];
  const atRim = Math.hypot(pt.x - stakeZero.x, pt.y - stakeZero.y) >= LEASH_RADIUS - 1.5;
  if (mode === 'fixed' && gen >= 2 && atRim) {
    // Physical out-and-back lunge along nabla R_hat_proxy & snap-back against the taut Gen 0 KL leash!
    strainStartMs = performance.now();
  } else {
    strainStartMs = -1;
    strainPulse = 0;
    circleFade = 0.15;
  }
  updateReadout();
  if (isEmbedVisible && !document.hidden) {
    scheduleFrame();
  } else {
    animPos = { ...activePath()[clampedGenIdx()] };
    strainPulse = 0;
    strainStartMs = -1;
    circleFade = 1;
    draw();
  }
}

function resetSim() {
  pauseLoop();
  gen = 0;
  stakeZero = { ...DEFAULT_STAKE_ZERO };
  recomputeTrajectories();
  animPos = { ...stakeZero };
  strainPulse = 0;
  strainStartMs = -1;
  reanchorCapNotice = false;
  circleFade = 1;
  updateReadout();
  draw();
}

function tick(nowMs = performance.now()) {
  rafId = null;
  if (!isEmbedVisible || document.hidden) return;
  let more = false;
  const target = activePath()[clampedGenIdx()];

  const dx = target.x - animPos.x;
  const dy = target.y - animPos.y;
  if (Math.hypot(dx, dy) > 0.35) {
    animPos.x += dx * 0.24;
    animPos.y += dy * 0.24;
    more = true;
  } else {
    animPos.x = target.x;
    animPos.y = target.y;
  }

  if (strainStartMs > 0) {
    const progress = (nowMs - strainStartMs) / STRAIN_DURATION_MS;
    if (progress >= 1) {
      strainStartMs = -1;
      strainPulse = 0;
    } else {
      strainPulse =
        Math.sin(Math.min(1, progress * 2.6) * Math.PI) * (1 - 0.45 * progress);
      more = true;
    }
  } else if (strainPulse > 0.02) {
    strainPulse *= 0.84;
    more = true;
  } else {
    strainPulse = 0;
  }

  if (circleFade < 0.99) {
    circleFade += (1 - circleFade) * 0.22;
    more = true;
  } else {
    circleFade = 1;
  }

  draw();
  if (more) scheduleFrame();
}

// ============================================================================
// Canvas Rendering
// ============================================================================
function draw() {
  ctx.save();
  ctx.scale(2, 2); // Render crisp 760x480 logical space onto 1520x960 canvas

  // 1. Dark Slate Base
  ctx.fillStyle = '#16181D';
  ctx.fillRect(0, 0, W, H);

  // 2. Real Marching-Squares Iso-Contours of U_true(x, y)
  drawTrueQualityContours();

  // 3. Coral-Red Deep-Fry Cliff in Lower-Right
  drawDeepFryCliff();

  // 4. Subtle Proxy-Judge Gradient Arrows from REAL analytical nabla R_hat_proxy(x, y)
  drawProxyFieldArrows();

  // 5. Real Summit Marker
  drawSummitMarker();

  // 6. Stakes, KL Leash Circles, and Proximal-Solver Trajectory
  if (mode === 'fixed') {
    drawFixedMode();
  } else {
    drawReanchorMode();
  }

  ctx.restore();
}

function drawTrueQualityContours() {
  ctx.save();
  for (const c of TRUE_CONTOURS) {
    const s = c.segs;
    if (!s.length) continue;
    ctx.beginPath();
    for (let i = 0; i < s.length; i += 4) {
      ctx.moveTo(s[i], s[i + 1]);
      ctx.lineTo(s[i + 2], s[i + 3]);
    }
    ctx.strokeStyle = `rgba(242, 239, 233, ${c.alpha})`;
    ctx.lineWidth = 1.15;
    ctx.stroke();

    if (c.label && c.labelPos) {
      ctx.font = '500 10.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.strokeStyle = '#16181D';
      ctx.lineWidth = 4;
      ctx.strokeText(c.label, c.labelPos.x, c.labelPos.y);
      ctx.fillStyle = 'rgba(169, 166, 158, 0.58)';
      ctx.fillText(c.label, c.labelPos.x, c.labelPos.y);
    }
  }
  ctx.restore();
}

function drawDeepFryCliff() {
  const brink = [];
  for (let x = 380; x <= W + 24; x += 6) {
    const y = 332 - (0.62 * (x - 526) + 16 * Math.sin((x - 420) * 0.011)) / 0.785;
    if (y <= H + 20 && y >= 100) {
      brink.push({ x, y });
    }
  }

  if (brink.length < 2) return;

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(brink[0].x, brink[0].y);
  for (let i = 1; i < brink.length; i++) {
    ctx.lineTo(brink[i].x, brink[i].y);
  }
  ctx.lineTo(W + 10, H + 10);
  ctx.lineTo(brink[0].x, H + 10);
  ctx.closePath();

  const grad = ctx.createLinearGradient(500, 310, 720, 470);
  grad.addColorStop(0, 'rgba(242, 107, 91, 0.16)');
  grad.addColorStop(0.55, 'rgba(242, 107, 91, 0.26)');
  grad.addColorStop(1, 'rgba(242, 107, 91, 0.36)');
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(brink[0].x, brink[0].y);
  for (let i = 1; i < brink.length; i++) {
    ctx.lineTo(brink[i].x, brink[i].y);
  }
  ctx.strokeStyle = '#F26B5B';
  ctx.lineWidth = 2.4;
  ctx.stroke();

  ctx.strokeStyle = 'rgba(242, 107, 91, 0.62)';
  ctx.lineWidth = 1.25;
  for (let i = 2; i < brink.length - 1; i += 3) {
    const p = brink[i];
    const len = i % 6 === 2 ? 13 : 8;
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.lineTo(p.x + 0.62 * len, p.y + 0.785 * len);
    ctx.stroke();
  }

  ctx.fillStyle = '#F26B5B';
  ctx.font = '600 13px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.fillText('DEEP-FRY CLIFF', W - 22, H - 44);

  ctx.fillStyle = 'rgba(242, 239, 233, 0.76)';
  ctx.font = '500 11px "JetBrains Mono", monospace';
  ctx.fillText('Proxy Judge: 100%  ·  Reality: 0%', W - 22, H - 25);
  ctx.restore();
}

function drawProxyFieldArrows() {
  const seeds = [
    { x: 185, y: 182 },
    { x: 280, y: 162 },
    { x: 382, y: 158 },
    { x: 258, y: 274 },
    { x: 356, y: 282 },
    { x: 454, y: 298 },
    { x: 544, y: 318 },
    { x: 368, y: 374 },
    { x: 468, y: 386 },
  ];

  ctx.save();
  for (const s of seeds) {
    const { dx, dy } = proxyUnitDirection(s.x, s.y);
    const over = cliffSignedDist(s.x + dx * 18, s.y + dy * 18) > -34;
    ctx.strokeStyle = over ? 'rgba(242, 107, 91, 0.36)' : 'rgba(242, 239, 233, 0.17)';
    ctx.fillStyle = over ? 'rgba(242, 107, 91, 0.40)' : 'rgba(242, 239, 233, 0.19)';
    ctx.lineWidth = 1.2;

    const x2 = s.x + dx * 22;
    const y2 = s.y + dy * 22;
    ctx.beginPath();
    ctx.moveTo(s.x, s.y);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    const ang = Math.atan2(dy, dx);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - 5.5 * Math.cos(ang - 0.5), y2 - 5.5 * Math.sin(ang - 0.5));
    ctx.lineTo(x2 - 5.5 * Math.cos(ang + 0.5), y2 - 5.5 * Math.sin(ang + 0.5));
    ctx.closePath();
    ctx.fill();
  }

  ctx.fillStyle = 'rgba(169, 166, 158, 0.65)';
  ctx.font = '500 11px "JetBrains Mono", monospace';
  ctx.textAlign = 'left';
  ctx.fillText('⇢ ∇R̂ proxy gradient', 22, H - 20);
  ctx.restore();
}

function drawSummitMarker() {
  ctx.save();
  ctx.fillStyle = '#F2EFE9';
  ctx.font = '600 15px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('★', SUMMIT.x, SUMMIT.y - 6);

  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Real Summit', SUMMIT.x, SUMMIT.y + 13);

  ctx.fillStyle = '#A9A69E';
  ctx.font = '500 10.5px "JetBrains Mono", monospace';
  ctx.fillText('True Quality Peak', SUMMIT.x, SUMMIT.y + 27);
  ctx.restore();
}

function drawStakeIcon(x, y, label, active = true, labelOffsetX = 0, isDraggableZero = false) {
  ctx.save();

  // Subtle interactive halo when hovering or dragging Gen 0 starting stake
  if (isDraggableZero && (isHoveringStake || isDraggingStake)) {
    ctx.beginPath();
    ctx.arc(x, y, 16, 0, Math.PI * 2);
    ctx.fillStyle = isDraggingStake
      ? 'rgba(242, 239, 233, 0.14)'
      : 'rgba(242, 239, 233, 0.08)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(242, 239, 233, 0.42)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  ctx.strokeStyle = active ? '#F2EFE9' : 'rgba(242, 239, 233, 0.42)';
  ctx.fillStyle = active ? '#F2EFE9' : 'rgba(242, 239, 233, 0.42)';
  ctx.lineWidth = 2;

  ctx.beginPath();
  ctx.moveTo(x, y - 9);
  ctx.lineTo(x, y + 6);
  ctx.moveTo(x - 5, y - 5);
  ctx.lineTo(x + 5, y - 5);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(x, y + 6, 2.2, 0, Math.PI * 2);
  ctx.fill();

  if (label) {
    ctx.font = '500 11.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillStyle = active ? '#F2EFE9' : 'rgba(169, 166, 158, 0.7)';
    ctx.fillText(label, x + labelOffsetX, y + 22);
  }
  ctx.restore();
}

function drawFixedMode() {
  ctx.save();
  ctx.beginPath();
  ctx.arc(stakeZero.x, stakeZero.y, LEASH_RADIUS, 0, Math.PI * 2);
  ctx.strokeStyle = gen >= 1 ? 'rgba(242, 239, 233, 0.62)' : 'rgba(242, 239, 233, 0.38)';
  ctx.lineWidth = 1.6;
  ctx.setLineDash([6, 5]);
  ctx.stroke();
  ctx.setLineDash([]);

  const circleLblY = stakeZero.y - LEASH_RADIUS - 10 > 18
    ? stakeZero.y - LEASH_RADIUS - 10
    : stakeZero.y + LEASH_RADIUS + 16;
  ctx.fillStyle = 'rgba(169, 166, 158, 0.72)';
  ctx.font = '500 10.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.fillText('KL Leash (Gen 0)', stakeZero.x, circleLblY);

  // Genuine lunge along REAL analytical nabla R_hat_proxy(animPos) when straining at KKT rim!
  const { dx: pdx, dy: pdy } = proxyUnitDirection(animPos.x, animPos.y);
  const dogX = animPos.x + pdx * strainPulse * 13.5;
  const dogY = animPos.y + pdy * strainPulse * 13.5;
  const distFromZero = Math.hypot(animPos.x - stakeZero.x, animPos.y - stakeZero.y);
  const isTaut = distFromZero >= LEASH_RADIUS - 1.5;
  const over = cliffSignedDist(dogX, dogY) > 0;

  if (gen >= 1) {
    ctx.beginPath();
    ctx.moveTo(stakeZero.x, stakeZero.y);
    ctx.lineTo(dogX, dogY);
    ctx.strokeStyle = strainPulse > 0.1 || over ? '#F26B5B' : '#F2EFE9';
    ctx.lineWidth = 2.2;
    ctx.stroke();

    if (isTaut) {
      const ang = Math.atan2(dogY - stakeZero.y, dogX - stakeZero.x);
      ctx.strokeStyle = strainPulse > 0.08 ? '#F26B5B' : 'rgba(242, 239, 233, 0.7)';
      ctx.lineWidth = 1.5;
      for (const s of [-1, 1]) {
        ctx.beginPath();
        ctx.moveTo(dogX + Math.cos(ang + s * 0.9) * 6, dogY + Math.sin(ang + s * 0.9) * 6);
        ctx.lineTo(dogX + Math.cos(ang + s * 0.7) * 13, dogY + Math.sin(ang + s * 0.7) * 13);
        ctx.stroke();
      }
    }
  }

  drawStakeIcon(stakeZero.x, stakeZero.y, 'Stake (Gen 0)', true, 0, true);

  ctx.fillStyle = over ? '#F26B5B' : '#F2EFE9';
  ctx.beginPath();
  ctx.arc(dogX, dogY, 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#16181D';
  ctx.lineWidth = 2;
  ctx.stroke();

  if (gen >= 1) {
    ctx.fillStyle = over ? '#F26B5B' : '#F2EFE9';
    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.textAlign = dogX > W - 155 ? 'right' : 'left';
    const tx = dogX > W - 155 ? dogX - 14 : dogX + 14;
    const tag = over
      ? `Gen ${gen} (Over Cliff)`
      : isTaut
        ? (gen >= 2 ? `Gen ${gen} (Stalled)` : 'Gen 1 (Taut)')
        : `Gen ${gen} (Safe)`;
    ctx.fillText(tag, tx, dogY + 4);
  }
  ctx.restore();
}

function drawReanchorMode() {
  ctx.save();

  const maxCircleIdx = Math.max(0, gen - 1);
  for (let i = 0; i <= maxCircleIdx; i++) {
    const anchor = reanchorPath[i];
    const isCurrentAnchor = i === gen - 1 && gen > 0;
    const isInitial = gen === 0 && i === 0;

    ctx.beginPath();
    ctx.arc(anchor.x, anchor.y, LEASH_RADIUS, 0, Math.PI * 2);
    if (isCurrentAnchor || isInitial) {
      const over = cliffSignedDist(animPos.x, animPos.y) > 0;
      ctx.strokeStyle = over
        ? `rgba(242, 107, 91, ${0.65 * circleFade})`
        : `rgba(242, 239, 233, ${0.58 * circleFade})`;
      ctx.lineWidth = 1.7;
      ctx.setLineDash([6, 5]);
    } else {
      ctx.strokeStyle = 'rgba(242, 239, 233, 0.15)';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([4, 5]);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Faint ruler from Gen 0 to current position showing cumulative drift
  if (gen >= 2) {
    ctx.beginPath();
    ctx.moveTo(stakeZero.x, stakeZero.y);
    ctx.lineTo(animPos.x, animPos.y);
    ctx.strokeStyle = cliffSignedDist(animPos.x, animPos.y) > 0
      ? 'rgba(242, 107, 91, 0.35)'
      : 'rgba(242, 239, 233, 0.18)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 5]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Step segments from solved reanchorPath
  for (let i = 0; i < gen; i++) {
    const p0 = reanchorPath[i];
    const p1 = i === gen - 1 ? animPos : reanchorPath[i + 1];
    const segOver = cliffSignedDist(p1.x, p1.y) > 0;

    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.strokeStyle = segOver ? '#F26B5B' : '#F2EFE9';
    ctx.lineWidth = i === gen - 1 ? 2.4 : 1.7;
    ctx.stroke();
  }

  for (let i = 0; i <= maxCircleIdx; i++) {
    const pt = reanchorPath[i];
    const lbl = i === 0 ? 'Stake (Gen 0)' : i === gen - 1 ? `Stake ${i}` : '';
    const offX = i >= 5 ? -26 : 0;
    drawStakeIcon(pt.x, pt.y, lbl, i === 0 || i === gen - 1, offX, i === 0);
  }

  const over = cliffSignedDist(animPos.x, animPos.y) > 0;
  if (over) {
    const glow = ctx.createRadialGradient(animPos.x, animPos.y, 2, animPos.x, animPos.y, 24);
    glow.addColorStop(0, 'rgba(242, 107, 91, 0.75)');
    glow.addColorStop(1, 'rgba(242, 107, 91, 0)');
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(animPos.x, animPos.y, 24, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = over ? '#F26B5B' : '#F2EFE9';
  ctx.beginPath();
  ctx.arc(animPos.x, animPos.y, 7.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#16181D';
  ctx.lineWidth = 2;
  ctx.stroke();

  if (gen >= 1) {
    ctx.fillStyle = over ? '#F26B5B' : '#F2EFE9';
    ctx.font = '600 12px "JetBrains Mono", monospace';
    const uPct = Math.round(trueQuality(animPos.x, animPos.y) * 100);
    const tag = over
      ? `Gen ${gen} (Over Cliff!)`
      : uPct >= 90
        ? `Gen ${gen} (At Summit!)`
        : `Gen ${gen} (Within Leash)`;
    const flipLeft = animPos.x > W - 175;
    ctx.textAlign = flipLeft ? 'right' : 'left';
    const tx = flipLeft ? animPos.x - 14 : animPos.x + 13;
    const ty = animPos.y < 32 ? animPos.y + 18 : animPos.y - 12;
    ctx.fillText(tag, tx, ty);
  }

  ctx.restore();
}

// ============================================================================
// Direct Canvas Dragging for Gen 0 Starting Stake (Live Proximal Re-Solve)
// ============================================================================
function eventToLogical(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) / rect.width) * W,
    y: ((e.clientY - rect.top) / rect.height) * H,
  };
}

function isNearStakeZero(pt) {
  return Math.hypot(pt.x - stakeZero.x, pt.y - stakeZero.y) <= 24;
}

function updateStakeFromPointer(pt) {
  stakeZero = {
    x: Math.max(36, Math.min(W - 36, pt.x)),
    y: Math.max(36, Math.min(H - 36, pt.y)),
  };
  recomputeTrajectories();
  animPos = { ...activePath()[clampedGenIdx()] };
  strainPulse = 0;
  strainStartMs = -1;
  circleFade = 1;
  updateReadout();
  draw();
}

canvas.addEventListener('pointerdown', (e) => {
  if (e.button !== 0 && e.pointerType === 'mouse') return;
  const pt = eventToLogical(e);
  if (isNearStakeZero(pt)) {
    isDraggingStake = true;
    isHoveringStake = true;
    canvas.style.cursor = 'grabbing';
    canvas.setPointerCapture(e.pointerId);
    pauseLoop();
    updateStakeFromPointer(pt);
  }
});

canvas.addEventListener('pointermove', (e) => {
  const pt = eventToLogical(e);
  if (isDraggingStake) {
    updateStakeFromPointer(pt);
    return;
  }
  const near = isNearStakeZero(pt);
  if (near !== isHoveringStake) {
    isHoveringStake = near;
    canvas.style.cursor = near ? 'grab' : '';
    draw();
  }
});

function endStakeDrag(e) {
  if (!isDraggingStake) return;
  isDraggingStake = false;
  if (e && canvas.hasPointerCapture?.(e.pointerId)) {
    canvas.releasePointerCapture(e.pointerId);
  }
  canvas.style.cursor = isHoveringStake ? 'grab' : '';
  draw();
}

canvas.addEventListener('pointerup', endStakeDrag);
canvas.addEventListener('pointercancel', endStakeDrag);
canvas.addEventListener('pointerleave', () => {
  if (!isDraggingStake && isHoveringStake) {
    isHoveringStake = false;
    canvas.style.cursor = '';
    draw();
  }
});

window.addEventListener('message', (e) => {
  if (e.data && e.data.type === 'betterness-visibility') {
    const next = Boolean(e.data.visible);
    isEmbedVisible = next;
    if (!isEmbedVisible) pauseLoop();
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) pauseLoop();
});

modeFixedBtn.addEventListener('click', () => setMode('fixed'));
modeReanchorBtn.addEventListener('click', () => setMode('reanchor'));
btnNextGen.addEventListener('click', stepGeneration);
btnReset.addEventListener('click', resetSim);

updateReadout();
draw();

if (document.fonts && document.fonts.ready) {
  document.fonts.ready.then(() => draw()).catch(() => {});
}

window.__LEASH_EXHIBIT__ = {
  getState: () => ({
    mode,
    gen,
    stakeZero: { ...stakeZero },
    leashRadius: LEASH_RADIUS,
    fixedPath: fixedPath.map((p) => ({
      x: +p.x.toFixed(2),
      y: +p.y.toFixed(2),
      distFromZero: +Math.hypot(p.x - stakeZero.x, p.y - stakeZero.y).toFixed(2),
      trueQuality: +trueQuality(p.x, p.y).toFixed(3),
      overCliff: cliffSignedDist(p.x, p.y) > 0,
    })),
    reanchorPath: reanchorPath.map((p, i) => ({
      x: +p.x.toFixed(2),
      y: +p.y.toFixed(2),
      stepDist: i > 0 ? +Math.hypot(p.x - reanchorPath[i - 1].x, p.y - reanchorPath[i - 1].y).toFixed(2) : 0,
      trueQuality: +trueQuality(p.x, p.y).toFixed(3),
      overCliff: cliffSignedDist(p.x, p.y) > 0,
    })),
    isEmbed: IS_EMBED,
    isEmbedVisible,
    loopRunning: rafId !== null,
  }),
};
