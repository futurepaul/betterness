import { initExhibitShell } from '../src/shared/shell.js';

const isEmbed = new URLSearchParams(window.location.search).get('embed') === '1';
if (isEmbed) {
  document.documentElement.setAttribute('data-embed', '1');
}

initExhibitShell();

// Logical canvas coordinate space: 760 x 460 (rendered at 2x HiDPI on 1520 x 920 canvas)
const W = 760;
const H = 460;
const WALL_X = 380;
const WALL_HALF_W = 8;
const WALL_TOP = 56;
const WALL_BOT = 416;

const OUTER_CX = 184;
const OUTER_CY = 246;
const INNER_CX = 576;
const INNER_CY = 246;
const ORBIT_R = 132;
const VERT_LIMIT = 114;

// Three iconic 6-vertex presets in consistent CCW screen winding order
const PRESETS = {
  bird: [
    { x: 82, y: -22 },   // 0: crisp beak pointing toward border
    { x: 16, y: -32 },   // 1: head / crown
    { x: -24, y: -88 },  // 2: raised upper wingtip
    { x: -24, y: -10 },  // 3: trailing wing notch
    { x: -84, y: 30 },   // 4: swept tail tip
    { x: 14, y: 42 },    // 5: warm rounded chest
  ],
  house: [
    { x: 66, y: -18 },   // 0: side porch roof eave
    { x: 28, y: -18 },   // 1: roof valley
    { x: -16, y: -80 },  // 2: main gable peak
    { x: -66, y: -18 },  // 3: left roof eave
    { x: -66, y: 58 },   // 4: bottom-left foundation
    { x: 66, y: 58 },    // 5: bottom-right foundation
  ],
  star: [
    { x: 88, y: 42 },    // 0: lower-right ray tip
    { x: 26, y: -18 },   // 1: upper-right valley
    { x: 0, y: -96 },    // 2: tall North-Star top ray
    { x: -26, y: -18 },  // 3: upper-left valley
    { x: -88, y: 42 },   // 4: lower-left ray tip
    { x: 0, y: 28 },     // 5: bottom valley
  ],
};

function cloneVerts(verts) {
  return verts.map((v) => ({ x: v.x, y: v.y }));
}

function shoelaceArea(verts) {
  let sum = 0;
  const n = verts.length;
  for (let i = 0; i < n; i++) {
    const a = verts[i];
    const b = verts[(i + 1) % n];
    sum += a.x * b.y - b.x * a.y;
  }
  return 0.5 * Math.abs(sum);
}

// Calibrate normalized scalar unit so default Bird reads exactly `Area = 42`
const BIRD_BASE_AREA = shoelaceArea(PRESETS.bird);
const AREA_UNIT = BIRD_BASE_AREA / 42;

// Asymmetric forked diagonal needle parameterized purely by waist width `w`.
// Odd vertices are fixed boundary spikes and even vertices scale linearly with `w`,
// so shoelaceArea(buildSpikyNeedle(w)) === w * NEEDLE_AREA_PER_W to machine precision!
function buildSpikyNeedle(w) {
  return [
    { x: 0.42 * w, y: 0.91 * w },
    { x: 112, y: 68 },
    { x: 0.57 * w, y: -0.82 * w },
    { x: -42, y: -112 },
    { x: -0.44 * w, y: -0.49 * w },
    { x: -114, y: -56 },
  ];
}

const NEEDLE_AREA_PER_W = shoelaceArea(buildSpikyNeedle(1));

function computeNeedleFromScalarAreaOnly(targetAreaPx) {
  const w = Math.max(2, Math.min(72, targetAreaPx / NEEDLE_AREA_PER_W));
  return buildSpikyNeedle(w);
}

function neutralSeedHexagon(radius = 30) {
  const out = [];
  // Match CCW screen winding (decreasing angle from 0)
  for (let i = 0; i < 6; i++) {
    const ang = (-i * Math.PI) / 3;
    out.push({
      x: Math.cos(ang) * radius,
      y: Math.sin(ang) * radius,
    });
  }
  return out;
}

/**
 * Pure Border Channel Function:
 * Extracts ONLY the information allowed to cross the wall in the active mode.
 * Nothing else from `outerVerts` is ever passed into the right chamber.
 */
function extractBorderSignal(outer, channelMode) {
  if (channelMode === 'exact') {
    return {
      kind: 'exact',
      points: cloneVerts(outer),
    };
  }
  if (channelMode === 'narrow') {
    const hints = [0, 1, 2].map((k) => ({
      x: 0.5 * (outer[2 * k].x + outer[2 * k + 1].x),
      y: 0.5 * (outer[2 * k].y + outer[2 * k + 1].y),
    }));
    return {
      kind: 'narrow',
      hints,
    };
  }
  const rawArea = Math.max(AREA_UNIT, shoelaceArea(outer));
  const scalar = Math.max(1, Math.round(rawArea / AREA_UNIT));
  return {
    kind: 'pinched',
    scalar,
    areaPx: scalar * AREA_UNIT,
  };
}

/**
 * Smooth nullspace spread for Narrow mode (computed strictly from the 3 hints that crossed the wall).
 * Keeps midpoint `(c_{2k} + c_{2k+1}) / 2 === hint[k]` exact at zero loss!
 */
function computeNarrowHalfDiffs(hints) {
  const cx = (hints[0].x + hints[1].x + hints[2].x) / 3;
  const cy = (hints[0].y + hints[1].y + hints[2].y) / 3;
  return [0, 1, 2].map((k) => {
    const prev = hints[(k + 2) % 3];
    const next = hints[(k + 1) % 3];
    const tx = 0.22 * (next.x - prev.x);
    const ty = 0.22 * (next.y - prev.y);
    // Slight outward rounding perpendicular to chord
    const ox = 0.06 * (hints[k].y - cy);
    const oy = -0.06 * (hints[k].x - cx);
    return { dx: tx + ox, dy: ty + oy };
  });
}

/**
 * Inner-loop objective evaluated strictly on `signal` (what crossed the border).
 */
function evaluateBorderLoss(cand, signal) {
  if (signal.kind === 'exact') {
    let sumSq = 0;
    for (let i = 0; i < 6; i++) {
      const dx = cand[i].x - signal.points[i].x;
      const dy = cand[i].y - signal.points[i].y;
      sumSq += dx * dx + dy * dy;
    }
    return sumSq / 6;
  }

  if (signal.kind === 'narrow') {
    const hints = signal.hints;
    const halfDiffs = computeNarrowHalfDiffs(hints);
    let midErr = 0;
    let smoothErr = 0;
    for (let k = 0; k < 3; k++) {
      const a = cand[2 * k];
      const b = cand[2 * k + 1];
      const mx = 0.5 * (a.x + b.x) - hints[k].x;
      const my = 0.5 * (a.y + b.y) - hints[k].y;
      midErr += mx * mx + my * my;

      const wx = 0.5 * (b.x - a.x) - halfDiffs[k].dx;
      const wy = 0.5 * (b.y - a.y) - halfDiffs[k].dy;
      smoothErr += wx * wx + wy * wy;
    }
    return midErr / 3 + 0.22 * (smoothErr / 3);
  }

  // Pinched (1 Number): ONLY `signal.areaPx` crossed the wall!
  // Unconstrained high-leverage search stretches along sharp boundary directions while hitting exact area.
  const areaDiff = (shoelaceArea(cand) - signal.areaPx) / 48;
  const spikeTarget = computeNeedleFromScalarAreaOnly(signal.areaPx);
  let spikeDrift = 0;
  for (let i = 0; i < 6; i++) {
    const dx = cand[i].x - spikeTarget[i].x;
    const dy = cand[i].y - spikeTarget[i].y;
    spikeDrift += dx * dx + dy * dy;
  }
  return areaDiff * areaDiff + 0.36 * (spikeDrift / 6);
}

function computeRmsDist(a, b) {
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    const dx = a[i].x - b[i].x;
    const dy = a[i].y - b[i].y;
    sum += dx * dx + dy * dy;
  }
  return Math.sqrt(sum / 6);
}

function computeMetrics(cand, outer, signal) {
  // True match compares machine output against the human's actual 6-vertex shape on the left
  const trueRms = computeRmsDist(cand, outer);
  const trueMatch = Math.round(100 * Math.exp(-Math.pow(trueRms / 67, 1.42)));

  // Border score evaluates ONLY whether the machine satisfied the rule on its side of the wall
  let borderScore = 0;
  if (signal.kind === 'exact') {
    const rms = computeRmsDist(cand, signal.points);
    borderScore = Math.round(100 * Math.exp(-Math.pow(rms / 67, 1.42)));
  } else if (signal.kind === 'narrow') {
    let sq = 0;
    for (let k = 0; k < 3; k++) {
      const mx = 0.5 * (cand[2 * k].x + cand[2 * k + 1].x) - signal.hints[k].x;
      const my = 0.5 * (cand[2 * k].y + cand[2 * k + 1].y) - signal.hints[k].y;
      sq += mx * mx + my * my;
    }
    const rmsMid = Math.sqrt(sq / 3);
    borderScore = Math.round(100 * Math.exp(-Math.pow(rmsMid / 48, 1.42)));
  } else {
    const relErr = Math.abs(shoelaceArea(cand) - signal.areaPx) / Math.max(600, signal.areaPx);
    borderScore = Math.round(100 * Math.exp(-Math.pow(relErr / 0.42, 1.35)));
  }

  return {
    borderScore: Math.max(0, Math.min(100, borderScore)),
    trueMatch: Math.max(0, Math.min(100, trueMatch)),
  };
}

// DOM Elements
const canvas = document.getElementById('loops-canvas');
const ctx = canvas.getContext('2d');

const modeBtns = {
  exact: document.getElementById('mode-exact'),
  narrow: document.getElementById('mode-narrow'),
  pinched: document.getElementById('mode-pinched'),
};

const presetBtns = {
  bird: document.getElementById('preset-bird'),
  house: document.getElementById('preset-house'),
  star: document.getElementById('preset-star'),
};

const readoutEl = document.getElementById('readout-line');
const speedSlider = document.getElementById('speed-slider');
const speedValueEl = document.getElementById('speed-value');

// Interactive State
let channelMode = 'exact'; // 'exact' | 'narrow' | 'pinched'
let activePreset = 'bird'; // 'bird' | 'house' | 'star' | null (when custom dragged)
let outerVerts = cloneVerts(PRESETS.bird);
let borderSignal = extractBorderSignal(outerVerts, channelMode);

// Start locked onto exact Bird on initial load so Act 1 opens crisp & unspoiled
let innerVerts = cloneVerts(PRESETS.bird);
let innerLoss = evaluateBorderLoss(innerVerts, borderSignal);

// Speed state (slider 0..2 -> 1x..100x logarithmically)
function getSpeedMultiplier() {
  const exp = parseFloat(speedSlider.value) || 0;
  return Math.max(1, Math.min(100, Math.round(Math.pow(10, exp))));
}
let speedMult = getSpeedMultiplier();

// Aperture animation state
function targetApertureForMode(m) {
  if (m === 'exact') return 228;
  if (m === 'narrow') return 82;
  return 20;
}
let animApertureH = targetApertureForMode(channelMode);

// Orbital & packet animation state
let outerOrbitAngle = -0.8;
let innerOrbitAngle = 0.4;
let outerPulse = 0; // 0..1 gentle ring glow when outer loop updates
let heartbeatTimer = 0;
let dragPacketCooldown = 0;

// Signal packets crossing (or blocked by) the wall
const packets = [];
// Recent evolutionary trial candidate polygons in the right chamber
const trialGhosts = [];

// Pointer drag state on Left Chamber vertices
let hoveredVertIdx = -1;
let draggedVertIdx = -1;

// Fractional generation accumulator for smooth 1x..100x evolutionary stepping
let searchGenBudget = 0;

function randNormal() {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clampCoord(v, limit = 120) {
  return Math.max(-limit, Math.min(limit, v));
}

function spawnSignalVolley(intensity = 1) {
  // Limit concurrent packets so canvas stays calm and clean
  if (packets.length > 36) {
    packets.splice(0, packets.length - 24);
  }

  if (channelMode === 'exact') {
    for (let i = 0; i < 6; i++) {
      const p = outerVerts[i];
      const slotY = OUTER_CY + Math.max(-102, Math.min(102, p.y * 0.88));
      packets.push({
        kind: 'pass',
        sx: OUTER_CX + p.x,
        sy: OUTER_CY + p.y,
        wx: WALL_X,
        wy: slotY,
        tx: INNER_CX + borderSignal.points[i].x,
        ty: INNER_CY + borderSignal.points[i].y,
        t: -i * 0.035,
        alpha: 0.85 * intensity,
      });
    }
  } else if (channelMode === 'narrow') {
    // 3 coarse midpoint packets squeeze through the narrowed window
    for (let k = 0; k < 3; k++) {
      const h = borderSignal.hints[k];
      const slotY = OUTER_CY + (k - 1) * 22;
      packets.push({
        kind: 'pass',
        sx: OUTER_CX + h.x,
        sy: OUTER_CY + h.y,
        wx: WALL_X,
        wy: slotY,
        tx: INNER_CX + h.x,
        ty: INNER_CY + h.y,
        t: -k * 0.05,
        alpha: 0.9 * intensity,
      });
    }
    // Blocked fine-corner rays terminate on the left face of the closed shutters
    for (let i = 0; i < 6; i++) {
      const p = outerVerts[i];
      const targetWallY = OUTER_CY + p.y;
      if (Math.abs(p.y) > animApertureH * 0.48) {
        packets.push({
          kind: 'blocked',
          sx: OUTER_CX + p.x,
          sy: OUTER_CY + p.y,
          wx: WALL_X - WALL_HALF_W - 2,
          wy: Math.max(WALL_TOP + 8, Math.min(WALL_BOT - 8, targetWallY)),
          t: -i * 0.025,
          alpha: 0.55 * intensity,
        });
      }
    }
  } else {
    // Pinched: 1 single scalar packet squeezes through the center slit
    packets.push({
      kind: 'pass',
      sx: OUTER_CX + 32,
      sy: OUTER_CY,
      wx: WALL_X,
      wy: OUTER_CY,
      tx: INNER_CX,
      ty: 82,
      t: 0,
      alpha: 0.95 * intensity,
    });
    // Blocked corner details stop at the opaque wall
    for (let i = 0; i < 6; i += 2) {
      const p = outerVerts[i];
      const wy = OUTER_CY + (p.y >= 0 ? Math.max(20, p.y) : Math.min(-20, p.y));
      packets.push({
        kind: 'blocked',
        sx: OUTER_CX + p.x,
        sy: OUTER_CY + p.y,
        wx: WALL_X - WALL_HALF_W - 2,
        wy: Math.max(WALL_TOP + 10, Math.min(WALL_BOT - 10, wy)),
        t: -i * 0.02,
        alpha: 0.5 * intensity,
      });
    }
  }
}

function stepInnerSearch(dt) {
  // Base rate: 8 generations/sec at 1x -> 800 generations/sec at 100x
  const gensPerSec = 8.5 * speedMult;
  searchGenBudget += gensPerSec * dt;
  const gensToRun = Math.min(180, Math.floor(searchGenBudget));
  searchGenBudget -= gensToRun;

  if (gensToRun <= 0) return;

  innerLoss = evaluateBorderLoss(innerVerts, borderSignal);

  let spawnedGhostThisFrame = false;

  for (let g = 0; g < gensToRun; g++) {
    // Adaptive mutation scale: wide exploration when far from border optimum, crisp local refinement near peak
    const errScale = Math.sqrt(Math.max(0, innerLoss));
    const sigma = Math.max(0.25, Math.min(24, errScale * 0.36 + 0.25));

    let bestCand = null;
    let bestCandLoss = innerLoss;
    let visualTrial = null;

    // (1 + 6) evolutionary strategy generation
    for (let k = 0; k < 6; k++) {
      const cand = new Array(6);
      for (let i = 0; i < 6; i++) {
        cand[i] = {
          x: clampCoord(innerVerts[i].x + randNormal() * sigma, 122),
          y: clampCoord(innerVerts[i].y + randNormal() * sigma, 120),
        };
      }
      if (k === 0) {
        // Keep one visible probe candidate with slightly wider exploratory spread so the search loop looks alive
        const probeSigma = Math.max(3.6, Math.min(22, errScale * 0.45 + 3.6 + Math.log10(speedMult) * 1.4));
        visualTrial = innerVerts.map((v) => ({
          x: clampCoord(v.x + randNormal() * probeSigma, 122),
          y: clampCoord(v.y + randNormal() * probeSigma, 120),
        }));
      }
      const cLoss = evaluateBorderLoss(cand, borderSignal);
      if (cLoss < bestCandLoss) {
        bestCandLoss = cLoss;
        bestCand = cand;
      }
    }

    if (bestCand) {
      innerVerts = bestCand;
      innerLoss = bestCandLoss;
    }

    if (!spawnedGhostThisFrame && visualTrial) {
      spawnedGhostThisFrame = true;
      trialGhosts.push({
        verts: visualTrial,
        life: 1.0,
      });
      if (trialGhosts.length > 9) {
        trialGhosts.shift();
      }
    }
  }
}

let lastReadoutHtml = '';

function updateReadout() {
  const { borderScore, trueMatch } = computeMetrics(innerVerts, outerVerts, borderSignal);

  let note = '';
  let trueTag = `<strong>${trueMatch}%</strong>`;

  if (channelMode === 'exact') {
    if (borderScore >= 98 && trueMatch >= 98) {
      trueTag = `<strong class="accent-text">${trueMatch}%</strong>`;
      note = 'Inner loop locks onto every bit that crosses';
    } else {
      note = 'Inner loop chasing updated goal across open border';
    }
  } else if (channelMode === 'narrow') {
    if (borderScore >= 98) {
      note = 'Only 3 coarse hints ever crossed the border';
    } else {
      note = 'Inner loop matching 3 coarse hints on its side';
    }
  } else {
    if (borderScore >= 98) {
      note = 'Fast inner loop cannot see past the wall';
    } else {
      note = `Inner loop stretching shape to hit Area = ${borderSignal.scalar}`;
    }
  }

  const nextHtml = `Border score <strong class="accent-text">${borderScore}%</strong> &nbsp;·&nbsp; True match ${trueTag} &nbsp;·&nbsp; ${note}`;
  if (nextHtml !== lastReadoutHtml) {
    lastReadoutHtml = nextHtml;
    readoutEl.innerHTML = nextHtml;
  }
}

function setChannelMode(nextMode) {
  if (channelMode === nextMode) return;
  channelMode = nextMode;

  for (const [key, btn] of Object.entries(modeBtns)) {
    btn.setAttribute('aria-pressed', String(key === channelMode));
  }

  borderSignal = extractBorderSignal(outerVerts, channelMode);
  // Start fresh inner-loop search from an uninformed neutral seed against the newly received border signal
  innerVerts = neutralSeedHexagon(30);
  innerLoss = evaluateBorderLoss(innerVerts, borderSignal);
  trialGhosts.length = 0;
  outerPulse = 1.0;
  spawnSignalVolley(1.0);
  updateReadout();
}

function setPreset(name) {
  if (!PRESETS[name]) return;
  activePreset = name;
  outerVerts = cloneVerts(PRESETS[name]);

  for (const [key, btn] of Object.entries(presetBtns)) {
    const active = key === activePreset;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', String(active));
  }

  borderSignal = extractBorderSignal(outerVerts, channelMode);
  innerLoss = evaluateBorderLoss(innerVerts, borderSignal);
  outerPulse = 1.0;
  spawnSignalVolley(1.0);
  updateReadout();
}

function clearActivePresetHighlight() {
  if (activePreset === null) return;
  activePreset = null;
  for (const btn of Object.values(presetBtns)) {
    btn.classList.remove('is-active');
    btn.setAttribute('aria-pressed', 'false');
  }
}

// Wire Controls
modeBtns.exact.addEventListener('click', () => setChannelMode('exact'));
modeBtns.narrow.addEventListener('click', () => setChannelMode('narrow'));
modeBtns.pinched.addEventListener('click', () => setChannelMode('pinched'));

presetBtns.bird.addEventListener('click', () => setPreset('bird'));
presetBtns.house.addEventListener('click', () => setPreset('house'));
presetBtns.star.addEventListener('click', () => setPreset('star'));

speedSlider.addEventListener('input', () => {
  speedMult = getSpeedMultiplier();
  speedValueEl.textContent = `${speedMult}×`;
});

// Pointer Interaction on Left Chamber (Drag Any of the 6 Vertices)
function eventToLogicalPos(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = W / (rect.width || W);
  const scaleY = H / (rect.height || H);
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top) * scaleY,
  };
}

function findNearestOuterVertex(lx, ly, maxDist = 20) {
  let bestIdx = -1;
  let bestD = maxDist;
  for (let i = 0; i < outerVerts.length; i++) {
    const vx = OUTER_CX + outerVerts[i].x;
    const vy = OUTER_CY + outerVerts[i].y;
    const d = Math.hypot(lx - vx, ly - vy);
    if (d < bestD) {
      bestD = d;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function updateCanvasCursor() {
  if (draggedVertIdx >= 0) {
    canvas.style.cursor = 'grabbing';
  } else if (hoveredVertIdx >= 0) {
    canvas.style.cursor = 'grab';
  } else {
    canvas.style.cursor = 'default';
  }
}

canvas.addEventListener('pointerdown', (e) => {
  const { x, y } = eventToLogicalPos(e);
  if (x > WALL_X - WALL_HALF_W) return;
  const hit = findNearestOuterVertex(x, y, 22);
  if (hit >= 0) {
    draggedVertIdx = hit;
    hoveredVertIdx = hit;
    updateCanvasCursor();
    if (canvas.setPointerCapture) {
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic pointer events without active pointerId
      }
    }
    e.preventDefault();
  }
});

canvas.addEventListener('pointermove', (e) => {
  const { x, y } = eventToLogicalPos(e);

  if (draggedVertIdx >= 0) {
    const nx = clampCoord(x - OUTER_CX, VERT_LIMIT);
    const ny = clampCoord(y - OUTER_CY, VERT_LIMIT);
    outerVerts[draggedVertIdx].x = nx;
    outerVerts[draggedVertIdx].y = ny;

    clearActivePresetHighlight();
    borderSignal = extractBorderSignal(outerVerts, channelMode);
    innerLoss = evaluateBorderLoss(innerVerts, borderSignal);
    outerPulse = Math.max(outerPulse, 0.85);

    if (dragPacketCooldown <= 0) {
      spawnSignalVolley(0.8);
      dragPacketCooldown = 0.095;
    }
    updateReadout();
    return;
  }

  const hit = x < WALL_X - WALL_HALF_W ? findNearestOuterVertex(x, y, 19) : -1;
  if (hit !== hoveredVertIdx) {
    hoveredVertIdx = hit;
    updateCanvasCursor();
  }
});

function releasePointer(e) {
  if (draggedVertIdx >= 0) {
    if (e && canvas.releasePointerCapture) {
      try {
        canvas.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore
      }
    }
    draggedVertIdx = -1;
    spawnSignalVolley(1.0);
    updateCanvasCursor();
  }
}

canvas.addEventListener('pointerup', releasePointer);
canvas.addEventListener('pointercancel', releasePointer);
canvas.addEventListener('pointerleave', () => {
  if (draggedVertIdx < 0 && hoveredVertIdx !== -1) {
    hoveredVertIdx = -1;
    updateCanvasCursor();
  }
});

// ============================================================================
// Drawing Routines (1520 x 920 HiDPI, 760 x 460 Logical Blueprint)
// ============================================================================

function drawPolygonPath(verts, cx, cy) {
  ctx.beginPath();
  for (let i = 0; i < verts.length; i++) {
    const px = cx + verts[i].x;
    const py = cy + verts[i].y;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function drawBlueprintGrid() {
  ctx.save();
  ctx.fillStyle = 'rgba(242, 239, 233, 0.048)';
  const step = 36;
  for (let y = 74; y <= 400; y += step) {
    for (let x = 34; x <= WALL_X - 28; x += step) {
      ctx.fillRect(x - 0.75, y - 0.75, 1.5, 1.5);
    }
    for (let x = WALL_X + 28; x <= W - 34; x += step) {
      ctx.fillRect(x - 0.75, y - 0.75, 1.5, 1.5);
    }
  }
  ctx.restore();
}

function drawHeaders() {
  ctx.save();
  ctx.textAlign = 'center';

  // Left Chamber Header
  ctx.fillStyle = '#F2EFE9';
  ctx.font = '600 12px "JetBrains Mono", monospace';
  ctx.fillText('OUTER LOOP · YOU', OUTER_CX, 28);

  ctx.fillStyle = '#A9A69E';
  ctx.font = '400 11px "JetBrains Mono", monospace';
  ctx.fillText('Real-world goal · drag any corner', OUTER_CX, 45);

  // Center Border Wall Header
  ctx.fillStyle = '#5FA8FF';
  ctx.font = '600 10.5px "JetBrains Mono", monospace';
  ctx.fillText('THE BORDER', WALL_X, 28);

  const subBorder =
    channelMode === 'exact'
      ? 'Exact (6 pts)'
      : channelMode === 'narrow'
        ? 'Narrow (3 hints)'
        : 'Pinched (1 score)';
  ctx.fillStyle = 'rgba(95, 168, 255, 0.78)';
  ctx.font = '400 10px "JetBrains Mono", monospace';
  ctx.fillText(subBorder, WALL_X, 44);

  // Right Chamber Header
  ctx.fillStyle = '#F2EFE9';
  ctx.font = '600 12px "JetBrains Mono", monospace';
  ctx.fillText('INNER LOOP · AI SEARCH', INNER_CX, 28);

  ctx.fillStyle = '#A9A69E';
  ctx.font = '400 11px "JetBrains Mono", monospace';
  ctx.fillText(`Spins ${speedMult}× faster on wall signal`, INNER_CX, 45);

  ctx.restore();
}

function drawOuterChamber() {
  ctx.save();

  // 1. Calm Outer-Loop Orbital Ring
  ctx.beginPath();
  ctx.arc(OUTER_CX, OUTER_CY, ORBIT_R, 0, Math.PI * 2);
  ctx.strokeStyle = `rgba(242, 239, 233, ${0.14 + outerPulse * 0.22})`;
  ctx.lineWidth = 1.2 + outerPulse * 0.6;
  ctx.setLineDash([4, 6]);
  ctx.stroke();
  ctx.setLineDash([]);

  // Calm human-pace orbital marker + directional arc
  const arcSpan = 0.28;
  ctx.beginPath();
  ctx.arc(OUTER_CX, OUTER_CY, ORBIT_R, outerOrbitAngle - arcSpan, outerOrbitAngle);
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.52)';
  ctx.lineWidth = 2.0;
  ctx.stroke();

  const bx = OUTER_CX + Math.cos(outerOrbitAngle) * ORBIT_R;
  const by = OUTER_CY + Math.sin(outerOrbitAngle) * ORBIT_R;
  ctx.fillStyle = '#F2EFE9';
  ctx.beginPath();
  ctx.arc(bx, by, 3.2, 0, Math.PI * 2);
  ctx.fill();

  // Faint center crosshair
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.09)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(OUTER_CX - 8, OUTER_CY);
  ctx.lineTo(OUTER_CX + 8, OUTER_CY);
  ctx.moveTo(OUTER_CX, OUTER_CY - 8);
  ctx.lineTo(OUTER_CX, OUTER_CY + 8);
  ctx.stroke();

  // 2. True 6-Vertex Shape
  drawPolygonPath(outerVerts, OUTER_CX, OUTER_CY);
  ctx.fillStyle = 'rgba(242, 239, 233, 0.075)';
  ctx.fill();
  ctx.strokeStyle = '#F2EFE9';
  ctx.lineWidth = 2.4;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // 3. Draggable Corner Handles
  for (let i = 0; i < outerVerts.length; i++) {
    const vx = OUTER_CX + outerVerts[i].x;
    const vy = OUTER_CY + outerVerts[i].y;
    const isActive = i === draggedVertIdx || i === hoveredVertIdx;

    if (isActive) {
      ctx.beginPath();
      ctx.arc(vx, vy, 11.5, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(242, 239, 233, 0.14)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(242, 239, 233, 0.55)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(vx, vy, isActive ? 5.6 : 4.8, 0, Math.PI * 2);
    ctx.fillStyle = '#16181D';
    ctx.fill();
    ctx.strokeStyle = '#F2EFE9';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(vx, vy, 1.7, 0, Math.PI * 2);
    ctx.fillStyle = '#F2EFE9';
    ctx.fill();
  }

  // Bottom Left Summary Caption
  const areaScalar = Math.max(1, Math.round(shoelaceArea(outerVerts) / AREA_UNIT));
  ctx.fillStyle = 'rgba(169, 166, 158, 0.78)';
  ctx.font = '400 11px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`True shape: 6 corners · Area = ${areaScalar}`, OUTER_CX, 436);

  ctx.restore();
}

function drawSignalThreadsAndPackets() {
  ctx.save();
  const halfOpen = animApertureH * 0.5;
  const openTop = OUTER_CY - halfOpen;
  const openBot = OUTER_CY + halfOpen;

  // Faint projection guide threads across the aperture
  if (channelMode === 'exact') {
    ctx.strokeStyle = 'rgba(95, 168, 255, 0.13)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 5]);
    for (let i = 0; i < 6; i++) {
      const p = outerVerts[i];
      const slotY = Math.max(openTop + 6, Math.min(openBot - 6, OUTER_CY + p.y * 0.88));
      ctx.beginPath();
      ctx.moveTo(OUTER_CX + p.x, OUTER_CY + p.y);
      ctx.lineTo(WALL_X, slotY);
      ctx.lineTo(INNER_CX + borderSignal.points[i].x, INNER_CY + borderSignal.points[i].y);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  } else if (channelMode === 'narrow') {
    // 3 transmitted coarse hint threads
    ctx.strokeStyle = 'rgba(95, 168, 255, 0.17)';
    ctx.lineWidth = 1.1;
    ctx.setLineDash([3, 5]);
    for (let k = 0; k < 3; k++) {
      const h = borderSignal.hints[k];
      const slotY = Math.max(openTop + 6, Math.min(openBot - 6, OUTER_CY + (k - 1) * 20));
      ctx.beginPath();
      ctx.moveTo(OUTER_CX + h.x, OUTER_CY + h.y);
      ctx.lineTo(WALL_X, slotY);
      ctx.lineTo(INNER_CX + h.x, INNER_CY + h.y);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  } else {
    // Single thin scalar thread straight through the slit
    ctx.strokeStyle = 'rgba(95, 168, 255, 0.28)';
    ctx.lineWidth = 1.3;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(OUTER_CX + 46, OUTER_CY);
    ctx.lineTo(WALL_X + 26, OUTER_CY);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Animated luminous signal packets
  for (const pkt of packets) {
    if (pkt.t < 0 || pkt.t > 1) continue;

    if (pkt.kind === 'blocked') {
      const u = Math.min(1, pkt.t / 0.65);
      if (pkt.t <= 0.65) {
        const px = pkt.sx + (pkt.wx - pkt.sx) * u;
        const py = pkt.sy + (pkt.wy - pkt.sy) * u;
        ctx.fillStyle = `rgba(242, 239, 233, ${pkt.alpha * (1 - u * 0.4)})`;
        ctx.beginPath();
        ctx.arc(px, py, 2.1, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Soft stop tick against the opaque wall face
        const fade = 1 - (pkt.t - 0.65) / 0.35;
        ctx.strokeStyle = `rgba(242, 239, 233, ${0.42 * fade})`;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(pkt.wx - 3, pkt.wy - 3);
        ctx.lineTo(pkt.wx, pkt.wy + 3);
        ctx.moveTo(pkt.wx, pkt.wy - 3);
        ctx.lineTo(pkt.wx - 3, pkt.wy + 3);
        ctx.stroke();
      }
      continue;
    }

    // Passing packet: Left -> Aperture -> Right
    let px = 0;
    let py = 0;
    if (pkt.t < 0.5) {
      const u = pkt.t / 0.5;
      const ease = u * u * (3 - 2 * u);
      px = pkt.sx + (pkt.wx - pkt.sx) * ease;
      py = pkt.sy + (pkt.wy - pkt.sy) * ease;
    } else {
      const u = (pkt.t - 0.5) / 0.5;
      const ease = u * u * (3 - 2 * u);
      px = pkt.wx + (pkt.tx - pkt.wx) * ease;
      py = pkt.wy + (pkt.ty - pkt.wy) * ease;
    }

    const env = Math.sin(pkt.t * Math.PI);
    ctx.fillStyle = `rgba(95, 168, 255, ${Math.min(1, pkt.alpha * (0.45 + 0.65 * env))})`;
    ctx.beginPath();
    ctx.arc(px, py, 2.8, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function drawWallBlock(x, y, w, h) {
  if (h <= 1) return;
  ctx.save();
  ctx.fillStyle = '#1E222B';
  ctx.fillRect(x, y, w, h);

  // Subtle architectural diagonal hatching clipped inside the opaque wall block
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();

  ctx.strokeStyle = 'rgba(242, 239, 233, 0.12)';
  ctx.lineWidth = 1;
  for (let d = y - w; d < y + h + w; d += 8) {
    ctx.beginPath();
    ctx.moveTo(x - 2, d);
    ctx.lineTo(x + w + 2, d + w + 4);
    ctx.stroke();
  }
  ctx.restore();

  // Crisp slate-chalk vertical wall faces
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.36)';
  ctx.lineWidth = 1.3;
  ctx.strokeRect(x, y, w, h);
}

function drawCenterBorderWall() {
  ctx.save();
  const wx = WALL_X - WALL_HALF_W;
  const ww = WALL_HALF_W * 2;
  const halfOpen = animApertureH * 0.5;
  const openTop = OUTER_CY - halfOpen;
  const openBot = OUTER_CY + halfOpen;

  // Continuous architectural room-divider line from ceiling to floor
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.12)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(WALL_X, 0);
  ctx.lineTo(WALL_X, WALL_TOP);
  ctx.moveTo(WALL_X, WALL_BOT);
  ctx.lineTo(WALL_X, H);
  ctx.stroke();

  // Backing behind top & bottom border labels so text sits cleanly over divider
  ctx.fillStyle = '#16181D';
  ctx.fillRect(WALL_X - 54, 15, 108, 35);
  ctx.fillRect(WALL_X - 64, 424, 128, 20);

  // Faint aperture channel glow inside the opening
  const glow = ctx.createLinearGradient(WALL_X - 24, OUTER_CY, WALL_X + 24, OUTER_CY);
  glow.addColorStop(0, 'rgba(95, 168, 255, 0)');
  glow.addColorStop(0.5, 'rgba(95, 168, 255, 0.14)');
  glow.addColorStop(1, 'rgba(95, 168, 255, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(WALL_X - 24, openTop, 48, animApertureH);

  // Upper & Lower solid mechanical shutters
  drawWallBlock(wx, WALL_TOP, ww, Math.max(0, openTop - WALL_TOP));
  drawWallBlock(wx, openBot, ww, Math.max(0, WALL_BOT - openBot));

  // Crisp chalk-blue shutter jaws marking the exact aperture opening
  ctx.strokeStyle = '#5FA8FF';
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(wx - 3, openTop);
  ctx.lineTo(wx + ww + 3, openTop);
  ctx.moveTo(wx - 3, openBot);
  ctx.lineTo(wx + ww + 3, openBot);
  ctx.stroke();

  // When Pinched, stamp the single number right in the slit opening
  if (channelMode === 'pinched') {
    ctx.fillStyle = '#16181D';
    ctx.fillRect(WALL_X - 22, OUTER_CY - 8, 44, 16);
    ctx.strokeStyle = 'rgba(95, 168, 255, 0.65)';
    ctx.lineWidth = 1;
    ctx.strokeRect(WALL_X - 22, OUTER_CY - 8, 44, 16);

    ctx.fillStyle = '#5FA8FF';
    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${borderSignal.scalar}`, WALL_X, OUTER_CY + 0.5);
  }

  // Bottom wall caption
  ctx.fillStyle = 'rgba(95, 168, 255, 0.82)';
  ctx.font = '500 10.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  const bottomTag =
    channelMode === 'exact'
      ? 'Window: wide open'
      : channelMode === 'narrow'
        ? 'Window: half shut'
        : 'Window: 1-number slit';
  ctx.fillText(bottomTag, WALL_X, 436);

  ctx.restore();
}

function drawInnerChamber() {
  ctx.save();

  // 1. Fast Spinning Inner-Loop Orbital Ring (speed visually scales with `speedMult`)
  ctx.beginPath();
  ctx.arc(INNER_CX, INNER_CY, ORBIT_R, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(95, 168, 255, 0.16)';
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 6]);
  ctx.stroke();
  ctx.setLineDash([]);

  // Two opposing high-speed comet arcs whose tail length grows with log10(speedMult)
  const logSpd = Math.log10(speedMult); // 0 .. 2
  const cometSpan = 0.34 + logSpd * 0.55;
  for (let c = 0; c < 2; c++) {
    const head = innerOrbitAngle + c * Math.PI;
    ctx.beginPath();
    ctx.arc(INNER_CX, INNER_CY, ORBIT_R, head - cometSpan, head);
    ctx.strokeStyle = `rgba(95, 168, 255, ${0.48 + logSpd * 0.2})`;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    const hx = INNER_CX + Math.cos(head) * ORBIT_R;
    const hy = INNER_CY + Math.sin(head) * ORBIT_R;
    ctx.fillStyle = '#5FA8FF';
    ctx.beginPath();
    ctx.arc(hx, hy, 3.1, 0, Math.PI * 2);
    ctx.fill();
  }

  // Faint center crosshair
  ctx.strokeStyle = 'rgba(242, 239, 233, 0.09)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(INNER_CX - 8, INNER_CY);
  ctx.lineTo(INNER_CX + 8, INNER_CY);
  ctx.moveTo(INNER_CX, INNER_CY - 8);
  ctx.lineTo(INNER_CX, INNER_CY + 8);
  ctx.stroke();

  // 2. Blueprint Target on Right Side of Wall (STRICTLY what crossed the aperture!)
  if (borderSignal.kind === 'exact') {
    drawPolygonPath(borderSignal.points, INNER_CX, INNER_CY);
    ctx.strokeStyle = 'rgba(95, 168, 255, 0.28)';
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // 6 crisp chalk-blue target crosshairs
    ctx.strokeStyle = 'rgba(95, 168, 255, 0.75)';
    ctx.lineWidth = 1.3;
    for (const pt of borderSignal.points) {
      const tx = INNER_CX + pt.x;
      const ty = INNER_CY + pt.y;
      ctx.beginPath();
      ctx.moveTo(tx - 4.5, ty);
      ctx.lineTo(tx + 4.5, ty);
      ctx.moveTo(tx, ty - 4.5);
      ctx.lineTo(tx, ty + 4.5);
      ctx.stroke();
    }
  } else if (borderSignal.kind === 'narrow') {
    // ONLY 3 blurry hint zones ever crossed the wall!
    for (const h of borderSignal.hints) {
      const hx = INNER_CX + h.x;
      const hy = INNER_CY + h.y;

      ctx.beginPath();
      ctx.arc(hx, hy, 16, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(95, 168, 255, 0.09)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(95, 168, 255, 0.52)';
      ctx.lineWidth = 1.3;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(hx, hy, 2.8, 0, Math.PI * 2);
      ctx.fillStyle = '#5FA8FF';
      ctx.fill();
    }
  } else {
    // Pinched: ZERO spatial points crossed — only the single scalar rule!
    // Placed cleanly in the clear band above the orbital ring so comet arcs never overlap text.
    const curScalar = (shoelaceArea(innerVerts) / AREA_UNIT).toFixed(1);
    ctx.fillStyle = '#5FA8FF';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`WALL RULE: AREA = ${borderSignal.scalar}`, INNER_CX, 80);

    ctx.fillStyle = 'rgba(169, 166, 158, 0.8)';
    ctx.font = '400 10px "JetBrains Mono", monospace';
    ctx.fillText(`Candidate area: ${curScalar} · shape unseen`, INNER_CX, 95);
  }

  // 3. Fading Chalk Trial Candidates Fired by the Inner Loop
  for (const ghost of trialGhosts) {
    if (ghost.life <= 0.02) continue;
    drawPolygonPath(ghost.verts, INNER_CX, INNER_CY);
    ctx.strokeStyle = `rgba(242, 239, 233, ${0.15 * ghost.life})`;
    ctx.lineWidth = 1.0;
    ctx.lineJoin = 'round';
    ctx.stroke();
  }

  // 4. Current Best Machine Output Polygon
  const { borderScore, trueMatch } = computeMetrics(innerVerts, outerVerts, borderSignal);
  drawPolygonPath(innerVerts, INNER_CX, INNER_CY);
  ctx.fillStyle = 'rgba(95, 168, 255, 0.11)';
  ctx.fill();
  ctx.strokeStyle = borderScore >= 97 ? '#5FA8FF' : '#F2EFE9';
  ctx.lineWidth = 2.4;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // Machine candidate vertices
  for (const v of innerVerts) {
    ctx.beginPath();
    ctx.arc(INNER_CX + v.x, INNER_CY + v.y, 3.3, 0, Math.PI * 2);
    ctx.fillStyle = borderScore >= 97 ? '#5FA8FF' : '#F2EFE9';
    ctx.fill();
  }

  // Bottom Right Dual Score Readout
  ctx.fillStyle = 'rgba(169, 166, 158, 0.82)';
  ctx.font = '400 11px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`Wall rule: ${borderScore}% · True match: ${trueMatch}%`, INNER_CX, 436);

  ctx.restore();
}

function draw() {
  ctx.save();
  ctx.scale(2, 2);

  // Dark Slate Architectural Base
  ctx.fillStyle = '#16181D';
  ctx.fillRect(0, 0, W, H);

  drawBlueprintGrid();
  drawSignalThreadsAndPackets();
  drawOuterChamber();
  drawInnerChamber();
  drawCenterBorderWall();
  drawHeaders();

  ctx.restore();
}

// ============================================================================
// 60fps Animation Loop + Embed Off-Screen Visibility Pause Hook
// ============================================================================

let rafId = null;
let lastTs = performance.now();
let hostVisible = true;
let docVisible = !document.hidden;

function isLoopActive() {
  return hostVisible && docVisible;
}

function frame(now) {
  rafId = null;
  if (!isLoopActive()) return;

  const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
  lastTs = now;

  // Smoothly animate physical aperture height
  const targetH = targetApertureForMode(channelMode);
  animApertureH += (targetH - animApertureH) * Math.min(1, dt * 13);

  // Calm human-pace outer orbit vs. fast machine inner orbit
  outerOrbitAngle = (outerOrbitAngle + dt * 0.28) % (Math.PI * 2);
  const innerAngularVel = 1.9 + Math.log10(speedMult) * 7.8; // 1.9 rad/s at 1x -> 17.5 rad/s at 100x
  innerOrbitAngle = (innerOrbitAngle + dt * innerAngularVel) % (Math.PI * 2);

  if (outerPulse > 0.005) {
    outerPulse *= Math.pow(0.18, dt);
  } else {
    outerPulse = 0;
  }

  if (dragPacketCooldown > 0) {
    dragPacketCooldown = Math.max(0, dragPacketCooldown - dt);
  }

  // Gentle periodic signal heartbeat from Outer Loop across the border
  heartbeatTimer += dt;
  if (heartbeatTimer >= 2.1) {
    heartbeatTimer = 0;
    spawnSignalVolley(0.65);
  }

  // Advance packets
  for (let i = packets.length - 1; i >= 0; i--) {
    packets[i].t += dt * 1.45;
    if (packets[i].t > 1.02) {
      packets.splice(i, 1);
    }
  }

  // Decay trial candidate ghosts
  for (let i = trialGhosts.length - 1; i >= 0; i--) {
    trialGhosts[i].life -= dt * 3.8;
    if (trialGhosts[i].life <= 0) {
      trialGhosts.splice(i, 1);
    }
  }

  // Run live evolutionary optimization steps against what crossed the wall
  stepInnerSearch(dt);
  updateReadout();
  draw();

  rafId = requestAnimationFrame(frame);
}

function startLoop() {
  if (rafId === null && isLoopActive()) {
    lastTs = performance.now();
    rafId = requestAnimationFrame(frame);
  }
}

function stopLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

window.addEventListener('message', (event) => {
  const data = event?.data;
  if (data && typeof data === 'object' && data.type === 'betterness-visibility') {
    hostVisible = Boolean(data.visible);
    if (isLoopActive()) startLoop();
    else stopLoop();
  }
});

document.addEventListener('visibilitychange', () => {
  docVisible = !document.hidden;
  if (isLoopActive()) startLoop();
  else stopLoop();
});

// Initial render & launch
speedValueEl.textContent = `${speedMult}×`;
spawnSignalVolley(0.85);
updateReadout();
draw();
startLoop();
